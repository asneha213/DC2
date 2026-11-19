"""Frozen message substitutions and within-gain wheel-speed decoding beyond time.
Run: python -m four_module_network.velocity_communication
"""

from pathlib import Path
from dataclasses import replace
import json, hashlib
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .hpc_input_ablation import training_runtime
from .position_communication import (
    replay,
    split,
    matching,
    holm,
    REGIONS,
    PATHS as REP_PATHS,
)

OUT = Path("artifacts/four_module_network/velocity_communication_sensory3_10seeds")
PATHS = [
    "MOTOR_to_VIS",
    "MOTOR_to_HPC",
    "VIS_to_HPC",
    "VIS_to_BG",
    "HPC_to_BG",
    "HPC_to_VIS",
]
PRIMARY = {
    "MOTOR_to_VIS": "VIS",
    "MOTOR_to_HPC": "HPC",
    "VIS_to_HPC": "HPC",
    "VIS_to_BG": "BG",
    "HPC_to_BG": "BG",
}


def capture(m, nets, c):
    original = m.VariableGainCorridor
    records = []
    commands = []
    speeds = []

    class Recorder(original):
        def step(self, a):
            records.append(self.observe())
            commands.append(a.copy())
            moving = self.t >= self.dwell
            result = super().step(a)
            speeds.append(result[3]["applied_action"] * moving)
            return result

    m.VariableGainCorridor = Recorder
    try:
        native = m.evaluate(*nets, c)
    finally:
        m.VariableGainCorridor = original
    data = {k: np.stack([r[k] for r in records], 1) for k in records[0]}
    data["commands"] = np.stack(commands, 1)
    # At observation t the most recently completed movement interval is t-1.
    data["applied_speed"] = np.pad(np.stack(speeds, 1)[:, :-1], ((0, 0), (1, 0)))
    return data, native


def run_replay(m, nets, c, data, path=None, trace=None, record=False):
    rep, bg, _ = nets
    heads = {"VIS_to_BG": rep.v_to_bg, "HPC_to_BG": rep.h_to_bg}
    emits = {k: [] for k in heads}
    tags = []
    handles = []

    def rec(k):
        def hook(module, args, out):
            emits[k].append(out.detach().numpy().copy())

        return hook

    def sub():
        cursor = 0

        def hook(module, args, out):
            nonlocal cursor
            value = torch.from_numpy(trace[:, cursor].copy())
            cursor += 1
            assert value.shape == out.shape
            return value

        return hook

    def tag(module, args):
        tags.append(args[0][:, -1].detach().numpy().copy())

    try:
        if record:
            handles.extend(
                head.register_forward_hook(rec(k)) for k, head in heads.items()
            )
        if path in heads:
            handles.append(heads[path].register_forward_hook(sub()))
        handles.append(bg.gru.register_forward_pre_hook(tag))
        states, own = replay(
            m,
            nets,
            c,
            data,
            path if path in REP_PATHS else None,
            trace if path in REP_PATHS else None,
        )
    finally:
        for h in handles:
            h.remove()
    if record:
        own.update({k: np.stack(v, 1) for k, v in emits.items()})
    return states, own if record else None, np.stack(tags, 1)


def decode(states, data, train, c, models=None):
    y = np.stack([data["applied_speed"], data["commands"]], -1).astype(float)
    mask = (data["position"] < c.corridor_len) & (np.arange(c.horizon)[None, :] >= 10)
    gain = data["gain"][:, 0]
    groups = {"low": gain < 0.85, "high": gain >= 1.15}
    rows = []
    fitted = {}
    for region in REGIONS:
        x = states[region].astype(float)
        for label, group in groups.items():
            tr = np.where(train & group)[0]
            te = np.where(~train & group)[0]
            count = mask[tr].sum(0)
            supported = count >= 10
            valid = mask[tr] & supported
            testmask = mask[te] & supported
            assert np.all(testmask.sum(1) > 0)
            if models is None:
                xm = (x[tr] * mask[tr, :, None]).sum(0) / count.clip(1)[:, None]
                ym = (y[tr] * mask[tr, :, None]).sum(0) / count.clip(1)[:, None]
                xr = (x[tr] - xm)[valid]
                yr = (y[tr] - ym)[valid]
                scaler = StandardScaler().fit(xr)
                ys = yr.std(0).clip(1e-8)
                model = Ridge(alpha=0.01 * len(xr)).fit(scaler.transform(xr), yr / ys)
            else:
                xm, ym, scaler, ys, model = models[region, label]
            fitted[region, label] = (xm, ym, scaler, ys, model)
            pred = (
                model.predict(
                    scaler.transform((x[te] - xm).reshape(-1, x.shape[-1]))
                ).reshape(len(te), c.horizon, 2)
                * ys
                + ym
            )
            # Equal session weights, not frame-level inference.
            mse = (((pred - y[te]) ** 2) * testmask[:, :, None]).sum(1) / testmask.sum(
                1
            )[:, None]
            baseline = (((ym - y[te]) ** 2) * testmask[:, :, None]).sum(
                1
            ) / testmask.sum(1)[:, None]
            for j, target in enumerate(["applied_speed", "issued_command"]):
                rows.append(
                    dict(
                        region=region,
                        gain=label,
                        target=target,
                        rmse=float(np.sqrt(mse[:, j].mean())),
                        time_rmse=float(np.sqrt(baseline[:, j].mean())),
                        skill=float(1 - mse[:, j].mean() / baseline[:, j].mean()),
                        n_train_sessions=len(tr),
                        n_test_sessions=len(te),
                    )
                )
    return rows, fitted


def correlation(a, b):
    if a.std() < 1e-10 or b.std() < 1e-10:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def aggregate():
    raw = pd.concat([pd.read_csv(p) for p in OUT.glob("seed_*/scores.csv")])
    scores = (
        raw.groupby(["seed", "condition", "decoder", "region", "target"])[
            ["rmse", "time_rmse", "skill"]
        ]
        .mean()
        .reset_index()
    )
    scores.to_csv(OUT / "seed_scores.csv", index=False)
    rows = []
    for (cond, decoder, region, target), s in scores.groupby(
        ["condition", "decoder", "region", "target"]
    ):
        if cond == "intact":
            continue
        base = scores[
            (scores.condition == "intact")
            & (scores.decoder == decoder)
            & (scores.region == region)
            & (scores.target == target)
        ].set_index("seed")
        v = s.set_index("seed")
        d = v.rmse - base.rmse
        if abs(d).max() < 1e-12:
            lo = hi = 0.0
            p = 1.0
        else:
            lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.sem())
            p = stats.ttest_1samp(d, 0).pvalue
        rows.append(
            dict(
                condition=cond,
                decoder=decoder,
                region=region,
                target=target,
                intact_rmse=base.rmse.mean(),
                intervention_rmse=v.rmse.mean(),
                delta_rmse=d.mean(),
                ci_low=lo,
                ci_high=hi,
                p=p,
                intact_skill=base.skill.mean(),
                intervention_skill=v.skill.mean(),
            )
        )
    a = pd.DataFrame(rows)
    a["primary"] = (
        (a.decoder == "refit")
        & (a.target == "applied_speed")
        & (a.region == a.condition.map(PRIMARY))
    )
    a["p_holm_primary"] = np.nan
    mask = a.primary
    a.loc[mask, "p_holm_primary"] = holm(a.loc[mask, "p"])
    a["p_holm_all"] = holm(a.p)
    a.to_csv(OUT / "paired_summary.csv", index=False)
    colors = dict(VIS="#348abd", HPC="#8953a3", BG="#33976b", MOTOR="#df8624")
    conds = ["intact", *PATHS]
    labels = ["Intact", *[k.replace("_to_", "→") for k in PATHS]]
    fig, axs = plt.subplots(2, 2, figsize=(15, 9), layout="constrained")
    for col, target in enumerate(["applied_speed", "issued_command"]):
        for row, metric in enumerate(["rmse", "skill"]):
            ax = axs[row, col]
            for j, region in enumerate(REGIONS):
                w = scores[
                    (scores.decoder == "refit")
                    & (scores.target == target)
                    & (scores.region == region)
                ].pivot(index="seed", columns="condition", values=metric)[conds]
                ax.errorbar(
                    np.arange(7) + (j - 1.5) * 0.035,
                    w.mean(),
                    yerr=stats.t.ppf(0.975, 9) * w.sem(),
                    fmt="o--",
                    color=colors[region],
                    capsize=2,
                    label=region,
                    lw=1.4,
                    ms=4,
                )
            if metric == "rmse":
                base = scores[
                    (scores.condition == "intact")
                    & (scores.decoder == "refit")
                    & (scores.target == target)
                    & (scores.region == "VIS")
                ].time_rmse.mean()
                ax.axhline(base, color="0.4", ls=":", label="Time-only RMSE")
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(0, color="0.5", ls=":")
                ax.set_ylim(top=1)
            ax.set(
                title=(
                    "Applied wheel speed at observation"
                    if col == 0
                    else "Issued command at this step"
                )
                if row == 0
                else "Skill beyond the time-only baseline",
                ylabel="RMSE (cm/step)" if row == 0 else "1 − MSE / time-only MSE",
                xticks=range(7),
                xticklabels=labels,
            )
            ax.tick_params(axis="x", rotation=30)
            ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].legend(frameon=False, ncol=3, fontsize=9)
    fig.suptitle(
        "Within-gain velocity decoding · refitted decoders · 10 frozen seeds\nIdentical trajectory replay; three donor assignments; mean ± 95% CI across seeds",
        fontsize=13,
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"velocity_decoding.{ext}", dpi=200)
    plt.close(fig)
    s = a[a.primary].set_index("condition").loc[list(PRIMARY)]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.errorbar(
        range(5),
        s.delta_rmse,
        yerr=[s.delta_rmse - s.ci_low, s.ci_high - s.delta_rmse],
        fmt="o",
        color="#485568",
        capsize=5,
    )
    ax.axhline(0, color="0.6", lw=1)
    ax.set(
        xticks=range(5),
        xticklabels=[
            k.replace("_to_", "→") + "\n" + PRIMARY[k] + " readout" for k in PRIMARY
        ],
        ylabel="Change in applied-speed RMSE (cm/step)",
        title="Primary pathway effects · refitted decoding\nPaired 95% intervals across 10 seeds; positive = worse",
    )
    ax.spines[["top", "right"]].set_visible(False)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"primary_velocity_effects.{ext}", dpi=220)
    print(a[a.primary].to_string(index=False), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    protocol = dict(
        seeds=list(range(18, 28)),
        episodes=600,
        donor_assignments=3,
        pathways=PATHS,
        primary=PRIMARY,
        target="Applied wheel speed at observation t is applied_action*dwell_gate during the completed t-1 interval, zero at t0. Separate issued-command target is a[t] from the native intact trajectory. Motor efference-copy input remains the prior command a[t-1], through the native delay queue. Targets and trajectory fixed across interventions.",
        replay="Frozen learned_only intact networks, update1600, sensory delay3. 600 native recipients and600 independent intact donors. Replace one emitted pathway before native delay; all other state dynamics evolve freely. Replay recorded observations, reward tags/outcomes and commands; changed motor output cannot alter the trajectory. VIS->BG learned context only, reward tag preserved.",
        matching="Three donor assignments, matching same gain category plus session gain, mean issued speed and SD. Sample among5 nearest candidates. Do not match moment-to-moment speed. Separate donor train/test pools. Save issued/applied mismatch RMS and speed fluctuation correlations after removing per-gain time means (train/test pools separately).",
        decoding="Whole-session70/30 split gain-stratified; low<.85 and high>=1.15 decoded within gain. Corridor observations only, exclude t<10. Per gain/condition, subtract training-session time means from neural activity and targets, fit StandardScaler and ridge(alpha=.01*n_valid_frames) on residuals, restore target time mean. Training-only target SD scaling. Require >=10 training sessions per time bin. Equal test-session weights for MSE; compute RMSE and skill over time-only baseline, average low/high scores. Refit primary; intact scaler/means/coefficients transferred for supplementary fixed decoder.",
        inference="Average donor assignments within each seed. Primary5 tests: applied-speed RMSE, refitted decoder, receiving module. Paired t-tests across10 seeds; Holm5. Sixth HPC->VIS and command/fixed/other readouts exploratory. Also Holm across all96 tests; pointwise95% CIs. Issued-command decoding from MOTOR partly reads its own command-generating state, not an independent velocity estimate.",
        source_sha256={
            str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in [
                __file__,
                "four_module_network/position_communication.py",
                "four_module_network/tdas.py",
                "four_module_network/hpc_input_ablation.py",
            ]
        },
    )
    pp = OUT / "protocol.json"
    if pp.exists():
        assert json.loads(pp.read_text()) == protocol
    else:
        pp.write_text(json.dumps(protocol, indent=2))
    for seed in range(18, 28):
        out = OUT / f"seed_{seed}"
        out.mkdir(exist_ok=True)
        if (out / "complete.json").exists():
            continue
        path = Path(
            f"artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600/seed_{seed}/update_1600/checkpoint.pt"
        )
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = training_runtime("learned_only")
        m.DEVICE = torch.device("cpu")
        c = m.config_from_checkpoint(ck)
        assert (
            m._cache_matches(ck, c)
            and not c.lesion_hpc
            and c.updates == 1600
            and c.sensory_delay == 3
        )
        m.set_seed(seed + 200000)
        m.VIS_W, m.VIS_B = m.make_visual_detector_bank(c)
        nets = [
            m.PredictiveVisHpc(c, c.n_visual_feature_units + 2),
            m.BasalGanglia(c),
            m.MotorPolicy(c, c.n_visual_feature_units + 2),
        ]
        for net, key in zip(nets, ["representation", "bg", "motor"]):
            net.load_state_dict(ck[key + "_state_dict"])
            net.eval().requires_grad_(False)
        ec = replace(c, eval_episodes=600)
        data, native = capture(m, nets, ec)
        intact, own, tags = run_replay(m, nets, ec, data, record=True)
        for region in REGIONS:
            np.testing.assert_array_equal(native[region], intact[region])
        for k in PATHS:
            sham, _, tag = run_replay(m, nets, ec, data, k, own[k])
            for region in REGIONS:
                np.testing.assert_array_equal(sham[region], intact[region])
            np.testing.assert_array_equal(tag, tags)
        dd, _ = capture(m, nets, replace(ec, seed=seed + 700000))
        _, donor, _ = run_replay(m, nets, ec, dd, record=True)
        train = split(data["gain"][:, 0], np.random.default_rng(seed + 600000))
        dt = split(dd["gain"][:, 0], np.random.default_rng(seed + 610000))
        base, models = decode(intact, data, train, ec)
        rows = [
            dict(seed=seed, condition="intact", assignment=-1, decoder=decoder, **r)
            for decoder in ["refit", "fixed"]
            for r in base
        ]
        matches = []

        # Diagnostic centering only; these residuals are not supplied to any decoder.
        def fluctuation(d, tr):
            x = d["applied_speed"].copy()
            groups = np.digitize(d["gain"][:, 0], [0.85, 1.15])
            for group in range(3):
                for part in [False, True]:
                    ix = (groups == group) & (tr == part)
                    x[ix] -= x[ix].mean(0)
            return x

        rfl = fluctuation(data, train)
        dfl = fluctuation(dd, dt)
        for assignment in range(3):
            ids, _, _ = matching(
                data,
                dd,
                train,
                dt,
                np.random.default_rng(seed + 630000 + assignment * 1000),
            )
            for i, j in enumerate(ids):
                use = (data["position"][i] < c.corridor_len) & (
                    np.arange(c.horizon) >= 10
                )
                matches.append(
                    dict(
                        assignment=assignment,
                        recipient=i,
                        donor=int(j),
                        train=bool(train[i]),
                        applied_speed_rms_difference=float(
                            np.sqrt(
                                np.mean(
                                    (
                                        data["applied_speed"][i, use]
                                        - dd["applied_speed"][j, use]
                                    )
                                    ** 2
                                )
                            )
                        ),
                        command_rms_difference=float(
                            np.sqrt(
                                np.mean(
                                    (data["commands"][i, use] - dd["commands"][j, use])
                                    ** 2
                                )
                            )
                        ),
                        speed_fluctuation_r=correlation(rfl[i, use], dfl[j, use]),
                    )
                )
            for k in PATHS:
                changed, _, tag = run_replay(m, nets, ec, data, k, donor[k][ids])
                np.testing.assert_array_equal(tag, tags)
                for decoder, fixed in [("refit", None), ("fixed", models)]:
                    result, _ = decode(changed, data, train, ec, fixed)
                    rows.extend(
                        dict(
                            seed=seed,
                            condition=k,
                            assignment=assignment,
                            decoder=decoder,
                            **r,
                        )
                        for r in result
                    )
            print(f"Seed {seed}: {assignment + 1}/3 assignments", flush=True)
        pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
        pd.DataFrame(matches).to_csv(out / "donor_matches.csv", index=False)
        pd.DataFrame(
            dict(session=np.arange(600), gain=data["gain"][:, 0], train=train)
        ).to_csv(out / "recipient_split.csv", index=False)
        (out / "complete.json").write_text(
            json.dumps(
                dict(
                    checkpoint=str(path.resolve()),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    native_replay_exact=True,
                    all_self_replacements_exact=True,
                    all_reward_tags_preserved=True,
                ),
                indent=2,
            )
        )
    aggregate()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
