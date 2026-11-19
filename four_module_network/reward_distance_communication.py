"""Frozen pathway replacement: first-approach reward-distance decoding.
python -m four_module_network.reward_distance_communication
"""

import json, hashlib
from pathlib import Path
from dataclasses import replace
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
from .position_communication import capture, replay, split, matching, holm, REGIONS
from .vis_cross_gain_lesion import samples

OUT = Path(
    "artifacts/four_module_network/reward_distance_communication_sensory3_10seeds"
)
PATHS = ["HPC_to_BG", "VIS_to_BG", "BG_to_MOTOR", "HPC_to_MOTOR", "VIS_to_MOTOR"]
PRIMARY = {
    "HPC_to_BG": "BG",
    "VIS_to_BG": "BG",
    "BG_to_MOTOR": "MOTOR",
    "HPC_to_MOTOR": "MOTOR",
}


def run_replay(m, nets, c, data, path=None, trace=None, record=False):
    rep, bg, _ = nets
    heads = {
        "HPC_to_BG": rep.h_to_bg,
        "VIS_to_BG": rep.v_to_bg,
        "BG_to_MOTOR": bg.to_motor,
        "HPC_to_MOTOR": rep.h_to_motor,
        "VIS_to_MOTOR": rep.v_to_motor,
    }
    handles = []
    emits = {k: [] for k in PATHS}
    tags = []

    def recorder(k):
        def hook(module, args, out):
            emits[k].append(out.detach().numpy().copy())

        return hook

    def substitute():
        t = 0

        def hook(module, args, out):
            nonlocal t
            value = torch.from_numpy(trace[:, t].copy())
            assert value.shape == out.shape
            t += 1
            return value

        return hook

    def tag_hook(module, args):
        tags.append(args[0][:, -1].detach().numpy().copy())

    try:
        if record:
            handles.extend(heads[k].register_forward_hook(recorder(k)) for k in PATHS)
        if path:
            handles.append(heads[path].register_forward_hook(substitute()))
        handles.append(bg.gru.register_forward_pre_hook(tag_hook))
        states, _ = replay(m, nets, c, data)
    finally:
        for h in handles:
            h.remove()
    return (
        states,
        {k: np.stack(v, 1) for k, v in emits.items()} if record else None,
        np.stack(tags, 1),
    )


def design(data, c, train, rng):
    (ep, t, bins), phase = samples(data["distance"], c)
    keep = data["distance"][ep, t] < c.reward_pos
    ep, t, bins = ep[keep], t[keep], bins[keep]
    position = phase[ep, t].astype(float)
    assert (position < c.reward_pos).all() and (data["reward_tag"][ep, t] == 0).all()
    y = np.column_stack([c.reward_pos - position, position])
    gain = data["gain"][:, 0]
    groups = {"low": gain[ep] < 0.85, "high": gain[ep] >= 1.15}
    chosen = {k: [] for k in groups}
    tests = {}
    for b in range(int(np.ceil(c.reward_pos / 2.5))):
        ids = {
            k: np.where(train[ep] & mask & (bins == b))[0] for k, mask in groups.items()
        }
        n = min(map(len, ids.values()))
        assert n > 0
        for k in chosen:
            chosen[k].extend(rng.choice(ids[k], n, replace=False))
    for k in chosen:
        chosen[k] = np.asarray(chosen[k], int)
        tests[k] = np.where(~train[ep] & groups[k])[0]
        assert len(np.unique(bins[tests[k]])) == int(np.ceil(c.reward_pos / 2.5))
    return ep, t, bins, y, chosen, tests


def decode(states, dsg, models=None):
    ep, t, bins, y, chosen, tests = dsg
    rows = []
    fitted = {}
    for region in REGIONS:
        x = states[region][ep, t].astype(float)
        for gain, ids in chosen.items():
            if models is None:
                scaler = StandardScaler().fit(x[ids])
                model = Ridge(alpha=0.01 * len(ids)).fit(
                    scaler.transform(x[ids]), y[ids]
                )
            else:
                scaler, model = models[region, gain]
            fitted[region, gain] = (scaler, model)
            test = tests[gain]
            error = model.predict(scaler.transform(x[test])) - y[test]
            # On this first approach distance=75-position exactly; RMSE must agree.
            np.testing.assert_allclose(error[:, 0], -error[:, 1], atol=1e-8, rtol=1e-8)
            rmse = np.sqrt(
                np.mean(
                    [
                        np.mean(error[bins[test] == b] ** 2, axis=0)
                        for b in np.unique(bins[test])
                    ],
                    axis=0,
                )
            )
            for j, target in enumerate(["reward_distance", "position"]):
                rows.append(
                    dict(
                        region=region,
                        gain=gain,
                        target=target,
                        rmse_cm=rmse[j],
                        n_train=len(ids),
                        n_test=len(test),
                    )
                )
    return rows, fitted


def aggregate():
    raw = pd.concat(
        [pd.read_csv(p) for p in OUT.glob("seed_*/scores.csv")], ignore_index=True
    )
    scores = (
        raw.groupby(["seed", "condition", "decoder", "region", "target"])
        .rmse_cm.mean()
        .reset_index()
    )
    scores.to_csv(OUT / "seed_scores.csv", index=False)
    rows = []
    for (condition, decoder, region), s in scores[
        scores.target == "reward_distance"
    ].groupby(["condition", "decoder", "region"]):
        if condition == "intact":
            continue
        base = (
            scores[
                (scores.condition == "intact")
                & (scores.decoder == decoder)
                & (scores.region == region)
                & (scores.target == "reward_distance")
            ]
            .set_index("seed")
            .rmse_cm
        )
        x = s.set_index("seed").rmse_cm
        d = x - base
        if np.max(abs(d)) < 1e-10:
            lo = hi = 0.0
            pv = 1.0
        else:
            lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.sem())
            pv = stats.ttest_1samp(d, 0).pvalue
        rows.append(
            dict(
                condition=condition,
                decoder=decoder,
                region=region,
                intact_rmse=base.mean(),
                intervention_rmse=x.mean(),
                delta_cm=d.mean(),
                ci_low=lo,
                ci_high=hi,
                p=pv,
                n_seeds=len(d),
            )
        )
    summary = pd.DataFrame(rows)
    summary["primary"] = (summary.decoder == "refit") & (
        summary.region == summary.condition.map(PRIMARY)
    )
    summary["p_holm_primary"] = np.nan
    mask = summary.primary
    summary.loc[mask, "p_holm_primary"] = holm(summary.loc[mask, "p"])
    summary["p_holm_all"] = holm(summary.p)
    summary.to_csv(OUT / "paired_summary.csv", index=False)
    colors = dict(VIS="#348abd", HPC="#8953a3", BG="#33976b", MOTOR="#df8624")
    labels = ["Intact", "HPC→BG", "VIS→BG", "BG→MOTOR", "HPC→MOTOR", "VIS→MOTOR"]
    conds = ["intact", *PATHS]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.4), layout="constrained")
    for ax, decoder, title in zip(
        axs, ["refit", "fixed"], ["Refitted decoder", "Intact-trained decoder"]
    ):
        for j, region in enumerate(REGIONS):
            w = scores[
                (scores.target == "reward_distance")
                & (scores.decoder == decoder)
                & (scores.region == region)
            ].pivot(index="seed", columns="condition", values="rmse_cm")[conds]
            ax.errorbar(
                np.arange(6) + (j - 1.5) * 0.035,
                w.mean(),
                yerr=stats.t.ppf(0.975, len(w) - 1) * w.sem(),
                fmt="o--",
                color=colors[region],
                capsize=3,
                ms=5,
                label=region,
            )
        ax.set(
            title=title,
            ylabel="Distance-to-reward RMSE (cm)",
            xticks=range(6),
            xticklabels=labels,
            ylim=(0, None),
        )
        ax.tick_params(axis="x", rotation=30)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(frameon=False, ncol=2)
    fig.suptitle(
        "Within-gain decoding before the first reward crossing · 10 seeds\nIdentical trajectory replay; mean ± 95% CI across seeds; position RMSE is identical",
        fontsize=12,
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"reward_distance_decoding.{ext}", dpi=220)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, region in zip(axs, ["BG", "MOTOR"]):
        s = (
            summary[(summary.region == region) & (summary.decoder == "refit")]
            .set_index("condition")
            .loc[PATHS]
        )
        ax.errorbar(
            range(5),
            s.delta_cm,
            yerr=[s.delta_cm - s.ci_low, s.ci_high - s.delta_cm],
            fmt="o--",
            color=colors[region],
            capsize=4,
        )
        ax.axhline(0, color="0.6", lw=1)
        ax.set(
            title=region,
            ylabel="Change in RMSE (cm)",
            xticks=range(5),
            xticklabels=labels[1:],
        )
        ax.tick_params(axis="x", rotation=30)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Refitted decoding · paired intervention effects\nPositive = worse distance decoding; pointwise 95% paired confidence intervals",
        fontsize=12,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"paired_reward_distance_effects.{ext}", dpi=220)
    plt.close(fig)
    print(summary[summary.primary].to_string(index=False), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    protocol = dict(
        seeds=list(range(18, 28)),
        episodes=600,
        donor_assignments=3,
        pathways=PATHS,
        primary=PRIMARY,
        target="75 cm minus current position on the FIRST approach only: absolute distance <75 cm. No observation at or after the first reward-site crossing. Consequently no previous reward outcomes in the recipient history. Position is decoded on exactly the same samples as a mathematical-equivalence control.",
        replay="Frozen intact learned-only networks, update1600, sensory delay3. Capture600 native recipient sessions and600 independent intact donors per seed. Replay recorded inputs and actions; motor outputs cannot alter trajectory. Hook one learned output head before native queue. VIS->BG changes learned context only; recipient reward tag and outcome untouched.",
        donors="Same gain category, nearest5 by gain/0.05, mean issued speed/0.1 and SD/0.05; three assignments. Separate recipient/donor sessions; donor training and test pools disjoint. No position matching. Donors may have different reward-crossing times; this is an information-mismatch intervention, not selective deletion of a pure reward signal.",
        decoding="Within-gain low<.85 and high>=1.15, 70/30 session split, same sessions and samples across conditions. One sample nearest center per 2.5cm bin/lap, first approach only. Equal low/high training counts per bin. StandardScaler and ridge alpha=.01*n fit only on training. Equal-bin MSE then sqrt; average two within-gain RMSEs. Refit or transfer intact scaler/model. Distance and position jointly decoded; errors verified equal/opposite.",
        inference="Average gain directions and donor assignments within seed. Paired t-tests across10 seeds. Four prespecified receiving-module refit effects with Holm correction. Fifth VIS->MOTOR and other readouts exploratory; also Holm correction across all40 nonredundant tests. Position and reward distance are mathematically redundant, not two independent endpoints.",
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
        rec, native = capture(m, nets, ec)
        intact, own, tags = run_replay(m, nets, ec, rec, record=True)
        for region in REGIONS:
            np.testing.assert_array_equal(intact[region], native[region])
        for k in PATHS:
            sham, _, st = run_replay(m, nets, ec, rec, k, own[k])
            for region in REGIONS:
                np.testing.assert_array_equal(intact[region], sham[region])
            np.testing.assert_array_equal(st, tags)
        dd, _ = capture(m, nets, replace(ec, seed=seed + 700000))
        _, emits, _ = run_replay(m, nets, ec, dd, record=True)
        train = split(rec["gain"][:, 0], np.random.default_rng(seed + 600000))
        dtrain = split(dd["gain"][:, 0], np.random.default_rng(seed + 610000))
        dsg = design(rec, ec, train, np.random.default_rng(seed + 620000))
        base, models = decode(intact, dsg)
        rows = [
            dict(seed=seed, condition="intact", decoder=decoder, assignment=-1, **r)
            for decoder in ["refit", "fixed"]
            for r in base
        ]
        matchrows = []
        for assignment in range(3):
            ids, a, b = matching(
                rec,
                dd,
                train,
                dtrain,
                np.random.default_rng(seed + 630000 + 1000 * assignment),
            )
            matchrows.extend(
                dict(
                    assignment=assignment,
                    recipient=i,
                    donor=int(j),
                    train=bool(train[i]),
                )
                for i, j in enumerate(ids)
            )
            for k in PATHS:
                states, _, actual_tags = run_replay(m, nets, ec, rec, k, emits[k][ids])
                np.testing.assert_array_equal(actual_tags, tags)
                # Downstream interventions cannot affect upstream VIS/HPC in imposed replay.
                for region in ["VIS", "HPC"]:
                    np.testing.assert_array_equal(states[region], intact[region])
                for decoder, fixed in [("refit", None), ("fixed", models)]:
                    result, _ = decode(states, dsg, fixed)
                    rows.extend(
                        dict(
                            seed=seed,
                            condition=k,
                            decoder=decoder,
                            assignment=assignment,
                            **r,
                        )
                        for r in result
                    )
            print(f"Seed {seed}: {assignment + 1}/3 donor assignments", flush=True)
        pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
        pd.DataFrame(matchrows).to_csv(out / "donor_matches.csv", index=False)
        pd.DataFrame(
            dict(session=np.arange(600), gain=rec["gain"][:, 0], train=train)
        ).to_csv(out / "recipient_split.csv", index=False)
        (out / "complete.json").write_text(
            json.dumps(
                dict(
                    checkpoint=str(path.resolve()),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    native_replay_exact=True,
                    self_replacement_all_paths_exact=True,
                    reward_tags_unchanged=True,
                    upstream_states_unchanged=True,
                    reward_distance_position_errors_equal=True,
                    first_approach_samples=len(dsg[0]),
                ),
                indent=2,
            )
        )
    aggregate()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
