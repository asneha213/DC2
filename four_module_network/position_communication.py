"""Frozen four-module matched-trajectory communication experiment.
python -m four_module_network.position_communication
No training, no manuscript mutation. See protocol.json for inference family.
"""

import argparse
from dataclasses import replace
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .hpc_input_ablation import training_runtime
from .vis_cross_gain_lesion import samples

REGIONS = ["VIS", "HPC", "BG", "MOTOR"]
PATHS = ["HPC_to_VIS", "VIS_to_HPC", "MOTOR_to_VIS", "MOTOR_to_HPC"]
PRIMARY = dict(
    HPC_to_VIS="VIS", VIS_to_HPC="HPC", MOTOR_to_VIS="VIS", MOTOR_to_HPC="HPC"
)


def capture(m, nets, c):
    """Native autonomous intact rollout, recording its already-delayed observations."""
    original = m.VariableGainCorridor
    records = []
    commands = []

    class Recorder(original):
        def step(self, a):
            records.append(self.observe())
            commands.append(a.copy())
            return super().step(a)

    m.VariableGainCorridor = Recorder
    try:
        ev = m.evaluate(*nets, c)
    finally:
        m.VariableGainCorridor = original
    data = {k: np.stack([r[k] for r in records], 1) for k in records[0]}
    data["commands"] = np.stack(commands, 1)
    return data, ev


@torch.inference_mode()
def replay(m, nets, c, data, replace_path=None, donor=None):
    """Same queue operations as representation_step/evaluate, with imposed actions.
    Replacement is at emission, before the unchanged physical transport queue.
    MOTOR hidden state evolves normally; its output does not drive the replay.
    """
    rep, bg, motor = nets
    n, T = data["commands"].shape
    V = rep.visual_dim
    hV = torch.zeros(n, c.vis_hidden)
    hH = torch.zeros(n, c.hpc_hidden)
    hB = torch.zeros(n, c.bg_hidden)
    hM = torch.zeros(n, c.motor_hidden)

    def queue(delay, width):
        return m.TensorDelayQueue(delay, (n, *width), m.DEVICE)

    qmv = queue(c.D_mv, (1,))
    qmh = queue(c.D_mh, (1,))
    qvh = queue(c.D_vh, (rep.vis_hpc_width,))
    qhv = queue(c.D_hv, (c.comm_dim,))
    qvm = queue(c.D_vm, (len(c.visual_horizons), V))
    qhm = queue(c.D_hm, (c.motor_context_dim,))
    qhb = queue(c.D_hb, (c.comm_dim,))
    qbm = queue(c.D_bm, (c.bg_motor_context_dim,))
    vb = m.VisBgChannel(c, n, m.DEVICE)
    outputs = {k: [] for k in REGIONS}
    emits = {k: [] for k in PATHS}
    command = torch.zeros(n, 1)
    delta = torch.zeros(n, 1)
    for t in range(T):
        visual = torch.from_numpy(data["visual"][:, t].copy())
        hV = rep.vis_rnn(torch.cat([visual, qmv.current(), qhv.current()], -1), hV)
        hH = rep.hpc_step(qmh.current(), qvh.current(), hH)
        vh = rep.vis_hpc_packet(hV, visual)
        hv = rep.hpc_message(rep.h_to_v, hH)
        emitted = {
            "HPC_to_VIS": hv,
            "VIS_to_HPC": vh[:, : c.comm_dim],
            "MOTOR_to_VIS": command,
            "MOTOR_to_HPC": command,
        }
        for k in PATHS:
            emits[k].append(emitted[k].numpy().copy())
        if replace_path:
            emitted[replace_path] = torch.from_numpy(donor[:, t].copy())
        # Fixed HPC input slots remain masked by the trained learned_only runtime.
        vh = torch.cat([emitted["VIS_to_HPC"], vh[:, c.comm_dim :]], -1)
        qvh.push(vh)
        qhv.push(emitted["HPC_to_VIS"])
        qvm.push(rep.v_to_motor(hV).view(n, len(c.visual_horizons), V))
        qhm.push(rep.hpc_message(rep.h_to_motor, hH))
        qhb.push(rep.hpc_message(rep.h_to_bg, hH))
        qmv.push(emitted["MOTOR_to_VIS"])
        qmh.push(emitted["MOTOR_to_HPC"])
        recv_vb, tag, _, _, _ = vb.step(
            rep,
            hV,
            torch.from_numpy(data["reward_tag"][:, t].copy()),
            torch.from_numpy(data["outcome"][:, t].copy()),
        )
        *_, bg_emit, hB = bg.step(qhb.delivered(), recv_vb, tag, hB)
        qbm.push(bg_emit)
        mo = torch.cat(
            [
                qvm.delivered().flatten(1),
                qhm.delivered(),
                qbm.delivered(),
                command,
                delta,
            ],
            -1,
        )
        _, _, _, hM = motor.step(mo, hM)
        for k, h in zip(REGIONS, [hV, hH, hB, hM]):
            outputs[k].append(h.numpy().copy())
        new = torch.from_numpy(data["commands"][:, t, None].copy())
        delta = new - command
        command = new
    return {k: np.stack(v, 1) for k, v in outputs.items()}, {
        k: np.stack(v, 1) for k, v in emits.items()
    }


def split(g, rng):
    train = np.zeros(len(g), bool)
    for lo, hi in [(0.5, 0.85), (0.85, 1.15), (1.15, 1.5001)]:
        ids = rng.permutation(np.where((g >= lo) & (g < hi))[0])
        train[ids[: int(0.7 * len(ids))]] = True
    return train


def matching(rec, don, train, dtrain, rng):
    def features(d):
        return np.column_stack(
            [d["gain"][:, 0], d["commands"].mean(1), d["commands"].std(1)]
        )

    a, b = features(rec), features(don)
    out = np.empty(len(a), int)
    ga = np.digitize(a[:, 0], [0.85, 1.15])
    gb = np.digitize(b[:, 0], [0.85, 1.15])
    for i in range(len(a)):
        ids = np.where((dtrain == train[i]) & (gb == ga[i]))[0]
        assert len(ids) >= 5
        cost = np.sum(((b[ids] - a[i]) / [0.05, 0.1, 0.05]) ** 2, axis=1)
        top = ids[np.argsort(cost)[:5]]
        out[i] = rng.choice(top)
    assert not set(out[train]) & set(out[~train])
    return out, a, b


def design(data, c, train, rng):
    (ep, t, bins), phase = samples(data["distance"], c)
    gain = data["gain"][:, 0]
    groups = {"low": gain[ep] < 0.85, "high": gain[ep] >= 1.15}
    chosen = {k: [] for k in groups}
    for b in range(int(np.ceil(c.corridor_len / 2.5))):
        ids = {
            k: np.where(train[ep] & mask & (bins == b))[0] for k, mask in groups.items()
        }
        n = min(map(len, ids.values()))
        assert n > 0, f"No training support at position bin {b}"
        for k in chosen:
            chosen[k].extend(rng.choice(ids[k], n, replace=False))
    chosen = {k: np.asarray(v, int) for k, v in chosen.items()}
    tests = {k: np.where(~train[ep] & mask)[0] for k, mask in groups.items()}
    for ids in tests.values():
        assert len(np.unique(bins[ids])) == int(np.ceil(c.corridor_len / 2.5))
    return ep, t, bins, phase[ep, t].astype(float), chosen, tests


def decode(states, dsg, models=None):
    ep, t, bins, y, chosen, tests = dsg
    rows = []
    fitted = {}
    for region in REGIONS:
        x = states[region][ep, t].astype(float)
        for source, ids in chosen.items():
            if models is None:
                scaler = StandardScaler().fit(x[ids])
                model = Ridge(alpha=0.01 * len(ids)).fit(
                    scaler.transform(x[ids]), y[ids]
                )
            else:
                scaler, model = models[region, source]
            fitted[region, source] = (scaler, model)
            for target, test in tests.items():
                error = model.predict(scaler.transform(x[test])) - y[test]
                bin_mse = [
                    np.mean(error[bins[test] == b] ** 2) for b in np.unique(bins[test])
                ]
                rows.append(
                    dict(
                        region=region,
                        train_gain=source,
                        test_gain=target,
                        metric="within_gain" if source == target else "cross_gain",
                        rmse_cm=float(np.sqrt(np.mean(bin_mse))),
                        n_train=len(ids),
                        n_test=len(test),
                    )
                )
    return rows, fitted


def holm(p):
    p = np.asarray(p)
    idx = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate(p[idx] * (len(p) - np.arange(len(p)))))
    out = np.empty(len(p))
    out[idx] = adj
    return out


def aggregate(out):
    raw = pd.concat(
        [pd.read_csv(p) for p in sorted(out.glob("seed_*/scores.csv"))],
        ignore_index=True,
    )
    # Average directions and donor assignments WITHIN seed before inference.
    scores = (
        raw.groupby(["seed", "condition", "decoder", "region", "metric"])
        .rmse_cm.mean()
        .reset_index()
    )
    scores.to_csv(out / "seed_scores.csv", index=False)
    rows = []
    for (condition, decoder, region, metric), sub in scores.groupby(
        ["condition", "decoder", "region", "metric"]
    ):
        if condition == "intact":
            continue
        base = (
            scores[
                (scores.condition == "intact")
                & (scores.decoder == decoder)
                & (scores.region == region)
                & (scores.metric == metric)
            ]
            .set_index("seed")
            .rmse_cm
        )
        s = sub.set_index("seed").rmse_cm
        delta = s - base
        lo, hi = stats.t.interval(
            0.95, len(s) - 1, loc=delta.mean(), scale=stats.sem(delta)
        )
        rows.append(
            dict(
                condition=condition,
                decoder=decoder,
                region=region,
                metric=metric,
                n_seeds=len(s),
                intact_rmse=base.mean(),
                intervention_rmse=s.mean(),
                delta_cm=delta.mean(),
                ci_low=lo,
                ci_high=hi,
                p=stats.ttest_rel(s, base).pvalue,
            )
        )
    summary = pd.DataFrame(rows)
    summary["primary"] = (
        (summary.decoder == "refit")
        & (summary.metric == "cross_gain")
        & (summary.region == summary.condition.map(PRIMARY))
    )
    summary["p_holm_primary"] = np.nan
    mask = summary.primary
    summary.loc[mask, "p_holm_primary"] = holm(summary.loc[mask, "p"])
    summary["p_holm_all"] = holm(summary.p)
    summary.to_csv(out / "paired_summary.csv", index=False)
    colors = dict(VIS="#348abd", HPC="#8953a3", BG="#33976b", MOTOR="#df8624")
    labels = ["Intact", "HPC→VIS", "VIS→HPC", "MOTOR→VIS", "MOTOR→HPC"]
    conditions = ["intact", *PATHS]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.1), layout="constrained")
    panels = [
        ("refit", "within_gain", "b  Within-gain · refitted decoder"),
        ("refit", "cross_gain", "c  Cross-gain · refitted decoder"),
        ("fixed", "cross_gain", "d  Cross-gain · intact decoder"),
    ]
    for ax, (decoder, metric, title) in zip(axs, panels):
        for j, region in enumerate(REGIONS):
            sub = scores[
                (scores.decoder == decoder)
                & (scores.metric == metric)
                & (scores.region == region)
            ]
            wide = sub.pivot(index="seed", columns="condition", values="rmse_cm")[
                conditions
            ]
            ax.errorbar(
                np.arange(5) + (j - 1.5) * 0.035,
                wide.mean(),
                yerr=stats.t.ppf(0.975, len(wide) - 1) * wide.sem(),
                fmt="o--",
                ms=4,
                lw=1.3,
                capsize=2,
                color=colors[region],
                label=region,
            )
        ax.set(
            title=title,
            ylabel="Position RMSE (cm)",
            xticks=range(5),
            xticklabels=labels,
            ylim=(0, None),
        )
        ax.tick_params(axis="x", rotation=35)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(frameon=False, ncol=2)
    fig.suptitle(
        f"Frozen networks · {scores.seed.nunique()} seeds · identical intact-trajectory replay\nTime-matched donor replacement; three assignments per seed; 95% intervals across seeds",
        fontsize=12,
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(out / f"position_communication_6b_d.{ext}", dpi=200)
    plt.close(fig)
    fig, axs = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
    for row, decoder in enumerate(["refit", "fixed"]):
        for col, region in enumerate(REGIONS):
            ax = axs[row, col]
            sub = (
                summary[
                    (summary.decoder == decoder)
                    & (summary.region == region)
                    & (summary.metric == "cross_gain")
                ]
                .set_index("condition")
                .loc[PATHS]
            )
            ax.errorbar(
                range(4),
                sub.delta_cm,
                yerr=[sub.delta_cm - sub.ci_low, sub.ci_high - sub.delta_cm],
                fmt="o--",
                color=colors[region],
                capsize=3,
            )
            ax.axhline(0, color="0.6", lw=1)
            ax.set(
                title=f"{region} · {decoder}",
                ylabel="Δ cross-gain RMSE (cm)",
                xticks=range(4),
                xticklabels=labels[1:],
            )
            ax.tick_params(axis="x", rotation=40)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Paired effects of message replacement · positive = worse decoding\n95% paired t intervals across training seeds; intervals are not multiplicity-adjusted",
        fontsize=12,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"paired_cross_gain_effects.{ext}", dpi=200)
    plt.close(fig)
    print(summary[summary.primary].to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(18, 28)))
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument(
        "--out",
        type=Path,
        default=Path(
            "artifacts/four_module_network/position_communication_sensory3_10seeds"
        ),
    )
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        return aggregate(args.out)
    torch.set_num_threads(1)
    protocol = dict(
        seeds=args.seeds,
        episodes=args.episodes,
        donor_assignments=3,
        pathways=PATHS,
        primary_readouts=PRIMARY,
        method="600 autonomous intact recipient sessions and 600 separate intact donor sessions per seed. Replay recorded sensory observations, reward tags, outcomes, prior commands and command changes. Recurrent states free to evolve; MOTOR output has no effect on replay. Replace one emitted pathway before native queues. VIS->HPC replaces only learned 24D; fixed slots remain masked.",
        matching="Donors sampled from five nearest sessions by gain/0.05, mean issued speed/0.1 and SD issued speed/0.05 Euclidean distance; same gain category and separate train/test donor pools; no position used. Three assignments with replacement; donor trajectories remain intact in time. Matching may preserve position correlations; mismatch diagnostic saved.",
        decoding="Whole-session 70/30 gain-stratified split. Position bins 2.5 cm, one observation nearest each bin center per lap. Equal training count per bin across low(<.85) and high(>=1.15) gain. Ridge alpha=.01*n with training-only StandardScaler. Refit separately in each condition or hold both intact scaler and ridge fixed. Equal-bin MSE then sqrt, average gain directions. All regions. Same splits/samples across conditions.",
        inference="Average donor assignments and gain directions within seed. Two-sided paired t-tests and 95% t CIs across 10 seeds. Primary family: four receiving-module, cross-gain, refitted-decoder effects; Holm correction. Other effects exploratory; p_holm_all additionally corrects all 64 tests. No behavioral inference from imposed replay.",
        source_sha256={
            str(Path(f)): hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in [
                __file__,
                "four_module_network/tdas.py",
                "four_module_network/hpc_input_ablation.py",
                "four_module_network/vis_cross_gain_lesion.py",
            ]
        },
    )
    pp = args.out / "protocol.json"
    if pp.exists():
        assert json.loads(pp.read_text()) == protocol, (
            "Protocol changed: use a new output directory"
        )
    else:
        pp.write_text(json.dumps(protocol, indent=2))
    for seed in args.seeds:
        out = args.out / f"seed_{seed}"
        out.mkdir(exist_ok=True)
        if (out / "complete.json").exists():
            print("Cached", seed, flush=True)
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
            and c.sensory_delay == 3
            and c.updates == 1600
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
        ec = replace(c, eval_episodes=args.episodes)
        recipient, native = capture(m, nets, ec)
        intact, own = replay(m, nets, ec, recipient)
        checks = {}
        for region in REGIONS:
            checks["native_replay_max_abs_" + region] = float(
                abs(native[region] - intact[region]).max()
            )
            np.testing.assert_allclose(
                native[region], intact[region], atol=1e-6, rtol=1e-6
            )
        # Every path self-replacement must be exactly inert, including startup/delays.
        for path_name in PATHS:
            sham, _ = replay(m, nets, ec, recipient, path_name, own[path_name])
            for region in REGIONS:
                np.testing.assert_array_equal(sham[region], intact[region])
        del sham, native
        donor_data, _ = capture(m, nets, replace(ec, seed=seed + 700000))
        _, donor_emits = replay(m, nets, ec, donor_data)
        train = split(recipient["gain"][:, 0], np.random.default_rng(seed + 600000))
        dtrain = split(donor_data["gain"][:, 0], np.random.default_rng(seed + 610000))
        dsg = design(recipient, ec, train, np.random.default_rng(seed + 620000))
        rows, models = decode(intact, dsg)
        result = [
            dict(seed=seed, condition="intact", decoder=decoder, assignment=-1, **r)
            for decoder in ["refit", "fixed"]
            for r in rows
        ]
        pd.DataFrame(
            dict(
                session=np.arange(args.episodes),
                train=train,
                gain=recipient["gain"][:, 0],
            )
        ).to_csv(out / "recipient_split.csv", index=False)
        pd.DataFrame(
            dict(
                session=np.arange(args.episodes),
                train=dtrain,
                gain=donor_data["gain"][:, 0],
            )
        ).to_csv(out / "donor_split.csv", index=False)
        matches = []
        for assignment in range(3):
            ids, a, b = matching(
                recipient,
                donor_data,
                train,
                dtrain,
                np.random.default_rng(seed + 630000 + assignment * 1000),
            )
            for i, j in enumerate(ids):
                matches.append(
                    dict(
                        assignment=assignment,
                        recipient=i,
                        donor=j,
                        train=bool(train[i]),
                        gain_difference=b[j, 0] - a[i, 0],
                        mean_speed_difference=b[j, 1] - a[i, 1],
                        speed_sd_difference=b[j, 2] - a[i, 2],
                        position_mae=float(
                            abs(
                                recipient["position"][i] - donor_data["position"][j]
                            ).mean()
                        ),
                    )
                )
            for path_name in PATHS:
                changed, _ = replay(
                    m, nets, ec, recipient, path_name, donor_emits[path_name][ids]
                )
                for decoder, fixed in [("refit", None), ("fixed", models)]:
                    decoded, _ = decode(changed, dsg, fixed)
                    result.extend(
                        dict(
                            seed=seed,
                            condition=path_name,
                            decoder=decoder,
                            assignment=assignment,
                            **r,
                        )
                        for r in decoded
                    )
            print(
                f"Seed {seed}: donor assignment {assignment + 1}/3 complete", flush=True
            )
        pd.DataFrame(result).to_csv(out / "scores.csv", index=False)
        pd.DataFrame(matches).to_csv(out / "donor_matches.csv", index=False)
        checks.update(
            checkpoint=str(path.resolve()),
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            self_replacement="All four pathways bitwise identical in all four modules",
            sensory_delay=c.sensory_delay,
            delay_config={
                k: getattr(c, k)
                for k in [
                    "D_vh",
                    "D_hv",
                    "D_mv",
                    "D_mh",
                    "D_vm",
                    "D_hm",
                    "D_hb",
                    "D_vb",
                    "D_bm",
                    "actuator_delay",
                ]
            },
        )
        (out / "complete.json").write_text(json.dumps(checks, indent=2))
    aggregate(args.out)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
