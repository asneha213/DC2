"""Acute pathway replacement in the frozen main model.

Run: python -m four_module_network._support.causal_communication
Independent intact donor sessions supply complete, time-aligned message traces.
Intervention hooks replace only a selected output head before its existing delay
queue. All feedback and other pathways evolve naturally. Decoders are refit per
condition with nested session-held-out validation (not frozen readout transfer).
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from four_module_network import tdas as m
from four_module_network._support import _decoding as decoding
from four_module_network._paths import RESULTS
from four_module_network._paths import ARTIFACTS

PATHWAYS = ("VIS_to_MOTOR", "HPC_to_MOTOR", "HPC_to_BG", "BG_to_MOTOR")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def collect(networks, cfg, replacement=None, record=False):
    """Use the unchanged evaluator; scoped hooks preserve native transport delays."""
    rep, bg, motor = networks
    heads = dict(
        zip(PATHWAYS, (rep.v_to_motor, rep.h_to_motor, rep.h_to_bg, bg.to_motor))
    )
    emitted = {key: [] for key in PATHWAYS}
    handles, infos, rewards, speeds = [], [], [], []
    original = m.VariableGainCorridor

    class RecordedEnvironment(original):
        def step(self, action):
            moving = self.t >= self.dwell
            obs, reward, done, info = super().step(action)
            infos.append(info)
            rewards.append(reward.copy())
            speeds.append(info["applied_action"] * moving)
            return obs, reward, done, info

    def recorder(key):
        def hook(module, inputs, output):
            emitted[key].append(output.detach().clone())

        return hook

    def replacer(trace):
        cursor = 0

        def hook(module, inputs, output):
            nonlocal cursor
            value = trace[cursor]
            assert value.shape == output.shape
            cursor += 1
            return value

        return hook

    try:
        if record:
            handles.extend(
                head.register_forward_hook(recorder(key)) for key, head in heads.items()
            )
        if replacement:
            handles.extend(
                heads[key].register_forward_hook(replacer(trace))
                for key, trace in replacement.items()
            )
        m.VariableGainCorridor = RecordedEnvironment
        ev = m.evaluate(*networks, cfg)
    finally:
        m.VariableGainCorridor = original
        for handle in handles:
            handle.remove()
    ev["speed"] = np.stack(speeds, 1)
    ev["wheel_distance"] = np.cumsum(np.pad(ev["speed"][:, :-1], ((0, 0), (1, 0))), 1)
    ev["reward_proximity"] = np.remainder(
        cfg.reward_pos - ev["pos"], cfg.corridor_len + cfg.blank_length_cm
    )
    ev["reward_event"] = np.pad(
        np.stack([i["reward_event"] for i in infos], 1)[:, :-1], ((0, 0), (1, 0))
    )
    crossing = np.stack([i["reward_site_crossing"] for i in infos], 1).astype(bool)

    # Session means avoid treating repeated frames/crossings as independent samples.
    def mean_mask(mask):
        return np.divide(
            (ev["speed"] * mask).sum(1),
            mask.sum(1),
            out=np.full(len(mask), np.nan),
            where=mask.sum(1) > 0,
        )

    approach = (ev["pos"] >= cfg.reward_pos - 10) & (ev["pos"] < cfg.reward_pos)
    upstream = (ev["pos"] >= cfg.reward_pos - 30) & (ev["pos"] < cfg.reward_pos - 20)
    frame = pd.DataFrame(
        dict(
            session=np.arange(cfg.eval_episodes),
            task_return=np.stack(rewards, 1).sum(1),
            distance_cm=infos[-1]["distance"],
            completion=infos[-1]["end_crossed"].astype(float),
            reward_crossings=infos[-1]["reward_opportunity_count"],
            rewards_delivered=infos[-1]["reward_count"],
            crossing_speed=mean_mask(crossing),
            approach_speed=mean_mask(approach),
            upstream_speed=mean_mask(upstream),
            slowing=mean_mask(upstream) - mean_mask(approach),
        )
    )
    return (
        ev,
        frame,
        {key: torch.stack(value) for key, value in emitted.items()} if record else None,
    )


def summarize(frames, seed):
    rng = np.random.default_rng(seed)
    n = len(frames["intact"])
    boot = rng.integers(n, size=(2000, n))
    rows = []
    for condition, frame in frames.items():
        for metric in frame.columns.drop("session"):
            values = frame[metric].to_numpy(float)
            delta = values - frames["intact"][metric].to_numpy(float)
            lo, hi = np.nanquantile(np.nanmean(values[boot], 1), [0.025, 0.975])
            dlo, dhi = np.nanquantile(np.nanmean(delta[boot], 1), [0.025, 0.975])
            rows.append(
                dict(
                    condition=condition,
                    metric=metric,
                    mean=np.nanmean(values),
                    ci_low=lo,
                    ci_high=hi,
                    delta=np.nanmean(delta),
                    delta_ci_low=dlo,
                    delta_ci_high=dhi,
                    n_valid=int(np.isfinite(values).sum()),
                    n_paired=int(np.isfinite(delta).sum()),
                )
            )
    return pd.DataFrame(rows)


def plot_crossing_speed(out, summary):
    """Absolute crossing speed and paired differences for every intervention."""
    conditions = ["intact", *PATHWAYS]
    labels = ["Intact", "VIS→MOTOR", "HPC→MOTOR", "HPC→BG", "BG→MOTOR"]
    data = (
        summary[summary.metric == "crossing_speed"]
        .set_index("condition")
        .loc[conditions]
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    colors = ["#485568", "#4292c6", "#41ab5d", "#e29750", "#cb5353"]
    ax = axes[0]
    ax.bar(np.arange(5), data["mean"], color=colors, width=0.65)
    ax.errorbar(
        np.arange(5),
        data["mean"],
        yerr=[data["mean"] - data.ci_low, data.ci_high - data["mean"]],
        fmt="none",
        color="black",
        capsize=4,
    )
    for i, row in enumerate(data.itertuples()):
        ax.text(i, row.ci_high + 0.025, f"{row.mean:.3f}", ha="center", fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Applied wheel speed (cm/step)")
    ax.set_title("Speed when crossing the 75 cm reward site\nLower = slower crossing")
    ax.set_xticks(np.arange(5), labels, rotation=30, ha="right")
    ax = axes[1]
    changes = data.iloc[1:]
    for i, row in enumerate(changes.itertuples()):
        ax.errorbar(
            row.delta,
            i,
            xerr=[[row.delta - row.delta_ci_low], [row.delta_ci_high - row.delta]],
            fmt="o",
            color=colors[i + 1],
            capsize=4,
            markersize=7,
        )
        ax.text(
            row.delta_ci_high + 0.01, i, f"+{row.delta:.3f}", va="center", fontsize=10
        )
    ax.axvline(0, color="#485568", lw=1, linestyle="--")
    ax.set_xlim(-0.025, 0.53)
    ax.set_yticks(np.arange(4), labels[1:])
    ax.invert_yaxis()
    ax.set_xlabel("Change versus intact (cm/step)")
    ax.set_title("Paired comparisons with intact\nPositive = faster crossing")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    n = int(data.iloc[0].n_valid)
    fig.suptitle(
        f"Frozen main model • {n} sessions per condition\nSession means; error bars: bootstrap 95% confidence intervals",
        fontsize=12,
    )
    fig.savefig(out / "reward_crossing_speed.png", dpi=180)
    fig.savefig(out / "reward_crossing_speed.pdf")
    data.to_csv(out / "reward_crossing_speed.csv")
    plt.close(fig)


def plot(out, summary, scores):
    conditions = ["intact", *PATHWAYS]
    labels = ["Intact", "VIS→MOTOR", "HPC→MOTOR", "HPC→BG", "BG→MOTOR"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, metric, title in zip(
        axes[0],
        ["task_return", "crossing_speed", "slowing"],
        ["External task return", "Speed at reward crossing", "Reward approach slowing"],
    ):
        data = summary[summary.metric == metric].set_index("condition").loc[conditions]
        ax.bar(
            np.arange(5),
            data["mean"],
            color=["#485568", "#e29750", "#e29750", "#e29750", "#e29750"],
        )
        ax.errorbar(
            np.arange(5),
            data["mean"],
            yerr=[data["mean"] - data.ci_low, data.ci_high - data["mean"]],
            fmt="none",
            color="black",
            capsize=3,
        )
        ax.set_xticks(np.arange(5), labels, rotation=30, ha="right")
        ax.set_title(title)
        ax.set_ylabel("Return" if metric == "task_return" else "Wheel speed (cm/step)")
        ax.axhline(0, color="gray", lw=0.6)
    for ax, variable in zip(
        axes[1], ["Position", "Wheel velocity", "Reward proximity"]
    ):
        matrix = (
            scores[scores.variable == variable]
            .pivot(index="region", columns="condition", values="skill")
            .loc[decoding.REGIONS, conditions]
        )
        im = ax.imshow(
            matrix,
            vmin=min(0, matrix.values.min()),
            vmax=1,
            cmap="viridis",
            aspect="auto",
        )
        ax.set_xticks(np.arange(5), labels, rotation=30, ha="right")
        ax.set_yticks(np.arange(4), decoding.REGIONS)
        ax.set_title(f"{variable}: held-out decoding skill")
        for i in range(4):
            for j in range(5):
                ax.text(
                    j,
                    i,
                    f"{matrix.iloc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if matrix.iloc[i, j] < 0.55 else "black",
                    fontsize=9,
                )
        fig.colorbar(im, ax=ax, shrink=0.7)
    meta = json.loads((out / "methods.json").read_text())
    fig.suptitle(
        f"Frozen model (seed {meta['seed']}) • time-matched intact-donor message replacement\n{meta['sessions']} paired sessions; bars: session-bootstrap 95% intervals",
        fontsize=13,
    )
    fig.savefig(out / "causal_communication.png", dpi=180)
    fig.savefig(out / "causal_communication.pdf")
    plt.close(fig)


def main():
    global m
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "causal_communication")
    parser.add_argument("--sessions", type=int, default=300)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-decoding", action="store_true")
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Remove regenerable trajectory and decoder-prediction files after fitting; retain summaries and provenance.",
    )
    args = parser.parse_args()
    if args.sessions < 60:
        parser.error("Use at least 60 sessions for session-held-out decoding support.")
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.results / "checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("training_signature", {}).get("hpc_input_ablation"):
        from four_module_network._support.hpc_input_ablation import training_runtime

        m = training_runtime(checkpoint["training_signature"]["hpc_input_ablation"])
    cfg = m.config_from_checkpoint(checkpoint)
    assert m._cache_matches(checkpoint, cfg) and not cfg.lesion_hpc
    cfg.device, cfg.eval_episodes = "cpu", args.sessions
    m.DEVICE = torch.device("cpu")
    torch.set_num_threads(args.threads)
    m.VIS_W, m.VIS_B = m.make_visual_detector_bank(cfg)
    m.set_seed(cfg.seed + 200_000)
    networks = [
        m.PredictiveVisHpc(cfg, cfg.n_visual_feature_units + 2),
        m.BasalGanglia(cfg),
        m.MotorPolicy(cfg, cfg.n_visual_feature_units + 2),
    ]
    for net, name in zip(networks, ("representation", "bg", "motor")):
        net.load_state_dict(checkpoint[f"{name}_state_dict"])
        net.eval().requires_grad_(False)
    initial = [[p.detach().clone() for p in net.parameters()] for net in networks]
    print("Recording intact recipient sessions", flush=True)
    intact, baseline, self_traces = collect(networks, cfg, record=True)
    sham, sham_frame, _ = collect(networks, cfg, replacement=self_traces)
    for key in intact:
        np.testing.assert_array_equal(intact[key], sham[key])
    pd.testing.assert_frame_equal(baseline, sham_frame)
    del self_traces, sham
    print(
        "Identity replay exactly matches intact; recording independent donors",
        flush=True,
    )
    original_seed = cfg.seed
    cfg.seed += 1_000_000
    _, donor_behavior, donor = collect(networks, cfg, record=True)
    cfg.seed = original_seed
    donor_behavior.to_csv(args.out / "donor_behavior.csv", index=False)
    permutation = np.random.default_rng(cfg.seed + 730_000).permutation(args.sessions)
    donor = {key: trace[:, permutation] for key, trace in donor.items()}
    np.savez_compressed(
        args.out / "donor_messages.npz",
        **{k: v.numpy() for k, v in donor.items()},
        donor_session=permutation,
    )
    frames, scores = {}, []
    meta = dict(
        checkpoint=str(checkpoint_path.resolve()),
        checkpoint_sha256=digest(checkpoint_path),
        source_sha256=digest(m.__file__),
        intervention_script_sha256=digest(__file__),
        seed=cfg.seed,
        sessions=cfg.eval_episodes,
        horizon=cfg.horizon,
        donor_environment_seed=original_seed + 1_009_000,
        recipient_environment_seed=original_seed + 9000,
        identity_replay_exact=True,
        intervention="Independent intact donor trajectory, matched by simulation time; original pathway delay retained. One pathway replaced per condition.",
        slowing="Session mean applied wheel speed at 45–55 cm minus 65–75 cm; positive means slowing approaching the 75 cm reward site.",
        inference="Paired session bootstrap, 2000 draws; one trained checkpoint. Conditional on this donor bank. No multiplicity correction.",
        decoding="Condition-specific refit with nested session-held-out validation; squared-error skill beyond training-session time means. Not frozen decoder transfer.",
        limitations="Time matching preserves donor dynamics but not recipient position/gain. Effects can include mismatched state information and closed-loop feedback. Crossings/slowing are conditional on visiting the relevant positions.",
    )
    for condition in ["intact", *PATHWAYS]:
        print(f"Evaluating {condition}", flush=True)
        ev, frame = (
            (intact, baseline)
            if condition == "intact"
            else collect(networks, cfg, replacement={condition: donor[condition]})[:2]
        )
        frames[condition] = frame
        folder = args.out / condition
        folder.mkdir(exist_ok=True)
        frame.to_csv(folder / "behavior_sessions.csv", index=False)
        np.savez_compressed(folder / "evaluation.npz", **ev)
        (folder / "methods.json").write_text(json.dumps(meta, indent=2))
        if not args.skip_decoding:
            decoding.SOURCE, decoding.OUT = folder, folder / "population_decoding"
            with threadpool_limits(limits=args.threads):
                decoding.run()
            scores.append(
                pd.read_csv(decoding.OUT / "summary.csv").assign(condition=condition)
            )
            if args.compact:
                (folder / "evaluation.npz").unlink()
                for path in decoding.OUT.glob("*_oof.npz"):
                    path.unlink()
        print(frame.mean().round(4).to_dict(), flush=True)
    for net, before in zip(networks, initial):
        for parameter, original in zip(net.parameters(), before):
            assert torch.equal(parameter, original) and not parameter.requires_grad
    meta["parameters_unchanged"] = True
    (args.out / "methods.json").write_text(json.dumps(meta, indent=2))
    summary = summarize(frames, cfg.seed + 740_000)
    summary.to_csv(args.out / "behavior_summary.csv", index=False)
    plot_crossing_speed(args.out, summary)
    if scores:
        scores = pd.concat(scores, ignore_index=True)
        scores.to_csv(args.out / "decoding_summary.csv", index=False)
        plot(args.out, summary, scores)
    print(f"Saved results to {args.out.resolve()}", flush=True)
    if args.compact:
        (args.out / "donor_messages.npz").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
