"""Frozen pathway interventions: crossing-speed comparison across trained seeds."""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import causal_communication as c
from . import tdas as m
from .hpc_input_ablation import training_runtime


def run(source, out):
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = source / "checkpoint.pt"
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    runtime = training_runtime("learned_only")
    cfg = runtime.config_from_checkpoint(ck)
    assert runtime._cache_matches(ck, cfg)
    assert (
        cfg.sensory_delay == 6 and not cfg.lesion_hpc and not cfg.disconnect_hpc_motor
    )
    cfg.device = "cpu"
    cfg.eval_episodes = 300
    torch.set_num_threads(1)
    m.DEVICE = runtime.DEVICE = torch.device("cpu")
    m.VIS_W, m.VIS_B = m.make_visual_detector_bank(cfg)
    runtime.set_seed(cfg.seed + 200_000)
    nets = [
        runtime.PredictiveVisHpc(cfg, cfg.n_visual_feature_units + 2),
        runtime.BasalGanglia(cfg),
        runtime.MotorPolicy(cfg, cfg.n_visual_feature_units + 2),
    ]
    for net, key in zip(nets, ["representation", "bg", "motor"]):
        net.load_state_dict(ck[key + "_state_dict"])
        net.eval().requires_grad_(False)
    before = [[v.clone() for v in net.state_dict().values()] for net in nets]
    ev, baseline, trace = c.collect(nets, cfg, record=True)
    sham, shamframe, _ = c.collect(nets, cfg, replacement=trace)
    for key in ev:
        np.testing.assert_array_equal(ev[key], sham[key])
    pd.testing.assert_frame_equal(baseline, shamframe)
    del ev, sham, trace
    seed = cfg.seed
    cfg.seed += 1_000_000
    _, donorframe, donor = c.collect(nets, cfg, record=True)
    cfg.seed = seed
    donorframe.to_csv(out / "donor_behavior.csv", index=False)
    permutation = np.random.default_rng(seed + 730_000).permutation(cfg.eval_episodes)
    donor = {k: v[:, permutation] for k, v in donor.items()}
    frames = {"intact": baseline}
    for pathway in c.PATHWAYS:
        _, frame, _ = c.collect(nets, cfg, replacement={pathway: donor[pathway]})
        frames[pathway] = frame
    for net, values in zip(nets, before):
        assert all(torch.equal(v, w) for v, w in zip(net.state_dict().values(), values))
    for condition, frame in frames.items():
        frame.to_csv(out / f"{condition}.csv", index=False)
    (out / "methods.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                checkpoint=str(checkpoint.resolve()),
                checkpoint_sha256=c.digest(checkpoint),
                sensory_delay=6,
                sessions=300,
                identity_replay_exact=True,
                parameters_unchanged=True,
                donor_environment_seed=seed + 1_009_000,
                recipient_environment_seed=seed + 9000,
                donor_permutation=permutation.tolist(),
                intervention="Independent intact donor messages matched by simulation step, passed through original delays; one pathway replaced at a time.",
            ),
            indent=2,
        )
    )
    print("Completed seed", seed, flush=True)


def aggregate(out, seeds):
    conditions = ["intact", *c.PATHWAYS]
    rows = []
    for seed in seeds:
        baseline = pd.read_csv(out / f"seed_{seed}/intact.csv").set_index("session")
        for condition in conditions:
            frame = pd.read_csv(out / f"seed_{seed}/{condition}.csv").set_index(
                "session"
            )
            valid = frame.crossing_speed.notna() & baseline.crossing_speed.notna()
            rows.append(
                dict(
                    seed=seed,
                    condition=condition,
                    speed=frame.crossing_speed.mean(),
                    difference=(
                        frame.crossing_speed[valid] - baseline.crossing_speed[valid]
                    ).mean(),
                    sessions_with_crossings=int(frame.crossing_speed.notna().sum()),
                    paired_sessions=int(valid.sum()),
                )
            )
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "seed_scores.csv", index=False)
    draws = np.random.default_rng(6618).integers(len(seeds), size=(10000, len(seeds)))
    summary = []
    for condition in conditions:
        d = scores[scores.condition == condition].set_index("seed").loc[seeds]
        row = dict(condition=condition, n_seeds=len(seeds))
        for key in ["speed", "difference"]:
            vals = d[key].to_numpy()
            assert np.isfinite(vals).all()
            low, high = np.quantile(vals[draws].mean(1), [0.025, 0.975])
            row.update({key: vals.mean(), key + "_low": low, key + "_high": high})
        summary.append(row)
    d = pd.DataFrame(summary)
    d.to_csv(out / "summary.csv", index=False)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    fig, ax = plt.subplots(figsize=(4.7, 4.2))
    fig.subplots_adjust(left=0.19, right=0.97, bottom=0.33, top=0.79)
    colors = ["#555555", "#377EB8", "#8555A5", "#38976D", "#D77F28"]
    ax.bar(range(5), d.speed, color=colors, width=0.65)
    ax.errorbar(
        range(5),
        d.speed,
        yerr=[d.speed - d.speed_low, d.speed_high - d.speed],
        fmt="none",
        color="black",
        capsize=3,
        lw=1,
    )
    ax.set_xticks(
        range(5),
        ["Intact", "VIS→MOTOR", "HPC→MOTOR", "HPC→BG", "BG→MOTOR"],
        rotation=40,
        ha="right",
        fontsize=9,
    )
    ax.set_ylabel("Wheel speed (cm/step)")
    ax.set_xlabel("Replaced pathway")
    ax.set_ylim(0, max(1.12, float(d.speed_high.max()) * 1.12))
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        "Speed at reward crossing\n10 seeds; sensory delay 6 steps", fontsize=11
    )
    ax.text(-0.20, 1.19, "a", transform=ax.transAxes, fontsize=20, weight="bold")
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"figure6a.{ext}", dpi=200)
    plt.close(fig)
    (out / "methods.json").write_text(
        json.dumps(
            dict(
                seeds=seeds,
                sessions_per_seed=300,
                sensory_delay=6,
                aggregation="Session mean applied wheel speed at physical crossing of 75 cm, then equal-weight mean across seeds; 10000 paired seed bootstrap draws, 95% intervals.",
                difference="Within each seed, paired session differences restricted to sessions crossing under both conditions; then equal seed weights.",
                limitations="Conditional on one independent donor bank per seed and on crossing the reward site. No multiplicity correction. No model retraining.",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(18, 28)))
    args = p.parse_args()
    for seed in args.seeds:
        run(args.results / f"seed_{seed}/learned_only", args.out / f"seed_{seed}")
    aggregate(args.out, args.seeds)
