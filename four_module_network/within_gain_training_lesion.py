"""Within-gain VIS decoding: matched intact-trajectory replay across training conditions."""

from pathlib import Path
from dataclasses import replace
import json, hashlib
import numpy as np
import pandas as pd
import torch
from scipy import stats
from threadpoolctl import threadpool_limits
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .hpc_input_ablation import training_runtime
from .position_communication import (
    capture,
    replay,
    split,
    design,
    decode,
    REGIONS,
    PATHS,
)

OUT = Path("artifacts/four_module_network/within_gain_training_lesion_sensory3_10seeds")
COMM = Path("artifacts/four_module_network/position_communication_sensory3_10seeds")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = []
    sources = []
    for seed in range(18, 28):
        configs = []
        for condition, prefix in [
            ("intact", "hpc_learned_only"),
            ("lesion", "hpc_lesioned"),
        ]:
            path = Path(
                f"artifacts/{prefix}_delay1_sensory3_bg_unmasked_updates1600/seed_{seed}/update_1600/checkpoint.pt"
            )
            ck = torch.load(path, map_location="cpu", weights_only=False)
            m = training_runtime("learned_only")
            m.DEVICE = torch.device("cpu")
            c = m.config_from_checkpoint(ck)
            assert m._cache_matches(ck, c) and c.lesion_hpc == (condition == "lesion")
            configs.append(
                {
                    k: v
                    for k, v in ck["config"].items()
                    if k not in ["lesion_hpc", "out_dir"]
                }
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
            if condition == "intact":
                data, native = capture(m, nets, ec)
                train = split(data["gain"][:, 0], np.random.default_rng(seed + 600000))
                dsg = design(data, ec, train, np.random.default_rng(seed + 620000))
            states, _ = replay(m, nets, ec, data)
            if condition == "intact":
                for region in REGIONS:
                    np.testing.assert_array_equal(states[region], native[region])
            else:
                assert np.count_nonzero(states["HPC"]) == 0
            result, _ = decode(states, dsg)
            rows.extend(
                dict(seed=seed, condition=condition, **r)
                for r in result
                if r["metric"] == "within_gain"
            )
            sources.append(
                dict(
                    seed=seed,
                    condition=condition,
                    checkpoint=str(path.resolve()),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        assert configs[0] == configs[1]
        print("Completed", seed, flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "direction_scores.csv", index=False)
    scores = raw.groupby(["seed", "condition", "region"]).rmse_cm.mean().reset_index()
    scores.to_csv(OUT / "seed_scores.csv", index=False)
    old = pd.read_csv(COMM / "seed_scores.csv")
    old = (
        old[
            (old.condition == "intact")
            & (old.decoder == "refit")
            & (old.metric == "within_gain")
        ]
        .set_index(["seed", "region"])
        .rmse_cm
    )
    new = scores[scores.condition == "intact"].set_index(["seed", "region"]).rmse_cm
    np.testing.assert_allclose(new.sort_index(), old.sort_index(), atol=1e-10, rtol=0)
    vis = scores[scores.region == "VIS"].pivot(
        index="seed", columns="condition", values="rmse_cm"
    )
    delta = vis.lesion - vis.intact
    ci = stats.t.interval(0.95, 9, loc=delta.mean(), scale=stats.sem(delta))
    p = stats.ttest_rel(vis.lesion, vis.intact).pvalue
    summary = dict(
        intact_mean=vis.intact.mean(),
        intact_sem=vis.intact.sem(),
        lesion_mean=vis.lesion.mean(),
        lesion_sem=vis.lesion.sem(),
        lesion_minus_intact=delta.mean(),
        ci_low=ci[0],
        ci_high=ci[1],
        paired_p=p,
        n_seeds=10,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    fig, ax = plt.subplots(figsize=(6.6, 5.5), layout="constrained")
    for seed, row in vis.iterrows():
        ax.plot(
            [0, 1], [row.intact, row.lesion], "o--", color="0.65", lw=1, ms=5, alpha=0.8
        )
    ax.errorbar(
        [0, 1],
        vis[["intact", "lesion"]].mean(),
        yerr=vis[["intact", "lesion"]].sem(),
        fmt="o",
        color="#348abd",
        ms=10,
        capsize=6,
        lw=2,
    )
    ax.set(
        xticks=[0, 1],
        xticklabels=["Intact", "HPC lesioned\nbefore training"],
        ylabel="VIS position RMSE (cm)",
        ylim=(0, None),
        xlim=(-0.35, 1.35),
        title="Within-gain VIS position decoding\n10 paired seeds · mean ± SEM",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        0.5, 0.97, f"Paired p = {p:.3f}", ha="center", va="top", transform=ax.transAxes
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"vis_within_gain_intact_vs_lesion.{ext}", dpi=220)
    plt.close(fig)
    # Retain the requested within-gain communication panel as its own figure.
    colors = dict(VIS="#348abd", HPC="#8953a3", BG="#33976b", MOTOR="#df8624")
    all_scores = pd.read_csv(COMM / "seed_scores.csv")
    sub = all_scores[
        (all_scores.decoder == "refit") & (all_scores.metric == "within_gain")
    ]
    fig, ax = plt.subplots(figsize=(7.2, 5.5), layout="constrained")
    for j, region in enumerate(REGIONS):
        wide = sub[sub.region == region].pivot(
            index="seed", columns="condition", values="rmse_cm"
        )[["intact", *PATHS]]
        ax.errorbar(
            np.arange(5) + (j - 1.5) * 0.035,
            wide.mean(),
            yerr=stats.t.ppf(0.975, 9) * wide.sem(),
            fmt="o--",
            color=colors[region],
            label=region,
            capsize=3,
        )
    ax.set(
        xticks=range(5),
        xticklabels=["Intact", "HPC→VIS", "VIS→HPC", "MOTOR→VIS", "MOTOR→HPC"],
        ylabel="Position RMSE (cm)",
        ylim=(0, None),
        title="Within-gain decoding · refitted decoder\nFrozen networks · 10 seeds · 95% intervals",
    )
    ax.tick_params(axis="x", rotation=30)
    ax.legend(frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(COMM / f"within_gain_communication.{ext}", dpi=220)
    plt.close(fig)
    protocol = dict(
        checkpoints=sources,
        method="Replay the same 600 intact autonomous sessions through each paired training-onset HPC-lesion network. Frozen weights, all observation/reward/command inputs matched. Use exactly the 70/30 session splits, 2.5-cm sampling, gain-balanced training data and ridge protocol from position_communication. Refit scaler/decoder separately per network; within-gain low→low and high→high RMSE averaged. Paired inference across seeds; VIS comparison is the requested endpoint. No claim about closed-loop behavior.",
        validation="All intact replay states exactly equal native evaluation. Intact decoding equals previous communication analysis within 1e-10 for every region/seed. Lesioned HPC states exactly zero.",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
