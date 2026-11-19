"""2x2 trajectory-source x trained-network replay; primary VIS within-gain interaction."""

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
from .position_communication import capture, replay, split, design, decode, REGIONS

OUT = Path("artifacts/four_module_network/trajectory_source_lesion_sensory3_10seeds")


def estimate(x):
    x = np.asarray(x, float)
    ci = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    return dict(
        mean=float(x.mean()),
        sem=float(stats.sem(x)),
        ci_low=float(ci[0]),
        ci_high=float(ci[1]),
        p=float(stats.ttest_1samp(x, 0).pvalue),
        n=len(x),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = []
    sources = []
    checks = []
    protocol = dict(
        seeds=list(range(18, 28)),
        episodes_per_source=600,
        updates=1600,
        sensory_delay=3,
        design="2x2: intact versus pretraining-HPC-lesion generating policy; intact versus pretraining-HPC-lesion receiving network. Both generators use the same environmental seed, gains and session IDs. Both receivers see exactly the same recorded sensory frames, reward tags/outcomes, commands and command changes within a trajectory source. All weights frozen. Native transport delays retained.",
        decoding="Same 70/30 gain-stratified whole-session split across all four cells. Same position observations/sampling across receiving networks within source. Sample one observation per lap/2.5-cm bin nearest bin center; match low/high gain training sample counts within position bins. Refit StandardScaler and Ridge(alpha=.01*n) in each cell, fit on training sessions only. Equal-bin MSE then sqrt; average low/low and high/high for within gain. Source-dependent position samples can differ because behavior differs; full-bin coverage asserted.",
        inference="Primary endpoint is within-gain VIS difference-in-differences: (lesion receiver - intact receiver) on lesion-generated trajectories minus that difference on intact-generated trajectories. Two-sided one-sample t-test of the 10 seed interactions; 95% t CI. Source-specific effects and equal-source-average effect are exploratory unadjusted estimates. Also save cross-gain/all-module scores as descriptive outputs. No frames or sessions treated as independent trained networks.",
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
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2))
    for seed in range(18, 28):
        loaded = {}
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
            assert (
                m._cache_matches(ck, c)
                and c.lesion_hpc == (condition == "lesion")
                and c.updates == 1600
                and c.sensory_delay == 3
            )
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
            loaded[condition] = (m, nets, replace(c, eval_episodes=600))
            sources.append(
                dict(
                    seed=seed,
                    condition=condition,
                    path=str(path.resolve()),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        assert configs[0] == configs[1]
        for generator in ["intact", "lesion"]:
            m, nets, c = loaded[generator]
            data, native = capture(m, nets, c)
            gain = data["gain"][:, 0]
            if generator == "intact":
                reference_gain = gain.copy()
            else:
                np.testing.assert_array_equal(gain, reference_gain)
            train = split(gain, np.random.default_rng(seed + 600000))
            dsg = design(data, c, train, np.random.default_rng(seed + 620000))
            for receiver in ["intact", "lesion"]:
                rm, rnets, rc = loaded[receiver]
                states, _ = replay(rm, rnets, rc, data)
                if generator == receiver:
                    for region in REGIONS:
                        np.testing.assert_array_equal(states[region], native[region])
                    checks.append(
                        dict(seed=seed, generator=generator, native_replay_exact=True)
                    )
                if receiver == "lesion":
                    assert np.count_nonzero(states["HPC"]) == 0
                result, _ = decode(states, dsg)
                rows.extend(
                    dict(seed=seed, trajectory_source=generator, receiver=receiver, **r)
                    for r in result
                )
        print("Completed seed", seed, flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "direction_scores.csv", index=False)
    scores = (
        raw.groupby(["seed", "trajectory_source", "receiver", "region", "metric"])
        .rmse_cm.mean()
        .reset_index()
    )
    scores.to_csv(OUT / "seed_scores.csv", index=False)
    old = (
        pd.read_csv(
            "artifacts/four_module_network/within_gain_training_lesion_sensory3_10seeds/seed_scores.csv"
        )
        .rename(columns={"condition": "receiver"})
        .set_index(["seed", "receiver", "region"])
        .rmse_cm
    )
    current = (
        scores[
            (scores.trajectory_source == "intact") & (scores.metric == "within_gain")
        ]
        .set_index(["seed", "receiver", "region"])
        .rmse_cm
    )
    np.testing.assert_allclose(
        old.sort_index(), current.sort_index(), atol=1e-10, rtol=0
    )
    vis = scores[(scores.region == "VIS") & (scores.metric == "within_gain")]
    wide = vis.pivot(
        index="seed", columns=["trajectory_source", "receiver"], values="rmse_cm"
    )
    effects = pd.DataFrame(index=wide.index)
    for generator in ["intact", "lesion"]:
        effects[generator] = wide[generator, "lesion"] - wide[generator, "intact"]
    effects["interaction"] = effects.lesion - effects.intact
    effects["equal_source_average"] = (effects.lesion + effects.intact) / 2
    effects.to_csv(OUT / "paired_seed_effects.csv")
    summary = {k: estimate(effects[k]) for k in effects}
    (OUT / "inference.json").write_text(json.dumps(summary, indent=2))
    vis.groupby(["trajectory_source", "receiver"]).rmse_cm.agg(["mean", "sem"]).to_csv(
        OUT / "cell_summary.csv"
    )
    (OUT / "validation.json").write_text(
        json.dumps(
            dict(
                native_checks=checks,
                intact_source_reproduces_previous_results=True,
                checkpoints=sources,
            ),
            indent=2,
        )
    )
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    colors = {"intact": "#348abd", "lesion": "#d57b35"}
    for receiver in ["intact", "lesion"]:
        vals = wide.loc[:, [("intact", receiver), ("lesion", receiver)]]
        axs[0].errorbar(
            [0, 1],
            vals.mean(),
            yerr=vals.sem(),
            fmt="o--",
            color=colors[receiver],
            capsize=5,
            lw=2,
            ms=7,
            label="Intact network" if receiver == "intact" else "HPC-lesioned network",
        )
    axs[0].set(
        ylabel="VIS position RMSE (cm)",
        title="Within-gain decoding · mean ± SEM",
        ylim=(0, None),
    )
    axs[0].legend(frameon=False)
    for _, r in effects.iterrows():
        axs[1].plot([0, 1], [r.intact, r.lesion], "o--", color="0.72", lw=0.8, ms=4)
    means = np.array([summary[k]["mean"] for k in ["intact", "lesion"]])
    lo = np.array([summary[k]["ci_low"] for k in ["intact", "lesion"]])
    hi = np.array([summary[k]["ci_high"] for k in ["intact", "lesion"]])
    axs[1].errorbar(
        [0, 1],
        means,
        yerr=[means - lo, hi - means],
        fmt="o",
        color="black",
        capsize=5,
        lw=2,
        ms=8,
    )
    axs[1].axhline(0, color="0.5", lw=1)
    axs[1].set(
        ylabel="Lesioned − intact RMSE (cm)", title="Paired lesion effects · 95% CI"
    )
    for ax in axs:
        ax.set(
            xticks=[0, 1],
            xticklabels=[
                "Intact-generated\ntrajectories",
                "Lesion-generated\ntrajectories",
            ],
            xlim=(-0.35, 1.35),
        )
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"10 matched seeds · frozen networks · 600 sessions per trajectory source\nSource × network interaction: p = {summary['interaction']['p']:.3f}",
        fontsize=12,
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"vis_trajectory_source_comparison.{ext}", dpi=220)
    print(
        vis.groupby(["trajectory_source", "receiver"])
        .rmse_cm.agg(["mean", "sem"])
        .to_string(),
        flush=True,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
