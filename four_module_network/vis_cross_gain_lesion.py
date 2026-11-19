"""Matched-input VIS cross-gain decoding of intact and training-onset HPC lesions.
Reconstructs the Cosyne probe protocol, adapting input timing to current training.
Run: python -m four_module_network.vis_cross_gain_lesion
"""

import argparse
from collections import deque
from pathlib import Path
import hashlib, json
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


def exploration(m, c, n):
    rng = np.random.default_rng(c.seed + 500300)
    d = np.zeros((n, c.horizon), np.float32)
    a = np.zeros((*d.shape, 1), np.float32)
    v = np.zeros((*d.shape, c.n_visual_feature_units + 2), np.float32)
    g = np.zeros(n)
    for e in range(n):
        g[e] = rng.uniform(c.gain_min, c.gain_max)
        dwell = rng.integers(0, c.random_dwell_max + 1)
        pos = 0.0
        cmd = rng.uniform(0.45, 1.15)
        q = deque([0.0] * (c.actuator_delay + 1), maxlen=c.actuator_delay + 1)
        for t in range(c.horizon):
            d[e, t] = pos
            cmd = np.clip(
                0.88 * cmd
                + 0.12 * rng.uniform(0.2, c.action_max)
                + rng.normal(0, 0.08),
                0.05,
                c.action_max,
            )
            a[e, t, 0] = 0 if t < dwell else cmd
            q.append(float(a[e, t, 0]))
            pos += max(0, g[e] * q[0] + rng.normal(0, c.process_noise))
        v[e] = m.visual_scene(d[e], c, rng)
    # forward_sequence receives the prior issued command, as in the trained rollout.
    prior = np.zeros_like(a)
    prior[:, 1:] = a[:, :-1]
    delayed = np.zeros_like(v)
    if c.sensory_delay:
        delayed[:, c.sensory_delay :] = v[:, : -c.sensory_delay]
    else:
        delayed[:] = v
    return delayed, prior, d, g


def samples(d, c):
    phase = d % (c.corridor_len + c.blank_length_cm)
    lap = np.floor(d / (c.corridor_len + c.blank_length_cm))
    rows = []
    for e in range(len(d)):
        for l in np.unique(lap[e]):
            for b, lo in enumerate(np.arange(0, c.corridor_len, 2.5)):
                ids = np.where(
                    (lap[e] == l) & (phase[e] >= lo) & (phase[e] < lo + 2.5)
                )[0]
                if len(ids):
                    rows.append((e, ids[np.argmin(abs(phase[e, ids] - lo - 1.25))], b))
    return np.array(rows).T, phase


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(18, 28)))
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument(
        "--out",
        type=Path,
        default=Path(
            "artifacts/four_module_network/intact_vs_hpc_lesioned_sensory3/vis_cross_gain_rmse"
        ),
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    details = []
    sources = []
    for seed in args.seeds:
        states = {}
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
            assert c.sensory_delay == 3 and c.updates == 1600
            configs.append(
                {
                    k: v
                    for k, v in ck["config"].items()
                    if k not in ["lesion_hpc", "out_dir"]
                }
            )
            m.set_seed(seed + 200000)
            m.VIS_W, m.VIS_B = m.make_visual_detector_bank(c)
            rep = m.PredictiveVisHpc(c, c.n_visual_feature_units + 2)
            rep.load_state_dict(ck["representation_state_dict"])
            rep.eval().requires_grad_(False)
            vv, aa, dd, gg = exploration(m, c, args.episodes)
            if condition == "intact":
                v, a, d, g = vv, aa, dd, gg
            else:
                for left, right in [(v, vv), (a, aa), (d, dd), (g, gg)]:
                    np.testing.assert_array_equal(left, right)
            chunks = []
            with torch.inference_mode():
                for start in range(0, args.episodes, 32):
                    z = rep.forward_sequence(
                        torch.from_numpy(v[start : start + 32]),
                        torch.from_numpy(a[start : start + 32]),
                    )
                    if c.lesion_hpc:
                        assert torch.count_nonzero(z["h_hpc"]) == 0
                    chunks.append(z["h_vis"].numpy())
            states[condition] = np.concatenate(chunks)
            sources.append(
                dict(
                    seed=seed,
                    condition=condition,
                    path=str(path.resolve()),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        assert configs[0] == configs[1], "Paired training configurations differ"
        (ep, t, bins), phase = samples(d, c)
        rng = np.random.default_rng(seed + 600000)
        train = np.zeros(args.episodes, bool)
        for lo, hi in [(0.5, 0.85), (0.85, 1.15), (1.15, 1.5001)]:
            ids = rng.permutation(np.where((g >= lo) & (g < hi))[0])
            train[ids[: int(0.7 * len(ids))]] = True
        pd.DataFrame(
            dict(episode=np.arange(args.episodes), gain=g, train=train)
        ).to_csv(args.out / f"seed_{seed}_splits.csv", index=False)
        groups = {"low": g[ep] < 0.85, "high": g[ep] >= 1.15}
        chosen = {k: [] for k in groups}
        for b in range(int(np.ceil(c.corridor_len / 2.5))):
            ids = {
                k: np.where(train[ep] & mask & (bins == b))[0]
                for k, mask in groups.items()
            }
            n = min(map(len, ids.values()))
            for k in groups:
                chosen[k].extend(rng.choice(ids[k], n, replace=False))
        for condition, state in states.items():
            x = state[ep, t].astype(float)
            y = phase[ep, t].astype(float)
            for source, indices in chosen.items():
                indices = np.asarray(indices, int)
                assert len(indices) > 0
                scaler = StandardScaler().fit(x[indices])
                model = Ridge(alpha=len(indices) * 0.01).fit(
                    scaler.transform(x[indices]), y[indices]
                )
                for target, mask in groups.items():
                    ids = np.where(~train[ep] & mask)[0]
                    err = model.predict(scaler.transform(x[ids])) - y[ids]
                    mse = [
                        np.mean(err[bins[ids] == b] ** 2) for b in np.unique(bins[ids])
                    ]
                    assert len(mse) == int(np.ceil(c.corridor_len / 2.5))
                    details.append(
                        dict(
                            seed=seed,
                            condition=condition,
                            metric="within_gain" if source == target else "cross_gain",
                            train_gain=source,
                            test_gain=target,
                            rmse_cm=float(np.sqrt(np.mean(mse))),
                            n_train=len(indices),
                            n_test=len(ids),
                        )
                    )
        print("Completed seed", seed, flush=True)
    df = pd.DataFrame(details)
    df.to_csv(args.out / "direction_scores.csv", index=False)
    scores = df.groupby(["seed", "condition", "metric"]).rmse_cm.mean().reset_index()
    scores.to_csv(args.out / "seed_scores.csv", index=False)
    summary = []
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, metric, title in zip(
        axs,
        ["cross_gain", "within_gain"],
        ["Cross-gain position decoding", "Within-gain position decoding"],
    ):
        wide = scores[scores.metric == metric].pivot(
            index="seed", columns="condition", values="rmse_cm"
        )
        delta = wide.lesion - wide.intact
        ci = stats.t.interval(
            0.95, len(delta) - 1, loc=delta.mean(), scale=stats.sem(delta)
        )
        test = stats.ttest_rel(wide.lesion, wide.intact)
        summary.append(
            dict(
                metric=metric,
                n_seeds=len(wide),
                intact_mean=wide.intact.mean(),
                intact_sem=stats.sem(wide.intact),
                lesion_mean=wide.lesion.mean(),
                lesion_sem=stats.sem(wide.lesion),
                lesion_minus_intact=delta.mean(),
                difference_ci_low=ci[0],
                difference_ci_high=ci[1],
                paired_t=test.statistic,
                p_two_sided=test.pvalue,
            )
        )
        for seed, row in wide.iterrows():
            ax.plot(
                [0, 1],
                [row.intact, row.lesion],
                "o--",
                color="0.65",
                alpha=0.7,
                lw=0.8,
                ms=4,
            )
        ax.errorbar(
            [0, 1],
            wide[["intact", "lesion"]].mean(),
            yerr=wide[["intact", "lesion"]].sem(),
            fmt="o",
            color="black",
            ms=9,
            capsize=5,
            lw=2,
        )
        ax.set(
            xticks=[0, 1],
            xticklabels=["Intact", "HPC lesioned"],
            ylabel="VIS position RMSE (cm)",
            title=title,
            ylim=(0, None),
            xlim=(-0.35, 1.35),
        )
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"{len(args.seeds)} paired training seeds • 1,600 updates • sensory delay 3 steps\nMatched exploration inputs; points: mean ± SEM",
        fontsize=12,
    )
    fig.tight_layout()
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(args.out / f"vis_position_rmse.{ext}", dpi=220)
    pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)
    (args.out / "protocol.json").write_text(
        json.dumps(
            dict(
                seeds=args.seeds,
                episodes=args.episodes,
                checkpoint_sources=sources,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                method="Cosyne exploration and decoder reconstructed from cached original code. 70/30 session split stratified by gain; 2.5-cm bins; one sample per lap/bin nearest bin center; low <0.85, high >=1.15; equal training counts per position bin across gains; training-only standardization; ridge alpha=0.01*n; equal-bin MSE then square root; average two directions. Cross-gain primary, within-gain descriptive. Two-sided paired t-test and t CI across seeds.",
                adaptations="New checkpoint architecture and 180-step horizon; observations delayed 3 steps with zero padding; prior issued action fed to efference-copy queue to match current rollout. Identical imposed exploration for intact and lesion, not autonomous navigation.",
            ),
            indent=2,
        )
    )
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
