"""Evaluate matched 2×2 controls plus the raw reference; render Figure 2c–e.

c: tracking task; d: held-out MAE; e: all ten seeds on one shared episode.
No manuscript source, figure, or legacy result is modified. Statistical
replicates are trained seeds, not the 1,536 evaluation episodes per model.
"""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import t, ttest_1samp
from threadpoolctl import threadpool_limits
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from two_module_network._paths import ROOT
from two_module_network._paths import checkpoint_path
from two_module_network.task import TaskConfig
from two_module_network.task import TrackingTask
from two_module_network._support._statistics import holm
from two_module_network._support._evaluation import restore as restore_manuscript
from two_module_network._support._evaluation import replay as replay_manuscript
from two_module_network._support.factorial.training import CONDITIONS
from two_module_network._support.factorial.training import build_models

FACTORIAL_ORDER = list(CONDITIONS)
# Raw is a reference control, not a fifth cell of the matched factorial design.
ORDER = FACTORIAL_ORDER + ["raw"]
LABELS = [
    "Prediction + EC",
    "Prediction, no EC",
    "Reconstruction + EC",
    "Reconstruction, no EC",
    "Raw delayed state (2D)",
]
COLORS = ["#007e9c", "#2797a9", "#b85c16", "#bd783b", "#7657a7"]
# Stable training-seed colors shared across all neural trajectory conditions.
SEED_COLORS = list(plt.get_cmap("tab10").colors)


def restore(condition, seed, training):
    if condition == "raw":
        path = checkpoint_path("raw", seed)
        a, b, saved = restore_manuscript(path)
        assert a is None and b.gru.input_size == 2
        assert saved["seed"] == seed and saved["args"]["updates"] == 550
        return a, b, saved, path
    path = (
        checkpoint_path("prediction", seed)
        if condition == "prediction_ec"
        else training
        / condition
        / f"seed_{seed}"
        / "checkpoints"
        / f"{condition}_seed_{seed}_best.pt"
    )
    if condition != "prediction_ec":
        complete = json.loads((path.parent.parent / "completed.json").read_text())
        assert complete["updates"] == 550, (
            "Do not mix partial training with full manuscript runs"
        )
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["seed"] == seed
    assert saved["args"]["updates"] == 550
    expected = "prediction" if condition == "prediction_ec" else condition
    assert saved["regime"] == expected
    a, b = build_models(condition)
    a.load_state_dict(saved["A"], strict=True)
    b.load_state_dict(saved["B"], strict=True)
    for m in (a, b):
        m.eval()
        m.requires_grad_(False)
    return a, b, saved, path


@torch.no_grad()
def replay(a, b, saved, condition, seed, n, remove_ec=False):
    """Replay matched environmental randomness with the condition's EC policy."""
    if condition == "raw":
        return replay_manuscript(a, b, saved, seed, n)
    env = TrackingTask(TaskConfig(**saved["args"]["task_config_values"]), n, seed)
    q = deque(
        [torch.zeros(n, 22) for _ in range(env.config.communication_delay)],
        maxlen=env.config.communication_delay,
    )
    ha = torch.zeros(n, 64)
    hb = torch.zeros(n, 64)
    use_ec = CONDITIONS[condition][1] and not remove_ec
    for _ in range(env.config.horizon):
        sensory, ec = env.observe()
        if not use_ec:
            ec = np.zeros_like(ec)
        inp = torch.cat(
            [
                torch.tensor(sensory, dtype=torch.float32),
                torch.tensor(ec, dtype=torch.float32)[:, None],
            ],
            1,
        )
        ha, _, message = a(inp, ha)
        mu, _, _, hb = b(q[0], hb)
        env.step(torch.tanh(mu)[:, 0].numpy())
        q.append(message)
    return env


def contrasts(frame, out):
    """Paired seed-level 2×2 contrasts; negative objective effects favor prediction.

    Seven planned tests share one Holm family: four simple effects, two average
    main effects, and the difference-of-differences interaction. Confidence
    intervals are unadjusted 95% t intervals on the ten seed-level contrasts.
    """
    v = frame.pivot(index="seed", columns="condition", values="mae").sort_index()
    p1, p0, r1, r0 = [v[k] for k in FACTORIAL_ORDER]
    comparisons = {
        "Prediction minus reconstruction, EC present": p1 - r1,
        "Prediction minus reconstruction, EC absent": p0 - r0,
        "EC present minus absent, prediction": p1 - p0,
        "EC present minus absent, reconstruction": r1 - r0,
        "Prediction minus reconstruction, averaged over EC": ((p1 - r1) + (p0 - r0))
        / 2,
        "EC present minus absent, averaged over objective": ((p1 - p0) + (r1 - r0)) / 2,
        "Interaction: prediction effect with EC minus without EC": (p1 - r1)
        - (p0 - r0),
    }
    rows = []
    for name, d in comparisons.items():
        assert len(d) >= 2 and np.isfinite(d).all()
        se = d.std(ddof=1) / np.sqrt(len(d))
        ci = t.ppf(0.975, len(d) - 1) * se
        test = ttest_1samp(d, 0)
        rows.append(
            dict(
                contrast=name,
                n_seeds=len(d),
                mean_difference=d.mean(),
                ci95_low=d.mean() - ci,
                ci95_high=d.mean() + ci,
                t=test.statistic,
                df=len(d) - 1,
                p=test.pvalue,
            )
        )
    result = pd.DataFrame(rows)
    result["p_holm"] = holm(result.p.to_numpy())
    result.to_csv(out / "factorial_contrasts.csv", index=False)
    return result


def evaluate(training, out):
    torch.set_num_threads(1)
    rows = []
    traces = {}
    provenance = []
    reference_settings = None
    # Identical environment seeds across all five conditions; no test-set selection.
    for condition in ORDER:
        for seed in range(1, 11):
            a, b, saved, path = restore(condition, seed, training)
            keys = [
                "envs",
                "horizon",
                "lr",
                "local_coef",
                "gamma",
                "gae_lambda",
                "clip",
                "value_coef",
                "entropy_coef",
                "ppo_epochs",
                "seq_len",
                "batch_envs",
                "updates",
                "eval_every",
                "eval_episodes",
                "task_config_values",
            ]
            settings = {k: saved["args"][k] for k in keys}
            if reference_settings is None:
                reference_settings = settings
            assert settings == reference_settings, "Training protocols must match"
            valid = replay(
                a, b, saved, condition, 20000000 + seed, saved["args"]["eval_episodes"]
            )
            validation = np.abs(valid.x[:, 1:] - valid.target[:, 1:]).mean()
            np.testing.assert_allclose(
                validation, saved["eval_mae"], rtol=0, atol=1e-10
            )
            batches = []
            for batch in range(8):
                env = replay(a, b, saved, condition, 30000000 + seed * 100 + batch, 192)
                batches.append(np.abs(env.x[:, 1:] - env.target[:, 1:]).mean())
            env = replay(a, b, saved, condition, 91000001, 1)
            if "target" in traces:
                np.testing.assert_array_equal(env.target[0], traces["target"])
            traces["target"] = env.target[0]
            traces[f"{condition}_{seed}"] = env.x[0]
            rows.append(
                dict(
                    condition=condition,
                    seed=seed,
                    mae=np.mean(batches),
                    selected_update=saved["update"],
                    validation_mae=validation,
                )
            )
            provenance.append(
                dict(
                    condition=condition,
                    seed=seed,
                    checkpoint=str(path.resolve()),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
            print("Evaluated", condition, seed, float(np.mean(batches)), flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(out / "tracking_by_seed.csv", index=False)
    np.savez_compressed(out / "trajectories.npz", **traces)
    summary = data.groupby("condition").mae.agg(["mean", "std", "count"]).reindex(ORDER)
    summary["sem"] = summary["std"] / np.sqrt(summary["count"])
    summary.to_csv(out / "summary.csv")
    contrasts(data, out)
    (out / "provenance.json").write_text(
        json.dumps(
            dict(
                checkpoints=provenance,
                training=reference_settings,
                design="2 objectives × 2 EC conditions; 3 input slots, 64-unit sensory GRU, 22 outputs, 64-unit MOTOR; absent EC zeroed",
                reconstruction="11 repeated current delayed pairs; same 117 source times as predictive loss",
                test_episodes=1536,
                illustrative_episode_seed=91000001,
                statistical_unit="training seed",
                baseline="Existing predictive+EC and raw manuscript checkpoints; predictive training equivalence verified",
                raw_reference="No sensory GRU; 2D delayed state-target pair; excluded from the 2x2 factorial contrasts",
                limitation="22 supervised reconstruction channels repeat a two-dimensional target; channel count does not imply equal effective information content.",
            ),
            indent=2,
        )
    )


def draw(out):
    data = pd.read_csv(out / "tracking_by_seed.csv")
    n_seeds = data.loc[data.condition == "prediction_ec", "seed"].nunique()
    seed_ids = sorted(data.loc[data.condition == "prediction_ec", "seed"].astype(int))
    has_inverse = "inverse" in set(data.condition)
    has_zero = "zero" in set(data.condition)
    order = (
        (["inverse"] if has_inverse else []) + ORDER + (["zero"] if has_zero else [])
    )
    inverse_preview = (
        has_inverse
        and json.loads((out / "inverse_methods.json").read_text())["target_mode"]
        == "preview"
    )
    labels = (
        [
            (
                "Hand-built inverse (target preview)"
                if inverse_preview
                else "Hand-built inverse (current target)"
            )
        ]
        if has_inverse
        else []
    )
    labels += LABELS + (["Zero-command controller"] if has_zero else [])
    colors = (
        (["#33785b"] if has_inverse else [])
        + COLORS
        + (["#555555"] if has_zero else [])
    )
    assert len(data) == n_seeds * len(order) and set(data.condition) == set(order)
    assert data.groupby("condition").seed.nunique().eq(n_seeds).all()
    traces = np.load(out / "trajectories.npz")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(17, 9.2 if has_inverse else 8.3))
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[1, 1.18, 1.6],
        left=0.055,
        right=0.98,
        bottom=0.23,
        top=0.82,
        wspace=0.40,
    )
    from two_module_network._support.factorial._task_diagram import draw_tracking_task

    task_grid = grid[0].subgridspec(2, 1, height_ratios=[3.5, 1], hspace=0.43)
    schematic = fig.add_subplot(task_grid[0])
    draw_tracking_task(schematic)
    target = traces["target"]
    state = traces["prediction_ec_1"]
    ax = fig.add_subplot(task_grid[1])
    ax.plot(target, "--", color="#222", lw=1.6, label="Target")
    ax.plot(state, color=COLORS[0], lw=1.2, label="State")
    anchor = 65
    ax.plot([anchor, anchor], [state[anchor], target[anchor]], color="#9b2d65", lw=2)
    ax.set(
        xlim=(0, 128),
        ylim=(-1.25, 1.4),
        xticks=[0, 60, 120],
        yticks=[-1, 0, 1],
        xlabel="Time (steps)",
        ylabel="State",
    )
    ax.set_title(
        r"Tracking error: $|x_t-x_t^*|$", fontsize=10, color="#9b2d65", loc="left"
    )
    ax.legend(frameon=False, loc="lower left", fontsize=7, ncol=2)

    fig.text(ax.get_position().x0 - 0.025, 0.875, "c", fontsize=22, weight="bold")
    ax = fig.add_subplot(grid[1])
    for i, (condition, label, color) in enumerate(zip(order, labels, colors)):
        y = data[data.condition == condition].sort_values("seed").mae.to_numpy()
        ax.barh(
            i,
            y.mean(),
            color=color,
            alpha=0.25,
            xerr=None
            if condition in ("inverse", "zero")
            else y.std(ddof=1) / np.sqrt(n_seeds),
            capsize=3,
        )
        if condition in ("inverse", "zero"):
            ax.scatter([y.mean()], [i], marker="D", s=36, color=color, zorder=3)
        else:
            ax.scatter(
                y, i + np.linspace(-0.12, 0.12, n_seeds), s=20, color=color, zorder=3
            )
        ax.text(0.012, i - 0.27, label, fontsize=9, weight="bold", color=color)
        ax.text(
            max(0.43, data.mae.max() + 0.07) - 0.01,
            i,
            f"{y.mean():.3f}",
            ha="right",
            va="center",
            fontsize=9,
        )
    ax.set(
        yticks=[],
        ylim=(len(order) - 0.4, -0.65),
        xlim=(0, max(0.43, data.mae.max() + 0.07)),
        xlabel="Held-out tracking MAE (lower is better)",
        title="Tracking performance",
    )
    ax.text(
        0,
        -0.16,
        (
            f"Neural models: {n_seeds} seeds, mean ± SEM\n1,536 test episodes per trained model\nFixed references: {1536 * n_seeds:,} episodes each\nDiamonds: means, no training-seed SEM"
            if has_inverse
            else "Dots: 10 independent training seeds\nBars: mean ± SEM across seeds\n1,536 fresh test episodes per model\n550 updates; validation-best checkpoint"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )
    fig.text(ax.get_position().x0 - 0.025, 0.875, "d", fontsize=22, weight="bold")
    sub = grid[2].subgridspec(len(order), 1, hspace=0.28)
    for i, (condition, label, color) in enumerate(zip(order, labels, colors)):
        ax = fig.add_subplot(sub[i])
        for seed in [1] if condition in ("inverse", "zero") else seed_ids:
            ax.plot(
                traces[f"{condition}_{seed}"],
                color=color
                if condition in ("inverse", "zero")
                else SEED_COLORS[seed - 1],
                lw=1.5 if condition in ("inverse", "zero") else 0.85,
                alpha=1 if condition in ("inverse", "zero") else 0.85,
            )
        ax.plot(target, "--", color="black", lw=1.5, label="Target")
        ax.set(xlim=(0, 128), ylim=(-1.25, 1.25), yticks=[-1, 0, 1])
        ax.text(
            0.01,
            0.80,
            label,
            transform=ax.transAxes,
            fontsize=9,
            color=color,
            weight="bold",
        )
        if i < len(order) - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Time (simulation steps)")
        if i == 0:
            ax.set_title(
                (
                    "Same episode: neural seeds and fixed reference"
                    if has_inverse
                    else f"All {n_seeds} seeds on the same episode"
                ),
                pad=25,
            )
            ax.text(
                0,
                1.13,
                "Dashed black: target · Colored: physical states",
                transform=ax.transAxes,
                fontsize=9,
            )
            fig.text(
                ax.get_position().x0 - 0.025, 0.875, "e", fontsize=22, weight="bold"
            )
    fig.text(
        0.055,
        0.96,
        (
            "Prediction × efference-copy controls, with raw and inverse references"
            if has_inverse
            else "Prediction × efference-copy controls, with raw delayed-state reference"
        ),
        fontsize=16,
        weight="bold",
    )
    provenance_path = out / "provenance.json"
    if provenance_path.exists():
        metadata = json.loads(provenance_path.read_text())
        if "updates" in metadata:
            fig.text(
                0.055,
                0.915,
                f"{n_seeds} paired training seeds; {metadata['updates']:,} updates; validation-best checkpoints",
                fontsize=11,
            )
    if has_inverse:
        inverse_methods = json.loads((out / "inverse_methods.json").read_text())
        target_access = (
            "current target only"
            if inverse_methods["target_mode"] == "current"
            else "future target preview"
        )
        fig.text(
            0.055,
            0.065,
            "Inverse: true state + actual command history + known dynamics; "
            + target_access
            + ".",
            fontsize=9,
            color="#33785b",
        )
    fig.text(
        0.055,
        0.03,
        "Factorial controls: 22D messages. Raw reference: 2D, no sensory GRU.",
        fontsize=9,
        color="#555",
    )
    fig.text(
        0.98,
        0.03,
        "Standalone experiment • manuscript unchanged",
        ha="right",
        fontsize=9,
        color="#555",
    )
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"figure2c_e_matched_controls.{ext}", dpi=180)
    from matplotlib.transforms import Bbox

    panel_bounds = Bbox.from_extents(0.005, 0.13, 0.265, 0.91).transformed(
        fig.transFigure
    )
    panel_bounds = panel_bounds.transformed(fig.dpi_scale_trans.inverted())
    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            out / f"figure2c_tracking_task.{ext}", dpi=180, bbox_inches=panel_bounds
        )
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--training",
        type=Path,
        default=ROOT / "artifacts/two_module_factorial/training",
    )
    p.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/two_module_factorial/figure2c_e"
    )
    p.add_argument("--plot-only", action="store_true")
    p.add_argument(
        "--zero-reference",
        action="store_true",
        help="Add a fixed zero-nominal-command reference",
    )
    p.add_argument(
        "--inverse-target",
        choices=["current", "preview"],
        help="Add the privileged fixed inverse reference with explicit target access",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if not args.plot_only:
            evaluate(args.training, args.out)
        if args.inverse_target:
            from two_module_network._support.factorial.inverse_controller import add_reference

            add_reference(args.out, args.inverse_target)
        if args.zero_reference:
            from two_module_network._support.factorial.zero_controller import add_reference as add_zero

            add_zero(args.out)
        draw(args.out)


if __name__ == "__main__":
    main()
