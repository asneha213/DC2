"""Plot completed matched-control runs without retraining or reevaluating."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .training import CONDITIONS

LABELS = [
    "Prediction + EC",
    "Prediction, no EC",
    "Reconstruction + EC",
    "Reconstruction, no EC",
    "Raw delayed",
]
COLORS = ["#2066ac", "#72a9cf", "#c65c24", "#e4a567", "#656b73"]


def save(fig, out, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/four_module_controls"))
    p.add_argument("--seed", type=int, default=18)
    p.add_argument("--smooth", type=int, default=25)
    a = p.parse_args(argv)
    if a.smooth < 1:
        p.error("--smooth must be positive")
    out = a.root / "plots" / f"seed_{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    histories, evaluations, configs = [], [], []
    for condition in CONDITIONS:
        folder = a.root / condition / f"seed_{a.seed}"
        if not (folder / "complete.json").exists():
            raise ValueError(f"Incomplete run: {folder}")
        cfg = json.loads((folder / "run.json").read_text())["config"]
        hist = pd.read_csv(folder / "bg_motor_training.csv")
        if len(hist) != cfg["updates"] or hist["update"].iloc[-1] != cfg["updates"]:
            raise ValueError(f"Incomplete history: {folder}")
        with np.load(folder / "evaluation.npz") as archive:
            ev = {k: archive[k] for k in archive.files}
        histories.append(hist)
        evaluations.append(ev)
        configs.append(cfg)
    for cfg, ev in zip(configs, evaluations):
        for key in ("seed", "updates", "horizon", "eval_episodes", "n_envs"):
            assert cfg[key] == configs[0][key], key
        np.testing.assert_array_equal(ev["gain"], evaluations[0]["gain"])
    n = len(evaluations[0]["pos"])
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    ax = axes.flat[0]
    for h, label, color in zip(histories, LABELS, COLORS):
        ax.plot(
            h["update"],
            h["mean_episode_return"].rolling(a.smooth, min_periods=1).mean(),
            color=color,
            label=label,
            lw=1.8,
        )
    ax.set(
        title=f"Training return ({a.smooth}-update trailing mean)",
        xlabel="Training update",
        ylabel="PPO episode return",
    )
    rows = []
    for condition, ev in zip(CONDITIONS, evaluations):
        cross = ev["transition_reward_site_crossing"].astype(bool)
        rows.append(
            {
                "condition": condition,
                "seed": a.seed,
                "environment_return": ev["transition_environment_reward"].sum(1).mean(),
                "completion_percent": ev["transition_end_crossed"][:, -1].mean() * 100,
                "final_distance_cm": ev["transition_distance"][:, -1].mean(),
                "crossing_command": ev["transition_applied_action"][cross].mean()
                if cross.any()
                else np.nan,
                "crossing_displacement": ev["transition_dx"][cross].mean()
                if cross.any()
                else np.nan,
                "crossing_count": int(cross.sum()),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(out / "evaluation_metrics.csv", index=False)
    appendix, appendix_axes = plt.subplots(1, 3, figsize=(10.8, 3.5))
    appendix_panels = [
        ("environment_return", "Environment return", "Return / session"),
        ("completion_percent", "Reached 100-cm endpoint", "Sessions (%)"),
        (
            "crossing_command",
            "Speed at reward crossings",
            "Delayed wheel-speed command",
        ),
    ]
    tick_labels = [
        "Pred\n+ EC",
        "Pred\nno EC",
        "Recon\n+ EC",
        "Recon\nno EC",
        "Raw\ndelayed",
    ]
    for letter, ax, (key, title, ylabel) in zip("abc", appendix_axes, appendix_panels):
        bars = ax.bar(range(5), table[key], color=COLORS, width=0.72)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.set(title=title, ylabel=ylabel, xticks=range(5), xticklabels=tick_labels)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_ylim(0, 110 if key == "completion_percent" else table[key].max() * 1.2)
        ax.text(
            -0.16, 1.07, letter, transform=ax.transAxes, fontsize=14, fontweight="bold"
        )
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    appendix.tight_layout(w_pad=2)
    save(appendix, out, "appendix_navigation_controls")
    panels = [
        ("environment_return", "Evaluation environment return", "Return / session"),
        ("completion_percent", "Reached the 100-cm endpoint", "Sessions (%)"),
        ("final_distance_cm", "Evaluation distance traveled", "Distance (cm)"),
        (
            "crossing_command",
            "Delayed command at reward crossings",
            "Wheel-speed command",
        ),
        (
            "crossing_displacement",
            "Displacement at reward crossings",
            "Corridor displacement (cm / step)",
        ),
    ]
    short = ["Pred\n+ EC", "Pred\nno EC", "Recon\n+ EC", "Recon\nno EC", "Raw\ndelayed"]
    for ax, (key, title, ylabel) in zip(axes.flat[1:], panels):
        bars = ax.bar(range(5), table[key], color=COLORS, width=0.7)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set(title=title, ylabel=ylabel, xticks=range(5), xticklabels=short)
        ax.set_ylim(0, max(table[key].max() * 1.22, 0.01))
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    fig.suptitle(
        f"Four-module controls • seed {a.seed} • {configs[0]['updates']:,} updates • {n} evaluation sessions",
        fontsize=16,
        y=0.98,
    )
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.943),
        ncol=5,
        frameon=False,
    )
    fig.text(
        0.5,
        0.02,
        "One trained seed per condition; descriptive means, no across-seed uncertainty.  "
        "Training return includes BG vigor cost; evaluation environment return excludes it.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.89), h_pad=3)
    save(fig, out, "comparison")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey="row")
    gain = evaluations[0]["gain"][:, 0]
    q1, q2 = np.quantile(gain, [1 / 3, 2 / 3])
    groups = [gain <= q1, (gain > q1) & (gain < q2), gain >= q2]
    edges = np.linspace(0, 100, 41)
    centers = (edges[:-1] + edges[1:]) / 2
    behavior_rows = []
    for col, (group, name) in enumerate(
        zip(groups, ["Low gain", "Middle gain", "High gain"])
    ):
        for condition, ev, color, label in zip(CONDITIONS, evaluations, COLORS, LABELS):
            pos = ev["pos"][group].ravel()
            for row, key in enumerate(["action", "transition_dx"]):
                vals = ev[key][group].ravel()
                means = []
                for left, right, center in zip(edges[:-1], edges[1:], centers):
                    mask = (pos >= left) & (pos < right)
                    mean = vals[mask].mean() if mask.any() else np.nan
                    means.append(mean)
                    behavior_rows.append(
                        {
                            "condition": condition,
                            "gain_group": name,
                            "quantity": key,
                            "position_cm": center,
                            "mean": mean,
                            "sample_count": int(mask.sum()),
                        }
                    )
                axes[row, col].plot(centers, means, color=color, label=label, lw=2)
        axes[0, col].set_title(f"{name} ({group.sum()} sessions)")
        for ax in axes[:, col]:
            ax.axvline(75, color="#444444", ls=":", lw=1.2)
            ax.grid(alpha=0.15)
            ax.set_xlim(0, 100)
        axes[1, col].set_xlabel("Position before transition (cm)")
    axes[0, 0].set_ylabel("Newly issued wheel-speed command")
    axes[1, 0].set_ylabel("Physical displacement (cm / step)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=5,
        frameon=False,
    )
    fig.suptitle(
        f"Command versus physical movement • seed {a.seed}", fontsize=16, y=0.985
    )
    fig.text(
        0.5,
        0.025,
        "Dotted line: reward site (75 cm). Curves pool observed time points in 2.5-cm bins; blank segment excluded.\n"
        "The newly issued command acts after the actuator delay; displacement reflects delayed command, gain, gating, and noise.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.88), h_pad=2)
    save(fig, out, "behavior_by_gain")
    pd.DataFrame(behavior_rows).to_csv(out / "behavior_by_gain.csv", index=False)
    print(out.resolve())


if __name__ == "__main__":
    main()
