"""Figure 4 d-g from corrected joint seed-18 intact-HPC saved results."""

# Public entry point for training return, velocity by gain, BG expectations,
# and module losses. Reads three saved CSV summaries; it does not retrain.
# Require at least 1,200 updates and a complete consecutive training history.
# Run: python -m four_module_network.figure4d_g --help

from ._paths import RESULTS, arguments
from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build(out, source=None, stem="figure4_seed18_training"):
    source = Path(source) if source is not None else RESULTS
    history = pd.read_csv(source / "bg_motor_training.csv")
    velocity = pd.read_csv(source / "motor_velocity_by_position_gain.csv")
    reward = pd.read_csv(source / "bg_reward_expectation_by_position.csv")
    assert len(history) >= 1200 and history["update"].tolist() == list(
        range(1, len(history) + 1)
    )
    with plt.rc_context(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "axes.linewidth": 1.4,
            "font.weight": "normal",
            "axes.labelweight": "medium",
            "axes.titleweight": "semibold",
            "axes.labelcolor": "#111111",
            "text.color": "#111111",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
        }
    ):
        fig, axes = plt.subplots(1, 4, figsize=(16, 3.15))
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.20, top=0.77, wspace=0.42)
        ax = axes[0]
        ax.plot(
            history["update"],
            history["mean_episode_return"],
            color="#1f77b4",
            alpha=0.35,
            lw=0.8,
            label="Raw",
        )
        ax.plot(
            history["update"],
            history["mean_episode_return"]
            .rolling(15, center=True, min_periods=1)
            .mean(),
            color="#1f77b4",
            lw=2.7,
            label="15-update mean",
        )
        ax.set(
            title="Mean episode return",
            xlabel="Training update",
            ylabel="Training return",
        )
        ax.legend(frameon=False)
        ax = axes[1]
        for group, label in [
            ("low", "Low gain"),
            ("mid", "Middle gain"),
            ("high", "High gain"),
        ]:
            d = velocity[velocity.gain_group == group]
            ax.plot(d.position, d.wheel_velocity, label=label, lw=2.35)
        ax.axvline(75, color="#777777", ls="--", lw=1.25)
        ax.set(
            title="Motor velocity under\nhidden variable gain",
            xlabel="Corridor position (cm)",
            ylabel="Motor command",
        )
        ax.legend(frameon=False)
        ax = axes[2]
        for gamma, d in reward.groupby("gamma", sort=True):
            ax.plot(d.position, d.value, label=rf"$\gamma={gamma:.2f}$", lw=2.35)
        ax.axvline(75, color="#777777", ls="--", lw=1.25)
        ax.set(
            title="BG reward expectation",
            xlabel="Corridor position (cm)",
            ylabel="Expected discounted reward",
        )
        ax.legend(frameon=False)
        ax = axes[3]
        for key, label, color in [
            ("rep_vis", "VIS", "#0000b3"),
            ("rep_hpc_successor_features", "HPC", "#600060"),
            ("bg_loss", "BG", "#009900"),
        ]:
            ax.plot(history["update"], history[key], label=label, color=color, lw=1.8)
        ax.set(title="Module training losses", xlabel="Training update", ylabel="Loss")
        ax.legend(frameon=False)
        for ax, letter in zip(axes, "defg"):
            ax.text(
                -0.17,
                1.18,
                letter,
                transform=ax.transAxes,
                fontsize=20,
                fontweight="bold",
            )
            ax.tick_params(labelsize=10, width=1.25)
        fig.savefig(out / f"{stem}.pdf")
        fig.savefig(out / f"{stem}.png", dpi=180)
        plt.close(fig)
    return out / f"{stem}.pdf"


if __name__ == "__main__":
    args = arguments(__doc__, "figure4d_g")
    build(args.out, args.results, "figure4d_g")
