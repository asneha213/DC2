"""Render current Figure 2 from saved matched-cohort results.

Architecture and task diagrams are approved vector assets. Tracking summaries,
shared trajectories, and acute EC ablation use the same ten-seed 2,200-update
cohort. No fallback to an older cohort or implicit manuscript write is allowed.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf
from two_module_network._support.factorial.figure2c_e import ORDER
from two_module_network._support.factorial.figure2c_e import COLORS
from two_module_network._support.factorial.figure2c_e import SEED_COLORS

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/two_module_factorial_long_2200/manuscript_10_seed_update"
DATA = ROOT / "artifacts/two_module_factorial_long_2200/evaluation_10_seeds"


def insert_task_illustration():
    """Replace the illustrative panel c after the current data panels are built."""
    baseline = OUT / "figure2_coordination.pdf"
    with (
        pymupdf.open(baseline) as result,
        pymupdf.open(DATA / "figure2c_tracking_task.pdf") as replacement,
    ):
        area = pymupdf.Rect(0, 416.25, 211, 812.25)
        result[0].draw_rect(area, color=None, fill=(1, 1, 1), overlay=True)
        height = area.width * replacement[0].rect.height / replacement[0].rect.width
        result[0].show_pdf_page(
            pymupdf.Rect(area.x0, area.y0, area.x1, area.y0 + height), replacement, 0
        )
        content = result.tobytes()
    baseline.write_bytes(content)
    with pymupdf.open(baseline) as result:
        result[0].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(
            baseline.with_suffix(".png")
        )


def main(argv=None):
    global DATA, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--illustration-only",
        action="store_true",
        help="Replace panel c only, preserving existing result panels verbatim",
    )
    opts = parser.parse_args(argv)
    DATA, OUT = opts.data, opts.out
    if opts.illustration_only:
        insert_task_illustration()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA / "tracking_by_seed.csv")
    traces = np.load(DATA / "trajectories.npz")
    seeds = sorted(data.loc[data.condition == "prediction_ec", "seed"].astype(int))
    n_seeds = len(seeds)
    order = ["inverse"] + ORDER + ["zero"]
    labels = [
        "Hand-designed controller",
        "$DC^2$ (Prediction + EC)",
        "Prediction, no EC",
        "Reconstruction + EC",
        "Reconstruction, no EC",
        "Raw delayed state",
        "Zero-command controller",
    ]
    colors = ["#33785b"] + COLORS + ["#555555"]
    plt.rcParams.update(
        {
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(12, 5.5))
    grid = fig.add_gridspec(
        1,
        4,
        width_ratios=[1, 1.4, 1.65, 0.8],
        left=0.055,
        right=0.985,
        bottom=0.13,
        top=0.88,
        wspace=0.45,
    )
    target = traces["target"]
    ax = fig.add_subplot(grid[0])
    ax.plot(target, "--", color="black", lw=1.2, label="Target")
    ax.plot(traces["prediction_ec_1"], color=COLORS[0], lw=1, label="State")
    ax.set(
        xlabel="Time (steps)", ylabel="Scalar state", xlim=(0, 128), ylim=(-1.4, 1.4)
    )
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("Tracking task", fontsize=11)
    ax = fig.add_subplot(grid[1])
    for i, (key, label, color) in enumerate(zip(order, labels, colors)):
        v = data.loc[data.condition == key, "mae"].to_numpy()
        ax.barh(
            i,
            v.mean(),
            color=color,
            alpha=0.25,
            xerr=None
            if key in ("inverse", "zero")
            else v.std(ddof=1) / np.sqrt(n_seeds),
            capsize=2,
        )
        ax.scatter(
            [v.mean()] if key in ("inverse", "zero") else v,
            [i]
            if key in ("inverse", "zero")
            else i + np.linspace(-0.12, 0.12, n_seeds),
            marker="D" if key in ("inverse", "zero") else "o",
            s=15,
            color=color,
        )
        ax.text(0.006, i - 0.29, label, color=color, fontsize=8.8, weight="bold")
    ax.set(
        xlim=(0, 0.40), ylim=(len(order) - 0.5, -0.65), yticks=[], xlabel="Tracking MAE"
    )
    ax.set_title("Held-out performance", fontsize=11)
    sub = grid[2].subgridspec(len(order), 1, hspace=0.48)
    for i, (key, label, color) in enumerate(zip(order, labels, colors)):
        ax = fig.add_subplot(sub[i])
        for seed in [1] if key in ("inverse", "zero") else seeds:
            ax.plot(
                traces[f"{key}_{seed}"],
                color=color if key in ("inverse", "zero") else SEED_COLORS[seed - 1],
                lw=0.75,
                alpha=0.85,
            )
        ax.plot(target, "--", color="black", lw=1)
        ax.set(xlim=(0, 128), ylim=(-1.3, 1.3), yticks=[-1, 1])
        ax.set_title(label, fontsize=8.5, color=color, loc="left", pad=1)
        ax.tick_params(labelsize=8, labelbottom=i == len(order) - 1)
        if i == len(order) - 1:
            ax.set_xlabel("Time (steps)")
    ax = fig.add_subplot(grid[3])
    acute_path = DATA / "acute_ec_ablation_by_seed.csv"
    if not acute_path.exists():
        raise FileNotFoundError(
            f"Missing current-cohort acute EC results: {acute_path}"
        )
    acute = pd.read_csv(acute_path)
    values = acute[["intact", "ec_zeroed"]].to_numpy()
    for row in values:
        ax.plot([0, 1], row, "o-", color="#007e9c", alpha=0.45, ms=3, lw=0.8)
    ax.errorbar(
        [0, 1],
        values.mean(0),
        yerr=values.std(0, ddof=1) / np.sqrt(len(values)),
        fmt="ko",
        capsize=4,
        ms=4,
    )
    ax.set(
        xticks=[0, 1],
        xticklabels=["Intact", "EC zeroed"],
        ylabel="Tracking MAE",
        xlim=(-0.35, 1.35),
    )
    ax.tick_params(axis="x", labelsize=9, rotation=25)
    ax.set_title("Acute EC removal", fontsize=10)
    ymax = values.max() + 0.008
    ax.plot(
        [0, 0, 1, 1], [ymax - 0.002, ymax, ymax, ymax - 0.002], color="black", lw=0.8
    )
    from scipy.stats import ttest_rel
    p_acute = ttest_rel(values[:, 1], values[:, 0]).pvalue
    ax.text(0.5, ymax, "*" if p_acute < .05 else "ns", ha="center", va="bottom")
    ax.set_ylim(top=ymax + 0.01)
    for index, letter in enumerate("cdef"):
        pos = grid[index].get_position(fig)
        fig.text(pos.x0 - 0.025, 0.95, letter, fontsize=18, weight="bold")
    fig.savefig(OUT / "panels_c_f.pdf")
    plt.close(fig)

    # Approved diagrams are static assets, not a dependency on an earlier
    # manuscript PDF. Statistical panels above use the current 2,200-update cohort.
    original = pymupdf.open(
        ROOT / "two_module_network/manuscript_assets/figure2_architecture.pdf"
    )
    topheight = 416.25
    result = pymupdf.open()
    combined = result.new_page(width=864, height=topheight + 396)
    combined.show_pdf_page(pymupdf.Rect(0, 0, 864, topheight), original, 0)
    bottom = pymupdf.open(OUT / "panels_c_f.pdf")
    combined.show_pdf_page(pymupdf.Rect(0, topheight, 864, topheight + 396), bottom, 0)
    result.save(OUT / "figure2_coordination.pdf")
    combined.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(
        OUT / "figure2_coordination.png"
    )
    result.close()
    original.close()
    bottom.close()
    insert_task_illustration()
    print(f"Built {OUT / 'figure2_coordination.pdf'}")


if __name__ == "__main__":
    main()
