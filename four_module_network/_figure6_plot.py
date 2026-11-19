"""Plot the two retained Figure 6 BOLD panels from the existing seed-18 fits."""

# Render the 32 BOLD comparisons as two rows, one per generating proxy.
# CSV values are fractions of explained variance; multiply by 100 to display
# percentage points. Stars/daggers mark positive/negative significant gains.
# No fitting occurs here; DATA and OUT are supplied by figure6.py.

from pathlib import Path
import hashlib, json
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ._paths import ROOT

OUT = ROOT / "artifacts/figure6_bold_only"
DATA = (
    ROOT
    / "results_four_module_hpc_module_only_seed18/manuscript_replication/figure6_analysis/bold_associations.csv"
)


def main(
    causal=None,
    speed_summary=None,
    intervention_title="Frozen-network communication interventions",
    behavior_metric="crossing_speed",
    bold_subtitle=None,
):
    if behavior_metric not in ("crossing_speed", "task_return"):
        raise ValueError(behavior_metric)
    if speed_summary is not None and behavior_metric != "crossing_speed":
        raise ValueError("Speed override requires crossing_speed")
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(14, 9.2 if causal is not None else 5.5))
    if bold_subtitle is not None:
        fig.text(0.5, 0.995, bold_subtitle, ha="center", va="top", fontsize=9)
    grid = fig.add_gridspec(
        3 if causal is not None else 2,
        4,
        left=0.07,
        right=0.99,
        bottom=0.06 if causal is not None else 0.09,
        top=0.91 if causal is not None else (0.82 if bold_subtitle else 0.85),
        hspace=1.1,
        wspace=0.50,
    )
    regions = ["VIS", "HPC", "BG", "MOTOR"]
    colors = ["#377EB8", "#8555A5", "#38976D", "#D77F28"]
    signals = [
        "event_outcome",
        "physical_velocity",
        "physical_magnitude",
        "reward_proximity",
    ]
    labels = [
        "Reward outcome\n(environment time)",
        "Wheel velocity",
        "Wheel velocity absolute\nchange",
        "Reward proximity",
    ]
    if causal is not None:
        behavior = pd.read_csv(causal / "behavior_summary.csv")
        if speed_summary is not None:
            behavior = pd.read_csv(speed_summary).rename(
                columns={
                    "speed": "mean",
                    "speed_low": "ci_low",
                    "speed_high": "ci_high",
                }
            )
            behavior["metric"] = "crossing_speed"
        decoding = pd.read_csv(causal / "decoding_summary.csv")
        conditions = [
            "intact",
            "VIS_to_MOTOR",
            "HPC_to_MOTOR",
            "HPC_to_BG",
            "BG_to_MOTOR",
        ]
        ticklabels = ["Intact", "VIS→MOTOR", "HPC→MOTOR", "HPC→BG", "BG→MOTOR"]
        titles = [
            "Total task return"
            if behavior_metric == "task_return"
            else "Speed at reward crossing",
            "Position decoding",
            "Wheel velocity decoding",
            "Reward proximity decoding",
        ]
        for k, title in enumerate(titles):
            ax = fig.add_subplot(grid[0, k])
            ax.text(
                -0.20,
                1.16,
                "abcd"[k],
                transform=ax.transAxes,
                fontsize=16,
                weight="bold",
            )
            ax.set_title(title, fontsize=10, pad=8)
            if k == 0:
                d = (
                    behavior[behavior.metric == behavior_metric]
                    .set_index("condition")
                    .loc[conditions]
                )
                ax.bar(range(5), d["mean"], color=["#555555", *colors], width=0.65)
                ax.errorbar(
                    range(5),
                    d["mean"],
                    yerr=[d["mean"] - d.ci_low, d.ci_high - d["mean"]],
                    fmt="none",
                    color="black",
                    capsize=2,
                    lw=0.8,
                )
                ax.set_ylabel(
                    "Return per session"
                    if behavior_metric == "task_return"
                    else "Wheel speed (cm/step)"
                )
                ax.set_ylim(
                    0,
                    float(d.ci_high.max()) * 1.12
                    if behavior_metric == "task_return"
                    else 1.12,
                )
                if speed_summary is not None:
                    ax.set_title(
                        "Speed at reward crossing\n10 seeds; sensory delay 6 steps",
                        fontsize=9,
                        pad=8,
                    )
            else:
                variable = ["Position", "Wheel velocity", "Reward proximity"][k - 1]
                for j, (region, color, marker) in enumerate(
                    zip(regions, colors, ["o", "s", "^", "D"])
                ):
                    d = (
                        decoding[
                            (decoding.variable == variable)
                            & (decoding.region == region)
                        ]
                        .set_index("condition")
                        .loc[conditions]
                    )
                    x = range(5)
                    ax.errorbar(
                        x,
                        d.skill,
                        yerr=[d.skill - d.ci_low, d.ci_high - d.skill],
                        fmt=marker,
                        linestyle="--",
                        linewidth=1.2,
                        color=color,
                        label=region,
                        markersize=4,
                        elinewidth=0.8,
                        capsize=1.5,
                    )
                ax.set_ylim(0, 1.04)
                ax.set_ylabel("Held-out decoding skill")
                if k == 1:
                    ax.legend(ncol=2, fontsize=7, frameon=False, loc="lower left")
            ax.set_xticks(range(5), ticklabels, rotation=40, ha="right", fontsize=8)
            ax.set_xlabel("Replaced pathway", fontsize=9)
            ax.grid(axis="y", alpha=0.15)
            ax.set_axisbelow(True)
        fig.text(0.07, 0.974, intervention_title, fontsize=13, weight="bold")
    for row, (proxy, title) in enumerate(
        [
            ("activity", "Simulated BOLD from activity magnitude"),
            ("updating", "Simulated BOLD from hidden-state updating"),
        ]
    ):
        gridrow = row + (1 if causal is not None else 0)
        box = grid[gridrow, 0].get_position(fig)
        fig.text(
            0.025,
            box.y1 + (0.055 if causal is not None else 0.10),
            ("ef" if causal is not None else "ab")[row],
            fontsize=16,
            weight="bold",
        )
        fig.text(
            0.07,
            box.y1 + (0.055 if causal is not None else 0.10),
            title,
            fontsize=13,
            weight="bold",
        )
        for k, (signal, label) in enumerate(zip(signals, labels)):
            ax = fig.add_subplot(grid[gridrow, k])
            d = df[(df.proxy == proxy) & (df.signal == signal)].set_index("region")
            if not np.isfinite(d.incremental_r2).any():
                ax.set_title(label, fontsize=10, pad=6)
                ax.text(
                    0.5,
                    0.5,
                    "Unavailable\nNo outcome variation",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=9,
                )
                ax.set_xticks(range(4), regions, fontsize=9)
                ax.set_yticks([])
                continue
            for j, r in enumerate(regions):
                v = d.loc[r]
                y = v.incremental_r2 * 100
                lo = v.ci_low * 100
                hi = v.ci_high * 100
                ax.bar(j, y, width=0.65, color=colors[j])
                ax.errorbar(
                    j,
                    y,
                    yerr=[[y - lo], [hi - y]],
                    fmt="none",
                    ecolor="#333",
                    capsize=2,
                    lw=0.8,
                )
                adjusted_p = v["p_adjusted"] if "p_adjusted" in d.columns else v.q
                mark = ("*" if y > 0 else "†") if adjusted_p < 0.05 else "ns"
                ax.annotate(
                    mark,
                    (j, hi),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
            ax.set_title(label, fontsize=10, pad=6)
            ax.set_xticks(range(4), regions, fontsize=9)
            ax.tick_params(axis="y", labelsize=9)
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.axhline(0, color="#777", lw=0.5)
            ax.grid(axis="y", alpha=0.15)
            ax.set_axisbelow(True)
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + 0.22 * (hi - lo))
            ax.locator_params(axis="y", nbins=4)
            if k == 0:
                ax.set_ylabel("Additional $R^2$ (pp)", fontsize=10)
    stem = "figure6_combined" if causal is not None else "figure6_bold_only"
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(OUT / f"{stem}.{ext}", dpi=220)
    plt.close(fig)
    df.assign(
        panel=df.proxy.map(
            {"activity": "e", "updating": "f"}
            if causal is not None
            else {"activity": "a", "updating": "b"}
        )
    ).to_csv(
        OUT / ("combined_bold_data.csv" if causal is not None else "plotted_data.csv"),
        index=False,
    )
    (
        OUT / ("combined_provenance.json" if causal is not None else "provenance.json")
    ).write_text(
        json.dumps(
            {
                "source": str(DATA),
                "speed_override": {
                    "path": str(speed_summary),
                    "sha256": hashlib.sha256(
                        Path(speed_summary).read_bytes()
                    ).hexdigest(),
                    "scope": "Panel a only; other panels retain their original data.",
                }
                if speed_summary is not None
                else None,
                "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
                "change": "Prepended intervention speed and three population-decoding dashed-line panels; BOLD rows relabeled e/f. No refitting."
                if causal is not None
                else "BOLD-only panels a/b; no refitting.",
                "causal_sources": {
                    name: {
                        "path": str(causal / name),
                        "sha256": hashlib.sha256(
                            (causal / name).read_bytes()
                        ).hexdigest(),
                    }
                    for name in ("behavior_summary.csv", "decoding_summary.csv")
                }
                if causal is not None
                else {},
            },
            indent=2,
        )
    )
