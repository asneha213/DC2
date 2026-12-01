"""Build current manuscript Figures 4--6 from their saved numerical analyses.

Run ``python -m four_module_network._support.manuscript --install`` to refresh manuscript
assets. No training, fitting, source-PDF patch chain, or caption editing occurs.
See README.md for commands that recompute each analysis from checkpoints.
"""

import argparse
import shutil
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf
from scipy import stats
from four_module_network._support._manuscript import ROOT
from four_module_network._support._manuscript import ART
from four_module_network._support._manuscript import CURRENT
from four_module_network._support._manuscript import EXAMPLE
from four_module_network._support._manuscript import SILENCING
from four_module_network._support._manuscript import ASSETS
from four_module_network._support._manuscript import REGIONS
from four_module_network._support._manuscript import COLORS
from four_module_network._support._manuscript import SEEDS
from four_module_network._support._manuscript import Sources
from four_module_network._support._manuscript import seed_interval
from four_module_network._support._manuscript import save
from four_module_network._support._manuscript import style


def figure4(out, sources):
    """Preserved architecture diagram plus newly rendered ten-seed summaries."""
    history = sources.table(CURRENT / "figure4/training_seed_scores.csv")
    spatial = sources.table(CURRENT / "figure4/spatial_seed_scores.csv")
    assert set(history.seed) == set(spatial.seed) == set(SEEDS)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.19, top=0.79, wspace=0.43)

    def curve(ax, x, values, label, color):
        mean, lo, hi = seed_interval(values)
        ax.plot(x, mean, color=color, label=label, lw=1.7)
        ax.fill_between(x, lo, hi, color=color, alpha=0.18)

    x = np.sort(history[history.seed == SEEDS[0]]["update"].unique())
    histories = [history[history.seed == seed].sort_values("update") for seed in SEEDS]
    assert all(len(h) == len(x) for h in histories)
    curve(
        axes[0],
        x,
        [
            h.mean_episode_return.rolling(15, center=True, min_periods=1).mean().values
            for h in histories
        ],
        "Return",
        COLORS[0],
    )
    for panel, ax, labels, colors in [
        (
            "e",
            axes[1],
            ["Low gain", "Middle gain", "High gain"],
            ["#377eb8", "#ff7f0e", "#38976d"],
        ),
        (
            "f",
            axes[2],
            ["0.5", "0.8", "0.95", "0.99"],
            ["#377eb8", "#ff7f0e", "#38976d", "#d62728"],
        ),
    ]:
        for label, color in zip(labels, colors):
            values = (
                spatial[(spatial.panel == panel) & (spatial.series == label)]
                .pivot(index="seed", columns="x", values="value")
                .loc[SEEDS]
            )
            curve(
                ax,
                values.columns,
                values.to_numpy(),
                label if panel == "e" else f"γ={label}",
                color,
            )
    for key, label, color in [
        ("rep_vis", "VIS", "#0000b3"),
        ("rep_hpc_successor_features", "HPC", "#600060"),
        ("bg_loss", "BG", "#009900"),
    ]:
        curve(axes[3], x, [h[key].values for h in histories], label, color)
    for ax, title, ylabel, letter in zip(
        axes,
        [
            "Training return",
            "Motor velocity by gain",
            "BG reward expectation",
            "Module training losses",
        ],
        [
            "Training return",
            "Motor command (cm/step)",
            "Expected discounted reward",
            "Loss",
        ],
        "defg",
    ):
        ax.set(
            title=title,
            ylabel=ylabel,
            xlabel="Corridor position (cm)" if letter in "ef" else "Training update",
        )
        ax.text(-0.17, 1.12, letter, transform=ax.transAxes, weight="bold", fontsize=20)
        if letter in "ef":
            ax.axvline(75, color="gray", ls="--", lw=1)
        if letter != "d":
            ax.legend(frameon=False, fontsize=8)
    save(fig, out, "figure4d_g")
    with (
        pymupdf.open(sources.use(ASSETS / "figure4_architecture.pdf")) as top,
        pymupdf.open(out / "figure4d_g.pdf") as bottom,
    ):
        doc = pymupdf.open()
        page = doc.new_page(width=1152, height=987)
        page.show_pdf_page(pymupdf.Rect(0, 0, 1152, 713.2), top, 0)
        page.show_pdf_page(pymupdf.Rect(0, 713.2, 1152, 987), bottom, 0)
        doc.save(out / "placefields_four_regions.pdf")
        doc.close()
    render_pdf(out / "placefields_four_regions.pdf")


def figure5(out, sources):
    """Render a,c,d--f from arrays/tables; preserve the published comparison b."""
    spatial = sources.arrays(
        EXAMPLE / "spatial/figure5abcd_hpc_module_only_plot_data.npz"
    )
    encoding = sources.arrays(EXAMPLE / "fits/encoding/model_results.npz")
    names = sources.json(EXAMPLE / "fits/encoding/methods.json")["features"]
    summary = sources.table(CURRENT / "figure5/summary.csv")
    scores = sources.table(CURRENT / "figure5/seed_scores.csv")
    assert set(scores.seed) == set(SEEDS)
    fig = plt.figure(figsize=(16, 19.6))
    # Absolute row positions preserve space for the experimental vector panel.
    for j, region in enumerate(REGIONS):
        ax = fig.add_axes([0.06 + j * 0.222, 0.83, 0.17, 0.135])
        values = spatial.get(f"{region}_display_percent", np.empty((0, 40)))
        n = len(values)
        if n == 0:
            ax.text(.5,.5,"No reliable units",ha="center",transform=ax.transAxes)
            values = np.full((1, 40), np.nan)
        im = ax.imshow(
            values,
            origin="lower",
            aspect="auto",
            extent=[0, 100, 0, max(n, 1)],
            vmin=70,
            vmax=100,
            cmap="gray_r",
            interpolation="nearest",
        )
        ax.set_title(f"{region} ({n} units)", fontsize=11)
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
        for position, label, color in [
            (10, "A", "#8c7cff"),
            (30, "B", "#ff7e84"),
            (50, "A", "#8c7cff"),
            (70, "B", "#ff7e84"),
            (90, "A", "#8c7cff"),
        ]:
            ax.plot(
                [position - 2, position + 2],
                [-0.04, -0.04],
                transform=ax.get_xaxis_transform(),
                clip_on=False,
                color=color,
                lw=2,
            )
            ax.text(
                position,
                -0.12,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                color=color,
                fontsize=8,
            )
        ax.plot(
            [-0.03, -0.03],
            [0, 20],
            transform=ax.get_yaxis_transform(),
            clip_on=False,
            color="black",
            lw=1.5,
        )
        if j == 0:
            ax.text(
                -0.06,
                10,
                "20 units",
                transform=ax.get_yaxis_transform(),
                rotation=90,
                ha="right",
                va="center",
                fontsize=8,
            )
        if j == 3:
            ax.plot(
                [80, 100],
                [-0.18, -0.18],
                transform=ax.get_xaxis_transform(),
                clip_on=False,
                color="black",
            )
            ax.text(
                90,
                -0.25,
                "20 cm",
                transform=ax.get_xaxis_transform(),
                ha="center",
                fontsize=8,
            )
    fig.colorbar(
        im,
        cax=fig.add_axes([0.91, 0.83, 0.012, 0.135]),
        label="Normalized response (%)",
    )
    alpha, mag, keep, regions = [
        encoding[k] for k in ("alpha", "magnitude", "keep", "regions")
    ]
    limit = np.max(abs(alpha[keep])) if keep.any() else 1.0
    encoding_axes = []
    for j, region in enumerate(REGIONS):
        ax = fig.add_axes([0.06 + j * 0.222, 0.375, 0.16, 0.165])
        encoding_axes.append(ax)
        ids = np.flatnonzero((regions == region) & keep)
        ids = ids[np.lexsort((alpha[ids].sum(1), np.argmax(mag[ids], axis=1)))]
        im = ax.imshow(
            alpha[ids] if len(ids) else np.full((1, alpha.shape[1]), np.nan),
            aspect="auto",
            cmap="bwr",
            vmin=-limit,
            vmax=limit,
            interpolation="nearest",
        )
        ax.set_title(
            f"{region}\n{len(ids)}/{sum(regions == region)} selected", fontsize=10
        )
        ax.set_xticks(range(8), names, rotation=55, ha="right", fontsize=8)
        if j == 0:
            ax.set_ylabel("Unit (ordered row)")
    fig.colorbar(
        im,
        cax=fig.add_axes([0.91, 0.375, 0.012, 0.165]),
        label="Signed encoding coefficient: Σ β(t)",
    )
    axes = [
        fig.add_axes(r)
        for r in [
            [0.09, 0.085, 0.34, 0.14],
            [0.515, 0.085, 0.275, 0.14],
            [0.855, 0.085, 0.12, 0.14],
        ]
    ]
    continuous = names[:6]
    for j, (region, color, marker) in enumerate(
        zip(REGIONS, COLORS, ["o", "s", "^", "D"])
    ):
        d = (
            summary[(summary.panel == "m") & (summary.region == region)]
            .set_index("variable")
            .loc[names]
        )
        x = np.arange(8) + (j - 1.5) * 0.18
        axes[0].bar(x, d["mean"], width=0.18, color=color, label=region)
        axes[0].errorbar(
            x,
            d["mean"],
            yerr=[d["mean"] - d.ci_low, d.ci_high - d["mean"]],
            fmt="none",
            color="#333",
            capsize=2,
            lw=0.7,
        )
        d = (
            summary[(summary.region == region) & (summary.metric == "skill")]
            .set_index("variable")
            .loc[continuous]
        )
        axes[1].errorbar(
            np.arange(6) + (j - 1.5) * 0.035,
            d["mean"],
            yerr=[d["mean"] - d.ci_low, d.ci_high - d["mean"]],
            fmt=marker + "--",
            color=color,
            ms=4,
            capsize=2,
            label=region,
        )
        v = summary[(summary.region == region) & (summary.metric == "auc")].iloc[0]
        axes[2].errorbar(
            j,
            v["mean"],
            yerr=[[v["mean"] - v.ci_low], [v.ci_high - v["mean"]]],
            fmt=marker,
            color=color,
            capsize=3,
        )
        individual = scores[(scores.region == region) & (scores.metric == "auc")].score
        axes[2].scatter(
            j + np.linspace(-0.12, 0.12, len(individual)),
            individual,
            s=9,
            color=color,
            alpha=0.35,
        )
    for ax, labels, title in zip(
        axes,
        [names, continuous, REGIONS],
        ["Encoding modulation strength", "Population decoding", "Reward outcome"],
    ):
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
    axes[0].set_xticks(range(len(names)), [name.replace(" ", "\n", 1) for name in names], rotation=45, ha="right", fontsize=8)
    axes[0].set_ylabel("Mean seed median\nΣ |β(t)|")
    axes[0].legend(frameon=False, ncol=2, fontsize=8)
    axes[1].set(ylabel="Held-out decoding skill\n(null = 0)", ylim=(0, 1))
    axes[1].legend(frameon=False, ncol=2, fontsize=8, loc="lower left")
    axes[2].set(ylabel="ROC AUC", ylim=(0.45, 1.02))
    axes[2].axhline(0.5, color="gray", ls=":", lw=1)
    for letter, x, y in [
        ("a", 0.025, 0.98),
        ("c", 0.025, 0.575),
        ("d", 0.025, 0.245),
        ("e", 0.465, 0.245),
        ("f", 0.83, 0.245),
    ]:
        fig.text(x, y, letter, weight="bold", fontsize=22)
    # Larger manuscript typography; positions above reserve room for longer labels.
    from matplotlib.text import Text
    for text in fig.findobj(match=Text):
        if text.get_fontsize() < 22:
            text.set_fontsize(text.get_fontsize() * 1.8)
    # Further enlarge c/d while keeping the saved data and plotting style intact.
    for ax in [*encoding_axes, axes[0]]:
        for text in ax.findobj(match=Text):
            text.set_fontsize(text.get_fontsize() * 1.25)
    for ax in fig.axes:
        if ax.get_title():
            ax.title.set_fontsize(20)
            ax.title.set_fontweight('bold')
    save(fig, out, "figure5_model_panels")
    with (
        pymupdf.open(out / "figure5_model_panels.pdf") as doc,
        pymupdf.open(sources.use(ASSETS / "figure5_experimental.pdf")) as experiment,
    ):
        # Keep unit-selection counts subordinate to the module names in panel c.
        from matplotlib.font_manager import FontProperties, findfont
        count_font_path = findfont(FontProperties(family="DejaVu Sans", weight="bold"))
        count_font = pymupdf.Font(fontfile=count_font_path)
        counts = [span for block in doc[0].get_text("dict")["blocks"]
                  for line in block.get("lines", []) for span in line["spans"]
                  if span["text"].endswith(" selected")]
        for span in counts:
            doc[0].add_redact_annot(span["bbox"], fill=False)
        doc[0].apply_redactions(images=0, graphics=0)
        for span in counts:
            cx = (span["bbox"][0] + span["bbox"][2]) / 2
            x = cx - count_font.text_length(span["text"], fontsize=16) / 2
            doc[0].insert_text((x, span["origin"][1]), span["text"],
                               fontname="selectioncount", fontfile=count_font_path, fontsize=16)
        # Enlarge only the comparison panel's editable labels; retain published images.
        ep = experiment[0]
        spans = [span for block in ep.get_text("dict")["blocks"]
                 for line in block.get("lines", []) for span in line["spans"]
                 if span["size"] < 20]
        for span in spans:
            ep.add_redact_annot(span["bbox"], fill=(1, 1, 1))
        ep.apply_redactions(images=0, graphics=0)
        for span in spans:
            label = span["text"]
            cx = (span["bbox"][0] + span["bbox"][2]) / 2
            if label.startswith("Experimental data:"):
                lines = ["Experimental data: van Beest et al. (2026), Figure 1j, i, n, l."]
                size, y = 19.8, 17
            elif label.startswith("Hippocampal"):
                lines, size, y = ["Hippocampal formation"], 20, 46
            else:
                lines, size, y = [label.replace(" (paper)", "")], 20, 46
            for line in lines:
                x = cx - pymupdf.get_text_length(line, fontname="hebo" if size>20 else "helv", fontsize=size) / 2
                ep.insert_text((x, y), line, fontname="hebo" if size>20 else "helv", fontsize=size)
                y += size * 1.15
        doc[0].show_pdf_page(pymupdf.Rect(0, 295, 1152, 590), experiment, 0)
        doc.save(out / "figure5_combined.pdf")
    render_pdf(out / "figure5_combined.pdf")


def figure6(out, sources):
    """All current interventions/BOLD panels in one render, without PDF overlays."""
    behavior = sources.table(
        ART / "intact_vs_hpc_lesioned_sensory3/behavior_comparison/seed_scores.csv"
    )
    behavior_test = (
        sources.table(
            ART / "intact_vs_hpc_lesioned_sensory3/behavior_comparison/summary.csv"
        )
        .set_index("metric")
        .loc["task_return"]
    )
    scores = sources.table(SILENCING / "seed_scores.csv")
    tests = sources.table(SILENCING / "paired_summary.csv")
    bold = sources.table(
        ART / "bold_normalization_corrected_30seeds/new_bold_summary.csv"
    )
    null_tests = sources.table(ART / "bold_session_permutation_30seeds/summary.csv")
    bold = bold.drop(columns=["p", "q"]).merge(
        null_tests[["proxy", "region", "signal", "p", "q", "null_mean"]],
        on=["proxy", "region", "signal"],
        validate="one_to_one",
    )
    insertion = sources.table(
        ART / "bold_normalization_corrected_30seeds/new_surprise_summary.csv"
    )
    context = sources.table(
        ART / "bold_normalization_corrected_30seeds/new_context_summary.csv"
    )
    assert set(scores.seed) == set(SEEDS) and set(bold.n_seeds) == set(
        context.n_seeds
    ) == {30}
    fig = plt.figure(figsize=(14, 10.7))
    fig.text(
        0.065,
        0.975,
        "Lesion and perturbation effects on the $DC^2$ network",
        weight="bold",
        fontsize=13,
    )
    ax = fig.add_axes([0.065, 0.70, 0.175, 0.205])
    rng = np.random.default_rng(728)
    for j, condition in enumerate(["intact", "lesion"]):
        v = behavior[behavior.condition == condition].task_return
        ax.scatter(
            j + rng.uniform(-0.09, 0.09, len(v)),
            v,
            color=[COLORS[0], COLORS[3]][j],
            s=23,
            alpha=0.75,
        )
        ax.errorbar(j, v.mean(), yerr=v.sem(), fmt="ko", capsize=4, ms=5)
    ax.set(
        xticks=[0, 1],
        xticklabels=["Intact", "HPC lesioned\nbefore training"],
        xlim=(-0.35, 1.35),
        ylim=(8.8, 11.85),
        yticks=[9, 9.5, 10, 10.5, 11],
        ylabel="Return per session",
        title="Task return",
    )
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", alpha=0.15)
    ax.plot([0, 0, 1, 1], [11.12, 11.23, 11.23, 11.12], color="black", lw=0.8)
    ax.text(
        0.5,
        11.34,
        f"* p = {behavior_test.welch_p:.3f} (unadjusted)",
        ha="center",
        fontsize=7.5,
    )
    ax.text(
        0.5,
        11.65,
        f"Holm p = {behavior_test.welch_p_holm4:.3f} (ns)",
        ha="center",
        fontsize=7.5,
    )
    fig.text(0.025, 0.93, "a", fontsize=19, weight="bold")
    for panel, x, width, title, paths in [
        (
            "b",
            0.325,
            0.27,
            "Within-gain position decoding",
            ["HPC_to_VIS", "VIS_to_HPC", "MOTOR_to_VIS", "MOTOR_to_HPC"],
        ),
        (
            "c",
            0.685,
            0.30,
            "Within-gain reward-distance decoding",
            ["HPC_to_BG", "VIS_to_BG", "BG_to_MOTOR", "VIS_to_MOTOR"],
        ),
    ]:
        ax = fig.add_axes([x, 0.70, width, 0.205])
        upper = 0
        for j, (region, color, marker) in enumerate(
            zip(REGIONS, COLORS, ["o", "s", "^", "D"])
        ):
            w = scores[(scores.panel == panel) & (scores.region == region)].pivot(
                index="seed", columns="condition", values="rmse_cm"
            )[["intact", *paths]]
            mean = w.mean()
            ci = stats.t.ppf(0.975, 9) * w.sem()
            upper = max(upper, float((mean + ci).max()))
            xs = np.arange(5) + (j - 1.5) * 0.035
            ax.errorbar(
                xs,
                mean,
                yerr=ci,
                fmt=marker + "--",
                color=color,
                ms=4,
                capsize=2,
                lw=1.2,
                label=region,
            )
            for k, path in enumerate(paths, 1):
                p = (
                    tests[
                        (tests.panel == panel)
                        & (tests.region == region)
                        & (tests.condition == path)
                    ]
                    .iloc[0]
                    .p_holm
                )
                if p < 0.05:
                    mark = "***" if p < 0.001 else "**" if p < 0.01 else "*"
                    dx = {"BG": -7, "HPC": 7, "VIS": -9, "MOTOR": 0}[region]
                    ax.annotate(
                        mark,
                        (xs[k], mean.iloc[k]),
                        xytext=(dx, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        color=color,
                        fontsize=10,
                        weight="bold",
                    )
        ax.set(
            xticks=range(5),
            xticklabels=["Intact", *[p.replace("_to_", "→") for p in paths]],
            ylabel="RMSE (cm)",
            ylim=(0, upper * 1.15),
            title=title,
        )
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlabel("Silenced pathway", fontsize=9)
        if panel == "b":
            ax.legend(ncol=2, frameon=False, fontsize=8, loc="upper left")
        fig.text(x - 0.05, 0.93, panel, fontsize=19, weight="bold")
    plotted = []
    for proxy, letter, bottom in [("activity", "d", 0.37), ("updating", "e", 0.065)]:
        title = "magnitude" if proxy == "activity" else "updating"
        fig.text(0.025, bottom + 0.215, letter, fontsize=19, weight="bold")
        fig.text(
            0.065,
            bottom + 0.215,
            f"Hypothetical BOLD from activity {title} reveals differential module engagement",
            weight="bold",
            fontsize=12,
        )
        fig.text(
            0.065,
            bottom + 0.19,
            "Task columns: bars = observed predictive gain; black diamonds = permutation-null mean",
            fontsize=8,
        )
        for col, (variable, title) in enumerate(
            [
                ("event_outcome", "Reward outcome"),
                ("physical_magnitude", "Wheel velocity update\n(absolute change)"),
                ("reward_proximity", "Reward proximity"),
                ("insertion", "Landmark insertion\nInsertion − unchanged"),
                ("context", "Landmark context\nFamiliar − altered"),
            ]
        ):
            ax = fig.add_axes(
                [0.065 + col * 0.196, bottom, 0.125 if col < 4 else 0.13, 0.14]
            )
            if col < 3:
                d = bold[(bold.proxy == proxy) & (bold.signal == variable)]
                value = "mean"
                factor = 100
            elif col == 3:
                d = insertion[
                    (insertion.condition == "insertion")
                    & (insertion.metric == "bold_" + proxy)
                ]
                value = "mean"
                factor = 1
            else:
                d = context[context.metric == "full_bold_" + proxy]
                value = "mean"
                factor = -1
            d = d.set_index("region").loc[REGIONS]
            low = []
            high = []
            for j, (region, color) in enumerate(zip(REGIONS, COLORS)):
                v = d.loc[region]
                mean = v[value] * factor
                lo, hi = sorted([v.ci_low * factor, v.ci_high * factor])
                low.append(lo)
                high.append(hi)
                ax.bar(j, mean, color=color, width=0.65)
                ax.errorbar(
                    j,
                    mean,
                    yerr=[[mean - lo], [hi - mean]],
                    fmt="none",
                    color="#333",
                    capsize=2,
                    lw=0.8,
                )
                if col < 3:
                    null_mean = v.null_mean * factor
                    low.append(null_mean)
                    high.append(null_mean)
                    ax.scatter(j, null_mean, marker="D", s=12, color="black", zorder=4)
                negative = col >= 3 and mean < 0 and v.q < 0.05
                mark = ("†" if negative else "*") if v.q < 0.05 else "ns"
                ax.annotate(
                    mark,
                    (j, lo if negative else hi),
                    xytext=(0, -3 if negative else 3),
                    textcoords="offset points",
                    ha="center",
                    va="top" if negative else "bottom",
                    fontsize=8,
                )
                plotted.append(
                    dict(
                        panel=letter,
                        proxy=proxy,
                        variable=variable,
                        region=region,
                        mean=mean,
                        ci_low=lo,
                        ci_high=hi,
                        q=v.q,
                        null_mean=v.null_mean * factor if col < 3 else np.nan,
                    )
                )
            span = max(high + [0]) - min(low + [0])
            ax.set_ylim(min(low + [0]) - 0.22 * span, max(high + [0]) + 0.25 * span)
            ax.set(title=title, xticks=range(4), xticklabels=REGIONS)
            ax.title.set_fontsize(9)
            ax.tick_params(labelsize=8)
            ax.axhline(0, color="gray", lw=0.6)
            ax.grid(axis="y", alpha=0.12)
            ax.set_axisbelow(True)
            ax.locator_params(axis="y", nbins=4)
            if col == 0:
                ax.set_ylabel("Additional $R^2$ (pp)", fontsize=9)
            if col >= 3:
                ax.set_ylabel("BOLD difference\n(centered reference SD)", fontsize=8)
    import pandas as pd

    pd.DataFrame(plotted).to_csv(out / "figure6_bold_plotted_data.csv", index=False)
    save(fig, out, "figure6_combined")


def render_pdf(path):
    with pymupdf.open(path) as doc:
        doc[0].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(
            path.with_suffix(".png")
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures", nargs="+", choices=["4", "5", "6"], default=["4", "5", "6"]
    )
    parser.add_argument("--out", type=Path, default=ART / "manuscript")
    parser.add_argument(
        "--install",
        action="store_true",
        help="Copy verified renders into manuscript figures/",
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    sources = Sources()
    # Preserve the existing checkpoint lineage while recording the new renderer.
    # Renaming a source file changes its hash, not the saved scientific data.
    import hashlib

    figure5_meta = sources.json(CURRENT / "figure5/methods.json")
    for seed in SEEDS:
        checkpoint = sources.use(
            ROOT
            / f"artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600/seed_{seed}/update_1600/checkpoint.pt"
        )
        assert (
            hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            == figure5_meta["source_hashes"][str(seed)]["checkpoint.pt"]
        )
    if "6" in args.figures:
        for seed in range(18, 48):
            metadata = sources.json(
                ART
                / f"bold_normalization_corrected_30seeds/bold/seed_{seed}/run_metadata.json"
            )
            assert metadata["diagnostics"]["corrected"] is True
            checkpoint = sources.use(
                ROOT
                / f"artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600/seed_{seed}/update_1600/checkpoint.pt"
            )
            assert (
                hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                == metadata["identity"]["checkpoint_sha256"]
            )
            permutation_meta = sources.json(
                ART / f"bold_session_permutation_30seeds/seed_{seed}/prepared.json"
            )
            assert (
                permutation_meta["checkpoint_sha256"]
                == metadata["identity"]["checkpoint_sha256"]
            )
            permutation_complete = sources.json(
                ART / f"bold_session_permutation_30seeds/seed_{seed}/complete.json"
            )
            assert permutation_complete["permutations"] == 200
            for experiment in ["landmark_surprise", "landmark_context"]:
                marker = sources.json(
                    ART
                    / f"bold_normalization_corrected_30seeds/{experiment}/seed_{seed}/complete.json"
                )
                assert marker["normalization"] == "centered_reference_startup_excluded"
                assert (
                    marker.get("checkpoint_sha256", marker.get("checkpoint"))
                    == metadata["identity"]["checkpoint_sha256"]
                )
        for seed in SEEDS:
            sources.use(SILENCING / f"seed_{seed}/complete.json")
            sources.use(SILENCING / f"seed_{seed}/spatial_coverage.json")
    style()
    names = {
        "4": "placefields_four_regions",
        "5": "figure5_combined",
        "6": "figure6_combined",
    }
    outputs = []
    for number in args.figures:
        globals()["figure" + number](args.out, sources)
        outputs.extend(args.out / f"{names[number]}.{ext}" for ext in ["pdf", "png"])
    sources.write(args.out, outputs)
    if args.install:
        destination = ROOT / "paper/brain-wide representations/figures"
        for path in outputs:
            shutil.copy2(path, destination / path.name)
    print(f"Built Figures {', '.join(args.figures)}: {args.out}")


if __name__ == "__main__":
    main()
