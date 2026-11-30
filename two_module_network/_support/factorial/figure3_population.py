"""Build Figure 3a–g: decoding, input histories, probes, and closed-loop control.

Uses saved matched-control decoding results and original probe vectors.
The six displayed targets exclude reference-target state.
Single-unit results remain archived, but are removed from this manuscript figure.
Run: python -m two_module_network._support.factorial.figure3_population
"""

from pathlib import Path
import pymupdf
from two_module_network._paths import ROOT

OUT = ROOT / "artifacts/two_module_factorial/figure3_population"
DECODING = ROOT / "artifacts/two_module_factorial/figure3a_b/decoding"
SHUFFLE = ROOT / "artifacts/two_module_factorial/no_probe_message_shuffle"
PROBES = ROOT / "results_figure3_new_task_probes/new_task_cdef.pdf"
N_SEEDS = 10


def relabel(page, mapping, max_y):
    replacements = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if (
                    span["text"] in mapping
                    and span["bbox"][1] < max_y
                    and span["size"] > 15
                ):
                    replacements.append((span, mapping[span["text"]]))
    for span, label in replacements:
        page.add_redact_annot(span["bbox"], fill=(1, 1, 1))
    page.apply_redactions(graphics=0)
    for span, label in replacements:
        page.insert_text(span["origin"], label, fontname="hebo", fontsize=span["size"])
    assert len(replacements) == len(mapping)


def draw_population():
    """Plot six displayed targets from unchanged held-out decoder results."""
    import numpy as np
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from two_module_network._support._style import emphasize_plot

    data_dir = DECODING
    data = pd.read_csv(data_dir / "decoding_by_seed.csv")
    summary = pd.read_csv(data_dir / "summary.csv")
    conditions = [
        "prediction",
        "prediction_no_ec",
        "reconstruction_ec",
        "reconstruction_no_ec",
        "raw",
    ]
    colors = ["#007e9c", "#2797a9", "#b85c16", "#bd783b", "#7657a7"]
    variables = [
        "current_state",
        "delayed_state_3",
        "delayed_state_5",
        "nominal_command",
        "issued_command",
        "absolute_tracking_error",
    ]
    labels = [
        "Current state",
        r"State $t-\tau_s$",
        r"State $t-\tau_s-\tau_{sm}$",
        "Nominal motor\naction",
        "Actual motor\naction",
        "Tracking error",
    ]
    plt.rcParams.update(
        {
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 6, figsize=(14, 4.8))
    fig.subplots_adjust(
        left=0.09, right=0.98, bottom=0.16, top=0.80, wspace=0.40, hspace=0.68
    )
    for row, pop in enumerate(["hA", "hB"]):
        for col, (variable, label) in enumerate(zip(variables, labels)):
            ax = axes[row, col]
            for pos, (condition, color) in enumerate(zip(conditions, colors)):
                values = (
                    data.loc[
                        data.regime.eq(condition)
                        & data.population.eq(pop)
                        & data.variable.eq(variable)
                    ]
                    .sort_values("seed")
                    .r2.to_numpy()
                )
                if not len(values):
                    assert condition == "raw" and pop == "hA"
                    ax.text(
                        pos,
                        0.43,
                        "No\nsensory\nGRU",
                        ha="center",
                        fontsize=8,
                        color=".4",
                    )
                    continue
                assert len(values) == N_SEEDS
                z = summary.loc[
                    summary.regime.eq(condition)
                    & summary.population.eq(pop)
                    & summary.variable.eq(variable)
                ].iloc[0]
                ax.scatter(
                    pos + np.linspace(-0.1, 0.1, N_SEEDS),
                    values,
                    color=color,
                    s=11,
                    alpha=0.7,
                )
                ax.errorbar(
                    pos,
                    z.mean_r2,
                    yerr=[[z.mean_r2 - z.ci_low], [z.ci_high - z.mean_r2]],
                    fmt="_",
                    ms=10,
                    color="black",
                    capsize=3,
                )
            ax.axhline(0, color=".65", lw=0.6, ls="--")
            ax.set(
                xlim=(-0.45, 4.45),
                ylim=(-0.08, 1.06),
                xticks=range(5),
                xticklabels=["P+", "P−", "C+", "C−", "R"],
                yticks=[0, 0.5, 1],
            )
            if col == 0:
                ax.set_ylabel(("Sensory" if row == 0 else "Motor") + "\nHeld-out R²")
            else:
                ax.tick_params(labelleft=False)
            if row == 0:
                ax.set_title(label, fontsize=10)
    fig.text(0.025, 0.94, "a", fontsize=19, weight="bold")
    fig.text(
        0.08,
        0.94,
        "Population decoding of sensorimotor signals in $DC^2$ and matched controls",
        fontsize=13,
        weight="bold",
    )
    fig.text(
        0.53,
        0.025,
        "P+/P−: prediction with/without EC   C+/C−: reconstruction with/without EC   R: raw delayed state",
        ha="center",
        fontsize=9,
    )
    emphasize_plot(fig)
    fig.savefig(OUT / "population_decoding.pdf")
    fig.savefig(OUT / "population_decoding.png", dpi=180)
    plt.close(fig)


def draw_history():
    """Panel b: archived 21-step sensory histories versus current neural states.

    These are sensory-time histories for all conditions. EC is an explicitly
    privileged decoder input in models trained without EC; hollow markers and
    daggers flag those cases. This panel is not a matched motor-input test.
    """
    import numpy as np
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = DECODING
    data = pd.read_csv(source / "decoding_by_seed.csv")
    summary = pd.read_csv(source / "summary.csv")
    conditions = [
        "prediction",
        "prediction_no_ec",
        "reconstruction_ec",
        "reconstruction_no_ec",
        "raw",
    ]
    populations = ["sensory_history", "sensory_ec_history", "hA", "hB"]
    labels = [
        "Sensory history",
        "Sensory + EC history",
        "Sensory activity",
        "Motor activity",
    ]
    colors = ["#666666", "#a15b13", "#007e9c", "#8155a4"]
    markers = ["s", "D", "o", "^"]
    plt.rcParams.update(
        {
            "font.size": 12,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(14, 3.0))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.22, top=0.72)
    table = []
    for j, (pop, label, color, marker) in enumerate(
        zip(populations, labels, colors, markers)
    ):
        for i, c in enumerate(conditions):
            values = (
                data.loc[
                    data.regime.eq(c)
                    & data.population.eq(pop)
                    & data.variable.eq("current_state")
                ]
                .sort_values("seed")
                .r2.to_numpy()
            )
            if not len(values):
                assert c == "raw" and pop == "hA"
                continue
            assert len(values) == N_SEEDS
            z = summary.loc[
                summary.regime.eq(c)
                & summary.population.eq(pop)
                & summary.variable.eq("current_state")
            ].iloc[0]
            privileged = pop == "sensory_ec_history" and c in [
                "prediction_no_ec",
                "reconstruction_no_ec",
                "raw",
            ]
            x = i + (j - 1.5) * 0.15
            ax.errorbar(
                x,
                z.mean_r2,
                yerr=[[z.mean_r2 - z.ci_low], [z.ci_high - z.mean_r2]],
                fmt=marker,
                color=color,
                mfc="white" if privileged else color,
                ms=6,
                capsize=3,
                label=label if i == 0 else None,
            )
            if privileged:
                ax.text(x + 0.05, z.mean_r2 + 0.01, "†", color=color, fontsize=13)
            table.append(
                dict(
                    condition=c,
                    population=pop,
                    mean_r2=z.mean_r2,
                    ci_low=z.ci_low,
                    ci_high=z.ci_high,
                    privileged_ec=privileged,
                )
            )
    ax.axhline(0, color=".65", ls="--", lw=0.7)
    ax.set(
        xlim=(-0.5, 4.5),
        ylim=(-0.08, 1.08),
        xticks=range(5),
        xticklabels=[
            "Prediction + EC",
            "Prediction, no EC",
            "Reconstruction + EC",
            "Reconstruction, no EC",
            "Raw delayed state",
        ],
        ylabel="Current-state R²",
        yticks=[0, 0.5, 1],
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        fontsize=11,
    )
    fig.text(0.025, 0.94, "b", fontsize=19, weight="bold")
    fig.text(
        0.08,
        0.94,
        "Neural population decoding compared with sensory and command histories",
        fontsize=13,
        weight="bold",
    )
    fig.text(
        0.53,
        0.025,
        "† Open diamonds: command history supplied to the reference decoder, but not to the sensory network.",
        ha="center",
        fontsize=10,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"history_decoding.{ext}", dpi=180)
    pd.DataFrame(table).to_csv(OUT / "history_decoding_table.csv", index=False)
    plt.close(fig)


def draw_behavior():
    """Panel g: absolute MAE with the shared, explicitly plotted intact baseline."""
    import numpy as np
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = pd.read_csv(SHUFFLE / "seed_results.csv")
    durations = [1, 5, 10, 20]
    reference = (
        data[(data.subset == "full_message") & (data.duration == 1)]
        .sort_values("seed")
        .common_baseline.to_numpy()
    )
    rng = np.random.default_rng(20261115)
    indices = rng.integers(N_SEEDS, size=(20000, N_SEEDS))

    def summary(values):
        lo, hi = np.quantile(values[indices].mean(1), [0.025, 0.975])
        return values.mean(), lo, hi

    mean, lo, hi = summary(reference)
    plt.rcParams.update(
        {
            "font.size": 12,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(14, 2.8))
    fig.subplots_adjust(left=0.09, right=0.64, bottom=0.25, top=0.76)
    ax.axhspan(lo, hi, color=".45", alpha=0.12)
    ax.axhline(
        mean, color=".3", ls="--", label=f"No shuffling (MAE {mean:.4f})", lw=1.5
    )
    rows = [
        dict(condition="no_shuffling", duration=0, mean=mean, ci_low=lo, ci_high=hi)
    ]
    for subset, label, color in [
        ("six_state", "Six state forecasts shuffled", "#007e9c"),
        ("full_message", "Full message shuffled", "#a33e67"),
    ]:
        means = []
        lows = []
        highs = []
        for duration in durations:
            g = data[(data.subset == subset) & (data.duration == duration)].sort_values(
                "seed"
            )
            np.testing.assert_allclose(g.common_baseline, reference, atol=1e-14, rtol=0)
            m, l, h = summary(g.common_changed.to_numpy())
            means.append(m)
            lows.append(l)
            highs.append(h)
            rows.append(
                dict(condition=subset, duration=duration, mean=m, ci_low=l, ci_high=h)
            )
        ax.errorbar(
            durations,
            means,
            yerr=[np.array(means) - lows, np.array(highs) - means],
            fmt="o-",
            color=color,
            capsize=3,
            lw=1.5,
            ms=5,
            label=label,
        )
    ax.set(
        xlim=(0, 21),
        xticks=durations,
        xlabel="Consecutive shuffled messages",
        ylabel="Tracking MAE",
        ylim=(
            min(r["ci_low"] for r in rows) - 0.02,
            max(r["ci_high"] for r in rows) + 0.02,
        ),
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1.08), frameon=False, fontsize=11)
    fig.text(0.025, 0.94, "g", fontsize=19, weight="bold")
    fig.text(
        0.08, 0.94, "Disrupting sensory forecasts impairs tracking", fontsize=13, weight="bold"
    )
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"closed_loop_tracking.{ext}", dpi=180)
    pd.DataFrame(rows).to_csv(OUT / "closed_loop_tracking_table.csv", index=False)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    draw_population()
    draw_history()
    draw_behavior()
    sources = [
        pymupdf.open(OUT / "population_decoding.pdf"),
        pymupdf.open(OUT / "history_decoding.pdf"),
        pymupdf.open(PROBES),
        pymupdf.open(OUT / "closed_loop_tracking.pdf"),
    ]
    # Omit legacy explanatory notes embedded in the saved probe panel.
    probe_page = sources[2][0]
    for block in probe_page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"])
            if "naturally occurring probe per episode" in text or "matched single-probe omission" in text:
                probe_page.add_redact_annot(line["bbox"], fill=(1, 1, 1))
    probe_page.apply_redactions(graphics=0, images=0)
    # Retitle the archived vector panels while preserving their plotted data.
    from matplotlib.font_manager import FontProperties, findfont

    font_path = str(findfont(FontProperties(family="DejaVu Sans", weight="bold")))
    title_font = pymupdf.Font(fontfile=font_path)
    titles = [
        (147.69, "Motor commands have\ndelayed effects"),
        (402.04, "Sensory forecasts\nanticipate those effects"),
        (656.44, "Anticipation depends\non efference copy"),
        (910.79, "Sensory forecasts\ninfluence motor commands"),
    ]
    for block in probe_page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["bbox"][1] < 60 and 12 < span["size"] < 14 and "Bold" in span["font"]:
                    rect = pymupdf.Rect(span["bbox"])
                    rect.y0 += 2
                    rect.y1 -= 3
                    probe_page.add_redact_annot(rect, fill=(1, 1, 1))
    probe_page.apply_redactions(graphics=0, images=0)
    for center, title in titles:
        for row, text in enumerate(title.splitlines()):
            x = center - title_font.text_length(text, fontsize=12) / 2
            probe_page.insert_text(
                (x, 46.12 + row * 15.55), text,
                fontname="paneltitle", fontfile=font_path, fontsize=12,
            )
    heading = "Empirical signatures of $DC^2$"
    probe_page.insert_text(
        ((probe_page.rect.width - title_font.text_length(heading, fontsize=16)) / 2, 20),
        heading, fontname="paneltitle", fontfile=font_path, fontsize=16,
    )
    # Explain the numerical timing marks without replacing them.
    import io
    import matplotlib.pyplot as plt

    key = plt.figure(figsize=(14, 0.58))
    key.text(
        0.5, 0.68,
        r"Delays (steps): motor $\tau_a=10$; sensory $\tau_s=3$",
        ha="center", va="center", fontsize=11,
    )
    key.text(
        0.5, 0.23,
        r"Physical effect: $\tau_a+1=11$; sensory feedback: $\tau_a+\tau_s+1=14$",
        ha="center", va="center", fontsize=11,
    )
    key_buffer = io.BytesIO()
    key.savefig(key_buffer, format="pdf")
    plt.close(key)
    key_pdf = pymupdf.open(stream=key_buffer.getvalue(), filetype="pdf")
    probe_page.show_pdf_page(pymupdf.Rect(0, 294, 1008, 335.76), key_pdf, 0)
    # Probe panels retain their source labels c–f and their numerical data.
    width = 1008
    heights = [doc[0].rect.height * width / doc[0].rect.width for doc in sources]
    full = pymupdf.open()
    p = full.new_page(width=width, height=sum(heights))
    top = 0
    for doc, height in zip(sources, heights):
        p.show_pdf_page(pymupdf.Rect(0, top, width, top + height), doc, 0)
        top += height
    full.save(OUT / "figure3_representations.pdf")
    p.get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4)).save(
        OUT / "figure3_representations.png"
    )


if __name__ == "__main__":
    main()
