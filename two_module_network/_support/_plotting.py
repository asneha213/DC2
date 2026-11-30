"""Plot the same data, axes and artists as the previous manuscript scripts."""

# Rendering only: tracking, representations, and probes read analysis files
# and save the three public panel groups. Scientific fits live in _analysis,
# _tracking, and _probes. Keep displayed units, sorting, and axis scales aligned
# with the manuscript when editing figure appearance.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from two_module_network._support._style import emphasize_plot


def tracking(data_dir, output):
    OUT = Path(data_dir)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    traces = np.load(OUT / "trajectories.npz")
    tracking = pd.read_csv(OUT / "tracking_by_seed.csv")
    ab = pd.read_csv(OUT / "acute_ec_ablation_by_seed.csv").set_index("seed")
    tests_path = OUT / "paired_tracking_tests.csv"
    if not tests_path.exists():
        tests_path = OUT / "paired_t_tests_2d_2f.csv"  # Historical cached table.
    tests = pd.read_csv(tests_path)

    def stars(p):
        return (
            "****"
            if p < 0.0001
            else "***"
            if p < 0.001
            else "**"
            if p < 0.01
            else "*"
            if p < 0.05
            else "ns"
        )

    colors = ["#0891b2", "#d97706", "#9333ea"]
    names = ["Predictive", "Reconstruction\n(no EC)", "Raw delayed\nstate"]
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(18, 6.6))
    grid = fig.add_gridspec(
        1,
        4,
        width_ratios=[1.25, 1, 1.5, 1],
        left=0.055,
        right=0.985,
        bottom=0.28,
        top=0.84,
        wspace=0.85,
    )

    def letter(ax, s):
        fig.text(ax.get_position().x0 - 0.025, 0.91, s, fontweight="bold", fontsize=20)

    ax = fig.add_subplot(grid[0])
    letter(ax, "c")
    target = traces["target"]
    state = traces["prediction_1"]
    t = 85
    ax.plot(target, "--", color="black", lw=1.8, label=r"Target $x_t^*$")
    ax.plot(state, color=colors[0], lw=1.5, label=r"Physical state $x_t$")
    ax.scatter(
        [t, t], [state[t], target[t]], s=28, color=[colors[0], "black"], zorder=5
    )
    ax.annotate(
        "",
        xy=(t, target[t]),
        xytext=(t, state[t]),
        arrowprops=dict(arrowstyle="<->", color="#a32667", lw=1.8),
    )
    ax.annotate(
        r"$|x_t-x_t^*|$",
        xy=(t, (target[t] + state[t]) / 2),
        xytext=(30, 1.08),
        color="#a32667",
        arrowprops=dict(arrowstyle="-", color="#a32667"),
    )
    ax.set(
        xlim=(0, 128),
        ylim=(-1.25, 1.4),
        xticks=[0, 40, 80, 120],
        yticks=[-1, 0, 1],
        xlabel="Time (steps)",
        ylabel="Physical state",
        title="Track a changing target",
    )
    ax.legend(frameon=False, loc="lower left", fontsize=10)
    ax.text(
        0,
        -0.19,
        "Delayed sensing: 3 steps\nDelayed action: 10 steps\nBounded command probes: 25% of steps†",
        transform=ax.transAxes,
        fontsize=10,
        va="top",
    )
    ax = fig.add_subplot(grid[1])
    letter(ax, "d")
    for i, r in enumerate(["prediction", "no_ec", "raw"]):
        v = tracking[tracking.regime == r].sort_values("seed").true_mae.to_numpy()
        ax.barh(
            i,
            v.mean(),
            color=colors[i],
            alpha=0.25,
            xerr=v.std(ddof=1) / np.sqrt(10),
            capsize=4,
        )
        ax.scatter(v, i + np.linspace(-0.14, 0.14, 10), color=colors[i], s=23)
    ax.set(
        yticks=range(3),
        yticklabels=names,
        ylim=(2.6, -0.6),
        xlim=(0, 0.4),
        xlabel="Tracking MAE",
        title="Held-out tracking error",
    )
    # Vertical brackets compare predictive (row 0) with each control.
    ax.set_xlim(0, 0.49)
    ax.set_xticks([0, 0.2, 0.4])
    for x, end, row in [(0.39, 1, 0), (0.455, 2, 1)]:
        ax.plot([x - 0.012, x, x, x - 0.012], [0, 0, end, end], color="black", lw=1.1)
        ax.text(
            x + 0.008,
            end / 2,
            stars(tests.iloc[row].p_holm_three_comparisons),
            rotation=90,
            ha="center",
            va="center",
            fontsize=13,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
        )
    sub = grid[2].subgridspec(3, 1, hspace=0.65)
    for i, r in enumerate(["prediction", "no_ec", "raw"]):
        ax = fig.add_subplot(sub[i])
        for seed in range(1, 11):
            ax.plot(traces[f"{r}_{seed}"], color=colors[i], alpha=0.33, lw=0.9)
        ax.plot(target, "--", color="black", lw=1.6, label="Target")
        ax.set(
            xlim=(0, 128),
            ylim=(-1.25, 1.25),
            yticks=[-1, 0, 1],
            title=names[i].replace("\n", " "),
        )
        if i == 0:
            letter(ax, "e")
            ax.legend(frameon=False, fontsize=9, loc="upper right")
        if i == 1:
            ax.set_ylabel("Physical state")
        if i == 2:
            ax.set_xlabel("Time (steps)")
    ax = fig.add_subplot(grid[3])
    letter(ax, "f")
    for _, row in ab.iterrows():
        ax.plot(
            [0, 1], [row["intact"], row["ec_zeroed"]], color="0.65", alpha=0.65, lw=1
        )
    for i, key in enumerate(["intact", "ec_zeroed"]):
        v = ab[key].to_numpy()
        ax.scatter(np.full(10, i), v, s=26, color=[colors[0], "#555555"][i], zorder=3)
        ax.errorbar(
            i,
            v.mean(),
            yerr=v.std(ddof=1) / np.sqrt(10),
            fmt="_",
            ms=22,
            color="black",
            capsize=5,
            zorder=4,
        )
    ax.set(
        xticks=[0, 1],
        xticklabels=["Intact EC", "EC zeroed"],
        xlim=(-0.4, 1.4),
        ylim=(0, 0.4),
        ylabel="Tracking MAE",
        title="Test-time EC removal",
    )
    ax.plot([0, 0, 1, 1], [0.35, 0.36, 0.36, 0.35], color="black", lw=1.1)
    ax.text(
        0.5,
        0.363,
        stars(tests.iloc[2].p_holm_three_comparisons),
        ha="center",
        va="bottom",
        fontsize=16,
    )
    ax.text(
        0.5,
        -0.19,
        "Same predictive checkpoints;\nno retraining",
        ha="center",
        transform=ax.transAxes,
        fontsize=10,
        va="top",
    )
    fig.text(
        0.055,
        0.065,
        "Two-sided paired t-tests, n = 10 seeds; Holm correction across 3 comparisons.  * p < 0.05; *** p < 0.001; **** p < 0.0001.",
        fontsize=10,
    )
    fig.text(
        0.055,
        0.015,
        "†Probes begin at step 20. Panel c illustrates one predictive-model trajectory (seed 1); panel e overlays all 10 seeds.",
        fontsize=10,
        color="0.3",
    )
    emphasize_plot(fig)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(output / f"figure4c_f.{ext}", dpi=180)

    plt.close(fig)


def representations(selectivity_dir, decoding_dir, output, matched=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(Path(selectivity_dir) / "summary.csv")
    d = pd.read_csv(Path(decoding_dir) / "decoding_by_seed.csv")
    summary = pd.read_csv(Path(decoding_dir) / "summary.csv")
    cats = [
        "current only",
        "delayed only",
        "command only",
        "current + delayed",
        "current + command",
        "delayed + command",
        "all three",
        "joint only",
        "neither",
    ]
    colors = [
        "#2877b5",
        "#168f82",
        "#e8a43a",
        "#6854b4",
        "#d55e91",
        "#83a74b",
        "#762254",
        "#8395a2",
        "#e2e7eb",
    ]
    regimes = ["prediction", "no_ec", "raw"]
    names = ["Predictive", "Learned comm.\n(no EC)", "Raw delayed\nstate"]
    rc = ["#0891b2", "#d97706", "#9333ea"]
    if matched:
        regimes = [
            "prediction",
            "prediction_no_ec",
            "reconstruction_ec",
            "reconstruction_no_ec",
            "raw",
        ]
        names = [
            "Prediction + EC",
            "Prediction, no EC",
            "Reconstruction + EC",
            "Reconstruction, no EC",
            "Raw delayed state",
        ]
        rc = ["#007e9c", "#2797a9", "#b85c16", "#bd783b", "#7657a7"]
    codes = ["P+", "P−", "C+", "C−", "R"] if matched else ["P", "L", "R"]
    n = len(regimes)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(14, 9.1 if matched else 8.1))
    g = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.45 if matched else 1, 1.7],
        left=0.16 if matched else 0.105,
        right=0.98,
        bottom=0.08,
        top=0.90,
        hspace=0.65,
    )
    a = g[0].subgridspec(1, 2, wspace=0.62 if matched else 0.32)
    for col, net in enumerate(["A", "B"]):
        ax = fig.add_subplot(a[col])
        for pos, r in enumerate(regimes):
            data = s[s.condition.eq(r) & s.network.eq(net)]
            if data.empty:
                ax.text(50, pos, "No sensory GRU", ha="center", va="center", color=".4")
                continue
            left = 0
            for cat, c in zip(cats, colors):
                val = data[data.category.eq(cat)].mean_percent.item()
                ax.barh(
                    pos,
                    val,
                    left=left,
                    height=0.65,
                    color=c,
                    label=cat if col == 0 and pos == 0 else None,
                )
                left += val
            assert np.isclose(left, 100)
        ax.set(
            yticks=range(n),
            yticklabels=names,
            ylim=(n - 0.45, -0.55),
            xlim=(0, 100),
            xlabel="Units (%) · mean across 10 seeds",
            title=(
                "Sensory: delayed state = x(t−3)"
                if net == "A"
                else "Motor: delayed state = x(t−5)"
            ),
        )
        if col == 0:
            handles, labels = ax.get_legend_handles_labels()
    fig.text(0.025, 0.95, "a", fontsize=19, fontweight="bold")
    fig.text(
        0.08,
        0.95,
        "Single-unit selectivity: current state, delayed state, nominal command",
        fontsize=13,
    )
    display_labels = {
        "current only": "current state only",
        "delayed only": "delayed state only",
        "current + command": "current state + motor action",
        "delayed + command": "delayed state + motor action",
    }
    fig.legend(
        handles,
        [display_labels.get(label, label) for label in labels],
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.565 if matched else 0.625),
        frameon=False,
        fontsize=9,
    )
    b = g[1].subgridspec(2, 7, wspace=0.38, hspace=0.7)
    variables = [
        "current_state",
        "delayed_state_3",
        "delayed_state_5",
        "nominal_command",
        "issued_command",
        "absolute_tracking_error",
        "target_state",
    ]
    labels = [
        "Current state",
        "State t−3",
        "State t−5",
        "Nominal motor\naction",
        "Actual motor\naction",
        "Tracking error",
        "Target state",
    ]
    for row, pop in enumerate(["hA", "hB"]):
        for col, (v, label) in enumerate(zip(variables, labels)):
            ax = fig.add_subplot(b[row, col])
            for pos, r in enumerate(regimes):
                vals = (
                    d[d.regime.eq(r) & d.population.eq(pop) & d.variable.eq(v)]
                    .sort_values("seed")
                    .r2.to_numpy()
                )
                if not len(vals):
                    ax.text(
                        pos,
                        0.43,
                        "No\nsensory\nGRU",
                        ha="center",
                        fontsize=8,
                        color=".4",
                    )
                    continue
                assert len(vals) == 10
                z = summary[
                    summary.regime.eq(r)
                    & summary.population.eq(pop)
                    & summary.variable.eq(v)
                ].iloc[0]
                ax.scatter(
                    pos + np.linspace(-0.1, 0.1, 10),
                    vals,
                    color=rc[pos],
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
                xlim=(-0.45, n - 0.55),
                ylim=(-0.08, 1.06),
                xticks=range(n),
                xticklabels=codes,
                yticks=[0, 0.5, 1],
            )
            if col == 0:
                ax.set_ylabel(("Sensory" if row == 0 else "Motor") + "\nHeld-out R²")
            else:
                ax.tick_params(labelleft=False)
            if row == 0:
                ax.set_title(label, fontsize=10)
    fig.text(0.025, 0.48 if matched else 0.535, "b", fontsize=19, fontweight="bold")
    fig.text(
        0.08,
        0.48 if matched else 0.535,
        "Population decoding · one random time point per independent episode",
        fontsize=13,
    )
    fig.text(
        0.53,
        0.012,
        (
            "P+/P−: prediction with/without EC   C+/C−: reconstruction with/without EC   R: raw delayed state"
            if matched
            else "P: predictive   L: learned communication (no EC)   R: raw delayed state   |   Dots: 10 training seeds; intervals: 95% seed-bootstrap CI"
        ),
        ha="center",
        fontsize=9,
    )
    emphasize_plot(fig)
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(
            output
            / f"{'figure3a_b_matched_controls' if matched else 'figure5a_b'}.{ext}",
            dpi=180,
        )
    plt.close(fig)


def probes(data_dir, output, seeds=range(1, 11)):
    OUT = Path(data_dir)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = [np.load(OUT / f"seed_{s}.npz") for s in seeds]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.7))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.39, top=0.80, wspace=0.65)
    colors = ["#2166ac", "#b2182b"]
    signs = [-1, 1]

    def band(ax, x, v, c, ls="-"):
        mean = v.mean(0)
        sem = v.std(0, ddof=1) / np.sqrt(len(data))
        ax.plot(x, mean, color=c, ls=ls, lw=1.8)
        ax.fill_between(x, mean - sem, mean + sem, color=c, alpha=0.18)

    for sign, color in zip(signs, colors):
        effect = np.stack([z["state_effect"][z["sign"] == sign].mean(0) for z in data])
        pred = np.stack([z["forecast_effect"][z["sign"] == sign].mean(0) for z in data])
        band(axs[0], np.arange(15), effect, color)
        band(axs[1], np.arange(3, 11), pred[:, :8], color)
        band(axs[1], np.arange(10, 14), pred[:, 7:], color, ":")
        axs[1].hlines(effect[:, 11].mean(), 3, 13, color=color, ls="--", lw=1)
        for i, z in enumerate(data):
            mask = z["sign"] == sign
            axs[3].scatter(
                z["message_state_change"][mask],
                z["nominal_response"][mask],
                s=5,
                alpha=0.06,
                color=color,
                rasterized=True,
            )
            axs[3].scatter(
                z["message_state_change"][mask].mean(),
                z["nominal_response"][mask].mean(),
                s=20,
                color=color,
                edgecolor="white",
                lw=0.3,
                zorder=5,
            )
    for ax, label in zip(axs, "cdef"):
        ax.text(
            -0.22, 1.13, label, transform=ax.transAxes, fontweight="bold", fontsize=18
        )
        ax.axhline(0, color=".65", lw=0.7)
    axs[0].set(
        title="Motor commands have\ndelayed effects",
        xlabel="Steps after probe",
        ylabel="Change in physical state\ncaused by motor probe",
        xticks=[0, 2, 11, 14],
        xticklabels=["0", r"$\tau_{ms}$", r"$\tau_a+1$", r"$\tau_a+\tau_s+1$"],
    )
    axs[0].axvline(11, color=".4", ls=":", lw=0.8)
    for c, lab in zip(colors, ["Negative probe", "Positive probe"]):
        axs[0].plot([], [], color=c, label=lab)
    axs[0].legend(frameon=False, fontsize=9, loc="upper left")
    axs[1].set(
        title="Sensory forecasts\nanticipate those effects",
        xlabel="Estimate time (steps after probe)",
        ylabel="Estimated state change",
        xticks=[2, 3, 11, 14],
        xticklabels=[r"$\tau_{ms}$", r"$t_F$", r"$\tau_a+1$", r"$\tau_a+\tau_s+1$"],
        xlim=(1.5, 14),
    )
    axs[1].axvline(2, color=".5", ls=":", lw=0.8)
    axs[1].axvline(11, color=".5", ls=":", lw=0.8)
    axs[1].text(
        0.03,
        0.97,
        "EC arrives: " + r"$+\tau_{ms}$" + "\nFirst forecast: " + r"$+t_F$",
        transform=axs[1].transAxes,
        va="top",
        fontsize=8,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2),
    )
    df = pd.read_csv(OUT / "contexts.csv")
    agg = df.groupby(["seed", "sign"]).mean(numeric_only=True).reset_index()
    for key, col, marker, label in [
        ("actual_state_effect", "black", "o", "Actual"),
        ("forecast_at_lag3", "#7b3294", "s", r"Forecast ($+t_F$)"),
        ("withheld_at_lag3", "#777777", "^", "Probe EC withheld"),
    ]:
        means = agg.groupby("sign")[[key, "delta_command"]].mean()
        sem = agg.groupby("sign")[key].sem()
        axs[2].scatter(
            agg.delta_command, agg[key], color=col, s=12, alpha=0.45, marker=marker
        )
        axs[2].errorbar(
            means.delta_command,
            means[key],
            yerr=sem,
            fmt=marker + "-",
            color=col,
            lw=1.4,
            ms=5,
            capsize=3,
            label=label,
        )
    axs[2].set(
        title="Anticipation depends\non efference copy",
        xlabel="Actual-command change\nvs omitted probe",
        ylabel=r"State change at probe $+\tau_a+1$",
    )
    axs[2].legend(frameon=False, fontsize=8, loc="upper left")
    axs[3].axvline(0, color=".65", lw=0.7)
    axs[3].set(
        title="Sensory forecasts\ninfluence motor commands",
        xlabel="Predicted state change\n" + r"$H-\tau_s-\tau_{sm}$ steps after receipt",
        ylabel="Change in nominal command",
    )
    for ax in axs[:2]:
        ax.tick_params(axis="x", labelrotation=55, labelsize=8)
    fig.text(
        0.5,
        0.14,
        r"$t_F=\max(\tau_{ms},\,\tau_a+1+\tau_s-H)$: first available forecast of the probe effect. "
        r"$+1$: discrete state-update offset.",
        ha="center",
        fontsize=9,
    )
    emphasize_plot(fig)
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(output / f"figure5c_f.{ext}", dpi=200)
    print(
        agg.groupby("sign")[
            [
                "actual_state_effect",
                "forecast_at_lag3",
                "withheld_at_lag3",
                "nominal_response",
            ]
        ]
        .mean()
        .to_string()
    )

    plt.close(fig)
