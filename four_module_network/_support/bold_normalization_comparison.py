"""Aggregate and draw the corrected cohort without writing manuscript files."""

from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from four_module_network._support.bold_normalization_cohort import OUT
from four_module_network._support.bold_normalization_cohort import SEEDS
from four_module_network._support.bold_normalization_cohort import ROOT
from four_module_network._support._common import fdr

ART = ROOT / "artifacts/four_module_network"
OLD_BOLD = ART / "delay1_sensory3_updates1600_30seeds/bold"
OLD_SURPRISE = ART / "landmark_surprise_sensory3_30seeds"
OLD_CONTEXT = ART / "landmark_context_sensory3_30seeds"
REGIONS = ["VIS", "HPC", "BG", "MOTOR"]
COLORS = ["#377eb8", "#8555a5", "#38976d", "#d77f28"]


def read_scores(root, filename):
    return pd.concat(
        [pd.read_csv(root / f"seed_{s}" / filename).assign(seed=s) for s in SEEDS],
        ignore_index=True,
    )


def summarize(scores, keys, value):
    draws = np.random.default_rng(4618).integers(len(SEEDS), size=(10000, len(SEEDS)))
    rows = []
    for key, g in scores.groupby(keys, sort=False):
        v = g.set_index("seed").loc[SEEDS, value].to_numpy()
        assert len(v) == len(SEEDS) and np.isfinite(v).all()
        lo, hi = np.quantile(v[draws].mean(1), [0.025, 0.975])
        rows.append(
            dict(
                zip(keys, key),
                mean=v.mean(),
                ci_low=lo,
                ci_high=hi,
                p=1.0 if np.all(v == 0) else ttest_1samp(v, 0).pvalue,
                n_seeds=len(SEEDS),
            )
        )
    frame = pd.DataFrame(rows)
    valid = (
        frame.metric != "state_distance"
        if "metric" in frame
        else np.ones(len(frame), dtype=bool)
    )
    frame.loc[~valid, "p"] = np.nan
    frame["q"] = np.nan
    frame.loc[valid, "q"] = fdr(frame.loc[valid, "p"])
    return frame


def panels(summaries):
    rows = []
    for variant, parts in summaries.items():
        for proxy in ["activity", "updating"]:
            for signal, label in [
                ("event_outcome", "Reward outcome"),
                ("physical_magnitude", "Velocity change"),
                ("reward_proximity", "Reward proximity"),
            ]:
                sub = (
                    parts["bold"].query("proxy == @proxy and signal == @signal").copy()
                )
                sub[["mean", "ci_low", "ci_high"]] *= 100
                rows.append(
                    sub.assign(
                        variant=variant,
                        proxy=proxy,
                        panel=label,
                        unit="ΔR² (percentage points)",
                    )
                )
            sub = parts["surprise"][
                (parts["surprise"].condition == "insertion")
                & (parts["surprise"].metric == "bold_" + proxy)
            ].copy()
            rows.append(
                sub.assign(
                    variant=variant,
                    proxy=proxy,
                    panel="Landmark insertion",
                    unit="Reference BOLD SD",
                )
            )
            sub = parts["context"][
                parts["context"].metric == "full_bold_" + proxy
            ].copy()
            rows.append(
                sub.assign(
                    variant=variant,
                    proxy=proxy,
                    panel="Landmark context",
                    unit="Reference BOLD SD",
                )
            )
    return pd.concat(rows, ignore_index=True)


def draw(frame, compare=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.2))
    fig.subplots_adjust(
        left=0.065, right=0.99, top=0.84, bottom=0.17, hspace=0.65, wspace=0.56
    )
    titles = [
        "Reward outcome",
        "Velocity change",
        "Reward proximity",
        "Landmark insertion",
        "Landmark context",
    ]
    for i, proxy in enumerate(["activity", "updating"]):
        for j, title in enumerate(titles):
            ax = axes[i, j]
            for variant in ["old", "new"] if compare else ["new"]:
                sub = (
                    frame[
                        (frame.variant == variant)
                        & (frame.proxy == proxy)
                        & (frame.panel == title)
                    ]
                    .set_index("region")
                    .loc[REGIONS]
                )
                x = np.arange(4) + (
                    (-0.19 if variant == "old" else 0.19) if compare else 0
                )
                ax.bar(
                    x,
                    sub["mean"],
                    width=0.35 if compare else 0.65,
                    color=COLORS,
                    alpha=0.28 if variant == "old" else 1.0,
                    edgecolor=COLORS,
                )
                ax.errorbar(
                    x,
                    sub["mean"],
                    yerr=np.maximum(
                        0,
                        np.vstack(
                            [sub["mean"] - sub.ci_low, sub.ci_high - sub["mean"]]
                        ),
                    ),
                    fmt="none",
                    ecolor="#555555",
                    capsize=2,
                    linewidth=1,
                )
                if variant == "new":
                    low, high = min(0, sub.ci_low.min()), max(0, sub.ci_high.max())
                    span = max(high - low, 1e-5)
                    for k, (_, r) in enumerate(sub.iterrows()):
                        ax.text(
                            x[k],
                            r.ci_high + span * 0.06,
                            "*" if r.q < 0.05 else "ns",
                            ha="center",
                            va="bottom",
                            fontsize=9,
                        )
                    ax.margins(y=0.22)
            ax.axhline(0, color="#555555", linewidth=0.7)
            ax.set_xticks(np.arange(4), REGIONS, rotation=35, ha="right")
            ax.set_ylabel(
                "Additional R² (pp)" if j < 3 else "Paired response (reference SD)"
            )
            if i == 0:
                ax.set_title(title, pad=12, fontsize=12)
    fig.text(
        0.012,
        0.63,
        "6d · Activity magnitude",
        rotation=90,
        va="center",
        fontsize=12,
        weight="bold",
    )
    fig.text(
        0.012,
        0.28,
        "6e · Hidden-state updating",
        rotation=90,
        va="center",
        fontsize=12,
        weight="bold",
    )
    fig.suptitle(
        ("Original versus corrected" if compare else "Corrected Figure 6d,e")
        + " • 30 independently trained networks",
        fontsize=17,
        y=0.975,
    )
    fig.text(
        0.5,
        0.915,
        "Fresh seed-specific draws · session-centered proxies · task-window scaling and scoring",
        ha="center",
        fontsize=11,
    )
    if compare:
        fig.legend(
            handles=[
                Patch(facecolor="#555555", alpha=0.28, label="Original"),
                Patch(facecolor="#555555", label="Corrected"),
            ],
            loc="upper right",
            bbox_to_anchor=(0.99, 0.95),
            frameon=False,
            ncol=2,
        )
    fig.text(
        0.065,
        0.045,
        "Error bars: 95% bootstrap intervals across networks. * q < 0.05; ns otherwise (corrected results). Panels use separate y scales.\nBH families: 32 task tests; 50 landmark perturbation tests; 26 signed context tests. Landmark contrasts: insertion − unchanged; altered − familiar context.\nOriginal and corrected landmark SD denominators differ. These are hypothetical, standardized responses, not calibrated physiological amplitudes.",
        fontsize=9,
    )
    stem = "old_new_figure6de" if compare else "corrected_figure6de"
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{stem}.{ext}", dpi=180)
    plt.close(fig)


def main():
    # Verify cohort identity and distinct random streams before aggregation.
    streams = []
    for seed in SEEDS:
        meta = json.loads(
            (OUT / "bold" / f"seed_{seed}" / "run_metadata.json").read_text()
        )
        old = json.loads((OLD_BOLD / f"seed_{seed}" / "methods.json").read_text())
        assert meta["identity"]["checkpoint_sha256"] == old["checkpoint_sha256"]
        assert meta["diagnostics"]["corrected"] is True
        streams.extend(s["seed"] for s in meta["splits"])
        streams.extend(meta["diagnostics"]["noise_seeds"].values())
        for experiment in ["landmark_surprise", "landmark_context"]:
            marker = json.loads(
                (OUT / experiment / f"seed_{seed}" / "complete.json").read_text()
            )
            assert marker["normalization"] == "centered_reference_startup_excluded"
            digest = marker.get("checkpoint_sha256", marker.get("checkpoint"))
            assert digest == old["checkpoint_sha256"]
    assert len(streams) == len(set(streams)) == 120
    summaries, data = {}, {}
    configurations = [
        (
            "bold",
            "bold_associations.csv",
            ["proxy", "region", "signal"],
            "incremental_r2",
            OLD_BOLD,
            OUT / "bold",
        ),
        (
            "surprise",
            "seed_scores.csv",
            ["condition", "region", "metric"],
            "value",
            OLD_SURPRISE,
            OUT / "landmark_surprise",
        ),
        (
            "context",
            "scores.csv",
            ["region", "metric"],
            "value",
            OLD_CONTEXT,
            OUT / "landmark_context",
        ),
    ]
    for variant in ["old", "new"]:
        summaries[variant], data[variant] = {}, {}
        for kind, filename, keys, value, oldroot, newroot in configurations:
            scores = read_scores(oldroot if variant == "old" else newroot, filename)
            data[variant][kind] = scores
            summary = summarize(scores, keys, value)
            expected = {"bold": 32, "surprise": 50, "context": 26}[kind]
            assert summary.q.notna().sum() == expected
            summaries[variant][kind] = summary
            summary.to_csv(OUT / f"{variant}_{kind}_summary.csv", index=False)
            scores.to_csv(OUT / f"{variant}_{kind}_seed_scores.csv", index=False)
    changes = []
    for kind, _, keys, value, *_ in configurations:
        paired = data["old"][kind].merge(
            data["new"][kind],
            on=["seed", *keys],
            suffixes=("_old", "_new"),
            validate="one_to_one",
        )
        paired["change"] = paired[value + "_new"] - paired[value + "_old"]
        delta = summarize(paired, keys, "change")
        delta.to_csv(OUT / f"{kind}_paired_change_summary.csv", index=False)
        table = summaries["old"][kind].merge(
            summaries["new"][kind],
            on=keys,
            suffixes=("_old", "_new"),
            validate="one_to_one",
        )
        table["changed_q05"] = (table.q_old < 0.05) != (table.q_new < 0.05)
        table.to_csv(OUT / f"{kind}_comparison.csv", index=False)
        changes.append(
            dict(kind=kind, changed_significance=int(table.changed_q05.sum()))
        )
    frame = panels(summaries)
    frame.to_csv(OUT / "figure6de_plot_data.csv", index=False)
    gap = frame.pivot(
        index=["panel", "region"], columns=["variant", "proxy"], values="mean"
    )
    for variant in ["old", "new"]:
        gap[(variant, "updating_to_activity_ratio")] = (
            gap[(variant, "updating")] / gap[(variant, "activity")]
        )
    gap.to_csv(OUT / "row_gap_comparison.csv")
    before = json.loads((OUT / "manuscript_before.json").read_text())
    unchanged = all(
        hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
        for name, digest in before.items()
    )
    assert unchanged, (
        "Manuscript files changed during the run; investigate external edits"
    )
    (OUT / "verification.json").write_text(
        json.dumps(
            dict(
                n_networks=30,
                unique_task_session_and_noise_streams=120,
                checkpoint_hashes_match_original=True,
                manuscript_tex_unchanged=unchanged,
                multiple_testing_families=dict(
                    task=32, landmark_perturbation=50, context=26
                ),
                code={
                    name: hashlib.sha256(
                        (Path(__file__).parent / name).read_bytes()
                    ).hexdigest()
                    for name in [
                        "bold_normalization_cohort.py",
                        "bold_normalization_comparison.py",
                        "_bold.py",
                        "_figure6_analysis.py",
                        "landmark_surprise.py",
                        "landmark_context.py",
                    ]
                },
            ),
            indent=2,
        )
    )
    draw(frame)
    draw(frame, compare=True)
    lines = [
        "CORRECTED 30-NETWORK FIGURE 6 RERUN",
        "",
        "Networks: seeds 18–47. Manuscript Methods, Results and figures not written.",
        "Task fits: 512 training / 1024 test sessions per network; fresh network-specific session and noise draws.",
        "Landmarks: 512 paired 320-step sessions per network; fresh network-specific evaluation and assignment draws, shared across matched conditions.",
        "Task ΔR² denominator: variance of the noisy held-out response within task TRs 16:56.",
        "Landmark numerators unchanged in definition; denominator from normal trajectory centered on steps20:180, with earlier deviations zeroed before convolution and scaling over steps20:180.",
        "Differences combine normalization changes and Monte Carlo resampling; they do not isolate normalization alone. Seed18 matched-draw pilot supplies that comparison.",
        "Confidence intervals resample networks; significance uses network-level tests with original BH families. Paired change tests pair the same checkpoint.",
        "Residual boundary assumption: proxy deviations are zero outside recorded trajectories. No physiological amplitude calibration.",
        "",
        "BG reward outcome:",
    ]
    for variant in ["old", "new"]:
        v = frame[
            (frame.variant == variant)
            & (frame.region == "BG")
            & (frame.panel == "Reward outcome")
        ].set_index("proxy")["mean"]
        lines.append(
            f"{variant}: magnitude {v.activity:.6f} pp; updating {v.updating:.6f} pp; ratio {v.updating / v.activity:.2f}x"
        )
    lines += [
        "",
        "Significance threshold changes: " + str(changes),
        "",
        "Full displayed results:",
        frame[
            ["variant", "proxy", "panel", "region", "mean", "ci_low", "ci_high", "q"]
        ].to_string(index=False),
    ]
    (OUT / "comparison.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:15]))


if __name__ == "__main__":
    main()
