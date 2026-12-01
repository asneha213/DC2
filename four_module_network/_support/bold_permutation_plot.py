"""Across-network one-sided tests of observed gain minus session-null mean."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from four_module_network._support.bold_permutation import OUT
from four_module_network._support.bold_permutation import PREVIOUS
from four_module_network._support.bold_permutation import ROOT
from four_module_network._support._common import fdr

REGIONS = ["VIS", "HPC", "BG", "MOTOR"]
COLORS = ["#377eb8", "#8555a5", "#38976d", "#d77f28"]
SEEDS = list(range(18, 48))
KEYS = ["proxy", "region", "signal"]


def summary(scores):
    draws = np.random.default_rng(4618).integers(len(SEEDS), size=(10000, len(SEEDS)))
    rows = []
    for key, g in scores.groupby(KEYS, sort=False):
        g = g.set_index("seed").loc[SEEDS]
        v = g.excess.to_numpy()
        lo, hi = np.quantile(v[draws].mean(1), [0.025, 0.975])
        rows.append(
            dict(
                zip(KEYS, key),
                mean=v.mean(),
                ci_low=lo,
                ci_high=hi,
                observed_mean=g.observed.mean(),
                null_mean=g.null_mean.mean(),
                null_mean_mcse=np.sqrt(np.sum(g.null_mean_mcse**2)) / len(SEEDS),
                p=ttest_1samp(v, 0, alternative="greater").pvalue,
                n_seeds=len(SEEDS),
            )
        )
    d = pd.DataFrame(rows)
    d["q"] = fdr(d.p)
    return d


def draw(d, raw=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 5, figsize=(17, 7.5))
    fig.subplots_adjust(
        left=0.065, right=0.99, top=0.83, bottom=0.18, hspace=0.65, wspace=0.55
    )
    signals = ["event_outcome", "physical_magnitude", "reward_proximity"]
    titles = [
        "Reward outcome",
        "Velocity change",
        "Reward proximity",
        "Landmark insertion",
        "Landmark context\nFamiliar − altered",
    ]
    for i, proxy in enumerate(["activity", "updating"]):
        for j, title in enumerate(titles):
            ax = axes[i, j]
            if j < 3:
                sub = (
                    d[(d.proxy == proxy) & (d.signal == signals[j])]
                    .set_index("region")
                    .loc[REGIONS]
                )
                mean = (
                    sub.observed_mean.to_numpy() * 100
                    if raw
                    else sub["mean"].to_numpy() * 100
                )
                lo = sub.ci_low.to_numpy() * 100
                hi = sub.ci_high.to_numpy() * 100
                if raw:
                    # Raw gain CI comes from its own across-network distribution.
                    original = pd.read_csv(PREVIOUS / "new_bold_summary.csv")
                    original = (
                        original[
                            (original.proxy == proxy) & (original.signal == signals[j])
                        ]
                        .set_index("region")
                        .loc[REGIONS]
                    )
                    lo = original.ci_low.to_numpy() * 100
                    hi = original.ci_high.to_numpy() * 100
                q = sub.q.to_numpy()
                ylabel = "Observed ΔR² (pp)" if raw else "ΔR² above null mean (pp)"
            else:
                sub = pd.read_csv(
                    PREVIOUS
                    / (
                        "new_surprise_summary.csv"
                        if j == 3
                        else "new_context_summary.csv"
                    )
                )
                sub = (
                    sub[
                        (sub.metric == "bold_" + proxy) & (sub.condition == "insertion")
                    ]
                    if j == 3
                    else sub[sub.metric == "full_bold_" + proxy]
                )
                sub = sub.set_index("region").loc[REGIONS]
                factor = 1 if j == 3 else -1
                mean = sub["mean"].to_numpy() * factor
                lo = (sub.ci_low if j == 3 else -sub.ci_high).to_numpy()
                hi = (sub.ci_high if j == 3 else -sub.ci_low).to_numpy()
                q = sub.q.to_numpy()
                ylabel = "Paired BOLD (reference SD)"
            ax.bar(np.arange(4), mean, color=COLORS, width=0.65)
            ax.errorbar(
                np.arange(4),
                mean,
                yerr=np.maximum(0, np.vstack([mean - lo, hi - mean])),
                fmt="none",
                ecolor="#555",
                capsize=2,
                linewidth=1,
            )
            if raw and j < 3:
                ax.scatter(
                    np.arange(4),
                    sub.null_mean.to_numpy() * 100,
                    marker="D",
                    s=20,
                    color="black",
                    zorder=4,
                )
            span = max(max(hi.max(), 0) - min(lo.min(), 0), 1e-6)
            for k in range(4):
                neg = j >= 3 and mean[k] < 0 and q[k] < 0.05
                mark = ("†" if neg else "*") if q[k] < 0.05 else "ns"
                ax.text(
                    k,
                    lo[k] - span * 0.07 if neg else hi[k] + span * 0.07,
                    mark,
                    ha="center",
                    va="top" if neg else "bottom",
                    fontsize=9,
                )
            ax.axhline(0, color="#555", linewidth=0.7)
            ax.set_ylim(min(0, lo.min()) - span * 0.25, max(0, hi.max()) + span * 0.3)
            ax.set_xticks(np.arange(4), REGIONS, rotation=35, ha="right")
            ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(title, fontsize=12, pad=10)
    fig.text(
        0.012,
        0.64,
        "6d · Activity magnitude",
        rotation=90,
        va="center",
        fontsize=12,
        weight="bold",
    )
    fig.text(
        0.012,
        0.29,
        "6e · Hidden-state updating",
        rotation=90,
        va="center",
        fontsize=12,
        weight="bold",
    )
    fig.suptitle(
        (
            "Observed predictive gains with conditional-null tests"
            if raw
            else "Predictive gains relative to a whole-session residual null"
        )
        + " • 30 networks",
        fontsize=16,
        y=0.98,
    )
    fig.text(
        0.5,
        0.92,
        "200 Freedman–Lane permutations per network and task variable · approximate conditional inference",
        ha="center",
        fontsize=11,
    )
    fig.text(
        0.065,
        0.045,
        "Task columns: one-sided tests across networks of observed ΔR² minus each network’s null mean; BH across 32 tests.\nLandmarks: unchanged paired contrasts, two-sided tests; BH families of 50 and 26. * q < 0.05; † significant negative landmark contrast.\nError bars: 95% bootstrap intervals across networks. Separate panel scales. "
        + ("Black diamonds: mean null ΔR². " if raw else "")
        + "Residual-block exchangeability is an assumption.",
        fontsize=9,
    )
    stem = "observed_gain_with_null_tests" if raw else "null_adjusted_figure6de"
    for ext in ["png", "svg"]:
        fig.savefig(OUT / f"{stem}.{ext}", dpi=180)
    plt.close(fig)


def null_plot(d):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained")
    for i, proxy in enumerate(["activity", "updating"]):
        for j, signal in enumerate(
            [
                "event_outcome",
                "physical_velocity",
                "physical_magnitude",
                "reward_proximity",
            ]
        ):
            sub = (
                d[(d.proxy == proxy) & (d.signal == signal)]
                .set_index("region")
                .loc[REGIONS]
            )
            ax = axes[i, j]
            ax.bar(range(4), sub.null_mean * 100, color=COLORS)
            ax.errorbar(
                range(4),
                sub.null_mean * 100,
                yerr=sub.null_mean_mcse * 100 * 1.96,
                fmt="none",
                ecolor="black",
                capsize=2,
            )
            ax.axhline(0, color="gray", linewidth=0.7)
            ax.set_xticks(range(4), REGIONS, rotation=35)
            if i == 0:
                ax.set_title(signal.replace("_", " "))
            if j == 0:
                ax.set_ylabel(proxy + "\nNull mean ΔR² (pp)")
    fig.suptitle(
        "Whole-session permutation reference • all 32 task tests\nError bars: ±1.96 Monte Carlo SE of the mean across networks; separate panel scales",
        fontsize=13,
    )
    fig.savefig(OUT / "null_means.png", dpi=180)
    plt.close(fig)


def main():
    scores = pd.concat(
        [pd.read_csv(OUT / f"seed_{s}/scores.csv") for s in range(18, 48)],
        ignore_index=True,
    )
    scores.to_csv(OUT / "seed_scores.csv", index=False)
    d = summary(scores)
    d.to_csv(OUT / "summary.csv", index=False)
    previous = pd.read_csv(PREVIOUS / "new_bold_summary.csv")
    comp = previous.merge(
        d, on=KEYS, suffixes=("_previous", "_null_adjusted"), validate="one_to_one"
    )
    comp["changed_q05"] = (comp.q_previous < 0.05) != (comp.q_null_adjusted < 0.05)
    comp.to_csv(OUT / "test_comparison.csv", index=False)
    diag = pd.concat(
        [
            pd.read_csv(OUT / f"seed_{s}/exchangeability_diagnostics.csv")
            for s in range(18, 48)
        ]
    )
    diag.to_csv(OUT / "exchangeability_diagnostics.csv", index=False)
    strat = pd.concat(
        [pd.read_csv(OUT / f"seed_{s}/stratified_scores.csv") for s in range(18, 48)]
    )
    st = summary(strat)
    st.to_csv(OUT / "gain_stratified_summary.csv", index=False)
    sensitivity = d.merge(st, on=KEYS, suffixes=("_unrestricted", "_stratified"))
    sensitivity["changed_q05"] = (sensitivity.q_unrestricted < 0.05) != (
        sensitivity.q_stratified < 0.05
    )
    sensitivity.to_csv(OUT / "gain_stratification_comparison.csv", index=False)
    halves = []
    for half in [0, 1]:
        subset = scores.copy()
        for index, row in subset.iterrows():
            arr = np.load(OUT / f"seed_{int(row.seed)}" / f"{row.signal}_null.npz")[
                "null"
            ]
            # The model's region order is verified below rather than assumed.
            from four_module_network._support._common import REGIONS as model_regions

            channel = ["updating", "activity"].index(row.proxy) * 4 + list(
                model_regions
            ).index(row.region)
            v = arr[half * 100 : (half + 1) * 100, channel]
            subset.loc[index, "null_mean"] = v.mean()
            subset.loc[index, "excess"] = row.observed - v.mean()
            subset.loc[index, "null_mean_mcse"] = v.std(ddof=1) / 10
        halves.append(summary(subset))
    stability = halves[0].merge(halves[1], on=KEYS, suffixes=("_first100", "_last100"))
    stability["changed_q05"] = (stability.q_first100 < 0.05) != (
        stability.q_last100 < 0.05
    )
    stability.to_csv(OUT / "monte_carlo_stability.csv", index=False)
    import hashlib

    before = json.loads((OUT / "manuscript_before.json").read_text())
    assert all(
        hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
        for name, digest in before.items()
    )
    draw(d)
    draw(d, raw=True)
    null_plot(d)
    lines = [
        "WHOLE-SESSION RESIDUAL PERMUTATION SENSITIVITY ANALYSIS",
        "",
        "200 unrestricted and 200 gain-quartile-restricted permutations per network and variable; 30 networks, 4 variables, 8 channels.",
        "Same prepared data and observed gains as the corrected cohort. Design and noisy responses cached during fitting; seed18 audit matrices retained. Other temporary matrix caches may be released after both analyses; random-stream metadata permits regeneration.",
        "Reduced nuisance fits estimated separately within train/test for surrogate generation. Predictive full/reduced models refitted only on surrogate training responses and scored on surrogate test responses.",
        "Whole residual time courses and all eight channels moved jointly; training and test permutations independent; predictors and preprocessing fixed.",
        "Group test: one-sided one-sample t test on observed gain minus network-specific null mean; BH across 32. Bootstrap intervals resample networks.",
        "Per-network permutation p-values have minimum 1/201. Group p-values use the 30-network t test, not pooled permutations.",
        "Landmark two-sided tests and paired response estimates are unchanged. No manuscript files changed.",
        "This approximate conditional null assumes exchangeable residual blocks and adequate nuisance specification. Equal-length independent sessions alone do not guarantee conditional exchangeability.",
        "Gain-quartile sensitivity restricts residual swaps within each split’s empirical gain quartiles; it reduces one source of heterogeneity, but does not prove exchangeability.",
        "Reference: Winkler et al. 2014, Permutation inference for the general linear model (Freedman–Lane procedure), https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/",
        "",
        f"Null means range (pp): {100 * d.null_mean.min():.6g} to {100 * d.null_mean.max():.6g}",
        f"Test status changes versus previous two-sided zero-gain tests: {comp.changed_q05.sum()}/32",
        f"Status changes under gain-quartile restriction: {sensitivity.changed_q05.sum()}/32",
        f"Max absolute gain/residual-energy Spearman correlation: {diag.residual_energy_gain_spearman.abs().max():.4f}",
        "",
        d.to_string(index=False),
    ]
    lines.append(
        f"Significance status differences between first and last 100 permutations: {stability.changed_q05.sum()}/32"
    )
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[12:17]))


if __name__ == "__main__":
    main()
