"""Exploratory paired module comparisons; no manuscript writes.

All 4 module-minus-other-mean and 6 pairwise contrasts, in both proxies, across
4 task variables and 2 landmark comparisons: one Holm family of 120 tests.
Primary estimand is the displayed standardized effect, not biological amplitude.
Null-adjusted task gains provide a separately labelled sensitivity analysis.
"""

from pathlib import Path
from itertools import combinations
import hashlib, json
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from four_module_network._support._common import REGIONS
from four_module_network._support._common import holm

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/four_module_network"
OUT = ART / "bold_module_contrasts_30seeds"
SEEDS = list(range(18, 48))
KEYS = ["proxy", "comparison", "contrast_type", "contrast"]


def collect(null_adjusted=False):
    task = pd.read_csv(ART / "bold_session_permutation_30seeds/seed_scores.csv")
    task["value"] = 100 * task["excess" if null_adjusted else "observed"]
    task = task.rename(columns={"signal": "comparison"})
    task["unit"] = "percentage points"
    rows = [task[["seed", "proxy", "region", "comparison", "value", "unit"]]]
    for kind, filename, metric, comparison, factor in [
        ("surprise", "new_surprise_seed_scores.csv", "bold_", "landmark_insertion", 1),
        (
            "context",
            "new_context_seed_scores.csv",
            "full_bold_",
            "landmark_context",
            -1,
        ),
    ]:
        d = pd.read_csv(ART / "bold_normalization_corrected_30seeds" / filename)
        if kind == "surprise":
            d = d[d.condition == "insertion"]
        for proxy in ["activity", "updating"]:
            q = d[d.metric == metric + proxy].copy()
            q["value"] *= factor
            rows.append(
                q.assign(
                    proxy=proxy, comparison=comparison, unit="centered reference SD"
                )[["seed", "proxy", "region", "comparison", "value", "unit"]]
            )
    return pd.concat(rows, ignore_index=True)


def compute(data):
    draws = np.random.default_rng(31907).integers(30, size=(10000, 30))
    rows, paired = [], []
    for (proxy, comparison), g in data.groupby(["proxy", "comparison"], sort=False):
        wide = g.pivot(index="seed", columns="region", values="value").loc[
            SEEDS, list(REGIONS)
        ]
        assert wide.shape == (30, 4) and np.isfinite(wide.to_numpy()).all()
        contrasts = [
            ("versus_others", r + " minus others", r, [x for x in REGIONS if x != r])
            for r in REGIONS
        ]
        contrasts += [
            ("pairwise", a + " minus " + b, a, [b]) for a, b in combinations(REGIONS, 2)
        ]
        for typ, label, a, bs in contrasts:
            v = (wide[a] - wide[bs].mean(axis=1)).to_numpy()
            lo, hi = np.quantile(v[draws].mean(1), [0.025, 0.975])
            result = ttest_1samp(v, 0)
            rows.append(
                dict(
                    proxy=proxy,
                    comparison=comparison,
                    contrast_type=typ,
                    contrast=label,
                    focal=a,
                    reference=" + ".join(bs),
                    mean=v.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    t=result.statistic,
                    p=result.pvalue,
                    n_seeds=30,
                    unit=g.unit.iloc[0],
                    n_positive=int((v > 0).sum()),
                    n_negative=int((v < 0).sum()),
                )
            )
            paired.extend(
                dict(
                    seed=s,
                    proxy=proxy,
                    comparison=comparison,
                    contrast_type=typ,
                    contrast=label,
                    value=float(x),
                )
                for s, x in zip(SEEDS, v)
            )
    summary = pd.DataFrame(rows)
    assert len(summary) == 120 and np.isfinite(summary.p).all()
    summary["p_holm120"] = holm(summary.p.to_numpy())
    return summary, pd.DataFrame(paired)


def plot(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#377eb8", "#8555a5", "#38976d", "#d77f28"]
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.5))
    fig.subplots_adjust(
        left=0.08, right=0.99, top=0.84, bottom=0.18, wspace=0.42, hspace=0.6
    )
    comparisons = [
        "event_outcome",
        "physical_magnitude",
        "reward_proximity",
        "landmark_insertion",
        "landmark_context",
    ]
    titles = [
        "Reward outcome",
        "Absolute velocity change",
        "Reward proximity",
        "Landmark insertion",
        "Landmark context\nFamiliar − altered",
    ]
    for i, proxy in enumerate(["activity", "updating"]):
        for j, (comparison, title) in enumerate(zip(comparisons, titles)):
            ax = axes[i, j]
            d = (
                summary[
                    (summary.proxy == proxy)
                    & (summary.comparison == comparison)
                    & (summary.contrast_type == "versus_others")
                ]
                .set_index("focal")
                .loc[list(REGIONS)]
            )
            for k, (region, color) in enumerate(zip(REGIONS, colors)):
                row = d.loc[region]
                sig = row.p_holm120 < 0.05
                ax.errorbar(
                    row["mean"],
                    3 - k,
                    xerr=[[row["mean"] - row.ci_low], [row.ci_high - row["mean"]]],
                    fmt="o",
                    color=color,
                    markerfacecolor=color if sig else "white",
                    capsize=3,
                )
                ax.annotate(
                    "*" if sig else "ns",
                    (row.ci_high, 3 - k),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                )
            ax.axvline(0, color="gray", lw=0.8)
            ax.set_yticks(range(4), list(REGIONS)[::-1])
            ax.set_ylim(-0.6, 3.6)
            ax.margins(x=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel("Difference (pp)" if j < 3 else "Difference (reference SD)")
            if i == 0:
                ax.set_title(title, fontsize=11)
    fig.text(
        0.015,
        0.65,
        "Activity magnitude",
        rotation=90,
        va="center",
        fontsize=12,
        weight="bold",
    )
    fig.text(
        0.015,
        0.30,
        "Hidden-state updating",
        rotation=90,
        va="center",
        fontsize=12,
        weight="bold",
    )
    fig.suptitle(
        "Direct module comparisons • each module minus the mean of the other three",
        fontsize=16,
        y=0.97,
    )
    fig.text(
        0.5,
        0.91,
        "Paired within each of 30 networks • positive = larger standardized effect than the other-module average",
        ha="center",
        fontsize=11,
    )
    fig.text(
        0.08,
        0.045,
        "Error bars: marginal 95% network-bootstrap intervals. Filled points / *: two-sided paired t test, Holm-adjusted p < 0.05.\nOne family of 120 comparisons includes all four module-versus-others and all six pairwise contrasts, both proxies, four task variables and two landmark tests.\nThese exploratory contrasts compare standardized effects, not physiological amplitudes. A module-versus-average contrast does not establish dominance over every module.",
        fontsize=9,
    )
    for ext in ["png", "svg"]:
        fig.savefig(OUT / f"module_vs_others.{ext}", dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    before = {
        str(f): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in [
            ROOT / "paper/brain-wide representations/template.tex",
            ROOT / "paper/brain-wide representations/template.pdf",
            ROOT / "paper/brain-wide representations/texs/simulated_bold_methods.tex",
            ROOT / "paper/brain-wide representations/figures/figure6_combined.pdf",
        ]
    }
    primary, paired = compute(collect())
    sensitive, _ = compute(collect(True))
    primary.to_csv(OUT / "all_module_contrasts.csv", index=False)
    paired.to_csv(OUT / "paired_seed_contrasts.csv", index=False)
    sensitive.to_csv(OUT / "null_adjusted_sensitivity.csv", index=False)
    sensitivity = primary.merge(
        sensitive,
        on=KEYS,
        suffixes=("_primary", "_null_adjusted"),
        validate="one_to_one",
    )
    sensitivity["changed_significance"] = (sensitivity.p_holm120_primary < 0.05) != (
        sensitivity.p_holm120_null_adjusted < 0.05
    )
    sensitivity.to_csv(OUT / "sensitivity_comparison.csv", index=False)
    targets = [
        ("event_outcome", "BG"),
        ("reward_proximity", "BG"),
        ("physical_magnitude", "MOTOR"),
        ("reward_proximity", "MOTOR"),
        ("landmark_insertion", "VIS"),
        ("landmark_context", "HPC"),
    ]
    claims = pd.concat(
        [
            primary[
                (primary.comparison == c)
                & (primary.focal == r)
                & (primary.contrast_type == "versus_others")
            ]
            for c, r in targets
        ]
    )
    claims.to_csv(OUT / "claims_audit.csv", index=False)
    plot(primary)
    lines = [
        "DIRECT MODULE COMPARISONS: EXPLORATORY AUDIT",
        "",
        "Not preregistered: the comparisons were added after observing the original figure. All module-versus-other-mean and pairwise contrasts were included to avoid selecting only favorable contrasts.",
        "Primary: observed standardized effects; task values are Delta R2 in percentage points. Landmark insertion is insertion minus unchanged; context is familiar minus altered.",
        "Each contrast is calculated within network; two-sided one-sample t test on 30 paired differences. One Holm family of 120 tests, including undisplayed velocity-level comparisons. Marginal 95% bootstrap intervals use 10000 paired network resamples and are not simultaneous.",
        "Sensitivity: replace task values with observed minus network-specific permutation mean; same 120-test family. Landmark values unchanged.",
        "A significant module-minus-others contrast supports a difference from the average, not superiority over each other module. Pairwise contrasts are provided for that stronger claim. No module-by-proxy interaction tests are included.",
        "Module scales and controls differ across experiments. Comparisons describe relative standardized readouts under the hypothetical observation model; they do not establish absolute metabolic amplitude differences or uniquely specialized biological roles.",
        "Reference: Gelman and Stern (2006), The difference between significant and not significant is not itself statistically significant. DOI:10.1198/000313006X152649.",
        "",
        f"Significance changes under null-adjusted task sensitivity: {sensitivity.changed_significance.sum()}/120",
        "",
        claims[
            [
                "proxy",
                "comparison",
                "contrast",
                "mean",
                "ci_low",
                "ci_high",
                "p_holm120",
            ]
        ].to_string(index=False),
    ]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    assert all(
        hashlib.sha256(Path(f).read_bytes()).hexdigest() == h for f, h in before.items()
    )
    (OUT / "verification.json").write_text(
        json.dumps(
            dict(
                n_networks=30,
                n_tests=120,
                manuscript_unchanged=True,
                manuscript_hashes=before,
            ),
            indent=2,
        )
    )
    print("\n".join(lines[-3:]))


if __name__ == "__main__":
    main()
