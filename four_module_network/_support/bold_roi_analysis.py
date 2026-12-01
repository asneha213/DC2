"""Exploratory fMRI-style ROI report; never changes manuscript files.

GG omnibus Holm12; gated pairwise sign flips Holm72; separate post-hoc
architecture contrasts Holm12 and map contrasts Holm48. These separate families
are explicitly exploratory and do not jointly control every inference in the report.
"""

from pathlib import Path
from itertools import combinations
import json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import f, t, skew, binomtest
from threadpoolctl import threadpool_limits
from four_module_network._support.bold_module_contrasts import collect
from four_module_network._support.bold_module_contrasts import ART
from four_module_network._support.bold_module_contrasts import ROOT
from four_module_network._support.bold_module_contrasts import SEEDS
from four_module_network._support.bold_module_contrasts import REGIONS
from four_module_network._support._common import holm

OUT = ART / "bold_roi_refinement_30seeds"
COMPS = [
    "event_outcome",
    "physical_velocity",
    "physical_magnitude",
    "reward_proximity",
    "landmark_insertion",
    "landmark_context",
]
TITLES = [
    "Reward outcome",
    "Velocity level",
    "Velocity change",
    "Reward proximity",
    "Landmark insertion",
    "Landmark context",
]
PROXIES = ["activity", "updating"]
COLORS = ["#377eb8", "#8555a5", "#38976d", "#d77f28"]


def gg_anova(x):
    n, k = x.shape
    grand = x.mean()
    means = x.mean(0)
    error = x - x.mean(1, keepdims=True) - means + grand
    ss = n * np.sum((means - grand) ** 2)
    sse = np.sum(error**2)
    stat = (ss / (k - 1)) / (sse / ((n - 1) * (k - 1)))
    h = np.eye(k) - np.ones((k, k)) / k
    cov = h @ np.cov(x, rowvar=False) @ h
    eps = np.trace(cov) ** 2 / ((k - 1) * np.trace(cov @ cov))
    eps = float(np.clip(eps, 1 / (k - 1), 1))
    return dict(
        F=stat,
        epsilon_GG=eps,
        df1=eps * (k - 1),
        df2=eps * (k - 1) * (n - 1),
        p=f.sf(stat, eps * (k - 1), eps * (k - 1) * (n - 1)),
    )


def cm_interval(x):
    n, k = x.shape
    norm = x - x.mean(1, keepdims=True) + x.mean()
    half = t.ppf(0.975, n - 1) * norm.std(0, ddof=1) / np.sqrt(n) * np.sqrt(k / (k - 1))
    return x.mean(0), half


def signflip(v, signs):
    # Under sign inversion the sum of squares is fixed, so |sum| ordering is
    # identical to |studentized mean| ordering. Test against zero, not centered v.
    sums = signs @ v
    observed = v.sum(0)
    tol = 1e-12 * np.maximum(1, np.abs(observed))
    p = (1 + (np.abs(sums) >= np.abs(observed) - tol).sum(0)) / (len(signs) + 1)
    return p


def analyze(data):
    rng = np.random.default_rng(32017)
    signs = (rng.integers(0, 2, size=(99999, len(SEEDS)), dtype=np.int8) * 2 - 1).astype(float)
    arrays = {}
    omnibus = []
    rows = []
    vectors = []
    targets = {
        ("event_outcome", "BG"),
        ("reward_proximity", "BG"),
        ("physical_magnitude", "MOTOR"),
        ("reward_proximity", "MOTOR"),
        ("landmark_insertion", "VIS"),
        ("landmark_context", "HPC"),
    }
    for proxy in PROXIES:
        for comp in COMPS:
            x = (
                data[(data.proxy == proxy) & (data.comparison == comp)]
                .pivot(index="seed", columns="region", values="value")
                .loc[SEEDS, list(REGIONS)]
                .to_numpy()
            )
            arrays[(proxy, comp)] = x
            omnibus.append(dict(proxy=proxy, comparison=comp, **gg_anova(x)))
            for a, b in combinations(range(4), 2):
                v = x[:, a] - x[:, b]
                vectors.append(v)
                rows.append(
                    dict(
                        proxy=proxy,
                        comparison=comp,
                        kind="pairwise",
                        a=REGIONS[a],
                        b=REGIONS[b],
                        architecture=False,
                    )
                )
            for a in range(4):
                vectors.append(x[:, a] - np.delete(x, a, axis=1).mean(1))
                rows.append(
                    dict(
                        proxy=proxy,
                        comparison=comp,
                        kind="versus_rest",
                        a=REGIONS[a],
                        b="others",
                        architecture=(comp, REGIONS[a]) in targets,
                    )
                )
    v = np.array(vectors).T
    d = pd.DataFrame(rows)
    d["mean"] = v.mean(0)
    d["dz"] = v.mean(0) / v.std(0, ddof=1)
    d["p_flip"] = signflip(v, signs)
    d["skewness"] = skew(v, axis=0, bias=False)
    d["n_positive"] = (v > 0).sum(0)
    d["p_sign_median"] = [
        binomtest(int((a > 0).sum()), int((a != 0).sum()), 0.5).pvalue for a in v.T
    ]
    draws = rng.integers(len(SEEDS), size=(10000, len(SEEDS)))
    ci = np.quantile(
        np.stack([v[idx].mean(0) for idx in draws]), [0.025, 0.975], axis=0
    )
    d["ci_low"], d["ci_high"] = ci
    pair = d.kind == "pairwise"
    rest = ~pair
    arch = d.architecture
    d.loc[pair, "p_holm72"] = holm(d.loc[pair, "p_flip"].to_numpy())
    d.loc[rest, "p_holm48"] = holm(d.loc[rest, "p_flip"].to_numpy())
    d.loc[arch, "p_holm12_architecture"] = holm(d.loc[arch, "p_flip"].to_numpy())
    omni = pd.DataFrame(omnibus)
    omni["p_holm12"] = holm(omni.p.to_numpy())
    d = d.merge(
        omni[["proxy", "comparison", "p_holm12"]],
        on=["proxy", "comparison"],
        validate="many_to_one",
    )
    d["gated_pairwise_significant"] = (d.p_holm72 < 0.05) & (d.p_holm12 < 0.05)
    interaction = []
    ivecs = []
    for proxy in PROXIES:
        reward = (
            arrays[(proxy, "event_outcome")][:, REGIONS.index("BG")]
            - arrays[(proxy, "event_outcome")][:, REGIONS.index("MOTOR")]
        )
        velocity = (
            arrays[(proxy, "physical_magnitude")][:, REGIONS.index("BG")]
            - arrays[(proxy, "physical_magnitude")][:, REGIONS.index("MOTOR")]
        )
        for label, value in [
            ("reward_BG_minus_MOTOR", reward),
            ("velocity_BG_minus_MOTOR", velocity),
            ("interaction_reward_minus_velocity", reward - velocity),
        ]:
            ivecs.append(value)
            interaction.append(
                dict(
                    proxy=proxy,
                    contrast=label,
                    mean=value.mean(),
                    dz=value.mean() / value.std(ddof=1),
                    n_positive=int((value > 0).sum()),
                    skewness=skew(value, bias=False),
                    p_sign_median=binomtest(int((value > 0).sum()), len(SEEDS), 0.5).pvalue,
                )
            )
    it = pd.DataFrame(interaction)
    iv = np.array(ivecs).T
    it["p_flip"] = signflip(iv, signs)
    it["p_holm6"] = holm(it.p_flip.to_numpy())
    it["p_sign_holm6"] = holm(it.p_sign_median.to_numpy())
    ici = np.quantile(
        np.stack([iv[idx].mean(0) for idx in draws]), [0.025, 0.975], axis=0
    )
    it["ci_low"], it["ci_high"] = ici
    return arrays, omni, d, it


def plots(arrays, omni, d, it):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    shown = [c for c in COMPS if c != "physical_velocity"]
    fig, axes = plt.subplots(2, 5, figsize=(18, 10))
    fig.subplots_adjust(
        left=0.065, right=0.99, top=0.87, bottom=0.18, hspace=0.45, wspace=0.4
    )
    for i, proxy in enumerate(PROXIES):
        for j, comp in enumerate(shown):
            ax = axes[i, j]
            x = arrays[(proxy, comp)]
            mean, half = cm_interval(x)
            ax.plot(range(4), x.T, color="gray", alpha=0.25, lw=0.6)
            ax.scatter(
                np.tile(np.arange(4), len(x)), x.ravel(), c="gray", s=5, alpha=0.3
            )
            ax.errorbar(
                range(4),
                mean,
                yerr=half,
                color="black",
                lw=1.5,
                capsize=4,
                fmt="none",
                zorder=4,
            )
            ax.scatter(range(4), mean, c=COLORS, s=38, zorder=5)
            ax.axhline(0, color="gray", lw=0.6)
            low = min(0, x.min(), (mean - half).min())
            high = max(0, x.max(), (mean + half).max())
            span = max(high - low, 1e-5)
            pairs = d[
                (d.proxy == proxy)
                & (d.comparison == comp)
                & d.gated_pairwise_significant
            ]
            for k, (_, r) in enumerate(pairs.iterrows()):
                a, b = REGIONS.index(r.a), REGIONS.index(r.b)
                y = high + span * (0.1 + 0.12 * k)
                ax.plot(
                    [a, a, b, b],
                    [y - span * 0.02, y, y, y - span * 0.02],
                    color="black",
                    lw=0.7,
                )
                ax.text((a + b) / 2, y, "*", ha="center", va="bottom", fontsize=9)
            ax.set_ylim(low - span * 0.1, high + span * (0.25 + 0.12 * len(pairs)))
            ax.set_xticks(range(4), REGIONS, rotation=35, ha="right")
            ax.spines[["top", "right"]].set_visible(False)
            op = (
                omni[(omni.proxy == proxy) & (omni.comparison == comp)].iloc[0].p_holm12
            )
            ax.set_title(
                TITLES[COMPS.index(comp)] + f"\nGG omnibus adj. p={op:.2g}", fontsize=10
            )
            ax.set_ylabel(
                ("Magnitude" if i == 0 else "Updating")
                + "\n"
                + ("Observed ΔR² (pp)" if j < 3 else "Paired response (SD)")
            )
    fig.suptitle(f"Paired-network ROI profiles • {len(SEEDS)} networks", fontsize=17)
    fig.text(
        0.065,
        0.035,
        "Grey lines join the four modules within each network. Coloured points: means; error bars: 95% Cousineau–Morey within-network intervals.\nBrackets: two-sided sign-flip pairwise p, Holm across all 72 pairs, shown only after a significant GG omnibus test (Holm across 12).\nExploratory analysis; sign flipping assumes symmetric paired differences. Landmark context is familiar minus altered. All axes use their own scales.",
        fontsize=10,
    )
    fig.savefig(OUT / "roi_paired.png", dpi=160)
    fig.savefig(OUT / "roi_paired.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for i, proxy in enumerate(PROXIES):
        ax = axes[i]
        cells = np.column_stack(
            [
                arrays[(proxy, c)][:, REGIONS.index(r)]
                for c in ["event_outcome", "physical_magnitude"]
                for r in ["BG", "MOTOR"]
            ]
        )
        mean, half = cm_interval(cells)
        for k, r in enumerate(["BG", "MOTOR"]):
            ids = [k, k + 2]
            color = COLORS[REGIONS.index(r)]
            ax.plot([0, 1], cells[:, ids].T, color=color, alpha=0.13, lw=0.6)
            ax.errorbar(
                [0, 1],
                mean[ids],
                yerr=half[ids],
                color=color,
                fmt="o-",
                capsize=4,
                lw=2,
                label=r,
            )
        ax.set_xticks([0, 1], ["Reward outcome", "Velocity change"])
        ax.set_ylabel("Observed ΔR² (pp)")
        ax.legend(frameon=False)
        ir = it[
            (it.proxy == proxy) & (it.contrast == "interaction_reward_minus_velocity")
        ].iloc[0]
        ax.set_title(
            proxy + f"\nInteraction={ir['mean']:.3g} pp; adj. p={ir.p_holm6:.3g}"
        )
        sr = it[(it.proxy == proxy) & (it.contrast == "reward_BG_minus_MOTOR")].iloc[0]
        sv = it[(it.proxy == proxy) & (it.contrast == "velocity_BG_minus_MOTOR")].iloc[
            0
        ]
        ax.text(
            0.03,
            0.95,
            f"BG − MOTOR: reward {sr['mean']:+.3g} pp (p={sr.p_holm6:.3g})\nBG − MOTOR: velocity {sv['mean']:+.3g} pp (p={sv.p_holm6:.3g})",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
        ax.margins(y=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("BG–MOTOR crossover in standardized predictive readouts", fontsize=15)
    fig.subplots_adjust(bottom=0.22, top=0.8, wspace=0.35)
    fig.text(
        0.07,
        0.035,
        "Paired networks; 95% Cousineau–Morey intervals across four cells. Sign-flip p-values corrected across six crossover-family tests.\nTask-specific control models differ: the numeric interaction is readout-dependent, not a matched-task physiological interaction.\nOpposite directions are invariant to positive rescaling within each task; interaction magnitudes and p-values need not be.",
        fontsize=9,
    )
    fig.savefig(OUT / "bg_motor_crossover.png", dpi=180)
    plt.close(fig)

    for proxy in PROXIES:
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        for ax, comp in zip(axes.ravel(), COMPS):
            sub = d[
                (d.proxy == proxy) & (d.comparison == comp) & (d.kind == "pairwise")
            ]
            values = np.full((4, 4), np.nan)
            labels = np.full((4, 4), "", dtype=object)
            for _, r in sub.iterrows():
                a, b = REGIONS.index(r.a), REGIONS.index(r.b)
                values[b, a] = -r["mean"]
                labels[b, a] = f"{-r['mean']:.3g}"
                values[a, b] = r.dz
                labels[a, b] = f"{r.dz:.2f}" + ("*" if r.p_holm72 < 0.05 else "")
            # Independently normalize the two unit systems; numeric labels remain authoritative.
            rgba = np.ones((4, 4, 4))
            for lower in [True, False]:
                mask = (
                    np.tril(np.ones((4, 4), dtype=bool), -1)
                    if lower
                    else np.triu(np.ones((4, 4), dtype=bool), 1)
                )
                bound = max(np.max(np.abs(values[mask])), 1e-12)
                rgba[mask] = plt.cm.RdBu_r(0.15 + 0.7 * (values[mask] / bound + 1) / 2)
            ax.imshow(rgba)
            for a in range(4):
                for b in range(4):
                    if a != b:
                        ax.text(
                            b,
                            a,
                            labels[a, b],
                            ha="center",
                            va="center",
                            color="black",
                        )
            ax.set_xticks(range(4), REGIONS)
            ax.set_yticks(range(4), REGIONS)
            ax.set_title(TITLES[COMPS.index(comp)])
        fig.suptitle(proxy + " • pairwise supplement: each entry is row minus column")
        fig.subplots_adjust(bottom=0.12, top=0.9, hspace=0.4)
        fig.text(
            0.07,
            0.025,
            "Lower triangle: mean paired difference (pp for tasks; reference SD for landmarks). Upper triangle: paired d_z; * Holm sign-flip p < .05 (72 pairs).\nRed positive, blue negative; triangles independently colour-scaled within each panel. All pairs shown, without omnibus gating.",
            fontsize=9,
        )
        fig.savefig(OUT / f"pairwise_{proxy}.png", dpi=160)
        fig.savefig(OUT / f"pairwise_{proxy}.pdf")
        plt.close(fig)

    for proxy in PROXIES:
        fig, axes = plt.subplots(1, 6, figsize=(17, 3.5))
        positions = [(-0.65, 0.4), (0.65, 0.4), (-0.65, -0.5), (0.65, -0.5)]
        vmax = max(1, d[(d.proxy == proxy) & (d.kind == "versus_rest")].dz.abs().max())
        for ax, comp in zip(axes, COMPS):
            sub = d[
                (d.proxy == proxy) & (d.comparison == comp) & (d.kind == "versus_rest")
            ].set_index("a")
            for a, b in combinations(range(4), 2):
                ax.plot(
                    [positions[a][0], positions[b][0]],
                    [positions[a][1], positions[b][1]],
                    color="#dddddd",
                    lw=1,
                    zorder=0,
                )
            for r, (x, y) in zip(REGIONS, positions):
                row = sub.loc[r]
                sig = row.p_holm48 < 0.05
                color = plt.cm.RdBu_r((row.dz / vmax + 1) / 2) if sig else "#eeeeee"
                ax.add_patch(Circle((x, y), 0.37, facecolor=color, edgecolor="#888888"))
                ax.text(
                    x,
                    y,
                    r,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if sig and abs(row.dz) / vmax > 0.5 else "black",
                )
                if sig:
                    ax.text(x, y - 0.52, f"dz={row.dz:+.2f}", ha="center", fontsize=7)
            ax.set_xlim(-1.2, 1.2)
            ax.set_ylim(-1.2, 1)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(TITLES[COMPS.index(comp)], fontsize=9)
        fig.suptitle(
            proxy
            + " • module-versus-rest maps (exploratory; not anatomical activation maps)",
            fontsize=13,
        )
        fig.text(
            0.05,
            0.03,
            "Red: positive paired dz; blue: negative paired dz. Grey: not significant. Threshold: sign-flip p, Holm across 48 module-versus-rest contrasts.\nLines are a schematic layout, not tested pathways. A negative contrast means smaller than the other-module average, not neural inhibition.",
            fontsize=9,
        )
        fig.subplots_adjust(bottom=0.25, top=0.8)
        fig.savefig(OUT / f"module_maps_{proxy}.png", dpi=160)
        plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protected = [
        ROOT / "paper/brain-wide representations/template.tex",
        ROOT / "paper/brain-wide representations/template.pdf",
        ROOT / "paper/brain-wide representations/texs/simulated_bold_methods.tex",
        ROOT / "paper/brain-wide representations/figures/figure6_combined.pdf",
    ]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    with threadpool_limits(limits=1):
        arrays, omni, d, it = analyze(collect())
        _, somni, sd, sit = analyze(collect(True))
    for name, table in [
        ("omnibus", omni),
        ("contrasts", d),
        ("crossover", it),
        ("null_adjusted_omnibus", somni),
        ("null_adjusted_contrasts", sd),
        ("null_adjusted_crossover", sit),
    ]:
        table.to_csv(OUT / f"{name}.csv", index=False)
    d[d.architecture].to_csv(OUT / "posthoc_architecture_contrasts.csv", index=False)
    plots(arrays, omni, d, it)
    assert all(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items()
    )
    lines = [
        "EXPLORATORY ROI-STYLE ANALYSIS",
        "",
        "30 networks paired across four modules. Architecture-motivated contrasts were specified after viewing prior data; not preregistered.",
        "Omnibus: one-factor repeated-measures ANOVA with Greenhouse–Geisser epsilon; Holm across 12 variable/proxy combinations. GG addresses sphericity, not skewness or nonnormality.",
        "Pairwise: 99999 random whole-network sign flips, plus-one p-values, two-sided; Holm across 72 pairs. Main plot brackets additionally gated on adjusted omnibus p<.05.",
        "Separate exploratory families: 12 architecture-motivated module-versus-rest contrasts; 48 module-versus-rest map tests; 6 BG/MOTOR simple-effect and interaction tests across both proxies. No global FWER control is claimed across these separate families.",
        "Sign flips assume symmetric paired differences under the null, not merely independence. Sample skewness is recorded; median sign tests are a sensitivity with a different estimand.",
        "Reported paired effect size dz=mean difference/sample SD of differences. Bootstrap difference intervals use 10000 paired network resamples.",
        "ROI error bars: Cousineau–Morey 95% intervals, normalization within each network across four modules. Crossover intervals normalize across four BG/MOTOR x task cells. These are visualization intervals, not direct CIs for a particular pairwise contrast.",
        "Interaction = (BG-MOTOR reward outcome) minus (BG-MOTOR absolute velocity change). Both are Delta R2 in pp, but controls and denominator interpretations differ; numeric interaction is scale/readout-dependent. The directional crossover is invariant to positive within-task rescaling.",
        "The analysis concerns standardized readouts, not absolute metabolic activity. Module-derived controls can remove different amounts of variance. BG receives the reward tag directly. No uniquely specialized biological mechanism is established.",
        "Sources: FSL randomise https://fsl.fmrib.ox.ac.uk/fsl/docs/statistics/randomise.html ; Morey (2008) https://www.tqmp.org/RegularArticles/vol04-2/p061/p061.pdf",
        "",
        it.to_string(index=False),
    ]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    (OUT / "verification.json").write_text(
        json.dumps(
            dict(
                manuscript_unchanged=True,
                hashes=hashes,
                n_networks=30,
                n_sign_flips=99999,
            ),
            indent=2,
        )
    )
    print(it.to_string(index=False))


if __name__ == "__main__":
    main()
