"""Navigation training and manuscript analyses, using only this run's outputs."""

from pathlib import Path
import json
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def run(stage, cfg, args):
    root = Path(cfg["root"])
    art = root / "navigation"
    figures = root / "figures"
    art.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    seed = int(args[0]) if args else None
    lesion = stage.startswith("lesion_")
    source = art / ("lesion_training" if lesion else "training")
    updates = cfg["navigation_updates"]
    seeds = cfg["navigation_seeds"]
    checkpoint = source / f"seed_{seed}/update_{updates}/checkpoint.pt"
    readouts = art / ("lesion_readouts" if lesion else "readouts")
    spatial = art / ("lesion_spatial" if lesion else "spatial")
    minimum = 1 if cfg["profile"] == "smoke" else 1200
    from four_module_network._support import coordination_interventions as channels
    from four_module_network._support import landmark_surprise as landmark
    from four_module_network._support import _figure6_analysis as analysis

    channels.SOURCE = art / "training"
    channels.UPDATES = updates
    landmark.SOURCE = art / "training"
    landmark.UPDATES = updates
    landmark.N = cfg["landmark_episodes"]
    landmark.PLAN = dict(landmark.PLAN, sessions=landmark.N)
    analysis.SPLITS = [
        ("train", cfg["bold_train"], 910021),
        ("validation", 192, 920021),
        ("test", cfg["bold_test"], 930021),
    ]
    bold = art / "bold_normalization_corrected_30seeds"
    null = art / "bold_session_permutation_30seeds"
    if stage in ["navigation_train", "lesion_train"]:
        command = [
            sys.executable,
            "-m",
            "four_module_network._support.train_snapshot_batch",
            "--seed",
            str(seed),
            "--out-root",
            str(source),
            "--targets",
            str(updates),
            "--threads",
            "1",
        ]
        if lesion:
            command.append("--lesion-hpc")
        subprocess.run(command, check=True, cwd=ROOT)
        return [checkpoint, checkpoint.parent / "bg_motor_training.csv"]
    if stage == "navigation_behavior":
        m, nets, c, _ = channels.load(seed, cfg["navigation_episodes"])
        m.set_seed(seed)
        ev = m.evaluate(*nets, c)
        out = art / "behavior" / f"seed_{seed}"
        out.mkdir(parents=True, exist_ok=True)
        m.plot_behavior(ev, c, out)
        m.plot_bg_reward_expectation(ev, c, out)
        return list(out.glob("*.csv"))
    if stage == "figure4":
        from four_module_network._support import manuscript as builder

        current = art / "assembled"
        out = current / "figure4"
        out.mkdir(parents=True, exist_ok=True)
        pd.concat(
            [
                pd.read_csv(
                    art / f"training/seed_{s}/update_{updates}/bg_motor_training.csv"
                ).assign(seed=s)
                for s in seeds
            ]
        ).to_csv(out / "training_seed_scores.csv", index=False)
        rows = []
        for s in seeds:
            folder = art / "behavior" / f"seed_{s}"
            for r in pd.read_csv(
                folder / "motor_velocity_by_position_gain.csv"
            ).itertuples():
                rows.append(
                    dict(
                        seed=s,
                        panel="e",
                        series={
                            "low": "Low gain",
                            "mid": "Middle gain",
                            "high": "High gain",
                        }[r.gain_group],
                        x=r.position,
                        value=r.wheel_velocity,
                    )
                )
            for r in pd.read_csv(
                folder / "bg_reward_expectation_by_position.csv"
            ).itertuples():
                rows.append(
                    dict(
                        seed=s,
                        panel="f",
                        series=str(r.gamma),
                        x=r.position,
                        value=r.value,
                    )
                )
        pd.DataFrame(rows).to_csv(out / "spatial_seed_scores.csv", index=False)
        builder.CURRENT = current
        builder.SEEDS = seeds
        builder.style()
        builder.figure4(figures, builder.Sources())
        return [
            figures / "placefields_four_regions.pdf",
            figures / "placefields_four_regions.png",
            *out.glob("*.csv"),
        ]
    if stage in ["navigation_spatial", "lesion_spatial"]:
        from four_module_network._support.figure5a_d import main

        spatial.mkdir(parents=True, exist_ok=True)
        main(
            source=checkpoint.parent,
            out_dir=spatial,
            episodes=cfg["navigation_episodes"],
            minimum_updates=minimum,
        )
        return list(spatial.glob("*.npz")) + list(spatial.glob("*methods.json"))
    if stage in ["navigation_readouts", "lesion_readouts"]:
        from four_module_network._support.figure5m_n_multiseed import run_seed

        folder = readouts / f"seed_{seed}"
        run_seed(
            checkpoint.parent,
            folder,
            1,
            allow_hpc_lesion=lesion,
            episodes=cfg["navigation_episodes"],
            minimum_updates=minimum,
        )
        if lesion:
            with np.load(folder / "evaluation/evaluation.npz") as data:
                assert np.count_nonzero(data["HPC"]) == 0, (
                    "HPC lesion must remain silent"
                )
        return [
            folder / "complete.json",
            *folder.glob("*/*.csv"),
            *folder.glob("*/*.json"),
            *folder.glob("*/*.npz"),
        ]
    if stage == "figure5":
        from four_module_network._support import figure5m_n_multiseed as read
        from four_module_network._support import manuscript as builder

        read.aggregate(readouts, seeds)
        current = art / "assembled"
        dest = current / "figure5"
        dest.mkdir(parents=True, exist_ok=True)
        for name in ["summary.csv", "seed_scores.csv"]:
            shutil.copy2(readouts / name, dest / name)
        example = current / "example"
        example.mkdir(exist_ok=True)
        shutil.copytree(spatial, example / "spatial", dirs_exist_ok=True)
        shutil.copytree(
            readouts / f"seed_{seeds[0]}", example / "fits", dirs_exist_ok=True
        )
        builder.CURRENT = current
        builder.EXAMPLE = example
        builder.SEEDS = seeds
        builder.style()
        builder.figure5(figures, builder.Sources())
        return list(figures.glob("figure5*")) + list(dest.glob("*.csv"))
    if stage == "navigation_silencing":
        from four_module_network._support import (
            channel_population_autonomous as intervention,
        )

        intervention.OUT = art / "channel_population_autonomous_10seeds"
        intervention.run(seed, cfg["navigation_episodes"], compare_previous=False)
        return list((intervention.OUT / f"seed_{seed}").glob("*"))
    if stage == "silencing_summary":
        from four_module_network._support import (
            channel_population_autonomous as intervention,
        )

        intervention.OUT = art / "channel_population_autonomous_10seeds"
        intervention.summarize()
        d = pd.read_csv(intervention.OUT / "paired_summary.csv")
        assert len(d) == 196
        # Keep all 196 planned tests in the family, even if a reduced smoke run has unavailable outcomes.
        d["p_fdr_bh"] = stats.false_discovery_control(d.p.fillna(1).to_numpy())
        d.loc[d.n < 2, "p_fdr_bh"] = np.nan
        out = intervention.OUT / "paired_summary_fdr_bh.csv"
        d.to_csv(out, index=False)
        return [out, intervention.OUT / "seed_scores.csv"]
    if stage == "bold_fit":
        from four_module_network._support import bold_normalization_cohort as cohort

        cohort.OUT = bold
        cohort.SEEDS = cfg["bold_seeds"]
        bold.mkdir(exist_ok=True)
        cohort.run_seed(seed)
        return [
            p
            for sub in ["bold", "landmark_surprise", "landmark_context"]
            for p in (bold / sub / f"seed_{seed}").glob("*")
            if p.is_file()
        ]
    if stage == "bold_summary":
        from four_module_network._support import (
            bold_normalization_comparison as compare,
        )

        compare.SEEDS = cfg["bold_seeds"]
        outputs = []
        for kind, folder, name, keys, value in [
            (
                "bold",
                "bold",
                "bold_associations.csv",
                ["proxy", "region", "signal"],
                "incremental_r2",
            ),
            (
                "surprise",
                "landmark_surprise",
                "seed_scores.csv",
                ["condition", "region", "metric"],
                "value",
            ),
            (
                "context",
                "landmark_context",
                "scores.csv",
                ["region", "metric"],
                "value",
            ),
        ]:
            data = compare.read_scores(bold / folder, name)
            summary = compare.summarize(data, keys, value)
            for suffix, frame in [("seed_scores", data), ("summary", summary)]:
                path = bold / f"new_{kind}_{suffix}.csv"
                frame.to_csv(path, index=False)
                outputs.append(path)
        return outputs
    if stage == "bold_permutations":
        from four_module_network._support import bold_permutation as permutation

        permutation.OUT = null
        permutation.PREVIOUS = bold
        null.mkdir(exist_ok=True)
        permutation.run(seed, cfg["permutations"])
        return list((null / f"seed_{seed}").glob("*"))
    if stage == "bold_null_summary":
        from four_module_network._support import bold_permutation_plot as plot

        plot.SEEDS = cfg["bold_seeds"]
        data = pd.concat(
            [pd.read_csv(null / f"seed_{s}/scores.csv") for s in cfg["bold_seeds"]],
            ignore_index=True,
        )
        data.to_csv(null / "seed_scores.csv", index=False)
        plot.summary(data).to_csv(null / "summary.csv", index=False)
        return [null / "seed_scores.csv", null / "summary.csv"]
    if stage == "figure6":
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/build_figure6_autonomous.py"),
                "--data-root",
                str(art),
                "--out",
                str(figures),
            ],
            check=True,
        )
        return list(figures.glob("figure6*"))
    if stage == "bold_appendix":
        from four_module_network._support import bold_module_contrasts as data
        from four_module_network._support import bold_roi_analysis as roi

        data.ART = art
        data.SEEDS = cfg["bold_seeds"]
        roi.SEEDS = cfg["bold_seeds"]
        roi.OUT = art / "paired_bold"
        roi.OUT.mkdir(exist_ok=True)
        arrays, omnibus, contrasts, interaction = roi.analyze(data.collect())
        for name, frame in [
            ("omnibus", omnibus),
            ("contrasts", contrasts),
            ("interaction", interaction),
        ]:
            frame.to_csv(roi.OUT / (name + ".csv"), index=False)
        roi.plots(arrays, omnibus, contrasts, interaction)
        return [
            combine(
                [
                    roi.OUT / "roi_paired.pdf",
                    roi.OUT / "pairwise_activity.pdf",
                    roi.OUT / "pairwise_updating.pdf",
                ],
                figures / "appendix_bold_combined.pdf",
            ),
            *roi.OUT.glob("*.csv"),
        ]
    if stage == "lesion_appendix":
        return lesion_figure(cfg, art, figures)
    if stage == "architecture_appendix":
        outputs = []
        for source in sorted((ROOT / "reproduction/assets").glob("*.tex")):
            subprocess.run(
                [
                    "pdflatex",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "-output-directory=" + str(figures),
                    str(source),
                ],
                check=True,
            )
            outputs.append(figures / (source.stem + ".pdf"))
        return outputs
    raise ValueError("Unknown pipeline stage: " + stage)


def combine(paths, output):
    """Use the manuscript's compact a / b,c appendix layout."""
    import pymupdf

    result = pymupdf.open()
    page = result.new_page(width=600, height=710)
    page.insert_text((3, 13), "a  Paired module readouts", fontsize=12, fontname="hebo")
    with pymupdf.open(paths[0]) as doc:
        page.show_pdf_page(pymupdf.Rect(0, 20, 600, 285), doc, 0)
    for k, (path, label) in enumerate(
        zip(paths[1:], ["b  Activity magnitude", "c  Hidden-state updating"])
    ):
        x0 = k * 304
        page.insert_text((x0 + 3, 300), label, fontsize=12, fontname="hebo")
        with pymupdf.open(path) as doc:
            w, h = doc[0].rect.width / 3, doc[0].rect.height / 2
            for i in range(6):
                clip = pymupdf.Rect(
                    (i % 3) * w, (i // 3) * h, (i % 3 + 1) * w, (i // 3 + 1) * h
                )
                x, y = x0 + (i % 2) * 148, 307 + (i // 2) * 134
                page.show_pdf_page(
                    pymupdf.Rect(x, y, x + 148, y + 134), doc, 0, clip=clip
                )
    result.save(output)
    result.close()
    return output


def lesion_figure(cfg, art, figures):
    import matplotlib.pyplot as plt
    from four_module_network._support._manuscript import seed_interval, REGIONS, COLORS

    seeds = cfg["navigation_seeds"]
    updates = cfg["navigation_updates"]
    fig = plt.figure(figsize=(12, 7))
    grid = fig.add_gridspec(2, 12, hspace=0.85, wspace=1.1)
    ax = fig.add_subplot(grid[0, :4])
    for folder, label, color in [
        ("training", "Intact", "#333333"),
        ("lesion_training", "HPC silenced", "#8555a5"),
    ]:
        histories = [
            pd.read_csv(
                art / f"{folder}/seed_{s}/update_{updates}/bg_motor_training.csv"
            )
            for s in seeds
        ]
        vals = [
            d.mean_episode_return.rolling(15, center=True, min_periods=1)
            .mean()
            .to_numpy()
            for d in histories
        ]
        mean, lo, hi = seed_interval(vals)
        x = histories[0]["update"]
        ax.plot(x, mean, label=label, color=color)
        ax.fill_between(x, lo, hi, color=color, alpha=0.18)
    ax.set(
        title="a   Training return", xlabel="Training update", ylabel="Return / session"
    )
    ax.legend(frameon=False)
    decax = fig.add_subplot(grid[0, 4:9])
    rewardax = fig.add_subplot(grid[0, 9:])
    variables = [
        "Position",
        "Wheel velocity",
        "Wheel distance",
        "Reward proximity",
        "Landmark A",
        "Landmark B",
    ]
    for j, (region, color) in enumerate(zip(REGIONS, COLORS)):
        vals = []
        rewards = []
        for s in seeds:
            folder = art / f"lesion_readouts/seed_{s}"
            data = pd.read_csv(folder / "decoding/summary.csv")
            vals.append(
                data[data.region == region]
                .set_index("variable")
                .loc[variables]
                .skill.to_numpy()
            )
            data = pd.read_csv(folder / "reward/summary.csv")
            rewards.append(data[data.region == region].score.iloc[0])
        mean, lo, hi = seed_interval(vals)
        decax.errorbar(
            np.arange(6) + (j - 1.5) * 0.04,
            mean,
            yerr=[mean - lo, hi - mean],
            fmt="o-",
            color=color,
            label=region,
            markersize=3,
        )
        mean, lo, hi = seed_interval(rewards)
        rewardax.errorbar(
            j, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", color=color
        )
        rewardax.scatter(
            j + np.linspace(-0.1, 0.1, len(seeds)), rewards, color=color, s=9, alpha=0.4
        )
    decax.set(title="d   Population decoding", ylabel="Held-out decoding skill")
    decax.set_xticks(range(6), variables, rotation=50, ha="right")
    decax.legend(ncol=2, fontsize=8, frameon=False)
    rewardax.set(title="e   Reward outcome", ylabel="ROC AUC")
    rewardax.set_xticks(range(4), REGIONS, rotation=45, ha="right")
    rewardax.axhline(0.5, ls=":", color="gray")
    with np.load(
        art / "lesion_spatial/figure5abcd_hpc_module_only_plot_data.npz"
    ) as data:
        for j, (region, color) in enumerate(zip(REGIONS, COLORS)):
            ax = fig.add_subplot(grid[1, 3 * j : 3 * j + 3])
            matrix = (
                data[region + "_display_percent"]
                if region != "HPC"
                else np.empty((0, 40))
            )
            if region == "HPC":
                ax.set_xlim(0, 100)
                ax.set_ylim(0, 72)
                ax.text(
                    0.5,
                    0.5,
                    "HPC silenced\nAll 72 units silent",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color=color,
                )
            elif len(matrix):
                ax.imshow(
                    matrix,
                    origin="lower",
                    aspect="auto",
                    extent=(0, 100, 0, len(matrix)),
                    cmap="Greys",
                    vmin=70,
                    vmax=100,
                )
            else:
                ax.text(
                    0.5, 0.5, "No reliable units", ha="center", transform=ax.transAxes
                )
            ax.set(title=region, xlabel="Position (cm)")
            ax.set_ylabel("Ordered units" if j == 0 else "")
    fig.text(
        0.07,
        0.47,
        "b   Spatial tuning after training with HPC silenced",
        weight="bold",
        fontsize=11,
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.94, bottom=0.09)
    outputs = []
    for ext in ["pdf", "png"]:
        path = figures / ("appendix_pretraining_hpc_lesion." + ext)
        fig.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(fig)
    return outputs
