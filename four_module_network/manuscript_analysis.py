"""Recompute manuscript summaries in a separate output directory.

Stages are explicit because encoding/BOLD refits are substantially more expensive
than figure rendering. Checkpoints and historic result tables are never edited.
"""

import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from scipy import stats
from threadpoolctl import threadpool_limits
from ._manuscript import ROOT, ART, CURRENT, SEEDS
from ._common import fdr
from .position_communication import holm

CHECKPOINTS = (
    ROOT / "artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600"
)


def behavior(out):
    """Reproduce Figure 6a's Welch/Holm and paired statistics from seed scores."""
    paths = {
        "intact": CURRENT / "intact_behavior_seed_scores.csv",
        "lesion": ART
        / "hpc_lesioned_delay1_sensory3_updates1600_10seeds/behavior_seed_scores.csv",
    }
    a, b = [
        pd.read_csv(paths[k]).set_index("seed").loc[SEEDS] for k in ["intact", "lesion"]
    ]
    rows = []
    for metric in ["task_return", "completion", "crossing_speed", "slowing"]:
        x, y = a[metric], b[metric]
        welch = stats.ttest_ind(y, x, equal_var=False)
        ci = welch.confidence_interval()
        delta = y - x
        lo, hi = stats.t.interval(0.95, 9, loc=delta.mean(), scale=delta.sem())
        rows.append(
            dict(
                metric=metric,
                intact_mean=x.mean(),
                intact_sem=x.sem(),
                lesion_mean=y.mean(),
                lesion_sem=y.sem(),
                lesion_minus_intact=delta.mean(),
                welch_p=welch.pvalue,
                welch_ci_low=ci.low,
                welch_ci_high=ci.high,
                paired_p=stats.ttest_rel(y, x).pvalue,
                paired_ci_low=lo,
                paired_ci_high=hi,
            )
        )
    summary = pd.DataFrame(rows)
    for test in ["welch", "paired"]:
        summary[test + "_p_holm4"] = holm(summary[test + "_p"])
    summary.to_csv(out / "summary.csv", index=False)
    pd.concat(
        [a.assign(condition="intact"), b.assign(condition="lesion")]
    ).reset_index().to_csv(out / "seed_scores.csv", index=False)


def bold(out, cached_only):
    """Reproduce 30-seed BOLD fits/aggregation and the original 32-test BH family."""
    from . import _figure6_analysis as analysis

    frames = []
    records = []
    configuration = None
    for seed in range(18, 48):
        checkpoint = CHECKPOINTS / f"seed_{seed}/update_1600/checkpoint.pt"
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = {k: v for k, v in ck["config"].items() if k not in ["seed", "out_dir"]}
        if configuration is None:
            configuration = cfg
        assert cfg == configuration and ck["completed_updates"] == 1600
        destination = (
            ART / f"delay1_sensory3_updates1600_30seeds/bold/seed_{seed}"
            if cached_only
            else out / f"seed_{seed}"
        )
        if not cached_only and not (destination / "methods.json").exists():
            analysis.SOURCE = checkpoint.parent
            analysis.OUT = destination
            with threadpool_limits(limits=1):
                analysis.main()
        metadata = json.loads((destination / "methods.json").read_text())
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        assert metadata["checkpoint_sha256"] == digest
        assert metadata["splits"] == [
            ["train", 512, 910021],
            ["validation", 192, 920021],
            ["test", 1024, 930021],
        ]
        d = pd.read_csv(destination / "bold_associations.csv")
        assert len(d) == 32 and np.isfinite(d.incremental_r2).all()
        frames.append(d.assign(seed=seed))
        records.append(
            dict(
                seed=seed,
                checkpoint=str(checkpoint),
                sha256=digest,
                analysis=str(destination),
            )
        )
    scores = pd.concat(frames, ignore_index=True)
    scores.to_csv(out / "bold_seed_scores.csv", index=False)
    draws = np.random.default_rng(4618).integers(30, size=(10000, 30))
    rows = []
    for key, g in scores.groupby(["proxy", "region", "signal"], sort=False):
        values = (
            g.set_index("seed").loc[list(range(18, 48)), "incremental_r2"].to_numpy()
        )
        lo, hi = np.quantile(values[draws].mean(1), [0.025, 0.975])
        rows.append(
            dict(
                zip(["proxy", "region", "signal"], key),
                incremental_r2=values.mean(),
                ci_low=lo,
                ci_high=hi,
                p=stats.ttest_1samp(values, 0).pvalue,
                n_seeds=30,
            )
        )
    summary = pd.DataFrame(rows)
    summary["q"] = fdr(summary.p)
    summary["p_adjusted"] = summary.q
    summary["correction"] = "Benjamini-Hochberg FDR (32 tests)"
    summary.to_csv(out / "bold_associations.csv", index=False)
    (out / "sources.json").write_text(json.dumps(records, indent=2))


def figure5(out):
    """Fit the current ten-seed cohort and the seed-18 example in fresh folders."""
    from .figure5m_n_multiseed import run_seed, aggregate
    from .figure5a_d import main as spatial

    for seed in SEEDS:
        run_seed(CHECKPOINTS / f"seed_{seed}/update_1600", out / f"seed_{seed}", 1)
    aggregate(out, SEEDS)
    spatial(CHECKPOINTS / "seed_18/update_1600", out / "spatial_seed18")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["behavior", "bold", "figure5"])
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--cached-only",
        action="store_true",
        help="BOLD only: reaggregate existing verified fits, without refitting",
    )
    args = parser.parse_args()
    out = args.out or ART / "manuscript_analysis" / args.stage
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "bold":
        bold(out, args.cached_only)
    else:
        globals()[args.stage](out)
    print(out)


if __name__ == "__main__":
    main()
