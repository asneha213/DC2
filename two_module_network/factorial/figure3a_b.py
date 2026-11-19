"""Recompute Figure 3a,b for matched controls and raw delayed state (no inverse).

Reuse verified original predictive/raw samples and analyses; collect the same
1,536 episodes and anchors for each new trained checkpoint. Reuse the original
nested ridge and 19,999-permutation selectivity algorithms without modification.
Run with ``python -m two_module_network.factorial.figure3a_b --workers 4``.
Completed decoding and individual selectivity jobs are resumable.
"""

import argparse
import shutil
from pathlib import Path
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from .. import _analysis
from .._paths import ROOT, DECODING, SELECTIVITY
from .._evaluation import digest, rollout_matched as rollout
from .figure2c_e import restore, replay

NEW = ("prediction_no_ec", "reconstruction_ec", "reconstruction_no_ec")
CONDITIONS = ("prediction",) + NEW + ("raw",)
OUT = ROOT / "artifacts/two_module_factorial/figure3a_b"
TRAINING = ROOT / "artifacts/two_module_factorial/training"


def checkpoint(condition, seed):
    return (
        TRAINING
        / condition
        / f"seed_{seed}"
        / "checkpoints"
        / f"{condition}_seed_{seed}_best.pt"
    )


def run(workers):
    import numpy as np
    import json

    torch.set_num_threads(1)
    dec, sel = OUT / "decoding", OUT / "selectivity"
    dec.mkdir(parents=True, exist_ok=True)
    sel.mkdir(parents=True, exist_ok=True)
    # Byte-preserve the original two reference cohorts and their provenance.
    for condition in ("prediction", "raw"):
        for seed in range(1, 11):
            for src, dst in [(DECODING, dec), (SELECTIVITY, sel)]:
                folder = f"{condition}_seed_{seed}"
                if not (dst / folder).exists():
                    shutil.copytree(src / folder, dst / folder)
    # Confirm the generalized sampler respects EC masking and exactly matches
    # the independently used tracking evaluator before collecting activity.
    for condition in NEW:
        a, b, c, path = restore(condition, 1, TRAINING)
        _, metrics = rollout(a, b, c, 91000001, 8)
        env = replay(a, b, c, condition, 91000001, 8)
        np.testing.assert_allclose(
            metrics["true_mae"],
            np.abs(env.x[:, 1:] - env.target[:, 1:]).mean(),
            atol=1e-12,
            rtol=0,
        )
    with threadpool_limits(limits=1):
        if not (dec / "new_decoding_complete.json").exists():
            _analysis.decoding(dec, regimes=NEW, resolver=checkpoint, sampler=rollout)
            # Add original reference scores, excluding the legacy 2D reconstruction.
            for filename, col in [
                ("decoding_by_seed.csv", "regime"),
                ("tracking_by_seed.csv", "regime"),
                ("current_delayed_correlations.csv", "regime"),
                ("training_curves.csv", "regime"),
            ]:
                original = pd.read_csv(DECODING / filename)
                combined = pd.concat(
                    [
                        original[original[col].isin(["prediction", "raw"])],
                        pd.read_csv(dec / filename),
                    ],
                    ignore_index=True,
                )
                combined.to_csv(dec / filename, index=False)
            _analysis.summarize_decoding(pd.read_csv(dec / "decoding_by_seed.csv"), dec)
            (dec / "new_decoding_complete.json").write_text(
                json.dumps(
                    {
                        "conditions": CONDITIONS,
                        "episodes_per_model": 1536,
                        "inverse_included": False,
                    },
                    indent=2,
                )
            )
        # Preserve the reference bootstrap intervals as well as their raw scores.
        # Group-order changes must not change their Monte Carlo resampling.
        current = pd.read_csv(dec / "summary.csv")
        original = pd.read_csv(DECODING / "summary.csv")
        pd.concat(
            [
                original[original.regime.isin(["prediction", "raw"])],
                current[current.regime.isin(NEW)],
            ],
            ignore_index=True,
        ).to_csv(dec / "summary.csv", index=False)
        jobs = [
            (c, s, 19999, dec, sel)
            for c in NEW
            for s in range(1, 11)
            if not (sel / f"{c}_seed_{s}" / "methods.json").exists()
        ]
        if workers == 1:
            for job in jobs:
                _analysis._selectivity_job(job)
        else:
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing

            with ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                list(pool.map(_analysis._selectivity_job, jobs))
        _analysis.summarize_selectivity(sel, conditions=CONDITIONS)
    print("Matched representation analyses complete.", flush=True)


def render():
    """Render new a–b and append the original vector c–f panels unchanged."""
    import pymupdf
    import json
    from .._plotting import representations

    representations(OUT / "selectivity", OUT / "decoding", OUT, matched=True)
    top = pymupdf.open(OUT / "figure3a_b_matched_controls.pdf")
    source = ROOT / "results_figure3_new_task_probes/new_task_cdef.pdf"
    bottom = pymupdf.open(source)
    width = top[0].rect.width
    topheight = top[0].rect.height
    bottomheight = bottom[0].rect.height * width / bottom[0].rect.width
    document = pymupdf.open()
    page = document.new_page(width=width, height=topheight + bottomheight)
    page.show_pdf_page(pymupdf.Rect(0, 0, width, topheight), top, 0)
    page.show_pdf_page(
        pymupdf.Rect(0, topheight, width, topheight + bottomheight), bottom, 0
    )
    document.save(OUT / "figure3_representations.pdf")
    page.get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25)).save(
        OUT / "figure3_representations.png"
    )
    (OUT / "figure3_provenance.json").write_text(
        json.dumps(
            {
                "conditions": CONDITIONS,
                "inverse_included": False,
                "a": str(OUT / "selectivity/summary.csv"),
                "b": str(OUT / "decoding/decoding_by_seed.csv"),
                "c_f": str(source),
                "c_f_sha256": digest(source),
                "neural_seeds_per_condition": 10,
                "episodes_per_model": 1536,
                "selectivity_permutations": 19999,
                "reference_cohorts": "Original predictive and raw analyses reused without changes.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.workers)
    render()
