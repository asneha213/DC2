"""Figure 5i–n: gated encoding, modulation strength, and population decoding."""

# Public encoding/decoding coordinator. Default: redraw existing fits. With
# --recompute: record sessions -> fit decoders and reward classifier -> fit gated
# encoding -> draw -> crop and relabel the six manuscript panels.
# The full diagnostic plot is retained alongside the final Figure 5i–n crop.
# Run: python -m four_module_network.figure5i_n --help

import json
import numpy as np
import pandas as pd
import torch
import pymupdf as fitz
from matplotlib.font_manager import findfont, FontProperties
from threadpoolctl import threadpool_limits
from ._paths import arguments
from . import _evaluation, _decoding, _reward, _encoding


# Extract the existing diagnostic panels and change c–h labels to i–n.
# Coordinates are PDF points in the fixed legacy layout, not data coordinates.
def crop_panels(source, output):
    doc = fitz.open(source)
    page = doc[0]
    labels = dict(zip("cdefgh", "ijklmn"))
    words = [w for w in page.get_text("words") if w[4] in labels and w[1] > 280]
    assert len(words) == 6
    for w in words:
        page.add_redact_annot(fitz.Rect(w[:4]), fill=(1, 1, 1))
    page.apply_redactions(images=0, graphics=0)
    font = findfont(FontProperties(family="DejaVu Sans", weight="bold"))
    for w in words:
        page.insert_text(
            (w[0], w[1] + 20),
            labels[w[4]],
            fontsize=24,
            fontname="PanelBold",
            fontfile=font,
        )
    result = fitz.open()
    p = result.new_page(width=1152, height=656)
    p.show_pdf_page(p.rect, doc, 0, clip=fitz.Rect(0, 280, 1152, 936))
    result.save(output / "figure5i_n.pdf")
    p.get_pixmap(matrix=fitz.Matrix(2, 2)).save(output / "figure5i_n.png")
    result.close()
    doc.close()


# Select saved fits or recompute them, then render the same panel data.
def main(results, out, recompute=False):
    cache = results / "figure5_evaluation"
    analysis = results / "figure5_gated_reward_outcome_analysis"
    if recompute:
        cache = out / "evaluation"
        analysis = out / "analysis"
        cache.mkdir(parents=True, exist_ok=True)
        analysis.mkdir(parents=True, exist_ok=True)
        _evaluation.SOURCE = results
        _evaluation.OUT = cache
        torch.set_default_dtype(torch.float32)
        _evaluation.main()
        _decoding.SOURCE = cache
        _decoding.OUT = cache / "population_decoding"
        _reward.SOURCE = cache
        _reward.OUT = cache / "environment_reward_window"
        with threadpool_limits(limits=2):
            _decoding.run()
            _reward.run()
            _encoding.SRC = results
            _encoding.CACHE = cache
            _encoding.OUT = analysis
            previous = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float64)
                _encoding.run(plot=False, gated_outcome=True)
            finally:
                torch.set_default_dtype(previous)
    _encoding.CACHE = cache
    _encoding.FIG = out
    _encoding.NAMES = json.loads((analysis / "methods.json").read_text())["features"]
    summary = pd.read_csv(analysis / "region_summary.csv", index_col=0)
    with np.load(analysis / "model_results.npz") as z:
        _encoding.draw(
            summary,
            *[
                z[k]
                for k in [
                    "alpha",
                    "magnitude",
                    "keep",
                    "full_r2",
                    "baseline_r2",
                    "delta_r2",
                    "shuffled_delta_r2",
                    "regions",
                ]
            ],
        )
    crop_panels(out / "timevarying_linear_selectivity_repeated_laps.pdf", out)


if __name__ == "__main__":
    args = arguments(__doc__, "figure5i_n", recompute=True)
    main(args.results, args.out, args.recompute)
