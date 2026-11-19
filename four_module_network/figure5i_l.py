"""Render Figure 5i-l from a seed's saved encoding fits (no refitting)."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(source, out):
    out.mkdir(parents=True, exist_ok=True)
    methods = json.loads((source / "methods.json").read_text())
    names = methods["features"]
    unavailable = []
    if (source / "gated_predictors.npz").exists():
        with np.load(source / "gated_predictors.npz") as g:
            if "reward_outcome" in g and np.ptp(g["reward_outcome"]) == 0:
                unavailable = [len(names) - 1]
    with np.load(source / "model_results.npz") as z:
        alpha, magnitude, keep, regions = [
            z[k] for k in ("alpha", "magnitude", "keep", "regions")
        ]
    vmax = max(np.max(np.abs(alpha[keep])) if keep.any() else 1, 1e-6)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    fig, axes = plt.subplots(1, 4, figsize=(16, 400 / 72))
    fig.subplots_adjust(left=0.065, right=0.91, bottom=0.20, top=0.88, wspace=0.50)
    rows = {}
    for ax, region, letter in zip(axes, ["VIS", "HPC", "BG", "MOTOR"], "ijkl"):
        ix = np.flatnonzero((regions == region) & keep)
        order = np.lexsort((alpha[ix].sum(1), np.argmax(magnitude[ix], axis=1)))
        ordered = ix[order]
        data = alpha[ordered] if len(ix) else np.full((1, len(names)), np.nan)
        assert np.isfinite(data).all() or not len(ix)
        rows[region] = ordered.tolist()
        im = ax.imshow(
            data,
            aspect="auto",
            cmap="bwr",
            vmin=-vmax,
            vmax=vmax,
            interpolation="nearest",
        )
        for column in unavailable:
            ax.axvspan(column - 0.5, column + 0.5, color="#dddddd")
            ax.text(
                column,
                0.5,
                "N/A",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                rotation=90,
                fontsize=8,
            )
        ax.set_title(
            f"{region}: {len(ix)}/{sum(regions == region)} selected", fontsize=11
        )
        ax.set_xticks(range(len(names)), names, rotation=55, ha="right", fontsize=9)
        ax.set_ylabel("Unit (ordered row)" if letter == "i" else "")
        ax.text(
            -0.18, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=24
        )
    fig.colorbar(
        im,
        cax=fig.add_axes([0.93, 0.20, 0.013, 0.68]),
        label="Signed encoding coefficient: Σ β(t)",
    )
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure5i_l.{ext}", dpi=200)
    plt.close(fig)
    (out / "methods.json").write_text(
        json.dumps(
            dict(
                seed=methods["seed"],
                source=str(source.resolve()),
                checkpoint_sha256=methods["checkpoint_sha256"],
                fits_sha256=hashlib.sha256(
                    (source / "model_results.npz").read_bytes()
                ).hexdigest(),
                row_indices=rows,
                selection="Saved keep: held-out delta R2 >= .015",
                ordering="Dominant summed absolute coefficient, then total signed coefficient",
                color_limit=float(vmax),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    main(args.source, args.out)
