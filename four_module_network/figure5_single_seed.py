"""Recreate Figure 5 from one trained checkpoint; preserve experimental e-h."""

import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf as fitz
from . import figure5a_d, figure5i_l
from .figure5m_n_multiseed import run_seed
from . import _encoding as enc, _decoding as dec
from ._paths import ROOT


def draw_mn(fits, out, cfg):
    names = json.loads((fits / "encoding/methods.json").read_text())["features"]
    continuous = [n for n in dec.NAMES if n != "Reward received (BG)"]
    d = pd.read_csv(fits / "decoding/summary.csv")
    r = pd.read_csv(fits / "reward/summary.csv").set_index("region")
    rows = []
    fig = plt.figure(figsize=(16, 5.6), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[2.1, 1.8, 0.8])
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    with np.load(fits / "encoding/model_results.npz") as z:
        for j, (region, color, marker) in enumerate(
            zip(dec.REGIONS, enc.COLORS, ["o", "s", "^", "D"])
        ):
            valid = (z["regions"] == region) & z["keep"]
            values = (
                np.median(z["magnitude"][valid], axis=0)
                if valid.any()
                else np.full(len(names), np.nan)
            )
            if not np.isfinite(r["score"]).any():
                values[-1] = np.nan
            axes[0].bar(
                np.arange(len(names)) + (j - 1.5) * 0.18,
                values,
                width=0.18,
                color=color,
                label=region,
            )
            skill = d[d.region == region].set_index("variable").loc[continuous, "skill"]
            axes[1].plot(
                np.arange(len(continuous)),
                skill,
                marker=marker,
                ls="--",
                color=color,
                markersize=4,
                label=region,
            )
            auc = r.loc[region, "score"]
            axes[2].plot(j, auc, marker=marker, color=color)
            rows.extend(
                dict(
                    region=region, variable=n, metric="encoding_median", value=float(v)
                )
                for n, v in zip(names, values)
            )
            rows.extend(
                dict(region=region, variable=n, metric="decoding_skill", value=float(v))
                for n, v in skill.items()
            )
            rows.append(
                dict(
                    region=region,
                    variable="Reward outcome",
                    metric="auc",
                    value=float(auc),
                )
            )
    axes[0].set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=9)
    axes[0].set_ylabel("Median Σ |β(t)|")
    axes[0].set_title("m   Encoding modulation strength", loc="left", weight="bold")
    axes[0].legend(frameon=False, ncol=4, fontsize=9)
    if not np.isfinite(r["score"]).any():
        axes[0].text(
            len(names) - 1,
            0.04,
            "N/A",
            transform=axes[0].get_xaxis_transform(),
            ha="center",
            fontsize=8,
        )
    axes[1].set_xticks(
        range(len(continuous)), continuous, rotation=40, ha="right", fontsize=9
    )
    axes[1].set_ylabel("Held-out decoding skill (null = 0)")
    axes[1].set_ylim(0, 1)
    axes[1].set_yticks(np.linspace(0, 1, 6))
    axes[1].set_title("n   Population decoding", loc="left", weight="bold")
    axes[1].legend(frameon=False, ncol=2, fontsize=8, loc="lower left")
    axes[2].set_xticks(range(4), dec.REGIONS, rotation=40, ha="right", fontsize=9)
    axes[2].set_ylabel("ROC AUC")
    axes[2].axhline(0.5, ls=":", color="gray", lw=1)
    axes[2].set_ylim(0.45, 1.02)
    axes[2].set_title("Reward outcome\nPost-delivery 0–20 steps", fontsize=10)
    if not np.isfinite(r["score"]).any():
        axes[2].text(
            0.5,
            0.5,
            "Unavailable\nOnly one outcome class",
            transform=axes[2].transAxes,
            ha="center",
            va="center",
            fontsize=10,
        )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    link_label = (
        "disconnected"
        if cfg.get("disconnect_hpc_motor", False)
        else "both links intact"
    )
    fig.suptitle(
        f"Seed {cfg['seed']} • HPC ↔ MOTOR {link_label} • sensory delay {cfg.get('sensory_delay', 0)} steps\nSingle trained seed; 300 evaluation sessions; no across-seed error bars",
        fontsize=12,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"figure5m_n.{ext}", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "panel_m_n_scores.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = torch.load(
        args.source / "checkpoint.pt", map_location="cpu", weights_only=False
    )["config"]
    assert cfg.get("sensory_delay", 0) >= 0
    fits = out / "fits"
    run_seed(args.source, fits, args.threads)
    figure5a_d.main(args.source, out / "spatial")
    figure5i_l.main(fits / "encoding", out / "encoding_panels")
    draw_mn(fits, out, cfg)
    ref = out / "experimental_source.pdf"
    if not ref.exists():
        shutil.copy2(
            ROOT / "paper/brain-wide representations/figures/figure5_combined.pdf", ref
        )
    old = fitz.open(ref)
    a = fitz.open(out / "spatial/figure5abcd_hpc_module_only.pdf")
    # Remove the standalone title before assembling manuscript-style panels.
    for block in a[0].get_text("blocks"):
        if "Seed " in block[4] or "Joint training" in block[4]:
            rect = fitz.Rect(block[:4])
            rect.y1 = min(rect.y1, 14)
            a[0].add_redact_annot(rect, fill=(1, 1, 1))
    a[0].apply_redactions(images=0, graphics=0)
    i = fitz.open(out / "encoding_panels/figure5i_l.pdf")
    mn = fitz.open(out / "figure5m_n.pdf")
    result = fitz.open()
    page = result.new_page(width=1152, height=1411.2)
    page.show_pdf_page(fitz.Rect(0, 0, 1152, 284.16), a, 0)
    rectangle = fitz.Rect(0, 284.16, 1152, 600)
    page.show_pdf_page(rectangle, old, 0, clip=rectangle)
    page.show_pdf_page(fitz.Rect(0, 600, 1152, 1000), i, 0)
    page.show_pdf_page(fitz.Rect(0, 1008, 1152, 1411.2), mn, 0)
    result.save(out / "figure5_combined.pdf", garbage=4, deflate=True)
    page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).save(out / "figure5_combined.png")
    link_description = (
        "both HPC-to-MOTOR and MOTOR-to-HPC messages set to zero throughout training and evaluation"
        if cfg.get("disconnect_hpc_motor", False)
        else "both HPC-to-MOTOR and MOTOR-to-HPC links intact throughout training and evaluation"
    )
    (out / "caption.txt").write_text(
        f"""Figure 5. Four-module system with delayed sensory observations. Model panels use seed {cfg["seed"]}, {cfg["updates"]} training updates, no fixed sensory input to HPC, {cfg.get("sensory_delay", 0)}-step environment-to-VIS sensory delay, checkpoint-defined VIS/HPC/BG communication delays, unmasked BG targets, and {link_description}. Other connections remain intact. a–d: reliable spatial tuning from 300 sessions extended to 720 steps; fitting complete laps determine selection (r > .15) and row order, separate display laps supply min–max normalized responses, displayed at 70–100%. e–h: unchanged experimental panels reproduced in the existing manuscript (van Beest et al., 2026); these are not new model runs. i–l: signed encoding coefficients for units with held-out delta R2 >= .015. m: median summed absolute encoding coefficients across selected units. n: population decoding skill and delivered-versus-omitted reward ROC AUC in the 0–20-step window after physical delivery (chance .5). Encoding/decoding use 300 sessions of 180 steps with whole-session-held-out validation and training-only preprocessing. Reward-event labels follow physical delivery, preceding sensory receipt by {cfg.get("sensory_delay", 0)} steps. All model panels are from this single seed; no across-seed uncertainty is claimed.\n"""
    )
    print("Saved", out / "figure5_combined.png", flush=True)


if __name__ == "__main__":
    main()
