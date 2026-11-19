"""Plot saved ablation-run spatial tuning; no training or decoder refitting."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ._paths import ARTIFACTS, ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        default=ROOT
        / "artifacts/hpc_learned_only_delay2/seed_18/retrained/seed_18/learned_only",
    )
    p.add_argument(
        "--out", type=Path, default=ARTIFACTS / "ablation_placefields/seed_18"
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(
        args.source / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    cfg = checkpoint["config"]
    bg_rule = cfg.get("bg_target_rule", "legacy_unmasked_v3")
    bg_label = (
        "Unmasked BG targets"
        if bg_rule == "legacy_unmasked_v3"
        else "Masked BG targets"
    )
    condition = checkpoint.get("training_signature", {}).get(
        "hpc_input_ablation", "unspecified"
    )
    input_label = {
        "learned_only": "no fixed sensory input to HPC",
        "fixed_only": "fixed VIS input only to HPC",
        "intact": "intact HPC inputs",
    }.get(condition, condition)
    ratios = {
        cfg[k] / base
        for k, base in {
            "D_vh": 4,
            "D_hv": 4,
            "D_vb": 3,
            "D_vm": 3,
            "D_hm": 3,
            "D_hb": 3,
            "D_bm": 2,
        }.items()
    }
    delay_label = (
        f"{next(iter(ratios)):g}× communication delays"
        if len(ratios) == 1
        else "custom communication delays"
    )
    curves = np.load(args.source / "tuning_curves.npz")
    units = pd.read_csv(args.source / "unit_tuning.csv")
    with np.load(args.source / "evaluation.npz") as ev:
        n_sessions = len(ev["pos"])
    records = []
    arrays = {}
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    for subset, flag in [("localized", "localized_reliable"), ("reliable", "reliable")]:
        fig, axes = plt.subplots(1, 4, figsize=(12, 4.6), layout="constrained")
        for ax, region in zip(axes, ["VIS", "HPC", "BG", "MOTOR"]):
            table = units[units.region == region].set_index("unit")
            fit, test = curves[region + "_fit"], curves[region + "_test"]
            ids = table.index[table[flag].astype(bool)].to_numpy(int)
            ids = ids[np.argsort(fit[ids].argmax(1), kind="stable")]
            ax.set_title(f"{region}\n{len(ids)}/{len(table)} units")
            ax.set_xlabel("Position (cm)")
            ax.set_ylabel("Unit (sorted on fitting sessions)")
            if len(ids):
                lower = fit[ids].min(1, keepdims=True)
                scale = np.maximum(fit[ids].max(1, keepdims=True) - lower, 1e-8)
                activity = (test[ids] - lower) / scale
                ax.imshow(
                    activity,
                    origin="lower",
                    aspect="auto",
                    extent=[0, cfg["corridor_len"], 0, len(ids)],
                    cmap="viridis",
                    vmin=0,
                    vmax=1,
                    interpolation="nearest",
                )
                arrays[subset + "_" + region] = activity
                arrays[subset + "_" + region + "_unit_ids"] = ids
                records.extend(
                    dict(
                        subset=subset,
                        region=region,
                        row=i,
                        unit=int(unit),
                        fit_preferred_position=float(
                            curves["centers"][fit[unit].argmax()]
                        ),
                    )
                    for i, unit in enumerate(ids)
                )
            else:
                ax.text(
                    0.5, 0.5, "No qualifying units", transform=ax.transAxes, ha="center"
                )
            ax.axvline(cfg["reward_pos"], color="white", linestyle="--", lw=1)
            ax.set_xticks([0, 25, 50, 75, 100])
        colorbar = fig.colorbar(
            plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="viridis"),
            ax=axes,
            shrink=0.8,
            pad=0.02,
        )
        colorbar.set_label("Held-out activity (fitting min–max scale)")
        fig.suptitle(
            f"Seed {cfg['seed']} • {input_label} • {delay_label}\n"
            f"Sensory delay {cfg.get('sensory_delay', 0)} steps • {bg_label}\n"
            f"{'Localized, reliable' if subset == 'localized' else 'All reliable'} spatial tuning • {n_sessions // 2} fitting / {n_sessions - n_sessions // 2} held-out sessions",
            fontsize=12,
        )
        for ext in ["png", "pdf"]:
            fig.savefig(args.out / f"placefields_{subset}.{ext}", dpi=200)
        plt.close(fig)
    pd.DataFrame(records).to_csv(args.out / "plotted_units.csv", index=False)
    np.savez_compressed(args.out / "plot_data.npz", **arrays)
    meta = dict(
        source=str(args.source.resolve()),
        checkpoint_sha256=hashlib.sha256(
            (args.source / "checkpoint.pt").read_bytes()
        ).hexdigest(),
        seed=cfg["seed"],
        sessions=n_sessions,
        horizon=cfg["horizon"],
        bg_target_rule=bg_rule,
        sensory_delay=cfg.get("sensory_delay", 0),
        selection="Reliability and localized-field criteria use fitting sessions only; rows ordered by fitting peak. Display uses independent sessions.",
        normalization="Each unit normalized by its fitting-curve minimum and range; plotted colors clipped to [0,1], arrays retain excursions.",
        note="180-step session split, not the extended complete-lap Figure 5 analysis. Dashed line: 75 cm reward site.",
    )
    (args.out / "methods.json").write_text(json.dumps(meta, indent=2))
    print(units.groupby("region")[["reliable", "localized_reliable"]].sum())
    print(args.out.resolve())


if __name__ == "__main__":
    main()
