"""Figure 5a–d: held-out spatial tuning in the four-module manuscript model.

Selection, lap splits and normalization follow template.tex. The experimental
paper's exact normalization and reliability conventions remain unverified.
"""

# Public entry point that reevaluates a frozen checkpoint and plots spatial
# tuning. First reproduce the 180-step behavior summaries, then extend sessions
# to 720 steps for complete-lap fitting/display splits. No weights are updated.
# source contains checkpoint.pt; out receives plots, row order, arrays and methods.
# Run: python -m four_module_network._support.figure5a_d --help

from four_module_network._paths import RESULTS
from four_module_network._paths import ARTIFACTS
from four_module_network._paths import arguments
from pathlib import Path
from dataclasses import fields, replace
import json, hashlib
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from four_module_network import dc2 as m


def lap_splits(ev, cfg):
    """Alternate complete corridor traversals within each continuous session.

    A traversal is complete once its blank segment has been observed. Recurrent
    states are never reset at lap boundaries. Reliability uses only fitting laps,
    split by session, so displayed laps cannot affect selection or ordering.
    """
    pos, laps = ev["pos"], ev["lap_count"]
    complete = np.zeros(pos.shape, dtype=bool)
    counts = dict(fitting=0, display=0, incomplete=0)
    for session in range(len(pos)):
        for lap in np.unique(laps[session]):
            mask = laps[session] == lap
            if np.any(pos[session, mask] >= cfg.corridor_len):
                complete[session, mask] = True
                counts["fitting" if lap % 2 == 0 else "display"] += 1
            else:
                counts["incomplete"] += 1
    fit = complete & (laps % 2 == 0) & (pos < cfg.corridor_len)
    display = complete & (laps % 2 == 1) & (pos < cfg.corridor_len)
    first = np.arange(len(pos))[:, None] % 2 == 0
    masks = (fit, display, fit & first, fit & ~first)
    if not all(mask.any() for mask in masks):
        raise ValueError(
            "Insufficient complete laps for display and fitting-only reliability"
        )
    assert not np.any(fit & display)
    return masks, counts


def sample_tuning(H, pos, mask, cfg):
    # Reuse the model's occupancy-weighted bin means on selected lap samples.
    return m.tuning(H[mask][None], pos[mask][None], np.array([True]), cfg)


# Load weights from source; write all derived files to out_dir.
# Fitting laps determine selection/order; different laps supply displayed values.
def main(source=RESULTS, out_dir=ARTIFACTS / "figure5a_d", episodes=None, minimum_updates=1200):
    global m
    source = Path(source).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(
        source / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    # Reconstruct the input mask used during training; weights alone do not
    # encode the removed fixed sensory channel.
    condition = checkpoint.get("training_signature", {}).get("hpc_input_ablation")
    if condition is not None:
        from four_module_network._support.hpc_input_ablation import training_runtime

        m = training_runtime(condition)
    else:
        from four_module_network import dc2

        m = dc2
    cfg = m.config_from_checkpoint(checkpoint)
    assert tuple(cfg.visual_horizons) == (1, 5, 12, 24)
    assert m._cache_matches(checkpoint, cfg), "Incompatible checkpoint"
    assert cfg.updates >= minimum_updates, "Expected a fully trained checkpoint"
    if episodes is not None:
        cfg.eval_episodes = episodes
    m.DEVICE = torch.device("cpu")
    torch.set_num_threads(2)
    m.set_seed(cfg.seed)
    m.VIS_W, m.VIS_B = m.make_visual_detector_bank(cfg)
    V = cfg.n_visual_feature_units + 2
    rep = m.PredictiveVisHpc(cfg, V)
    bg = m.BasalGanglia(cfg)
    motor = m.MotorPolicy(cfg, V)
    for model, key in [
        (rep, "representation_state_dict"),
        (bg, "bg_state_dict"),
        (motor, "motor_state_dict"),
    ]:
        model.load_state_dict(checkpoint[key])
        model.eval()
    ev = m.evaluate(rep, bg, motor, cfg)
    # Regenerate the behavior/reward summaries for panels e/f from the same evaluation.
    m.plot_behavior(ev, cfg, out)
    m.plot_bg_reward_expectation(ev, cfg, out)
    # Extend evaluation only: the trained checkpoint and behavior panels are unchanged.
    cfg = replace(cfg, horizon=max(cfg.horizon, 720))
    m.set_seed(cfg.seed)
    ev = m.evaluate(rep, bg, motor, cfg)
    if cfg.lesion_hpc:
        assert np.count_nonzero(ev["HPC"]) == 0, "Lesioned HPC must remain silent"
    (fit, test, rel_first, rel_second), lap_counts = lap_splits(ev, cfg)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.7))
    fig.subplots_adjust(left=0.055, right=0.92, bottom=0.25, top=0.79, wspace=0.38)
    rows = []
    counts = {}
    plot_data = {}
    norm = matplotlib.colors.Normalize(70, 100)
    for ax, region, letter in zip(axes, ["VIS", "HPC", "BG", "MOTOR"], "abcd"):
        if cfg.lesion_hpc and region == "HPC":
            counts[region] = 0
            ax.set_axis_off()
            ax.set_title("HPC (lesioned)")
            ax.text(
                0.5,
                0.5,
                "Silenced before training\nActivity = 0",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.text(
                -0.13, 1.12, letter, fontsize=20, weight="bold", transform=ax.transAxes
            )
            continue
        centers, a = sample_tuning(ev[region], ev["pos"], fit, cfg)
        _, b = sample_tuning(ev[region], ev["pos"], test, cfg)
        _, r1 = sample_tuning(ev[region], ev["pos"], rel_first, cfg)
        _, r2 = sample_tuning(ev[region], ev["pos"], rel_second, cfg)
        rel = np.array([m._safe_corr(x, y) for x, y in zip(r1, r2)])
        keep = rel > cfg.reliability_threshold
        units = np.flatnonzero(keep)
        order = (
            np.argsort(np.argmax(a[keep], axis=1), kind="stable") if len(units) else []
        )
        units = units[order]
        counts[region] = len(units)
        if len(units):
            B = b[units]
            span = np.ptp(B, axis=1, keepdims=True)
            pct = np.divide(
                100 * (B - B.min(axis=1, keepdims=True)),
                span,
                out=np.zeros_like(B),
                where=span > 0,
            )
            assert np.isfinite(pct).all()
            assert np.all(np.diff(np.argmax(a[units], axis=1)) >= 0)
            plot_data.update(
                {
                    f"{region}_unit_ids": units,
                    f"{region}_sorting_curves": a[units],
                    f"{region}_heldout_curves": B,
                    f"{region}_display_percent": pct,
                }
            )
            # Match source paper Fig. 1i,j,l,n: early fields bottom-left, late fields top-right.
            ax.imshow(
                pct,
                aspect="auto",
                origin="lower",
                extent=[0, cfg.corridor_len, 0, len(units)],
                norm=norm,
                cmap="gray_r",
                interpolation="nearest",
            )
        else:
            ax.text(0.5, 0.5, "No reliable units", ha="center", transform=ax.transAxes)
            ax.set_xlim(0, cfg.corridor_len)
        ax.set_title(f"{region} ({len(units)} units)")
        # Published rasters use scale bars, with no box or numeric tick axes.
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        scale = 20 if len(units) >= 20 else max(1, len(units))
        ax.plot(
            [-0.025, -0.025],
            [0, scale],
            transform=ax.get_yaxis_transform(),
            color="black",
            lw=1.5,
            clip_on=False,
        )
        ax.text(
            -0.04,
            scale / 2,
            f"{scale} units",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            rotation=90,
            fontsize=9,
        )
        ax.plot(
            [cfg.corridor_len - 20, cfg.corridor_len],
            [-0.27, -0.27],
            transform=ax.get_xaxis_transform(),
            color="black",
            lw=1.5,
            clip_on=False,
        )
        ax.text(
            cfg.corridor_len - 10,
            -0.30,
            "20 cm",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
        )
        # Actual model landmark coordinates; do not shift the data to align with the paper.
        for positions, label, color in [
            (cfg.A_positions, "A", "#8888ee"),
            (cfg.B_positions, "B", "#ee8888"),
        ]:
            for position in positions:
                ax.plot(
                    [position - 2, position + 2],
                    [-0.10, -0.10],
                    transform=ax.get_xaxis_transform(),
                    color=color,
                    lw=2,
                    clip_on=False,
                )
                ax.text(
                    position,
                    -0.13,
                    label,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    color=color,
                    fontsize=10,
                    clip_on=False,
                )
        ax.text(
            -0.16, 1.12, letter, transform=ax.transAxes, fontsize=20, fontweight="bold"
        )
        for rank, u in enumerate(units):
            rows.append(
                dict(
                    region=region,
                    row=rank,
                    unit=u,
                    reliability=float(rel[u]),
                    preferred_position=float(centers[np.argmax(a[u])]),
                )
            )
    fig.colorbar(
        matplotlib.cm.ScalarMappable(norm=norm, cmap="gray_r"),
        cax=fig.add_axes([0.94, 0.25, 0.012, 0.54]),
        label="Normalized response (%)",
        ticks=[70, 85, 100],
    )
    fig.suptitle(
        (
            f"Seed {cfg.seed} • HPC silenced before training • sensory delay {cfg.sensory_delay} steps"
            if cfg.lesion_hpc
            else f"Seed {cfg.seed} • no fixed sensory input to HPC • sensory delay {cfg.sensory_delay} steps"
            if condition == "learned_only"
            else f"Joint training • HPC module-only inputs and targets • seed {cfg.seed}"
        ),
        fontsize=13,
        y=0.99,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"figure5abcd_hpc_module_only.{ext}", dpi=220)
    # Standalone Figure 5a replication (VIS), retaining the same fit/display split.
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    panel = (
        axes[0]
        .get_tightbbox(fig.canvas.get_renderer())
        .transformed(fig.dpi_scale_trans.inverted())
    )
    panel = Bbox.from_extents(
        panel.x0 - 0.08, panel.y0 - 0.08, panel.x1 + 0.08, panel.y1 + 0.08
    )
    for ext in ["png", "pdf"]:
        fig.savefig(
            out / f"figure5a_vis_hpc_module_only.{ext}", dpi=220, bbox_inches=panel
        )
    plt.close(fig)
    np.savez_compressed(
        out / "figure5abcd_hpc_module_only_plot_data.npz",
        centers=centers,
        fitting_sample_mask=fit,
        display_sample_mask=test,
        **plot_data,
    )
    pd.DataFrame(rows).to_csv(
        out / "figure5abcd_hpc_module_only_row_order.csv", index=False
    )
    (out / "figure5abcd_hpc_module_only_methods.json").write_text(
        json.dumps(
            dict(
                seed=cfg.seed,
                updates=cfg.updates,
                eval_episodes=cfg.eval_episodes,
                evaluation_steps=cfg.horizon,
                lap_counts=lap_counts,
                visual_horizons=cfg.visual_horizons,
                hpc_gammas=cfg.hpc_gammas,
                sensory_channel_dim=cfg.sensory_channel_dim,
                sensory_delay=cfg.sensory_delay,
                lesion_hpc=cfg.lesion_hpc,
                hpc_input_ablation=condition,
                training_signature=checkpoint.get("training_signature"),
                checkpoint=str(source / "checkpoint.pt"),
                model_script=m.__file__,
                model_sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),
                checkpoint_sha256=hashlib.sha256(
                    (source / "checkpoint.pt").read_bytes()
                ).hexdigest(),
                target_alignment="receiver-local future sensory arrivals; no delay shifts",
                reliability_threshold=cfg.reliability_threshold,
                counts=counts,
                row_orientation="early preferred positions at bottom; late preferred positions at top",
                selection="complete corridor traversals only; odd-numbered laps fit preferred position, even-numbered laps display; reliability uses fitting laps split by alternating sessions",
                normalization="per-unit held-out min/max to 0..100%; displayed grayscale 70..100%",
                paper_match=dict(
                    verified=[
                        "preferred-position ordering estimated from separate trials",
                        "early preferred positions bottom; late top",
                        "normalized-response grayscale 70..100",
                        "A/B landmarks annotated",
                    ],
                    unverified=[
                        "exact normalization formula",
                        "reliability cutoff",
                        "Figure 1 binning and smoothing",
                    ],
                    model_specific=[
                        "signed hidden activity rather than spike rates",
                        "continuous recurrent states across laps; held-out laps are not independent sessions",
                        "model landmark coordinates retained",
                    ],
                ),
                interpolation="nearest",
                landmarks=dict(A=cfg.A_positions, B=cfg.B_positions),
            ),
            indent=2,
        )
    )
    print(counts)
    print(out / "figure5abcd_hpc_module_only.png")


if __name__ == "__main__":
    args = arguments(__doc__, "figure5a_d")
    main(args.results, args.out)
