"""Figure 5m/n across independently trained no-fixed-input, delay2 seeds.

Reuses the manuscript encoding/continuous-decoding estimators, and exactly the
0:20 reward classifier used by panel n. Aggregation weights trained seeds equally.
"""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from four_module_network import dc2 as m
from four_module_network._support import _encoding as enc
from four_module_network._support import _decoding as dec
from four_module_network._support import _reward as rew
from four_module_network._support.hpc_input_ablation import training_runtime
from four_module_network._support.causal_communication import collect
from four_module_network._paths import ARTIFACTS
from four_module_network._paths import ROOT


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def reward_panel(cache, out):
    """Same event eligibility, features, folds and inner C search as _reward.run."""
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((cache / "methods.json").read_text())
    cfg = torch.load(meta["checkpoint"], map_location="cpu", weights_only=False)[
        "config"
    ]
    ev = np.load(cache / "evaluation.npz")
    d = ev["distance"]
    lap = cfg["corridor_len"] + cfg["blank_length_cm"]
    crossed = np.floor((d[:, 1:] - cfg["reward_pos"]) / lap) > np.floor(
        (d[:, :-1] - cfg["reward_pos"]) / lap
    )
    s, t = np.where(crossed)
    t = t + 1
    valid = (t >= 6) & (t + 20 < d.shape[1])
    s, t = s[valid], t[valid]
    y = ev["reward_event"][s, t].astype(int)
    eligible = len(np.unique(y)) == 2
    outer = []
    if eligible:
        outer = list(StratifiedGroupKFold(3, shuffle=True, random_state=714).split(np.zeros((len(y), 1)), y, s))
        for fold, (train, test) in enumerate(outer):
            if len(np.unique(y[train])) < 2:
                eligible = False
                break
            inner = StratifiedGroupKFold(3, shuffle=True, random_state=400 + fold).split(np.zeros((len(train), 1)), y[train], s[train])
            if any(len(np.unique(y[train[a]])) < 2 for a, b in inner):
                eligible = False
                break
    if not eligible:
        pd.DataFrame(
            [
                dict(
                    region=r,
                    variable="Reward outcome",
                    score=np.nan,
                    metric="auc",
                    n_events=len(y),
                    n_omitted=int((y == 0).sum()),
                    status="Unavailable: outcome classes insufficient for nested session folds",
                )
                for r in dec.REGIONS
            ]
        ).to_csv(out / "summary.csv", index=False)
        return
    arrival = t + cfg.get("sensory_delay", 0) + cfg["D_vb"]
    observed = arrival < d.shape[1]
    np.testing.assert_array_equal(
        ev["bg_reward_tag"][s[observed], arrival[observed]], y[observed]
    )
    rows = []
    predictions = {}
    searches = []
    for region in dec.REGIONS:
        x = (
            ev[region][s[:, None], t[:, None] + np.arange(21)]
            .reshape(len(s), -1)
            .astype(float)
        )
        pred, selected = rew.decode(x, y, s, outer)
        rows.append(
            dict(
                region=region,
                variable="Reward outcome",
                score=roc_auc_score(y, pred),
                metric="auc",
                n_events=len(y),
                n_omitted=int((y == 0).sum()),
            )
        )
        predictions[region] = pred
        searches.extend(dict(region=region, **v) for v in selected)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(searches).to_csv(out / "hyperparameters.csv", index=False)
    np.savez_compressed(
        out / "predictions.npz", sessions=s, times=t, targets=y, **predictions
    )


def run_seed(source, out, threads, allow_hpc_lesion=False, episodes=300, minimum_updates=1200):
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = source / "checkpoint.pt"
    identity = {
        p.name: digest(p)
        for p in [
            checkpoint,
            Path(__file__),
            Path(m.__file__),
            Path(enc.__file__),
            Path(dec.__file__),
            Path(rew.__file__),
        ]
    }
    identity["evaluation_settings"] = dict(episodes=episodes, minimum_updates=minimum_updates)
    manifest = out / "identity.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError(f"Source changed at {out}; use a fresh output directory")
    manifest.write_text(json.dumps(identity, indent=2))
    if (out / "complete.json").exists():
        print("Reusing completed fits:", out, flush=True)
        return
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    runtime = training_runtime("learned_only")
    cfg = runtime.config_from_checkpoint(ck)
    assert runtime._cache_matches(ck, cfg)
    assert not cfg.lesion_hpc or allow_hpc_lesion, "Use the HPC lesion appendix entry point"
    assert cfg.bg_target_rule == "legacy_unmasked_v3" and cfg.updates >= minimum_updates
    assert all(
        getattr(cfg, k) >= 0
        for k in ["D_vh", "D_hv", "D_vb", "D_vm", "D_hm", "D_hb", "D_bm"]
    )
    cache = out / "evaluation"
    cache.mkdir(exist_ok=True)
    if not (cache / "evaluation.npz").exists():
        cfg.eval_episodes = episodes
        cfg.device = "cpu"
        torch.set_default_dtype(torch.float32)
        torch.set_num_threads(threads)
        m.DEVICE = runtime.DEVICE = torch.device("cpu")
        m.VIS_W, m.VIS_B = m.make_visual_detector_bank(cfg)
        runtime.set_seed(cfg.seed + 200_000)
        nets = [
            runtime.PredictiveVisHpc(cfg, cfg.n_visual_feature_units + 2),
            runtime.BasalGanglia(cfg),
            runtime.MotorPolicy(cfg, cfg.n_visual_feature_units + 2),
        ]
        for net, name in zip(nets, ["representation", "bg", "motor"]):
            net.load_state_dict(ck[name + "_state_dict"])
            net.eval().requires_grad_(False)
        ev, _, _ = collect(nets, cfg)
        # Verify the fresh recording retains the previously evaluated policy and mask.
        if (source / "evaluation.npz").exists():
            with np.load(source / "evaluation.npz") as saved:
                for key in ["pos", "VIS", "HPC", "BG", "MOTOR"]:
                    np.testing.assert_allclose(
                        ev[key], saved[key], rtol=1e-5, atol=1e-6
                    )
        np.savez_compressed(cache / "evaluation.npz", **ev)
        meta = dict(
            checkpoint=str(checkpoint.resolve()),
            checkpoint_sha256=digest(checkpoint),
            source_sha256=digest(m.__file__),
            seed=cfg.seed,
            sessions=episodes,
            horizon=cfg.horizon,
            condition="learned_only",
            bg_target_rule=cfg.bg_target_rule,
            input_mask_source_sha256=digest(
                Path(__file__).with_name("hpc_input_ablation.py")
            ),
        )
        (cache / "methods.json").write_text(json.dumps(meta, indent=2))
    enc.model = runtime
    dec.m = runtime
    with threadpool_limits(limits=threads):
        dec.SOURCE = cache
        dec.OUT = out / "decoding"
        if not (dec.OUT / "summary.csv").exists():
            dec.run()
        if not (out / "reward/summary.csv").exists():
            reward_panel(cache, out / "reward")
        enc.SRC = source
        enc.CACHE = cache
        enc.OUT = out / "encoding"
        enc.OUT.mkdir(exist_ok=True)
        if not (enc.OUT / "methods.json").exists():
            previous = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float64)
                enc.run(plot=False, gated_outcome=True, allow_hpc_lesion=allow_hpc_lesion)
            finally:
                torch.set_default_dtype(previous)
    (out / "complete.json").write_text(json.dumps({"seed": cfg.seed, "complete": True}))


def aggregate(out, seeds):
    configurations = []
    for seed in seeds:
        meta = json.loads((out / f"seed_{seed}/evaluation/methods.json").read_text())
        cfg = torch.load(meta["checkpoint"], map_location="cpu", weights_only=False)[
            "config"
        ]
        configurations.append(
            (
                cfg.get("sensory_delay", 0),
                cfg.get("disconnect_hpc_motor", False),
                cfg.get("lesion_hpc", False),
            )
        )
    assert len(set(configurations)) == 1, (
        "Cannot pool different sensory-delay/lesion conditions"
    )
    sensory_delay, disconnected, lesioned = configurations[0]
    links = (
        "HPC lesioned"
        if lesioned
        else (
            "HPC–MOTOR disconnected" if disconnected else "both HPC–MOTOR links intact"
        )
    )
    rows = []
    for seed in seeds:
        folder = out / f"seed_{seed}"
        names = json.loads((folder / "encoding/methods.json").read_text())["features"]
        with np.load(folder / "encoding/model_results.npz") as z:
            for region in dec.REGIONS:
                valid = (z["regions"] == region) & z["keep"]
                vals = (
                    np.median(z["magnitude"][valid], axis=0)
                    if valid.any()
                    else np.full(len(names), np.nan)
                )
                rows.extend(
                    dict(
                        seed=seed,
                        panel="m",
                        region=region,
                        variable=name,
                        metric="coefficient",
                        score=float(v),
                        selected_units=int(valid.sum()),
                    )
                    for name, v in zip(names, vals)
                )
        d = pd.read_csv(folder / "decoding/summary.csv")
        for row in d.itertuples():
            if row.variable == "Reward received (BG)":
                continue
            rows.append(
                dict(
                    seed=seed,
                    panel="n",
                    region=row.region,
                    variable=row.variable,
                    metric="skill",
                    score=row.skill,
                )
            )
        for row in pd.read_csv(folder / "reward/summary.csv").itertuples():
            rows.append(
                dict(
                    seed=seed,
                    panel="n",
                    region=row.region,
                    variable=row.variable,
                    metric="auc",
                    score=row.score,
                )
            )
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "seed_scores.csv", index=False)
    rng = np.random.default_rng(51308)
    draws = rng.integers(len(seeds), size=(10000, len(seeds)))
    summaries = []
    for (panel, region, variable, metric), group in scores.groupby(
        ["panel", "region", "variable", "metric"], sort=False
    ):
        values = group.set_index("seed").reindex(seeds).score.to_numpy()
        boots = np.nanmean(values[draws], axis=1)
        lo, hi = np.nanquantile(boots, [0.025, 0.975])
        summaries.append(
            dict(
                panel=panel,
                region=region,
                variable=variable,
                metric=metric,
                mean=np.nanmean(values),
                ci_low=lo,
                ci_high=hi,
                n_seeds=int(np.isfinite(values).sum()),
            )
        )
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "summary.csv", index=False)
    fig = plt.figure(figsize=(16, 5.6), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[2.1, 1.8, 0.8])
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    continuous = [n for n in dec.NAMES if n != "Reward received (BG)"]
    markers = ["o", "s", "^", "D"]
    for j, (region, color) in enumerate(zip(dec.REGIONS, enc.COLORS)):
        data = (
            summary[(summary.panel == "m") & (summary.region == region)]
            .set_index("variable")
            .loc[names]
        )
        x = np.arange(len(names)) + (j - 1.5) * 0.18
        axes[0].bar(x, data["mean"], width=0.18, color=color, label=region)
        axes[0].errorbar(
            x,
            data["mean"],
            yerr=[data["mean"] - data.ci_low, data.ci_high - data["mean"]],
            fmt="none",
            ecolor="#333333",
            capsize=2,
            lw=0.7,
        )
        d = (
            summary[
                (summary.panel == "n")
                & (summary.region == region)
                & (summary.metric == "skill")
            ]
            .set_index("variable")
            .loc[continuous]
        )
        axes[1].errorbar(
            np.arange(len(continuous)) + (j - 1.5) * 0.035,
            d["mean"],
            yerr=[d["mean"] - d.ci_low, d.ci_high - d["mean"]],
            fmt=markers[j] + "--",
            color=color,
            markersize=4,
            capsize=2,
            lw=1,
            label=region,
        )
        v = summary[(summary.region == region) & (summary.metric == "auc")].iloc[0]
        axes[2].errorbar(
            j,
            v["mean"],
            yerr=[[v["mean"] - v.ci_low], [v.ci_high - v["mean"]]],
            fmt=markers[j],
            color=color,
            capsize=3,
        )
        individual = scores[(scores.region == region) & (scores.metric == "auc")].score
        axes[2].scatter(
            j + np.linspace(-0.12, 0.12, len(individual)),
            individual,
            s=9,
            color=color,
            alpha=0.35,
        )
    axes[0].set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=9)
    axes[0].set_ylabel("Mean across seeds of median Σ |β(t)|")
    axes[0].set_title("m   Encoding modulation strength", loc="left", weight="bold")
    axes[0].legend(frameon=False, ncol=4, fontsize=9)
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
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    fig.suptitle(
        f"Seeds {min(seeds)}–{max(seeds)} • sensory delay {sensory_delay} steps • {links}\nMeans and 95% bootstrap intervals across {len(seeds)} trained seeds; 300 evaluation sessions per seed",
        fontsize=12,
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(out / f"figure5m_n_10seeds.{ext}", dpi=200)
    plt.close(fig)
    (out / "methods.json").write_text(
        json.dumps(
            dict(
                seeds=seeds,
                aggregation="Equal seed weights; panel m median across selected units within seed, then mean across seeds; n mean seed-level OOF skill/AUC. 10000 seed bootstrap draws, no multiplicity correction.",
                selection="Encoding ΔR² >= .015; no qualifying units produces NaN, not zero.",
                methods="Original gated encoding and continuous population decoding; 0:20 reward classifier matches original event eligibility and nested session-grouped splits. No model retraining.",
                condition=f"learned_only; legacy_unmasked_v3; checkpoint-defined communication delays; sensory delay {sensory_delay}; {links}",
                source_hashes={
                    str(seed): json.loads(
                        (out / f"seed_{seed}/identity.json").read_text()
                    )
                    for seed in seeds
                },
            ),
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--results",
        type=Path,
        default=ROOT
        / "artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600",
    )
    p.add_argument(
        "--out", type=Path, default=ARTIFACTS / "manuscript_analysis/figure5"
    )
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(18, 28)))
    p.add_argument(
        "--checkpoint-subdir",
        default="update_1600",
        help="Subdirectory within each seed; current manuscript uses update_1600",
    )
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    for seed in args.seeds:
        print(f"===== SEED {seed} =====", flush=True)
        run_seed(
            args.results / f"seed_{seed}" / args.checkpoint_subdir,
            args.out / f"seed_{seed}",
            args.threads,
        )
    aggregate(args.out, args.seeds)
    print("Saved figure:", args.out, flush=True)


if __name__ == "__main__":
    main()
