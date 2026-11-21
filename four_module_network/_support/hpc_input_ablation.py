"""Ablate fixed or learned VIS→HPC input slots, preserving EC and target supervision.

Default: acute evaluation of the main frozen checkpoint (all three conditions).
--train: train selected conditions from scratch with the same input masks.
The fixed sensory packet remains available to the offline successor loss only;
it is zeroed at the HPC GRU boundary in learned_only, never in target generation.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from four_module_network import tdas as m
from four_module_network._support import _decoding as dec
from four_module_network._support.causal_communication import collect
from four_module_network._support.causal_communication import summarize
from four_module_network._paths import RESULTS
from four_module_network._paths import ARTIFACTS
from four_module_network._support._delays import scaled_communication_config
from four_module_network._support._delays import delay_description

CONDITIONS = ("intact", "learned_only", "fixed_only")


def mask_hpc_input(rep, condition):
    """Return removable hook; no RNG consumption, parameter or packet mutation."""
    if condition not in CONDITIONS:
        raise ValueError(condition)

    def mask(module, args):
        inputs, hidden = args
        inputs = inputs.clone()
        if condition == "learned_only":
            inputs[..., 1 + rep.cfg.comm_dim :] = 0
        elif condition == "fixed_only":
            inputs[..., 1 : 1 + rep.cfg.comm_dim] = 0
        return inputs, hidden

    return rep.hpc_rnn.register_forward_pre_hook(mask)


def training_runtime(condition):
    """Isolated trainer; condition-specific cache identity prevents weight mixups."""
    name = f"four_module_network._hpc_input_{condition}"
    spec = importlib.util.spec_from_file_location(name, m.__file__)
    runtime = importlib.util.module_from_spec(spec)
    sys.modules[name] = runtime
    spec.loader.exec_module(runtime)
    base = runtime.PredictiveVisHpc
    signature = runtime._training_signature

    class Representation(base):
        def __init__(self, cfg, visual_dim):
            super().__init__(cfg, visual_dim)
            self.input_mask_handle = mask_hpc_input(self, condition)

    runtime.PredictiveVisHpc = Representation
    runtime._training_signature = lambda cfg: {
        **signature(cfg),
        "hpc_input_ablation": condition,
        "ablation_version": 1,
    }
    return runtime


def analyze(ev, cfg, condition, out):
    """Session-held-out tuning and nested position decoding; no frame splits."""
    n = len(ev["pos"])
    fitting = np.arange(n) % 2 == 0
    masks = ev["pos"] < cfg.corridor_len
    y = ev["pos"][..., None].astype(float)
    rng = np.random.default_rng(cfg.seed + 810_000)
    folds = np.empty(n, int)
    folds[rng.permutation(n)] = np.arange(n) % 3
    bootstrap = rng.integers(n, size=(2000, n))
    summaries, units = [], []
    curves = {}
    for region in dec.REGIONS:
        h = ev[region]
        centers, fit, rel, shape = m.classify_units_from_fit(h, ev["pos"], fitting, cfg)
        _, test = m.tuning(h, ev["pos"], ~fitting, cfg)
        shape["heldout_tuning_correlation"] = [
            m._safe_corr(a, b) for a, b in zip(fit, test)
        ]
        shape["region"], shape["condition"] = region, condition
        units.append(shape)
        curves[region + "_fit"], curves[region + "_test"] = fit, test
        x = h.astype(float)
        pred, baseline = np.zeros_like(y), np.zeros_like(y)
        valid_all = np.zeros_like(masks)
        for fold in range(3):
            train, test_ids = np.where(folds != fold)[0], np.where(folds == fold)[0]
            inner_test = train[::4]
            inner_train = np.setdiff1d(train, inner_test)
            penalties, losses = [0.001, 0.01, 0.1], []
            for penalty in penalties:
                p, _, supported, _ = dec.fit(x, y, masks, inner_train, penalty)
                losses.append(
                    np.mean(
                        (p[inner_test] - y[inner_test])[masks[inner_test] & supported]
                        ** 2
                    )
                )
            p, b, supported, _ = dec.fit(
                x, y, masks, train, penalties[int(np.argmin(losses))]
            )
            pred[test_ids], baseline[test_ids] = p[test_ids], b[test_ids]
            valid_all[test_ids] = masks[test_ids] & supported
        sse, null = dec.errors(y, pred, baseline, valid_all)
        score = float(1 - sse.sum() / null.sum())
        boot = 1 - sse[bootstrap].sum((1, 2)) / null[bootstrap].sum((1, 2))
        lo, hi = np.quantile(boot, [0.025, 0.975])
        summaries.append(
            dict(
                condition=condition,
                region=region,
                position_skill=score,
                ci_low=lo,
                ci_high=hi,
                localized_reliable=int(shape.localized_reliable.sum()),
                units=len(shape),
                mean_heldout_tuning_correlation=shape.heldout_tuning_correlation.mean(),
            )
        )
    np.savez_compressed(out / "tuning_curves.npz", centers=centers, **curves)
    pd.concat(units).to_csv(out / "unit_tuning.csv", index=False)
    return summaries, curves


def plot(summary, behavior, curves, out):
    labels = {
        "intact": "Intact",
        "learned_only": "Learned only",
        "fixed_only": "Fixed only",
    }
    conditions = list(curves)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for region, color, marker in zip(
        dec.REGIONS, ["#377EB8", "#8555A5", "#38976D", "#D77F28"], ["o", "s", "^", "D"]
    ):
        d = summary[summary.region == region].set_index("condition").loc[conditions]
        axes[0].errorbar(
            range(len(d)),
            d.position_skill,
            yerr=[d.position_skill - d.ci_low, d.ci_high - d.position_skill],
            fmt=marker + "--",
            color=color,
            label=region,
            capsize=2,
        )
    axes[0].set_ylabel("Held-out position-decoding skill")
    axes[0].legend(fontsize=8)
    d = summary[summary.region == "HPC"].set_index("condition").loc[conditions]
    axes[1].bar(range(len(d)), d.localized_reliable, color="#8555A5")
    axes[1].set_ylabel("HPC localized, reliable units (fit only)")
    b = (
        behavior[behavior.metric == "crossing_speed"]
        .set_index("condition")
        .loc[conditions]
    )
    axes[2].bar(range(len(b)), b["mean"], color="#555555")
    axes[2].errorbar(
        range(len(b)),
        b["mean"],
        yerr=[b["mean"] - b.ci_low, b.ci_high - b["mean"]],
        fmt="none",
        color="black",
        capsize=3,
    )
    axes[2].set_ylabel("Reward-crossing speed (cm/step)")
    for ax in axes:
        ax.set_xticks(
            range(len(conditions)), [labels[c] for c in conditions], rotation=20
        )
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("VIS→HPC input ablation • MOTOR efference copy retained")
    fig.savefig(out / "hpc_input_ablation.png", dpi=180)
    fig.savefig(out / "hpc_input_ablation.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out", type=Path, default=ARTIFACTS / "hpc_input_ablation")
    p.add_argument(
        "--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS)
    )
    p.add_argument("--train", action="store_true")
    p.add_argument(
        "--reward-slow-bonus",
        type=float,
        default=None,
        help="Training only: amplitude of the smooth slow-crossing bonus; otherwise retain source configuration.",
    )
    p.add_argument(
        "--reward-delivery-max-speed",
        type=float,
        default=None,
        help="Training only: reward delivery requires applied wheel speed at crossing at or below this threshold.",
    )
    p.add_argument(
        "--lesion-hpc",
        action="store_true",
        help="Silence HPC state and every outgoing HPC message from the first training step; retrain the remaining modules.",
    )
    p.add_argument(
        "--disconnect-hpc-motor",
        action="store_true",
        help="Remove HPC->MOTOR and MOTOR->HPC throughout retraining and evaluation.",
    )
    p.add_argument(
        "--sensory-delay",
        type=int,
        default=None,
        help="Environment-to-VIS delay in steps; training only, otherwise retain checkpoint value.",
    )
    p.add_argument(
        "--bg-target-rule",
        choices=["legacy_unmasked_v3", "masked_future_v4"],
        default="legacy_unmasked_v3",
        help="BG supervision for retraining; default restores unmasked targets.",
    )
    p.add_argument(
        "--communication-delay-scale",
        type=int,
        default=None,
        help="Training default: 2; frozen evaluation retains checkpoint delays.",
    )
    p.add_argument("--seed", type=int, default=18)
    p.add_argument("--updates", type=int, default=1200)
    p.add_argument("--sessions", type=int, default=300)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if args.reward_slow_bonus is not None:
        if (
            not args.train
            or not np.isfinite(args.reward_slow_bonus)
            or args.reward_slow_bonus < 0
        ):
            p.error(
                "--reward-slow-bonus requires --train and a finite nonnegative value."
            )
    if args.reward_delivery_max_speed is not None:
        if (
            not args.train
            or not np.isfinite(args.reward_delivery_max_speed)
            or args.reward_delivery_max_speed < 0
        ):
            p.error(
                "--reward-delivery-max-speed requires --train and a finite nonnegative value."
            )
    if args.lesion_hpc and not args.train:
        p.error("--lesion-hpc requires --train (pre-training lesion)")
    if args.disconnect_hpc_motor and not args.train:
        p.error("--disconnect-hpc-motor requires --train")
    if args.sensory_delay is not None and (args.sensory_delay < 0 or not args.train):
        p.error("--sensory-delay requires --train and a nonnegative value")
    if args.communication_delay_scale is None:
        args.communication_delay_scale = 2 if args.train else 1
    if args.communication_delay_scale < 1:
        p.error("--communication-delay-scale must be >=1")
    if not args.train and args.communication_delay_scale != 1:
        p.error(
            "Delay scaling requires --train; acute ablations retain checkpoint delays."
        )
    if args.sessions < 60:
        p.error("Use at least 60 sessions for nested session-held-out decoding.")
    out = args.out / ("retrained" if args.train else "acute") / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.results / "checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    base_cfg = m.config_from_checkpoint(checkpoint)
    assert m._cache_matches(checkpoint, base_cfg)
    if not args.train and args.seed != base_cfg.seed:
        p.error(
            "--seed must match the frozen checkpoint; choose --results for another checkpoint."
        )
    training_cfg = scaled_communication_config(base_cfg, args.communication_delay_scale)
    if args.reward_slow_bonus is not None:
        training_cfg = replace(training_cfg, reward_slow_bonus=args.reward_slow_bonus)
    if args.lesion_hpc:
        training_cfg = replace(training_cfg, lesion_hpc=True)
    if args.disconnect_hpc_motor:
        training_cfg = replace(training_cfg, disconnect_hpc_motor=True)
    if args.sensory_delay is not None:
        training_cfg = replace(training_cfg, sensory_delay=args.sensory_delay)
    if args.reward_delivery_max_speed is not None:
        training_cfg = replace(
            training_cfg, reward_delivery_max_speed=args.reward_delivery_max_speed
        )
    torch.set_num_threads(args.threads)
    m.DEVICE = torch.device("cpu")
    summaries, frames, curves = [], {}, {}
    manifest = dict(
        mode="retrained" if args.train else "acute",
        seed=args.seed,
        reward_slow_bonus=training_cfg.reward_slow_bonus,
        reward_slow_speed=training_cfg.reward_slow_speed,
        movement_reward_coef=training_cfg.movement_reward_coef,
        reward_delivery_max_speed=training_cfg.reward_delivery_max_speed,
        lesion_hpc=training_cfg.lesion_hpc,
        lesion_rule=(
            "HPC state and all outgoing messages zero from initialization; HPC local loss zero; remaining modules retrained."
            if training_cfg.lesion_hpc
            else "HPC active."
        ),
        disconnect_hpc_motor=training_cfg.disconnect_hpc_motor,
        bg_target_rule=args.bg_target_rule if args.train else base_cfg.bg_target_rule,
        checkpoint=str(checkpoint_path.resolve()),
        checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model_source_sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),
        input=(
            "Mask HPC sensory slots; learned=24 and fixed=12 dimensions; architecture unchanged. "
            + (
                "Both HPC-to-MOTOR and MOTOR-to-HPC are zeroed."
                if training_cfg.disconnect_hpc_motor
                else "Motor efference copy retained."
            )
        ),
        target="Unmasked delayed fixed sensory features remain offline prediction supervision, not recurrent input in learned_only.",
        tuning="180-step sessions; fit-only spatial classification with independent display sessions. Not the extended complete-lap Figure 5 analysis.",
        inference="One checkpoint; session-bootstrap intervals conditional on fits; no across-training-seed inference.",
        sessions=args.sessions,
        conditions=args.conditions,
        communication_delay_scale=args.communication_delay_scale,
        delays=delay_description(training_cfg),
    )
    (out / "methods.json").write_text(json.dumps(manifest, indent=2))
    for condition in args.conditions:
        folder = out / condition
        folder.mkdir(exist_ok=True)
        print(f"{condition}: {manifest['mode']}", flush=True)
        cfg = replace(
            training_cfg, seed=args.seed, device="cpu", eval_episodes=args.sessions
        )
        m.VIS_W, m.VIS_B = m.make_visual_detector_bank(cfg)
        if args.train:
            runtime = training_runtime(condition)
            cfg = replace(
                cfg,
                updates=args.updates,
                out_dir=str(folder),
                bg_target_rule=args.bg_target_rule,
                bg_max_missing_future_mass=0.20,
            )
            runtime.DEVICE = torch.device("cpu")
            runtime.set_seed(cfg.seed)
            runtime.VIS_W, runtime.VIS_B = m.VIS_W, m.VIS_B
            nets = runtime.load_or_train_models(cfg, folder)[:3]
        else:
            m.set_seed(cfg.seed + 200_000)
            nets = [
                m.PredictiveVisHpc(cfg, cfg.n_visual_feature_units + 2),
                m.BasalGanglia(cfg),
                m.MotorPolicy(cfg, cfg.n_visual_feature_units + 2),
            ]
            for net, key in zip(nets, ["representation", "bg", "motor"]):
                net.load_state_dict(checkpoint[key + "_state_dict"])
            mask_hpc_input(nets[0], condition)
        for net in nets:
            net.eval().requires_grad_(False)
        before = [[v.clone() for v in net.state_dict().values()] for net in nets]
        ev, frame, _ = collect(nets, cfg)
        for net, original in zip(nets, before):
            assert all(
                torch.equal(a, b) for a, b in zip(net.state_dict().values(), original)
            )
        frame.to_csv(folder / "behavior_sessions.csv", index=False)
        np.savez_compressed(folder / "evaluation.npz", **ev)
        frames[condition] = frame
        with threadpool_limits(limits=args.threads):
            rows, curves[condition] = analyze(ev, cfg, condition, folder)
        summaries.extend(rows)
        print(rows[1], flush=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "summary.csv", index=False)
    if "intact" in frames:
        behavior = summarize(frames, args.seed + 740_000)
        behavior.to_csv(out / "behavior_summary.csv", index=False)
        plot(summary, behavior, curves, out)
    print(f"Saved to {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
