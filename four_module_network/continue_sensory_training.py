"""Continue sensory-delay weights; legacy checkpoints restart Adam once.

python -m four_module_network.continue_sensory_training --seed 24
All new checkpoints include optimizer and RNG state. Original runs are read-only.
"""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import hashlib, json, random
import numpy as np
import pandas as pd
import torch
from .hpc_input_ablation import training_runtime
from . import causal_communication as causal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--source-root",
        type=Path,
        default=Path(
            "artifacts/hpc_learned_only_delay2_sensory6_bg_unmasked/retrained"
        ),
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=Path(
            "artifacts/hpc_learned_only_delay2_sensory6_bg_unmasked_continued"
        ),
    )
    p.add_argument("--targets", type=int, nargs="+", default=[1600, 2000, 2400])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--sessions", type=int, default=300)
    args = p.parse_args()
    targets = sorted(set(args.targets))
    if min(targets) <= 1200:
        p.error("Targets must exceed 1200 total updates.")
    source = args.source_root / f"seed_{args.seed}" / "learned_only"
    out = args.out_root / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    original = torch.load(
        source / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    m = training_runtime("learned_only")
    m.DEVICE = torch.device("cpu")
    torch.set_num_threads(args.threads)
    cfg = m.config_from_checkpoint(original)
    assert m._cache_matches(original, cfg)
    assert cfg.seed == args.seed and cfg.updates == 1200 and cfg.sensory_delay == 6
    assert not cfg.lesion_hpc and not cfg.disconnect_hpc_motor
    assert cfg.bg_target_rule == "legacy_unmasked_v3"
    assert (cfg.D_vh, cfg.D_hv, cfg.D_vm, cfg.D_hm, cfg.D_hb, cfg.D_bm) == (
        8,
        8,
        6,
        6,
        6,
        4,
    )
    identity = {
        "source_sha256": hashlib.sha256(
            (source / "checkpoint.pt").read_bytes()
        ).hexdigest(),
        "seed": args.seed,
        "initial_continuation": "Weights at 1200; fresh Adam and fresh training RNG stream. Not an exact uninterrupted resume.",
    }
    manifest = out / "continuation.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == identity
    else:
        manifest.write_text(json.dumps(identity, indent=2))
    resume = original.copy()
    resume["completed_updates"] = 1200
    resume["history"] = pd.read_csv(source / "bg_motor_training.csv").to_dict("records")
    latest = out / "latest.pt"
    if latest.exists():
        resume = torch.load(latest, map_location="cpu", weights_only=False)
    assert resume["completed_updates"] <= max(targets), (
        "Output already trained beyond requested target."
    )
    m.set_seed(args.seed + 400000)
    m.VIS_W, m.VIS_B = m.make_visual_detector_bank(cfg)
    if "python_rng" in resume:
        random.setstate(resume["python_rng"])
    cfg = replace(
        cfg, updates=max(targets), out_dir=str(out), eval_episodes=args.sessions
    )
    rep = m.PredictiveVisHpc(cfg, cfg.n_visual_feature_units + 2)

    def save(up, rep, bg, motor, optimizers, env, hist):
        if up % 20 and up not in targets:
            return
        stagecfg = replace(cfg, updates=up)
        state = dict(
            config=asdict(stagecfg),
            training_signature=m._training_signature(stagecfg),
            representation_state_dict=rep.state_dict(),
            bg_state_dict=bg.state_dict(),
            motor_state_dict=motor.state_dict(),
            completed_updates=up,
            history=hist,
            optimizer_states=[o.state_dict() for o in optimizers],
            environment_state={k: v for k, v in env.__dict__.items() if k != "cfg"},
            torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
        )
        tmp = out / "latest.tmp"
        torch.save(state, tmp)
        tmp.replace(latest)
        if up in targets:
            folder = out / f"update_{up}"
            folder.mkdir(exist_ok=True)
            torch.save(state, folder / "checkpoint.pt")
            pd.DataFrame(hist).to_csv(folder / "bg_motor_training.csv", index=False)
            print(f"Saved update {up}", flush=True)

    if resume["completed_updates"] < max(targets):
        m.train_motor(rep, cfg, out, resume=resume, checkpoint_callback=save)
    # Evaluation after training cannot change training RNG or optimization.
    for target in targets:
        folder = out / f"update_{target}"
        if not (folder / "checkpoint.pt").exists():
            raise RuntimeError(f"Missing requested checkpoint {folder}")
        ck = torch.load(
            folder / "checkpoint.pt", map_location="cpu", weights_only=False
        )
        ecfg = replace(m.config_from_checkpoint(ck), eval_episodes=args.sessions)
        m.set_seed(args.seed + 200000)
        nets = [
            m.PredictiveVisHpc(ecfg, ecfg.n_visual_feature_units + 2),
            m.BasalGanglia(ecfg),
            m.MotorPolicy(ecfg, ecfg.n_visual_feature_units + 2),
        ]
        for net, key in zip(nets, ["representation", "bg", "motor"]):
            net.load_state_dict(ck[key + "_state_dict"])
            net.eval()
        causal.m.DEVICE = m.DEVICE
        causal.m.VIS_W, causal.m.VIS_B = m.VIS_W, m.VIS_B
        ev, frame, _ = causal.collect(nets, ecfg)
        np.savez_compressed(folder / "evaluation.npz", **ev)
        frame.to_csv(folder / "behavior_sessions.csv", index=False)
        print(
            f"Evaluated seed {args.seed}, update {target}: return={frame.task_return.mean():.3f}, crossing speed={frame.crossing_speed.mean():.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
