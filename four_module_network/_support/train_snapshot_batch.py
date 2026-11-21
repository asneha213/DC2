"""Fresh training with original communication delays, sensory delay 3, and snapshots.

HPC learned-only sensory input in intact runs; --lesion-hpc silences HPC from
initialization using the production model's lesion implementation.
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from four_module_network._support.hpc_input_ablation import training_runtime

DEFAULT_ROOT = Path(
    "artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600"
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lesion-hpc", action="store_true")
    p.add_argument("--out-root", type=Path, default=DEFAULT_ROOT)
    p.add_argument(
        "--base-config",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "scripts/sensory3_snapshot_base_config.json",
    )
    p.add_argument("--targets", nargs="+", type=int, default=[1000, 1200, 1600])
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    targets = sorted(set(args.targets))
    if min(targets) < 1:
        p.error("Snapshot updates must be positive.")
    m = training_runtime("learned_only")
    m.DEVICE = torch.device("cpu")
    torch.set_num_threads(args.threads)
    base = json.loads(args.base_config.read_text())
    # Restore tuple-valued dataclass fields serialized as JSON arrays.
    defaults = m.Config()
    for key, value in base.items():
        if isinstance(getattr(defaults, key), tuple):
            base[key] = tuple(value)
    out = args.out_root / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = replace(
        m.Config(**base),
        seed=args.seed,
        device="cpu",
        updates=max(targets),
        out_dir=str(out),
        eval_episodes=300,
        reward_slow_bonus=1.65,
        reward_delivery_max_speed=None,
        sensory_delay=3,
        D_mv=2,
        D_mh=2,
        D_vh=4,
        D_hv=4,
        D_vb=3,
        D_vm=3,
        D_hm=3,
        D_hb=3,
        D_bm=2,
        actuator_delay=3,
        lesion_hpc=args.lesion_hpc,
        disconnect_hpc_motor=False,
        bg_target_rule="legacy_unmasked_v3",
    )
    identity = {
        "config": asdict(cfg),
        "targets": targets,
        "hpc_input": "learned_only",
        "fresh_training": True,
    }
    # Normalize tuples for stable comparisons after reading JSON.
    identity = json.loads(json.dumps(identity))
    manifest = out / "training_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Output configuration differs; use a new output directory.")
    manifest.write_text(json.dumps(identity, indent=2))
    m.set_seed(args.seed)
    m.VIS_W, m.VIS_B = m.make_visual_detector_bank(cfg)
    rep = m.PredictiveVisHpc(cfg, cfg.n_visual_feature_units + 2).to(m.DEVICE)
    latest = out / "latest.pt"
    resume = (
        torch.load(latest, map_location="cpu", weights_only=False)
        if latest.exists()
        else None
    )
    if resume is not None:
        assert m._cache_matches(
            resume, replace(cfg, updates=resume["completed_updates"])
        )
        random.setstate(resume["python_rng"])

    def save(up, rep, bg, motor, optimizers, env, history):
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
            history=history,
            optimizer_states=[o.state_dict() for o in optimizers],
            environment_state={k: v for k, v in env.__dict__.items() if k != "cfg"},
            torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
        )
        tmp = out / "latest.tmp"
        torch.save(state, tmp)
        tmp.replace(latest)
        pd.DataFrame(history).to_csv(out / "bg_motor_training.csv", index=False)
        if up in targets:
            folder = out / f"update_{up}"
            folder.mkdir(exist_ok=True)
            tmp = folder / "checkpoint.tmp"
            torch.save(state, tmp)
            tmp.replace(folder / "checkpoint.pt")
            pd.DataFrame(history).to_csv(folder / "bg_motor_training.csv", index=False)
            print(
                f"Saved seed {args.seed}, update {up}, lesion_hpc={cfg.lesion_hpc}",
                flush=True,
            )

    if resume is None or resume["completed_updates"] < cfg.updates:
        m.train_motor(rep, cfg, out, resume=resume, checkpoint_callback=save)
    for target in targets:
        if not (out / f"update_{target}" / "checkpoint.pt").exists():
            raise RuntimeError(f"Missing snapshot {target}")
    print(f"Complete: {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
