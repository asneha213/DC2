"""Train and evaluate one or more control conditions with paired seeds."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .training import CONDITIONS, VERSION, build_runtime, evaluate_with_outcomes
from .._delays import scaled_communication_config


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=18)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument(
        "--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS)
    )
    p.add_argument("--out", type=Path, default=Path("artifacts/four_module_controls"))
    p.add_argument("--updates", type=int, default=1200)
    p.add_argument("--n-envs", type=int)
    p.add_argument("--horizon", type=int, default=180)
    p.add_argument("--eval-episodes", type=int, default=300)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--communication-delay-scale", type=int, default=2)
    args = p.parse_args(argv)
    if args.communication_delay_scale < 1:
        p.error("--communication-delay-scale must be >=1")
    if (
        min(args.seeds, args.updates, args.horizon, args.eval_episodes, args.threads)
        < 1
    ):
        p.error("Counts must be positive")
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(args.seed, args.seed + args.seeds):
        for condition in args.conditions:
            m = build_runtime(condition)
            out = args.out / condition / f"seed_{seed}"
            out.mkdir(parents=True, exist_ok=True)
            cfg = replace(
                m.Config(),
                seed=seed,
                updates=args.updates,
                horizon=args.horizon,
                rollout_len=args.horizon,
                eval_episodes=args.eval_episodes,
                device=args.device,
                out_dir=str(out),
            )
            if args.n_envs is not None:
                if args.n_envs < 1:
                    p.error("--n-envs must be positive")
                cfg = replace(cfg, n_envs=args.n_envs)
            cfg = scaled_communication_config(cfg, args.communication_delay_scale)
            identity = {
                "condition": condition,
                "version": VERSION,
                "config": asdict(cfg),
                "source_sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (
                        Path(m.__file__),
                        Path(__file__),
                        Path(__file__).with_name("training.py"),
                    )
                },
            }
            manifest = out / "run.json"
            if manifest.exists() and json.loads(manifest.read_text()) != identity:
                raise ValueError(
                    f"Incompatible run at {out}; use a different --out directory"
                )
            manifest.write_text(json.dumps(identity, indent=2) + "\n")
            m.DEVICE = torch.device(args.device)
            m.set_seed(seed)
            m.VIS_W, m.VIS_B = m.make_visual_detector_bank(cfg)
            print(f"\n=== {condition}, seed {seed} ===", flush=True)
            rep, bg, motor, _ = m.load_or_train_models(cfg, out)
            # Fixed environment seed seed+9000 for all conditions; no test selection.
            ev = evaluate_with_outcomes(m, rep, bg, motor, cfg)
            np.savez_compressed(out / "evaluation.npz", **ev)
            m.plot_behavior(ev, cfg, out)
            history = pd.read_csv(out / "bg_motor_training.csv")
            crossings = ev["transition_reward_site_crossing"].astype(bool)
            row = {
                "condition": condition,
                "seed": seed,
                "eval_final_distance": float(ev["transition_distance"][:, -1].mean()),
                "eval_environment_return": float(
                    ev["transition_environment_reward"].sum(1).mean()
                ),
                "eval_completion_rate": float(
                    ev["transition_end_crossed"][:, -1].mean()
                ),
                "eval_crossing_command": (
                    float(ev["transition_applied_action"][crossings].mean())
                    if crossings.any()
                    else None
                ),
                "eval_crossing_displacement": (
                    float(ev["transition_dx"][crossings].mean())
                    if crossings.any()
                    else None
                ),
                "eval_mean_issued_command": float(ev["action"].mean()),
                "eval_observed_reward_tags": float(
                    ev["transition_reward_event"].sum(1).mean()
                ),
                "last_training_return": float(history.iloc[-1]["mean_reward"]),
            }
            rows.append(row)
            (out / "complete.json").write_text(json.dumps(row, indent=2) + "\n")
            pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    print(f"\nResults: {args.out.resolve() / 'summary.csv'}")


if __name__ == "__main__":
    main()
