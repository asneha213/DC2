"""Train one matched factorial condition; defaults reproduce manuscript training."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import pandas as pd
from threadpoolctl import threadpool_limits
from two_module_network._paths import ROOT
from two_module_network.configuration import training_settings
from two_module_network._support.factorial.training import CONDITIONS
from two_module_network._support.factorial.training import run


def main(argv=None, condition=None):
    p = argparse.ArgumentParser(description=__doc__)
    if condition is None:
        p.add_argument("--condition", choices=CONDITIONS, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--updates", type=int, default=550)
    p.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/two_module_factorial/training"
    )
    opts = p.parse_args(argv)
    condition = condition or opts.condition
    if min(opts.seed, opts.seeds, opts.updates) < 1:
        p.error("seed, seeds and updates must be positive")
    # Versioned settings reproduce the original protocol without a checkpoint.
    values = training_settings()
    values.update(updates=opts.updates, threads=1, print_every=25)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for seed in range(opts.seed, opts.seed + opts.seeds):
        out = opts.out / condition / f"seed_{seed}"
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Use a fresh output directory: {out}")
        out.mkdir(parents=True)
        args = SimpleNamespace(**{**values, "out": str(out), "regimes": [condition]})
        with threadpool_limits(limits=1):
            result, ckpt, history = run(condition, seed, args, torch.device("cpu"))
        torch.save(ckpt, out / "checkpoints" / f"{condition}_seed_{seed}_final.pt")
        pd.DataFrame(history).to_csv(out / "periodic_evaluation.csv", index=False)
        (out / "completed.json").write_text(
            json.dumps(
                dict(
                    condition=condition, seed=seed, updates=opts.updates, result=result
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
