"""Run the five learned tracking conditions for a longer, matched training budget.

Run from the repository root. Defaults: 2,200 updates, ten seeds per condition,
four CPU workers. Old manuscript results are never overwritten. Training starts
from the original seeded initialization because old checkpoints lack Adam state.
The unchanged first 550 updates must reproduce the old selected weights exactly.
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from two_module_network._paths import ROOT
from two_module_network.configuration import training_settings

CONDITIONS = (
    "prediction_ec",
    "prediction_no_ec",
    "reconstruction_ec",
    "reconstruction_no_ec",
    "raw",
)
DEFAULT_OUT = ROOT / "artifacts/two_module_factorial_long_2200"


def train_one(opts):
    """One isolated process owns its RNG, models, optimizers, and output folder."""
    import torch
    from threadpoolctl import threadpool_limits
    from two_module_network._support.factorial.training import run as factorial_run
    from two_module_network.dc2 import run as original_run

    out = opts.out / "training" / opts.condition / f"seed_{opts.seed}"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Partial/existing run: {out}. Use a fresh --out.")
    out.mkdir(parents=True, exist_ok=True)
    # Versioned settings reproduce the original protocol without a checkpoint.
    values = training_settings()
    values.update(
        updates=opts.updates,
        out=str(out),
        threads=1,
        print_every=25,
        regimes=[opts.condition],
        long_run_logging=True,
        audit_original_550=getattr(opts, "audit_original_550", True),
    )
    args = SimpleNamespace(**values)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    trainer = original_run if opts.condition == "raw" else factorial_run
    with threadpool_limits(limits=1):
        result, final, history = trainer(
            opts.condition, opts.seed, args, torch.device("cpu")
        )
    torch.save(final, out / f"checkpoints/{opts.condition}_seed_{opts.seed}_final.pt")
    (out / "completed.json").write_text(
        json.dumps(
            dict(
                condition=opts.condition,
                seed=opts.seed,
                updates=opts.updates,
                result=result,
            ),
            indent=2,
        )
    )


def plot_curves(out, seeds=None, destination=None):
    """Plot validation means and individual seeds, never test-selected curves."""
    import numpy as np
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = []
    for path in sorted((out / "training").glob("*/seed_*/periodic_evaluation.csv")):
        if seeds is None or int(path.parent.name.split("_")[-1]) in seeds:
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(f"No learning curves in {out}")
    out = destination or out
    out.mkdir(parents=True, exist_ok=True)
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(out / "learning_curves.csv", index=False)
    fig, axes = plt.subplots(2, 5, figsize=(17, 6), sharex=True)
    for column, condition in enumerate(CONDITIONS):
        subset = data[data.regime == condition]
        for row, metric in enumerate(("true_mae", "local_loss")):
            ax = axes[row, column]
            for seed, frame in subset.groupby("seed"):
                ax.plot(
                    frame["update"],
                    frame[metric],
                    lw=0.7,
                    alpha=0.55,
                    color=plt.get_cmap("tab10")(int(seed) - 1),
                )
            mean = subset.groupby("update")[metric].mean()
            if mean.notna().any():
                ax.plot(mean.index, mean.values, color="black", lw=2)
            elif condition == "raw" and row == 1:
                ax.text(
                    0.5, 0.5, "No sensory module", ha="center", transform=ax.transAxes
                )
            ax.axvline(550, color="gray", ls="--", lw=1)
            if row == 0:
                ax.set_title(condition.replace("_", " "))
            else:
                ax.set_xlabel("Training update")
            if column == 0:
                ax.set_ylabel("Validation MAE" if row == 0 else "Sensory training loss")
    fig.suptitle(
        "Individual seeds and mean (black); dashed line: original 550-update budget"
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"learning_curves.{ext}", dpi=180)
    plt.close(fig)
    selected = data.loc[
        data.groupby(["regime", "seed"]).true_mae.idxmin(),
        ["regime", "seed", "update", "true_mae"],
    ]
    selected.to_csv(out / "selected_validation_by_seed.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--updates", type=int, default=2200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--plot-only", action="store_true")
    # Internal options also allow a single condition/seed run for debugging.
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--seed", type=int, default=1)
    opts = parser.parse_args()
    opts.out = opts.out.resolve()
    if opts.updates <= 550 or not 1 <= opts.seeds <= 10 or opts.workers < 1:
        parser.error("Require updates > 550, 1–10 seeds, and workers >= 1")
    if opts.plot_only:
        plot_curves(opts.out)
        return
    if opts.condition:
        if not 1 <= opts.seed <= 10:
            parser.error("seed must be 1–10")
        train_one(opts)
        return
    opts.out.mkdir(parents=True, exist_ok=True)
    logs = opts.out / "logs"
    logs.mkdir(exist_ok=True)
    settings = dict(
        updates=opts.updates,
        seeds=opts.seeds,
        conditions=CONDITIONS,
        initialization="Original seed, fresh optimizers; continuous training",
        validation="Original fixed validation set and interval",
        original_budget=550,
        manuscript_modified=False,
    )
    manifest = opts.out / "experiment.json"
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(
        json.dumps(settings)
    ):
        raise ValueError("Existing output has a different experiment configuration")
    manifest.write_text(json.dumps(settings, indent=2))
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )

    def job(condition, seed):
        dest = opts.out / "training" / condition / f"seed_{seed}"
        done = dest / "completed.json"
        if done.exists():
            info = json.loads(done.read_text())
            if info["updates"] != opts.updates:
                raise ValueError(f"Budget mismatch: {done}")
            return dict(condition=condition, seed=seed, reused=True)
        if dest.exists() and any(dest.iterdir()):
            raise FileExistsError(f"Partial run retained at {dest}; use a fresh --out")
        start = time.time()
        logpath = logs / f"{condition}_{seed}.log"
        with logpath.open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "two_module_network._support.factorial.run_longer",
                    "--condition",
                    condition,
                    "--seed",
                    str(seed),
                    "--updates",
                    str(opts.updates),
                    "--out",
                    str(opts.out),
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        result = dict(condition=condition, seed=seed, seconds=time.time() - start)
        print(json.dumps(result), flush=True)
        return result

    jobs = [(c, s) for s in range(1, opts.seeds + 1) for c in CONDITIONS]
    with concurrent.futures.ThreadPoolExecutor(max_workers=opts.workers) as pool:
        results = list(pool.map(lambda pair: job(*pair), jobs))
    (opts.out / "training_jobs.json").write_text(json.dumps(results, indent=2))
    plot_curves(opts.out)
    print(f"Finished. Learning curves and checkpoints: {opts.out}", flush=True)


if __name__ == "__main__":
    main()
