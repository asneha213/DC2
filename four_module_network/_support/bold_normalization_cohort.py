"""Fresh 30-network BOLD/landmark rerun, isolated from manuscript and old caches."""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import gc
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from four_module_network._support import _bold as bold
from four_module_network._support import _figure6_analysis as analysis
from four_module_network._support import landmark_surprise as landmark
from four_module_network._support import landmark_context as context

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/four_module_network/bold_normalization_corrected_30seeds"
SEEDS = list(range(18, 48))


def run_seed(seed):
    folder = OUT / "bold" / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with (
        (OUT / f"seed_{seed}.log").open("a") as log,
        contextlib.redirect_stdout(log),
        threadpool_limits(limits=1),
    ):
        checkpoint = landmark.SOURCE / f"seed_{seed}/update_{landmark.UPDATES}/checkpoint.pt"
        identity = dict(
            seed=seed,
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            code={
                name: hashlib.sha256(
                    (Path(__file__).parent / name).read_bytes()
                ).hexdigest()
                for name in [
                    "_bold.py",
                    "_figure6_analysis.py",
                    "bold_normalization_cohort.py",
                ]
            },
        )
        marker = folder / "complete.json"
        if not marker.exists() or json.loads(marker.read_text()) != identity:
            net, cfg, models, checkpoint = landmark.load(seed)
            cfg.horizon = 180
            analysis.net = net
            data, splits = {}, []
            for i, (split, n, _) in enumerate(analysis.SPLITS):
                if split == "validation":
                    continue  # BOLD OLS has no validation tuning; raw ridge fits are unchanged.
                draw_seed = bold.stream_seed(seed, i + 1)
                ev, checks = analysis.collect((cfg, *models), n, draw_seed)
                x, names, specs, _ = analysis.design(ev, cfg)
                y = np.stack(
                    [
                        ev[r + "__" + p]
                        for p in analysis.PROXIES
                        for r in analysis.REGIONS
                    ],
                    -1,
                )[:, 20:].astype(float)
                data[split] = x, y
                splits.append(dict(split=split, n=n, seed=draw_seed, checks=checks))
                del ev
                print("collected", seed, split, flush=True)
            frame, diagnostics = analysis.fit_bold(
                data, names, specs, corrected=True, network_seed=seed
            )
            frame.to_csv(folder / "bold_associations.csv", index=False)
            (folder / "run_metadata.json").write_text(
                json.dumps(
                    dict(identity=identity, splits=splits, diagnostics=diagnostics),
                    indent=2,
                )
            )
            marker.write_text(json.dumps(identity, indent=2))
            del data, models, x, y
            gc.collect()
        landmark.OUT = OUT / "landmark_surprise"
        context.OUT = OUT / "landmark_context"
        kwargs = dict(
            corrected=True,
            eval_seed=bold.stream_seed(seed, 21),
            assignment_seed=bold.stream_seed(seed, 22),
        )
        landmark.run_seed(seed, **kwargs)
        gc.collect()
        context.run_seed(seed, **kwargs)
        print("COMPLETE", seed, flush=True)
    return seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_seed, seed) for seed in SEEDS]
        for future in as_completed(futures):
            print("Completed network", future.result(), flush=True)


if __name__ == "__main__":
    main()
