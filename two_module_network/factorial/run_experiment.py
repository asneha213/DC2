"""Train all thirty new models with bounded CPU concurrency and per-job logs.

The existing prediction+EC checkpoints supply the fourth cell; regression tests
verify that its training loop is unchanged. Completed jobs are never overwritten.
A partial job causes an explicit error rather than silently resuming optimizers.
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .._paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/two_module_factorial"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    args.out = args.out.resolve()
    logs = args.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )

    def job(condition, seed):
        dest = args.out / "training" / condition / f"seed_{seed}"
        completed = dest / "completed.json"
        if completed.exists():
            metadata = json.loads(completed.read_text())
            if metadata["updates"] != 550:
                raise ValueError(f"Incomplete training count: {completed}")
            return dict(condition=condition, seed=seed, reused=True)
        start = time.time()
        with (logs / f"{condition}_{seed}.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "two_module_network.factorial.train",
                    "--condition",
                    condition,
                    "--seed",
                    str(seed),
                    "--seeds",
                    "1",
                    "--out",
                    str(args.out / "training"),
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

    jobs = [
        (c, s)
        for s in range(1, 11)
        for c in ("prediction_no_ec", "reconstruction_ec", "reconstruction_no_ec")
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(job, *j) for j in jobs]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]
    (args.out / "training_jobs.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
