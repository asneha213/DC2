"""Resume both permutation analyses with bounded disk use.

Retains seed18 matrices for auditing, releases only this analysis's temporary
matrix caches after both sets of null draws have been saved. All raw null draws,
summary tables, random-stream and checkpoint metadata remain available.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from four_module_network._support.bold_permutation import OUT
from four_module_network._support.bold_permutation import run
from four_module_network._support.bold_permutation_stratified import run as stratified


def finish(seed, retain_cache=False):
    folder = OUT / f"seed_{seed}"
    if not (folder / "complete.json").exists():
        run(seed, 200)
    if not (folder / "stratified_scores.csv").exists():
        stratified(seed)
    if seed != 18 and not retain_cache:
        (folder / "prepared.npz").unlink(missing_ok=True)
    return seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--retain-cache", action="store_true")
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed(
            [pool.submit(finish, s, args.retain_cache) for s in range(18, 48)]
        ):
            print("Both analyses complete", f.result(), flush=True)


if __name__ == "__main__":
    main()
