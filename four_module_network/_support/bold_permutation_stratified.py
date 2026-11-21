"""Gain-quartile sensitivity for the whole-session residual permutation."""

import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from four_module_network._support.bold_permutation import OUT
from four_module_network._support.bold_permutation import permutations
from four_module_network._support.bold_permutation import cache
from four_module_network._support import _bold as bold
from four_module_network._support import _figure6_analysis as analysis


class WithinGain:
    def __init__(self, train_gain, test_gain, seed):
        self.rng = np.random.default_rng(seed)
        self.groups = {}
        for gain in [train_gain, test_gain]:
            edges = np.quantile(gain, [0.25, 0.5, 0.75])
            self.groups[len(gain)] = np.searchsorted(edges, gain)

    def permutation(self, n):
        result = np.arange(n)
        groups = self.groups[n]
        for group in np.unique(groups):
            ids = np.flatnonzero(groups == group)
            result[ids] = self.rng.permutation(ids)
        return result


def run(seed):
    folder = OUT / f"seed_{seed}"
    with (
        (folder / "stratified.log").open("w") as log,
        contextlib.redirect_stdout(log),
        threadpool_limits(limits=1),
    ):
        a, meta = cache(seed, folder)
        rows = []
        for i, signal in enumerate(analysis.SIGNALS):
            cols = [
                meta["names"].index(k) for k in meta["specs"][signal] if k != "task_box"
            ]
            observed, null, _, _ = permutations(
                a["xt"],
                a["yt"],
                a["xs"],
                a["ys"],
                cols,
                meta["names"].index(signal),
                200,
                WithinGain(
                    a["train_gain"], a["test_gain"], bold.stream_seed(seed, 200 + i)
                ),
            )
            np.savez_compressed(
                folder / f"{signal}_stratified_null.npz", observed=observed, null=null
            )
            for j, (proxy, region) in enumerate(
                (p, r) for p in analysis.PROXIES for r in analysis.REGIONS
            ):
                mean, sd = null[:, j].mean(), null[:, j].std(ddof=1)
                rows.append(
                    dict(
                        seed=seed,
                        signal=signal,
                        proxy=proxy,
                        region=region,
                        observed=observed[j],
                        null_mean=mean,
                        null_sd=sd,
                        null_mean_mcse=sd / np.sqrt(200),
                        excess=observed[j] - mean,
                        permutation_p=(1 + np.sum(null[:, j] >= observed[j])) / 201,
                        n_permutations=200,
                    )
                )
        pd.DataFrame(rows).to_csv(folder / "stratified_scores.csv", index=False)
    return seed


def main():
    with ProcessPoolExecutor(max_workers=2) as pool:
        for f in as_completed([pool.submit(run, s) for s in range(18, 48)]):
            print("Stratified network", f.result(), flush=True)


if __name__ == "__main__":
    main()
