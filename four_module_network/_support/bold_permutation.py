"""Whole-session Freedman–Lane sensitivity analysis; no manuscript writes.

Null construction fits nuisance separately within train/test; neither test outcomes
nor test nuisance coefficients enter the predictive model fitted on training data.
Prepared design/response arrays are cached. Independent within-split permutations
move all time samples and response channels together. Fixed-design pseudoinverses
refit OLS exactly for every surrogate; sufficient statistics avoid large predictions.
This is approximate conditional inference, requiring exchangeable residual blocks.
"""

from pathlib import Path
import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
from threadpoolctl import threadpool_limits
from four_module_network._support import _bold as bold
from four_module_network._support import _figure6_analysis as analysis
from four_module_network._support import landmark_surprise as base

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/four_module_network/bold_session_permutation_30seeds"
PREVIOUS = ROOT / "artifacts/four_module_network/bold_normalization_corrected_30seeds"


def model_operator(x):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    keep = s > s[0] * 1e-9
    return (vt[keep].T / s[keep]) @ u[:, keep].T


def gain_from_coeff(y, design, gram, b0, bf):
    delta = bf - b0
    numerator = (2 * delta * (design.T @ y) - delta * (gram @ (bf + b0))).sum(0) / len(
        y
    )
    return numerator / y.var(0)


def permutations(xt, yt, xs, ys, columns, tested, n_permutations, rng):
    full = columns + [tested]
    tr = xt[..., full].reshape(-1, len(full))
    te = xs[..., full].reshape(-1, len(full))
    ytr, yte = yt.reshape(-1, yt.shape[-1]), ys.reshape(-1, ys.shape[-1])
    op0, opf = model_operator(tr[:, :-1]), model_operator(tr)
    optest = model_operator(te[:, :-1])
    gram = te.T @ te
    fitted_tr = (tr[:, :-1] @ (op0 @ ytr)).reshape(yt.shape)
    fitted_te = (te[:, :-1] @ (optest @ yte)).reshape(ys.shape)
    rtr, rte = yt - fitted_tr, ys - fitted_te

    def score(a, b):
        a, b = a.reshape(ytr.shape), b.reshape(yte.shape)
        b0 = np.vstack([op0 @ a, np.zeros((1, a.shape[-1]))])
        bf = opf @ a
        return gain_from_coeff(b, te, gram, b0, bf)

    observed = score(yt, ys)
    draws = np.empty((n_permutations, yt.shape[-1]))
    for k in range(n_permutations):
        draws[k] = score(
            fitted_tr + rtr[rng.permutation(len(yt))],
            fitted_te + rte[rng.permutation(len(ys))],
        )
    return observed, draws, (rtr, rte), (fitted_tr, fitted_te)


def cache(seed, folder):
    path = folder / "prepared.npz"
    metadata_path = folder / "prepared.json"
    if path.exists() and metadata_path.exists():
        return dict(np.load(path)), json.loads(metadata_path.read_text())
    net, cfg, models, checkpoint = base.load(seed)
    cfg.horizon = 180
    analysis.net = net
    data, extras, splits = {}, {}, []
    for i, (split, n, _) in enumerate(analysis.SPLITS):
        if split == "validation":
            continue
        draw_seed = bold.stream_seed(seed, i + 1)
        ev, checks = analysis.collect((cfg, *models), n, draw_seed)
        x, names, specs, _ = analysis.design(ev, cfg)
        y = np.stack(
            [ev[r + "__" + p] for p in analysis.PROXIES for r in analysis.REGIONS], -1
        )[:, 20:].astype(float)
        data[split] = x, y
        extras[split + "_gain"] = x[..., names.index("gain")].mean(1)
        splits.append(dict(split=split, n=n, seed=draw_seed, checks=checks))
        del ev
    z, diagnostics = bold.prepare(data, corrected=True, network_seed=seed)
    arrays = {
        **extras,
        "xt": z["train"][0],
        "yt": z["train"][1],
        "xs": z["test"][0],
        "ys": z["test"][1],
    }
    np.savez_compressed(path, **arrays)
    meta = dict(
        seed=seed,
        names=names,
        specs=specs,
        splits=splits,
        diagnostics=diagnostics,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )
    metadata_path.write_text(json.dumps(meta, indent=2))
    return arrays, meta


def run(seed, count):
    folder = OUT / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with (
        (folder / "run.log").open("a") as log,
        contextlib.redirect_stdout(log),
        threadpool_limits(limits=1),
    ):
        a, meta = cache(seed, folder)
        old = pd.read_csv(
            PREVIOUS / f"bold/seed_{seed}/bold_associations.csv"
        ).set_index(["signal", "proxy", "region"])
        assert (
            meta["checkpoint_sha256"]
            == json.loads(
                (PREVIOUS / f"bold/seed_{seed}/run_metadata.json").read_text()
            )["identity"]["checkpoint_sha256"]
        )
        rows, diagrows = [], []
        for i, signal in enumerate(analysis.SIGNALS):
            cols = [
                meta["names"].index(k) for k in meta["specs"][signal] if k != "task_box"
            ]
            idx = meta["names"].index(signal)
            observed, null, residuals, fitted = permutations(
                a["xt"],
                a["yt"],
                a["xs"],
                a["ys"],
                cols,
                idx,
                count,
                np.random.default_rng(bold.stream_seed(seed, 100 + i)),
            )
            np.savez_compressed(
                folder / f"{signal}_null.npz", observed=observed, null=null
            )
            for j, (proxy, region) in enumerate(
                (p, r) for p in analysis.PROXIES for r in analysis.REGIONS
            ):
                np.testing.assert_allclose(
                    observed[j],
                    old.loc[(signal, proxy, region), "incremental_r2"],
                    atol=1e-10,
                    rtol=1e-6,
                )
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
                        null_mean_mcse=sd / np.sqrt(count),
                        excess=observed[j] - mean,
                        permutation_p=(1 + np.sum(null[:, j] >= observed[j]))
                        / (count + 1),
                        n_permutations=count,
                    )
                )
                for split, res, fit in zip(["train", "test"], residuals, fitted):
                    energy = np.mean(res[..., j] ** 2, axis=1)
                    rho = spearmanr(energy, a[split + "_gain"]).statistic
                    diagrows.append(
                        dict(
                            seed=seed,
                            signal=signal,
                            proxy=proxy,
                            region=region,
                            split=split,
                            residual_energy_gain_spearman=rho,
                            residual_energy_p90_p10=np.quantile(energy, 0.9)
                            / np.quantile(energy, 0.1),
                        )
                    )
            print("finished", seed, signal, count, flush=True)
        pd.DataFrame(rows).to_csv(folder / "scores.csv", index=False)
        pd.DataFrame(diagrows).to_csv(
            folder / "exchangeability_diagnostics.csv", index=False
        )
        (folder / "complete.json").write_text(
            json.dumps(
                dict(
                    seed=seed,
                    permutations=count,
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                ),
                indent=2,
            )
        )
    return seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(18, 48)))
    p.add_argument("--permutations", type=int, default=200)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, s, args.permutations) for s in args.seeds]
        for future in as_completed(futures):
            print("Completed network", future.result(), flush=True)


if __name__ == "__main__":
    main()
