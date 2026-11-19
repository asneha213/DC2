"""Compare neural decoding with strictly matched causal input histories.

Run ``python -m two_module_network.factorial.history_decoding`` from the root.
Replays the existing Figure 3 episodes/anchors and verifies neural states and
labels against saved samples. No checkpoint, manuscript, or existing result is
modified. Primary baseline: all inputs received since recurrent-state reset.
Sensitivity baseline: most recent 21 inputs. Motor histories contain the actual
received communication vectors, not simulator sensory observations or actions.
No-EC sensory histories have a zero EC slot. A full-history availability mask
encodes which lag slots precede reset, avoiding ambiguity with actual zeros.

All decoders use the existing nested ridge protocol (same outer/inner episode
splits, training-only scaling, alpha grid, and per-target validation). A dual
implementation avoids forming huge feature covariance matrices; its predictions
are checked against the original primal implementation on a small fixture.
"""

from collections import deque
from pathlib import Path
import json
import hashlib
import time
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from .._paths import ROOT
from .._evaluation import restore, VARIABLES, decode, digest
from .._statistics import standard, ALPHAS, score
from ..task import TaskConfig, TrackingTask

SOURCE = ROOT / "artifacts/two_module_factorial/figure3a_b/decoding"
OUT = ROOT / "artifacts/two_module_factorial/history_decoding"
CONDITIONS = [
    "prediction",
    "prediction_no_ec",
    "reconstruction_ec",
    "reconstruction_no_ec",
    "raw",
]
LABELS = [
    "Prediction + EC",
    "Prediction, no EC",
    "Reconstruction + EC",
    "Reconstruction, no EC",
    "Raw delayed state",
]
USE_EC = {
    "prediction": True,
    "prediction_no_ec": False,
    "reconstruction_ec": True,
    "reconstruction_no_ec": False,
    "raw": False,
}


class Ridge:
    """Algebraically identical ridge; use the smaller of sample/feature Gram matrices."""

    def __init__(self, x, train, test):
        self.train = train
        mu, sd = standard(x[train])
        xt = (x[train] - mu) / sd
        self.xv = (x[test] - mu) / sd
        self.xt = xt
        self.dual = xt.shape[1] > len(train)
        gram = xt @ xt.T if self.dual else xt.T @ xt
        eig, self.vec = np.linalg.eigh(gram)
        self.eig = np.maximum(eig, 0)

    def predictions(self, y):
        mu, sd = standard(y[self.train])
        z = (y[self.train] - mu) / sd
        rhs = self.vec.T @ (z if self.dual else self.xt.T @ z)
        left = self.xv @ self.xt.T @ self.vec if self.dual else self.xv @ self.vec
        return [
            ((left @ (rhs / (self.eig[:, None] + alpha))) * sd + mu) for alpha in ALPHAS
        ]


def fit(x, y, folds):
    pred = np.empty_like(y)
    params = []
    for fold, (train, test) in enumerate(folds):
        iv = train[::4]
        it = np.setdiff1d(train, iv)
        inner = Ridge(x, it, iv).predictions(y)
        best = np.stack([((y[iv] - p) ** 2).mean(0) for p in inner]).argmin(0)
        outer = Ridge(x, train, test).predictions(y)
        for j, alpha in enumerate(best):
            pred[test, j] = outer[alpha][:, j]
        params += [
            dict(fold=fold, variable=v, alpha=float(ALPHAS[best[j]]))
            for j, v in enumerate(VARIABLES)
        ]
    return pred, params


@torch.no_grad()
def sample(a, b, c, environment_seed, anchors):
    n = len(anchors)
    length = 108
    env = TrackingTask(
        TaskConfig(**c["args"]["task_config_values"]), n, environment_seed
    )
    q = deque([torch.zeros(n, b.gru.input_size) for _ in range(2)], maxlen=2)
    ha = torch.zeros(n, 64)
    hb = torch.zeros(n, 64)
    streams = {"hB": []}
    histories = {"hB": np.zeros((n, length, b.gru.input_size), dtype=np.float32)}
    hidden = {"hB": np.empty((n, 64))}
    if a is not None:
        streams["hA"] = []
        histories["hA"] = np.zeros((n, length, 3), dtype=np.float32)
        hidden["hA"] = np.empty((n, 64))
    observed = np.empty((n, len(VARIABLES)))
    for t in range(env.config.horizon):
        sensory, ec = env.observe()
        sensed = torch.tensor(sensory, dtype=torch.float32)
        if a is not None:
            command = ec if USE_EC[c["regime"]] else np.zeros_like(ec)
            inp = torch.cat(
                [sensed, torch.tensor(command, dtype=torch.float32)[:, None]], 1
            )
            streams["hA"].append(inp.numpy().copy())
            ha, _, msg = a(inp, ha)
        else:
            msg = sensed
        streams["hB"].append(q[0].numpy().copy())
        mu, _, _, hb = b(q[0], hb)
        nominal = torch.tanh(mu)[:, 0].numpy()
        actual = env.step(nominal)
        chosen = np.flatnonzero(anchors == t)
        if len(chosen):
            signed = env.x[:, t] - env.target[:, t]
            labels = np.column_stack(
                [
                    env.x[:, t],
                    actual,
                    np.abs(signed),
                    env.target[:, t],
                    signed,
                    nominal,
                    env.applied[:, t],
                    env.probes[:, t],
                    env.x[:, t - 3],
                    env.x[:, t - 5],
                    ec,
                ]
            )
            observed[chosen] = labels[chosen]
            hidden["hB"][chosen] = hb.numpy()[chosen]
            if a is not None:
                hidden["hA"][chosen] = ha.numpy()[chosen]
            for pop in streams:
                # Lag zero is first. Full histories include time zero and all
                # initial zero communication packets that the motor received.
                histories[pop][chosen, : t + 1] = np.stack(streams[pop], 1)[
                    chosen, ::-1
                ]
        q.append(msg)
    return histories, hidden, observed


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    # Both algebra branches must match the existing decoder, including selected alpha.
    rng = np.random.default_rng(171)
    y = rng.normal(size=(90, len(VARIABLES)))
    folds = [
        (np.flatnonzero(np.arange(90) % 3 != f), np.flatnonzero(np.arange(90) % 3 == f))
        for f in range(3)
    ]
    for dim in [13, 100]:
        x = rng.normal(size=(90, dim))
        p, alpha = fit(x, y, folds)
        old, oldalpha = decode(x, y, folds)
        np.testing.assert_allclose(p, old, atol=1e-8, rtol=1e-8)
        assert alpha == oldalpha
    for condition in CONDITIONS:
        for seed in range(1, 11):
            dest = OUT / f"{condition}_seed_{seed}"
            dest.mkdir(exist_ok=True)
            if (dest / "complete.json").exists():
                continue
            began = time.time()
            src = SOURCE / f"{condition}_seed_{seed}"
            provenance = json.loads((src / "methods.json").read_text())
            a, b, c = restore(provenance["checkpoint"])
            assert c["regime"] == condition
            sampling = pd.read_csv(src / "sampling.csv")
            saved = np.load(src / "sampled_data.npz")
            histories = {}
            hidden = {}
            ys = []
            for envseed, rows in sampling.groupby("environment_seed", sort=False):
                assert np.array_equal(rows.episode_within_batch, np.arange(192))
                h, states, y = sample(
                    a, b, c, int(envseed), rows.anchor.to_numpy(dtype=int)
                )
                ys.append(y)
                for pop in h:
                    histories.setdefault(pop, []).append(h[pop])
                    hidden.setdefault(pop, []).append(states[pop])
            y = np.concatenate(ys)
            np.testing.assert_array_equal(y, saved["observed"])
            folds = [
                (
                    np.flatnonzero(sampling.test_fold.to_numpy() != f),
                    np.flatnonzero(sampling.test_fold.to_numpy() == f),
                )
                for f in range(3)
            ]
            rows = []
            predictions = {"observed": y}
            parameters = []
            for pop in histories:
                state = np.concatenate(hidden[pop])
                np.testing.assert_array_equal(state, saved[pop])
                h = np.concatenate(histories[pop])
                mask = (
                    np.arange(108)[None, :] <= sampling.anchor.to_numpy()[:, None]
                ).astype(float)
                features = {
                    "neural": state,
                    "history_21": h[:, :21].reshape(len(y), -1),
                    "history_full": np.column_stack([h.reshape(len(y), -1), mask]),
                }
                for representation, x in features.items():
                    pred, alpha = fit(x, y, folds)
                    if representation == "neural":
                        old = np.load(src / "held_out_predictions.npz")[pop]
                        np.testing.assert_allclose(pred, old, atol=1e-8, rtol=1e-8)
                    predictions[f"{pop}_{representation}"] = pred
                    r2 = score(y[:, None], pred[:, None])
                    rows += [
                        dict(
                            condition=condition,
                            seed=seed,
                            population=pop,
                            representation=representation,
                            variable=v,
                            r2=float(r2[j]),
                            n_features=x.shape[1],
                        )
                        for j, v in enumerate(VARIABLES)
                    ]
                    parameters += [
                        dict(population=pop, representation=representation, **row)
                        for row in alpha
                    ]
            pd.DataFrame(rows).to_csv(dest / "scores.csv", index=False)
            pd.DataFrame(parameters).to_csv(dest / "penalties.csv", index=False)
            np.savez_compressed(dest / "held_out_predictions.npz", **predictions)
            (dest / "complete.json").write_text(
                json.dumps(
                    {
                        "checkpoint": provenance["checkpoint"],
                        "checkpoint_sha256": digest(provenance["checkpoint"]),
                        "sampling_sha256": digest(src / "sampling.csv"),
                        "source_sha256": digest(__file__),
                        "exact_replay": True,
                        "neural_decoding_reproduced": True,
                        "seconds": time.time() - began,
                    },
                    indent=2,
                )
            )
            print(
                f"{condition} seed {seed}: verified replay and decoders, {time.time() - began:.1f}s",
                flush=True,
            )
    summarize()


def summarize():
    frames = [
        pd.read_csv(OUT / f"{c}_seed_{seed}/scores.csv")
        for c in CONDITIONS
        for seed in range(1, 11)
    ]
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(OUT / "scores_by_seed.csv", index=False)
    existing = pd.read_csv(SOURCE / "decoding_by_seed.csv")
    existing = existing[
        existing.population.isin(["sensory_history", "sensory_ec_history"])
    ].copy()
    existing["information_status"] = np.where(
        existing.population.eq("sensory_history"),
        "Sensory-time observation-only baseline; restricted for EC sensory networks; not a matched motor baseline.",
        "Sensory-time observation plus actual EC history; privileged for no-EC conditions; not a matched motor baseline.",
    )
    existing.to_csv(OUT / "existing_history_baselines_annotated.csv", index=False)

    wide = data.pivot(
        index=["condition", "seed", "population", "variable"],
        columns="representation",
        values="r2",
    ).reset_index()
    for window in ["21", "full"]:
        wide[f"delta_{window}"] = wide.neural - wide[f"history_{window}"]
    wide.to_csv(OUT / "paired_differences_by_seed.csv", index=False)
    rows = []
    rng = np.random.default_rng(20261111)
    for keys, g in wide.groupby(["condition", "population", "variable"]):
        for metric in [
            "neural",
            "history_21",
            "history_full",
            "delta_21",
            "delta_full",
        ]:
            v = g.sort_values("seed")[metric].to_numpy()
            assert len(v) == 10
            boot = v[rng.integers(10, size=(20000, 10))].mean(1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append(
                dict(
                    condition=keys[0],
                    population=keys[1],
                    variable=keys[2],
                    metric=metric,
                    mean=v.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    n_seeds=10,
                )
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    summary[summary.variable.eq("current_state")].pivot(
        index=["condition", "population"], columns="metric", values="mean"
    ).to_csv(OUT / "current_state_table.csv")
    (OUT / "methods.json").write_text(
        json.dumps(
            {
                "conditions": CONDITIONS,
                "seeds": list(range(1, 11)),
                "episodes_per_model": 1536,
                "anchor": "One per episode; original Figure 3 anchors 40–107",
                "targets": VARIABLES,
                "primary": "All actually received module inputs from time zero through anchor, lag-aligned with zero padding and a history-availability mask",
                "sensitivity": "21 most recent actually received module inputs; no unavailable EC supplied",
                "motor_information": "Actual received delayed communication vectors; no direct simulator state, EC, motor output or reward input added",
                "protocol": "Same 3 outer folds, inner train[::4] validation, training-only normalization, per-target alpha selection, and pooled out-of-fold R2 as Figure 3",
                "alphas": ALPHAS.tolist(),
                "uncertainty": "20,000 paired training-seed bootstrap resamples; pointwise 95% percentile intervals; descriptive, no multiple-comparison significance claims",
                "interpretation": "Linear accessibility and compression, not additional information. Hidden states are nonlinear functions of full input history. Finite windows differ in memory and full-history ridge may be sample-limited. Motor history is learned communicated input, not a model-free environmental baseline.",
            },
            indent=2,
        )
    )
    plot(summary)


def plot(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(13, 8.5), gridspec_kw={"width_ratios": [1.3, 1]}
    )
    fig.subplots_adjust(
        left=0.08, right=0.98, bottom=0.16, top=0.86, wspace=0.27, hspace=0.45
    )
    colors = ["#007e9c", "#d58929", "#8856a7"]
    for row, pop in enumerate(["hA", "hB"]):
        for col, metrics in enumerate(
            [["neural", "history_full", "history_21"], ["delta_full"]]
        ):
            ax = axes[row, col]
            for i, c in enumerate(CONDITIONS):
                for j, metric in enumerate(metrics):
                    z = summary[
                        (summary.condition == c)
                        & (summary.population == pop)
                        & (summary.variable == "current_state")
                        & (summary.metric == metric)
                    ]
                    if z.empty:
                        continue
                    z = z.iloc[0]
                    x = i + (j - 1) * 0.22 if col == 0 else i
                    ax.errorbar(
                        x,
                        z["mean"],
                        yerr=[[z["mean"] - z.ci_low], [z.ci_high - z["mean"]]],
                        fmt="o",
                        color=colors[j] if col == 0 else "#34495e",
                        capsize=3,
                        label={
                            "neural": "Neural activity",
                            "history_full": "Full received-input history",
                            "history_21": "21-step received-input history",
                        }.get(metric)
                        if i == 0
                        else None,
                    )
            ax.axhline(0, color=".6", ls="--", lw=0.8)
            ax.set(
                xlim=(-0.6, 4.6),
                xticks=range(5),
                xticklabels=["P+EC", "P−EC", "Rec+EC", "Rec−EC", "Raw"],
                ylabel=("Sensory" if row == 0 else "Motor")
                + (" current-state R²" if col == 0 else " ΔR² (neural − full history)"),
            )
            if row == 0:
                ax.set_title(
                    "Matched current-state decoding"
                    if col == 0
                    else "Linear accessibility relative to input history"
                )
            if row == 0:
                ax.text(
                    4,
                    0.02 if col == 0 else -0.20,
                    "No sensory\nnetwork",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=".4",
                )
            if row == 0 and col == 0:
                ax.legend(fontsize=9, loc="lower left")
    fig.suptitle(
        "Neural representations versus their available input histories",
        fontsize=16,
        y=0.96,
    )
    fig.text(
        0.5,
        0.04,
        "10 trained seeds per condition · identical episodes, folds and nested ridge protocol\nPoints: mean; bars: pointwise 95% seed-bootstrap CI. Positive ΔR² means better linear accessibility, not new information.",
        ha="center",
        fontsize=10,
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"current_state_history_comparison.{ext}", dpi=180)
    plt.close(fig)
    # Complete target comparison, including the six targets currently plotted in Figure 3.
    targets = [
        "current_state",
        "delayed_state_3",
        "delayed_state_5",
        "nominal_command",
        "issued_command",
        "absolute_tracking_error",
        "target_state",
    ]
    labels = [
        "Current state",
        "State t−3",
        "State t−5",
        "Nominal command",
        "Issued command",
        "Absolute error",
        "Current target",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.subplots_adjust(left=0.15, right=0.94, bottom=0.30, top=0.85, wspace=0.75)
    for ax, pop in zip(axes, ["hA", "hB"]):
        cs = CONDITIONS[:-1] if pop == "hA" else CONDITIONS
        matrix = np.array(
            [
                [
                    summary.loc[
                        (summary.condition == c)
                        & (summary.population == pop)
                        & (summary.variable == v)
                        & (summary.metric == "delta_full"),
                        "mean",
                    ].iloc[0]
                    for v in targets
                ]
                for c in cs
            ]
        )
        im = ax.imshow(matrix, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
        ax.set(
            xticks=range(len(targets)),
            xticklabels=labels,
            yticks=range(len(cs)),
            yticklabels=[LABELS[CONDITIONS.index(c)] for c in cs],
            title=("Sensory" if pop == "hA" else "Motor"),
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        for i in range(len(cs)):
            for j in range(len(targets)):
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if abs(matrix[i, j]) > 0.6 else "black",
                )
    fig.colorbar(im, ax=axes, shrink=0.7, label="Mean ΔR²: neural − full history")
    fig.suptitle("Matched-history comparison across decoding targets", fontsize=15)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"all_targets_history_comparison.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
