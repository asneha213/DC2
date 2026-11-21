"""Decode realized reward outcomes at environmental reward-site crossings.

Lag zero is the first recorded state update after the environmental transition
that crosses the site. Negative lags precede the outcome. The shared post-event
window is fixed before fitting, not optimized on held-out accuracy.
"""

# Reward-outcome classifier behind the reward row of Figure 5n.
# Align events to the first observation after an environmental crossing, then
# compare fixed lag/window representations. Entire sessions stay in one fold;
# ROC AUC describes delivery-vs-omission discrimination, not advance prediction.

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits

from four_module_network._paths import ROOT

SOURCE = ROOT / "results_four_module_hpc_module_only_seed18/figure5_evaluation"
OUT = SOURCE / "environment_reward_window"
REGIONS = ["VIS", "HPC", "BG", "MOTOR"]
COLORS = ["#2278b5", "#7c3aed", "#16803d", "#d97706"]
LAGS = [-4, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20]
CS = [0.001, 0.01, 0.1, 1.0]


# Balanced logistic regression pipeline with scaling learned inside each fold.
def decoder(c):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c,
            penalty="l2",
            solver="liblinear",
            class_weight="balanced",
            max_iter=2000,
            random_state=71,
        ),
    )


# Select regularization using training groups and predict only outer-test events.
def decode(x, y, groups, outer):
    p = np.full(len(y), np.nan)
    selections = []
    for f, (train, test) in enumerate(outer):
        assert not set(groups[train]) & set(groups[test])
        inner = list(
            StratifiedGroupKFold(3, shuffle=True, random_state=400 + f).split(
                x[train], y[train], groups[train]
            )
        )
        scores = []
        for c in CS:
            pp = np.zeros(len(train))
            for a, b in inner:
                fit = decoder(c).fit(x[train[a]], y[train[a]])
                pp[b] = fit.predict_proba(x[train[b]])[:, 1]
            scores.append(roc_auc_score(y[train], pp))
        c = CS[int(np.argmax(scores))]
        fit = decoder(c).fit(x[train], y[train])
        p[test] = fit.predict_proba(x[test])[:, 1]
        selections.append(dict(fold=f, C=c, inner_auc=max(scores)))
    assert np.isfinite(p).all()
    return p, selections


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    meta = json.loads((SOURCE / "methods.json").read_text())
    assert (
        hashlib.sha256(Path(meta["checkpoint"]).read_bytes()).hexdigest()
        == meta["checkpoint_sha256"]
    )
    cfg = torch.load(meta["checkpoint"], map_location="cpu", weights_only=False)[
        "config"
    ]
    ev = np.load(SOURCE / "evaluation.npz")
    d = ev["distance"]
    lap = cfg["corridor_len"] + cfg["blank_length_cm"]
    crossed = np.floor((d[:, 1:] - cfg["reward_pos"]) / lap) > np.floor(
        (d[:, :-1] - cfg["reward_pos"]) / lap
    )
    s, t = np.where(crossed)
    t = t + 1
    assert not np.any((ev["vis_reward_tag"][:, 1:] > 0) & ~crossed)
    valid = (t >= 6) & (t + 20 < d.shape[1])
    s, t = s[valid], t[valid]
    y = ev["vis_reward_tag"][s, t].astype(int)
    np.testing.assert_array_equal(ev["bg_reward_tag"][s, t + cfg["D_vb"]], y)
    outer = list(
        StratifiedGroupKFold(3, shuffle=True, random_state=714).split(
            np.zeros((len(y), 1)), y, s
        )
    )
    fold = np.empty(len(y), int)
    for f, (_, test) in enumerate(outer):
        fold[test] = f
    events = pd.DataFrame(
        dict(session=s, first_post_event_update=t, delivered=y, fold=fold)
    )
    events.to_csv(OUT / "events.csv", index=False)
    rng = np.random.default_rng(712)
    unique = np.unique(s)
    boot = []
    for _ in range(2000):
        ix = np.concatenate(
            [np.where(s == g)[0] for g in rng.choice(unique, len(unique), replace=True)]
        )
        if len(np.unique(y[ix])) == 2:
            boot.append(ix)
    rows = []
    tuning = []
    predictions = {}
    windows = {
        "Pre-event -6:-1": np.arange(-6, 0),
        "Post-event 0:5": np.arange(0, 6),
        "Post-event 0:10": np.arange(0, 11),
        "Post-event 0:20": np.arange(0, 21),
    }
    for region in REGIONS:
        for label, lags in list(windows.items()) + [
            (f"Lag {lag}", np.array([lag])) for lag in LAGS
        ]:
            x = (
                ev[region][s[:, None], t[:, None] + lags]
                .reshape(len(s), -1)
                .astype(float)
            )
            p, selected = decode(x, y, s, outer)
            predictions[region + " / " + label] = p
            auc = roc_auc_score(y, p)
            ba = balanced_accuracy_score(y, p >= 0.5)
            row = dict(
                region=region,
                window=label,
                auc=auc,
                balanced_accuracy=ba,
                n_events=len(y),
                n_delivered=int(y.sum()),
                n_omitted=int((1 - y).sum()),
            )
            if label in windows:
                vals = np.array(
                    [
                        [
                            roc_auc_score(y[ix], p[ix]),
                            balanced_accuracy_score(y[ix], p[ix] >= 0.5),
                        ]
                        for ix in boot
                    ]
                )
                for j, key in enumerate(["auc", "balanced_accuracy"]):
                    row[key + "_low"], row[key + "_high"] = np.quantile(
                        vals[:, j], [0.025, 0.975]
                    )
            rows.append(row)
            tuning.extend(dict(region=region, window=label, **a) for a in selected)
        print(
            region,
            [
                (r["window"], round(r["auc"], 3), round(r["balanced_accuracy"], 3))
                for r in rows
                if r["region"] == region and r["window"] in windows
            ],
            flush=True,
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(tuning).to_csv(OUT / "hyperparameters.csv", index=False)
    np.savez_compressed(
        OUT / "oof_predictions.npz", targets=y, sessions=s, folds=fold, **predictions
    )
    methods = dict(
        source=meta,
        alignment=__doc__,
        window_lags={k: v.tolist() for k, v in windows.items()},
        event_selection="All environmental site crossings with six pre-event and 21 post-event recorded states. Omitted events aligned to the same physical crossing; no arbitrary non-event frames.",
        target="Binary realized environmental delivery; reward probability 0.85; all regions share the identical target and event set.",
        decoding="Flattened hidden states across specified window; L2 logistic regression, training-only StandardScaler, balanced class weights. Three outer session-grouped folds; three inner session-grouped folds select C by AUC. All windows use identical outer folds. No test-set threshold tuning.",
        Cs=CS,
        uncertainty="2000 whole-session bootstrap draws of out-of-fold predictions. Conditional on one trained model and fitted CV predictors; not across training seeds.",
        delays={k: cfg[k] for k in ["D_vb", "D_bm", "D_mv", "D_mh", "D_vh", "D_hv"]},
        caveat="Time units are model steps, not milliseconds. Post-event decodability may reflect downstream behavioral effects; it is not evidence for a direct reward input or causal use. Pre-event decoding is a negative control.",
        n_sessions=len(unique),
        n_events=len(y),
        n_delivered=int(y.sum()),
        n_omitted=int((1 - y).sum()),
        evaluation_sha256=hashlib.sha256(
            (SOURCE / "evaluation.npz").read_bytes()
        ).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / "methods.json").write_text(json.dumps(methods, indent=2))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for j, (r, c) in enumerate(zip(REGIONS, COLORS)):
        a = (
            df[(df.region == r) & df.window.isin(windows)]
            .set_index("window")
            .loc[list(windows)]
        )
        xx = np.arange(len(windows)) + (j - 1.5) * 0.055
        axs[0].errorbar(
            xx,
            a.auc,
            yerr=[a.auc - a.auc_low, a.auc_high - a.auc],
            fmt="o-",
            capsize=3,
            color=c,
            label=r,
        )
        b = (
            df[(df.region == r) & df.window.str.startswith("Lag ")]
            .set_index("window")
            .loc[[f"Lag {l}" for l in LAGS]]
        )
        axs[1].plot(LAGS, b.auc, "o-", color=c, label=r, markersize=4)
    axs[0].set(
        xticks=range(4),
        xticklabels=[
            "Before\n−6 to −1",
            "After\n0 to 5",
            "After\n0 to 10",
            "After\n0 to 20",
        ],
        ylabel="Held-out ROC AUC",
        title="a  Decode outcome from an activity window",
    )
    axs[0].legend(frameon=False, ncol=2)
    axs[1].set(
        xlabel="State-update lag from first post-delivery update",
        ylabel="Held-out ROC AUC",
        title="b  Decode outcome from one update",
    )
    axs[1].axvline(0, color="gray", lw=1, alpha=0.6)
    for ax in axs:
        ax.axhline(0.5, color="black", ls="--", lw=1)
        ax.set_ylim(0.25, 1.03)
    fig.suptitle(
        f"Environmental reward: delivered versus omitted\n{len(y)} crossings, {len(unique)} held-out-session groups; one trained seed"
    )
    fig.savefig(OUT / "reward_window_decoding.png", dpi=180)
    fig.savefig(OUT / "reward_window_decoding.svg")
