"""Session-held-out population decoding beyond time-only means for Figure 5h.

All seven variables use squared-error skill relative to a training-session time
baseline (Brier skill for binary reward delivery). No random frame splits.
Ridge tuning uses inner held-out sessions; confidence intervals resample whole
sessions, and controls permute whole predicted trajectories within held-out folds.
Temporal correlations remain in the data but never cross train/test boundaries
or count as independent replicates. Intervals describe evaluation sessions for
one trained seed, not variability across independently trained models.
"""

# Population decoder used in Figure 5n (legacy heading below says Figure 5h).
# Fit neural activity -> task variable on held-out sessions. The public figure
# uses the six continuous-variable skills; reward-outcome AUC comes separately
# from _reward.py. The BG-received-tag decoder remains a diagnostic output.
# Training-time means and scaling never use held-out sessions.

from pathlib import Path
import hashlib, json
import torch
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from four_module_network import tdas as m

from four_module_network._paths import ROOT

SOURCE = ROOT / "results_four_module_hpc_module_only_seed18/figure5_evaluation"
OUT = SOURCE / "population_decoding"
NAMES = [
    "Position",
    "Wheel velocity",
    "Wheel distance",
    "Reward received (BG)",
    "Reward proximity",
    "Landmark A",
    "Landmark B",
]
REGIONS = ["VIS", "HPC", "BG", "MOTOR"]


# Center by training-session time means, then fit ridge to residual variation.
# Return predictions and the time-only baseline on the original response scale.
def fit(x, y, mask, train, penalty):
    weights = mask[train, :, None]
    count = weights.sum(0).clip(1)
    xm = (x[train] * weights).sum(0) / count
    ym = (y[train] * weights).sum(0) / count
    supported = count[:, 0] >= 10
    valid = mask[train] & supported
    xr, yr = x - xm, y - ym
    scaler = StandardScaler().fit(xr[train][valid])
    scale_y = yr[train][valid].std(0).clip(1e-8)
    reg = Ridge(alpha=penalty * valid.sum()).fit(
        scaler.transform(xr[train][valid]), yr[train][valid] / scale_y
    )
    pred = (
        reg.predict(scaler.transform(xr.reshape(-1, x.shape[-1]))).reshape(y.shape)
        * scale_y
        + ym
    )
    return pred, np.broadcast_to(ym, y.shape), supported, scale_y


# Return squared-error sums per session so bootstrap resamples keep time intact.
def errors(y, pred, base, mask):
    return (((y - pred) ** 2) * mask[..., None]).sum(1), (
        ((y - base) ** 2) * mask[..., None]
    ).sum(1)


def run():
    global m
    OUT.mkdir(exist_ok=True, parents=True)
    meta = json.loads((SOURCE / "methods.json").read_text())
    assert (
        hashlib.sha256(Path(meta["checkpoint"]).read_bytes()).hexdigest()
        == meta["checkpoint_sha256"]
    )
    assert (
        hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
        == meta["source_sha256"]
    )
    checkpoint = torch.load(meta["checkpoint"], map_location="cpu", weights_only=False)
    if checkpoint.get("training_signature", {}).get("hpc_input_ablation"):
        from four_module_network._support.hpc_input_ablation import training_runtime

        m = training_runtime(checkpoint["training_signature"]["hpc_input_ablation"])
    ck = m.config_from_checkpoint(checkpoint)
    assert m._cache_matches(checkpoint, ck)
    ev = np.load(SOURCE / "evaluation.npz")
    pos = ev["pos"]
    y = np.stack(
        [
            pos,
            ev["speed"],
            ev["wheel_distance"],
            ev["bg_reward_tag"],
            ev["reward_proximity"],
            m.nearest_signed_distance(pos.reshape(-1), ck.A_positions).reshape(
                pos.shape
            ),
            m.nearest_signed_distance(pos.reshape(-1), ck.B_positions).reshape(
                pos.shape
            ),
        ],
        -1,
    ).astype(float)
    # Use one explicit receiver clock for all modules.
    np.testing.assert_array_equal(
        ev["bg_reward_tag"][:, ck.D_vb :], ev["vis_reward_tag"][:, : -ck.D_vb]
    )
    mask = pos < ck.corridor_len
    n = len(pos)
    rng = np.random.default_rng(meta["seed"] + 810_000)
    folds = np.empty(n, int)
    folds[rng.permutation(n)] = np.arange(n) % 3
    bootstrap = rng.integers(n, size=(2000, n))
    rows, search, session_rows = [], [], []
    for region in REGIONS:
        x = ev[region].astype(float)
        full, baseline = np.zeros_like(y), np.zeros_like(y)
        testmask = np.zeros_like(mask)
        controls = np.zeros((20, n, y.shape[-1]))
        for fold in range(3):
            train, test = np.where(folds != fold)[0], np.where(folds == fold)[0]
            inner_test = train[::4]
            inner_train = np.setdiff1d(train, inner_test)
            assert not set(train) & set(test)
            losses = []
            penalties = [0.001, 0.01, 0.1]
            for penalty in penalties:
                pred, base, supported, scale = fit(x, y, mask, inner_train, penalty)
                valid = mask[inner_test] & supported
                loss = (
                    (((pred[inner_test] - y[inner_test]) / scale) ** 2)[valid]
                ).mean(0)
                losses.append(loss)
                for j, variable in enumerate(NAMES):
                    search.append(
                        dict(
                            region=region,
                            variable=variable,
                            fold=fold,
                            penalty=penalty,
                            inner_loss=loss[j],
                        )
                    )
            choices = np.argmin(losses, axis=0)
            for pi, penalty in enumerate(penalties):
                columns = np.where(choices == pi)[0]
                if not len(columns):
                    continue
                pred, base, supported, _ = fit(x, y, mask, train, penalty)
                for j in columns:
                    full[test, :, j], baseline[test, :, j] = (
                        pred[test, :, j],
                        base[test, :, j],
                    )
                testmask[test] = mask[test] & supported
            for repeat in range(20):
                # Permute complete held-out trajectories, not individual frames.
                perm = rng.permutation(test)
                controls[repeat, test], _ = errors(
                    y[test], full[perm], baseline[test], testmask[test]
                )
        sse, null = errors(y, full, baseline, testmask)
        denominator = np.where(null.sum(0) > 0, null.sum(0), np.nan)
        skill = 1 - sse.sum(0) / denominator
        boot_denominator = null[bootstrap].sum(1)
        boot = 1 - sse[bootstrap].sum(1) / np.where(
            boot_denominator > 0, boot_denominator, np.nan
        )
        shuffled = 1 - controls.sum(1) / denominator
        for j, variable in enumerate(NAMES):
            lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
            rows.append(
                dict(
                    region=region,
                    variable=variable,
                    skill=skill[j],
                    ci_low=lo,
                    ci_high=hi,
                    shuffled_skill=shuffled[:, j].mean(),
                    n_sessions=n,
                )
            )
            session_rows.extend(
                dict(
                    region=region,
                    variable=variable,
                    session=i,
                    fold=folds[i],
                    sse=sse[i, j],
                    baseline_sse=null[i, j],
                )
                for i in range(n)
            )
        np.savez_compressed(
            OUT / f"{region}_oof.npz",
            predictions=full,
            baseline=baseline,
            targets=y,
            mask=testmask,
            folds=folds,
        )
        print(region, dict(zip(NAMES, np.round(skill, 3))), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(session_rows).to_csv(OUT / "session_errors.csv", index=False)
    pd.DataFrame(search).to_csv(OUT / "ridge_search.csv", index=False)
    pd.DataFrame(dict(session=np.arange(n), fold=folds)).to_csv(
        OUT / "session_folds.csv", index=False
    )
    (OUT / "methods.json").write_text(
        json.dumps(
            dict(
                source=meta,
                variables=NAMES,
                evaluation_sha256=hashlib.sha256(
                    (SOURCE / "evaluation.npz").read_bytes()
                ).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                method=__doc__,
                samples="All corridor-phase time points; whole sessions held out.",
                target_note="Reward received is the current tag at BG (same clock across modules); proximity is forward distance to the next site modulo lap length. Landmark A/B are signed distances to nearest landmark, not binary identities; wheel velocity is physically applied motion, zero during initial dwell.",
                bootstrap_replicates=2000,
                control_permutations=20,
            ),
            indent=2,
        )
    )
