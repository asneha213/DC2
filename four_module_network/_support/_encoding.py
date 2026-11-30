"""Posani et al.-inspired time-dependent linear selectivity, shared low-rank temporal bases.
Frozen cache only; nested episode CV; training-only time-specific normalization.
"""

# Low-rank time-varying encoding behind Figure 5i–m. normalize uses training
# sessions only; fit shares temporal bases across predictors/units; run performs
# nested whole-session validation; draw displays the saved coefficient summaries.
# Gated outcome uses a common environmental clock and a post-crossing control.
# The public coordinator selects float64 for fitting and restores the prior dtype.

from pathlib import Path
import json, hashlib
import argparse
import numpy as np, pandas as pd, torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from four_module_network import dc2 as model
from four_module_network._paths import ROOT

SRC = ROOT / "results_four_module_hpc_module_only_seed18"
CACHE = SRC / "figure5_evaluation"
OUT = SRC / "figure5_analysis"
FIG = ROOT / "artifacts/four_module_network/figure5i_n"
NAMES = [
    "Position",
    "Wheel velocity",
    "Wheel distance",
    "Reward history",
    "Reward proximity",
    "Landmark A",
    "Landmark B",
]
REGIONS = ["VIS", "HPC", "BG", "MOTOR"]
COLORS = ["#2278b5", "#7c3aed", "#16803d", "#d97706"]


# Return standardized arrays plus training-only response means/scales and support.
# A time point needs at least ten valid training sessions to enter the fit.
def normalize(x, y, mask, ids):
    w = mask[ids, ..., None]
    n = w.sum(0).clip(1)

    def stats(a):
        mu = (a[ids] * w).sum(0) / n
        sd = np.sqrt((((a[ids] - mu) * w) ** 2).sum(0) / n)
        return mu, np.where(sd > 1e-6, sd, 1.0)

    xm, xs = stats(x)
    ym, ys = stats(y)
    supported = w.sum(0)[:, 0] >= 10
    return (x - xm) / xs, (y - ym) / ys, ym, ys, supported


# Initialize from time-wise ridge fits, then learn shared low-rank temporal bases.
# Normalization is refitted for ids; held-out sessions never determine scaling.
def fit(x, y, mask, ids, rank, penalty):
    xn, yn, ym, ys, supported = normalize(x, y, mask, ids)
    valid = mask[ids] & supported[None, :]
    xx = xn[ids] * valid[..., None]
    yy = yn[ids] * valid[..., None]
    # Full-rank per-time ridge supplies a deterministic low-rank initialization.
    gram = np.einsum("etv,etw->tvw", xx, xx)
    rhs = np.einsum("etv,etu->tvu", xx, yy)
    gram += np.eye(x.shape[2])[None, :, :] * penalty * len(ids)
    beta = np.linalg.solve(gram, rhs)
    mat = beta.transpose(1, 2, 0).reshape(-1, x.shape[1])
    u, s, vh = np.linalg.svd(mat, full_matrices=False)
    U = torch.tensor(u[:, :rank] * np.sqrt(s[:rank]), requires_grad=True)
    V = torch.tensor(np.sqrt(s[:rank, None]) * vh[:rank], requires_grad=True)
    xt = torch.tensor(xx)
    yt = torch.tensor(yy)
    wt = torch.tensor(valid[..., None])
    den = max(1, valid.sum()) * y.shape[2]
    opt = torch.optim.LBFGS(
        [U, V],
        lr=0.8,
        max_iter=45,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        b = (U @ V).reshape(x.shape[2], y.shape[2], x.shape[1]).permute(2, 0, 1)
        pred = torch.einsum("etv,tvu->etu", xt, b)
        loss = (((pred - yt) * wt) ** 2).sum() / den + penalty * b.square().mean()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        b = (
            (U @ V)
            .numpy()
            .reshape(x.shape[2], y.shape[2], x.shape[1])
            .transpose(2, 0, 1)
        )
    b[~supported] = 0
    pred = np.einsum("etv,tvu->etu", xn, b) * ys + ym
    return pred, np.broadcast_to(ym, y.shape), b, supported, xn, ys


# Compute per-unit R² over only the supplied valid samples.
def score(y, p, mask):
    a = y[mask]
    b = p[mask]
    sst = ((a - a.mean(0)) ** 2).sum(0)
    return 1 - ((a - b) ** 2).sum(0) / np.maximum(sst, 1e-12)


# Validate cache provenance before fitting. Gated predictors distinguish crossing
# itself from delivered reward within the same post-crossing window.
def run(plot=True, reward_outcome=False, navigation_only=False, gated_outcome=False,
        allow_hpc_lesion=False):
    assert sum([reward_outcome, navigation_only, gated_outcome]) <= 1
    checkpoint = torch.load(
        SRC / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    config = model.config_from_checkpoint(checkpoint)
    assert model._cache_matches(checkpoint, config), (
        "Checkpoint does not match current model"
    )
    assert not config.lesion_hpc or allow_hpc_lesion, (
        "Lesioned encoding requires explicit allow_hpc_lesion=True"
    )
    checksum = hashlib.sha256((SRC / "checkpoint.pt").read_bytes()).hexdigest()
    previous = json.loads((CACHE / "methods.json").read_text())
    assert previous["checkpoint_sha256"] == checksum
    assert (
        previous["source_sha256"]
        == hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest()
    )
    ev = dict(np.load(CACHE / "evaluation.npz"))
    if config.lesion_hpc:
        assert np.count_nonzero(ev["HPC"]) == 0, "Lesioned HPC must remain silent"
    config.eval_episodes = len(ev["pos"])
    delay = config.sensory_delay
    expected_tag = np.zeros_like(ev["reward_event"])
    if delay:
        expected_tag[:, delay:] = ev["reward_event"][:, :-delay]
    else:
        expected_tag = ev["reward_event"]
    np.testing.assert_array_equal(expected_tag, ev["vis_reward_tag"])
    cfg = checkpoint["config"]
    global NAMES
    NAMES = [
        "Position",
        "Wheel velocity",
        "Wheel distance",
        "Reward outcome" if reward_outcome else "Reward history",
        "Reward proximity",
        "Landmark A",
        "Landmark B",
    ]
    if navigation_only:
        NAMES = [name for name in NAMES if name != "Reward history"]
    if gated_outcome:
        NAMES = [
            "Position",
            "Wheel velocity",
            "Wheel distance",
            "Reward proximity",
            "Landmark A",
            "Landmark B",
            "Post-crossing",
            "Reward outcome",
        ]
    print("Recorded 300 repeated-lap sessions from", SRC, flush=True)
    pos = ev["pos"]
    tidx = np.arange(0, pos.shape[1] - 1, 2)
    # Five fixed triangular causal bases cover every lag 0..20, including BG's lag 3.
    lags = np.arange(21)
    centers = np.arange(0, 21, 5)
    basis = np.maximum(1 - np.abs(lags[:, None] - centers[None, :]) / 5.0, 0.0)
    history = np.zeros((*pos.shape, 5), dtype=float)
    for lag in lags:
        history[:, lag:] += (
            ev["reward_event"][:, : pos.shape[1] - lag, None] * basis[lag]
        )
    basic = np.stack(
        [
            pos,
            ev["speed"],
            ev["wheel_distance"],
            ev["reward_proximity"],
            model.nearest_signed_distance(pos.reshape(-1), cfg["A_positions"]).reshape(
                pos.shape
            ),
            model.nearest_signed_distance(pos.reshape(-1), cfg["B_positions"]).reshape(
                pos.shape
            ),
        ],
        axis=-1,
    )
    x = np.concatenate([basic[:, :, :3], history, basic[:, :, 3:]], axis=-1)[
        :, tidx
    ].astype(float)
    if navigation_only:
        x = basic[:, tidx].astype(float)
    outcome_mask = np.ones_like(pos, dtype=bool)
    if reward_outcome or gated_outcome:
        # Only label activity after an observed crossing, on that same lap.
        lap = cfg["corridor_len"] + cfg["blank_length_cm"]
        crossed = np.floor(
            (ev["distance"][:, 1:] - cfg["reward_pos"]) / lap
        ) > np.floor((ev["distance"][:, :-1] - cfg["reward_pos"]) / lap)
        sessions, times = np.where(crossed)
        times = times + 1
        outcome = np.zeros_like(pos)
        outcome_mask = np.zeros_like(pos, dtype=bool)
        events = []
        for session, time in zip(sessions, times):
            label = float(ev["reward_event"][session, time])
            assert label in (0.0, 1.0)
            ticks = np.arange(time, min(time + 21, pos.shape[1]))
            same_lap = np.floor(ev["distance"][session, ticks] / lap) == np.floor(
                ev["distance"][session, time] / lap
            )
            ticks = ticks[same_lap & (pos[session, ticks] < cfg["corridor_len"])]
            outcome[session, ticks] = label
            outcome_mask[session, ticks] = True
            events.append(
                dict(
                    session=int(session),
                    crossing_step=int(time),
                    delivered=int(label),
                    samples=len(ticks),
                )
            )
        pd.DataFrame(events).to_csv(OUT / "reward_outcome_events.csv", index=False)
        x = np.concatenate(
            [basic[:, :, :3], outcome[..., None], basic[:, :, 3:]], axis=-1
        )[:, tidx].astype(float)
        assert outcome_mask.any()
        if gated_outcome:
            post = outcome_mask.astype(float)
            x = np.concatenate([basic, post[..., None], outcome[..., None]], axis=-1)[
                :, tidx
            ].astype(float)
            assert np.all(outcome[post == 0] == 0)
            np.savez_compressed(
                OUT / "gated_predictors.npz",
                post_crossing=post,
                reward_outcome=outcome,
                time_steps=tidx,
            )
            outcome_mask = np.ones_like(pos, dtype=bool)
    y = np.concatenate([ev[r] for r in REGIONS], axis=-1)[:, tidx].astype(float)
    mask = (pos[:, tidx] < cfg["corridor_len"]) & outcome_mask[:, tidx]
    n, T, units = y.shape
    sizes = [ev[r].shape[-1] for r in REGIONS]
    regions = np.repeat(REGIONS, sizes)
    rng = np.random.default_rng(cfg["seed"] + 733)
    folds = np.empty(n, int)
    folds[rng.permutation(n)] = np.arange(n) % 3
    full = np.zeros_like(y)
    base = np.zeros_like(y)
    testmask = np.zeros_like(mask)
    betas = []
    selected = []
    search = []
    controls = np.zeros((5, n, T, units))
    control_masks = np.zeros((5, n, T), dtype=bool)
    for fold in range(3):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        inner_test = train[::4]
        inner_train = np.setdiff1d(train, inner_test)
        assert not set(train) & set(test) and not set(inner_train) & set(inner_test)
        candidates = []
        for rank in [2, 5, 10]:
            for penalty in [0.001, 0.01]:
                pred, null, b, supported, xn, ys = fit(
                    x, y, mask, inner_train, rank, penalty
                )
                vm = mask[inner_test] & supported[None, :]
                mse = np.mean(((pred[inner_test] - y[inner_test]) / ys)[vm] ** 2)
                candidates.append((mse, rank, penalty))
                search.append(
                    dict(fold=fold, rank=rank, penalty=penalty, inner_mse=mse)
                )
        _, rank, penalty = min(candidates)
        pred, null, b, supported, xn, ys = fit(x, y, mask, train, rank, penalty)
        full[test] = pred[test]
        base[test] = null[test]
        testmask[test] = mask[test] & supported[None, :]
        betas.append(b)
        selected.append(dict(fold=fold, rank=rank, penalty=penalty))
        for repeat in range(5):
            # Preserve each predictor trajectory's temporal structure.
            perm = rng.permutation(test)
            xp = xn[perm].copy()
            control_masks[repeat, test] = testmask[test] & mask[perm]
            controls[repeat, test] = np.einsum("etv,tvu->etu", xp, b) * ys + null[test]
        print("completed outer fold", fold + 1, rank, penalty, flush=True)

    # Average fold R2 values, as in the paper, rather than averaging episode correlations.
    def cvscore(p):
        return np.mean(
            [
                score(y[folds == f], p[folds == f], testmask[folds == f])
                for f in range(3)
            ],
            axis=0,
        )

    fr = cvscore(full)
    br = cvscore(base)
    delta = fr - br
    if reward_outcome:
        # Compare shuffled prediction and baseline on the same valid donor/recipient times.
        shuffled = np.mean(
            [
                np.mean(
                    [
                        score(
                            y[folds == f],
                            controls[k, folds == f],
                            control_masks[k, folds == f],
                        )
                        - score(
                            y[folds == f],
                            base[folds == f],
                            control_masks[k, folds == f],
                        )
                        for f in range(3)
                    ],
                    axis=0,
                )
                for k in range(5)
            ],
            axis=0,
        )
    else:
        shuffled = np.mean([cvscore(c) - br for c in controls], axis=0)
    betas = np.stack(betas)
    signed = betas.sum(1).mean(0).T
    absolute = np.abs(betas).sum(1).mean(0).T
    if reward_outcome or navigation_only or gated_outcome:
        kernel = np.empty((0,))
        basis = np.empty((0,))
        alpha = signed
        magnitude = absolute
    else:
        kernel = np.einsum("ftbu,lb->ftlu", betas[:, :, 3:8], basis)
        reward_signed = kernel.mean(2).sum(1).mean(0)
        reward_absolute = np.abs(kernel).mean(2).sum(1).mean(0)
        alpha = np.column_stack([signed[:, :3], reward_signed, signed[:, 8:]])
        magnitude = np.column_stack([absolute[:, :3], reward_absolute, absolute[:, 8:]])
    keep = delta >= 0.015
    unit_ids = np.concatenate([np.arange(s) for s in sizes])
    unitdf = pd.DataFrame(
        dict(
            region=regions,
            unit=unit_ids,
            full_r2=fr,
            baseline_r2=br,
            delta_r2=delta,
            shuffled_delta_r2=shuffled,
            selective=keep,
        )
    )
    unitdf.to_csv(OUT / "unit_scores.csv", index=False)
    pd.DataFrame(
        [
            dict(
                region=regions[u],
                unit=unit_ids[u],
                predictor=name,
                signed_alpha=alpha[u, v],
                absolute_alpha=magnitude[u, v],
            )
            for u in range(units)
            for v, name in enumerate(NAMES)
        ]
    ).to_csv(OUT / "selectivity_coefficients.csv", index=False)
    pd.DataFrame(search).to_csv(OUT / "hyperparameter_search.csv", index=False)
    summary = unitdf.groupby("region", sort=False).agg(
        n=("unit", "size"),
        selected=("selective", "sum"),
        percent=("selective", "mean"),
        full_r2=("full_r2", "median"),
        baseline_r2=("baseline_r2", "median"),
        delta_r2=("delta_r2", "median"),
        shuffled_delta_r2=("shuffled_delta_r2", "median"),
    )
    summary["percent"] *= 100
    summary.to_csv(OUT / "region_summary.csv")
    np.savez_compressed(
        OUT / "model_results.npz",
        beta=betas,
        reward_basis=basis,
        reward_kernel=kernel,
        alpha=alpha,
        magnitude=magnitude,
        keep=keep,
        full_r2=fr,
        baseline_r2=br,
        delta_r2=delta,
        shuffled_delta_r2=shuffled,
        regions=regions,
        folds=folds,
        time_steps=tidx,
        testmask=testmask,
    )
    (OUT / "methods.json").write_text(
        json.dumps(
            dict(
                checkpoint_sha256=checksum,
                checkpoint=str(SRC / "checkpoint.pt"),
                source_sha256=hashlib.sha256(
                    Path(model.__file__).read_bytes()
                ).hexdigest(),
                reward_probability=cfg["reward_probability"],
                blank_length_cm=cfg["blank_length_cm"],
                episodes=config.eval_episodes,
                seed=cfg["seed"],
                features=NAMES,
                selected=selected,
                threshold=0.015,
                folds=3,
                normalization="Across training episodes separately at each time and per feature/unit; no test data used.",
                baseline="Training episode mean response at each time.",
                model="Linear in raw standardized features; coefficients vary with time, with learned low-rank temporal bases shared across units and features. Ridge penalty on reconstructed coefficients.",
                timing="Environmental delivery at first post-transition update; causal reward history lags 0..20 via five triangular bases centered at 0,5,10,15,20. All regions share environmental timing; no BG-clock shift. Other predictors unchanged.",
                reward_summary="Coefficients use standardized basis predictors. Reconstruct lag coefficients as beta_basis @ basis.T; reward column averages signed or absolute reconstructed coefficients over 21 lags, then sums over session time and averages folds. It is descriptive and basis-dependent, not a unique contribution.",
                evaluation=str(CACHE / "evaluation.npz"),
                sampling="Every second step; corridor phase <100 cm on all laps, blank segment excluded; at least 10 training sessions required per time bin. Whole sessions define folds.",
                control="Five permutations of whole held-out predictor trajectories across sessions; time structure and within-session predictor covariance preserved; frozen fitted models.",
                caveats="Single checkpoint; no causal interpretation or per-variable binary encoding criterion; raw linear landmark distances do not capture every nonlinear tuning shape. No movement lag optimization, unlike the paper.",
            ),
            indent=2,
        )
    )
    if reward_outcome:
        metadata = json.loads((OUT / "methods.json").read_text())
        metadata.update(
            control="Five whole-session trajectory permutations, scored only where both donor and recipient are inside valid post-crossing windows; baseline scored on the same intersection.",
            timing="Delivered=1, omitted=0 from the environmental tag at each observed crossing. Only steps 0..20 after that crossing, within the same lap and corridor, enter every encoding panel a-g.",
            reward_summary="One standardized binary outcome predictor; no lag bases. Coefficients summed over supported session times and averaged across folds.",
            sampling="Every second session step within 0..20 steps after a crossing, corridor phase only. No pre-outcome activity is labeled. At least 10 fitting sessions per time bin. Whole sessions define folds.",
        )
        (OUT / "methods.json").write_text(json.dumps(metadata, indent=2))
    if navigation_only:
        metadata = json.loads((OUT / "methods.json").read_text())
        metadata.update(
            timing="Full-corridor navigation encoding, excluding blank segments; no reward-history or reward-outcome predictor.",
            reward_summary="Reward outcome is analyzed separately from the navigation regression.",
        )
        (OUT / "methods.json").write_text(json.dumps(metadata, indent=2))
    if gated_outcome:
        metadata = json.loads((OUT / "methods.json").read_text())
        metadata.update(
            timing="Full corridor. Post-crossing P=1 at steps 0..20 after observed crossing, within same lap/corridor; delivered interaction PR=1 only for rewarded crossings within that window. Both raw predictors zero before crossing.",
            reward_summary="Joint conditional coefficients for six navigation variables, post-crossing indicator, and post-crossing times delivered-outcome interaction. No separate unadjusted outcome panel.",
        )
        (OUT / "methods.json").write_text(json.dumps(metadata, indent=2))
    print(summary.to_string(), flush=True)
    if plot:
        draw(summary, alpha, magnitude, keep, fr, br, delta, shuffled, regions)


# Render coefficients and decoding summaries; no model fitting occurs here.
def draw(summary, alpha, magnitude, keep, fr, br, delta, shuffled, regions):
    separate_reward = (FIG / "reward_outcome_effects.csv").exists()
    fig = plt.figure(figsize=(16, 16) if separate_reward else (16, 13))
    gs = fig.add_gridspec(
        4 if separate_reward else 3,
        4,
        height_ratios=[0.8, 1.5, 0.8, 0.7] if separate_reward else [0.8, 1.5, 0.8],
        left=0.065,
        right=0.91,
        bottom=0.06 if separate_reward else 0.09,
        top=0.95 if separate_reward else 0.92,
        hspace=0.65 if separate_reward else 0.56,
        wspace=0.50,
    )
    ax = fig.add_subplot(gs[0, :2])
    x = np.arange(4)
    for offset, key, color, label in [
        (-0.18, "baseline_r2", "#bdbdbd", "Trial-average baseline"),
        (0.18, "full_r2", "#377eb8", "Linear model"),
    ]:
        ax.bar(x + offset, summary.loc[REGIONS, key], 0.36, color=color, label=label)
    ax.set_xticks(x, REGIONS)
    ax.set_ylabel("Median held-out R²")
    ax.set_title("Prediction beyond the average episode")
    ax.legend(frameon=False, fontsize=9)
    ax.text(-0.12, 1.12, "a", transform=ax.transAxes, fontweight="bold", fontsize=16)
    ax = fig.add_subplot(gs[0, 2:])
    for j, r in enumerate(REGIONS):
        ix = regions == r
        jit = np.linspace(-0.17, 0.17, ix.sum())
        ax.scatter(j + jit, delta[ix], s=9, alpha=0.45, color=COLORS[j])
        ax.scatter(
            j,
            np.median(shuffled[ix]),
            marker="x",
            s=65,
            color="black",
            label="Shuffled trial median" if j == 0 else None,
        )
    ax.axhline(0.015, color="red", ls="--", lw=1, label="Selection: ΔR² = 0.015")
    ax.set_xticks(x, REGIONS)
    ax.set_ylabel("Held-out ΔR²")
    ax.set_title("Joint variable selectivity")
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
    )
    ax.text(-0.12, 1.12, "b", transform=ax.transAxes, fontweight="bold", fontsize=16)
    vmax = max(np.max(np.abs(alpha[keep])) if keep.any() else 1, 1e-6)
    for j, r in enumerate(REGIONS):
        ax = fig.add_subplot(gs[1, j])
        ix = np.flatnonzero((regions == r) & keep)
        if len(ix):
            dominant = np.argmax(magnitude[ix], axis=1)
            order = np.lexsort((alpha[ix].sum(1), dominant))
            data = alpha[ix[order]]
        else:
            data = np.full((1, len(NAMES)), np.nan)
        im = ax.imshow(
            data,
            aspect="auto",
            cmap="bwr",
            vmin=-vmax,
            vmax=vmax,
            interpolation="nearest",
        )
        ax.set_title(f"{r}: {len(ix)}/{sum(regions == r)} selected", fontsize=11)
        ax.set_xticks(range(len(NAMES)), NAMES, rotation=55, ha="right", fontsize=9)
        ax.set_ylabel("Unit (ordered row)" if j == 0 else "")
        ax.text(
            -0.18,
            1.06,
            chr(99 + j),
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=16,
        )
    bounds = gs[1, :].get_position(fig)
    fig.colorbar(
        im,
        cax=fig.add_axes([0.93, bounds.y0, 0.013, bounds.height]),
        label="Signed encoding coefficient: Σ β(t)",
    )
    ax = fig.add_subplot(gs[2, :2])
    for j, r in enumerate(REGIONS):
        ix = (regions == r) & keep
        vals = np.median(magnitude[ix], axis=0) if ix.any() else np.zeros(len(NAMES))
        ax.bar(
            np.arange(len(NAMES)) + (j - 1.5) * 0.18,
            vals,
            0.18,
            color=COLORS[j],
            label=r,
        )
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Median Σ |β(t)|")
    ax.set_title("Modulation strength")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    ax.text(-0.055, 1.10, "g", transform=ax.transAxes, fontweight="bold", fontsize=16)
    decoding = pd.read_csv(CACHE / "population_decoding/summary.csv")
    continuous = [
        name
        for name in NAMES
        if name not in ("Reward history", "Reward outcome", "Post-crossing")
    ]
    data = decoding.pivot(index="variable", columns="region", values="skill").loc[
        continuous, REGIONS
    ]
    bounds = gs[2, 2:].get_position(fig)
    x0 = bounds.x0 + 0.03
    width = bounds.width - 0.03
    ax = fig.add_axes(
        [x0, bounds.y0 + 0.30 * bounds.height, width, 0.70 * bounds.height]
    )
    im = ax.imshow(data.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set(
        xticks=[],
        yticks=range(len(continuous)),
        yticklabels=continuous,
        title="Population decoding",
    )
    ax.tick_params(axis="y", labelsize=9)
    for row in range(len(continuous)):
        for col in range(4):
            val = data.iloc[row, col]
            ax.text(
                col,
                row,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if val > 0.55 else "black",
            )
    ax.text(-0.13, 1.13, "h", transform=ax.transAxes, fontweight="bold", fontsize=16)
    fig.colorbar(
        im,
        cax=fig.add_axes(
            [0.93, bounds.y0 + 0.30 * bounds.height, 0.013, 0.70 * bounds.height]
        ),
        label="Skill (null = 0)",
    )
    reward = pd.read_csv(CACHE / "environment_reward_window/summary.csv")
    reward = reward[reward.window == "Post-event 0:20"].set_index("region").loc[REGIONS]
    ax = fig.add_axes([x0, bounds.y0, width, 0.14 * bounds.height])
    im = ax.imshow(
        reward.auc.to_numpy()[None, :], aspect="auto", cmap="Purples", vmin=0.5, vmax=1
    )
    ax.set(
        xticks=range(4), xticklabels=REGIONS, yticks=[0], yticklabels=["Reward outcome"]
    )
    ax.tick_params(axis="y", labelsize=9)
    ax.set_title("Post-delivery window 0–20: ROC AUC", fontsize=9, pad=3)
    for col, value in enumerate(reward.auc):
        ax.text(
            col,
            0,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if value > 0.8 else "black",
        )
    cb = fig.colorbar(
        im,
        cax=fig.add_axes([0.93, bounds.y0, 0.013, 0.14 * bounds.height]),
        ticks=[0.5, 1],
    )
    cb.ax.tick_params(labelsize=8)
    if separate_reward:
        effects = pd.read_csv(FIG / "reward_outcome_effects.csv")
        ax = fig.add_subplot(gs[3, :])
        for j, r in enumerate(REGIONS):
            values = effects.loc[
                effects.region == r, "standardized_difference"
            ].to_numpy()
            ax.scatter(
                j + np.linspace(-0.18, 0.18, len(values)),
                values,
                s=12,
                alpha=0.55,
                color=COLORS[j],
            )
            ax.plot([j - 0.22, j + 0.22], [np.median(values)] * 2, color="black", lw=2)
        ax.axhline(0, color="gray", ls="--", lw=1)
        ax.set(
            xticks=np.arange(4),
            xticklabels=REGIONS,
            ylabel="Delivered − omitted (SD)",
            title="Reward-outcome modulation: post-crossing activity (0–20 steps)",
        )
        ax.text(
            -0.055, 1.10, "i", transform=ax.transAxes, fontweight="bold", fontsize=16
        )
        ax.text(
            0.99,
            0.98,
            "Dots: units; black: median",
            ha="right",
            va="top",
            transform=ax.transAxes,
            fontsize=9,
        )
    for suffix in ["png", "svg", "pdf"]:
        fig.savefig(
            FIG / f"timevarying_linear_selectivity_repeated_laps.{suffix}", dpi=240
        )
