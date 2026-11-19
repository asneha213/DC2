# BOLD simulation and statistical helpers used by _figure6_analysis.
# Arrays use [session, time, regressor or response] order. forward convolves with
# a normalized double-gamma HRF (hemodynamic response function), then samples at
# TR=1 second. assess compares full/reduced OLS fits on held-out whole sessions.
# This is a hypothetical observation model, not physiological calibration.

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import gamma, ttest_1samp
from . import _cost as cost
from ._common import REGIONS

TR = 1.0
SOURCES = [
    r + "__" + p
    for r in REGIONS
    for p in ["updating", "input_drive", "recurrent_drive"]
] + ["expectation_positive_control"]


# Normalize the double-gamma kernel so its discrete weights sum to one.
def hrf(dt, shape=6.0):
    times = np.arange(0, 32 + dt / 2, dt)
    kernel = gamma.pdf(times, shape) - gamma.pdf(times, 16.0) / 6
    return kernel / kernel.sum()


def forward(x, dt, shape=6.0):
    """Zero outside recorded post-startup task; 16s baseline + 32s response tail."""
    before = int(round(16 / dt))
    after = int(round(32 / dt))
    z = np.pad(x, ((0, 0), (before, after), (0, 0)))
    y = fftconvolve(z, hrf(dt, shape)[None, :, None], mode="full", axes=1)[
        :, : len(z[0])
    ]
    stride = int(round(TR / dt))
    assert abs(stride * dt - TR) < 1e-8
    return y[:, ::stride]


def detrend(z):
    # Per-run intercept and linear drift, identical treatment of design and data.
    t = np.linspace(-1, 1, z.shape[1])
    b = np.stack([np.ones_like(t), t], 1)
    return z - np.einsum(
        "tf,bfk->btk", b, np.einsum("ft,btk->bfk", np.linalg.pinv(b), z)
    )


# Assemble task controls and proxy responses after removing the first 20 steps.
# SOURCES selects the response columns; returned names identify design columns.
def neural(ev):
    p = ev["bg_prob"][:, :, 1].astype(float)
    dp = cost.difference(p)
    phase = 2 * np.pi * ev["pos"] / 120
    vchange = np.sqrt(np.mean(cost.difference(ev["visual"][..., :32]) ** 2, -1))
    fields = [
        np.ones_like(p),
        cost.lag(ev["delivered"], 1),
        ev["bg_tag"],
        ev["action"],
        ev["applied_velocity"],
        vchange,
        (ev["pos"] >= 100).astype(float),
        ev["gain"],
    ]
    names = [
        "task_box",
        "delivered_reward",
        "received_reward_tag",
        "issued_command",
        "applied_command",
        "sensory_change",
        "blank",
        "gain",
    ]
    for k in range(1, 5):
        fields += [np.sin(k * phase), np.cos(k * phase)]
        names += [f"position_sin{k}", f"position_cos{k}"]
    fields += [p, dp, np.abs(dp)]
    names += ["expectation", "signed_expectation_change", "absolute_expectation_change"]
    x = np.stack(fields, -1)[:, 20:]
    y = np.stack(
        [ev[s] if s != "expectation_positive_control" else p for s in SOURCES], -1
    )[:, 20:]
    return x, y, names


def fit(x, y, columns):
    # All models are ordinary continuous-regressor GLMs; no HRF orthogonalization.
    flat = x[..., columns].reshape(-1, len(columns))
    yy = y.reshape(len(flat), -1)
    coef = np.linalg.lstsq(flat, yy, rcond=1e-9)[0]
    return coef


def pred(x, b, columns):
    return x[..., columns] @ b


def interval(v, boot):
    return np.quantile(v[boot].mean(1), [0.025, 0.975])


# Compare reduced versus full OLS models using test-session error differences.
# Bootstrap confidence intervals resample sessions with the caller’s shared indices.
def assess(xt, yt, xs, ys, columns, value_index, boot):
    full = list(columns) + [value_index]
    bp = pred(xs, fit(xt, yt, columns), columns)
    fp = pred(xs, fit(xt, yt, full), full)
    denom = np.mean(ys**2, axis=(0, 1))
    base_error = np.mean((ys - bp) ** 2, 1)
    full_error = np.mean((ys - fp) ** 2, 1)
    gain = (base_error - full_error) / denom
    # FWL coefficient on held-out runs; no scan-wise t tests. Nuisance residuals
    # estimated in this test set only for descriptive population coefficient.
    rx = xs[..., value_index : value_index + 1] - pred(
        xs, fit(xs, xs[..., value_index : value_index + 1], columns), columns
    )
    ry = ys - pred(xs, fit(xs, ys, columns), columns)
    numerator = (rx * ry).sum(1)
    denominator = (rx**2).sum(1)[:, 0]
    betas = numerator.sum(0) / denominator.sum()
    bs = numerator[boot].sum(1) / denominator[boot].sum(1)[:, None]
    bc = np.quantile(bs, [0.025, 0.975], axis=0)
    rows = []
    for j, source in enumerate(SOURCES):
        lo, hi = interval(gain[:, j], boot)
        rows.append(
            dict(
                source=source,
                beta=betas[j],
                beta_ci_low=bc[0, j],
                beta_ci_high=bc[1, j],
                beta_p=float(ttest_1samp(numerator[:, j], 0).pvalue),
                incremental_r2=gain[:, j].mean(),
                ci_low=lo,
                ci_high=hi,
                p=float(ttest_1samp(gain[:, j], 0).pvalue),
                full_r2=1 - full_error[:, j].mean() / denom[j],
                nuisance_r2=1 - base_error[:, j].mean() / denom[j],
            )
        )
    return rows
