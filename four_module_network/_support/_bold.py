# BOLD simulation and statistical helpers used by _figure6_analysis.
# Arrays use [session, time, regressor or response] order. forward convolves with
# a normalized double-gamma HRF (hemodynamic response function), then samples at
# TR=1 second. assess compares full/reduced OLS fits on held-out whole sessions.
# This is a hypothetical observation model, not physiological calibration.

import numpy as np
from scipy.signal import fftconvolve, lfilter
from scipy.stats import gamma, ttest_1samp
from four_module_network._support import _cost as cost
from four_module_network._support._common import REGIONS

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


def center(a):
    """Remove each session/column mean before HRF filtering."""
    a = np.asarray(a, dtype=float)
    return a - a.mean(axis=1, keepdims=True)


def stream_seed(network_seed, stream):
    """Independent reproducible network/stream draws; no Python hash dependence."""
    return int(
        np.random.SeedSequence([20261119, network_seed, stream]).generate_state(1)[0]
    )


def prepare(data, *, corrected=True, noise_sd=0.5, network_seed=None):
    """Train-only scaling; corrected fits and scores use only task TRs.

    Noise SD is specified before final run detrending. Shared proxy noise within
    each module/session is retained. A None network seed reproduces legacy draws.
    """
    z = {
        s: tuple(detrend(forward(center(a) if corrected else a, 0.25)) for a in pair)
        for s, pair in data.items()
        if s != "validation"
    }
    steps = data["train"][0].shape[1]
    assert all(pair[0].shape[1] == steps for pair in data.values())
    task = slice(16, 16 + len(range(0, steps, 4)))
    window = task if corrected else slice(None)
    sx_raw = z["train"][0][:, window].std((0, 1))
    sy = z["train"][1][:, window].std((0, 1))
    if not np.isfinite(sy).all() or np.any(sy < 1e-12):
        raise ValueError("Near-constant or nonfinite training BOLD response")
    sx = sx_raw.clip(1e-12)
    diagnostics = dict(
        response_sd=sy.tolist(),
        predictor_sd=sx_raw.tolist(),
        task_samples=[task.start, task.stop],
        corrected=corrected,
        noise_sd_before_detrend=noise_sd,
        noise_seeds={},
    )
    for split, (x, y) in z.items():
        seed = (
            (91109 if split == "train" else 92109)
            if network_seed is None
            else stream_seed(network_seed, 11 if split == "train" else 12)
        )
        diagnostics["noise_seeds"][split] = seed
        rng = np.random.default_rng(seed)
        e = rng.normal(size=y[..., :4].shape)
        e[:, 0] /= np.sqrt(1 - 0.4**2)
        e = lfilter([np.sqrt(1 - 0.4**2)], [1, -0.4], e, axis=1)
        noisy = detrend(y / sy + noise_sd * np.concatenate([e, e], -1))
        z[split] = ((x / sx)[:, window], noisy[:, window])
    return z, diagnostics


def landmark_scale(proxy, dt=0.25, reference=slice(20, 180)):
    """Reference-only normalization; never alter the paired contrast numerator.

    Center on reference steps and exclude earlier startup deviations.
    Zero deviation before the reference remains an explicit boundary assumption.
    """
    proxy = np.asarray(proxy, dtype=float)
    centered = proxy - proxy[:, reference].mean(1, keepdims=True)
    centered[:, :reference.start] = 0
    filtered = fftconvolve(centered, hrf(dt)[None, :], mode="full", axes=1)[
        :, : proxy.shape[1]
    ]
    scale = filtered[:, reference].std()
    if not np.isfinite(scale) or scale < 1e-12:
        raise ValueError("Near-constant or nonfinite landmark reference")
    return float(scale)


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
def assess(xt, yt, xs, ys, columns, value_index, boot, *, centered_denominator=False):
    full = list(columns) + [value_index]
    bp = pred(xs, fit(xt, yt, columns), columns)
    fp = pred(xs, fit(xt, yt, full), full)
    denom = (
        np.var(ys, axis=(0, 1)) if centered_denominator else np.mean(ys**2, axis=(0, 1))
    )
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
                residual_error_reduction=(
                    base_error[:, j].mean() - full_error[:, j].mean()
                )
                / base_error[:, j].mean(),
            )
        )
    return rows
