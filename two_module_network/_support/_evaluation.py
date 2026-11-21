"""Strict checkpoint restoration and deterministic held-out sampling."""

# Checkpoint restoration, frozen rollouts, and counterfactual replay.
# Use through a figure entry point. restore rejects incompatible future-plan
# models; rollout records hidden activity and task labels at requested anchors.
# Analysis arrays generally use [episode, sampled time, feature] order, whereas
# training buffers use time first. Task labels are analysis targets, not inputs.

from collections import deque
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from two_module_network.task import TaskConfig
from two_module_network.task import TrackingTask
from two_module_network.tdas import build_models
from two_module_network._paths import checkpoint_path
from two_module_network._paths import REGIMES
from two_module_network._support import _statistics as stats

VARIABLES = [
    "current_state",
    "issued_command",
    "absolute_tracking_error",
    "target_state",
    "signed_tracking_error",
    "nominal_command",
    "applied_action",
    "current_probe",
    "delayed_state_3",
    "delayed_state_5",
    "received_efference",
]
LABELS = [
    "Current state",
    "Issued command",
    "Absolute error",
    "Target state",
    "Signed error",
    "Nominal command",
    "Applied action",
    "New random probe",
    "State t−3",
    "State t−5",
    "Command t−2",
]
NAMES = {
    "prediction": "Predictive",
    "no_ec": "Reconstruction, no EC",
    "raw": "Raw delayed state",
}


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# Return (sender, motor, checkpoint) on CPU in evaluation mode.
# Strict state-dict loading catches architecture mismatches rather than ignoring keys.
def restore(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    if c["regime"] in REGIMES:
        a, b = build_models(c["regime"])
    else:
        from two_module_network._support.factorial.training import build_models as build_matched

        a, b = build_matched(c["regime"])
    if any(k.startswith("plan.") for k in c["B"]):
        raise ValueError(
            "Historical future-command-head checkpoint is not a manuscript single-action model"
        )
    if a is not None:
        a.load_state_dict(c["A"], strict=True)
        a.eval()
    elif c["A"] is not None:
        raise ValueError("Raw control must not have a sensory GRU")
    b.load_state_dict(c["B"], strict=True)
    b.eval()
    return a, b, c


# Sample hidden activity and analysis labels without gradients. Anchors select
# one time per episode; they do not alter the environment or the motor policy.
@torch.no_grad()
def rollout(a, b, c, environment_seed, n, anchors=None):
    env = TrackingTask(
        TaskConfig(**c["args"]["task_config_values"]), n, environment_seed
    )
    dim = b.gru.input_size
    queue = deque([torch.zeros(n, dim) for _ in range(2)], maxlen=2)
    ha = torch.zeros(n, 64)
    hb = torch.zeros(n, 64)
    result = {
        "hB": np.empty((n, 64)),
        "observed": np.empty((n, len(VARIABLES))),
        "sensory_history": np.empty((n, 42)),
        "ec_history": np.empty((n, 21)),
    }
    if a is not None:
        result["hA"] = np.empty((n, 64))
    sh = []
    eh = []
    for t in range(env.config.horizon):
        sensory, ec = env.observe()
        sensed = torch.tensor(sensory, dtype=torch.float32)
        sh.append(sensory.copy())
        eh.append(ec.copy())
        if a is not None:
            inp = (
                torch.cat([sensed, torch.tensor(ec, dtype=torch.float32)[:, None]], 1)
                if c["regime"] == "prediction"
                else sensed
            )
            ha, _, msg = a(inp, ha)
        else:
            msg = sensed
        mu, _, _, hb = b(queue[0], hb)
        nominal = torch.tanh(mu)[:, 0].numpy()
        actual = env.step(nominal)
        if anchors is not None:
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
                result["observed"][chosen] = labels[chosen]
                result["hB"][chosen] = hb.numpy()[chosen]
                if a is not None:
                    result["hA"][chosen] = ha.numpy()[chosen]
                result["sensory_history"][chosen] = np.stack(sh[-21:], 1)[
                    chosen
                ].reshape(len(chosen), -1)
                result["ec_history"][chosen] = np.stack(eh[-21:], 1)[chosen]
        queue.append(msg)
    error = env.x[:, 1:] - env.target[:, 1:]
    metrics = {
        "true_mae": float(np.abs(error).mean()),
        "true_mse": float((error**2).mean()),
    }
    return result, metrics


def rollout_matched(a, b, c, environment_seed, n, anchors=None):
    """Use the unchanged sampler with an explicit matched-model EC adapter.

    All matched sensory networks have three input slots. The legacy sampler's
    predictive branch supplies those slots; the adapter zeros EC for both
    no-EC objectives. Task labels still record actual history for analysis.
    """
    if c["regime"] in REGIMES:
        return rollout(a, b, c, environment_seed, n, anchors)
    from two_module_network._support.factorial.training import CONDITIONS

    use_ec = CONDITIONS[c["regime"]][1]
    assert a.gru.input_size == 3 and b.gru.input_size == 22

    def sensory(inputs, hidden):
        if not use_ec:
            inputs = inputs.clone()
            inputs[:, 2] = 0
        return a(inputs, hidden)

    return rollout(
        sensory, b, {**c, "regime": "prediction"}, environment_seed, n, anchors
    )


def decode(x, y, folds, shuffle_seed=None):
    x, y = x[:, None, :].astype(float), y[:, None, :].astype(float)
    pred = np.empty_like(y)
    penalties = []
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for fold, (train, test) in enumerate(folds):
        iv = train[::4]
        it = np.setdiff1d(train, iv)
        xi = x.copy()
        if rng is not None:
            xi[it] = xi[rng.permutation(it)]
        inner = stats.RidgeSplit(xi, it, iv)
        losses = np.stack(
            [
                np.mean((y[iv] - p) ** 2, axis=(0, 1))
                for p, _, _ in inner.fit_predict(y, stats.ALPHAS)
            ]
        )
        best = losses.argmin(0)
        xo = x.copy()
        if rng is not None:
            xo[train] = xo[rng.permutation(train)]
        outer = stats.RidgeSplit(xo, train, test)
        for j, (p, _, _) in enumerate(outer.fit_predict(y, stats.ALPHAS)):
            cols = np.flatnonzero(best == j)
            pred[np.ix_(test, [0], cols)] = p[:, :, cols]
        penalties.extend(
            dict(fold=fold, variable=v, alpha=float(stats.ALPHAS[best[j]]))
            for j, v in enumerate(VARIABLES)
        )
    return pred[:, 0], penalties


# Replay the frozen model under the requested EC condition for tracking analysis.
@torch.no_grad()
def replay(a, b, c, seed, n, remove_ec=False):
    env = TrackingTask(TaskConfig(**c["args"]["task_config_values"]), n, seed)
    q = deque(
        [
            torch.zeros(n, b.gru.input_size)
            for _ in range(env.config.communication_delay)
        ],
        maxlen=env.config.communication_delay,
    )
    ha = torch.zeros(n, 64)
    hb = torch.zeros(n, 64)
    for t in range(env.config.horizon):
        sensory, ec = env.observe()
        sensed = torch.tensor(sensory, dtype=torch.float32)
        if a is None:
            msg = sensed
        else:
            if c["regime"] == "prediction":
                if remove_ec:
                    ec = np.zeros_like(ec)
                inp = torch.cat(
                    [sensed, torch.tensor(ec, dtype=torch.float32)[:, None]], 1
                )
            else:
                inp = sensed
            ha, _, msg = a(inp, ha)
        mu, _, _, hb = b(q[0], hb)
        env.step(torch.tanh(mu)[:, 0].numpy())
        q.append(msg)
    return env
