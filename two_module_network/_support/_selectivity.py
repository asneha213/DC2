"""Three-variable unit selectivity; unchanged CV and permutation algorithms."""

# Single-unit inference used by _analysis.selectivity. A full model contains
# current state, delayed state, and command; reduced models remove predictors.
# Permutation inference measures significance, while held-out improvements
# measure effect size. classify combines both criteria after Holm correction.

import numpy as np
import pandas as pd
from two_module_network._support import _statistics as stats
from two_module_network._support._statistics import holm

VARIABLES = ["current", "delayed", "command"]
TESTS = ["joint"] + VARIABLES
CLASSES = [
    "current only",
    "delayed only",
    "command only",
    "current + delayed",
    "current + command",
    "delayed + command",
    "all three",
    "joint only",
    "neither",
]
MASK_NAMES = {
    1: CLASSES[0],
    2: CLASSES[1],
    4: CLASSES[2],
    3: CLASSES[3],
    5: CLASSES[4],
    6: CLASSES[5],
    7: CLASSES[6],
}


def classify(units):
    joint = (units.delta_r2 >= 0.015) & (units.joint_p_holm <= 0.05)
    flags = [
        joint
        & (units["delta_r2_" + v + "_unique"] >= 0.015)
        & (units[v + "_p_holm"] <= 0.05)
        for v in VARIABLES
    ]
    mask = sum((2**i) * flag.astype(int) for i, flag in enumerate(flags))
    return np.array(
        [
            MASK_NAMES.get(int(m), "joint only" if j else "neither")
            for m, j in zip(mask, joint)
        ]
    )


# Cache full/reduced orthonormal designs for repeated partial-F calculations.
class PartialF:
    def __init__(self, x):
        z = x[:, 0]
        sd = z.std(0)
        if np.any(sd <= 1e-10):
            raise ValueError("Predictor has no estimable variation")
        design = np.column_stack([np.ones(len(z)), (z - z.mean(0)) / sd])
        if np.linalg.matrix_rank(design) != 4:
            raise ValueError("Three-predictor design is rank deficient")
        self.full = np.linalg.qr(design, mode="reduced")[0]
        self.reduced = [self.full[:, :1]] + [
            np.linalg.qr(np.delete(design, j, axis=1), mode="reduced")[0]
            for j in range(1, 4)
        ]
        self.n = len(z)

    def statistic(self, y, test):
        q = self.reduced[test]
        z = y.reshape(self.n, -1)
        norm = np.square(z).sum(0)
        fp = self.full.T @ z
        rp = q.T @ z
        rss = np.maximum(
            norm - np.square(fp).sum(0), np.finfo(float).eps * np.maximum(norm, 1)
        )
        gain = np.maximum(np.square(fp).sum(0) - np.square(rp).sum(0), 0)
        return (gain / (4 - q.shape[1])) / (rss / (self.n - 4))

    def nuisance(self, y, test):
        q = self.reduced[test]
        fit = q @ (q.T @ y)
        return fit, y - fit


# Freedman–Lane test: shuffle reduced-model residuals within sampled-time groups.
# This tests significance separately from the held-out effect-size calculation.
def inference(x, y, anchors, permutations, seed):
    engine = PartialF(x)
    observed = np.stack([engine.statistic(y, j) for j in range(4)])
    components = [engine.nuisance(y, j) for j in range(4)]
    exceed = np.zeros_like(observed, dtype=np.int64)
    groups = [np.flatnonzero(anchors == a) for a in np.unique(anchors)]
    rng = np.random.default_rng(seed)
    for _ in range(permutations):
        permutation = np.arange(len(anchors))
        for ids in groups:
            permutation[ids] = rng.permutation(ids)
        for j, (fit, residual) in enumerate(components):
            value = engine.statistic(fit + residual[permutation], j)
            exceed[j] += value >= observed[j] - 1e-10 * np.maximum(1, observed[j])
    return observed, (exceed + 1) / (permutations + 1)


# Compare full and predictor-omitted fits using the same held-out episode folds.
def effects(x, h, folds):
    constant = h.std(axis=(0, 1)) <= 1e-10
    sst = np.square(h - h.mean(axis=(0, 1))).sum(axis=(0, 1))

    def score(p):
        r = np.zeros(h.shape[-1])
        ok = ~constant
        r[ok] = 1 - np.square(h - p).sum(axis=(0, 1))[ok] / sst[ok]
        return r

    predictions = {}
    scores = {}
    penalties = []
    designs = [("full", [0, 1, 2])] + [
        ("without_" + v, [j for j in range(3) if j != i])
        for i, v in enumerate(VARIABLES)
    ]
    for name, cols in designs:
        p, pen, _ = stats.EpisodeCV(x[:, :, cols], folds).predict(h)
        scores[name] = score(p)
        predictions[name] = p[:, 0]
        penalties.extend(dict(design=name, **row) for row in pen)
    predictions["null"] = stats.null_prediction(h, folds)[:, 0]
    scores["null"] = score(predictions["null"][:, None])
    return scores, predictions, penalties


# Return per-unit effects, permutation tests, predictions and selected penalties.
# Constant-response units receive zero test statistics and p=1.
def analyze_population(x, h, anchors, folds, permutations, seed, network):
    scores, predictions, penalties = effects(x, h, folds)
    response = h[:, 0]
    sd = response.std(0)
    constant = sd <= 1e-10
    z = (response - response.mean(0)) / np.where(constant, 1, sd)
    observed, p = inference(x, z, anchors, permutations, seed)
    observed[:, constant] = 0
    p[:, constant] = 1
    design = np.column_stack(
        [np.ones(len(x)), (x[:, 0] - x[:, 0].mean(0)) / x[:, 0].std(0)]
    )
    coefficients = np.linalg.lstsq(design, z, rcond=None)[0]
    units = pd.DataFrame(
        dict(
            network=network,
            neuron=np.arange(h.shape[-1]),
            activity_sd=sd,
            constant_activity=constant,
            full_r2=scores["full"],
            null_r2=scores["null"],
            delta_r2=scores["full"] - scores["null"],
        )
    )
    for i, v in enumerate(VARIABLES):
        units["alpha_" + v] = coefficients[i + 1]
        units["without_" + v + "_r2"] = scores["without_" + v]
        units["delta_r2_" + v + "_unique"] = scores["full"] - scores["without_" + v]
    for j, test in enumerate(TESTS):
        units[test + "_F"] = observed[j]
        units[test + "_p"] = p[j]
    return units, predictions, penalties


def correct(units):
    # Joint family includes every available population and all four hypotheses.
    p = units[[t + "_p" for t in TESTS]].to_numpy().T
    adjusted = holm(p)
    for j, t in enumerate(TESTS):
        units[t + "_p_holm"] = adjusted[j]
    units["selectivity_class"] = classify(units)
    return units
