"""Shared episode-held-out ridge regression and Holm correction."""

# Numerical helpers for episode-held-out ridge regression and Holm correction.
# X/Y arrays retain episode boundaries: all time samples from an episode stay in
# the same fold. Scaling and penalty selection use training data only.
# These helpers do not read checkpoints or write figures.

import numpy as np

ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])


def standard(a):
    mu = a.mean(0)
    sd = a.std(0)
    return mu, np.where(sd > 1e-10, sd, 1.0)


class RidgeSplit:
    """Cache predictor-side algebra; target scaling is refitted every call."""

    def __init__(self, X, train, test):
        p = X.shape[-1]
        self.train, self.test = train, test
        xt = X[train].reshape(-1, p)
        xv = X[test].reshape(-1, p)
        self.mu, self.sd = standard(xt)
        self.xt = (xt - self.mu) / self.sd
        self.xv = (xv - self.mu) / self.sd
        eig, vectors = np.linalg.eigh(self.xt.T @ self.xt)
        self.eig = np.maximum(eig, 0)
        self.vectors = vectors
        self.test_shape = (len(test), X.shape[1])

    def fit_predict(self, Y, alphas):
        q = Y.shape[-1]
        yt = Y[self.train].reshape(-1, q)
        ym, ys = standard(yt)
        yz = (yt - ym) / ys
        rhs = self.vectors.T @ (self.xt.T @ yz)
        for alpha in alphas:
            coef = self.vectors @ (rhs / (self.eig[:, None] + alpha))
            pred = (self.xv @ coef) * ys + ym
            yield pred.reshape(*self.test_shape, q), coef, ys


# Tune ridge strength on an inner split, then predict outer held-out episodes.
# Y is [episode, time, target]; no time point can cross an episode split.
class EpisodeCV:
    def __init__(self, X, folds):
        self.splits = []
        for fold, (train, test) in enumerate(folds):
            # One inner episode-held-out validation split, never outer-test data.
            inner_test = train[::4]
            inner_train = np.setdiff1d(train, inner_test)
            self.splits.append(
                (RidgeSplit(X, inner_train, inner_test), RidgeSplit(X, train, test))
            )

    def predict(self, Y, metadata=None):
        pred = np.empty_like(Y, dtype=float)
        penalties, coefficients = [], []
        for fold, (inner, outer) in enumerate(self.splits):
            actual = Y[inner.test]
            _, ys = standard(Y[inner.train].reshape(-1, Y.shape[-1]))
            losses = [
                np.mean(((actual - v) / ys) ** 2)
                for v, _, _ in inner.fit_predict(Y, ALPHAS)
            ]
            alpha = ALPHAS[int(np.argmin(losses))]
            fitted, coef, _ = next(outer.fit_predict(Y, [alpha]))
            pred[outer.test] = fitted
            penalties.append(dict(fold=fold, alpha=float(alpha), **(metadata or {})))
            coefficients.append(coef)
        return pred, penalties, coefficients


# Keep per-episode sufficient statistics so resampling preserves time dependence.
def episode_stats(y, pred):
    return ((y - pred) ** 2).sum(1), y.sum(1), (y * y).sum(1)


# Compute R² from episode sums, optionally reweighting whole episodes.
def score_stats(stats, n_times, weights=None):
    sse, sy, sy2 = stats
    if weights is None:
        weights = np.ones((1, len(sse)))
    count = weights.sum(1, keepdims=True) * n_times
    sst = weights @ sy2 - (weights @ sy) ** 2 / count
    return 1 - (weights @ sse) / np.maximum(sst, 1e-12)


def score(y, pred):
    return score_stats(episode_stats(y, pred), y.shape[1])[0]


def null_prediction(Y, folds):
    p = np.empty_like(Y)
    for train, test in folds:
        p[test] = Y[train].mean(axis=(0, 1))
    return p


# Adjust the complete supplied family of p-values while preserving its shape.
def holm(p):
    flat = np.asarray(p).ravel()
    order = np.argsort(flat)
    m = len(flat)
    result = np.empty_like(flat)
    result[order] = np.minimum(
        1, np.maximum.accumulate(flat[order] * (m - np.arange(m)))
    )
    return result.reshape(np.shape(p))
