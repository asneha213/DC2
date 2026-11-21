# Shared region order, paired reward randomness, and false-discovery correction.
# PairedRewards assigns one reproducible outcome per opportunity and episode.
# fdr applies Benjamini–Hochberg to the test family passed by the caller.

import numpy as np

REGIONS = ["VIS", "HPC", "BG", "MOTOR"]


class PairedRewards:
    """Same delivery outcome for the kth opportunity of each paired episode."""

    def __init__(self, n, seed):
        self.u = np.random.default_rng(np.random.SeedSequence([seed, 8501])).random(
            (n, 64)
        )
        self.count = np.zeros(n, dtype=int)

    def binomial(self, counts, p):
        result = np.zeros(len(counts), dtype=int)
        for i in np.flatnonzero(counts):
            k = int(counts[i])
            j = self.count[i]
            assert j + k <= self.u.shape[1]
            result[i] = (self.u[i, j : j + k] < p).sum()
            self.count[i] += k
        return result


# Benjamini–Hochberg adjusted p-values in the input order.
def fdr(p):
    p = np.asarray(p)
    order = np.argsort(p)
    m = len(p)
    ranked = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    return out


def holm(p):
    p = np.asarray(p)
    idx = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate(p[idx] * (len(p) - np.arange(len(p)))))
    out = np.empty(len(p))
    out[idx] = adj
    return out
