import numpy as np
from four_module_network._support.bold_permutation import permutations


def test_fast_permutation_scores_match_direct_refits():
    rng = np.random.default_rng(2)
    xt = rng.normal(size=(12, 8, 3))
    xs = rng.normal(size=(17, 8, 3))
    yt = xt @ rng.normal(size=(3, 2)) + rng.normal(size=(12, 8, 2))
    ys = xs @ rng.normal(size=(3, 2)) + rng.normal(size=(17, 8, 2))
    observed, draws, (rtr, rte), (ftr, fte) = permutations(
        xt, yt, xs, ys, [0, 1], 2, 4, np.random.default_rng(9)
    )
    rng = np.random.default_rng(9)

    def direct(a, b):
        tr = xt.reshape(-1, 3)
        te = xs.reshape(-1, 3)
        a = a.reshape(-1, 2)
        b = b.reshape(-1, 2)
        b0 = np.linalg.lstsq(tr[:, :2], a, rcond=1e-9)[0]
        bf = np.linalg.lstsq(tr, a, rcond=1e-9)[0]
        return (
            ((b - te[:, :2] @ b0) ** 2).mean(0) - ((b - te @ bf) ** 2).mean(0)
        ) / b.var(0)

    np.testing.assert_allclose(observed, direct(yt, ys), atol=1e-12)
    for k in range(4):
        a = ftr + rtr[rng.permutation(len(yt))]
        b = fte + rte[rng.permutation(len(ys))]
        np.testing.assert_allclose(draws[k], direct(a, b), atol=1e-12)


def test_gain_restricted_shuffle_preserves_membership():
    from four_module_network._support.bold_permutation_stratified import WithinGain

    tr = np.linspace(0.4, 1.6, 12)
    te = np.linspace(0.4, 1.6, 20)
    shuffle = WithinGain(tr, te, 42)
    for n in [12, 20]:
        order = shuffle.permutation(n)
        np.testing.assert_array_equal(np.sort(order), np.arange(n))
        np.testing.assert_array_equal(shuffle.groups[n][order], shuffle.groups[n])
