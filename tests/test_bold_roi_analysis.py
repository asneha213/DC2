from itertools import product
import numpy as np
from scipy.stats import ttest_rel
from four_module_network._support.bold_roi_analysis import gg_anova
from four_module_network._support.bold_roi_analysis import cm_interval
from four_module_network._support.bold_roi_analysis import signflip


def test_two_level_anova_matches_paired_t_and_gg_bounds():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(30, 2))
    r = gg_anova(x)
    assert abs(r["epsilon_GG"] - 1) < 1e-12
    np.testing.assert_allclose(r["F"], ttest_rel(x[:, 0], x[:, 1]).statistic ** 2)
    np.testing.assert_allclose(r["p"], ttest_rel(x[:, 0], x[:, 1]).pvalue)
    y = rng.normal(size=(30, 4)) * [1, 2, 3, 4]
    assert 1 / 3 <= gg_anova(y)["epsilon_GG"] <= 1


def test_within_subject_intervals_ignore_subject_offsets():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(30, 4))
    _, width = cm_interval(x)
    _, shifted = cm_interval(x + rng.normal(size=(30, 1)) * 100)
    np.testing.assert_allclose(width, shifted, atol=1e-12)


def test_signflip_two_sided_scale_invariance_and_counts():
    signs = np.array(list(product([-1, 1], repeat=4)), dtype=float)
    v = np.arange(1, 5, dtype=float)[:, None]
    np.testing.assert_allclose(signflip(v, signs), 3 / 17)
    np.testing.assert_allclose(signflip(v, signs), signflip(-100 * v, signs))
