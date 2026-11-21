import numpy as np
import pytest
from four_module_network._support import _bold as bold


def data():
    rng = np.random.default_rng(9)
    return {
        s: (rng.normal(size=(6, 160, 3)), rng.normal(size=(6, 160, 8)))
        for s in ["train", "test"]
    }


def test_corrected_invariant_to_session_offsets_and_task_window():
    d = data()
    rng = np.random.default_rng(10)
    shifted = {
        s: tuple(a + rng.uniform(10, 100, (len(a), 1, a.shape[-1])) for a in pair)
        for s, pair in d.items()
    }
    a, diag = bold.prepare(d)
    b, _ = bold.prepare(shifted)
    for split in a:
        for x, y in zip(a[split], b[split]):
            assert x.shape[1] == 40
            np.testing.assert_allclose(x, y, atol=1e-12)
    filtered = bold.detrend(bold.forward(bold.center(d["train"][1]), 0.25))
    np.testing.assert_allclose(diag["response_sd"], filtered[:, 16:56].std((0, 1)))


def test_constants_and_reference_scale():
    d = data()
    d["train"][1][:, :, 0] = 4
    with pytest.raises(ValueError, match="Near-constant"):
        bold.prepare(d)
    rng = np.random.default_rng(4)
    x = rng.normal(size=(10, 320))
    np.testing.assert_allclose(bold.landmark_scale(x), bold.landmark_scale(x + 100))


def test_network_streams_distinct_and_reproducible():
    seeds = [bold.stream_seed(n, s) for n in range(18, 48) for s in [1, 2, 3, 11, 12]]
    assert len(set(seeds)) == len(seeds)
    assert bold.stream_seed(18, 11) == bold.stream_seed(18, 11)


def test_landmark_reference_excludes_startup():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(12, 320))
    changed = x.copy()
    changed[:, :20] = rng.normal(100, 50, (12, 20))
    np.testing.assert_allclose(bold.landmark_scale(x), bold.landmark_scale(changed))
    # Causal filtering also excludes activity after the reference interval.
    changed[:, 180:] += 1000
    np.testing.assert_allclose(bold.landmark_scale(x), bold.landmark_scale(changed), atol=1e-12)
