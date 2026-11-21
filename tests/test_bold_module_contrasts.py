import numpy as np
import pandas as pd
from four_module_network._support.bold_module_contrasts import compute
from four_module_network._support.bold_module_contrasts import REGIONS


def test_contrasts_are_paired_and_ignore_shared_seed_offsets():
    rng = np.random.default_rng(71)
    rows = []
    for seed in range(18, 48):
        for proxy in ["activity", "updating"]:
            for comparison in ["a", "b", "c", "d", "e", "f"]:
                for j, region in enumerate(REGIONS):
                    rows.append(
                        dict(
                            seed=seed,
                            proxy=proxy,
                            comparison=comparison,
                            region=region,
                            value=j + rng.normal(),
                            unit="test",
                        )
                    )
    data = pd.DataFrame(rows)
    first, paired = compute(data)
    shifted = data.copy()
    shifted["value"] += 1000 * shifted.seed
    second, _ = compute(shifted)
    np.testing.assert_allclose(
        first[["mean", "ci_low", "ci_high", "p_holm120"]],
        second[["mean", "ci_low", "ci_high", "p_holm120"]],
        atol=1e-9,
    )
    assert len(first) == 120 and len(paired) == 3600
    assert (first.p_holm120 >= first.p).all()
