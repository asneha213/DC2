"""Compare recomputed manuscript data with preserved original results."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results_four_module_hpc_module_only_seed18"
NEW = ROOT / "artifacts/four_module_refactor"


def compare(a, b):
    maxdiff = 0.0
    if a.suffix == ".npz":
        with np.load(a) as x, np.load(b) as y:
            assert set(x.files) == set(y.files), (a, "keys")
            pairs = [(k, x[k], y[k]) for k in x.files]
    else:
        x = pd.read_csv(a)
        y = pd.read_csv(b)
        assert list(x.columns) == list(y.columns), (a, "columns")
        pairs = [(k, x[k].to_numpy(), y[k].to_numpy()) for k in x]
    for key, x, y in pairs:
        assert x.shape == y.shape, (a, key, "shape")
        if np.issubdtype(x.dtype, np.number):
            np.testing.assert_allclose(
                x, y, rtol=1e-9, atol=1e-11, equal_nan=True, err_msg=f"{a}:{key}"
            )
            d = np.abs(x.astype(float) - y.astype(float))
            finite = d[np.isfinite(d)]
            maxdiff = max(maxdiff, float(finite.max()) if finite.size else 0.0)
        else:
            np.testing.assert_array_equal(x, y, err_msg=f"{a}:{key}")
    return maxdiff


def main():
    records = []
    groups = [
        (NEW / "figure5a_d", SOURCE),
        (NEW / "figure5i_n/evaluation", SOURCE / "figure5_evaluation"),
        (NEW / "figure5i_n/analysis", SOURCE / "figure5_gated_reward_outcome_analysis"),
        (NEW / "figure6/analysis", SOURCE / "manuscript_replication/figure6_analysis"),
    ]
    for new, old in groups:
        assert new.exists(), new
        for a in sorted(new.rglob("*")):
            if a.suffix not in (".csv", ".npz"):
                continue
            b = old / a.relative_to(new)
            assert b.exists(), b
            records.append(
                dict(
                    file=str(a.relative_to(ROOT)), max_absolute_difference=compare(a, b)
                )
            )
    result = dict(
        files_compared=len(records),
        max_absolute_difference=max(r["max_absolute_difference"] for r in records),
        files=records,
    )
    (NEW / "numerical_comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
