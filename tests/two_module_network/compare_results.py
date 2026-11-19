"""Compare the full refactor validation run with all historical manuscript outputs.

Run after all three --recompute jobs complete in artifacts/two_module_refactor.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[2]
O = R / "artifacts/two_module_refactor"
records = []


def csv(old, new, sort=None):
    a = pd.read_csv(old)
    b = pd.read_csv(new)
    if "panel" in a and "panel" in b:
        a["panel"] = a["panel"].replace({"2d": "4d", "2f": "4f"})
    assert set(a.columns) == set(b.columns), (str(new), "columns", set(a) ^ set(b))
    b = b[a.columns]
    if sort:
        a = a.sort_values(sort).reset_index(drop=True)
        b = b.sort_values(sort).reset_index(drop=True)
    assert a.shape == b.shape, (str(new), a.shape, b.shape)
    maxdiff = 0.0
    for c in a:
        if pd.api.types.is_numeric_dtype(a[c]):
            x = a[c].to_numpy(dtype=float)
            y = b[c].to_numpy(dtype=float)
            np.testing.assert_allclose(
                y, x, rtol=1e-10, atol=1e-12, equal_nan=True, err_msg=str(new) + " " + c
            )
            d = np.abs(x - y)
            d = d[np.isfinite(d)]
            if len(d):
                maxdiff = max(maxdiff, float(d.max()))
        else:
            assert a[c].fillna("").tolist() == b[c].fillna("").tolist(), (str(new), c)
    records.append(
        {
            "file": str(new.relative_to(R)),
            "reference": str(old.relative_to(R)),
            "kind": "csv",
            "max_absolute_difference": maxdiff,
        }
    )


def npz(old, new):
    with np.load(old) as a, np.load(new) as b:
        assert set(a.files) == set(b.files), (str(new), a.files, b.files)
        maxdiff = 0.0
        exact = True
        for key in a:
            np.testing.assert_allclose(
                a[key],
                b[key],
                rtol=1e-10,
                atol=1e-12,
                equal_nan=True,
                err_msg=str(new) + " " + key,
            )
            exact &= np.array_equal(a[key], b[key], equal_nan=True)
            if a[key].size:
                maxdiff = max(maxdiff, float(np.nanmax(np.abs(a[key] - b[key]))))
    records.append(
        {
            "file": str(new.relative_to(R)),
            "reference": str(old.relative_to(R)),
            "kind": "npz",
            "bitwise_equal": bool(exact),
            "max_absolute_difference": maxdiff,
        }
    )


a = R / "results_no_ec_single_action_figure2"
b = O / "figure4c_f/data"
npz(a / "trajectories.npz", b / "trajectories.npz")
for n in [
    "tracking_by_seed.csv",
    "acute_ec_ablation_batches.csv",
    "acute_ec_ablation_by_seed.csv",
    "paired_t_tests_2d_2f.csv",
]:
    csv(
        a / n,
        b / ("paired_tracking_tests.csv" if n == "paired_t_tests_2d_2f.csv" else n),
        ["regime", "seed"] if n == "tracking_by_seed.csv" else None,
    )
a = R / "results_figure3_new_task_probes"
b = O / "figure5c_f/data"
for seed in range(1, 11):
    npz(a / f"seed_{seed}.npz", b / f"seed_{seed}.npz")
csv(a / "contexts.csv", b / "contexts.csv")
a = R / "results_no_ec_single_action_decoding"
b = O / "figure5a_b/decoding"
for n in [
    "tracking_by_seed.csv",
    "decoding_by_seed.csv",
    "summary.csv",
    "current_delayed_correlations.csv",
    "training_curves.csv",
]:
    sort = {
        "tracking_by_seed.csv": ["regime", "seed"],
        "decoding_by_seed.csv": ["regime", "seed", "population", "variable"],
        "summary.csv": ["regime", "population", "variable"],
        "current_delayed_correlations.csv": ["regime", "seed", "lag"],
        "training_curves.csv": ["regime", "seed", "update"],
    }[n]
    csv(a / n, b / n, sort)
for regime in ["prediction", "no_ec", "raw"]:
    for seed in range(1, 11):
        folder = f"{regime}_seed_{seed}"
        for n in ["sampled_data.npz", "held_out_predictions.npz"]:
            npz(a / folder / n, b / folder / n)
        for n in [
            "sampling.csv",
            "hB_penalties.csv",
            "sensory_history_penalties.csv",
            "sensory_ec_history_penalties.csv",
        ] + (["hA_penalties.csv"] if regime != "raw" else []):
            csv(a / folder / n, b / folder / n)
# Full selectivity outputs are included once all 30 jobs finish.
a = R / "results_no_ec_single_action_selectivity"
b = O / "figure5a_b/selectivity"
complete = (b / "summary.csv").exists()
for regime in ["prediction", "no_ec", "raw"]:
    for seed in range(1, 11):
        folder = f"{regime}_seed_{seed}"
        if not (b / folder / "methods.json").exists():
            continue
        csv(a / folder / "unit_selectivity.csv", b / folder / "unit_selectivity.csv")
        for pop in ["A", "B"] if regime != "raw" else ["B"]:
            npz(
                a / folder / f"{pop}_held_out_encoding.npz",
                b / folder / f"{pop}_held_out_encoding.npz",
            )
            csv(
                a / folder / f"{pop}_ridge_penalties.csv",
                b / folder / f"{pop}_ridge_penalties.csv",
            )
if complete:
    for n in [
        "summary.csv",
        "all_units.csv",
        "proportions_by_seed.csv",
        "raw_holm_family_sensitivity.csv",
    ]:
        csv(a / n, b / n)
report = {
    "full_selectivity_complete": complete,
    "compared_files": len(records),
    "largest_absolute_difference": max(x["max_absolute_difference"] for x in records),
    "comparisons": records,
}
(O / "numerical_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "comparisons"}, indent=2))
assert (
    complete
), "Full selectivity comparison requires all 30 completed models and summaries"
