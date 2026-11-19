"""Recompute all three conditions and acute EC ablation from checkpoints."""

# Analysis behind Figure 4c–f. Reevaluate all conditions and predictive models
# with acute EC removal. Acute means the input is removed only during evaluation;
# the separately trained no-EC control is a different experimental condition.
# recompute writes analysis tables to its supplied output directory.

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, t
from ._paths import REGIMES, checkpoint_path
from ._evaluation import restore, replay, rollout


# Compute predictive-versus-control differences from matched per-seed results.
def comparisons(data_dir, output):
    OUT = Path(data_dir)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    a = (
        pd.read_csv(OUT / "tracking_by_seed.csv")
        .pivot(index="seed", columns="regime", values="true_mae")
        .sort_index()
    )
    b = (
        pd.read_csv(OUT / "acute_ec_ablation_by_seed.csv")
        .set_index("seed")
        .sort_index()
    )
    rows = []
    for panel, label, x, y in [
        ("4d", "Predictive vs reconstruction (no EC)", a.prediction, a.no_ec),
        ("4d", "Predictive vs raw delayed state", a.prediction, a.raw),
        ("4f", "Intact EC vs test-time EC zeroed", b.intact, b.ec_zeroed),
    ]:
        assert (
            x.index.equals(y.index)
            and len(x) == 10
            and not x.isna().any()
            and not y.isna().any()
        )
        d = x - y
        n = len(d)
        se = d.std(ddof=1) / np.sqrt(n)
        result = ttest_rel(x, y, alternative="two-sided")
        ci = t.ppf(0.975, n - 1) * se
        rows.append(
            dict(
                panel=panel,
                comparison=label,
                n_pairs=n,
                mean_first=x.mean(),
                mean_second=y.mean(),
                mean_difference_first_minus_second=d.mean(),
                ci95_low=d.mean() - ci,
                ci95_high=d.mean() + ci,
                t=result.statistic,
                df=n - 1,
                p_two_sided=result.pvalue,
                paired_cohen_dz=d.mean() / d.std(ddof=1),
            )
        )
    r = pd.DataFrame(rows)
    order = np.argsort(r.p_two_sided.to_numpy())
    adjusted = np.empty(len(r))
    adjusted[order] = np.minimum(
        1,
        np.maximum.accumulate(
            r.p_two_sided.to_numpy()[order] * (len(r) - np.arange(len(r)))
        ),
    )
    r["p_holm_three_comparisons"] = adjusted
    r.to_csv(output / "paired_tracking_tests.csv", index=False)
    return r


# Load checkpoints, evaluate conditions, then write the tracking plot inputs.
def recompute(out, checkpoint_root=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    traces = {}
    tracking = []
    ablations = []
    for regime in REGIMES:
        for seed in range(1, 11):
            a, b, c = restore(checkpoint_path(regime, seed, checkpoint_root))
            env = replay(a, b, c, 91000001, 1)
            if "target" in traces:
                np.testing.assert_array_equal(traces["target"], env.target[0])
            traces["target"] = env.target[0]
            traces[f"{regime}_{seed}"] = env.x[0]
            _, valid = rollout(a, b, c, 20000000 + seed, c["args"]["eval_episodes"])
            np.testing.assert_allclose(
                valid["true_mae"], c["eval_mae"], atol=1e-10, rtol=0
            )
            metrics = [
                rollout(a, b, c, 30000000 + seed * 100 + batch, 192)[1]
                for batch in range(8)
            ]
            tracking.append(
                dict(
                    regime=regime,
                    seed=seed,
                    selected_update=c["update"],
                    validation_mae=c["eval_mae"],
                    **{k: np.mean([v[k] for v in metrics]) for k in metrics[0]},
                )
            )
            if regime == "prediction":
                for batch in range(8):
                    for condition, zero in [("intact", False), ("ec_zeroed", True)]:
                        ev = replay(a, b, c, 92000000 + seed * 100 + batch, 192, zero)
                        ablations.append(
                            dict(
                                seed=seed,
                                batch=batch,
                                condition=condition,
                                mae=np.abs(ev.x[:, 1:] - ev.target[:, 1:]).mean(),
                            )
                        )
            print(f"Tracking {regime} seed {seed}", flush=True)
    np.savez_compressed(out / "trajectories.npz", **traces)
    pd.DataFrame(tracking).to_csv(out / "tracking_by_seed.csv", index=False)
    ab = pd.DataFrame(ablations)
    ab.to_csv(out / "acute_ec_ablation_batches.csv", index=False)
    ab.groupby(["seed", "condition"]).mae.mean().unstack().to_csv(
        out / "acute_ec_ablation_by_seed.csv"
    )
    comparisons(out, out)
