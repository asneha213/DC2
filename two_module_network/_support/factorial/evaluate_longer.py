"""Evaluate a completed matched seed subset without touching manuscript figures.

Usage: python -m two_module_network._support.factorial.evaluate_longer --seeds 8
Select validation-best checkpoints after the requested budget; evaluate on the
original paired held-out episodes. Fixed references use the same seed groups.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from two_module_network._paths import ROOT
from two_module_network._support._evaluation import restore
from two_module_network._support.factorial.figure2c_e import ORDER
from two_module_network._support.factorial.figure2c_e import replay
from two_module_network._support.factorial.figure2c_e import contrasts
from two_module_network._support.factorial.figure2c_e import draw
from two_module_network._support.factorial.run_longer import plot_curves
from two_module_network._support.factorial.run_longer import DEFAULT_OUT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--updates", type=int, default=2200)
    p.add_argument("--plot-only", action="store_true")
    opts = p.parse_args()
    if not 2 <= opts.seeds <= 10:
        p.error("seeds must be between 2 and 10")
    seeds = list(range(1, opts.seeds + 1))
    out = opts.run / f"evaluation_{opts.seeds}_seeds"
    out.mkdir(parents=True, exist_ok=True)
    # Validate the entire paired cohort before evaluating any models.
    for condition in ORDER:
        for seed in seeds:
            folder = opts.run / "training" / condition / f"seed_{seed}"
            complete = json.loads((folder / "completed.json").read_text())
            audit = json.loads((folder / "original_550_audit.json").read_text())
            assert complete["updates"] == opts.updates
            assert audit["weights_bitwise_equal"]
    torch.set_num_threads(1)
    if not opts.plot_only:
        rows, traces, provenance = [], {}, []
        with threadpool_limits(limits=1):
            for condition in ORDER:
                for seed in seeds:
                    path = (
                        opts.run
                        / "training"
                        / condition
                        / f"seed_{seed}/checkpoints/{condition}_seed_{seed}_best.pt"
                    )
                    a, b, saved = restore(path)
                    assert saved["args"]["updates"] == opts.updates
                    valid = replay(
                        a,
                        b,
                        saved,
                        condition,
                        20000000 + seed,
                        saved["args"]["eval_episodes"],
                    )
                    validation = np.abs(valid.x[:, 1:] - valid.target[:, 1:]).mean()
                    np.testing.assert_allclose(
                        validation, saved["eval_mae"], rtol=0, atol=1e-10
                    )
                    values = []
                    for batch in range(8):
                        env = replay(
                            a, b, saved, condition, 30000000 + seed * 100 + batch, 192
                        )
                        values.append(np.abs(env.x[:, 1:] - env.target[:, 1:]).mean())
                    env = replay(a, b, saved, condition, 91000001, 1)
                    if "target" in traces:
                        np.testing.assert_array_equal(traces["target"], env.target[0])
                    traces["target"] = env.target[0]
                    traces[f"{condition}_{seed}"] = env.x[0]
                    rows.append(
                        dict(
                            condition=condition,
                            seed=seed,
                            mae=np.mean(values),
                            selected_update=saved["update"],
                            validation_mae=validation,
                        )
                    )
                    provenance.append(
                        dict(
                            condition=condition,
                            seed=seed,
                            checkpoint=str(path.resolve()),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        )
                    )
                    print(
                        f"{condition} seed {seed}: MAE={np.mean(values):.6f}, selected update={saved['update']}",
                        flush=True,
                    )
        # Reuse fixed-controller results only for exactly matching episode groups.
        original = ROOT / "artifacts/two_module_factorial/figure2c_e"
        old = pd.read_csv(original / "tracking_by_seed.csv")
        fixed = old[old.condition.isin(["inverse", "zero"]) & old.seed.isin(seeds)]
        assert len(fixed) == 2 * len(seeds)
        data = pd.concat([pd.DataFrame(rows), fixed], ignore_index=True)
        with np.load(original / "trajectories.npz") as previous:
            np.testing.assert_array_equal(previous["target"], traces["target"])
            for key in ("inverse_1", "zero_1"):
                traces[key] = previous[key]
        np.savez_compressed(out / "trajectories.npz", **traces)
        data.to_csv(out / "tracking_by_seed.csv", index=False)
        summary = data.groupby("condition").mae.agg(["mean", "std", "count"])
        summary["sem"] = summary["std"] / np.sqrt(summary["count"])
        summary.loc[["inverse", "zero"], ["std", "sem"]] = np.nan
        summary.to_csv(out / "summary.csv")
        contrasts(data, out)
        comparison = data.merge(
            old[old.seed.isin(seeds)],
            on=["condition", "seed"],
            suffixes=("_2200", "_550"),
        )
        comparison["mae_change"] = comparison.mae_2200 - comparison.mae_550
        comparison.to_csv(out / "paired_budget_comparison.csv", index=False)
        for name in ("inverse", "zero"):
            metadata = json.loads((original / f"{name}_methods.json").read_text())
            metadata.update(episodes=1536 * len(seeds), evaluation_groups=len(seeds))
            (out / f"{name}_methods.json").write_text(json.dumps(metadata, indent=2))
        (out / "provenance.json").write_text(
            json.dumps(
                dict(
                    checkpoints=provenance,
                    updates=opts.updates,
                    seeds=seeds,
                    episodes_per_seed=1536,
                    selection="Validation-best; all completed seeds 1..N; no performance exclusions",
                    fixed_reference_source=str(original.resolve()),
                ),
                indent=2,
            )
        )
    draw(out)
    plot_curves(opts.run, seeds=seeds, destination=out)
    print(f"Figures and tables: {out}", flush=True)


if __name__ == "__main__":
    main()
