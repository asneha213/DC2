"""Evaluate a fixed zero-nominal-command reference on the matched test episodes.

External command probes and process noise remain active. Thus zero nominal
commands do not imply zero actual issued commands or a stationary plant.
Evaluation groups pair environmental draws with neural seeds; they are not
independently trained controllers. No checkpoint or factorial test is changed.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from two_module_network._paths import ROOT
from two_module_network.task import TaskConfig
from two_module_network.task import TrackingTask


def replay(config, seed, episodes):
    """Run the unchanged task with y[t] = 0 at every decision."""
    env = TrackingTask(config, episodes, seed)
    for _ in range(config.horizon):
        env.step(np.zeros(episodes, dtype=float))
    return env


def add_reference(out):
    out = Path(out)
    provenance = json.loads((out / "provenance.json").read_text())
    config = TaskConfig(**provenance["training"]["task_config_values"])
    data = pd.read_csv(out / "tracking_by_seed.csv")
    data = data.loc[data.condition != "zero"].copy()
    with np.load(out / "trajectories.npz") as z:
        traces = {k: z[k] for k in z.files if not k.startswith("zero_")}
    rows, batches = [], []
    for group in range(1, 11):
        values = []
        for batch in range(8):
            seed = 30000000 + group * 100 + batch
            env = replay(config, seed, 192)
            mae = np.abs(env.x[:, 1:] - env.target[:, 1:]).mean()
            values.append(mae)
            batches.append(
                dict(
                    evaluation_group=group,
                    batch=batch,
                    environment_seed=seed,
                    episodes=192,
                    mae=mae,
                )
            )
        rows.append(
            dict(
                condition="zero",
                seed=group,
                mae=np.mean(values),
                selected_update=np.nan,
                validation_mae=np.nan,
            )
        )
    env = replay(config, 91000001, 1)
    np.testing.assert_array_equal(traces["target"], env.target[0])
    traces["zero_1"] = env.x[0]
    data = pd.concat([data, pd.DataFrame(rows)], ignore_index=True)
    data.to_csv(out / "tracking_by_seed.csv", index=False)
    pd.DataFrame(batches).to_csv(out / "zero_evaluation_batches.csv", index=False)
    np.savez_compressed(out / "trajectories.npz", **traces)
    summary = data.groupby("condition").mae.agg(["mean", "std", "count"])
    summary["sem"] = summary["std"] / np.sqrt(summary["count"])
    for key in ("inverse", "zero"):
        if key in summary.index:
            summary.loc[key, ["std", "sem"]] = np.nan
    summary.to_csv(out / "summary.csv")
    metadata = dict(
        controller="Zero nominal command",
        nominal_command=0,
        external_probes="Retained unchanged",
        process_noise="Retained unchanged",
        training="None",
        episodes=15360,
        evaluation_groups=10,
        scoring="Mean absolute state-target error at steps 1 through 128",
        illustrative_episode_seed=91000001,
        inference="Excluded from trained-seed SEM and factorial tests",
    )
    (out / "zero_methods.json").write_text(json.dumps(metadata, indent=2))
    provenance["zero_reference"] = metadata
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return float(summary.loc["zero", "mean"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/two_module_factorial/figure2c_e"
    )
    args = parser.parse_args()
    print("Zero-command MAE:", add_reference(args.out))
    from two_module_network._support.factorial.figure2c_e import draw

    draw(args.out)


if __name__ == "__main__":
    main()
