"""Fixed inverse-dynamics reference with privileged state and command history.

This is not a trained model or a member of the matched factorial design.
At time t, propagate the true current state through the d already-issued
commands that will execute next. Choose the bounded command whose noiseless
plant response would reach a supplied target at t+d+1. Unknown future noise
and the current command probe are never read or cancelled.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from two_module_network._paths import ROOT
from two_module_network.task import TaskConfig
from two_module_network.task import TrackingTask


def command(state, issued_history, target, config, time):
    """Return the nominal inverse command and predicted pre-action state.

    issued_history contains only commands before `time`; zero supplies initial
    empty actuator slots. The target is explicit so preview access is auditable.
    Clipping occurs before arctanh using the actual bounded command authority.
    """
    if config.plant_kind != "linear":
        raise ValueError("This inverse is derived for the linear-persistence plant")
    assert issued_history.shape == (len(state), time)
    predicted = np.asarray(state, dtype=float).copy()
    for k in range(config.action_delay):
        index = time + k - config.action_delay
        previous = issued_history[:, index] if index >= 0 else np.zeros_like(predicted)
        predicted = config.persistence * predicted + config.gain * np.tanh(previous)
    drive = (np.asarray(target) - config.persistence * predicted) / config.gain
    nominal = np.arctanh(np.clip(drive, -np.tanh(1.0), np.tanh(1.0)))
    return nominal, predicted


def replay(config, seed, episodes, target_mode):
    if target_mode not in ("current", "preview"):
        raise ValueError(target_mode)
    env = TrackingTask(config, episodes, seed)
    for time in range(config.horizon):
        target_time = (
            time
            if target_mode == "current"
            else min(time + config.action_delay + 1, config.horizon)
        )
        nominal, _ = command(
            env.x[:, time],
            env.issued[:, :time],
            env.target[:, target_time],
            config,
            time,
        )
        env.step(nominal)
    return env


def add_reference(out, target_mode):
    """Add ten paired evaluation blocks, not ten fictitious training seeds."""
    config = TaskConfig(
        **json.loads((Path(__file__).parents[2] / "task_config.json").read_text())
    )
    data = pd.read_csv(out / "tracking_by_seed.csv")
    data = data[data.condition != "inverse"].copy()
    with np.load(out / "trajectories.npz") as z:
        traces = {k: z[k] for k in z.files if not k.startswith("inverse_")}
    rows = []
    batch_rows = []
    for group in range(1, 11):
        values = []
        for batch in range(8):
            seed = 30000000 + group * 100 + batch
            env = replay(config, seed, 192, target_mode)
            value = np.abs(env.x[:, 1:] - env.target[:, 1:]).mean()
            values.append(value)
            batch_rows.append(
                dict(
                    evaluation_group=group,
                    batch=batch,
                    environment_seed=seed,
                    episodes=192,
                    mae=value,
                )
            )
        rows.append(
            dict(
                condition="inverse",
                seed=group,
                mae=np.mean(values),
                selected_update=np.nan,
                validation_mae=np.nan,
            )
        )
    env = replay(config, 91000001, 1, target_mode)
    np.testing.assert_array_equal(traces["target"], env.target[0])
    traces["inverse_1"] = env.x[0]
    data = pd.concat([data, pd.DataFrame(rows)], ignore_index=True)
    data.to_csv(out / "tracking_by_seed.csv", index=False)
    pd.DataFrame(batch_rows).to_csv(out / "inverse_evaluation_batches.csv", index=False)
    np.savez_compressed(out / "trajectories.npz", **traces)
    summary = data.groupby("condition").mae.agg(["mean", "std", "count"])
    summary["sem"] = summary["std"] / np.sqrt(summary["count"])
    # There is one fixed controller, so seed-variability error bars do not apply.
    summary.loc["inverse", ["std", "sem"]] = np.nan
    summary.to_csv(out / "summary.csv")
    metadata = dict(
        controller="Hand-built inverse dynamics",
        target_mode=target_mode,
        state="True current physical state",
        command_history="Actual issued commands strictly before t, including past probes",
        model="Known persistence, gain and action delay",
        prediction="Propagate queued commands to x[t+d]; invert x[t+d+1]=a*x[t+d]+g*tanh(u[t])",
        target=(
            "Current true target, held constant over delay"
            if target_mode == "current"
            else "Exact reference at t+d+1; preview is privileged"
        ),
        unknown="Current/future command probes and future process noise are not observed",
        training="None; one fixed controller",
        episodes=15360,
        evaluation_groups=10,
        group_sem="Not plotted: groups are environmental draws, not trained-model replicates",
        interpretation="Privileged diagnostic reference, not a matched neural control or an optimality bound",
    )
    (out / "inverse_methods.json").write_text(json.dumps(metadata, indent=2))
    provenance = json.loads((out / "provenance.json").read_text())
    provenance["inverse_reference"] = metadata
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return data[data.condition == "inverse"].mae.mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/two_module_factorial/figure2c_e"
    )
    p.add_argument("--target-mode", choices=["current", "preview"], default="preview")
    args = p.parse_args()
    print("Inverse MAE:", add_reference(args.out, args.target_mode))
    from two_module_network._support.factorial.figure2c_e import draw

    draw(args.out)


if __name__ == "__main__":
    main()
