"""Tracking stages: fresh weights, fixed controllers, readouts and plots."""

from pathlib import Path
from types import SimpleNamespace
import json
import time
import numpy as np
import pandas as pd
import torch
from reproduction.__main__ import CONDITIONS


def checkpoint(root, condition, seed):
    c = "prediction_ec" if condition == "prediction" else condition
    return (
        root
        / "tracking/training"
        / c
        / f"seed_{seed}/checkpoints/{c}_seed_{seed}_best.pt"
    )


def train(cfg, seed, condition):
    from two_module_network._support.factorial.run_longer import train_one

    root = Path(cfg["root"])
    run = root / "tracking"
    dest = run / "training" / condition / f"seed_{seed}"
    if (dest / "completed.json").exists():
        saved = json.loads((dest / "completed.json").read_text())
        if saved["updates"] != cfg["tracking_updates"]:
            raise ValueError("Training budget differs")
    else:
        # A tracking optimizer snapshot is diagnostic, not a supported trainer resume.
        # Retain an interrupted attempt, then restart this seed deterministically.
        if dest.exists() and any(dest.iterdir()):
            backup = root / "interrupted" / f"{condition}_seed_{seed}_{time.time_ns()}"
            backup.parent.mkdir(parents=True, exist_ok=True)
            dest.rename(backup)
        train_one(
            SimpleNamespace(
                out=run,
                condition=condition,
                seed=seed,
                updates=cfg["tracking_updates"],
                audit_original_550=False,
            )
        )
    return [
        checkpoint(root, condition, seed),
        dest / "completed.json",
        dest / "periodic_evaluation.csv",
    ]


def evaluate(cfg):
    from two_module_network._support._evaluation import restore, digest
    from two_module_network._support.factorial.figure2c_e import replay, contrasts
    from two_module_network._support.factorial import (
        inverse_controller,
        zero_controller,
    )
    from two_module_network.task import TaskConfig
    from scipy.stats import ttest_rel

    root = Path(cfg["root"])
    out = root / "tracking/evaluation"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    traces = {}
    records = []
    acute = []
    seeds = cfg["tracking_seeds"]
    batches = cfg["tracking_eval_batches"]
    episodes = cfg["tracking_eval_episodes"]
    task = None
    for seed in seeds:
        for condition in CONDITIONS:
            path = checkpoint(root, condition, seed)
            a, b, saved = restore(path)
            assert saved["args"]["updates"] == cfg["tracking_updates"]
            valid = replay(
                a, b, saved, condition, 20000000 + seed, saved["args"]["eval_episodes"]
            )
            np.testing.assert_allclose(
                np.abs(valid.x[:, 1:] - valid.target[:, 1:]).mean(),
                saved["eval_mae"],
                atol=1e-10,
                rtol=0,
            )
            task = TaskConfig(**saved["args"]["task_config_values"])
            values = []
            zeroed = []
            for batch in range(batches):
                env = replay(
                    a, b, saved, condition, 30000000 + seed * 100 + batch, episodes
                )
                values.append(np.abs(env.x[:, 1:] - env.target[:, 1:]).mean())
                if condition == "prediction_ec":
                    env = replay(
                        a,
                        b,
                        saved,
                        condition,
                        30000000 + seed * 100 + batch,
                        episodes,
                        remove_ec=True,
                    )
                    zeroed.append(np.abs(env.x[:, 1:] - env.target[:, 1:]).mean())
            if zeroed:
                acute.append(
                    dict(seed=seed, intact=np.mean(values), ec_zeroed=np.mean(zeroed))
                )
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
                    validation_mae=saved["eval_mae"],
                )
            )
            records.append(
                dict(
                    condition=condition, seed=seed, path=str(path), sha256=digest(path)
                )
            )
    for condition in ["inverse", "zero"]:

        def run(seed, n):
            return (
                inverse_controller.replay(task, seed, n, "preview")
                if condition == "inverse"
                else zero_controller.replay(task, seed, n)
            )

        for seed in seeds:
            values = []
            for batch in range(batches):
                env = run(30000000 + seed * 100 + batch, episodes)
                values.append(np.abs(env.x[:, 1:] - env.target[:, 1:]).mean())
            rows.append(dict(condition=condition, seed=seed, mae=np.mean(values)))
        env = run(91000001, 1)
        np.testing.assert_array_equal(traces["target"], env.target[0])
        traces[f"{condition}_1"] = env.x[0]
    data = pd.DataFrame(rows)
    data.to_csv(out / "tracking_by_seed.csv", index=False)
    contrasts(data, out)
    np.savez_compressed(out / "trajectories.npz", **traces)
    acute = pd.DataFrame(acute)
    acute.to_csv(out / "acute_ec_ablation_by_seed.csv", index=False)
    test = ttest_rel(acute.ec_zeroed, acute.intact)
    (out / "provenance.json").write_text(
        json.dumps(
            dict(
                checkpoints=records,
                configuration=cfg,
                acute_p=float(test.pvalue),
                fixed_references="Freshly simulated on the same environmental draws; no trained weights",
            ),
            indent=2,
        )
    )
    return list(out.glob("*"))


def decoding(cfg):
    from two_module_network._support import _analysis
    from two_module_network._support._evaluation import rollout_matched

    root = Path(cfg["root"])
    out = root / "tracking/decoding"
    regimes = (
        "prediction",
        "prediction_no_ec",
        "reconstruction_ec",
        "reconstruction_no_ec",
        "raw",
    )
    _analysis.decoding(
        out,
        seeds=cfg["tracking_seeds"],
        regimes=regimes,
        resolver=lambda c, s: checkpoint(root, c, s),
        sampler=rollout_matched,
    )
    return list(out.glob("*.csv")) + list(out.glob("*.json"))


def interventions(cfg):
    from two_module_network._support import _probes, _plotting
    from two_module_network._support.factorial import no_probe_message_shuffle as sh

    root = Path(cfg["root"])
    out = root / "tracking/probes"
    _probes.recompute(
        out,
        seeds=cfg["tracking_seeds"],
        resolver=lambda s: checkpoint(root, "prediction", s),
    )
    _plotting.probes(out, out, seeds=cfg["tracking_seeds"])
    sh.OUT = root / "tracking/shuffle"
    sh.SEEDS = cfg["tracking_seeds"]
    sh.RESOLVER = lambda s: checkpoint(root, "prediction", s)
    sh.evaluate()
    return [out / "figure5c_f.pdf", *sh.OUT.glob("*.csv")]


def figure2(cfg):
    import matplotlib.pyplot as plt
    from two_module_network._support.factorial._task_diagram import draw_tracking_task
    from two_module_network._support.factorial import manuscript_figure as builder

    root = Path(cfg["root"])
    data = root / "tracking/evaluation"
    fig, ax = plt.subplots(figsize=(3, 5))
    draw_tracking_task(ax)
    fig.tight_layout()
    fig.savefig(data / "figure2c_tracking_task.pdf")
    plt.close(fig)
    builder.main(["--data", str(data), "--out", str(root / "figures")])
    return [
        root / "figures/figure2_coordination.pdf",
        root / "figures/figure2_coordination.png",
    ]


def figure3(cfg):
    from two_module_network._support.factorial import figure3_population as p

    root = Path(cfg["root"])
    p.OUT = root / "figures"
    p.DECODING = root / "tracking/decoding"
    p.SHUFFLE = root / "tracking/shuffle"
    p.PROBES = root / "tracking/probes/figure5c_f.pdf"
    p.N_SEEDS = len(cfg["tracking_seeds"])
    p.main()
    return [
        p.OUT / "figure3_representations.pdf",
        p.OUT / "figure3_representations.png",
    ]


def appendix(cfg):
    from two_module_network._support.factorial.run_longer import plot_curves

    root = Path(cfg["root"])
    out = root / "figures/tracking_appendix"
    plot_curves(root / "tracking", seeds=cfg["tracking_seeds"], destination=out)
    return [out / "learning_curves.pdf", out / "learning_curves.csv"]
