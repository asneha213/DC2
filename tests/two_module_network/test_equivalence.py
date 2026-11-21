"""Regression checks against frozen pre-refactor code and manuscript checkpoints."""

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

from two_module_network import predictive_communication as new
from two_module_network import task
from two_module_network._support import _evaluation
from two_module_network._support import _statistics
from two_module_network._support import _selectivity
from two_module_network._paths import ROOT
from two_module_network._paths import checkpoint_path
from two_module_network._paths import REGIMES

REFERENCE = ROOT / "scrap/two_module_refactor_reference_2026-11-10"


def load(name):
    spec = importlib.util.spec_from_file_location(
        "reference_" + name, REFERENCE / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    # Historical trainers import their historical task by its original name.
    # Resolve that dependency inside the frozen archive, not the project root.
    sys.path.insert(0, str(REFERENCE))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(REFERENCE))
    return module


def equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            if key != "out":
                equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    elif isinstance(a, float) and np.isnan(a):
        assert np.isnan(b)
    else:
        assert a == b


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.requires_files("scrap/two_module_refactor_reference_2026-11-10")
def test_training_is_bitwise_identical(regime, tmp_path):
    """Three complete PPO updates, all recurrent chunks and four PPO epochs."""
    old = load(
        "train_no_ec_single_action"
        if regime == "no_ec"
        else "train_decorrelated_three_models"
    )
    saved = torch.load(
        checkpoint_path(regime, 1), map_location="cpu", weights_only=False
    )
    kwargs = dict(saved["args"])
    kwargs.update(
        updates=3, envs=3, eval_episodes=5, eval_every=1, batch_envs=4, print_every=3
    )
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        args = SimpleNamespace(**{**kwargs, "out": str(tmp_path / "old")})
        expected = old.run(regime, 7, args, torch.device("cpu"))
        args = SimpleNamespace(**{**kwargs, "out": str(tmp_path / "new")})
        actual = new.run(regime, 7, args, torch.device("cpu"))
    equal(expected, actual)
    equal(
        torch.load(
            tmp_path / f"old/checkpoints/{regime}_seed_7_best.pt", weights_only=False
        ),
        torch.load(
            tmp_path / f"new/checkpoints/{regime}_seed_7_best.pt", weights_only=False
        ),
    )


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("seed", range(1, 11))
def test_checkpoint_architecture_and_methods(regime, seed, request):
    path = checkpoint_path(regime, seed)
    if not path.exists():
        if request.config.getoption("--require-data"):
            pytest.fail(f"Archived checkpoint unavailable: {path}")
        pytest.skip(f"Archived checkpoint unavailable: {path}")
    a, b, c = _evaluation.restore(path)
    config = c["args"]["task_config_values"]
    assert c["args"]["updates"] == 550
    expected = dict(
        envs=48,
        horizon=128,
        lr=3e-4,
        local_coef=0.6,
        gamma=0.985,
        gae_lambda=0.95,
        clip=0.2,
        value_coef=0.5,
        entropy_coef=0.002,
        ppo_epochs=4,
        seq_len=32,
        batch_envs=24,
        eval_every=25,
        eval_episodes=120,
    )
    for k, v in expected.items():
        assert c["args"][k] == v
    assert config == __import__("json").loads(
        (ROOT / "two_module_network/task_config.json").read_text()
    )
    assert b.gru.hidden_size == 64 and b.actor.out_features == 1 and b.plan is None
    assert not any(k.startswith("plan.") for k in c["B"])
    if regime == "raw":
        assert a is None and b.gru.input_size == 2
    else:
        assert a.gru.hidden_size == 64
        assert a.gru.input_size == (3 if regime == "prediction" else 2)
        assert (
            a.local.out_features
            == b.gru.input_size
            == (22 if regime == "prediction" else 2)
        )


def definitions(path):
    tree = ast.parse(Path(path).read_text())
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            # Ignore docstrings; executable statements must remain identical.
            for child in ast.walk(node):
                if (
                    hasattr(child, "body")
                    and isinstance(child.body, list)
                    and child.body
                ):
                    first = child.body[0]
                    if (
                        isinstance(first, ast.Expr)
                        and isinstance(first.value, ast.Constant)
                        and isinstance(first.value.value, str)
                    ):
                        child.body = child.body[1:]
            result[node.name] = ast.dump(node, include_attributes=False)
    return result


@pytest.mark.parametrize(
    "old_file,new_file,names",
    [
        (
            "decorrelated_tracking_task.py",
            "task.py",
            ["TrackingTask", "local_sensory_targets"],
        ),
        (
            "analyze_decorrelated_three_models.py",
            "_evaluation.py",
            ["rollout", "decode"],
        ),
        ("plot_decorrelated_figure2_cde.py", "_evaluation.py", ["replay"]),
        (
            "analyze_lagged_selectivity.py",
            "_statistics.py",
            [
                "standard",
                "RidgeSplit",
                "EpisodeCV",
                "episode_stats",
                "score_stats",
                "score",
                "null_prediction",
            ],
        ),
        ("analyze_single_unit_permutation.py", "_statistics.py", ["holm"]),
        (
            "analyze_three_variable_selectivity.py",
            "_selectivity.py",
            [
                "classify",
                "PartialF",
                "inference",
                "effects",
                "analyze_population",
                "correct",
            ],
        ),
        ("analyze_figure3_new_task_probes.py", "_probes.py", ["run"]),
    ],
)
@pytest.mark.requires_files("scrap/two_module_refactor_reference_2026-11-10")
def test_scientific_algorithms_unchanged(old_file, new_file, names):
    old = definitions(REFERENCE / old_file)
    actual = definitions(ROOT / "two_module_network" / new_file)
    for name in names:
        assert old[name] == actual[name], name


def test_delays_and_sensory_targets():
    import json

    config = task.TaskConfig(
        **json.loads((ROOT / "two_module_network/task_config.json").read_text())
    )
    a = task.TrackingTask(config, 2, 123)
    b = task.TrackingTask(config, 2, 123)
    # Suppress probes/noise equally, isolate one issued command.
    a.probes[:] = 0
    b.probes[:] = 0
    a.noise[:] = 0
    b.noise[:] = 0
    for t in range(35):
        if t == 22:
            np.testing.assert_array_equal(a.observe()[1], np.ones(2))
        a.step(np.ones(2) if t == 20 else np.zeros(2))
        b.step(np.zeros(2))
    np.testing.assert_array_equal(a.x[:, :31], b.x[:, :31])
    np.testing.assert_allclose(
        a.x[:, 31] - b.x[:, 31], config.gain * np.tanh(1), rtol=0, atol=1e-15
    )
    sensed = torch.arange(128 * 2 * 2).reshape(128, 2, 2)
    targets = task.local_sensory_targets(sensed, "prediction", 11)
    assert targets.shape == (117, 2, 22)
    for k in range(11):
        torch.testing.assert_close(
            targets[:, :, 2 * k : 2 * k + 2], sensed[k + 1 : k + 118]
        )


def test_no_legacy_model_imports():
    for path in (ROOT / "two_module_network").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert not any(
                    n.name.startswith(("analyze_", "train_", "scrap"))
                    for n in node.names
                )
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                assert not (node.module or "").startswith(
                    ("analyze_", "train_", "scrap")
                )


def test_default_task_is_the_manuscript_task():
    import json

    expected = json.loads((ROOT / "two_module_network/task_config.json").read_text())
    assert task.TaskConfig().to_dict() == expected
