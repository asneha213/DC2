"""Numerical regression against the archived pre-refactor implementation."""

import ast
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BEFORE = ROOT / "artifacts/dc2_refactor_2026_11_16/before"


def reference(package):
    name = package + "._before_dc2_refactor"
    spec = importlib.util.spec_from_file_location(
        name, BEFORE / package / "predictive_communication.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            if key != "out":
                equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal(a, b)
    elif isinstance(left, float) and np.isnan(left):
        assert np.isnan(right)
    else:
        assert left == right


@pytest.mark.parametrize("package", ["two_module_network", "four_module_network"])
@pytest.mark.requires_files("artifacts/dc2_refactor_2026_11_16/before")
def test_model_definitions_unchanged_and_alias_identity(package):
    current = __import__(package + ".dc2", fromlist=["dc2"])
    old = __import__(
        package + ".predictive_communication", fromlist=["predictive_communication"]
    )
    assert old is current

    def definitions(path):
        tree = ast.parse(path.read_text())
        # The logging helper moved with the support package; numerical code is unchanged.
        for node in ast.walk(tree):
            if (isinstance(node, ast.ImportFrom) and node.level == 1
                    and node.module == "factorial.long_run_logging"):
                node.module = "_support.factorial.long_run_logging"
        return {
            n.name: ast.dump(n, include_attributes=False)
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        }

    assert definitions(BEFORE / package / "predictive_communication.py") == definitions(
        Path(current.__file__)
    )


@pytest.mark.parametrize("regime", ["prediction", "raw", "no_ec"])
@pytest.mark.requires_files("artifacts/dc2_refactor_2026_11_16/before")
def test_two_module_three_updates_bitwise(regime, tmp_path):
    from two_module_network import dc2
    from two_module_network._paths import checkpoint_path

    old = reference("two_module_network")
    saved = torch.load(
        checkpoint_path(regime, 1), map_location="cpu", weights_only=False
    )
    kwargs = dict(saved["args"])
    kwargs.update(
        updates=3, envs=3, eval_episodes=5, eval_every=1, batch_envs=4, print_every=3
    )
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        outputs = [
            module.run(
                regime,
                7,
                SimpleNamespace(**{**kwargs, "out": str(tmp_path / str(i))}),
                torch.device("cpu"),
            )
            for i, module in enumerate([old, dc2])
        ]
    equal(*outputs)
    a = torch.load(
        tmp_path / "0/checkpoints" / f"{regime}_seed_7_best.pt", weights_only=False
    )
    b = torch.load(
        tmp_path / "1/checkpoints" / f"{regime}_seed_7_best.pt", weights_only=False
    )
    # Output destinations are metadata, not model or numerical results.
    for obj in [a, b]:
        obj.get("args", {}).pop("out", None)
    equal(a, b)


@pytest.mark.requires_files("artifacts/dc2_refactor_2026_11_16/before")
def test_four_module_three_updates_and_evaluation_bitwise(tmp_path):
    from four_module_network import dc2

    modules = [reference("four_module_network"), dc2]
    outputs = []
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for i, m in enumerate(modules):
            folder = tmp_path / str(i)
            folder.mkdir()
            c = replace(
                m.Config(),
                device="cpu",
                n_envs=2,
                horizon=40,
                rollout_len=40,
                updates=3,
                ppo_epochs=1,
                rep_updates_per_rollout=1,
                eval_episodes=2,
                minibatch_size=256,
                out_dir=str(folder),
            )
            m.DEVICE = torch.device("cpu")
            m.set_seed(c.seed)
            m.VIS_W, m.VIS_B = m.make_visual_detector_bank(c)
            rep, bg, motor, _ = m.load_or_train_models(c, folder)
            outputs.append(
                (
                    [
                        {k: v.clone() for k, v in net.state_dict().items()}
                        for net in [rep, bg, motor]
                    ],
                    m.evaluate(rep, bg, motor, c),
                    pd.read_csv(folder / "bg_motor_training.csv"),
                )
            )
    equal(outputs[0][:2], outputs[1][:2])
    pd.testing.assert_frame_equal(outputs[0][2], outputs[1][2], check_exact=True)
