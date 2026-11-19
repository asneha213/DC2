"""Fresh-clone configuration and compatibility contracts."""

import importlib

import pytest
import torch

from two_module_network.configuration import training_settings
from two_module_network._paths import checkpoint_path


@pytest.mark.parametrize("package", ["two_module_network", "four_module_network"])
def test_compatibility_name_shares_runtime_state(package):
    canonical = importlib.import_module(package + ".tdas")
    alias = importlib.import_module(package + ".predictive_communication")
    assert alias is canonical


def test_each_run_gets_independent_settings():
    first = training_settings()
    first["task_config_values"]["noise_sd"] = 999
    second = training_settings()
    assert second["task_config_values"]["noise_sd"] != 999
    assert second["horizon"] == second["task_config_values"]["horizon"]


@pytest.mark.requires_files(
    "results_decorrelated_three_training/prediction_seed_1/checkpoints/prediction_seed_1_best.pt"
)
def test_portable_settings_preserve_original_training_protocol():
    original = torch.load(
        checkpoint_path("prediction", 1), map_location="cpu", weights_only=False
    )["args"]
    current = training_settings()
    # Locations differ in a fresh clone; optimizer/task settings must not.
    metadata = {"out", "task_config"}
    assert {k: v for k, v in original.items() if k not in metadata} == {
        k: v for k, v in current.items() if k not in metadata
    }
