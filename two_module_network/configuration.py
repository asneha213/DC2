"""Load the tracking protocol independently of trained weights or result folders.

``training_config.json`` preserves the optimizer and rollout settings from the
original prediction checkpoint. ``task_config.json`` is the shared environment
definition. Keeping these separate makes the task and learning rules easy to
inspect, while each saved checkpoint still records both for reproducibility.
"""

import json
from pathlib import Path

from two_module_network.task import TaskConfig


PACKAGE = Path(__file__).resolve().parent


def training_settings():
    """Return fresh, validated settings for a new tracking training run.

    Callers supply the output directory, condition, seed, and update budget.
    Read JSON on each call so editing one run's nested settings cannot change
    subsequent runs. Paths are relative to this package, not the working directory.
    """
    values = json.loads((PACKAGE / "training_config.json").read_text())
    task_path = PACKAGE / "task_config.json"
    task = TaskConfig(**json.loads(task_path.read_text()))
    if values["horizon"] != task.horizon:
        raise ValueError("Training horizon must match the task horizon.")
    values["task_config"] = str(task_path)
    values["task_config_values"] = task.to_dict()
    return values
