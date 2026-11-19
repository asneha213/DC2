# Shared locations for checkpoints, cached results, and new artifacts.
# Paths are anchored to the repository, not the shell working directory. Legacy
# result-folder names below describe the historical 550-update cohort.
# Current 2,200-update manuscript inputs are declared in manuscript.py.
# checkpoint_path supports both the manuscript layout and newly trained cohorts.

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "artifacts/two_module_network"
TRACKING = ROOT / "results_no_ec_single_action_figure2"
DECODING = ROOT / "results_no_ec_single_action_decoding"
SELECTIVITY = ROOT / "results_no_ec_single_action_selectivity"
PROBES = ROOT / "results_figure3_new_task_probes"
REGIMES = ("prediction", "no_ec", "raw")


# Resolve a seed/condition checkpoint; no-EC uses the replacement training cohort.
def checkpoint_path(regime, seed, checkpoint_root=None):
    if checkpoint_root is not None:
        return (
            Path(checkpoint_root)
            / regime
            / "checkpoints"
            / f"{regime}_seed_{seed}_best.pt"
        )
    folder = (
        "results_no_ec_single_action_training"
        if regime == "no_ec"
        else "results_decorrelated_three_training"
    )
    return (
        ROOT / folder / f"{regime}_seed_{seed}/checkpoints/{regime}_seed_{seed}_best.pt"
    )
