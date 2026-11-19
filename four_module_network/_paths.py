# Repository-relative source and artifact paths plus shared figure CLI options.
# arguments creates the requested output directory. Public figure scripts supply
# its name so each panel group has a separate default destination.

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_four_module_hpc_module_only_seed18"
ARTIFACTS = ROOT / "artifacts/four_module_network"


# Shared --results/--out parsing; add --recompute only for scripts supporting it.
def arguments(description, name, recompute=False):
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=ARTIFACTS / name)
    if recompute:
        parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    return args
