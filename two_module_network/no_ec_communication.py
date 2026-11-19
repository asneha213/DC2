"""Learned sensory reconstruction without motor efference copy."""

# Public control condition: a sensory GRU reconstructs its two observed inputs.
# It receives no efference copy and predicts no future motor commands. Shared
# training lives in tdas.py; this wrapper selects no_ec.
# Run: python -m two_module_network.no_ec_communication --help

from .tdas import (
    build_models as _build_models,
    run as _run,
    main as _main,
)


def build_models(device="cpu"):
    return _build_models("no_ec", device)


def train(seed, args, device="cpu"):
    return _run("no_ec", seed, args, device)


def main(argv=None):
    return _main(argv, regime="no_ec")


if __name__ == "__main__":
    main()
