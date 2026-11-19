"""Raw delayed sensory observations sent to a single-action motor."""

# Public control condition: pass raw delayed sensory pairs to MOTOR.
# There is no learned sensory sender in this condition. Shared training lives in
# tdas.py; this wrapper selects the raw regime.
# Run: python -m two_module_network.raw_delayed_state --help

from .tdas import (
    build_models as _build_models,
    run as _run,
    main as _main,
)


def build_models(device="cpu"):
    return _build_models("raw", device)


def train(seed, args, device="cpu"):
    return _run("raw", seed, args, device)


def main(argv=None):
    return _main(argv, regime="raw")


if __name__ == "__main__":
    main()
