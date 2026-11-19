"""Generate Figure 5c–f: natural probes, EC withholding and message swaps."""

# Public plotting entry point. _probes reconstructs matched interventions when
# --recompute is set; _plotting.probes draws saved or recomputed data.
# Matched runs share environment randomness so the intervention can be isolated.
# Run: python -m two_module_network.figure5c_f --help

import argparse
from pathlib import Path
import torch
from threadpoolctl import threadpool_limits
from ._paths import PROBES, DEFAULT_OUTPUT
from ._probes import recompute
from ._plotting import probes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=PROBES)
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT / "figure5c_f")
    p.add_argument(
        "--recompute",
        action="store_true",
        help="Replay natural/omitted/withheld probes for all ten predictive checkpoints",
    )
    p.add_argument("--checkpoint-root", type=Path)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        data = args.data
        if args.recompute:
            data = args.out / "data"
            recompute(data, args.checkpoint_root)
        probes(data, args.out)


if __name__ == "__main__":
    main()
