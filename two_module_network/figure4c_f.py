"""Generate Figure 4c–f: tracking, trajectories, and acute EC removal."""

# Public plotting entry point. By default, read saved tracking summaries;
# --recompute first evaluates checkpoints using _tracking.py. _plotting.tracking
# draws the panels. --out changes the destination, not the source checkpoint.
# Run: python -m two_module_network.figure4c_f --help

import argparse
from pathlib import Path
import torch
from threadpoolctl import threadpool_limits
from ._paths import TRACKING, DEFAULT_OUTPUT
from ._tracking import recompute
from ._plotting import tracking


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=TRACKING)
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT / "figure4c_f")
    p.add_argument(
        "--recompute",
        action="store_true",
        help="Reevaluate all 30 selected checkpoints and EC interventions",
    )
    p.add_argument("--checkpoint-root", type=Path)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        data = args.data
        if args.recompute:
            data = args.out / "data"
            recompute(data, args.checkpoint_root)
        tracking(data, args.out)


if __name__ == "__main__":
    main()
