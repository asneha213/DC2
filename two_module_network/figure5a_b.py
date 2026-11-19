"""Generate Figure 5a,b: three-variable selectivity and population decoding."""

# Public plotting entry point. Saved decoding and selectivity tables are the
# default inputs. --recompute runs _analysis, including all 19,999 permutations;
# --workers controls independent selectivity jobs, not the statistical sample size.
# Run: python -m two_module_network.figure5a_b --help

import argparse
from pathlib import Path
import torch
from threadpoolctl import threadpool_limits
from ._paths import DECODING, SELECTIVITY, DEFAULT_OUTPUT
from . import _analysis
from ._plotting import representations


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decoding", type=Path, default=DECODING)
    p.add_argument("--selectivity", type=Path, default=SELECTIVITY)
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT / "figure5a_b")
    p.add_argument(
        "--recompute",
        action="store_true",
        help="Recollect 1,536 episodes per model, refit decoders, and run 19,999 selectivity permutations",
    )
    p.add_argument("--checkpoint-root", type=Path)
    p.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Independent selectivity workers (each uses one BLAS thread)",
    )
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("--workers must be positive")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        decoding, selectivity = args.decoding, args.selectivity
        if args.recompute:
            decoding = args.out / "decoding"
            selectivity = args.out / "selectivity"
            _analysis.decoding(decoding, args.checkpoint_root)
            _analysis.selectivity_all(decoding, selectivity, args.workers)
            _analysis.summarize_selectivity(selectivity)
        representations(selectivity, decoding, args.out)


if __name__ == "__main__":
    main()
