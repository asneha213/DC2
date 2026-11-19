"""Historical single-cohort BOLD analysis/plot entry point.

For the current multi-experiment Figure 6 use four_module_network.manuscript.
"""

# Public BOLD entry point. Default: plot saved association statistics.
# --recompute runs _figure6_analysis before drawing the two retained BOLD panels.
# The analysis also retains raw-proxy diagnostic fits for reproducibility.
# Run: python -m four_module_network.figure6 --help

import hashlib
import json
from ._paths import arguments, ARTIFACTS
from threadpoolctl import threadpool_limits
from . import _figure6_analysis as analysis, _figure6_plot as plot


def main(results, out, recompute=False):
    data = results / "manuscript_replication/figure6_analysis"
    if recompute:
        data = out / "analysis"
        analysis.SOURCE = results
        analysis.OUT = data
        with threadpool_limits(limits=1):
            analysis.main()
    plot.DATA = data / "bold_associations.csv"
    plot.OUT = out
    plot.main()
    causal = ARTIFACTS / "causal_communication"
    metadata = json.loads((causal / "methods.json").read_text())
    if (
        hashlib.sha256((results / "checkpoint.pt").read_bytes()).hexdigest()
        != metadata["checkpoint_sha256"]
    ):
        raise ValueError(
            "Figure 6 intervention results must use the same checkpoint as the BOLD results."
        )
    plot.main(causal=causal)


if __name__ == "__main__":
    args = arguments(__doc__, "figure6", recompute=True)
    main(args.results, args.out, args.recompute)
