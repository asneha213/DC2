"""Recompute all Figure 3 panels from a matched extended-training cohort.

Run from repository root: python -m two_module_network._support.factorial.figure3_longer
Default seeds 1–10 match the complete Figure 2 cohort. Completed decoding seeds and shuffle
seeds are reused only within the separate extended-run output. Original results
and manuscript files are not modified by this analysis runner.
"""

import argparse
import json
from pathlib import Path
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from two_module_network._paths import ROOT
from two_module_network._support import _analysis
from two_module_network._support import _probes
from two_module_network._support import _plotting
from two_module_network._support._evaluation import rollout_matched
from two_module_network._support.factorial import figure3_population
from two_module_network._support.factorial import no_probe_message_shuffle
from two_module_network._support.factorial.run_longer import DEFAULT_OUT

CONDITIONS = (
    "prediction",
    "prediction_no_ec",
    "reconstruction_ec",
    "reconstruction_no_ec",
    "raw",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument(
        "--stage", choices=["all", "decoding", "interventions", "plot"], default="all"
    )
    args = parser.parse_args()
    seeds = list(range(1, args.seeds + 1))
    if not 2 <= args.seeds <= 10:
        parser.error("Require 2–10 seeds")
    out = args.run / f"figure3_{args.seeds}_seeds"
    out.mkdir(parents=True, exist_ok=True)

    def checkpoint(condition, seed):
        c = "prediction_ec" if condition == "prediction" else condition
        folder = args.run / "training" / c / f"seed_{seed}"
        complete = json.loads((folder / "completed.json").read_text())
        assert complete["updates"] == 2200
        assert json.loads((folder / "original_550_audit.json").read_text())[
            "weights_bitwise_equal"
        ]
        return folder / "checkpoints" / f"{c}_seed_{seed}_best.pt"

    for condition in CONDITIONS:
        for seed in seeds:
            checkpoint(condition, seed)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if args.stage in ("all", "decoding"):
            for seed in seeds:
                dest = out / "decoding_seeds" / f"seed_{seed}"
                if not (dest / "complete.json").exists():
                    _analysis.decoding(
                        dest,
                        seeds=[seed],
                        regimes=CONDITIONS,
                        resolver=checkpoint,
                        sampler=rollout_matched,
                    )
                    (dest / "complete.json").write_text(
                        json.dumps(dict(seed=seed, updates=2200))
                    )
            dec = out / "decoding"
            dec.mkdir(exist_ok=True)
            for filename in [
                "decoding_by_seed.csv",
                "tracking_by_seed.csv",
                "current_delayed_correlations.csv",
                "training_curves.csv",
            ]:
                pd.concat(
                    [
                        pd.read_csv(out / "decoding_seeds" / f"seed_{s}" / filename)
                        for s in seeds
                    ],
                    ignore_index=True,
                ).to_csv(dec / filename, index=False)
            _analysis.summarize_decoding(pd.read_csv(dec / "decoding_by_seed.csv"), dec)
        if args.stage in ("all", "interventions"):
            probe = out / "probes"
            _probes.recompute(
                probe, seeds=seeds, resolver=lambda s: checkpoint("prediction", s)
            )
            _plotting.probes(probe, probe, seeds=seeds)
            no_probe_message_shuffle.OUT = out / "shuffle"
            no_probe_message_shuffle.SEEDS = seeds
            no_probe_message_shuffle.RESOLVER = lambda s: checkpoint("prediction", s)
            no_probe_message_shuffle.evaluate()
        if args.stage in ("all", "plot"):
            figure3_population.OUT = out / "figure"
            figure3_population.DECODING = out / "decoding"
            figure3_population.SHUFFLE = out / "shuffle"
            figure3_population.PROBES = out / "probes/figure5c_f.pdf"
            figure3_population.N_SEEDS = len(seeds)
            figure3_population.main()
    print(f"Completed {args.stage}: {out}", flush=True)


if __name__ == "__main__":
    main()
