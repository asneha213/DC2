"""Paired acute EC ablation of extended-training predictive checkpoints.

Uses the same 1,536 held-out episodes per seed as the tracking comparison.
This single planned within-model test is reported separately from the seven
between-model factorial contrasts, without their historical correction family.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel
from threadpoolctl import threadpool_limits
from two_module_network._support._evaluation import restore
from two_module_network._support._evaluation import digest
from two_module_network._support.factorial.figure2c_e import replay
from two_module_network._support.factorial.run_longer import DEFAULT_OUT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seeds", type=int, default=10)
    args = p.parse_args()
    out = args.run / f"evaluation_{args.seeds}_seeds"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    rows = []
    paths = []
    with threadpool_limits(limits=1):
        for seed in range(1, args.seeds + 1):
            folder = args.run / "training/prediction_ec" / f"seed_{seed}"
            assert (
                json.loads((folder / "completed.json").read_text())["updates"] == 2200
            )
            path = folder / "checkpoints" / f"prediction_ec_seed_{seed}_best.pt"
            a, b, c = restore(path)
            values = {}
            for label, remove in [("intact", False), ("ec_zeroed", True)]:
                batches = []
                for batch in range(8):
                    env = replay(
                        a,
                        b,
                        c,
                        "prediction_ec",
                        30000000 + 100 * seed + batch,
                        192,
                        remove_ec=remove,
                    )
                    batches.append(np.abs(env.x[:, 1:] - env.target[:, 1:]).mean())
                values[label] = float(np.mean(batches))
            rows.append(dict(seed=seed, **values))
            paths.append(dict(seed=seed, checkpoint=str(path), sha256=digest(path)))
            print(seed, values, flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(out / "acute_ec_ablation_by_seed.csv", index=False)
    test = ttest_rel(data.ec_zeroed, data.intact)
    (out / "acute_ec_methods.json").write_text(
        json.dumps(
            dict(
                checkpoints=paths,
                updates=2200,
                seeds=list(range(1, args.seeds + 1)),
                episodes_per_seed=1536,
                mean_intact=data.intact.mean(),
                mean_zeroed=data.ec_zeroed.mean(),
                mean_difference=(data.ec_zeroed - data.intact).mean(),
                t=float(test.statistic),
                p=float(test.pvalue),
                df=args.seeds - 1,
                inference="Single two-sided paired t-test, unadjusted; separate from seven factorial contrasts",
                intervention="Zero EC input at every step, frozen checkpoint, normal closed-loop dynamics",
                environment_seeds="30000000+100*seed+batch, batches 0..7 of 192 episodes",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
