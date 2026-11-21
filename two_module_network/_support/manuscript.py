"""Rebuild manuscript Figures 2 and 3 from the complete 2,200-update cohort.

Cached plots only: no training, checkpoint selection, or analysis reruns. Pass
--install to copy completed figures to the manuscript. Every input is hashed.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from two_module_network._paths import ROOT
from two_module_network._support.factorial import manuscript_figure
from two_module_network._support.factorial import figure3_population
from two_module_network._support import _plotting

RUN = ROOT / "artifacts/two_module_factorial_long_2200"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/two_module_network/manuscript"
    )
    parser.add_argument("--figures", nargs="+", choices=["2", "3"], default=["2", "3"])
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = []
    outputs = []
    # Bind cached results to the complete accepted training cohort. Resolve paths
    # under --run rather than trusting machine-specific paths in old metadata.
    provenance_path = args.run / "evaluation_10_seeds/provenance.json"
    provenance = json.loads(provenance_path.read_text())
    assert len(provenance["checkpoints"]) == 50
    for record in provenance["checkpoints"]:
        condition, seed = record["condition"], record["seed"]
        folder = args.run / "training" / condition / f"seed_{seed}"
        completion = folder / "completed.json"
        assert json.loads(completion.read_text())["updates"] == 2200
        checkpoint = folder / "checkpoints" / f"{condition}_seed_{seed}_best.pt"
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == record["sha256"]
        inputs.extend([checkpoint, completion])
    inputs.append(provenance_path)
    if "2" in args.figures:
        data = args.run / "evaluation_10_seeds"
        import pandas as pd

        table = pd.read_csv(data / "tracking_by_seed.csv")
        for condition in [
            "prediction_ec",
            "prediction_no_ec",
            "reconstruction_ec",
            "reconstruction_no_ec",
            "raw",
        ]:
            assert set(table.loc[table.condition == condition, "seed"]) == set(
                range(1, 11)
            ), condition
        inputs.extend(
            data / name
            for name in [
                "tracking_by_seed.csv",
                "trajectories.npz",
                "acute_ec_ablation_by_seed.csv",
                "figure2c_tracking_task.pdf",
                "provenance.json",
            ]
        )
        inputs.append(
            Path(__file__).parents[1] / "manuscript_assets/figure2_architecture.pdf"
        )
        manuscript_figure.main(
            ["--data", str(data), "--out", str(args.out / "figure2")]
        )
        outputs.extend(
            args.out / "figure2" / f"figure2_coordination.{ext}"
            for ext in ["pdf", "png"]
        )
    if "3" in args.figures:
        data = args.run / "figure3_10_seeds"
        figure3_population.OUT = args.out / "figure3"
        figure3_population.DECODING = data / "decoding"
        figure3_population.SHUFFLE = data / "shuffle"
        probe_out = args.out / "figure3/probes"
        probe_out.mkdir(parents=True, exist_ok=True)
        _plotting.probes(data / "probes", probe_out, seeds=list(range(1, 11)))
        figure3_population.PROBES = probe_out / "figure5c_f.pdf"
        figure3_population.N_SEEDS = 10
        inputs.extend((data / "decoding").glob("*.csv"))
        inputs.extend((data / "shuffle").glob("*.csv"))
        inputs.extend((data / "probes").glob("*.csv"))
        figure3_population.main()
        outputs.extend(
            args.out / "figure3" / f"figure3_representations.{ext}"
            for ext in ["pdf", "png"]
        )

    def record(path):
        path = path.resolve()
        return dict(
            path=str(path.relative_to(ROOT))
            if path.is_relative_to(ROOT)
            else str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )

    (args.out / "manifest.json").write_text(
        json.dumps(
            dict(
                inputs=[record(p) for p in sorted(set(inputs))],
                outputs=[record(p) for p in outputs],
                code=[record(p) for p in sorted(Path(__file__).parent.rglob("*.py"))],
                seeds=list(range(1, 11)),
                training_updates=2200,
                selection="Per-seed validation-best checkpoint; complete five-condition cohort",
                note="Architecture/task illustrations are static vector inputs; every simulation panel is rendered from saved numerical analyses. Fitting is separate from plotting.",
            ),
            indent=2,
        )
    )
    if args.install:
        destination = ROOT / "paper/brain-wide representations/figures"
        for path in outputs:
            shutil.copy2(path, destination / path.name)
    print(f"Built Figures {', '.join(args.figures)}: {args.out}")


if __name__ == "__main__":
    main()
