"""Train, analyze and render manuscript figures in an isolated output directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import importlib.metadata
import platform
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = [
    "prediction_ec",
    "prediction_no_ec",
    "reconstruction_ec",
    "reconstruction_no_ec",
    "raw",
]


def configuration(root, profile):
    smoke = profile == "smoke"
    return dict(
        root=str(root.resolve()),
        profile=profile,
        tracking_seeds=list(range(1, 3 if smoke else 11)),
        navigation_seeds=list(range(18, 20 if smoke else 28)),
        bold_seeds=list(range(18, 20 if smoke else 48)),
        tracking_updates=2 if smoke else 2200,
        navigation_updates=2 if smoke else 1600,
        tracking_eval_batches=1 if smoke else 8,
        tracking_eval_episodes=24 if smoke else 192,
        navigation_episodes=64 if smoke else 300,
        bold_train=32 if smoke else 512,
        bold_test=64 if smoke else 1024,
        landmark_episodes=256 if smoke else 512,
        permutations=4 if smoke else 200,
    )


def plan(figures, appendix, cfg):
    stages = []

    def add(name, args=()):
        task = (name, tuple(map(str, args)))
        if task not in stages:
            stages.append(task)

    if "1" in figures:
        add("figure1")
    if set(figures) & {"2", "3"} or appendix:
        for seed in cfg["tracking_seeds"]:
            for condition in CONDITIONS:
                add("tracking_train", (seed, condition))
        add("tracking_evaluate")
        if "2" in figures:
            add("figure2")
        if "3" in figures:
            add("tracking_decoding")
            add("tracking_interventions")
            add("figure3")
        if appendix:
            add("tracking_appendix")
    if set(figures) & {"4", "5", "6"} or appendix:
        seeds = (
            cfg["bold_seeds"] if "6" in figures or appendix else cfg["navigation_seeds"]
        )
        for seed in seeds:
            add("navigation_train", (seed,))
        if "4" in figures:
            for seed in cfg["navigation_seeds"]:
                add("navigation_behavior", (seed,))
            add("figure4")
        if "5" in figures:
            add("navigation_spatial", (cfg["navigation_seeds"][0],))
            for seed in cfg["navigation_seeds"]:
                add("navigation_readouts", (seed,))
            add("figure5")
        if "6" in figures:
            for seed in cfg["navigation_seeds"]:
                add("navigation_silencing", (seed,))
            add("silencing_summary")
        if "6" in figures or appendix:
            for seed in cfg["bold_seeds"]:
                add("bold_fit", (seed,))
            add("bold_summary")
            for seed in cfg["bold_seeds"]:
                add("bold_permutations", (seed,))
            add("bold_null_summary")
        if "6" in figures:
            add("figure6")
        if appendix:
            add("bold_appendix")
            for seed in cfg["navigation_seeds"]:
                add("lesion_train", (seed,))
            add("lesion_spatial", (cfg["navigation_seeds"][0],))
            for seed in cfg["navigation_seeds"]:
                add("lesion_readouts", (seed,))
            add("lesion_appendix")
            add("architecture_appendix")
    return stages


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_identity():
    files = [
        p
        for folder in [
            "reproduction",
            "two_module_network",
            "four_module_network",
            "scripts",
        ]
        for p in (ROOT / folder).rglob("*")
        if p.is_file() and p.suffix in {".py", ".json", ".tex", ".pdf"}
    ]
    return hashlib.sha256(
        json.dumps(
            {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}, sort_keys=True
        ).encode()
    ).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "run"])
    p.add_argument(
        "--figures", nargs="+", choices=list("123456"), default=list("123456")
    )
    p.add_argument(
        "--appendix",
        action="store_true",
        help="Also generate learning curves, lesion and paired-BOLD figures, and architecture diagrams",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Fresh isolated work directory; reuse only to resume the same configuration",
    )
    p.add_argument("--profile", choices=["manuscript", "smoke"], default="manuscript")
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent independent seeds (each uses one CPU thread)",
    )
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("--workers must be positive")
    cfg = configuration(args.out, args.profile)
    tasks = plan(args.figures, args.appendix, cfg)
    if args.action == "plan":
        print(
            json.dumps(
                {
                    "configuration": cfg,
                    "stages": [{"stage": s, "arguments": a} for s, a in tasks],
                },
                indent=2,
            )
        )
        return
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = root / "config.json"
    identity = dict(cfg, source_sha256=source_identity())
    if config.exists() and json.loads(config.read_text()) != identity:
        raise ValueError(
            "Output configuration/source differs. Use a new --out; existing results were not changed."
        )
    config.write_text(json.dumps(identity, indent=2))
    environment = root / "environment.json"
    if not environment.exists():
        environment.write_text(
            json.dumps(
                dict(
                    python=sys.version,
                    platform=platform.platform(),
                    packages={
                        name: importlib.metadata.version(name)
                        for name in [
                            "numpy",
                            "pandas",
                            "torch",
                            "scipy",
                            "scikit-learn",
                            "matplotlib",
                            "PyMuPDF",
                            "threadpoolctl",
                        ]
                    },
                ),
                indent=2,
            )
        )

    (root / "logs").mkdir(exist_ok=True)
    (root / "completed").mkdir(exist_ok=True)
    (root / "figures").mkdir(exist_ok=True)

    def run(task):
        stage, extra = task
        key = "_".join((stage, *extra))
        marker = root / "completed" / f"{key}.json"
        if marker.exists():
            record = json.loads(marker.read_text())
            if record["identity"] != identity:
                raise ValueError("Invalid completion identity: " + key)
            if not all(
                Path(f).is_file() and digest(Path(f)) == h
                for f, h in record["outputs"].items()
            ):
                raise ValueError("Completed output missing or changed: " + key)
            print("REUSE", key, flush=True)
            return
        start = time.time()
        receipt = root / "logs" / f"{key}.outputs.json"
        receipt.unlink(missing_ok=True)
        command = [
            sys.executable,
            "-m",
            "reproduction.worker",
            "--config",
            str(config),
            "--stage",
            stage,
            "--receipt",
            str(receipt),
            *extra,
        ]
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            MPLBACKEND="Agg",
        )
        print("RUN", key, flush=True)
        with (root / "logs" / f"{key}.log").open("w") as log:
            result = subprocess.run(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        if result.returncode:
            raise RuntimeError(
                f"{key} failed; see {root / 'logs' / (key + '.log')}. Resume with the same command after resolving the failure."
            )
        outputs = json.loads(receipt.read_text())
        assert outputs, "Stage did not report outputs"
        record = dict(
            identity=identity,
            stage=stage,
            arguments=extra,
            seconds=time.time() - start,
            outputs={f: digest(Path(f)) for f in outputs},
        )
        temp = marker.with_suffix(".tmp")
        temp.write_text(json.dumps(record, indent=2))
        temp.replace(marker)
        print("DONE", key, flush=True)

    # Adjacent jobs of the same stage are independent seeds; stage boundaries are barriers.
    from itertools import groupby

    for _, group in groupby(tasks, key=lambda t: t[0]):
        jobs = list(group)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, jobs))
    print("Finished. Figures:", root / "figures")


if __name__ == "__main__":
    main()
