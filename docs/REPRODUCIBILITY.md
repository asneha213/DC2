# Reproducing the manuscript figures from scratch

The `reproduction` pipeline starts with newly initialized models. It trains the
required cohorts, evaluates autonomous behavior, fits readouts, runs perturbations
and BOLD analyses, and assembles PDF/PNG figures. No checkpoint download, local
`paper/` tree, or archived numerical result is required.

## Installation

Clone the repository and run from its root with Python 3.11 or newer:

```sh
git clone https://github.com/asneha213/DC2.git
cd DC2
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

`requirements-tested.txt` records the tested direct dependency versions. For that
environment, install it before the editable project. It is not a platform-wide
lockfile. Figure 1 and appendix schematics require `pdflatex`, the `standalone`
class, and TikZ (TeX Live or MacTeX). The statistical figures use Matplotlib and
PyMuPDF; they do not require a manuscript LaTeX installation.

## One command per figure

All commands below use one shared output directory. Models and analyses required
by an earlier command are reused, with checksum checks, by subsequent commands.
You can run these commands in any order. Each figure resolves its dependencies.

| Figure | Command | Final PDF under `artifacts/reproduction/figures/` |
| --- | --- | --- |
| 1: schematic | `python -m reproduction run --out artifacts/reproduction --figures 1` | `figure1.pdf` |
| 2: tracking | `python -m reproduction run --out artifacts/reproduction --figures 2` | `figure2_coordination.pdf` |
| 3: representations and probes | `python -m reproduction run --out artifacts/reproduction --figures 3` | `figure3_representations.pdf` |
| 4: navigation architecture and behavior | `python -m reproduction run --out artifacts/reproduction --figures 4` | `placefields_four_regions.pdf` |
| 5: navigation representations | `python -m reproduction run --out artifacts/reproduction --figures 5` | `figure5_combined.pdf` |
| 6: channel perturbations and BOLD | `python -m reproduction run --out artifacts/reproduction --figures 6` | `figure6_autonomous_combined.pdf` |

To build every main and appendix figure:

```sh
python -m reproduction run --out artifacts/reproduction --appendix --workers 2
```

`--appendix` adds learning curves, the combined pre-training HPC lesion figure,
paired BOLD module comparisons, and six architecture diagrams. Outputs include:

- `figures/tracking_appendix/learning_curves.pdf`
- `figures/appendix_pretraining_hpc_lesion.pdf`
- `figures/appendix_bold_combined.pdf`
- `figures/two_module_sensory.pdf`, `two_module_motor.pdf`,
  `vis_architecture.pdf`, `hpc_architecture.pdf`, `bg_architecture.pdf`,
  and `motor_architecture.pdf`

Inspect the stages without executing them:

```sh
python -m reproduction plan --out artifacts/reproduction --appendix
```

## What is trained and evaluated

| Analysis | Models trained from scratch | Evaluation and fitting |
| --- | --- | --- |
| Figures 2–3 | Five matched tracking conditions × seeds 1–10, 2,200 updates each | Validation-selected checkpoints; new held-out tracking sessions; freshly simulated inverse and zero controllers; population/history decoding; probes and message shuffling |
| Figures 4–5 | Navigation seeds 18–27, 1,600 updates each | Autonomous navigation; repeated-lap spatial tuning; encoding/selectivity; six continuous population readouts; reward-outcome classification |
| Figure 6a | Same ten intact navigation networks | Seven learned channels silenced separately after training; intact and silenced networks each act autonomously; decoders refit separately; paired seed tests with 5% BH FDR across all 196 comparisons |
| Figure 6b,c | Navigation seeds 18–47, 1,600 updates each | Both BOLD proxies; train/test normalization; whole-session residual permutation tests; paired landmark insertion and context replay |
| HPC lesion appendix | Ten additional networks, seeds 18–27, with HPC silenced throughout training | Fresh spatial maps and population/reward decoding; return curves overlaid with seed-matched intact training |
| Paired BOLD appendix | Same thirty intact navigation networks | Within-network module contrasts, omnibus tests, and paired comparisons |

Training uses the versioned `two_module_network/training_config.json`,
`two_module_network/task_config.json`, and
`scripts/sensory3_snapshot_base_config.json`, with the manuscript overrides in
`train_snapshot_batch.py`. Navigation retains the three-step sensory delay,
original message delays, masked fixed HPC sensory input, and slow-crossing bonus
1.65. Evaluation restores each checkpoint's configuration. The pipeline does not
substitute generic model defaults or select models on the held-out test set.

Full runs retain the original analysis sample sizes: 300 navigation sessions,
512 BOLD training and 1,024 test sessions, 512 paired landmark sessions, and 200
session permutations. Tracking evaluation uses eight batches of 192 sessions per
seed. The saved configuration records the exact settings and seed cohorts.

## Quick executable check

```sh
python -m reproduction run --out artifacts/reproduction-smoke --profile smoke --appendix --workers 2
```

The smoke profile still starts training from scratch and runs the fitting and
plotting paths, but uses two seeds and two training updates, smaller navigation
and BOLD samples, and four permutations. Tracking population decoding retains
its full session-based split protocol. Every final smoke PDF is visibly marked.
Reduced runs can lack outcome classes or reliably selected units; these values
are unavailable, not substituted with successful decoding scores. Smoke results
check software execution, not manuscript conclusions.

## Outputs, restarts, and resources

Each output root contains `config.json`, `logs/`, `completed/`, `tracking/`,
`navigation/`, and `figures/`. Checkpoints, decoder results, test statistics, and
plot inputs are retained. Completion records contain output SHA-256 hashes and
stage runtimes. The configuration includes a source hash; different code or
settings require a new output root so results cannot be silently mixed.

Re-run the same command to resume. Completed stages are reused only if their
recorded files still match. Navigation resumes interrupted training from its
latest optimizer/environment/RNG snapshot. Interrupted tracking seeds restart
from their prescribed initialization; the incomplete attempt is retained under
`interrupted/`. Tracking completion is reused once all prescribed updates finish.
Analysis stages reuse their completed intermediates where supported.

A failed stage stops the pipeline and reports its log path. Correct environment
problems, then rerun. If source changes are needed, use a new output directory.
Do not delete or edit completion records to force incompatible results together.

Execution is CPU based. `--workers` controls simultaneous independent seeds; the
default is one. Training and nested decoding/permutation fits are substantial
computations, and analysis caches can be large. More workers increase memory and
disk pressure as well as throughput. Production runtimes depend on hardware;
the logs provide measured times for your machine.

## Static and external figure content

Figure 1 and appendix schematics compile from tracked TikZ sources. The approved
architecture layouts in Figures 2 and 4 are packaged vector assets; no simulation
results are embedded in those architecture assets. **Figure 5b is an attributed
published experimental comparison, not a DC² simulation.** The pipeline retains
its packaged panel (van Beest et al., 2026); it does not claim to regenerate those
external experimental recordings. Every DC² result panel is computed from the
newly trained models.

The pipeline writes isolated figures and does not edit or compile the manuscript,
its captions, or its results text. Stochastic and numerical differences across
software/hardware can affect regenerated scores; use the tested dependencies and
recorded settings when comparing with the manuscript.

## Component scripts and tests

The [tracking](../two_module_network/README.md) and
[navigation](../four_module_network/README.md) guides document the individual
Methods/Appendix entry points. Some component scripts retain historical default
paths or archive-audit options. The `reproduction` pipeline configures fresh paths
and does not invoke comparisons requiring old result archives.

```sh
python -m pytest -q
python -m ruff check .
```

Archive-dependent regression tests explicitly skip when their declared inputs are
missing. Use `pytest --require-data` only when auditing a complete historical
archive. Smoke execution is the end-to-end check for a fresh source checkout.
