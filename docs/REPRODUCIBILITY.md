# Reproducing the manuscript analyses

## Available source and required data

This repository contains the two network implementations, configuration files,
analysis and plotting scripts, tests, and packaged static figure assets. It does
**not** include trained checkpoints, numerical result archives, manuscript LaTeX,
or generated manuscript PDFs. The `paper/` and `artifacts/` trees are excluded
from Git. Paths into those trees in the guides describe required inputs or
locations where scripts write outputs; they are not downloads bundled with a clone.

Use the [tracking guide](../two_module_network/README.md) for Figures 2–3 and the
[navigation guide](../four_module_network/README.md) for Figures 4–6 and their
appendix analyses. Each guide identifies commands, checkpoint cohorts, output
paths, and dependencies. No public checkpoint download is configured in these
instructions. Obtain the required archive separately or train the relevant models.

## Environment

Run from the repository root with Python 3.11 or newer:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

`requirements-tested.txt` records a tested dependency environment. A LaTeX
installation is needed for the standalone Figure 1 source and for compiling
manuscript source supplied separately. PyMuPDF is used to assemble vector plots.
Training and multi-seed decoding/permutation analyses are substantial computations;
the guides include small checks that validate setup without reproducing full results.

## Cohorts and configuration

| Analysis | Required trained cohort |
| --- | --- |
| Figures 2–3 | Five tracking conditions × seeds 1–10; 2,200 updates; validation-selected checkpoints |
| Figures 4–5 and 6a | Navigation seeds 18–27; 1,600 updates |
| Figure 6b,c and paired-comparison appendix | Navigation seeds 18–47; 1,600 updates |

Tracking uses `two_module_network/training_config.json` and `task_config.json`.
Navigation uses `scripts/sensory3_snapshot_base_config.json` plus the explicit
settings in `four_module_network/_support/train_snapshot_batch.py`, including
sensory delay and the HPC input mask. Generic model defaults are not substitutes
for these manuscript configurations. For saved models, restore the configuration
recorded in each checkpoint.

## Training, analysis, and figure assembly

1. Train the cohort once, or restore its checkpoints and metadata at the documented
   locations. Architecture entry points share trainers; they are not separate runs.
2. Run the relevant evaluation and fitting actions. Population/history decoding,
   navigation encoding/decoding, and the two BOLD proxies each have shared workflows.
3. Assemble the saved numerical outputs into figure panels. Check each builder's
   input paths: not every builder automatically consumes a newly trained cohort.

The following dependencies are required by the current pipelines:

- Tracking evaluation also checks the original 550-update checkpoint/audit cohort.
- BOLD aggregation requires earlier BOLD fits and metadata in addition to the new
  fits. The navigation guide lists all three required archive directories.
- Figures 4–5 read specified saved summary tables; fresh analysis output must be
  connected explicitly to those builder inputs.
- Exact typography for Figures 2–4 requires archived vector bases that are not
  distributed. The numerical analyses can be distinguished from these layout steps.
- The Figure 2c appendix entry checks the selected environment; it does not rerun
  the historical task-selection sweep, whose runner is not included.
- The Figure 5b experimental illustration is attributed published data, not a
  simulated result.

Use fresh output directories when changing a protocol. Checkpoint and source
identity checks prevent incompatible cached results from being mixed. Builders
may write provenance manifests containing input, code, and output hashes. Their
`--install` option copies rendered figures to the manuscript figure directory;
some layout scripts write there directly, as documented in the package guides.

## Verification

```sh
python -m pytest
python -m ruff check .
```

Tests requiring absent archives report skips. With a complete archive, use
`python -m pytest --require-data` to treat missing required inputs as failures.
Passing source-only checks does not establish numerical reproduction of analyses
whose checkpoints or reference tables are absent.
