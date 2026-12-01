# Four-module DC²: run Methods and Appendix sections

## From-scratch pipeline

Use the [end-to-end reproduction guide](../docs/REPRODUCIBILITY.md) to train all
required models and generate final figures without archived inputs. For example:

```sh
python -m reproduction run --out artifacts/reproduction --figures 4 5 6

```

The section-level commands below expose individual components and their existing
path conventions; they are not a substitute for the dependency-managed pipeline.


The canonical network implementation is [`dc2.py`](dc2.py). Section scripts orchestrate shared code in `_support/`; they do not contain duplicate networks. [Machine-readable section index](sections.json).

## Setup and command conventions

Run every command from the **repository root**, after activating the environment:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

The commands below use the existing manuscript cohort paths. Checkpoints and numerical
results under `artifacts/` are **not included in GitHub**: restore the experiment archive
before evaluating or rendering it. A fresh clone can inspect source and run source-only tests. Trained-network results
require training or the original checkpoints. Manuscript LaTeX and generated PDFs
are not distributed in this repository.

```sh
NAVIGATION_RUN=artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600
FIGURE5_RUN=artifacts/four_module_network/manuscript_analysis/figure5
```

Each subsection below sets `SECTION_MODULE` to one script. Common commands are:

```sh
python -m "$SECTION_MODULE" --help          # actions available for this section
python -m "$SECTION_MODULE" describe        # inputs/workflow metadata; no computation
python -m "$SECTION_MODULE" source          # actual model/analysis source
python -m "$SECTION_MODULE" ACTION --help   # options for a specific action
```

Training and fitting can be substantial computations. Use a fresh output path for
a changed protocol; cached results must match the requested configuration.
Architecture sections share the same model: **do not train again for each section**.
Likewise, several analyses share one fit; these are identified below.

## Methods scripts

### Figure 4a — Reward-guided navigation

[Script](methods/figure_4a_reward_guided_navigation.py).

```sh
SECTION_MODULE=four_module_network.methods.figure_4a_reward_guided_navigation
python -m "$SECTION_MODULE" train --seed 18 --targets 1600 --out-root "$NAVIGATION_RUN" --threads 2
```

The command trains **one intact seed of the complete four-module network**, not one isolated module. Shared by all architecture sections. Writes `seed_18/update_1600/checkpoint.pt` and related training/evaluation outputs below `$NAVIGATION_RUN`. Train seeds 18–27 for Figures 4–6a, and 18–47 for BOLD; the cohort loop is below. Diagrams are static; assemble/compile them separately.

### Figure 4a — Four-module network description

[Script](methods/figure_4a_four_module_network_description.py).

```sh
SECTION_MODULE=four_module_network.methods.figure_4a_four_module_network_description
python -m "$SECTION_MODULE" train --seed 18 --targets 1600 --out-root "$NAVIGATION_RUN" --threads 2
```

The command trains **one intact seed of the complete four-module network**, not one isolated module. Shared by all architecture sections. Writes `seed_18/update_1600/checkpoint.pt` and related training/evaluation outputs below `$NAVIGATION_RUN`. Train seeds 18–27 for Figures 4–6a, and 18–47 for BOLD; the cohort loop is below. Diagrams are static; assemble/compile them separately.

### Figure 4b — Visual module VIS

[Script](methods/figure_4b_visual_module_vis.py).

```sh
SECTION_MODULE=four_module_network.methods.figure_4b_visual_module_vis
python -m "$SECTION_MODULE" train --seed 18 --targets 1600 --out-root "$NAVIGATION_RUN" --threads 2
```

The command trains **one intact seed of the complete four-module network**, not one isolated module. Shared by all architecture sections. Writes `seed_18/update_1600/checkpoint.pt` and related training/evaluation outputs below `$NAVIGATION_RUN`. Train seeds 18–27 for Figures 4–6a, and 18–47 for BOLD; the cohort loop is below. Diagrams are static; assemble/compile them separately.

### Figure 4b — Hippocampal module HPC

[Script](methods/figure_4b_hippocampal_module_hpc.py).

```sh
SECTION_MODULE=four_module_network.methods.figure_4b_hippocampal_module_hpc
python -m "$SECTION_MODULE" train --seed 18 --targets 1600 --out-root "$NAVIGATION_RUN" --threads 2
```

The command trains **one intact seed of the complete four-module network**, not one isolated module. Shared by all architecture sections. Writes `seed_18/update_1600/checkpoint.pt` and related training/evaluation outputs below `$NAVIGATION_RUN`. Train seeds 18–27 for Figures 4–6a, and 18–47 for BOLD; the cohort loop is below. Diagrams are static; assemble/compile them separately.

### Figure 4b — Basal ganglia module BG

[Script](methods/figure_4b_basal_ganglia_module_bg.py).

```sh
SECTION_MODULE=four_module_network.methods.figure_4b_basal_ganglia_module_bg
python -m "$SECTION_MODULE" train --seed 18 --targets 1600 --out-root "$NAVIGATION_RUN" --threads 2
```

The command trains **one intact seed of the complete four-module network**, not one isolated module. Shared by all architecture sections. Writes `seed_18/update_1600/checkpoint.pt` and related training/evaluation outputs below `$NAVIGATION_RUN`. Train seeds 18–27 for Figures 4–6a, and 18–47 for BOLD; the cohort loop is below. Diagrams are static; assemble/compile them separately.

### Figure 4b — Motor module MOTOR

[Script](methods/figure_4b_motor_module_motor.py).

```sh
SECTION_MODULE=four_module_network.methods.figure_4b_motor_module_motor
python -m "$SECTION_MODULE" train --seed 18 --targets 1600 --out-root "$NAVIGATION_RUN" --threads 2
```

The command trains **one intact seed of the complete four-module network**, not one isolated module. Shared by all architecture sections. Writes `seed_18/update_1600/checkpoint.pt` and related training/evaluation outputs below `$NAVIGATION_RUN`. Train seeds 18–27 for Figures 4–6a, and 18–47 for BOLD; the cohort loop is below. Diagrams are static; assemble/compile them separately.

### Figure 5a — Spatial tuning analysis

[Script](methods/figure_5a_spatial_tuning_analysis.py).

```sh
SECTION_MODULE=four_module_network.methods.figure_5a_spatial_tuning_analysis
python -m "$SECTION_MODULE" fit --source "$NAVIGATION_RUN/seed_18/update_1600" --out artifacts/four_module_network/manuscript_analysis/spatial_seed18
```

Requires seed 18 at 1,600 updates. Writes evaluation/tuning arrays and a spatial-tuning panel into `artifacts/four_module_network/manuscript_analysis/spatial_seed18/`. The full Figure 5 builder uses the accepted archive layout described below.

### Figure 5c,d — Time-varying encoding of task variables and selectivity analysis

[Script](methods/figure_5c_d_time_varying_encoding_of_task_variables_and_selectivity_analysis.py).

```sh
SECTION_MODULE=four_module_network.methods.figure_5c_d_time_varying_encoding_of_task_variables_and_selectivity_analysis
python -m "$SECTION_MODULE" fit --results "$NAVIGATION_RUN" --out "$FIGURE5_RUN" --seeds 18 19 20 21 22 23 24 25 26 27 --threads 1
```

A single shared runner records 300 autonomous sessions per seed and computes encoding, continuous decoding and reward AUC. Run once for both sections. Outputs include `seed_*/evaluation/`, `encoding/`, `decoding/`, `reward/`, `seed_scores.csv`, `summary.csv`, and `figure5m_n_10seeds.pdf` below `$FIGURE5_RUN`; that legacy-named plot contains the analyses now displayed in 5d–f. It is not the complete Figure 5 layout.

### Figure 5e,f — Population decoding of navigation variables and reward outcome

[Script](methods/figure_5e_f_population_decoding_of_navigation_variables_and_reward_outcome.py).

```sh
SECTION_MODULE=four_module_network.methods.figure_5e_f_population_decoding_of_navigation_variables_and_reward_outcome
python -m "$SECTION_MODULE" fit --results "$NAVIGATION_RUN" --out "$FIGURE5_RUN" --seeds 18 19 20 21 22 23 24 25 26 27 --threads 1
```

A single shared runner records 300 autonomous sessions per seed and computes encoding, continuous decoding and reward AUC. Run once for both sections. Outputs include `seed_*/evaluation/`, `encoding/`, `decoding/`, `reward/`, `seed_scores.csv`, `summary.csv`, and `figure5m_n_10seeds.pdf` below `$FIGURE5_RUN`; that legacy-named plot contains the analyses now displayed in 5d–f. It is not the complete Figure 5 layout.

### Figure 6a — Population decoding after selective communication perturbations

[Script](methods/figure_6a_population_decoding_after_selective_communication_perturbations.py).

```sh
SECTION_MODULE=four_module_network.methods.figure_6a_population_decoding_after_selective_communication_perturbations
python -m "$SECTION_MODULE" evaluate --seeds 18 19 20 21 22 23 24 25 26 27 --episodes 300
python -m "$SECTION_MODULE" fdr
```

Uses the fixed checkpoint location `$NAVIGATION_RUN` (the environment variable does not override it). `evaluate` writes `seed_scores.csv` and `paired_summary.csv` under `artifacts/four_module_network/channel_population_autonomous_10seeds/`; `fdr` adds `paired_summary_fdr_bh.csv` and `autonomous_decoding_before_after_fdr.pdf/png`. Run in the displayed order. Both intact and silenced networks act autonomously and use separately fitted decoders. Use the current Figure 6 assembly script below.

### Figure 6b — BOLD generated from activity magnitude

[Script](methods/figure_6b_bold_generated_from_activity_magnitude.py).

```sh
SECTION_MODULE=four_module_network.methods.figure_6b_bold_generated_from_activity_magnitude
python -m "$SECTION_MODULE" fit --workers 2
python -m "$SECTION_MODULE" aggregate
python -m "$SECTION_MODULE" permutations --workers 2
python -m "$SECTION_MODULE" summarize-null
# Optional separate landmark rerun; not needed after the joint BOLD fit.
python -m "$SECTION_MODULE" landmark-insertion
# Optional separate landmark rerun; not needed after the joint BOLD fit.
python -m "$SECTION_MODULE" landmark-context
```

Run `fit → aggregate → permutations → summarize-null` once for **both proxies** and seeds 18–47. `fit` also evaluates the paired landmark experiments. Corrected fits and summaries go to `artifacts/four_module_network/bold_normalization_corrected_30seeds/`; null draws and `summary.csv` go to `bold_session_permutation_30seeds/`. The optional standalone landmark actions use separate `_centered` output folders and do not automatically replace the joint cohort results. These runners have fixed input/output locations; no `--out` option. Assemble Figure 6 afterward.

### Figure 6c — BOLD generated from hidden-state updating

[Script](methods/figure_6c_bold_generated_from_hidden_state_updating.py).

```sh
SECTION_MODULE=four_module_network.methods.figure_6c_bold_generated_from_hidden_state_updating
python -m "$SECTION_MODULE" fit --workers 2
python -m "$SECTION_MODULE" aggregate
python -m "$SECTION_MODULE" permutations --workers 2
python -m "$SECTION_MODULE" summarize-null
# Optional separate landmark rerun; not needed after the joint BOLD fit.
python -m "$SECTION_MODULE" landmark-insertion
# Optional separate landmark rerun; not needed after the joint BOLD fit.
python -m "$SECTION_MODULE" landmark-context
```

Run `fit → aggregate → permutations → summarize-null` once for **both proxies** and seeds 18–47. `fit` also evaluates the paired landmark experiments. Corrected fits and summaries go to `artifacts/four_module_network/bold_normalization_corrected_30seeds/`; null draws and `summary.csv` go to `bold_session_permutation_30seeds/`. The optional standalone landmark actions use separate `_centered` output folders and do not automatically replace the joint cohort results. These runners have fixed input/output locations; no `--out` option. Assemble Figure 6 afterward.

## Appendix scripts

### Figure 4b — Visual architecture and learning

[Script](appendix/figure_4b_visual_architecture_and_learning.py).

```sh
SECTION_MODULE=four_module_network.appendix.figure_4b_visual_architecture_and_learning
python -m "$SECTION_MODULE" train --seed 18 --targets 1600 --out-root "$NAVIGATION_RUN" --threads 2
```

The command trains **one intact seed of the complete four-module network**, not one isolated module. Shared by all architecture sections. Writes `seed_18/update_1600/checkpoint.pt` and related training/evaluation outputs below `$NAVIGATION_RUN`. Train seeds 18–27 for Figures 4–6a, and 18–47 for BOLD; the cohort loop is below. Diagrams are static; assemble/compile them separately.

### Figure 4b — Hippocampal architecture and learning

[Script](appendix/figure_4b_hippocampal_architecture_and_learning.py).

```sh
SECTION_MODULE=four_module_network.appendix.figure_4b_hippocampal_architecture_and_learning
python -m "$SECTION_MODULE" train --seed 18 --targets 1600 --out-root "$NAVIGATION_RUN" --threads 2
```

The command trains **one intact seed of the complete four-module network**, not one isolated module. Shared by all architecture sections. Writes `seed_18/update_1600/checkpoint.pt` and related training/evaluation outputs below `$NAVIGATION_RUN`. Train seeds 18–27 for Figures 4–6a, and 18–47 for BOLD; the cohort loop is below. Diagrams are static; assemble/compile them separately.

### Figure 4b — Basal ganglia architecture and learning

[Script](appendix/figure_4b_basal_ganglia_architecture_and_learning.py).

```sh
SECTION_MODULE=four_module_network.appendix.figure_4b_basal_ganglia_architecture_and_learning
python -m "$SECTION_MODULE" train --seed 18 --targets 1600 --out-root "$NAVIGATION_RUN" --threads 2
```

The command trains **one intact seed of the complete four-module network**, not one isolated module. Shared by all architecture sections. Writes `seed_18/update_1600/checkpoint.pt` and related training/evaluation outputs below `$NAVIGATION_RUN`. Train seeds 18–27 for Figures 4–6a, and 18–47 for BOLD; the cohort loop is below. Diagrams are static; assemble/compile them separately.

### Figure 4b — Motor architecture and learning

[Script](appendix/figure_4b_motor_architecture_and_learning.py).

```sh
SECTION_MODULE=four_module_network.appendix.figure_4b_motor_architecture_and_learning
python -m "$SECTION_MODULE" train --seed 18 --targets 1600 --out-root "$NAVIGATION_RUN" --threads 2
```

The command trains **one intact seed of the complete four-module network**, not one isolated module. Shared by all architecture sections. Writes `seed_18/update_1600/checkpoint.pt` and related training/evaluation outputs below `$NAVIGATION_RUN`. Train seeds 18–27 for Figures 4–6a, and 18–47 for BOLD; the cohort loop is below. Diagrams are static; assemble/compile them separately.

### Figures 4d and 5a,d–f — HPC lesion before training

[Script](appendix/figure_4_5_pretraining_hpc_lesion.py).

```sh
python -m four_module_network.appendix.figure_4_5_pretraining_hpc_lesion fit --workers 2
python -m four_module_network.appendix.figure_4_5_pretraining_hpc_lesion plot
```

Requires lesioned seeds 18–27 at 1,600 updates in
`artifacts/hpc_lesioned_delay1_sensory3_bg_unmasked_updates1600/`, intact training
histories in `$NAVIGATION_RUN`, and the saved seed-18 spatial maps under
`artifacts/four_module_network/hpc_lesioned_delay1_sensory3_updates1600_10seeds/spatial_seed18/`.
`fit` records 300 autonomous sessions per lesioned seed and refits the Figure 5d–f
encoding/decoding analyses. `plot` writes tables, provenance, PDF and PNG to
`artifacts/four_module_network/pretraining_hpc_lesion_appendix/` and installs
`appendix_pretraining_hpc_lesion.pdf` in the manuscript figure directory. It does
not train new networks. Silent HPC units are displayed explicitly; their encoding
median is undefined when no units pass the selection criterion.

### Figure 6b,c — Paired module comparisons

[Script](appendix/figure_6b_c_paired_module_comparisons.py).

```sh
SECTION_MODULE=four_module_network.appendix.figure_6b_c_paired_module_comparisons
python -m "$SECTION_MODULE" analyze
```

Requires the completed corrected BOLD summaries and permutation seed scores. Writes paired-test tables, `roi_paired.pdf`, `pairwise_activity.pdf`, and `pairwise_updating.pdf` below `artifacts/four_module_network/bold_roi_refinement_30seeds/`. Use the Appendix assembly command below for the manuscript-sized layouts.

## Train the navigation cohort once

All six model Methods entries and four architecture Appendix entries use the same
trainer. Run the following once for the BOLD cohort (use `range(18,28)` for only the
ten-seed analyses):

```sh
python - <<'PYCOHORT'
import subprocess, sys
for seed in range(18, 48):
    subprocess.run([
        sys.executable, '-m',
        'four_module_network.methods.figure_4a_reward_guided_navigation',
        'train', '--seed', str(seed), '--targets', '1600', '--threads', '2',
        '--out-root', 'artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600',
    ], check=True)
PYCOHORT
```

This preserves the fixed checkpoint location used by the Figure 6 and BOLD runners.
For a different output root, the relevant source path constants must also be set
explicitly; changing a shell variable alone does not change those runners.

## Additional archive requirement for BOLD aggregation

The `aggregate` action also compares corrected results against the earlier BOLD
analysis and verifies checkpoint identity. Restore these original archive folders
under `artifacts/four_module_network/` as well as the new corrected fits:

- `delay1_sensory3_updates1600_30seeds/bold/`;
- `landmark_surprise_sensory3_30seeds/`;
- `landmark_context_sensory3_30seeds/`.

Without those original fits/metadata, `fit` alone does not make the existing
comparison-based `aggregate` action runnable. These files are required inputs to the aggregation step.

## Assemble Figures 4–6 and the navigation appendix

### Figures 4 and 5: saved manuscript analysis archive

```sh
python -m four_module_network._support.manuscript \
  --figures 4 5 --out artifacts/reproduction/four_module_figures
```

This writes `placefields_four_regions.pdf`, `figure5_combined.pdf`, PNGs, and a
provenance manifest. Add `--install` to copy the renders into manuscript `figures/`.
It reads the manuscript analysis tree
`artifacts/four_module_network/delay1_sensory3_updates1600_10seeds/`:
`figure4/`, `figure5/`, and `example_seed18/`, plus the checkpoint cohort and packaged
static vector assets. These paths are defined in `_support/_manuscript.py`.
The Figure 5 experimental comparison is a packaged published vector asset; it is
not simulated by a Methods script.

Fresh analysis outputs under `$FIGURE5_RUN` do **not** automatically replace this
manuscript input tree. There is currently no single CLI that promotes a new cohort into
all manuscript layouts: review the new results and explicitly update the builder's
declared input locations/metadata. The per-section commands above still generate
their own numerical tables and diagnostic plots.

For the latest Figure 4 typography, with the original vector base restored:

```sh
python scripts/enlarge_figure4_fonts.py
```

This edits the installed Figure 4 in place and requires
`artifacts/figure4_typography/figure4_before_font_enlargement.pdf` for exact
reproduction. That original base is not distributed on GitHub.

### Figure 6: current combined figure

After Methods 6a and the shared 6b/c workflow are complete:

```sh
python scripts/build_figure6_autonomous.py
```

This writes **directly into** `paper/brain-wide representations/figures/`:
`figure6_autonomous_combined.pdf/png`, its component PDFs, plotted-data CSV and
manifest. It requires:

- `channel_population_autonomous_10seeds/paired_summary_fdr_bh.csv`;
- `bold_normalization_corrected_30seeds/new_bold_summary.csv`,
  `new_surprise_summary.csv`, and `new_context_summary.csv`;
- `bold_session_permutation_30seeds/summary.csv`.

All paths above are under `artifacts/four_module_network/`. Use this script for the
current 6a–c arrangement, rather than the older generic builder's `--figures 6`
output name/layout.

### Appendix figures

After running the paired-comparison `analyze` action:

```sh
mkdir -p 'paper/brain-wide representations/figures'
python -c "from scripts.plot_readable_appendix import roi; roi()"
python scripts/combine_appendix_paired_figures.py
```

The first command renders `appendix_bold_roi_paired.pdf`,
`appendix_bold_pairwise_activity.pdf`, and `appendix_bold_pairwise_updating.pdf`
in `paper/brain-wide representations/figures/`. The second combines these vector
plots into `appendix_bold_combined.pdf`: paired readouts above the activity and
updating matrices. It does not rerun statistical tests.

The VIS/HPC/BG/MOTOR appendix diagrams are inline TikZ in the separately supplied
manuscript's `appendix.tex`. Their section scripts expose model source; rendering
those diagrams requires the manuscript source and a LaTeX installation.

## Validate code

```sh
python -m pytest
python -m ruff check .
```

Missing historical archives are reported as test skips. Missing analysis data or
incompatible source/checkpoint hashes should be resolved by restoring the correct
archive or fitting into a fresh folder, not by disabling the checks.
