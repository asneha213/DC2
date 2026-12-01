# Two-module DC²: run Methods and Appendix sections

## From-scratch pipeline

Use the [end-to-end reproduction guide](../docs/REPRODUCIBILITY.md) to train all
required models and generate final figures without archived inputs. For example:

```sh
python -m reproduction run --out artifacts/reproduction --figures 2 3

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
TRACKING_RUN=artifacts/two_module_factorial_long_2200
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

### Figure 2c — Task and environment dynamics

[Script](methods/figure_2c_task_and_environment_dynamics.py).

```sh
SECTION_MODULE=two_module_network.methods.figure_2c_task_and_environment_dynamics
python -m "$SECTION_MODULE" check --episodes 32 --seed 918
```

Runs the selected environment and checks finite trajectories, command bounds, and the actuation delay; prints JSON. This is not the unavailable historical parameter-selection sweep. Figure 2c is a static task illustration; see the figure-assembly instructions below.

### Figure 2b — Sensory module predictive objective and communication

[Script](methods/figure_2b_sensory_module_predictive_objective_and_communication.py).

```sh
SECTION_MODULE=two_module_network.methods.figure_2b_sensory_module_predictive_objective_and_communication
python -m "$SECTION_MODULE" train --out "$TRACKING_RUN" --updates 2200 --seeds 10 --workers 4
```

Shared training command for all five learned conditions and seeds 1–10; run it once, not once per subsection. Writes checkpoints and completion/validation records below `$TRACKING_RUN/training/`. The extended-run audit also requires the original 550-update reference cohort. This command alone does not generate the final figure.

### Figure 2b — Motor module action generation and reinforcement learning

[Script](methods/figure_2b_motor_module_action_generation_and_reinforcement_learning.py).

```sh
SECTION_MODULE=two_module_network.methods.figure_2b_motor_module_action_generation_and_reinforcement_learning
python -m "$SECTION_MODULE" train --out "$TRACKING_RUN" --updates 2200 --seeds 10 --workers 4
```

Shared training command for all five learned conditions and seeds 1–10; run it once, not once per subsection. Writes checkpoints and completion/validation records below `$TRACKING_RUN/training/`. The extended-run audit also requires the original 550-update reference cohort. This command alone does not generate the final figure.

### Figure 2 — Delayed sensorimotor loop training procedure

[Script](methods/figure_2_delayed_sensorimotor_loop_training_procedure.py).

```sh
SECTION_MODULE=two_module_network.methods.figure_2_delayed_sensorimotor_loop_training_procedure
python -m "$SECTION_MODULE" train --out "$TRACKING_RUN" --updates 2200 --seeds 10 --workers 4
# Optional smoke run only: two updates do not reproduce the manuscript.
python -m "$SECTION_MODULE" train-one --condition prediction_ec --seed 1 --seeds 1 --updates 2 --out artifacts/tracking_smoke
```

Shared training command for all five learned conditions and seeds 1–10; run it once, not once per subsection. Writes checkpoints and completion/validation records below `$TRACKING_RUN/training/`. The extended-run audit also requires the original 550-update reference cohort. This command alone does not generate the final figure.

### Figure 2d,e — Comparison with theoretical controls

[Script](methods/figure_2d_e_comparison_with_theoretical_controls.py).

```sh
SECTION_MODULE=two_module_network.methods.figure_2d_e_comparison_with_theoretical_controls
python -m "$SECTION_MODULE" evaluate --run "$TRACKING_RUN" --seeds 10 --updates 2200
python -m "$SECTION_MODULE" train --out "$TRACKING_RUN" --updates 2200 --seeds 10 --workers 4
```

Shared training command for all five learned conditions and seeds 1–10; run it once, not once per subsection. Writes checkpoints and completion/validation records below `$TRACKING_RUN/training/`. The extended-run audit also requires the original 550-update reference cohort. This command alone does not generate the final figure.

### Figure 2f — Test-time efference copy ablation

[Script](methods/figure_2f_test_time_efference_copy_ablation.py).

```sh
SECTION_MODULE=two_module_network.methods.figure_2f_test_time_efference_copy_ablation
python -m "$SECTION_MODULE" evaluate --run "$TRACKING_RUN" --seeds 10
```

Requires the complete tracking cohort. Writes `acute_ec_ablation_by_seed.csv` under `$TRACKING_RUN/evaluation_10_seeds/`. Run the Figure 2 builder afterward.

### Figure 3a — Population decoding analysis

[Script](methods/figure_3a_population_decoding_analysis.py).

```sh
SECTION_MODULE=two_module_network.methods.figure_3a_population_decoding_analysis
python -m "$SECTION_MODULE" fit --run "$TRACKING_RUN" --seeds 10
```

One shared run fits both population and 21-step input-history decoders, using complete 2,200-update checkpoints. Writes cached fits under `$TRACKING_RUN/figure3_10_seeds/decoding_seeds/` and pooled tables under `decoding/`. Run once for both 3a and 3b; assemble Figure 3 afterward.

### Figure 3b — Input-history decoding baselines

[Script](methods/figure_3b_input_history_decoding_baselines.py).

```sh
SECTION_MODULE=two_module_network.methods.figure_3b_input_history_decoding_baselines
python -m "$SECTION_MODULE" fit --run "$TRACKING_RUN" --seeds 10
```

One shared run fits both population and 21-step input-history decoders, using complete 2,200-update checkpoints. Writes cached fits under `$TRACKING_RUN/figure3_10_seeds/decoding_seeds/` and pooled tables under `decoding/`. Run once for both 3a and 3b; assemble Figure 3 afterward.

### Figure 3c–g — Empirical signatures of DC²

[Script](methods/figure_3c_g_empirical_signatures_of_dc2.py).

```sh
SECTION_MODULE=two_module_network.methods.figure_3c_g_empirical_signatures_of_dc2
python -m "$SECTION_MODULE" evaluate --run "$TRACKING_RUN" --seeds 10
```

Requires the same complete tracking cohort. The shared intervention run writes `probes/` and `shuffle/` under `$TRACKING_RUN/figure3_10_seeds/`. It covers both command/forecast probes and closed-loop shuffling; assemble Figure 3 afterward.

## Appendix scripts

### Figure 2c — Choosing and validating the tracking task

[Script](appendix/figure_2c_task_development_and_independent_validation.py).

```sh
SECTION_MODULE=two_module_network.appendix.figure_2c_task_development_and_independent_validation
python -m "$SECTION_MODULE" check --episodes 32 --seed 918
```

Runs the selected environment and checks finite trajectories, command bounds, and the actuation delay; prints JSON. This is not the unavailable historical parameter-selection sweep. Figure 2c is a static task illustration; see the figure-assembly instructions below.

### Figure 2b — Sensory architecture and learning

[Script](appendix/figure_2b_sensory_architecture_and_learning.py).

```sh
SECTION_MODULE=two_module_network.appendix.figure_2b_sensory_architecture_and_learning
python -m "$SECTION_MODULE" source
```

Source-only architecture entry: inspect the shared definitions; the corresponding diagram is embedded in the manuscript LaTeX. Compile the manuscript to render it.

### Figure 2b — Motor architecture and learning

[Script](appendix/figure_2b_motor_architecture_and_learning.py).

```sh
SECTION_MODULE=two_module_network.appendix.figure_2b_motor_architecture_and_learning
python -m "$SECTION_MODULE" source
```

Source-only architecture entry: inspect the shared definitions; the corresponding diagram is embedded in the manuscript LaTeX. Compile the manuscript to render it.

### Figure 2 — Training validation and learning curves

[Script](appendix/figure_2_training_validation_and_learning_curves.py).

```sh
SECTION_MODULE=two_module_network.appendix.figure_2_training_validation_and_learning_curves
python -m "$SECTION_MODULE" train --out "$TRACKING_RUN" --updates 2200 --seeds 10 --workers 4
python -m "$SECTION_MODULE" plot --run "$TRACKING_RUN" --out artifacts/two_module_network/appendix_learning_curves
```

Shared training command for all five learned conditions and seeds 1–10; run it once, not once per subsection. Writes checkpoints and completion/validation records below `$TRACKING_RUN/training/`. The extended-run audit also requires the original 550-update reference cohort. This command alone does not generate the final figure.

### Figure 2 — Optimization and training schedule

[Script](appendix/figure_2_optimization_and_training_schedule.py).

```sh
SECTION_MODULE=two_module_network.appendix.figure_2_optimization_and_training_schedule
python -m "$SECTION_MODULE" train --out "$TRACKING_RUN" --updates 2200 --seeds 10 --workers 4
```

Shared training command for all five learned conditions and seeds 1–10; run it once, not once per subsection. Writes checkpoints and completion/validation records below `$TRACKING_RUN/training/`. The extended-run audit also requires the original 550-update reference cohort. This command alone does not generate the final figure.

### Figure 2 — Validation checkpoint selection and reuse

[Script](appendix/figure_2_validation_checkpoint_selection_and_reuse.py).

```sh
SECTION_MODULE=two_module_network.appendix.figure_2_validation_checkpoint_selection_and_reuse
python -m "$SECTION_MODULE" train --out "$TRACKING_RUN" --updates 2200 --seeds 10 --workers 4
```

Shared training command for all five learned conditions and seeds 1–10; run it once, not once per subsection. Writes checkpoints and completion/validation records below `$TRACKING_RUN/training/`. The extended-run audit also requires the original 550-update reference cohort. This command alone does not generate the final figure.

### Figure 2 — Extended training and complete cohort

[Script](appendix/figure_2_extended_training_and_complete_cohort.py).

```sh
SECTION_MODULE=two_module_network.appendix.figure_2_extended_training_and_complete_cohort
python -m "$SECTION_MODULE" train --out "$TRACKING_RUN" --updates 2200 --seeds 10 --workers 4
```

Shared training command for all five learned conditions and seeds 1–10; run it once, not once per subsection. Writes checkpoints and completion/validation records below `$TRACKING_RUN/training/`. The extended-run audit also requires the original 550-update reference cohort. This command alone does not generate the final figure.

### Figure 2 — Training duration and learning curves

[Script](appendix/figure_2_training_duration_and_learning_curves.py).

```sh
SECTION_MODULE=two_module_network.appendix.figure_2_training_duration_and_learning_curves
python -m "$SECTION_MODULE" plot --run "$TRACKING_RUN" --out artifacts/two_module_network/appendix_learning_curves
```

Requires saved `training/*/seed_*/periodic_evaluation.csv` under `$TRACKING_RUN`. Writes learning-curve PDFs/PNGs and CSV to `artifacts/two_module_network/appendix_learning_curves/`. See the Appendix assembly command below for the manuscript layout.

### Figure 2d,e — Matched comparison conditions

[Script](appendix/figure_2d_e_matched_comparison_conditions.py).

```sh
SECTION_MODULE=two_module_network.appendix.figure_2d_e_matched_comparison_conditions
python -m "$SECTION_MODULE" evaluate --run "$TRACKING_RUN" --seeds 10 --updates 2200
```

Requires all five conditions × ten tracking checkpoints, their completion records, and original-550 audit records. Writes held-out scores, paired trajectories and provenance to `$TRACKING_RUN/evaluation_10_seeds/`. The `ablate` action additionally computes Figure 2f. Assemble Figure 2 afterward.

### Figure 2d–f — Held-out evaluation and paired trajectories

[Script](appendix/figure_2d_f_held_out_evaluation_and_paired_trajectories.py).

```sh
SECTION_MODULE=two_module_network.appendix.figure_2d_f_held_out_evaluation_and_paired_trajectories
python -m "$SECTION_MODULE" evaluate --run "$TRACKING_RUN" --seeds 10 --updates 2200
python -m "$SECTION_MODULE" ablate --run "$TRACKING_RUN" --seeds 10
```

Requires all five conditions × ten tracking checkpoints, their completion records, and original-550 audit records. Writes held-out scores, paired trajectories and provenance to `$TRACKING_RUN/evaluation_10_seeds/`. The `ablate` action additionally computes Figure 2f. Assemble Figure 2 afterward.

### Figure 3g — Testing whether tracking depends on sensory forecasts

[Script](appendix/figure_3g_closed_loop_sensory_message_shuffling.py).

```sh
SECTION_MODULE=two_module_network.appendix.figure_3g_closed_loop_sensory_message_shuffling
python -m "$SECTION_MODULE" evaluate --run "$TRACKING_RUN" --seeds 10
```

Requires the same complete tracking cohort. The shared intervention run writes `probes/` and `shuffle/` under `$TRACKING_RUN/figure3_10_seeds/`. It covers both command/forecast probes and closed-loop shuffling; assemble Figure 3 afterward.

## Assemble Figures 2–3 and the tracking appendix

**From an complete saved manuscript cohort**, after the fitting/evaluation steps:

```sh
python -m two_module_network._support.manuscript \
  --run "$TRACKING_RUN" --figures 2 3 \
  --out artifacts/reproduction/two_module_figures
```

Outputs are `figure2/figure2_coordination.pdf` and
`figure3/figure3_representations.pdf` plus PNGs and `manifest.json` in that output
folder. Add `--install` only when you want these renders copied into the manuscript
`figures/` folder. The builder checks the complete 50-checkpoint cohort even when
selecting only one figure.

Required Figure 2 inputs in `$TRACKING_RUN/evaluation_10_seeds/` include
`tracking_by_seed.csv`, `trajectories.npz`, `acute_ec_ablation_by_seed.csv`,
`provenance.json`, and the archived **static** `figure2c_tracking_task.pdf`.
Figure 3 additionally requires `figure3_10_seeds/{decoding,probes,shuffle}/`.
The complete reproduction archive includes the original-550 checkpoint/audit
records required by the extended-cohort checks; a new training folder alone is
not automatically ready for this renderer. The 550-update checks read original
prediction/raw checkpoints under `results_decorrelated_three_training/` and matched
control checkpoints under `artifacts/two_module_factorial/training/`. These are
additional archive dependencies of the extended training/evaluation pipeline.

To render just the manuscript's learning-curve appendix from its saved CSV:

```sh
python -c "from scripts.plot_readable_appendix import curves; curves()"
```

This writes `paper/brain-wide representations/figures/figure2_learning_curves.pdf`.
The sensory/motor Appendix architecture drawings and reference-trajectory drawing
are inline TikZ in the separately supplied manuscript source (`appendix.tex` and
`template.tex`); they require that source and a LaTeX installation.

### Exact typography versus scientific panels

The numerical builders reproduce plots, but the latest editorial typography uses
saved vector bases that are **not included in GitHub**. With the original typography
archive restored, these commands apply the current Figure 2/3 formatting in place:

```sh
python scripts/uniform_figure2_headings.py
python scripts/uniform_figure3_titles.py
```

Required bases include `artifacts/figure2_typography/figure2_before_uniform_headings.pdf`,
`figure2_before_enlargement.pdf` in the same directory, and
`artifacts/figure3_typography/figure3_before_uniform_titles.pdf`.
Do not bootstrap these scripts from an already edited figure and expect identical
output. The manuscript source and PDFs are kept locally and are not distributed here.

## Validate code

```sh
python -m pytest
python -m ruff check .
```

Missing historical archives are reported as test skips. Missing analysis data or
incompatible source/checkpoint hashes should be resolved by restoring the correct
archive or fitting into a fresh folder, not by disabling the checks.
