# DC²

**Delay-compensated distributed coordination:** recurrent modules exchange predictions to
coordinate behavior despite sensory, communication, and action delays.

The [GitHub repository](https://github.com/asneha213/DC2) is named `DC2`; Python modules use `dc2` for valid import names.

[Code organization](docs/CODE_ORGANIZATION.md) ·
[Reproduction details](docs/REPRODUCIBILITY.md)

This repository distributes code and configuration. Checkpoints, numerical result
archives, manuscript LaTeX, and generated manuscript PDFs are not included.
The end-to-end pipelines below generate model checkpoints and numerical results
from scratch; no result archive is required. Static schematics and the attributed
experimental comparison in Figure 5b are packaged assets.

## Setup

Python 3.11+. Run from the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

<a id="figure-pipelines"></a>

## Figure pipelines

The supported from-scratch entry point trains every required model, evaluates it,
fits readouts, runs interventions, and assembles the requested figures:

```sh
# Install TeX Live or MacTeX with pdflatex, standalone, and TikZ for schematics.
python -m reproduction run --out artifacts/reproduction --appendix --workers 2
```

Run each figure separately using the same output folder. Each command trains any
missing models and runs the required analyses; completed stages are reused:

```sh
# Figure 1 — schematic; no training required
python -m reproduction run --figures 1 --out artifacts/reproduction

# Figure 2 — train tracking models, evaluate, and plot
python -m reproduction run --figures 2 --out artifacts/reproduction

# Figure 3 — reuse tracking models from Figure 2, decode, run interventions, and plot
python -m reproduction run --figures 3 --out artifacts/reproduction

# Figure 4 — train navigation models, evaluate, and plot
python -m reproduction run --figures 4 --out artifacts/reproduction

# Figure 5 — reuse navigation models from Figure 4, fit representation analyses, and plot
python -m reproduction run --figures 5 --out artifacts/reproduction

# Figure 6 — reuse navigation models, train additional BOLD seeds, analyze, and plot
python -m reproduction run --figures 6 --out artifacts/reproduction
```

These commands use the full manuscript training settings and run offline once
Python dependencies are installed. Figure 1 requires LaTeX. Each fresh output
directory starts from scratch; final figures are saved in its `figures/` subfolder.
Figure 5b retains the packaged experimental comparison; all model-derived panels
are regenerated. Run these commands in any order: Figure 3 reuses Figure 2
checkpoints when available, and Figures 4–6 share navigation checkpoints. Figure 6
trains only the additional seeds needed for its thirty-network BOLD cohort when
the ten-network navigation cohort already exists. You can also request several
figures together with `--figures 2 3`.

Keep the same output path, source code, and profile to reuse completed stages. If
you already started with a different output folder, use that folder for subsequent
figures instead of starting a new one. Keep smoke runs in their separate folder.

Dependencies are automatic: Figure 5 trains its navigation cohort; Figure 6 trains
all thirty networks needed for BOLD and reuses ten for the channel interventions.
Reusing the same output directory skips completed, checksum-verified stages.

```sh
# Inspect the full dependency plan without running anything.
python -m reproduction plan --out artifacts/reproduction --appendix
# Exercise training, analysis, and plotting with reduced training and cohorts.
python -m reproduction run --out artifacts/reproduction-smoke --profile smoke --appendix --workers 2
```

Smoke figures are visibly marked and are **not manuscript results**. Full training
is a substantial computation. Increase `--workers` only if memory permits; each
worker runs an independent seed with one CPU compute thread.

See [the complete reproduction guide](docs/REPRODUCIBILITY.md) for one command per
figure, output filenames, settings, restart behavior, and the experimental-panel
exception. Existing section scripts below remain useful for individual analyses;
some use historical default paths. Use `reproduction` for a fresh checkout.

### Figure 1

- [figure1.tex](scripts/figure1.tex) — standalone TikZ figure; no training required.

```sh
mkdir -p artifacts/figure1
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=artifacts/figure1 scripts/figure1.tex
```

Output: `artifacts/figure1/figure1.pdf`.

### Figure 2

Train five conditions × ten seeds for 2,200 updates.

- [figure_2_delayed_sensorimotor_loop_training_procedure.py](two_module_network/methods/figure_2_delayed_sensorimotor_loop_training_procedure.py) — Train (`train`).
- [figure_2d_e_comparison_with_theoretical_controls.py](two_module_network/methods/figure_2d_e_comparison_with_theoretical_controls.py) — Evaluate controls (`evaluate`).
- [figure_2f_test_time_efference_copy_ablation.py](two_module_network/methods/figure_2f_test_time_efference_copy_ablation.py) — Evaluate efference-copy ablations (`evaluate`).
- [manuscript.py](two_module_network/_support/manuscript.py) — Assemble (`--figures 2`).

### Figure 3

Reuse Figure 2 checkpoints. The decoding step covers both population and history baselines.

- [figure_3a_population_decoding_analysis.py](two_module_network/methods/figure_3a_population_decoding_analysis.py) — Fit population and history decoders (`fit`).
- [figure_3c_g_empirical_signatures_of_dc2.py](two_module_network/methods/figure_3c_g_empirical_signatures_of_dc2.py) — Run probes and message shuffling (`evaluate`).
- [manuscript.py](two_module_network/_support/manuscript.py) — Assemble (`--figures 3`).

### Figure 4

Train navigation seeds 18–27 for Figures 4–5; extend to 18–47 for Figure 6 BOLD analyses.

- [figure_4a_reward_guided_navigation.py](four_module_network/methods/figure_4a_reward_guided_navigation.py) — Train (`train`).
- [manuscript.py](four_module_network/_support/manuscript.py) — Assemble saved summary tables (`--figures 4`).

### Figure 5

Reuse Figure 4 checkpoints. Encoding and population decoding share one analysis run.

- [figure_5a_spatial_tuning_analysis.py](four_module_network/methods/figure_5a_spatial_tuning_analysis.py) — Compute spatial tuning (`fit`).
- [figure_5c_d_time_varying_encoding_of_task_variables_and_selectivity_analysis.py](four_module_network/methods/figure_5c_d_time_varying_encoding_of_task_variables_and_selectivity_analysis.py) — Compute encoding, selectivity, and decoding (`fit`).
- [manuscript.py](four_module_network/_support/manuscript.py) — Assemble (`--figures 5`).

### Figure 6

Reuse Figure 4 checkpoints: ten seeds for decoding, thirty for BOLD. The BOLD script computes both proxies.

- [figure_6a_population_decoding_after_selective_communication_perturbations.py](four_module_network/methods/figure_6a_population_decoding_after_selective_communication_perturbations.py) — Run `evaluate`, then `fdr`.
- [figure_6b_bold_generated_from_activity_magnitude.py](four_module_network/methods/figure_6b_bold_generated_from_activity_magnitude.py) — Run `fit`, `aggregate`, `permutations`, then `summarize-null`.
- [build_figure6_autonomous.py](scripts/build_figure6_autonomous.py) — Assemble with `python scripts/build_figure6_autonomous.py`.

## Reproduction requirements

- Checkpoints and numerical archives are excluded from Git. Figure 2 evaluation
  also requires the original 550-update cohort; Figure 6 aggregation requires
  historical BOLD fits.
- Figure 4 needs archived summary tables. Figure 5's builder reads accepted
  archives; fresh analysis outputs must be connected explicitly.
- Figures 2–4 use archived PDF bases for the latest typography. Those scripts
  restore archived plots; they do not style newly computed results.
- See the package guides above for required paths and outputs.

## Tests

```sh
python -m pytest
python -m ruff check .
```

Archive-dependent tests skip when their inputs are absent.

## Attribution

The experimental comparison in Figure 5b is from van Beest et al. (2026).
