# DC²

**Delay-compensated distributed coordination:** recurrent modules exchange predictions to
coordinate behavior despite sensory, communication, and action delays.

The [GitHub repository](https://github.com/asneha213/DC2) is named `DC2`; Python modules use `dc2` for valid import names.

[Code organization](docs/CODE_ORGANIZATION.md) ·
[Reproduction details](docs/REPRODUCIBILITY.md)

This repository distributes code and configuration. Checkpoints, numerical result
archives, manuscript LaTeX, and generated manuscript PDFs are not included.
The guides identify required inputs and which steps require separately obtained
archives.

## Setup

Python 3.11+. Run from the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

<a id="figure-pipelines"></a>

## Figure pipelines

Run the scripts below in order. Exact commands and arguments:
[Figures 2–3](two_module_network/README.md) ·
[Figures 4–6](four_module_network/README.md).
Run package scripts with `python -m package.folder.script_name` (omit `.py`).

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
