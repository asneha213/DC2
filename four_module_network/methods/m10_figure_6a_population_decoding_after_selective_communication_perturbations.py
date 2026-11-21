"""Methods: Figure 6a: Population decoding after selective communication perturbations.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'methods',
 'figure': '6a',
 'title': 'Population decoding after selective communication perturbations',
 'label': 'methods:coordination-interventions',
 'components': [['four_module_network._support.channel_population_autonomous', 'fit_ridge'],
                ['four_module_network._support.channel_population_autonomous', 'run'],
                ['four_module_network._support.channel_population_autonomous', 'summarize']],
 'actions': {'evaluate': {'module': 'four_module_network._support.channel_population_autonomous',
                          'args': []},
             'fdr': {'module': 'four_module_network._support.section_checks', 'args': ['fdr']}},
 'note': 'Autonomous intact/silenced runs, separate decoder fits, and BH FDR over all 196 '
         'comparisons. No matched trajectory replay.'}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
