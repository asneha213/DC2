"""Methods: Figure 6c: BOLD generated from hidden-state updating.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'methods',
 'figure': '6c',
 'title': 'BOLD generated from hidden-state updating',
 'label': 'methods:bold-updating',
 'components': [['four_module_network._support._bold', 'forward'],
                ['four_module_network._support.bold_permutation', 'run']],
 'actions': {'fit': {'module': 'four_module_network._support.bold_normalization_cohort',
                     'args': []},
             'aggregate': {'module': 'four_module_network._support.bold_normalization_comparison',
                           'function': 'main',
                           'args': []},
             'permutations': {'module': 'four_module_network._support.bold_permutation_workflow',
                              'args': []},
             'summarize-null': {'module': 'four_module_network._support.bold_permutation_plot',
                                'function': 'main',
                                'args': []},
             'landmark-insertion': {'module': 'four_module_network._support.landmark_surprise',
                                    'args': []},
             'landmark-context': {'module': 'four_module_network._support.landmark_context',
                                  'args': []}},
 'note': 'This section displays the updating proxy. Fits and permutations compute both proxies '
         'jointly to preserve the published correction families and matched noise.'}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
