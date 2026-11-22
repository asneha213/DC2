"""Appendix: Figure 6b,c: Time-conversion and noise sensitivity.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'appendix',
 'figure': '6b_c',
 'title': 'Time-conversion and noise sensitivity',
 'label': 'app:bold-assumptions',
 'components': [['four_module_network._support.bold_assumption_sweep', 'prepare'],
                ['four_module_network._support.bold_assumption_sweep', 'run']],
 'actions': {'fit': {'module': 'four_module_network._support.bold_assumption_sweep', 'args': []},
             'plot': {'module': 'four_module_network._support.bold_assumption_sweep_plot',
                      'function': 'main',
                      'args': []}},
 'note': 'Retained in the manuscript source under an inactive additional-analyses block; not '
         'displayed in the current PDF.'}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
