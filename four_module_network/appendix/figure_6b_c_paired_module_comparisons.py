"""Appendix: Figure 6b,c: Paired module comparisons.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'appendix',
 'figure': '6b_c',
 'title': 'Paired module comparisons',
 'label': 'app:bold-pairwise',
 'components': [['four_module_network._support.bold_roi_analysis', 'analyze'],
                ['four_module_network._support.bold_roi_analysis', 'plots']],
 'actions': {'analyze': {'module': 'four_module_network._support.bold_roi_analysis',
                         'function': 'main',
                         'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
