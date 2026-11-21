"""Methods: Figure 5a: Spatial tuning analysis.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'methods',
 'figure': '5a',
 'title': 'Spatial tuning analysis',
 'label': 'methods:spatial-tuning',
 'components': [['four_module_network.tdas', 'classify_units_from_fit'],
                ['four_module_network.tdas', 'tuning'],
                ['four_module_network._support.figure5a_d', 'main']],
 'actions': {'fit': {'module': 'four_module_network._support.section_checks', 'args': ['spatial']}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
