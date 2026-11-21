"""Methods: Figure 3a: Population decoding analysis.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'methods',
 'figure': '3a',
 'title': 'Population decoding analysis',
 'label': 'methods:population-decoding',
 'components': [['two_module_network._support._analysis', 'decoding'],
                ['two_module_network._support._evaluation', 'decode']],
 'actions': {'fit': {'module': 'two_module_network._support.factorial.figure3_longer',
                     'args': ['--stage', 'decoding']}},
 'note': 'The shared fit also produces the input-history baselines for Figure 3b.'}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
