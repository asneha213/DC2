"""Appendix: Figure 2b: Motor architecture and learning.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'appendix',
 'figure': '2b',
 'title': 'Motor architecture and learning',
 'label': 'app:tracking-motor-diagram',
 'components': [['two_module_network.tdas', 'Motor'],
                ['two_module_network._support.factorial.training', 'run']],
 'actions': {},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
