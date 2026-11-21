"""Appendix: Figure 2: Extended training and complete cohort.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'appendix',
 'figure': '2',
 'title': 'Extended training and complete cohort',
 'label': 'app:tracking-extended',
 'components': [['two_module_network._support.factorial.run_longer', 'main']],
 'actions': {'train': {'module': 'two_module_network._support.factorial.run_longer', 'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
