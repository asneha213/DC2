"""Appendix: Figure 2d,e: Matched comparison conditions.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'appendix',
 'figure': '2d_e',
 'title': 'Matched comparison conditions',
 'label': 'app:tracking-conditions',
 'components': [['two_module_network._support.factorial.training', 'build_models'],
                ['two_module_network._support.factorial.figure2c_e', 'replay']],
 'actions': {'evaluate': {'module': 'two_module_network._support.factorial.evaluate_longer',
                          'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
