"""Appendix: Figure 2d,f: Held-out evaluation and paired trajectories.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'appendix',
 'figure': '2d_f',
 'title': 'Held-out evaluation and paired trajectories',
 'label': 'app:tracking-evaluation',
 'components': [['two_module_network._support.factorial.figure2c_e', 'replay'],
                ['two_module_network._support._evaluation', 'replay']],
 'actions': {'evaluate': {'module': 'two_module_network._support.factorial.evaluate_longer',
                          'args': []},
             'ablate': {'module': 'two_module_network._support.factorial.acute_ec_longer',
                        'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
