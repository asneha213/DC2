"""Appendix: Figure 2: Training validation and learning curves.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'appendix',
 'figure': '2',
 'title': 'Training validation and learning curves',
 'label': 'app:tracking-training-details',
 'components': [['two_module_network._support.factorial.run_longer', 'train_one'],
                ['two_module_network._support.factorial.run_longer', 'plot_curves']],
 'actions': {'train': {'module': 'two_module_network._support.factorial.run_longer', 'args': []},
             'plot': {'module': 'two_module_network._support.section_checks',
                      'args': ['learning-curves']}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
