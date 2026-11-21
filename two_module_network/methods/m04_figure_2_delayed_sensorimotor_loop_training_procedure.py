"""Methods: Figure 2: Delayed sensorimotor loop training procedure.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'methods',
 'figure': '2',
 'title': 'Delayed sensorimotor loop training procedure',
 'label': 'methods:tracking-training',
 'components': [['two_module_network._support.factorial.training', 'run']],
 'actions': {'train': {'module': 'two_module_network._support.factorial.run_longer', 'args': []},
             'train-one': {'module': 'two_module_network._support.factorial.train', 'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
