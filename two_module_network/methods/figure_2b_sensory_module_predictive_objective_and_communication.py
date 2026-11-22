"""Methods: Figure 2b: Sensory module predictive objective and communication.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'methods',
 'figure': '2b',
 'title': 'Sensory module predictive objective and communication',
 'label': 'methods:tracking-sensory',
 'components': [['two_module_network.tdas', 'Sender'],
                ['two_module_network.task', 'local_sensory_targets']],
 'actions': {'train': {'module': 'two_module_network._support.factorial.run_longer', 'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
