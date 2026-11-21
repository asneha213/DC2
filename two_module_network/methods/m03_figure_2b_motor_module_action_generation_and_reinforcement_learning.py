"""Methods: Figure 2b: Motor module action generation and reinforcement learning.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'methods',
 'figure': '2b',
 'title': 'Motor module action generation and reinforcement learning',
 'label': 'methods:tracking-motor',
 'components': [['two_module_network.tdas', 'Motor'],
                ['two_module_network._support.factorial.training', 'run']],
 'actions': {'train': {'module': 'two_module_network._support.factorial.run_longer', 'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
