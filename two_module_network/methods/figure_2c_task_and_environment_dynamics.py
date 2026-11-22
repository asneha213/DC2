"""Methods: Figure 2c: Task and environment dynamics.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'methods',
 'figure': '2c',
 'title': 'Task and environment dynamics',
 'label': 'methods:tracking-task',
 'components': [['two_module_network.task', 'TaskConfig'],
                ['two_module_network.task', 'TrackingTask'],
                ['two_module_network.task', 'local_sensory_targets']],
 'actions': {'check': {'module': 'two_module_network._support.section_checks', 'args': ['task']}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
