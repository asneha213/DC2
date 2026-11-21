"""Appendix: Figure 2c: Task development and independent validation.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'appendix',
 'figure': '2c',
 'title': 'Task development and independent validation',
 'label': 'app:task-development',
 'components': [['two_module_network.task', 'TaskConfig'],
                ['two_module_network.task', 'TrackingTask']],
 'actions': {'check': {'module': 'two_module_network._support.section_checks', 'args': ['task']}},
 'note': 'The task smoke check validates execution of the selected environment; the historical '
         'parameter-selection sweep is documented in the manuscript, but its original sweep runner '
         'is not present in this checkout.'}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
