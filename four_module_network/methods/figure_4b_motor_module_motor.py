"""Methods: Figure 4b: Motor module MOTOR.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'methods',
 'figure': '4b',
 'title': 'Motor module MOTOR',
 'label': 'methods:motor',
 'components': [['four_module_network.dc2', 'MotorPolicy'],
                ['four_module_network.dc2', 'collect_rollout'],
                ['four_module_network.dc2', 'gae'],
                ['four_module_network.dc2', 'ppo_update']],
 'actions': {'train': {'module': 'four_module_network._support.train_snapshot_batch', 'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
