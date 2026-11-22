"""Methods: Figure 4a: Four-module network description.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'methods',
 'figure': '4a',
 'title': 'Four-module network description',
 'label': 'methods:navigation-network',
 'components': [['four_module_network.tdas', 'TensorDelayQueue'],
                ['four_module_network.tdas', 'PredictiveVisHpc'],
                ['four_module_network.tdas', 'BasalGanglia'],
                ['four_module_network.tdas', 'MotorPolicy']],
 'actions': {'train': {'module': 'four_module_network._support.train_snapshot_batch', 'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
