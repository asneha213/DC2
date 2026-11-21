"""Methods: Figure 4b: Visual module VIS.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'methods',
 'figure': '4b',
 'title': 'Visual module VIS',
 'label': 'methods:vis',
 'components': [['four_module_network.tdas', 'PredictiveVisHpc'],
                ['four_module_network.tdas', 'future_visual_targets'],
                ['four_module_network.tdas', 'update_representation']],
 'actions': {'train': {'module': 'four_module_network._support.train_snapshot_batch', 'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
