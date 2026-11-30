"""Methods: Figure 4b: Basal ganglia module BG.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'methods',
 'figure': '4b',
 'title': 'Basal ganglia module BG',
 'label': 'methods:bg',
 'components': [['four_module_network.dc2', 'BasalGanglia'],
                ['four_module_network.dc2', 'bg_discounted_targets'],
                ['four_module_network.dc2', 'bg_event_targets'],
                ['four_module_network.dc2', 'update_bg']],
 'actions': {'train': {'module': 'four_module_network._support.train_snapshot_batch', 'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
