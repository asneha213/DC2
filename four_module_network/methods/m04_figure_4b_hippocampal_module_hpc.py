"""Methods: Figure 4b: Hippocampal module HPC.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'methods',
 'figure': '4b',
 'title': 'Hippocampal module HPC',
 'label': 'methods:hpc',
 'components': [['four_module_network.tdas', 'PredictiveVisHpc'],
                ['four_module_network.tdas', 'sensory_successor_targets'],
                ['four_module_network.tdas', 'hpc_local_loss']],
 'actions': {'train': {'module': 'four_module_network._support.train_snapshot_batch', 'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
