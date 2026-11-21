"""Appendix: Figure 4b: Hippocampal architecture and learning.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'appendix',
 'figure': '4b',
 'title': 'Hippocampal architecture and learning',
 'label': 'app:navigation-hpc-diagram',
 'components': [['four_module_network.tdas', 'PredictiveVisHpc']],
 'actions': {'train': {'module': 'four_module_network._support.train_snapshot_batch', 'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
