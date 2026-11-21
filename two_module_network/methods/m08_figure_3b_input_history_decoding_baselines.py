"""Methods: Figure 3b: Input-history decoding baselines.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'methods',
 'figure': '3b',
 'title': 'Input-history decoding baselines',
 'label': 'methods:history-decoding',
 'components': [['two_module_network._support._analysis', 'decoding'],
                ['two_module_network._support.factorial.figure3_population', 'draw_history']],
 'actions': {'fit': {'module': 'two_module_network._support.factorial.figure3_longer',
                     'args': ['--stage', 'decoding']}},
 'note': 'Uses the published 21-step sensory/EC baseline, not the separate historical full-history '
         'experiment.'}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
