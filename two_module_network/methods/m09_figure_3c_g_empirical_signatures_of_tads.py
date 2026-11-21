"""Methods: Figure 3c,g: Empirical signatures of TADS.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'methods',
 'figure': '3c_g',
 'title': 'Empirical signatures of TADS',
 'label': 'methods:empirical-signatures',
 'components': [['two_module_network._support._probes', 'recompute'],
                ['two_module_network._support.factorial.no_probe_message_shuffle', 'evaluate']],
 'actions': {'evaluate': {'module': 'two_module_network._support.factorial.figure3_longer',
                          'args': ['--stage', 'interventions']}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
