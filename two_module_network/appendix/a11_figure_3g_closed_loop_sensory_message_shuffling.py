"""Appendix: Figure 3g: Closed-loop sensory-message shuffling.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'appendix',
 'figure': '3g',
 'title': 'Closed-loop sensory-message shuffling',
 'label': 'app:tracking-message-shuffling',
 'components': [['two_module_network._support.factorial.no_probe_message_shuffle', 'replay'],
                ['two_module_network._support.factorial.no_probe_message_shuffle', 'evaluate']],
 'actions': {'evaluate': {'module': 'two_module_network._support.factorial.figure3_longer',
                          'args': ['--stage', 'interventions']}},
 'note': 'Runs the same trained-cohort intervention pipeline as Methods Figure 3c–g, including '
         'shuffling.'}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
