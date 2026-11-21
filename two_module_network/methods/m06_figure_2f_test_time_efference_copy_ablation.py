"""Methods: Figure 2f: Test-time efference copy ablation.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'methods',
 'figure': '2f',
 'title': 'Test-time efference copy ablation',
 'label': 'methods:tracking-ablation',
 'components': [['two_module_network._support._evaluation', 'replay']],
 'actions': {'evaluate': {'module': 'two_module_network._support.factorial.acute_ec_longer',
                          'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
