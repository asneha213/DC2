"""Appendix: Figure 2: Validation checkpoint selection and reuse.

Run with --help for actions, or source to inspect the shared implementation.
"""
from two_module_network._support.section_cli import main as run_section

SECTION = {'package': 'two_module_network',
 'kind': 'appendix',
 'figure': '2',
 'title': 'Validation checkpoint selection and reuse',
 'label': 'app:tracking-validation',
 'components': [['two_module_network._support.factorial.run_longer', 'train_one'],
                ['two_module_network._support._evaluation', 'restore']],
 'actions': {'train': {'module': 'two_module_network._support.factorial.run_longer', 'args': []}},
 'note': ''}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
