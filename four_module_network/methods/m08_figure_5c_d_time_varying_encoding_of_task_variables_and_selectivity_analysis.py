"""Methods: Figure 5c,d: Time-varying encoding of task variables and selectivity analysis.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'methods',
 'figure': '5c_d',
 'title': 'Time-varying encoding of task variables and selectivity analysis',
 'label': 'methods:encoding',
 'components': [['four_module_network._support._encoding', 'run']],
 'actions': {'fit': {'module': 'four_module_network._support.figure5m_n_multiseed', 'args': []}},
 'note': 'The cohort runner shares evaluation data and computes encoding and population-decoding '
         'summaries together.'}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
