"""Methods: Figure 5e,f: Population decoding of navigation variables and reward outcome.

Run with --help for actions, or source to inspect the shared implementation.
"""
from four_module_network._support.section_cli import main as run_section

SECTION = {'package': 'four_module_network',
 'kind': 'methods',
 'figure': '5e_f',
 'title': 'Population decoding of navigation variables and reward outcome',
 'label': 'methods:navigation-population-decoding',
 'components': [['four_module_network._support._decoding', 'fit'],
                ['four_module_network._support._decoding', 'run'],
                ['four_module_network._support._reward', 'decode'],
                ['four_module_network._support.figure5m_n_multiseed', 'reward_panel']],
 'actions': {'fit': {'module': 'four_module_network._support.figure5m_n_multiseed', 'args': []}},
 'note': 'The cohort runner shares evaluation data and computes encoding and population-decoding '
         'summaries together.'}


def main(argv=None):
    return run_section(SECTION, argv)

if __name__ == "__main__":
    main()
