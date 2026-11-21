"""Explicit adapters for current spatial tuning and intervention FDR outputs."""
import argparse
from pathlib import Path
from four_module_network._paths import ROOT, ARTIFACTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    spatial = sub.add_parser('spatial')
    spatial.add_argument('--source',type=Path,default=ROOT/'artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600/seed_18/update_1600')
    spatial.add_argument('--out',type=Path,default=ARTIFACTS/'manuscript_analysis/spatial_seed18')
    sub.add_parser('fdr',help='Recompute the 196-test BH family and before/after plot from saved scores')
    args=parser.parse_args()
    if args.action=='spatial':
        from four_module_network._support.figure5a_d import main as spatial_fit
        return spatial_fit(args.source,args.out)
    import runpy
    runpy.run_module('four_module_network._support.channel_population_autonomous_plot',run_name='__main__')


if __name__=='__main__':
    main()
