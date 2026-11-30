"""Pre-training HPC lesion: return, spatial tuning, and Figure 5d–f readouts.

Run `fit --workers 2` once, then `plot`. No network retraining is performed.
"""
import argparse
import concurrent.futures
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from four_module_network._paths import ROOT

OUT = ROOT / 'artifacts/four_module_network/pretraining_hpc_lesion_appendix'
SOURCE = ROOT / 'artifacts/hpc_lesioned_delay1_sensory3_bg_unmasked_updates1600'
SEEDS = list(range(18, 28))


def fit_seed(seed):
    from four_module_network._support.figure5m_n_multiseed import run_seed
    folder = OUT / f'seed_{seed}'
    run_seed(SOURCE / f'seed_{seed}/update_1600', folder, 1, allow_hpc_lesion=True)
    # A silent population has constant balanced-class probabilities. Numerical
    # roundoff must not turn tied predictions into artificial AUC differences.
    with np.load(folder / 'reward/predictions.npz') as z:
        assert np.max(np.abs(z['HPC'] - .5)) < 1e-12
        score = roc_auc_score(z['targets'], np.round(z['HPC'], 12))
    path = folder / 'reward/summary.csv'
    df = pd.read_csv(path)
    if 'raw_score' not in df:
        df['raw_score'] = df.score
    df.loc[df.region == 'HPC', 'score'] = score
    df.to_csv(path, index=False)
    (folder / 'lesion_checks.json').write_text(json.dumps({
        'seed': seed, 'silent_hpc_balanced_probability': .5,
        'auc_tie_rounding_decimals': 12, 'hpc_auc': score,
    }, indent=2))
    return seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['fit', 'plot'])
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == 'fit':
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for seed in pool.map(fit_seed, SEEDS):
                print(f'Completed seed {seed}', flush=True)
    else:
        from four_module_network._support.pretraining_hpc_lesion_plot import plot
        plot()


if __name__ == '__main__':
    main()
