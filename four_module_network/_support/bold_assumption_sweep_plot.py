"""Summarize fixed-subset robustness without small-subset significance claims."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from four_module_network._support.bold_assumption_sweep import OUT
from four_module_network._support.bold_assumption_sweep import SEEDS
from four_module_network._support.bold_assumption_sweep import DTS
from four_module_network._support.bold_assumption_sweep import NOISE

REGIONS=['VIS','HPC','BG','MOTOR']
SIGNALS=['event_outcome','physical_magnitude','reward_proximity']
LABELS=['Reward outcome','Velocity change','Reward proximity']


def main():
    d=pd.read_csv(OUT/'scores.csv')
    assert len(d)==len(SEEDS)*12*32
    keys=['dt','noise_sd','proxy','signal','region']
    summary=d.groupby(keys,as_index=False)[['observed','null_mean','excess']].mean()
    summary.to_csv(OUT/'summary.csv',index=False)
    contrasts=[]
    for (seed,dt,sd,proxy,signal),g in d.groupby(['seed','dt','noise_sd','proxy','signal']):
        g=g.set_index('region')
        contrasts.append(dict(seed=seed,dt=dt,noise_sd=sd,proxy=proxy,signal=signal,
            bg_minus_motor=100*(g.loc['BG','observed']-g.loc['MOTOR','observed']),
            bg_minus_motor_excess=100*(g.loc['BG','excess']-g.loc['MOTOR','excess'])))
    c=pd.DataFrame(contrasts);c.to_csv(OUT/'paired_contrasts.csv',index=False)
    c.groupby(['dt','noise_sd','proxy','signal'],as_index=False)[['bg_minus_motor','bg_minus_motor_excess']].mean().to_csv(OUT/'contrast_summary.csv',index=False)
    ranges=summary.groupby(['proxy','signal','region'])[['observed','excess']].agg(['min','max']) *100
    ranges.to_csv(OUT/'effect_ranges_pp.csv')
    ranks=[]
    for key,g in summary.groupby(['dt','noise_sd','proxy','signal']):
        ranks.append(dict(zip(['dt','noise_sd','proxy','signal'],key),
                          observed_order=' > '.join(g.sort_values('observed',ascending=False).region),
                          excess_order=' > '.join(g.sort_values('excess',ascending=False).region)))
    pd.DataFrame(ranks).to_csv(OUT/'module_rankings.csv',index=False)
    for metric in ['observed','excess']:
        fig,axes=plt.subplots(3,2,figsize=(10,11.5),layout='constrained')
        for i,proxy in enumerate(['activity','updating']):
            for j,signal in enumerate(SIGNALS):
                ax=axes[j,i]
                a=summary[(summary.proxy==proxy)&(summary.signal==signal)].pivot(index=['dt','noise_sd'],columns='region',values=metric).reindex(pd.MultiIndex.from_product([DTS,NOISE])).loc[:,REGIONS]*100
                v=a.to_numpy();lim=max(abs(v).max(),1e-6)
                im=ax.imshow(v,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
                for row in range(12):
                    for col in range(4):
                        ax.text(col,row,f'{v[row,col]:.3f}',ha='center',va='center',fontsize=10.5,
                                color='white' if abs(v[row,col])>.6*lim else 'black')
                ax.set_xticks(range(4),REGIONS)
                ax.set_yticks(range(12),[f'{dt:g} / {sd:g}' for dt in DTS for sd in NOISE])
                ax.set_ylabel('Seconds/step / noise SD')
                ax.set_title(('Activity magnitude' if i==0 else 'Hidden-state updating')+'\n'+LABELS[j])
                for line in [3.5,7.5]:ax.axhline(line,color='black',lw=1)
                ax.axhspan(5.5,6.5,facecolor='none',edgecolor='#111',lw=1.7)
                fig.colorbar(im,ax=ax,shrink=.65,label='Percentage points')
        fig.suptitle(('Observed predictive gain' if metric=='observed' else 'Predictive gain minus conditional-null mean')+
                     '\nFive fixed networks; outlined row = primary assumptions',fontsize=14)
        fig.savefig(OUT/f'{metric}_sweep.pdf')
        fig.savefig(OUT/f'{metric}_sweep.png',dpi=180)
        plt.close(fig)
    old=pd.read_csv(OUT.parent/'bold_session_permutation_30seeds/seed_scores.csv')
    baseline=d[(d.dt==.25)&(d.noise_sd==.5)].merge(old,on=['seed','proxy','region','signal'],suffixes=('_sweep','_original'))
    assert len(baseline)==160
    for col in ['observed','null_mean']:
        np.testing.assert_allclose(baseline[col+'_sweep'],baseline[col+'_original'],atol=1e-10)
    (OUT/'verification.json').write_text(json.dumps(dict(seeds=SEEDS,settings=12,permutations_per_variable=200,
        baseline_matches_original=True,group_significance_tests=False),indent=2))
    print('Baseline observed gains and null means reproduce the original five networks.')

if __name__=='__main__':main()
