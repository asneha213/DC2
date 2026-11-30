"""Assemble the pre-training HPC lesion appendix from verified saved results."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from four_module_network.appendix.figure_4_5_pretraining_hpc_lesion import OUT, SOURCE, SEEDS
from four_module_network._paths import ROOT

REGIONS = ['VIS', 'HPC', 'BG', 'MOTOR']
COLORS = ['#377eb8', '#8555a5', '#38976d', '#d77f28']
INTACT = ROOT / 'artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600'
SPATIAL = ROOT / 'artifacts/four_module_network/hpc_lesioned_delay1_sensory3_updates1600_10seeds/spatial_seed18'
CONTINUOUS = ['Position', 'Wheel velocity', 'Wheel distance', 'Reward proximity', 'Landmark A', 'Landmark B']
ENCODING = CONTINUOUS + ['Post-crossing', 'Reward outcome']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plot():
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    rng = np.random.default_rng(51308)
    draws = rng.integers(10, size=(10000, 10))
    rows, provenance = [], []
    for seed in SEEDS:
        folder = OUT / f'seed_{seed}'
        assert (folder / 'lesion_checks.json').exists()
        with np.load(folder / 'evaluation/evaluation.npz') as ev:
            assert ev['HPC'].shape[0] == 300 and np.count_nonzero(ev['HPC']) == 0
        names = json.loads((folder / 'encoding/methods.json').read_text())['features']
        assert names == ENCODING
        with np.load(folder / 'encoding/model_results.npz') as z:
            for region in REGIONS:
                selected = (z['regions'] == region) & z['keep']
                vals = np.median(z['magnitude'][selected], axis=0) if selected.any() else np.full(8, np.nan)
                if region == 'HPC':
                    assert not selected.any()
                    assert np.max(np.abs(z['magnitude'][z['regions'] == region])) < 1e-12
                rows.extend(dict(seed=seed, panel='encoding', region=region, variable=n,
                                 score=float(v), selected_units=int(selected.sum())) for n,v in zip(names,vals))
        for r in pd.read_csv(folder / 'decoding/summary.csv').itertuples():
            if r.variable in CONTINUOUS:
                rows.append(dict(seed=seed,panel='decoding',region=r.region,variable=r.variable,score=r.skill))
        for r in pd.read_csv(folder / 'reward/summary.csv').itertuples():
            rows.append(dict(seed=seed,panel='reward',region=r.region,variable='Reward outcome',score=r.score))
        for root, condition in [(INTACT,'intact'),(SOURCE,'lesioned')]:
            checkpoint = root / f'seed_{seed}/update_1600/checkpoint.pt'
            provenance.append(dict(condition=condition,seed=seed,path=str(checkpoint.relative_to(ROOT)),sha256=digest(checkpoint)))
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'seed_scores.csv',index=False)
    summaries=[]
    for (panel,region,variable),group in scores.groupby(['panel','region','variable'],sort=False):
        a=group.set_index('seed').reindex(SEEDS).score.to_numpy();n=int(np.isfinite(a).sum())
        if not n:mean=lo=hi=np.nan
        else:
            assert n==10
            mean=float(a.mean());lo,hi=np.quantile(a[draws].mean(1),[.025,.975])
        summaries.append(dict(panel=panel,region=region,variable=variable,mean=mean,ci_low=lo,ci_high=hi,n_seeds=n))
    summary=pd.DataFrame(summaries);summary.to_csv(OUT/'summary.csv',index=False)
    fig=plt.figure(figsize=(10,7.3))
    grid=fig.add_gridspec(2,1,height_ratios=[1,1.05],left=.06,right=.97,top=.94,bottom=.12,hspace=.85)
    top=grid[0].subgridspec(1,3,width_ratios=[3,4,2],wspace=.45)
    ax=fig.add_subplot(top[0]);curve_rows=[]
    for root,label,color in [(INTACT,'Intact','#333333'),(SOURCE,'HPC lesion','#8555a5')]:
        curves=[]
        for seed in SEEDS:
            h=pd.read_csv(root/f'seed_{seed}/update_1600/bg_motor_training.csv')
            assert len(h)==1600
            y=h.mean_episode_return.rolling(15,center=True,min_periods=1).mean().to_numpy()
            curves.append(y)
            curve_rows.extend(dict(seed=seed,condition=label,update=int(t),return_smoothed=float(v)) for t,v in zip(h['update'],y))
        curves=np.stack(curves)
        counts=np.stack([(draws==j).sum(1) for j in range(10)],1)/10
        boot=counts@curves;lo,hi=np.quantile(boot,[.025,.975],axis=0)
        ax.fill_between(h['update'],lo,hi,color=color,alpha=.17,lw=0)
        ax.plot(h['update'],curves.mean(0),label=label,color=color,lw=1.7)
    pd.DataFrame(curve_rows).to_csv(OUT/'training_returns.csv',index=False)
    ax.set(title='a   Training return',xlabel='Training update',ylabel='Return / session',xlim=(1,1600))
    ax.set_title(ax.get_title(),loc='left',weight='bold');ax.set_title('')
    ax.legend(frameon=False,fontsize=9,loc='lower right')
    ax.set_xticks([0,800,1600])
    axes=grid[1].subgridspec(1,4,wspace=.28)
    spatial_meta=json.loads((SPATIAL/'figure5abcd_hpc_module_only_methods.json').read_text())
    assert spatial_meta['checkpoint_sha256']==digest(SOURCE/'seed_18/update_1600/checkpoint.pt')
    data=np.load(SPATIAL/'figure5abcd_hpc_module_only_plot_data.npz')
    maps=[]
    for j,(region,color) in enumerate(zip(REGIONS,COLORS)):
        a=fig.add_subplot(axes[0,j]);maps.append(a)
        if region=='HPC':
            a.set_facecolor('#fafafa');a.set_xlim(0,100);a.set_ylim(0,72)
            a.text(.5,.5,'All 72 units\nsilent',ha='center',va='center',transform=a.transAxes,color=color,fontsize=11)
            n=72
        else:
            matrix=data[region+'_display_percent'];n=len(matrix)
            im=a.imshow(matrix,origin='lower',aspect='auto',extent=(0,100,0,n),cmap='Greys',vmin=70,vmax=100,interpolation='nearest')
        a.set_title(f'{region} ({n})',color=color,fontsize=10,weight='bold')
        a.set_xticks([0,50,100]);a.set_xlabel('Position (cm)');a.set_yticks([1,n])
        if j==0:a.set_ylabel('Ordered units')
        for x,label in [(10,'A'),(30,'B'),(50,'A'),(70,'B'),(90,'A')]:
            a.text(x,-.32,label,ha='center',va='top',transform=a.get_xaxis_transform(),fontsize=8,color='#4382bd' if label=='A' else '#b65f81')
    pos=maps[0].get_position();fig.text(.06,pos.y1+.065,'b   Spatial tuning after training with HPC silenced',weight='bold',fontsize=11)
    cb=fig.colorbar(im,ax=maps,location='right',fraction=.018,pad=.015,ticks=[70,100]);cb.ax.tick_params(labelsize=8);cb.set_label('Normalized activity (%)',fontsize=8)
    decax=fig.add_subplot(top[1]);aucax=fig.add_subplot(top[2]);markers=['o','s','^','D']
    for j,(r,c,mk) in enumerate(zip(REGIONS,COLORS,markers)):
        q=summary[(summary.panel=='decoding')&(summary.region==r)].set_index('variable').loc[CONTINUOUS]
        decax.errorbar(np.arange(6)+(j-1.5)*.045,q['mean'],yerr=[q['mean']-q.ci_low,q.ci_high-q['mean']],color=c,fmt=mk+'--',markersize=3.8,lw=.9,capsize=2,label=r)
        q=summary[(summary.panel=='reward')&(summary.region==r)].iloc[0]
        vals=scores[(scores.panel=='reward')&(scores.region==r)].score.to_numpy()
        aucax.scatter(j+np.linspace(-.11,.11,10),vals,s=8,color=c,alpha=.35)
        aucax.errorbar(j,q['mean'],yerr=[[q['mean']-q.ci_low],[q.ci_high-q['mean']]],color=c,fmt=mk,capsize=3,markersize=5)
    decax.set_title('d   Population decoding',loc='left',weight='bold')
    decax.set_ylabel('Held-out decoding skill');decax.axhline(0,color='gray',ls=':',lw=.7)
    decax.set_xticks(range(6),['Position','Wheel\nvelocity','Wheel\ndistance','Reward\nproximity','Landmark A','Landmark B'],rotation=60,ha='right',fontsize=8.5)
    decax.legend(frameon=False,ncol=2,fontsize=8,loc='upper right',columnspacing=.7,handlelength=1.5);decax.set_ylim(-.06,1.45)
    aucax.set_title('e   Reward outcome',loc='left',weight='bold');aucax.set_ylabel('ROC AUC')
    aucax.axhline(.5,color='gray',ls='--',lw=.8);aucax.set_xticks(range(4),REGIONS,rotation=45,ha='right');aucax.set_ylim(.44,1.05)
    output=ROOT/'paper/brain-wide representations/figures';output.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png']:
        fig.savefig(OUT/f'appendix_pretraining_hpc_lesion.{ext}',dpi=210,bbox_inches='tight',pad_inches=.12)
    (output/'appendix_pretraining_hpc_lesion.pdf').write_bytes((OUT/'appendix_pretraining_hpc_lesion.pdf').read_bytes())
    plt.close(fig)
    (OUT/'manifest.json').write_text(json.dumps({'checkpoints':provenance,'spatial_plot_data_sha256':digest(SPATIAL/'figure5abcd_hpc_module_only_plot_data.npz'),'seeds':SEEDS,'bootstrap_resamples':10000,'curve_smoothing':15,'spatial_example_seed':18,'silent_hpc_encoding':'No units selected; undefined median is not plotted as zero.'},indent=2))
    print('Saved',OUT/'appendix_pretraining_hpc_lesion.pdf',flush=True)
