"""Rebuild appendix graphics from saved results; no fitting or statistical changes.

Run from the repository root: python -m scripts.plot_readable_appendix
Designed for 86--90% manuscript text width with readable vector text.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from four_module_network._support.bold_roi_analysis import collect
from four_module_network._support.bold_roi_analysis import cm_interval
from four_module_network._support.bold_roi_analysis import COMPS
from four_module_network._support.bold_roi_analysis import TITLES
from four_module_network._support.bold_roi_analysis import PROXIES
from four_module_network._support.bold_roi_analysis import REGIONS
from four_module_network._support.bold_roi_analysis import COLORS

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts'
OUT = ROOT / 'paper/brain-wide representations/figures'
plt.rcParams.update({'font.size':9, 'axes.titlesize':9, 'axes.labelsize':9,
 'xtick.labelsize':8, 'ytick.labelsize':8, 'pdf.fonttype':42, 'axes.spines.top':False,
 'axes.spines.right':False, 'savefig.facecolor':'white'})

def save(fig, name):
    fig.savefig(OUT / (name+'.pdf'))
    plt.close(fig)

def curves():
    d=pd.read_csv(ART/'two_module_factorial_long_2200/evaluation_10_seeds/learning_curves.csv')
    conditions=['prediction_ec','prediction_no_ec','reconstruction_ec','reconstruction_no_ec','raw']
    titles=['Prediction\nwith EC','Prediction\nwithout EC','Reconstruction\nwith EC','Reconstruction\nwithout EC','Raw delayed\ncommunication']
    fig,axes=plt.subplots(2,5,figsize=(8,3.4),layout='constrained',sharex=True)
    for j,(c,title) in enumerate(zip(conditions,titles)):
        q=d[d.regime==c]
        assert q.seed.nunique()==10
        for i,metric in enumerate(['true_mae','local_loss']):
            ax=axes[i,j]
            for seed,g in q.groupby('seed'):
                ax.plot(g['update'],g[metric],lw=.55,alpha=.55,color=plt.get_cmap('tab10')(seed-1))
            mean=q.groupby('update')[metric].mean()
            if mean.notna().any():ax.plot(mean.index,mean,color='black',lw=1.4)
            else:ax.text(.5,.5,'No sensory\nmodule',ha='center',va='center',transform=ax.transAxes)
            ax.axvline(550,color='gray',ls='--',lw=.8)
            ax.set_xticks([0,1000,2000],['0','1k','2k'])
            if i==0:ax.set_title(title)
            if j==0:ax.set_ylabel('Validation MAE' if i==0 else 'Sensory loss')
    fig.supxlabel('Training update',fontsize=10)
    save(fig,'figure2_learning_curves')

def navigation():
    d=pd.read_csv(ART/'four_module_controls/plots/seed_18/evaluation_metrics.csv')
    fig,axes=plt.subplots(1,3,figsize=(7.4,2.6),layout='constrained')
    for ax,key,title,ylabel in zip(axes,['environment_return','completion_percent','crossing_command'],
       ['Environment return','Reached endpoint','Reward-crossing speed'],['Return / session','Sessions (%)','Delayed speed command']):
        bars=ax.bar(range(5),d[key],color=['#387eb8','#6baed6','#e1812c','#f0ad69','#777777'])
        ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
        ax.set(title=title,ylabel=ylabel,xticks=range(5),xticklabels=['Pred\n+EC','Pred\nno EC','Recon\n+EC','Recon\nno EC','Raw'])
        ax.set_ylim(0,110 if key=='completion_percent' else d[key].max()*1.23)
    save(fig,'appendix_navigation_controls')

def roi():
    folder=ART/'four_module_network/bold_roi_refinement_30seeds'
    omni=pd.read_csv(folder/'omnibus.csv'); pairs=pd.read_csv(folder/'contrasts.csv'); data=collect()
    shown=[c for c in COMPS if c!='physical_velocity']
    fig,axes=plt.subplots(2,5,figsize=(8.2,4.3),layout='constrained')
    for i,proxy in enumerate(PROXIES):
        for j,c in enumerate(shown):
            ax=axes[i,j]; x=data[(data.proxy==proxy)&(data.comparison==c)].pivot(index='seed',columns='region',values='value').loc[:,REGIONS].to_numpy()
            mean,half=cm_interval(x)
            ax.plot(range(4),x.T,color='gray',alpha=.25,lw=.5)
            ax.scatter(np.tile(np.arange(4),len(x)),x.ravel(),c='gray',s=3,alpha=.3)
            ax.errorbar(range(4),mean,yerr=half,color='black',lw=1,capsize=2,fmt='none',zorder=4)
            ax.scatter(range(4),mean,c=COLORS,s=17,zorder=5);ax.axhline(0,color='gray',lw=.5)
            low=min(0,x.min(),(mean-half).min());high=max(0,x.max(),(mean+half).max());span=max(high-low,1e-5)
            sub=pairs[(pairs.proxy==proxy)&(pairs.comparison==c)&pairs.gated_pairwise_significant]
            for k,(_,r) in enumerate(sub.iterrows()):
                a,b=list(REGIONS).index(r.a),list(REGIONS).index(r.b);y=high+span*(.1+.15*k)
                ax.plot([a,a,b,b],[y-span*.02,y,y,y-span*.02],color='black',lw=.6)
                ax.text((a+b)/2,y,'*',ha='center',va='bottom',fontsize=9)
            ax.set_ylim(low-span*.1,high+span*(.32+.15*len(sub)))
            ax.set_xticks(range(4),REGIONS,rotation=60,ha='right')
            p=omni[(omni.proxy==proxy)&(omni.comparison==c)].iloc[0].p_holm12
            title=TITLES[COMPS.index(c)].replace(' ','\n',1)
            ax.set_title(title+f'\nadj. p={p:.2g}',fontsize=9)
            if j in [0,3]:ax.set_ylabel(('Magnitude' if i==0 else 'Updating')+'\n'+('ΔR² (pp)' if j==0 else 'Response (SD)'))
            ax.tick_params(axis='y',pad=1)
    save(fig,'appendix_bold_roi_paired')
    for proxy in PROXIES:
        fig,axes=plt.subplots(2,3,figsize=(7.6,4.7),layout='constrained')
        for ax,c in zip(axes.ravel(),COMPS):
            sub=pairs[(pairs.proxy==proxy)&(pairs.comparison==c)&(pairs.kind=='pairwise')]
            values=np.full((4,4),np.nan);labels=np.full((4,4),'',dtype=object)
            for _,r in sub.iterrows():
                a,b=list(REGIONS).index(r.a),list(REGIONS).index(r.b)
                values[b,a]=-r['mean'];labels[b,a]=f"{-r['mean']:.2g}".replace("e-0", "e-")
                values[a,b]=r.dz;labels[a,b]=f'{r.dz:.2f}'+('*' if r.p_holm72<.05 else '')
            rgba=np.ones((4,4,4))
            for mask in [np.tril(np.ones((4,4),bool),-1),np.triu(np.ones((4,4),bool),1)]:
                bound=max(np.max(abs(values[mask])),1e-12);rgba[mask]=plt.cm.RdBu_r(.15+.7*(values[mask]/bound+1)/2)
            ax.imshow(rgba)
            for a in range(4):
                for b in range(4):
                    if a!=b:ax.text(b,a,labels[a,b],ha='center',va='center',fontsize=8.5)
            ax.set(xticks=range(4),xticklabels=REGIONS,yticks=range(4),yticklabels=REGIONS,title=TITLES[COMPS.index(c)])
            ax.tick_params(length=0)
        save(fig,'appendix_bold_pairwise_'+proxy)

def sensitivity():
    d=pd.read_csv(ART/'four_module_network/bold_assumption_sweep/scores.csv')
    summary=d.groupby(['dt','noise_sd','proxy','signal','region'])[['observed','excess']].mean().reset_index()
    signals=['event_outcome','physical_magnitude','reward_proximity']
    for metric in ['observed','excess']:
        fig,axes=plt.subplots(3,2,figsize=(7.5,8.0),layout='constrained')
        for i,proxy in enumerate(PROXIES):
            for j,c in enumerate(signals):
                ax=axes[j,i]
                v=summary[(summary.proxy==proxy)&(summary.signal==c)].pivot(index=['dt','noise_sd'],columns='region',values=metric).loc[:,REGIONS].to_numpy()*100
                lim=max(abs(v).max(),1e-6);im=ax.imshow(v,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
                for row in range(12):
                    for col in range(4):ax.text(col,row,f'{v[row,col]:.3f}',ha='center',va='center',fontsize=9,color='white' if abs(v[row,col])>.6*lim else 'black')
                ax.set_xticks(range(4),REGIONS)
                ax.set_yticks(range(12),[f'{dt:g} / {sd:g}' for dt in [.1,.25,.5] for sd in [0,.25,.5,1]])
                if i==0:ax.set_ylabel('Seconds/step / noise SD')
                ax.set_title(('Magnitude' if i==0 else 'Updating')+' · '+TITLES[COMPS.index(c)])
                for line in [3.5,7.5]:ax.axhline(line,color='black',lw=.8)
                ax.axhspan(5.5,6.5,facecolor='none',edgecolor='black',lw=1.4)
                fig.colorbar(im,ax=ax,shrink=.7,label='pp',fraction=.05,pad=.025)
        save(fig,'appendix_bold_assumption_'+metric)

if __name__=='__main__':
    curves();navigation();roi();sensitivity()
