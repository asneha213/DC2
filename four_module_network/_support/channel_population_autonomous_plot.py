"""Paired effects of separately refitted Figure 5 population decoders."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/four_module_network/channel_population_autonomous_10seeds'
s=pd.read_csv(OUT/'paired_summary.csv');raw=pd.read_csv(OUT/'seed_scores.csv')
assert set(s.n)=={10} and len(s)==196
paths=['VIS_to_HPC','VIS_to_BG','VIS_to_MOTOR','HPC_to_VIS','HPC_to_BG','HPC_to_MOTOR','BG_to_MOTOR']
regions=['VIS','HPC','BG','MOTOR'];colors=['#2278b5','#7c3aed','#16803d','#d97706']
variables=['Position','Wheel velocity','Wheel distance','Reward proximity','Landmark A','Landmark B','Reward outcome']
from scipy.stats import false_discovery_control
assert np.isfinite(s.p).all()
s['p_fdr_bh']=false_discovery_control(s.p.to_numpy(),method='bh')
# Independently verify the BH step-up calculation across the full family.
order=np.argsort(s.p.to_numpy());ranked=s.p.to_numpy()[order]
expected=np.minimum(1,np.minimum.accumulate((ranked*196/np.arange(1,197))[::-1])[::-1])
np.testing.assert_allclose(s.p_fdr_bh.to_numpy()[order],expected)
s.to_csv(OUT/'paired_summary_fdr_bh.csv',index=False)
handles=[Line2D([0],[0],marker='o',color=c,label=r,lw=1) for r,c in zip(regions,colors)]
# Companion shows absolute performance; color is held constant across conditions.
fig,axes=plt.subplots(2,4,figsize=(18,10));fig.subplots_adjust(left=.09,right=.985,bottom=.14,top=.84,wspace=.67,hspace=.42)
for ax,path in zip(axes.flat,paths):
    for k,(r,color) in enumerate(zip(regions,colors)):
        d=s[(s.path==path)&(s.region==r)].set_index('variable').loc[variables]
        ys=np.arange(7)+(k-1.5)*.19
        for yy,a,b in zip(ys,d.intact,d.disrupted):ax.plot([a,b],[yy,yy],color=color,lw=1)
        ax.scatter(d.intact,ys,marker='o',facecolors='white',edgecolors=color,s=18,zorder=3)
        ax.scatter(d.disrupted,ys,marker='o',color=color,s=12,zorder=4)
        for yy,row in zip(ys,d.itertuples()):
            if row.p_fdr_bh<.05:
                ax.annotate('*',(row.disrupted,yy),xytext=(-5,0),textcoords='offset points',ha='right',va='center',color=color,fontsize=10,weight='bold',zorder=5)
    ax.set(xlim=(min(-.05,s.disrupted.min()-.05),1.05),ylim=(6.6,-.6))
    ax.set_yticks(range(7),variables,fontsize=8.5);ax.tick_params(axis='x',labelsize=8)
    ax.axhline(5.5,color='.6',lw=.6);ax.set_title('Silence '+path.replace('_to_',' → '),weight='bold',fontsize=11)
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    ax.set_xlabel('Held-out decoding score',fontsize=9)
key=axes.flat[7];key.axis('off');key.legend(handles=handles,loc='upper left',frameon=False,title='Decoded population',fontsize=11)
key.text(0,.55,'Open circle: intact\nFilled circle: silenced\nLine joins condition means.\n\n* Significant paired change\nBH FDR-adjusted p < 0.05\nacross all 196 comparisons.\n\nMeans across ten seeds.',fontsize=11,va='top',linespacing=1.5)
fig.suptitle('Population decoding before and after autonomous channel silencing',fontsize=18,y=.97)
fig.text(.5,.91,'Separate decoder fits in each condition | autonomous behavior in each condition; session-held-out evaluation',ha='center',fontsize=12)
fig.text(.09,.04,'Continuous variables: skill beyond a time-only baseline (zero = baseline). Reward outcome: ROC AUC (0.5 = chance).\nStars compare silenced vs intact within each module (paired tests across ten seeds), not differences between modules. Networks remain frozen.',fontsize=10)
for ext in ['png','pdf']:fig.savefig(OUT/f'autonomous_decoding_before_after_fdr.{ext}',dpi=200)
plt.close(fig)

print("FDR significant:",int((s.p_fdr_bh<.05).sum()),"of",len(s))
print(s[(s.path=="HPC_to_BG") & (s.p_fdr_bh<.05)][["region","variable","p_fdr_bh"]].to_string(index=False))
