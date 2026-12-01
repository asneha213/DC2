"""Page-width Figure 6: autonomous refitted decoding (a), retained BOLD (b,c)."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pymupdf
import argparse
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-root',type=Path,default=ROOT/'artifacts/four_module_network')
parser.add_argument('--out',type=Path,default=ROOT/'paper/brain-wide representations/figures')
args=parser.parse_args();ART=args.data_root;FIG=args.out;FIG.mkdir(parents=True,exist_ok=True)
SRC=ART/'channel_population_autonomous_10seeds/paired_summary_fdr_bh.csv'
s=pd.read_csv(SRC);assert len(s)==196
paths=['VIS_to_HPC','VIS_to_BG','VIS_to_MOTOR','HPC_to_VIS','HPC_to_BG','HPC_to_MOTOR','BG_to_MOTOR']
regions=['VIS','HPC','BG','MOTOR'];colors=['#2278b5','#7c3aed','#16803d','#d97706']
variables=['Position','Wheel velocity','Wheel distance','Reward proximity','Landmark A','Landmark B','Reward outcome']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':6,'axes.titlesize':6.5,'axes.labelsize':6,'xtick.labelsize':5.5,'ytick.labelsize':6,'pdf.fonttype':42})
fig,axes=plt.subplots(2,4,figsize=(6.5,4.1))
fig.subplots_adjust(left=.15,right=.99,bottom=.12,top=.85,wspace=.23,hspace=.48)
for n,(ax,path) in enumerate(zip(axes.flat,paths)):
    for k,(r,color) in enumerate(zip(regions,colors)):
        d=s[(s.path==path)&(s.region==r)].set_index('variable').loc[variables]
        ys=np.arange(7)+(k-1.5)*.19
        for yy,a,b in zip(ys,d.intact,d.disrupted):ax.plot([a,b],[yy,yy],color=color,lw=.55)
        ax.scatter(d.intact,ys,facecolors='white',edgecolors=color,s=6,linewidths=.55,zorder=3)
        ax.scatter(d.disrupted,ys,color=color,s=5,zorder=4)
        for yy,row in zip(ys,d.itertuples()):
            if row.p_fdr_bh<.05:ax.annotate('*',(row.disrupted,yy),xytext=(-2.5,0),textcoords='offset points',ha='right',va='center',fontsize=6,color=color,zorder=5)
    ax.set(xlim=(-.06,1.06),ylim=(6.6,-.6),xticks=[0,.5,1])
    ax.set_yticks(range(7),variables if n%4==0 else ['']*7)
    ax.tick_params(length=1.5,pad=1)
    ax.axhline(5.5,color='.6',lw=.45)
    ax.set_title(path.replace('_to_',' → '),weight='bold',pad=5)
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
key=axes.flat[7];key.axis('off')
handles=[Line2D([0],[0],marker='o',color=c,label=r,markersize=3,lw=.6) for r,c in zip(regions,colors)]
key.legend(handles=handles,loc='upper left',frameon=False,fontsize=6,handlelength=1,borderaxespad=0,labelspacing=.3)
key.text(0,.45,'Open: intact\nFilled: silenced\n* BH FDR < 0.05\n196 comparisons',fontsize=5.8,va='top',linespacing=1.4)
fig.text(.025,.98,'a',fontsize=11,weight='bold',va='top')
fig.text(.065,.975,'Population decoding after selective communication perturbations',fontsize=8.8,weight='bold',va='top')
fig.text(.15,.905,'Silenced pathway',fontsize=6.5)
fig.text(.52,.045,'Held-out decoding score',ha='center',fontsize=6.5)
fig.savefig(FIG/'figure6a_autonomous.pdf');plt.close(fig)
# Replot unchanged BOLD statistics at the same typography scale as panel a.
bold=pd.read_csv(ART/'bold_normalization_corrected_30seeds/new_bold_summary.csv')
null=pd.read_csv(ART/'bold_session_permutation_30seeds/summary.csv')
bold=bold.drop(columns=['p','q']).merge(null[['proxy','region','signal','p','q','null_mean']],on=['proxy','region','signal'],validate='one_to_one')
insertion=pd.read_csv(ART/'bold_normalization_corrected_30seeds/new_surprise_summary.csv')
context=pd.read_csv(ART/'bold_normalization_corrected_30seeds/new_context_summary.csv')
fig=plt.figure(figsize=(6.5,3.35));plotted=[]
for proxy,letter,bottom in [('activity','b',.56),('updating','c',.075)]:
    title='magnitude' if proxy=='activity' else 'updating'
    fig.text(.025,bottom+.405,letter,fontsize=11,weight='bold',va='top')
    fig.text(.065,bottom+.40,'Hypothetical BOLD from activity '+title,fontsize=8.8,weight='bold',va='top')
    for col,(var,title) in enumerate([('event_outcome','Reward outcome'),('physical_magnitude','Wheel velocity update\n(absolute change)'),('reward_proximity','Reward proximity'),('insertion','Landmark insertion\nInserted − unchanged'),('context','Landmark context\nFamiliar − altered')]):
        ax=fig.add_axes([.08+col*.187,bottom,.145,.245])
        if col<3:d=bold[(bold.proxy==proxy)&(bold.signal==var)];factor=100
        elif col==3:d=insertion[(insertion.condition=='insertion')&(insertion.metric=='bold_'+proxy)];factor=1
        else:d=context[context.metric=='full_bold_'+proxy];factor=-1
        d=d.set_index('region').loc[regions];low=[];high=[]
        for j,(r,color) in enumerate(zip(regions,colors)):
            v=d.loc[r];mean=v['mean']*factor;lo,hi=sorted([v.ci_low*factor,v.ci_high*factor]);low.append(lo);high.append(hi)
            ax.bar(j,mean,color=color,width=.65)
            ax.errorbar(j,mean,yerr=[[mean-lo],[hi-mean]],fmt='none',color='#333',capsize=1.5,lw=.65)
            if col<3:
                nm=v.null_mean*factor;low.append(nm);high.append(nm);ax.scatter(j,nm,marker='D',s=7,color='black',zorder=4)
            negative=col>=3 and mean<0 and v.q<.05
            mark=('†' if negative else '*') if v.q<.05 else 'ns'
            ax.annotate(mark,(j,lo if negative else hi),xytext=(0,-2 if negative else 2),textcoords='offset points',ha='center',va='top' if negative else 'bottom',fontsize=6)
            plotted.append(dict(panel=letter,proxy=proxy,variable=var,region=r,mean=mean,ci_low=lo,ci_high=hi,q=v.q,null_mean=v.null_mean*factor if col<3 else np.nan))
        span=max(high+[0])-min(low+[0]);ax.set_ylim(min(low+[0])-.23*span,max(high+[0])+.30*span)
        ax.set(title=title,xticks=range(4),xticklabels=regions)
        ax.title.set_fontsize(6.5);ax.tick_params(labelsize=5.5,length=1.5,pad=1)
        ax.axhline(0,color='gray',lw=.5);ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False);ax.locator_params(axis='y',nbins=3)
        if col==0:ax.set_ylabel('Additional R² (pp)',fontsize=6,labelpad=2)
        if col==3:ax.set_ylabel('Difference (SD)',fontsize=5.5,labelpad=0)
        if col==2:ax.set_position([.08+col*.187,bottom,.13,.245])
fig.savefig(FIG/'figure6bc_bold.pdf');plt.close(fig)
pd.DataFrame(plotted).to_csv(FIG/'figure6bc_bold_plotted_data.csv',index=False)
with pymupdf.open(FIG/'figure6a_autonomous.pdf') as top,pymupdf.open(FIG/'figure6bc_bold.pdf') as bottom:
    width=468;th=top[0].rect.height;bh=bottom[0].rect.height*width/bottom[0].rect.width
    doc=pymupdf.open();page=doc.new_page(width=width,height=th+bh+3)
    page.show_pdf_page(pymupdf.Rect(0,0,width,th),top,0)
    page.show_pdf_page(pymupdf.Rect(0,th+3,width,th+3+bh),bottom,0)
    doc.save(FIG/'figure6_autonomous_combined.pdf')
    page.get_pixmap(matrix=pymupdf.Matrix(3,3)).save(FIG/'figure6_autonomous_combined.png')
files=[SRC,ART/'bold_normalization_corrected_30seeds/new_bold_summary.csv',ART/'bold_session_permutation_30seeds/summary.csv',ART/'bold_normalization_corrected_30seeds/new_surprise_summary.csv',ART/'bold_normalization_corrected_30seeds/new_context_summary.csv',Path(__file__)]
(FIG/'figure6_autonomous_manifest.json').write_text(json.dumps({str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
