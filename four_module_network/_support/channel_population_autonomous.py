"""Separately refitted population readouts under channel silencing during autonomous task performance.
Figure 5e/f targets and nested session-held-out decoder families; no manuscript edits.
"""
from pathlib import Path
import json, hashlib, argparse, time
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from four_module_network._support.coordination_interventions import load
from four_module_network._support.coordination_interventions import collect
from four_module_network._support.coordination_interventions import PATHS
from four_module_network._support.coordination_interventions import REGIONS
from four_module_network._support import _decoding as dec
from four_module_network._support import _reward as rew
from four_module_network._support._common import holm

OUT=Path('artifacts/four_module_network/channel_population_autonomous_10seeds')
PATHS=PATHS[:7]
NAMES=['Position','Wheel velocity','Wheel distance','Reward proximity','Landmark A','Landmark B','Reward outcome']

def fit_ridge(x,y,mask,train,penalty):
    weights=mask[train,:,None];count=weights.sum(0).clip(1)
    xm=(x[train]*weights).sum(0)/count;ym=(y[train]*weights).sum(0)/count
    supported=count[:,0]>=10;valid=mask[train]&supported
    xr=x-xm;yr=y-ym
    sc=StandardScaler().fit(xr[train][valid]);ys=yr[train][valid].std(0).clip(1e-8)
    reg=Ridge(alpha=penalty*valid.sum()).fit(sc.transform(xr[train][valid]),yr[train][valid]/ys)
    def predict(z):
        return reg.predict(sc.transform((z-xm).reshape(-1,x.shape[-1]))).reshape(y.shape)*ys+ym
    return predict, np.broadcast_to(ym,y.shape),supported,ys

def run(seed,episodes, *, compare_previous=True):
    folder=OUT/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'scores.csv').exists():return
    started=time.time();m,nets,c,ck=load(seed,episodes)
    base,base_frame,_,_=collect(m,nets,c)
    sham,*_=collect(m,nets,c,PATHS[0],'identity')
    for key in ['pos','distance','delivered','speed',*REGIONS]:np.testing.assert_array_equal(sham[key],base[key])
    n=episodes;folds=np.empty(n,int)
    folds[np.random.default_rng(seed+810000).permutation(n)]=np.arange(n)%3
    rows=[];choices=[]
    reward_choices=[]
    behavior=[];diagnostics=[];reference={}
    for condition,path in enumerate(['intact']+PATHS):
        if path=='intact':ev,frame=base,base_frame
        else:ev,frame,_,_=collect(m,nets,c,path,'zero')
        # collect invokes the native environment with this run's own motor commands.
        np.testing.assert_array_equal(ev['gain'],base['gain'])
        behavior.append(dict(seed=seed,path=path,completion=frame.completion.mean(),task_return=frame.task_return.mean(),crossings=frame.reward_crossings.mean(),mean_speed=ev['speed'].mean(),mean_abs_position_change=np.abs(ev['pos']-base['pos']).mean()))
        pos=ev['pos'];wheel=np.cumsum(np.pad(ev['speed'][:,:-1],((0,0),(1,0))),1)
        proximity=np.remainder(c.reward_pos-pos,c.corridor_len+c.blank_length_cm)
        y=np.stack([pos,ev['speed'],wheel,proximity,m.nearest_signed_distance(pos.ravel(),c.A_positions).reshape(pos.shape),m.nearest_signed_distance(pos.ravel(),c.B_positions).reshape(pos.shape)],-1).astype(float)
        mask=pos<c.corridor_len;lap=c.corridor_len+c.blank_length_cm
        crossed=np.floor((ev['distance'][:,1:]-c.reward_pos)/lap)>np.floor((ev['distance'][:,:-1]-c.reward_pos)/lap)
        es,et=np.where(crossed);et+=1;valid=(et>=6)&(et+20<c.horizon);es,et=es[valid],et[valid]
        outcome=ev['delivered'][es,et].astype(int)
        eligible=len(np.unique(outcome))==2 and min([len(np.unique(es[outcome==k])) for k in [0,1]])>=6
        outer=list(StratifiedGroupKFold(3,shuffle=True,random_state=714).split(np.zeros((len(es),1)),outcome,es)) if eligible else []
        if eligible:
            for f,(tr,te) in enumerate(outer):
                if len(np.unique(outcome[tr]))<2 or len(np.unique(outcome[te]))<2:eligible=False;break
                inner=StratifiedGroupKFold(3,shuffle=True,random_state=400+f).split(np.zeros((len(tr),1)),outcome[tr],es[tr])
                if any(len(np.unique(outcome[tr[a]]))<2 for a,b in inner):eligible=False;break
        for j,name in enumerate(NAMES[:6]):diagnostics.append(dict(seed=seed,path=path,variable=name,n_samples=int(mask.sum()),target_mean=float(y[...,j][mask].mean()),target_sd=float(y[...,j][mask].std())))
        for region in REGIONS:
            x=ev[region].astype(float);sse=np.zeros(6);null=np.zeros(6)
            for fold in range(3):
                train,test=np.where(folds!=fold)[0],np.where(folds==fold)[0]
                iv=train[::4];it=np.setdiff1d(train,iv);penalties=[.001,.01,.1];loss=[]
                assert not set(train)&set(test)
                for penalty in penalties:
                    predict,b,supported,ys=fit_ridge(x,y,mask,it,penalty)
                    loss.append((((predict(x)[iv]-y[iv])/ys)**2)[mask[iv]&supported].mean(0))
                selected=np.argmin(loss,axis=0)
                for pi,penalty in enumerate(penalties):
                    cols=np.where(selected==pi)[0]
                    if not len(cols):continue
                    predict,b,supported,_=fit_ridge(x,y,mask,train,penalty);valid=mask[test]&supported
                    null[cols]+=(((y[test]-b[test])**2)[valid]).sum(0)[cols]
                    sse[cols]+=(((predict(x)[test]-y[test])**2)[valid]).sum(0)[cols]
                choices.extend(dict(region=region,path=path,fold=fold,variable=NAMES[j],penalty=penalties[selected[j]]) for j in range(6))
            skill=np.divide(sse,null,out=np.full(6,np.nan),where=null>0);skill=1-skill
            auc=np.nan
            if eligible:
                rx=x[es[:,None],et[:,None]+np.arange(21)].reshape(len(es),-1)
                pred,search=rew.decode(rx,outcome,es,outer)
                auc=roc_auc_score(outcome,pred)
                reward_choices.extend(dict(region=region,path=path,**choice) for choice in search)
            values=np.r_[skill,auc]
            if path=='intact':reference[region]=values.copy()
            for j,name in enumerate(NAMES):
                rows.append(dict(seed=seed,path=path,region=region,variable=name,score=values[j],intact=reference[region][j],delta=values[j]-reference[region][j],metric='time-baseline skill' if j<6 else 'AUC',events=len(es),omitted=int((outcome==0).sum()),reward_eligible=eligible,baseline_sse=null[j] if j<6 else np.nan,decoder_sse=sse[j] if j<6 else np.nan))
        print(seed,path,'events',len(es),'omitted',int((outcome==0).sum()),'seconds',round(time.time()-started),flush=True)
    pd.DataFrame(behavior).to_csv(folder/'behavior.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(folder/'target_distributions.csv',index=False)
    pd.DataFrame(rows).to_csv(folder/'scores.csv',index=False)
    pd.DataFrame(choices).to_csv(folder/'ridge_choices.csv',index=False)
    pd.DataFrame(reward_choices).to_csv(folder/'reward_choices.csv',index=False)
    # Intact fits must reproduce the previous analysis under unchanged splits.
    if compare_previous:
        old=pd.read_csv(Path('artifacts/four_module_network/channel_population_decoding_10seeds')/f'seed_{seed}'/'scores.csv')
        new=pd.DataFrame(rows)
        for r in REGIONS:
            np.testing.assert_allclose(new[(new.path=='intact')&(new.region==r)].score,old[(old.path=='intact')&(old.region==r)].score,atol=1e-10)
    (folder/'checks.json').write_text(json.dumps(dict(identity_autonomous_exact=True,autonomous_motor_control=True,checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),episodes=episodes,seconds=time.time()-started),indent=2))

def summarize():
    df=pd.concat([pd.read_csv(p) for p in sorted(OUT.glob('seed_*/scores.csv'))]);df.to_csv(OUT/'seed_scores.csv',index=False)
    rows=[]
    for (r,p,v),d in df[df.path!='intact'].groupby(['region','path','variable']):
        vals=d.delta.dropna().to_numpy();n=len(vals);se=stats.sem(vals) if n>1 else np.nan
        rows.append(dict(region=r,path=p,variable=v,n=n,delta=vals.mean(),ci_low=vals.mean()-stats.t.ppf(.975,n-1)*se,ci_high=vals.mean()+stats.t.ppf(.975,n-1)*se,p=stats.ttest_1samp(vals,0).pvalue if n>1 and np.any(vals) else 1,intact=d.intact.mean(),disrupted=d.score.mean()))
    pd.concat([pd.read_csv(p) for p in sorted(OUT.glob('seed_*/behavior.csv'))]).to_csv(OUT/'behavior.csv',index=False)
    pd.concat([pd.read_csv(p) for p in sorted(OUT.glob('seed_*/target_distributions.csv'))]).to_csv(OUT/'target_distributions.csv',index=False)
    s=pd.DataFrame(rows);s['p_holm']=holm(s.p.to_numpy());s.to_csv(OUT/'paired_summary.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--plot-only',action='store_true');parser.add_argument('--no-summary',action='store_true');parser.add_argument('--seeds',type=int,nargs='+',default=list(range(18,28)));parser.add_argument('--episodes',type=int,default=300);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if not args.plot_only:
            for seed in args.seeds:run(seed,args.episodes)
        if not args.no_summary:summarize()
