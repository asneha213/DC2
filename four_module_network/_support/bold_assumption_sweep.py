"""Matched-session time/noise sensitivity; no changes to the primary pipeline."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse, json, hashlib
import numpy as np
import pandas as pd
import torch
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits
from four_module_network._support import _bold as bold
from four_module_network._support import _figure6_analysis as analysis
from four_module_network._support import landmark_surprise as base
from four_module_network._support.bold_permutation import permutations

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/four_module_network/bold_assumption_sweep'
SEEDS = [18, 25, 32, 39, 47]
DTS = [.1, .25, .5]
NOISE = [0., .25, .5, 1.]
COUNT = 200


def innovations(n, seed):
    # Preserve the original 88-sample noise stream at dt=.25; extend it using
    # an independent stream, then share absolute-time innovations across dt.
    rng = np.random.default_rng(seed)
    original = rng.normal(size=(n, 88, 4))
    extension = np.random.default_rng(np.random.SeedSequence([seed, 991])).normal(size=(n,40,4))
    return np.concatenate([original, extension], axis=1)


def prepare(data, dt, noise_sd, noise):
    z = {s: tuple(bold.detrend(bold.forward(bold.center(a), dt)) for a in pair)
         for s,pair in data.items()}
    window = slice(16, 16 + int(round(160*dt)))
    sx = z['train'][0][:,window].std((0,1)).clip(1e-12)
    sy = z['train'][1][:,window].std((0,1))
    assert np.all(sy>1e-12)
    for split,(x,y) in z.items():
        e = noise[split][:,:y.shape[1]].copy()
        e[:,0] /= np.sqrt(1-.4**2)
        e = lfilter([np.sqrt(1-.4**2)], [1,-.4], e, axis=1)
        noisy = bold.detrend(y/sy + noise_sd*np.concatenate([e,e],axis=-1))
        z[split] = ((x/sx)[:,window],noisy[:,window])
    return z


def run(seed):
    torch.set_num_threads(1)
    folder=OUT/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
    identity=dict(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  helpers={p:hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
                           for p in ['_bold.py','_figure6_analysis.py','bold_permutation.py']},
                  seed=seed,dt=DTS,noise=NOISE,permutations=COUNT)
    marker=folder/'complete.json'
    if marker.exists() and json.loads(marker.read_text())==identity:return seed
    with threadpool_limits(limits=1):
        net,cfg,models,ck=base.load(seed);cfg.horizon=180;analysis.net=net
        data={}; streams={}
        for i,(split,n,_) in enumerate(analysis.SPLITS):
            if split=='validation':continue
            draw=bold.stream_seed(seed,i+1)
            ev,checks=analysis.collect((cfg,*models),n,draw)
            x,names,specs,_=analysis.design(ev,cfg)
            y=np.stack([ev[r+'__'+p] for p in analysis.PROXIES for r in analysis.REGIONS],-1)[:,20:].astype(float)
            data[split]=(x,y);streams[split]=draw;del ev
        noise={s:innovations(len(pair[0]),bold.stream_seed(seed,11 if s=='train' else 12)) for s,pair in data.items()}
        original,_=bold.prepare(data,network_seed=seed)
        matched=prepare(data,.25,.5,noise)
        for s in original:
            for a,b in zip(original[s],matched[s]):np.testing.assert_allclose(a,b,atol=1e-12)
        rows=[]
        for dt in DTS:
            for sd in NOISE:
                z=prepare(data,dt,sd,noise)
                for i,signal in enumerate(analysis.SIGNALS):
                    obs,null,_,_=permutations(*z['train'],*z['test'],
                        [names.index(k) for k in specs[signal] if k!='task_box'],names.index(signal),COUNT,
                        np.random.default_rng(bold.stream_seed(seed,100+i)))
                    np.savez_compressed(folder/f'dt{dt}_noise{sd}_{signal}.npz',observed=obs,null=null)
                    for j,(proxy,region) in enumerate((p,r) for p in analysis.PROXIES for r in analysis.REGIONS):
                        rows.append(dict(seed=seed,dt=dt,noise_sd=sd,task_samples=z['test'][0].shape[1],
                            signal=signal,proxy=proxy,region=region,observed=obs[j],null_mean=null[:,j].mean(),
                            excess=obs[j]-null[:,j].mean(),null_mcse=null[:,j].std(ddof=1)/np.sqrt(COUNT),
                            permutation_p=(1+np.sum(null[:,j]>=obs[j]))/(COUNT+1)))
                print(seed,dt,sd,'complete',flush=True)
                pd.DataFrame(rows).to_csv(folder/'scores.csv',index=False)
        (folder/'metadata.json').write_text(json.dumps(dict(checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
            session_seeds=streams,baseline_preprocessing_matches=True,noise_shared_across_settings=True),indent=2))
        marker.write_text(json.dumps(identity,indent=2))
    return seed


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=2);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(run,s) for s in SEEDS]):print('Completed seed',f.result(),flush=True)
    pd.concat([pd.read_csv(OUT/f'seed_{s}/scores.csv') for s in SEEDS]).to_csv(OUT/'scores.csv',index=False)

if __name__=='__main__':main()
