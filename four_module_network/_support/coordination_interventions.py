"""Frozen-network message-use audit; no manuscript or checkpoint writes.

python -m four_module_network._support.coordination_interventions
All interventions preserve the native evaluator and motor/environment loop.
"""
import argparse
from collections import deque
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import torch
from threadpoolctl import threadpool_limits

from four_module_network._support.hpc_input_ablation import training_runtime
from four_module_network._support._common import PairedRewards
from four_module_network._support._common import holm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/four_module_network/coordination_interventions_10seeds'
# Native evaluate() construction order, checked against queue dimensions/delays.
QUEUE_ORDER = ['VIS_to_BG', 'MOTOR_to_VIS', 'MOTOR_to_HPC', 'VIS_to_HPC',
               'HPC_to_VIS', 'VIS_to_MOTOR', 'HPC_to_MOTOR', 'HPC_to_BG', 'BG_to_MOTOR']
PATHS = ['VIS_to_HPC', 'VIS_to_BG', 'VIS_to_MOTOR', 'HPC_to_VIS', 'HPC_to_BG',
         'HPC_to_MOTOR', 'BG_to_MOTOR', 'MOTOR_to_VIS', 'MOTOR_to_HPC']
DELAYS = dict(zip(QUEUE_ORDER, ['D_vb', 'D_mv', 'D_mh', 'D_vh', 'D_hv', 'D_vm', 'D_hm', 'D_hb', 'D_bm']))
MODES = ['zero', 'within_gain_swap', 'across_gain_swap', 'delay_3']
REGIONS = ['VIS', 'HPC', 'BG', 'MOTOR']
METRICS = ['task_return', 'completion', 'slowing', 'bg_brier_balanced']
VERSION = 'coordination-v1'


def permutations(gain, seed):
    """Bijective donor maps, fixed through time, with no self donors."""
    n = len(gain)
    assert n % 3 == 0, 'Use a session count divisible by three.'
    groups = np.array_split(np.argsort(gain), 3)
    rng = np.random.default_rng(seed)
    within, across = np.empty(n, int), np.empty(n, int)
    for group, nxt in zip(groups, groups[1:] + groups[:1]):
        order = rng.permutation(group)
        within[order] = np.roll(order, 1)
        across[group] = rng.permutation(nxt)
    for indices in [within, across]:
        np.testing.assert_array_equal(np.sort(indices), np.arange(n))
        assert (indices != np.arange(n)).all()
    return {'within_gain_swap': within, 'across_gain_swap': across}


def intervene(value, mode, donor=None, history=None, time=0, pulse_time=30):
    if mode in (None, 'identity'):
        return value
    if mode == 'zero':
        return torch.zeros_like(value)
    if mode.endswith('_gain_swap'):
        return value[donor]
    if mode == 'delay_3':
        history.append(value.clone())
        return history.popleft() if len(history) > 3 else torch.zeros_like(value)
    if mode == 'pulse':
        return value + .1 if time == pulse_time else value
    raise ValueError(mode)


@torch.no_grad()
def collect(m, nets, c, path=None, mode=None, donor=None, record=False, pulse_time=30):
    original_queue, original_env = m.TensorDelayQueue, m.VariableGainCorridor
    queues, infos, rewards, speeds = [], [], [], []
    emissions = {p: [] for p in PATHS}
    expected_shapes = {
        'VIS_to_BG': (c.vis_bg_context_dim+2+c.vis_hidden+1,),
        'MOTOR_to_VIS': (1,), 'MOTOR_to_HPC': (1,),
        'VIS_to_HPC': (nets[0].vis_hpc_width,), 'HPC_to_VIS': (c.comm_dim,),
        'VIS_to_MOTOR': (len(c.visual_horizons), c.n_visual_feature_units+2),
        'HPC_to_MOTOR': (c.motor_context_dim,), 'HPC_to_BG': (c.comm_dim,),
        'BG_to_MOTOR': (c.bg_motor_context_dim,)}

    class Queue(original_queue):
        def __init__(self, delay, shape, device):
            self.path = QUEUE_ORDER[len(queues)]
            assert tuple(shape[1:]) == expected_shapes[self.path], (self.path, shape)
            assert delay == getattr(c, DELAYS[self.path])
            queues.append(self)
            super().__init__(delay, shape, device)
            self.time, self.history = 0, deque()

        def push(self, packet):
            # Preserve native VIS reward tags/outcomes and masked fixed VIS->HPC
            # slots. These interventions concern communicated learned content.
            width = (c.vis_bg_context_dim if self.path == 'VIS_to_BG'
                     else c.comm_dim if self.path == 'VIS_to_HPC' else None)
            value = packet[:, :width] if width is not None else packet
            if record:
                emissions[self.path].append(value.cpu().numpy().copy())
            if self.path == path:
                changed = intervene(value, mode, donor, self.history, self.time, pulse_time)
                packet = torch.cat([changed, packet[:, width:]], dim=1) if width is not None else changed
            self.time += 1
            super().push(packet)

    class Environment(original_env):
        def __init__(self, n, cfg, seed):
            super().__init__(n, cfg, seed)
            # Pair the kth reward opportunity per session, even when actions
            # change crossing times or the number of earlier opportunities.
            self.reward_rng = PairedRewards(n, seed)

        def step(self, action):
            moving = self.t >= self.dwell
            result = super().step(action)
            infos.append(result[3])
            rewards.append(result[1].copy())
            speeds.append(result[3]['applied_action'] * moving)
            return result

    try:
        m.TensorDelayQueue, m.VariableGainCorridor = Queue, Environment
        ev = m.evaluate(*nets, c)
    finally:
        m.TensorDelayQueue, m.VariableGainCorridor = original_queue, original_env
    assert len(queues) == 9 and all(q.time == c.horizon for q in queues)
    ev['speed'] = np.stack(speeds, 1)
    ev['crossing'] = np.stack([i['reward_site_crossing'] for i in infos], 1)
    ev['delivered'] = np.pad(np.stack([i['reward_event'] for i in infos], 1)[:, :-1], ((0, 0), (1, 0)))
    sensory_delay = c.sensory_delay
    np.testing.assert_array_equal(ev['vis_reward_tag'][:, sensory_delay:], ev['delivered'][:, :-sensory_delay] if sensory_delay else ev['delivered'])
    if c.D_vb:
        np.testing.assert_array_equal(ev['bg_reward_tag'][:, c.D_vb:], ev['vis_reward_tag'][:, :-c.D_vb])
    else:
        raise AssertionError('Queue-level VIS->BG intervention assumes positive native delay.')

    def mean_mask(mask):
        return np.divide((ev['speed'] * mask).sum(1), mask.sum(1),
                         out=np.full(c.eval_episodes, np.nan), where=mask.sum(1) > 0)
    upstream = (ev['pos'] >= c.reward_pos-30) & (ev['pos'] < c.reward_pos-20)
    approach = (ev['pos'] >= c.reward_pos-10) & (ev['pos'] < c.reward_pos)
    frame = pd.DataFrame(dict(session=np.arange(c.eval_episodes),
        task_return=np.stack(rewards, 1).sum(1), completion=infos[-1]['end_crossed'].astype(float),
        distance_cm=infos[-1]['distance'], reward_crossings=infos[-1]['reward_opportunity_count'],
        rewards_delivered=infos[-1]['reward_count'], crossing_speed=mean_mask(ev['crossing']),
        slowing=mean_mask(upstream)-mean_mask(approach)))
    target, mask = m.bg_event_targets(torch.from_numpy(ev['bg_reward_tag'].T.copy()), c.bg_reward_horizons)
    y, valid = target.numpy().transpose(1, 0, 2), mask.numpy().transpose(1, 0, 2)
    error = (ev['bg_events'] - y)**2
    balanced, rates = [], []
    for j in range(len(c.bg_reward_horizons)):
        positive, negative = valid[..., j] & (y[..., j] == 1), valid[..., j] & (y[..., j] == 0)
        balanced.append(.5*(error[..., j][positive].mean()+error[..., j][negative].mean())
                        if positive.any() and negative.any() else np.nan)
        rates.append(y[..., j][valid[..., j]].mean())
    frame['bg_brier'] = np.sum(error * valid, axis=(1, 2)) / valid.sum(axis=(1, 2))
    aux = dict(bg_brier_balanced=float(np.mean(balanced)), bg_event_rate=float(np.mean(rates)),
               bg_valid_horizons=int(np.isfinite(balanced).sum()))
    traces = {p: np.stack(v, 1) for p, v in emissions.items()} if record else None
    return ev, frame, aux, traces


SOURCE = ROOT / "artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600"
UPDATES = 1600

def load(seed, episodes):
    checkpoint = SOURCE / f'seed_{seed}/update_{UPDATES}/checkpoint.pt'
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    m = training_runtime('learned_only')
    m.DEVICE = torch.device('cpu')
    c = replace(m.config_from_checkpoint(ck), eval_episodes=episodes)
    assert m._cache_matches(ck, c) and not c.lesion_hpc and c.sensory_delay == 3
    m.set_seed(seed + 200000)
    m.VIS_W, m.VIS_B = m.make_visual_detector_bank(c)
    nets = [m.PredictiveVisHpc(c, c.n_visual_feature_units+2), m.BasalGanglia(c),
            m.MotorPolicy(c, c.n_visual_feature_units+2)]
    for net, name in zip(nets, ['representation', 'bg', 'motor']):
        net.load_state_dict(ck[name+'_state_dict'])
        net.eval().requires_grad_(False)
    return m, nets, c, checkpoint


def pulse_audit(m, nets, c, folder):
    c = replace(c, eval_episodes=12, horizon=60)
    base, _, _, _ = collect(m, nets, c)
    rows = []
    for path in PATHS:
        sham, _, _, _ = collect(m, nets, c, path, 'identity')
        for k in ['action', 'distance', *REGIONS]:
            np.testing.assert_array_equal(base[k], sham[k])
        ev, _, _, _ = collect(m, nets, c, path, 'pulse')
        receiver = path.split('_to_')[1]
        arrival = 30 + getattr(c, DELAYS[path])
        for k in [*REGIONS, 'action']:
            np.testing.assert_array_equal(ev[k][:, :arrival], base[k][:, :arrival])
        response = np.max(np.abs(ev[receiver]-base[receiver]), axis=(0, 2))
        changed = np.flatnonzero(response > 0)
        assert len(changed) and changed[0] == arrival, (path, arrival, changed)
        for t, value in enumerate(response):
            rows.append(dict(path=path, receiver=receiver, time=t, relative_to_emission=t-30,
                             expected_delay=getattr(c, DELAYS[path]), max_state_change=value))
    pd.DataFrame(rows).to_csv(folder/'pulse_audit.csv', index=False)


def run(seed, out, episodes):
    folder = out / f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    m, nets, c, checkpoint = load(seed, episodes)
    signature = dict(version=VERSION, episodes=episodes, checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    if (folder/'complete.json').exists():
        assert json.loads((folder/'complete.json').read_text()) == signature
        return
    before = [[p.clone() for p in net.parameters()] for net in nets]
    if seed == 18:
        pulse_audit(m, nets, c, folder)
    base, baseline, base_aux, traces = collect(m, nets, c, record=True)
    donor_maps = permutations(base['gain'][:, 0], seed+800000)
    rows = []
    for path, mode in [('intact', 'intact')] + [(p, v) for p in PATHS for v in MODES]:
        if path == 'intact':
            ev, frame, aux = base, baseline, base_aux
        else:
            ev, frame, aux, _ = collect(m, nets, c, path, mode, donor_maps.get(mode))
        frame.to_csv(folder/f'{path}__{mode}_sessions.csv', index=False)
        row = dict(seed=seed, path=path, mode=mode, **aux)
        for metric in baseline.columns.drop('session'):
            valid = np.isfinite(frame[metric]) & np.isfinite(baseline[metric])
            row[metric] = frame[metric].mean()
            row[metric+'_delta'] = (frame.loc[valid, metric] - baseline.loc[valid, metric]).mean()
            row[metric+'_n_paired'] = int(valid.sum())
        row['bg_brier_balanced_delta'] = aux['bg_brier_balanced'] - base_aux['bg_brier_balanced']
        if mode in donor_maps:
            idx = donor_maps[mode]
            row['mean_abs_gain_mismatch'] = float(np.mean(abs(ev['gain'][:, 0]-ev['gain'][idx, 0])))
            d = abs(ev['pos']-ev['pos'][idx]); period=c.corridor_len+c.blank_length_cm
            row['mean_circular_position_mismatch_cm'] = float(np.mean(np.minimum(d, period-d)))
        rows.append(row)
        print(seed, path, mode, 'return', round(row['task_return'], 3), flush=True)
    pd.DataFrame(rows).to_csv(folder/'scores.csv', index=False)
    # Retain intact messages and state samples for an independent content audit.
    ep = np.repeat(np.arange(episodes), len(range(20, c.horizon, 4)))
    t = np.tile(np.arange(20, c.horizon, 4), episodes)
    arrays = {'episode':ep, 'time':t, 'position':base['pos'][ep,t], 'gain':base['gain'][ep,t],
              'delivered':base['delivered'], 'reward_pos':np.array(c.reward_pos)}
    arrays.update({'message_'+p:trace[ep,t].reshape(len(ep),-1) for p,trace in traces.items()})
    arrays.update({'state_'+r:base[r][ep,t] for r in REGIONS})
    np.savez_compressed(folder/'intact_content.npz', **arrays)
    for net, old in zip(nets, before):
        for p, v in zip(net.parameters(), old):
            assert torch.equal(p, v)
    (folder/'complete.json').write_text(json.dumps(signature, indent=2))


def aggregate(out, seeds):
    raw = pd.concat([pd.read_csv(out/f'seed_{s}/scores.csv') for s in seeds], ignore_index=True)
    raw.to_csv(out/'seed_scores.csv', index=False)
    rows=[]
    for metric in METRICS:
        for (path,mode), d in raw[raw.path!='intact'].groupby(['path','mode']):
            delta=d[metric+'_delta'].dropna().to_numpy()
            n=len(delta); ci=stats.t.ppf(.975,n-1)*stats.sem(delta) if n>1 else np.nan
            p=stats.ttest_1samp(delta,0).pvalue if n>1 and np.max(abs(delta))>1e-10 else 1.
            rows.append(dict(metric=metric,path=path,mode=mode,n_seeds=n,delta=np.mean(delta),
                             ci_low=np.mean(delta)-ci,ci_high=np.mean(delta)+ci,p=p))
    summary=pd.DataFrame(rows)
    # 36 pathway/intervention tests for each of four prespecified endpoints.
    for metric in METRICS:
        mask=summary.metric==metric
        summary.loc[mask,'p_holm']=holm(summary.loc[mask,'p'])
    summary.to_csv(out/'paired_summary.csv',index=False)
    # A separate, explicit contrast for stronger disruption across gain groups.
    contrasts=[]
    for metric in METRICS:
        for path in PATHS:
            w=raw[raw.path==path].pivot(index='seed',columns='mode',values=metric+'_delta')
            d=(w.across_gain_swap-w.within_gain_swap).dropna()
            ci=stats.t.ppf(.975,len(d)-1)*d.sem()
            p=stats.ttest_1samp(d,0).pvalue if np.max(abs(d))>1e-10 else 1.
            contrasts.append(dict(metric=metric,path=path,delta=d.mean(),ci_low=d.mean()-ci,
                                  ci_high=d.mean()+ci,p=p))
    contrasts=pd.DataFrame(contrasts)
    for metric in METRICS:
        mask=contrasts.metric==metric
        contrasts.loc[mask,'p_holm']=holm(contrasts.loc[mask,'p'])
    contrasts.to_csv(out/'across_vs_within_gain.csv',index=False)
    fig,axes=plt.subplots(1,4,figsize=(16,6.6),layout='constrained')
    titles=['Task return','Completion (percentage points)','Reward-site slowing','BG forecast error (balanced Brier)']
    for ax,metric,title in zip(axes,METRICS,titles):
        d=summary[summary.metric==metric]
        matrix=d.pivot(index='path',columns='mode',values='delta').loc[PATHS,MODES]
        values=matrix.to_numpy()*(100 if metric=='completion' else 1)
        vmax=max(float(np.nanmax(abs(values))),1e-8)
        im=ax.imshow(values,cmap='RdBu_r',vmin=-vmax,vmax=vmax,aspect='auto')
        for i,path in enumerate(PATHS):
            for j,mode in enumerate(MODES):
                p=float(d[(d.path==path)&(d['mode']==mode)].p_holm.iloc[0])
                mark='*' if p<.05 else ''
                value=values[i,j]
                ax.text(j,i,f'{value:+.2f}{mark}',ha='center',va='center',fontsize=8,
                        color='white' if abs(value)>.6*vmax else 'black')
        ax.set(title=title,yticks=np.arange(9),yticklabels=[p.replace('_to_','→') for p in PATHS],
               xticks=np.arange(4),xticklabels=['Zero','Within-gain swap','Across-gain swap','+3 steps delay'])
        ax.tick_params(axis='x',rotation=50,labelsize=9)
        fig.colorbar(im,ax=ax,shrink=.65)
    fig.suptitle(f'Does behavior depend on inter-module messages? | {len(seeds)} trained seeds\n'
                 'Change from intact; autonomous behavior; * Holm-adjusted p < 0.05',fontsize=14)
    for ext in ['png','pdf']:
        fig.savefig(out/f'coordination_map.{ext}',dpi=190)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(18,28)))
    p.add_argument('--episodes',type=int,default=240)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--aggregate-only',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not a.aggregate_only:
        protocol=dict(version=VERSION,seeds=a.seeds,episodes=a.episodes,
            pathways=PATHS,interventions=MODES,
            evaluation='Frozen weights, native autonomous evaluator, 180 steps. Same initial environment seed and reward outcome per opportunity/session across conditions. No retraining or imposed trajectories.',
            scope='Seven learned communication streams plus two MOTOR efference copies. VIS->BG innate reward tag/outcome channels and VIS->HPC fixed masked slots are preserved. Learned packets changed before original transport; efference copies changed at queue insertion, actual motor command unchanged by the intervention itself.',
            swaps='Fixed bijective session maps of live emissions; exact per-time batch multiset preserved, not each session temporal autocorrelation. Within: derangement in gain thirds. Across: cyclic permutation across thirds. One map of each kind per seed. Subsequent dynamics can change. Across/within differences also involve trajectory mismatch, not gain alone.',
            delay='Three additional causal steps, zero padding at startup, no circular wrap or future messages.',
            slowing='Applied wheel speed at 45-55cm minus 65-75cm. Paired condition/intact differences only for sessions visiting both windows in both conditions; report paired counts. Selection after intervention limits causal interpretation.',
            bg='Existing BG event-head probabilities, strictly future native BG-receipt-clock reward targets; mask incomplete horizon tails. Balanced Brier averages positive and negative errors equally within each horizon, then horizons. Also save unbalanced Brier and event rates. Different closed-loop histories remain a limitation.',
            inference='Seed is independent unit. Paired two-sided t tests; Holm 36 comparisons per endpoint (4 endpoints). Separate across-vs-within family of 9 pathways per endpoint. No selection on significance.',
            timing='Seed18: identity substitutions exact; .1 message impulse at step30; all states/actions unchanged before native delay and direct receiver first changes at expected arrival. This validates transport and sensitivity, not task-aligned sender-state perturbation.',
            limits='Tests necessity/content/timing sensitivity in the trained network, not superiority of DC2 training. Training-rule necessity requires matched retraining and compute/parameter controls. No manuscript modifications.')
        (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if not a.aggregate_only:
            for seed in a.seeds:
                run(seed,a.out,a.episodes)
        aggregate(a.out,a.seeds)

if __name__=='__main__':
    main()
