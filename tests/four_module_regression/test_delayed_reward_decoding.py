import json
import numpy as np
import pandas as pd
import torch
from four_module_network._support import figure5m_n_multiseed as f


def test_reward_classifier_uses_physical_outcome_with_sensory_delay(tmp_path,monkeypatch):
    cache=tmp_path/'cache';cache.mkdir()
    ck=tmp_path/'checkpoint.pt'
    torch.save({'config':dict(corridor_len=100,blank_length_cm=20,reward_pos=75,D_vb=6,sensory_delay=6)},ck)
    (cache/'methods.json').write_text(json.dumps({'checkpoint':str(ck)}))
    n,T=12,50
    event=np.zeros((n,T));y=np.arange(n)%2;event[:,10]=y
    vis=np.zeros_like(event);vis[:,16]=y
    bg=np.zeros_like(event);bg[:,22]=y
    distance=np.zeros_like(event);distance[:,10:]=80
    data=dict(distance=distance,reward_event=event,vis_reward_tag=vis,bg_reward_tag=bg)
    data.update({region:np.zeros((n,T,3)) for region in f.dec.REGIONS})
    np.savez(cache/'evaluation.npz',**data)
    def decode(x,labels,sessions,outer):
        np.testing.assert_array_equal(labels,y)
        assert x.shape==(n,63)
        return .1+.8*labels,[]
    monkeypatch.setattr(f.rew,'decode',decode)
    f.reward_panel(cache,tmp_path/'out')
    result=pd.read_csv(tmp_path/'out/summary.csv')
    assert (result.score==1).all()
    assert (result.n_omitted==6).all()
