from dataclasses import replace
import numpy as np
import pandas as pd
import torch
from four_module_network._support.hpc_input_ablation import training_runtime
from four_module_network._support._delays import scaled_communication_config


def test_pretraining_lesion_stays_silent_and_other_modules_learn(tmp_path):
    m=training_runtime('learned_only')
    cfg=scaled_communication_config(m.Config(device='cpu'),2)
    cfg=replace(cfg,seed=24,lesion_hpc=True,sensory_delay=6,n_envs=2,
                horizon=40,rollout_len=40,updates=2,eval_episodes=4,
                ppo_epochs=1,rep_updates_per_rollout=1,minibatch_size=256,out_dir=str(tmp_path))
    torch.set_num_threads(1);m.DEVICE=torch.device('cpu')
    m.set_seed(cfg.seed);m.VIS_W,m.VIS_B=m.make_visual_detector_bank(cfg)
    rep,bg,motor,cached=m.load_or_train_models(cfg,tmp_path)
    assert not cached
    ev=m.evaluate(rep,bg,motor,cfg)
    assert np.count_nonzero(ev['HPC'])==0
    assert all(np.isfinite(ev[r]).all() and np.count_nonzero(ev[r]) for r in ['VIS','BG','MOTOR'])
    history=pd.read_csv(tmp_path/'bg_motor_training.csv')
    assert (history.rep_hpc_successor_features==0).all()
    ck=torch.load(tmp_path/'checkpoint.pt',map_location='cpu',weights_only=False)
    assert m._cache_matches(ck,cfg)
    assert not m._cache_matches(ck,replace(cfg,lesion_hpc=False))
    state=torch.randn(2,cfg.hpc_hidden)
    for head in (rep.h_to_v,rep.h_to_bg,rep.h_to_motor):
        assert not rep.hpc_message(head,state).count_nonzero()
