from dataclasses import replace
import numpy as np
from four_module_network import predictive_communication as m


def test_coherent_packet_delay_and_repeated_reads(monkeypatch):
    monkeypatch.setattr(m, 'visual_scene', lambda pos,cfg,rng: np.repeat(pos[:,None],cfg.n_visual_feature_units+2,axis=1))
    cfg=m.Config(sensory_delay=6,device='cpu')
    env=m.VariableGainCorridor(2,cfg,123)
    for t in range(1,10):
        env.t[:]=t;env.pos[:]=t;env.visual_reward_tag[:]=t*10;env.sensory_outcome[:]=t*100
        obs=env.observe()
        expected=max(0,t-6)
        np.testing.assert_array_equal(obs['visual'],expected)
        np.testing.assert_array_equal(obs['reward_tag'],expected*10)
        np.testing.assert_array_equal(obs['outcome'],expected*100)
        np.testing.assert_array_equal(obs['position'],t)
        again=env.observe()
        for k in obs: np.testing.assert_array_equal(obs[k],again[k])
    obs=env.reset()
    assert not obs['visual'].any()
    assert len(env._sensory_queue)==6


def test_zero_delay_and_checkpoint_separation(monkeypatch):
    monkeypatch.setattr(m, 'visual_scene', lambda pos,cfg,rng: pos[:,None].copy())
    cfg=m.Config(device='cpu')
    env=m.VariableGainCorridor(1,cfg,123)
    env.pos[:]=42
    assert env.observe()['visual'].item()==42
    signature=m._training_signature(cfg)
    assert 'sensory_delay' not in signature
    assert not m._cache_matches({'training_signature':signature},replace(cfg,sensory_delay=6))


def test_actuator_and_sensory_delays_compose(monkeypatch):
    monkeypatch.setattr(m, 'visual_scene', lambda pos,cfg,rng: np.repeat(pos[:,None],cfg.n_visual_feature_units+2,axis=1))
    cfg=m.Config(sensory_delay=6,actuator_delay=3,random_dwell_max=0,
                 process_noise=0,gain_min=1,gain_max=1,device='cpu')
    env=m.VariableGainCorridor(1,cfg,123)
    for t in range(11):
        obs,*_=env.step(np.array([1.0 if t==0 else 0.0]))
        observation=t+1
        np.testing.assert_array_equal(obs['position'],float(observation>=4))
        np.testing.assert_array_equal(obs['visual'],float(observation>=10))
