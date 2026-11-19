"""Matched-control invariants and production-baseline equivalence."""
from dataclasses import replace

import numpy as np
import torch

from four_module_network import predictive_communication as original
from four_module_network.controls.training import (
    CONDITIONS, build_runtime, evaluate_with_outcomes,
)


def test_matched_initial_weights_and_reconstruction_masks():
    torch.set_num_threads(1)
    states = []
    for condition in CONDITIONS[:4]:
        m = build_runtime(condition)
        m.set_seed(18)
        cfg = m.Config()
        modules = [m.PredictiveVisHpc(cfg, 34), m.BasalGanglia(cfg), m.MotorPolicy(cfg, 34)]
        states.append([{k: v.clone() for k, v in x.state_dict().items()} for x in modules])
    for state in states[1:]:
        for a, b in zip(states[0], state):
            assert a.keys() == b.keys()
            assert all(torch.equal(a[k], b[k]) for k in a)
    m = build_runtime('reconstruction_ec')
    v = torch.randn(2, 180, 34)
    for fn, args in [('future_visual_targets', (v, cfg.visual_horizons)),
                     ('sensory_successor_targets', (v, cfg.hpc_gammas))]:
        target, mask = getattr(m, fn)(*args)
        _, expected_mask = getattr(original, fn)(*args)
        assert torch.equal(mask, expected_mask)
        assert torch.equal(target, v.unsqueeze(2).expand_as(target))


def test_no_ec_zeroes_only_copy_slots_and_raw_message_is_delayed():
    m = build_runtime('prediction_no_ec')
    cfg = m.Config()
    rep = m.PredictiveVisHpc(cfg, 34)
    for cell, index in [(rep.vis_rnn, 34), (rep.hpc_rnn, 0)]:
        x = torch.randn(2, cell.input_size)
        h = torch.randn(2, cell.hidden_size)
        changed = x.clone()
        changed[:, index] += 100
        assert torch.equal(cell(x, h), cell(changed, h))
        ref = torch.nn.GRUCell(cell.input_size, cell.hidden_size)
        ref.load_state_dict(cell.state_dict())
        x[:, index] = 0
        assert torch.equal(cell(x, h), ref(x, h))
    m = build_runtime('raw_delayed')
    rep = m.PredictiveVisHpc(cfg, 34)
    q = m.TensorDelayQueue(cfg.D_vm, (2, len(cfg.visual_horizons), 34), 'cpu')
    inputs = []
    for t in range(10):
        visual = torch.randn(2, 34)
        inputs.append(visual)
        h = rep.vis_rnn(torch.cat([visual, torch.randn(2, 25)], -1), torch.randn(2, cfg.vis_hidden))
        q.push(rep.v_to_motor(h).reshape(2, len(cfg.visual_horizons), 34))
        expected = inputs[t - cfg.D_vm] if t >= cfg.D_vm else torch.zeros_like(visual)
        assert torch.equal(q.delivered(), expected.unsqueeze(1).expand(-1, len(cfg.visual_horizons), -1))
    motor = m.MotorPolicy(cfg, 34)
    obs = torch.randn(2, motor.gru.input_size)
    changed = obs.clone()
    changed[:, motor.visual_width:-2] += 100
    h = torch.randn(2, cfg.motor_hidden)
    for a, b in zip(motor.step(obs, h), motor.step(changed, h)):
        assert torch.equal(a, b)


def test_baseline_training_matches_production_and_all_conditions_reload(tmp_path):
    outputs = []
    torch.set_num_threads(1)
    for i, m in enumerate([original] + [build_runtime(c) for c in CONDITIONS]):
        out = tmp_path / str(i)
        out.mkdir()
        cfg = replace(m.Config(), device='cpu', n_envs=2, horizon=100, rollout_len=100,
                      updates=2, ppo_epochs=1, eval_episodes=2, out_dir=str(out))
        m.DEVICE = torch.device('cpu')
        m.set_seed(cfg.seed)
        m.VIS_W, m.VIS_B = m.make_visual_detector_bank(cfg)
        rep, bg, motor, cached = m.load_or_train_models(cfg, out)
        assert not cached
        ev = evaluate_with_outcomes(m, rep, bg, motor, cfg)
        assert all(np.isfinite(x).all() for x in ev.values())
        restored = m.load_or_train_models(cfg, out)
        assert restored[-1]
        ev2 = evaluate_with_outcomes(m, *restored[:3], cfg)
        for key in ev:
            np.testing.assert_array_equal(ev[key], ev2[key])
        outputs.append(([x.state_dict() for x in (rep, bg, motor)], ev))
    for a, b in zip(outputs[0][0], outputs[1][0]):
        assert a.keys() == b.keys()
        assert all(torch.equal(a[k], b[k]) for k in a)
    for key in outputs[0][1]:
        np.testing.assert_array_equal(outputs[0][1][key], outputs[1][1][key])
