"""Isolated adapters around the production trainer, with identical rollout clocks."""

import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

CONDITIONS = (
    "prediction_ec",
    "prediction_no_ec",
    "reconstruction_ec",
    "reconstruction_no_ec",
    "raw_delayed",
)
VERSION = 1


def build_runtime(condition):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    name = f"four_module_network.controls._runtime_{condition}"
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "tdas.py"
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    base_rep, base_motor = m.PredictiveVisHpc, m.MotorPolicy
    future_targets, successor_targets = (
        m.future_visual_targets,
        m.sensory_successor_targets,
    )
    signature = m._training_signature
    no_ec = condition.endswith("no_ec") or condition == "raw_delayed"
    raw = condition == "raw_delayed"

    class MaskedGRU(nn.GRUCell):
        def forward(self, inputs, hidden):
            inputs = inputs.clone()
            inputs[..., self.ec_index] = 0
            return super().forward(inputs, hidden)

    class RawVisual(nn.Module):
        def forward(self, inputs, hidden):
            return torch.nn.functional.pad(
                inputs[..., : self.width], (0, hidden.shape[-1] - self.width)
            )

    class RawMessage(nn.Module):
        def forward(self, state):
            return state[..., : self.width].repeat(1, self.copies)

    class Representation(base_rep):
        def __init__(self, cfg, visual_dim):
            super().__init__(cfg, visual_dim)
            if no_ec:
                # Change behavior without recreating weights or consuming RNG.
                for cell, index in ((self.vis_rnn, visual_dim), (self.hpc_rnn, 0)):
                    cell.__class__ = MaskedGRU
                    cell.ec_index = index
            if raw:
                if cfg.vis_hidden < visual_dim:
                    raise ValueError(
                        "Raw observation carrier requires vis_hidden >= visual_dim"
                    )
                self.vis_rnn = RawVisual()
                self.vis_rnn.width = visual_dim
                self.v_to_motor = RawMessage()
                self.v_to_motor.width = visual_dim
                self.v_to_motor.copies = len(cfg.visual_horizons)

    class Motor(base_motor):
        def step(self, obs, hidden):
            if raw:
                obs = obs.clone()
                # Preserve raw visual channels and the two local command scalars.
                obs[..., self.visual_width : -2] = 0
            return super().step(obs, hidden)

        def __init__(self, cfg, visual_dim):
            super().__init__(cfg, visual_dim)
            self.visual_width = len(cfg.visual_horizons) * visual_dim

    def reconstruction_visual(visual, horizons):
        _, mask = future_targets(visual, horizons)
        return visual.detach().unsqueeze(2).expand(-1, -1, len(horizons), -1), mask

    def reconstruction_hpc(received, gammas, max_missing_future_mass=0.20):
        _, mask = successor_targets(received, gammas, max_missing_future_mass)
        return received.detach().unsqueeze(2).expand(-1, -1, len(gammas), -1), mask

    if condition.startswith("reconstruction") or raw:
        m.future_visual_targets = reconstruction_visual
        m.sensory_successor_targets = reconstruction_hpc
    m.PredictiveVisHpc, m.MotorPolicy = Representation, Motor
    m._training_signature = lambda cfg: {
        **signature(cfg),
        "control_condition": condition,
        "control_version": VERSION,
    }
    return m


def evaluate_with_outcomes(m, rep, bg, motor, cfg):
    """Record every environment transition, including the final evaluation step."""
    import numpy as np

    base_env = m.VariableGainCorridor
    records = []

    class RecordingEnvironment(base_env):
        def step(self, action):
            obs, reward, done, info = super().step(action)
            records.append({"environment_reward": reward.copy(), **info})
            return obs, reward, done, info

    m.VariableGainCorridor = RecordingEnvironment
    try:
        with torch.no_grad():
            ev = m.evaluate(rep, bg, motor, cfg)
    finally:
        m.VariableGainCorridor = base_env
    for key in (
        "environment_reward",
        "dx",
        "applied_action",
        "reward_site_crossing",
        "reward_event",
        "distance",
        "end_crossed",
    ):
        ev["transition_" + key] = np.stack([r[key] for r in records], axis=1)
    return ev
