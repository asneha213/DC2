#!/usr/bin/env python3
"""Record 300 frozen evaluation sessions for Figures 4 and 5 from the latest checkpoint."""

# Frozen 300-session cache for Figure 5i–n, called by figure5i_n.py.
# Arrays use [session, time, feature] order (scalar signals omit the last axis).
# The wrapper records environmental reward delivery and physically applied speed
# alongside hidden activity. Metadata binds this cache to checkpoint/source hashes.
# Environment replacement is temporary and restored even if evaluation fails.

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import tdas as model

from ._paths import ROOT

SOURCE = ROOT / "results_four_module_hpc_module_only_seed18"
OUT = SOURCE / "figure5_evaluation"


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    checkpoint_path = SOURCE / "checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = model.config_from_checkpoint(checkpoint)
    assert model._cache_matches(checkpoint, cfg), (
        "Checkpoint does not match the current model"
    )
    assert not cfg.lesion_hpc
    cfg.device = "cpu"
    cfg.eval_episodes = 300
    model.DEVICE = torch.device("cpu")
    model.VIS_W, model.VIS_B = model.make_visual_detector_bank(cfg)
    model.set_seed(cfg.seed + 200_000)
    torch.set_num_threads(2)
    visual_dim = cfg.n_visual_feature_units + 2
    networks = [
        model.PredictiveVisHpc(cfg, visual_dim),
        model.BasalGanglia(cfg),
        model.MotorPolicy(cfg, visual_dim),
    ]
    for network, name in zip(networks, ("representation", "bg", "motor")):
        network.load_state_dict(checkpoint[f"{name}_state_dict"])
        network.eval()

    original = model.VariableGainCorridor
    infos, motion = [], []

    class RecordedEnvironment(original):
        def step(self, action):
            moving = self.t >= self.dwell
            result = super().step(action)
            infos.append(result[3])
            motion.append(result[3]["applied_action"] * moving)
            return result

    model.VariableGainCorridor = RecordedEnvironment
    try:
        with torch.no_grad():
            evaluation = model.evaluate(*networks, cfg)
    finally:
        model.VariableGainCorridor = original

    speed = np.stack(motion, axis=1)
    evaluation["speed"] = speed
    evaluation["wheel_distance"] = np.cumsum(
        np.pad(speed[:, :-1], ((0, 0), (1, 0))), axis=1
    )
    delivered = np.stack([info["reward_event"] for info in infos], axis=1)
    evaluation["reward_event"] = np.pad(delivered[:, :-1], ((0, 0), (1, 0)))
    np.testing.assert_array_equal(
        evaluation["reward_event"], evaluation["vis_reward_tag"]
    )
    delay = cfg.D_vb
    np.testing.assert_array_equal(
        evaluation["bg_reward_tag"][:, delay:], evaluation["vis_reward_tag"][:, :-delay]
    )
    evaluation["reward_proximity"] = np.remainder(
        cfg.reward_pos - evaluation["pos"], cfg.corridor_len + cfg.blank_length_cm
    )
    np.savez_compressed(OUT / "evaluation.npz", **evaluation)
    metadata = dict(
        checkpoint=str(checkpoint_path.resolve()),
        checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest(),
        seed=cfg.seed,
        sessions=cfg.eval_episodes,
        horizon=cfg.horizon,
        reward_event_clock="First observation after environmental delivery",
        physically_applied_speed="Actuator output, zero during initial dwell",
    )
    (OUT / "methods.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved {len(evaluation['pos'])} sessions to {OUT}", flush=True)
