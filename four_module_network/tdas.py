#!/usr/bin/env python3
"""Four-module variant with HPC learning exclusively from delivered module messages.

Based on predictive_context_multitimescale_sensory_successor_joint.py.
HPC receives delayed MOTOR commands and VIS packets (learned context plus a
fixed sensory encoding). Its successor targets use future received VIS sensory
features on the receiver clock, detached from gradients. No raw observation,
position, gain, actual velocity, reward, or environment label enters HPC's
local loss or recurrent update. Future messages are offline teaching signals,
never forward inputs. Initial empty queue slots are excluded from supervision.
This is sensory successor learning, not a claim of emergent grid coordinates.


Every policy rollout supplies all four learning objectives. BG and PPO updates
use the collected sender states; VIS/HPC are then replayed with full sequence
backpropagation on those same observations. No exploratory pretraining or
representation freezing. Receiver-specific optimizers retain local learning
boundaries, including detached sender states at both VIS-to-HPC and HPC-to-VIS boundaries.
This is concurrent learning across modules, not a single global PPO gradient
through the whole network. Sensory successor targets never use position.
"""

# Reading map: Config -> corridor environment -> delay queues -> module classes
# -> local targets/losses -> rollout and PPO -> joint training -> evaluation.
# VIS = visual, HPC = hippocampal, BG = basal ganglia, MOTOR = motor policy.
# Each module learns locally; receiver objectives train incoming communication
# heads while gradients stop at the sending module’s recurrent state.
# Communication delays count discrete simulation steps, not seconds. BOLD time
# conversion is a separate analysis assumption in _bold.py.
# Run: python -m four_module_network.tdas --help

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# Configuration
# ============================================================


# All task, architecture, optimizer and analysis defaults live here.
# Checkpoint signatures below distinguish training settings from plot-only choices.
@dataclass
class Config:
    seed: int = 18
    sensory_channel_dim: int = 12
    sensory_projection_seed: int = 314159
    lesion_hpc: bool = (
        False  # silence HPC and all its outgoing messages throughout training
    )
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Corridor / task
    corridor_len: float = 100.0
    blank_length_cm: float = 20.0
    reward_pos: float = 75.0
    reward_probability: float = 0.85  # independent delivery probability per crossing
    reward_delivery_max_speed: float | None = (
        None  # optional applied-speed eligibility gate
    )
    gain_min: float = 0.5
    gain_max: float = 1.5
    horizon: int = 180
    random_dwell_max: int = 10

    # Repeating landmarks: A-B-A-B-A, 20 cm spacing, 40 cm identity repeat
    A_positions: Tuple[float, ...] = (10.0, 50.0, 90.0)
    B_positions: Tuple[float, ...] = (30.0, 70.0)
    motif_length: float = 40.0

    # Visual front end (matches successful VIS-HPC logic)
    n_visual_feature_units: int = 32
    visibility_length_cm: float = 18.0
    size_offset_cm: float = 3.0
    visual_noise: float = 0.02

    # Motor / plant
    action_max: float = 1.45
    actuator_delay: int = 3
    sensory_delay: int = 0  # Environment frame -> VIS; historical checkpoints used 0.
    disconnect_hpc_motor: bool = False  # Remove both direct HPC<->MOTOR channels.
    process_noise: float = 0.01

    # Reward is a one-shot event encountered during traversal, not an absorbing goal.
    # The animal should slow while crossing the reward site, then continue to 100 cm.
    #
    # FIX: the old split (cross_bonus=1.50 guaranteed regardless of speed,
    # slow_bonus=0.75 conditional) meant the agent could bank 67% of the total
    # crossing reward just by blowing through at full speed, and reward_slow_speed
    # was so narrow (0.32) that at the policy's actual operating speeds (~0.8-1.2)
    # slow_quality was numerically ~0 -- i.e. no usable gradient toward slowing
    # down existed anywhere near the speeds the policy was actually sampling.
    # Now: most of the crossing reward is conditional on being slow, and the
    # Gaussian is wide enough to have real gradient in the 0.3-1.2 range.
    # Local MOTOR/task reward for locomotion. Faster movement is rewarded up to
    # a preferred-speed threshold; speed above that threshold is penalized.
    # This makes continued traversal intrinsically valuable without requiring
    # BG to signal corridor termination or progress.
    progress_reward: float = 0.0  # deprecated; retained only for legacy config loading
    movement_reward_coef: float = (
        0.060  # reward per unit of physically applied velocity
    )
    speed_threshold: float = 1.00  # speeds above this incur a local penalty
    overspeed_penalty_coef: float = 0.18  # quadratic penalty above speed_threshold
    reward_cross_bonus: float = 0.60  # was 1.50 (now mostly unconditional "floor")
    reward_slow_bonus: float = (
        1.65  # was 0.75 (now the dominant, speed-conditional term)
    )
    reward_slow_speed: float = (
        0.65  # was 0.32 (widened so gradient exists at typical speeds)
    )
    end_bonus: float = 0.00  # movement reward, not an end signal, drives traversal
    timeout_penalty: float = 1.50
    step_cost: float = 0.0025
    control_cost: float = 0.004
    accel_cost: float = 0.018
    jerk_cost: float = 0.010

    # Communication delays
    D_mv: int = 2  # MOTOR -> VIS queue; effective issued-command delay = 1 + D_mv
    D_mh: int = 2  # MOTOR -> HPC queue; effective issued-command delay = 1 + D_mh
    D_vh: int = 4  # VIS -> HPC
    D_hv: int = 4  # HPC -> VIS
    D_vb: int = 3  # VIS -> BG: compressed state + innate reward tag
    D_vm: int = 3  # VIS -> MOTOR
    D_hm: int = 3  # HPC -> MOTOR (small spatial-context bottleneck)
    D_hb: int = 3  # HPC -> BG (predictive spatial context)
    D_bm: int = 2  # BG -> MOTOR (predictive reward/value context)

    # Networks
    vis_hidden: int = 72
    hpc_hidden: int = 72
    motor_hidden: int = 64
    bg_hidden: int = 64
    comm_dim: int = 24
    motor_context_dim: int = 8
    vis_bg_context_dim: int = 8
    bg_motor_context_dim: int = 8
    bg_reward_basis_dim: int = 24
    delta_v_max: float = 0.18  # deprecated compatibility field; policy outputs velocity

    visual_horizons: Tuple[int, ...] = (1, 5, 12, 24)
    hpc_gammas: Tuple[float, ...] = (0.80, 0.90, 0.95, 0.98)
    # Mask targets with >20% discounted mass beyond the recorded trajectory.
    hpc_max_missing_future_mass: float = 0.20
    bg_target_rule: str = "legacy_unmasked_v3"
    bg_max_missing_future_mass: float = 0.20
    bg_value_gammas: Tuple[float, ...] = (0.50, 0.80, 0.95, 0.99)
    bg_reward_horizons: Tuple[int, ...] = (5, 12, 24)

    # Online representation updates on each policy rollout
    rep_batch_size: int = 48
    rep_updates_per_rollout: int = 2
    rep_lr: float = 3e-4
    rep_weight_decay: float = 2e-5
    w_vis: float = 1.0
    w_hpc: float = 1.0
    # Deprecated compatibility fields: no separate communication-target losses.
    # VIS->MOTOR is a PPO-trained message, not the VIS forecasting head.
    w_context: float = 0.0
    w_vis_motor_comm: float = 0.0
    w_hpc_motor_comm: float = 0.0
    w_activity: float = 1e-4

    # Joint learning: MOTOR PPO alongside sensory and BG losses
    n_envs: int = 40
    updates: int = 1200
    rollout_len: int = 180
    ppo_epochs: int = 4
    minibatch_size: int = 1024
    lr_motor: float = 3e-4
    lr_bg: float = 3e-4
    lr_comm_motor: float = 2e-4
    lr_comm_bg: float = 2e-4
    # BG representation learning: preserve a high-dimensional reward-weighted
    # version of the incoming HPC/VIS context before collapsing to scalar value.
    #
    # FIX: basis_loss (a pure reconstruction/regularization term) was weighted
    # 5x higher than event_loss, even though event_loss is the *only* signal
    # that trains bg_events -> bg_imminence -> the vigor-shaping penalty that
    # is supposed to teach MOTOR to decelerate. The shared reward_basis_head
    # was being optimized almost entirely for reconstruction, so bg_imminence
    # likely wasn't spatially localized around the reward site. Rebalanced so
    # the event head gets a real training signal, and raised the vigor coef
    # now that it should actually carry useful, localized information.
    bg_basis_loss_coef: float = 0.30  # was 1.0
    bg_value_loss_coef: float = 0.55
    bg_event_loss_coef: float = 0.55  # was 0.20
    bg_comm_loss_coef: float = 0.0  # deprecated compatibility field
    # Dense MOTOR credit from learned BG reward imminence; no position input.
    bg_vigor_shaping_coef: float = 0.22  # was 0.12
    bg_imminence_temperature: float = 1.0
    gamma_rl: float = 0.985
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    entropy_coef: float = 0.002
    value_coef: float = 0.5
    max_grad_norm: float = 1.0

    # Evaluation
    eval_episodes: int = 300
    n_pos_bins: int = 40
    reliability_threshold: float = 0.15
    localized_halfmax_width_cm: float = 30.0
    ramp_abs_corr_threshold: float = 0.75
    edge_bins_for_flag: int = 2

    # Training cache / plotting workflow
    # By default, rerunning the script reloads the trained VIS-HPC and MOTOR
    # networks from checkpoint.pt and goes straight to evaluation + plotting.
    # Set force_retrain=True only when you intentionally want to retrain.
    reuse_cached_training: bool = True
    force_retrain: bool = False

    out_dir: str = "results_four_module_hpc_module_only_seed18"

    def __post_init__(self):
        # These recurrent edges are read before their sender updates. A zero-delay
        # reciprocal edge would need a different within-step update convention.
        for name in ("D_mv", "D_mh", "D_vh", "D_hv"):
            if getattr(self, name) < 1:
                raise ValueError(
                    f"{name} must be positive for the recurrent update order"
                )
        for name in (
            "progress_reward",
            "w_context",
            "w_vis_motor_comm",
            "w_hpc_motor_comm",
            "bg_comm_loss_coef",
        ):
            if getattr(self, name) != 0:
                raise ValueError(
                    f"{name} is deprecated and has no objective in this model"
                )


CFG = Config()
DEVICE = torch.device(CFG.device)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ten(x):
    return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)


# ============================================================
# Landmark-driven visual renderer
# ============================================================

N_BASE_SCENE_FEATURES = 12


# Build the reproducible visual feature bank used to encode the corridor scene.
def make_visual_detector_bank(cfg: Config):
    rng = np.random.default_rng(cfg.seed + 12345)
    W = rng.normal(
        0.0,
        0.7,
        size=(cfg.n_visual_feature_units, N_BASE_SCENE_FEATURES),
    ).astype(np.float32)
    b = rng.normal(-0.25, 0.20, size=(cfg.n_visual_feature_units,)).astype(np.float32)
    return W, b


VIS_W, VIS_B = make_visual_detector_bank(CFG)


def nearest_signed_distance(position, landmark_positions):
    p = np.asarray(position, dtype=np.float32)
    lm = np.asarray(landmark_positions, dtype=np.float32)
    d = lm[None, :] - p[..., None]
    idx = np.argmin(np.abs(d), axis=-1)
    return np.take_along_axis(d, idx[..., None], axis=-1)[..., 0]


def landmark_sensory_features(signed_distance, cfg: Config):
    d = np.asarray(signed_distance, dtype=np.float32)
    ad = np.abs(d)
    visibility = np.exp(-ad / cfg.visibility_length_cm).astype(np.float32)
    apparent_size = (1.0 / (1.0 + ad / cfg.size_offset_cm)).astype(np.float32)
    bearing = np.tanh(d / 8.0).astype(np.float32)
    return np.stack(
        [
            visibility,
            apparent_size,
            bearing,
            visibility * apparent_size,
            visibility * np.maximum(bearing, 0.0),
            visibility * np.maximum(-bearing, 0.0),
        ],
        axis=-1,
    ).astype(np.float32)


def visual_scene(position, cfg: Config, rng=None):
    """Gradual A/B landmark visual code; no explicit absolute-position channel."""
    p = np.remainder(
        np.asarray(position, dtype=np.float32), cfg.corridor_len + cfg.blank_length_cm
    )
    inside = p < cfg.corridor_len

    dA = nearest_signed_distance(p, cfg.A_positions)
    dB = nearest_signed_distance(p, cfg.B_positions)
    base = np.concatenate(
        [
            landmark_sensory_features(dA, cfg),
            landmark_sensory_features(dB, cfg),
        ],
        axis=-1,
    )

    drive = base @ VIS_W.T + VIS_B
    feat = np.log1p(np.exp(np.clip(drive, -20.0, 20.0))).astype(np.float32)
    feat = feat / (1.0 + feat)
    feat[~inside] = 0.0

    out = np.zeros(p.shape + (cfg.n_visual_feature_units + 2,), dtype=np.float32)
    out[..., : cfg.n_visual_feature_units] = feat
    out[..., cfg.n_visual_feature_units] = inside.astype(np.float32)
    out[..., cfg.n_visual_feature_units + 1] = (~inside).astype(np.float32)

    if rng is not None and cfg.visual_noise > 0:
        noise = rng.normal(
            0.0,
            cfg.visual_noise,
            size=out[..., : cfg.n_visual_feature_units].shape,
        ).astype(np.float32)
        out[..., : cfg.n_visual_feature_units] = np.clip(
            out[..., : cfg.n_visual_feature_units] + noise, 0.0, None
        )
    return out


# ============================================================
# Variable-gain corridor environment
# ============================================================


# Vectorized repeated-lap navigation with delayed action, hidden movement gain,
# and stochastic reward delivery. Lap boundaries do not reset recurrent state.
class VariableGainCorridor:
    def __init__(self, n_envs: int, cfg: Config, seed: int):
        self.n = n_envs
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        # Separate stream: omissions do not change environmental noise/gain draws.
        self.reward_rng = np.random.default_rng(np.random.SeedSequence([seed, 8501]))
        self.reset()

    @property
    def visual_dim(self):
        return self.cfg.n_visual_feature_units + 2

    def reset(self):
        c = self.cfg
        if not 0.0 <= c.reward_probability <= 1.0:
            raise ValueError("reward_probability must be in [0, 1]")
        if c.reward_delivery_max_speed is not None and (
            not np.isfinite(c.reward_delivery_max_speed)
            or c.reward_delivery_max_speed < 0
        ):
            raise ValueError("reward_delivery_max_speed must be finite and nonnegative")
        if c.blank_length_cm <= 0:
            raise ValueError("blank_length_cm must be positive")
        self.distance = np.zeros(self.n, dtype=np.float32)
        self.lap_count = np.zeros(self.n, dtype=np.int64)
        self.reward_count = np.zeros(self.n, dtype=np.int64)
        self.reward_opportunity_count = np.zeros(self.n, dtype=np.int64)
        self.pos = np.zeros(self.n, dtype=np.float32)
        self.t = np.zeros(self.n, dtype=np.int64)
        self.gain = self.rng.uniform(c.gain_min, c.gain_max, size=self.n).astype(
            np.float32
        )
        self.dwell = self.rng.integers(0, c.random_dwell_max + 1, size=self.n)
        self.prev_action = np.zeros(self.n, dtype=np.float32)
        self.prev_accel = np.zeros(self.n, dtype=np.float32)
        self.reward_crossed = np.zeros(self.n, dtype=bool)
        self.visual_reward_tag = np.zeros(self.n, dtype=np.float32)
        self.sensory_outcome = np.zeros(self.n, dtype=np.float32)
        self.end_crossed = np.zeros(self.n, dtype=bool)
        self.action_q = deque(
            [np.zeros(self.n, dtype=np.float32) for _ in range(c.actuator_delay + 1)],
            maxlen=c.actuator_delay + 1,
        )
        if int(c.sensory_delay) != c.sensory_delay or c.sensory_delay < 0:
            raise ValueError("sensory_delay must be a nonnegative integer")
        self._sensory_tick = None
        self._sensory_queue = deque(
            [
                dict(
                    visual=np.zeros((self.n, self.visual_dim), dtype=np.float32),
                    reward_tag=np.zeros(self.n, dtype=np.float32),
                    outcome=np.zeros(self.n, dtype=np.float32),
                )
                for _ in range(c.sensory_delay)
            ]
        )
        return self.observe()

    def observe(self):
        tick = int(self.t[0])
        if not self.cfg.sensory_delay or self._sensory_tick != tick:
            packet = {
                "visual": visual_scene(self.pos, self.cfg, self.rng),
                # Innately recognized reward cue, paired with this post-step frame.
                # A dedicated VIS message field, not an absolute-position input.
                "reward_tag": self.visual_reward_tag.copy(),
                "outcome": self.sensory_outcome.copy(),
            }
            if self.cfg.sensory_delay:
                self._sensory_queue.append(packet)
                packet = self._sensory_queue.popleft()
            self._sensory_packet = packet
            self._sensory_tick = tick
        # Re-reading an observation must not advance the transport queue.
        # Physical metadata remains current for rewards and offline analysis.
        return {
            **{k: v.copy() for k, v in self._sensory_packet.items()},
            "position": self.pos.copy(),
            "distance": self.distance.copy(),
            "lap_count": self.lap_count.copy(),
            "gain": self.gain.copy(),
        }

    def step(self, chosen_action):
        c = self.cfg
        a = np.clip(np.asarray(chosen_action, dtype=np.float32), 0.0, c.action_max)
        self.action_q.append(a.copy())
        applied = self.action_q[0].copy()

        moving = self.t >= self.dwell
        applied_motion = applied * moving.astype(np.float32)
        dx = self.gain * applied_motion
        dx += self.rng.normal(0.0, c.process_noise, size=self.n).astype(np.float32)
        dx = np.clip(dx, 0.0, None)

        old_distance = self.distance.copy()
        lap_length = c.corridor_len + c.blank_length_cm
        self.distance += dx
        old_laps = self.lap_count.copy()
        self.lap_count = np.floor(self.distance / lap_length).astype(np.int64)
        self.pos = np.remainder(self.distance, lap_length).astype(np.float32)
        self.t += 1

        # ------------------------------------------------------------
        # Traversal reward structure
        # ------------------------------------------------------------
        # Crucial design choice: reward at 75 cm is a ONE-SHOT crossing event,
        # not a reward for occupying the reward zone. Therefore stopping at the
        # reward site forever is never optimal.
        accel = a - self.prev_action
        jerk = accel - self.prev_accel
        # Local MOTOR/task shaping. Reward actual physical movement, with a
        # soft speed limit. Below the threshold, more velocity is better; above
        # it, a quadratic overspeed cost increasingly dominates. BG is not
        # involved in either term.
        movement_reward = c.movement_reward_coef * applied_motion
        overspeed = np.maximum(applied_motion - c.speed_threshold, 0.0)
        overspeed_penalty = c.overspeed_penalty_coef * (overspeed**2)

        reward = (
            movement_reward
            - overspeed_penalty
            - c.control_cost * (a**2)
            - c.accel_cost * (accel**2)
            - c.jerk_cost * (jerk**2)
            - c.step_cost
        ).astype(np.float32)

        # Count absolute-distance threshold crossings, including after lap wraps.
        n_rewards = (
            np.floor((self.distance - c.reward_pos) / lap_length)
            - np.floor((old_distance - c.reward_pos) / lap_length)
        ).astype(np.int64)
        crossed_reward = n_rewards > 0
        self.reward_opportunity_count += n_rewards
        # One independent draw per site crossing, not per frame in the reward zone.
        # With the default speed limits at most one crossing occurs per step.
        n_delivered = self.reward_rng.binomial(n_rewards, c.reward_probability)
        if c.reward_delivery_max_speed is not None:
            n_delivered = n_delivered * (applied_motion <= c.reward_delivery_max_speed)
        delivered = n_delivered > 0
        self.reward_count += n_delivered
        self.visual_reward_tag = delivered.astype(np.float32)
        if np.any(delivered):
            # Both reward bonuses are contingent on actual delivery.
            # Slower crossing gets an additional bonus, encouraging a local
            # deceleration without making zero velocity an absorbing solution.
            slow_quality = np.exp(
                -0.5 * (applied / max(c.reward_slow_speed, 1e-6)) ** 2
            ).astype(np.float32)
            reward[delivered] += n_delivered[delivered] * (
                c.reward_cross_bonus + c.reward_slow_bonus * slow_quality[delivered]
            )
        self.reward_crossed = self.pos >= c.reward_pos

        n_ends = (
            np.floor((self.distance - c.corridor_len) / lap_length)
            - np.floor((old_distance - c.corridor_len) / lap_length)
        ).astype(np.int64)
        reached_end = n_ends > 0
        reward += n_ends * c.end_bonus
        self.end_crossed |= reached_end

        # A lap boundary is NOT terminal. Retain the original session timeout
        # and penalty for failing to reach the first corridor end.
        done = self.t >= c.horizon
        timed_out_before_end = done & (~self.end_crossed)
        reward[timed_out_before_end] -= c.timeout_penalty
        # External/physical reward is available only as a post-step sensory outcome.
        # Locally known command, acceleration, jerk and step costs are excluded.
        local_cost = (
            c.control_cost * a**2
            + c.accel_cost * accel**2
            + c.jerk_cost * jerk**2
            + c.step_cost
        )
        # Only delivered reward-site magnitude is relayed through VIS -> BG -> MOTOR.
        # Movement, overspeed and timeout are immediate PPO terms instead.
        immediate_physical = (
            movement_reward
            - overspeed_penalty
            - c.timeout_penalty * timed_out_before_end.astype(np.float32)
        )
        self.sensory_outcome = (reward + local_cost - immediate_physical).astype(
            np.float32
        )
        self.prev_accel = accel.copy()
        self.prev_action = a.copy()
        return (
            self.observe(),
            reward,
            done.copy(),
            {
                "dx": dx.copy(),
                "distance": self.distance.copy(),
                "lap_count": self.lap_count.copy(),
                "lap_completed": (self.lap_count > old_laps),
                "reward_count": self.reward_count.copy(),
                "gain": self.gain.copy(),
                "position": self.pos.copy(),
                "applied_action": applied.copy(),
                "accel": accel.copy(),
                "jerk": jerk.copy(),
                "movement_reward": movement_reward.copy(),
                "overspeed_penalty": overspeed_penalty.copy(),
                "timeout_penalty_applied": (
                    c.timeout_penalty * timed_out_before_end.astype(np.float32)
                ).copy(),
                "reward_crossed": self.reward_crossed.copy(),
                "reward_site_crossing": crossed_reward.astype(np.float32),
                "reward_event": delivered.astype(np.float32),
                "reward_omitted": (n_rewards > n_delivered).astype(np.float32),
                "reward_opportunity_count": self.reward_opportunity_count.copy(),
                "end_crossed": self.end_crossed.copy(),
            },
        )


# ============================================================
# Differentiable delayed-message queue
# ============================================================


# Explicit transport delay: read the arriving packet before inserting a new one.
# Zero-filled startup slots represent messages that have not yet arrived.
class TensorDelayQueue:
    def __init__(self, delay: int, shape, device):
        if int(delay) != delay or delay < 0:
            raise ValueError("Delay must be a nonnegative integer")
        self.delay = int(delay)
        self.shape = tuple(shape)
        self.device = device
        self.reset()

    def reset(self):
        self._delivered = torch.zeros(*self.shape, device=self.device)
        self.q = deque(
            [
                torch.zeros(*self.shape, device=self.device)
                for _ in range(max(1, self.delay))
            ],
            maxlen=max(1, self.delay),
        )

    def current(self):
        """Read before push: arrival at this step for positive delays."""
        return self.q[0]

    def delivered(self):
        """Read after push: the same step's arrival, with exactly D-step delay.

        After pushing x[t], this returns x[t-D] (or zeros before t=D).
        For D=0 it returns x[t]. Never use current() for a post-push read.
        """
        return self._delivered

    def push(self, x):
        self._delivered = self.q[0] if self.delay > 0 else x
        if self.delay == 0:
            self.q[0] = x
        else:
            self.q.append(x)

    def detach_all(self):
        self._delivered = self._delivered.detach()
        self.q = deque([x.detach() for x in self.q], maxlen=self.q.maxlen)


# ============================================================
# VIS-HPC representation system
# ============================================================


# Joint container for VIS/HPC recurrent modules and their communication heads.
# A shared container does not imply a shared global training objective.
class PredictiveVisHpc(nn.Module):
    """VIS/HPC local predictors connected by physically delayed learned messages.

    v_to_h and h_to_v have no separate communication target.  They are trained
    only because their delayed outputs affect the receiver's own local loss.
    """

    def __init__(self, cfg: Config, visual_dim: int):
        super().__init__()
        self.cfg = cfg
        self.visual_dim = visual_dim
        H = len(cfg.visual_horizons)
        S = len(cfg.hpc_gammas)
        if not 1 <= cfg.sensory_channel_dim <= visual_dim:
            raise ValueError("sensory_channel_dim must be between 1 and visual_dim")
        generator = torch.Generator(device="cpu").manual_seed(
            cfg.sensory_projection_seed
        )
        projection, _ = torch.linalg.qr(
            torch.randn(visual_dim, cfg.sensory_channel_dim, generator=generator),
            mode="reduced",
        )
        self.register_buffer("fixed_sensory_projection", projection)
        self.vis_hpc_width = cfg.comm_dim + cfg.sensory_channel_dim

        self.vis_rnn = nn.GRUCell(visual_dim + 1 + cfg.comm_dim, cfg.vis_hidden)
        self.hpc_rnn = nn.GRUCell(1 + self.vis_hpc_width, cfg.hpc_hidden)

        self.vis_head = nn.Sequential(
            nn.Linear(cfg.vis_hidden, cfg.vis_hidden),
            nn.Tanh(),
            nn.Linear(cfg.vis_hidden, H * visual_dim),
        )
        self.successor_feature_head = nn.Sequential(
            nn.Linear(cfg.hpc_hidden, cfg.hpc_hidden),
            nn.Tanh(),
            nn.Linear(cfg.hpc_hidden, S * cfg.sensory_channel_dim),
        )

        self.v_to_h = nn.Sequential(
            nn.Linear(cfg.vis_hidden, cfg.vis_hidden // 2),
            nn.Tanh(),
            nn.Linear(cfg.vis_hidden // 2, cfg.comm_dim),
            nn.Tanh(),
        )
        self.h_to_v = nn.Sequential(
            nn.Linear(cfg.hpc_hidden, cfg.hpc_hidden // 2),
            nn.Tanh(),
            nn.Linear(cfg.hpc_hidden // 2, cfg.comm_dim),
            nn.Tanh(),
        )
        self.h_to_motor = nn.Sequential(
            nn.Linear(cfg.hpc_hidden, cfg.hpc_hidden // 2),
            nn.Tanh(),
            nn.Linear(cfg.hpc_hidden // 2, cfg.motor_context_dim),
            nn.Tanh(),
        )
        self.h_to_bg = nn.Sequential(
            nn.Linear(cfg.hpc_hidden, cfg.hpc_hidden // 2),
            nn.Tanh(),
            nn.Linear(cfg.hpc_hidden // 2, cfg.comm_dim),
            nn.Tanh(),
        )
        self.v_to_bg = nn.Sequential(
            nn.Linear(cfg.vis_hidden, cfg.vis_hidden // 2),
            nn.Tanh(),
            nn.Linear(cfg.vis_hidden // 2, cfg.vis_bg_context_dim),
            nn.Tanh(),
        )
        self.v_to_motor = nn.Sequential(
            nn.Linear(cfg.vis_hidden, cfg.vis_hidden),
            nn.Tanh(),
            nn.Linear(cfg.vis_hidden, H * visual_dim),
        )

    def sensory_message(self, visual):
        """VIS-owned fixed features: a stable target that cannot learn to collapse."""
        return torch.tanh(visual @ self.fixed_sensory_projection)

    def vis_hpc_packet(self, h_vis, visual):
        return torch.cat(
            [self.v_to_h(h_vis.detach()), self.sensory_message(visual).detach()], -1
        )

    def hpc_step(self, motor_message, vis_packet, state):
        """HPC boundary: only physically delivered module messages and local state."""
        if self.cfg.lesion_hpc:
            return torch.zeros_like(state)
        if self.cfg.disconnect_hpc_motor:
            motor_message = motor_message * 0.0
        return self.hpc_rnn(torch.cat([motor_message, vis_packet], -1), state)

    def hpc_message(self, head, state):
        """Mask after the head so biases cannot restore a lesioned pathway."""
        message = head(state)
        disconnected = self.cfg.disconnect_hpc_motor and head is self.h_to_motor
        return message * 0.0 if self.cfg.lesion_hpc or disconnected else message

    def forward_sequence(self, visual, wheel_action):
        c = self.cfg
        B, T, V = visual.shape
        hV = torch.zeros(B, c.vis_hidden, device=visual.device)
        hH = torch.zeros(B, c.hpc_hidden, device=visual.device)

        q_mv = TensorDelayQueue(c.D_mv, (B, 1), visual.device)
        q_mh = TensorDelayQueue(c.D_mh, (B, 1), visual.device)
        q_vh = TensorDelayQueue(c.D_vh, (B, self.vis_hpc_width), visual.device)
        q_hv = TensorDelayQueue(c.D_hv, (B, c.comm_dim), visual.device)

        out = {
            k: []
            for k in [
                "h_vis",
                "h_hpc",
                "vis_pred",
                "successor_feature_pred",
                "emit_vh",
                "emit_hv",
                "received_sensory",
            ]
        }

        for t in range(T):
            mv, mh = q_mv.current(), q_mh.current()
            vh, hv = q_vh.current(), q_hv.current()

            hV = self.vis_rnn(torch.cat([visual[:, t], mv, hv], -1), hV)
            hH = self.hpc_step(mh, vh, hH)

            vp = self.vis_head(hV).view(B, len(c.visual_horizons), V)
            sp = self.successor_feature_head(hH).view(
                B, len(c.hpc_gammas), c.sensory_channel_dim
            )
            # Train the sender head from HPC loss without updating VIS recurrence.
            evh = self.vis_hpc_packet(hV, visual[:, t])
            ehv = self.hpc_message(self.h_to_v, hH.detach())

            # Only the physical queue specifies delay.
            q_vh.push(evh)
            q_hv.push(ehv)
            q_mv.push(wheel_action[:, t])
            q_mh.push(wheel_action[:, t])

            out["h_vis"].append(hV)
            out["h_hpc"].append(hH)
            out["vis_pred"].append(vp)
            out["successor_feature_pred"].append(sp)
            out["received_sensory"].append(vh[:, c.comm_dim :].detach())
            out["emit_vh"].append(evh)
            out["emit_hv"].append(ehv)

        return {k: torch.stack(v, 1) for k, v in out.items()}


# ============================================================
# BASAL GANGLIA: recurrent reward expectation
# ============================================================


# Package learned VIS context with the reward tag for delayed delivery to BG.
class VisBgChannel:
    """One queue keeps VIS features, innate tag and source state synchronized.

    A packet emitted at observation t arrives at t + D_vb, including D_vb=0.
    Source state/validity are training bookkeeping, never inputs to BG.
    The tag bypasses learned compression so its reward meaning cannot change.
    """

    def __init__(self, cfg, batch_size, device):
        if cfg.D_vb < 0:
            raise ValueError("D_vb must be nonnegative")
        self.cfg = cfg
        self.queue = TensorDelayQueue(
            cfg.D_vb,
            (batch_size, cfg.vis_bg_context_dim + 2 + cfg.vis_hidden + 1),
            device,
        )

    @torch.no_grad()
    def step(self, rep, h_vis, reward_tag, outcome=None, valid=True):
        tag = reward_tag.reshape(-1, 1).to(h_vis)
        outcome = (
            torch.zeros_like(tag)
            if outcome is None
            else outcome.reshape(-1, 1).to(h_vis)
        )
        packet = torch.cat(
            [rep.v_to_bg(h_vis), tag, outcome, h_vis.detach(), torch.ones_like(tag)], -1
        )
        if not valid:
            packet = torch.zeros_like(packet)
        arrived = packet if self.cfg.D_vb == 0 else self.queue.current()
        self.queue.push(packet)
        return torch.split(
            arrived, [self.cfg.vis_bg_context_dim, 1, 1, self.cfg.vis_hidden, 1], -1
        )

    def drain(self, rep, final_h_vis, final_tag):
        """Receive terminal observation and in-flight tags before ending the trial.

        These extra communication ticks have no actions/rewards. They preserve
        late reward teaching signals without leaking them into the next trial.
        """
        tags = [self.step(rep, final_h_vis, final_tag)[1][:, 0]]
        for _ in range(self.cfg.D_vb):
            tags.append(
                self.step(rep, final_h_vis, torch.zeros_like(final_tag), valid=False)[
                    1
                ][:, 0]
            )
        return torch.stack(tags)

    def reset(self):
        self.queue.reset()


# Predict future received reward tags from delayed VIS/HPC messages.
class BasalGanglia(nn.Module):
    """BG integrates HPC context and delayed compressed VIS state + reward tag.

    The tag has fixed reward meaning and supplies the local teaching signal.
    No physical position or undelayed environment event is supplied to BG.
    VIS->BG compression learns through BG's receiver losses, just like HPC->BG.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # Learned global reward relevance over the HPC communication basis.
        # softplus + mean normalization prevents the trivial all-zero gate while
        # still letting reward learning emphasize some spatial dimensions more.
        self.raw_reward_weights = nn.Parameter(torch.zeros(cfg.comm_dim))

        self.gru = nn.GRUCell(cfg.comm_dim + cfg.vis_bg_context_dim + 1, cfg.bg_hidden)

        # Explicit high-dimensional BG reward-weighted representation.  This is
        # the layer we want to retain spatial structure before scalar valuation.
        self.reward_basis_head = nn.Sequential(
            nn.Linear(cfg.bg_hidden, cfg.bg_hidden),
            nn.Tanh(),
            nn.Linear(cfg.bg_hidden, cfg.bg_reward_basis_dim),
            nn.Tanh(),
        )

        # Reconstruct the combined HPC/VIS context, excluding the innate tag.
        # This target is a sensory representation, not a position/reward label.
        self.target_basis_projection = nn.Sequential(
            nn.Linear(cfg.comm_dim + cfg.vis_bg_context_dim, cfg.bg_reward_basis_dim),
            nn.Tanh(),
        )
        # Fixed random target map; detach in update_bg also blocks gradients
        # into the incoming context. Keep parameters registered for checkpoints.
        self.target_basis_projection.requires_grad_(False)

        # Value/event heads read the distributed reward basis, not raw h_BG.
        self.value_head = nn.Sequential(
            nn.Linear(cfg.bg_reward_basis_dim, cfg.bg_reward_basis_dim),
            nn.Tanh(),
            nn.Linear(cfg.bg_reward_basis_dim, len(cfg.bg_value_gammas)),
        )
        self.event_head = nn.Sequential(
            nn.Linear(cfg.bg_reward_basis_dim, cfg.bg_reward_basis_dim // 2),
            nn.Tanh(),
            nn.Linear(cfg.bg_reward_basis_dim // 2, len(cfg.bg_reward_horizons)),
        )

        # MOTOR receives a PPO-trained projection of h_BG, not the reward basis.
        self.to_motor = nn.Sequential(
            nn.Linear(cfg.bg_hidden, cfg.bg_hidden // 2),
            nn.Tanh(),
            nn.Linear(cfg.bg_hidden // 2, cfg.bg_motor_context_dim),
            nn.Tanh(),
        )

    def reward_weights(self):
        w = nn.functional.softplus(self.raw_reward_weights) + 1e-4
        return w / w.mean().clamp_min(1e-6)

    def step(self, hpc_context, vis_context, reward_tag, h):
        w = self.reward_weights()
        weighted_hpc = hpc_context * w.unsqueeze(0)
        sensory_context = torch.cat([weighted_hpc, vis_context], -1)
        h2 = self.gru(torch.cat([sensory_context, reward_tag], -1), h)

        reward_basis = self.reward_basis_head(h2)
        # Preserve the incoming spatial/visual context in the reward basis.
        target_basis = self.target_basis_projection(sensory_context)

        values = self.value_head(reward_basis)
        events = self.event_head(reward_basis)
        c = reward_basis  # diagnostic return; not the MOTOR message
        emit = self.to_motor(h2)
        return values, events, reward_basis, target_basis, c, emit, h2


# Build reward-value targets on the BG receipt clock, not environmental time.
def bg_discounted_targets(
    reward, gammas, max_missing_future_mass=0.20, return_mask=True
):
    """Strictly future discounted tags: (1-gamma) sum_k gamma**(k-1) r[t+k].

    k starts at 1; the current GRU input tag is excluded. Shape [T,B].
    Masks exclude missing tail mass gamma**K > threshold, K=T-t-1.
    Accepted sums remain truncated (not renormalized or bootstrapped), so
    nonnegative rewards retain a bounded missing-tail contribution.
    return_mask=False is for explicit historical checkpoint reproduction.
    """
    T, B = reward.shape
    if not 0 <= max_missing_future_mass < 1:
        raise ValueError("BG missing-future mass must be in [0,1)")
    outs, masks = [], []
    future = torch.arange(T - 1, -1, -1, device=reward.device)
    for gamma in gammas:
        if not 0 <= gamma < 1:
            raise ValueError("BG discounts must be in [0,1)")
        ret = torch.zeros(T, B, device=reward.device)
        running = torch.zeros(B, device=reward.device)
        for t in reversed(range(T)):
            ret[t] = running
            running = reward[t] + float(gamma) * running
        # scale long-horizon targets so the different heads have similar magnitude
        ret = (1.0 - float(gamma)) * ret
        outs.append(ret)
        valid = (float(gamma) ** future <= max_missing_future_mass) & (future > 0)
        masks.append(valid[:, None].expand(T, B))
    targets = torch.stack(outs, dim=-1)
    mask = torch.stack(masks, dim=-1)
    return (targets, mask) if return_mask else targets


# Build future received-tag event targets for each configured prediction horizon.
def bg_event_targets(reward, horizons, return_mask=True):
    """Future event labels plus a mask requiring the full window to be observed."""
    T, B = reward.shape
    out = torch.zeros(T, B, len(horizons), device=reward.device)
    mask = torch.zeros_like(out, dtype=torch.bool)
    positive = (reward > 0).to(reward.dtype)
    for j, h in enumerate(horizons):
        if int(h) != h or h < 1:
            raise ValueError("BG event horizons must be positive integers")
        for t in range(T):
            mask[t, :, j] = t + int(h) < T
            stop = min(T, t + int(h) + 1)
            if t + 1 < stop:
                out[t, :, j] = positive[t + 1 : stop].amax(dim=0)
    return (out, mask) if return_mask else out


def bg_masked_head_mean(errors, mask):
    """Equal weight per supported head, averaging only its valid targets.

    A head with no observed support contributes no loss or gradient.
    """
    weights = mask.to(errors.dtype)
    counts = weights.sum(0)
    head_mean = (errors * weights).sum(0) / counts.clamp_min(1)
    supported = counts > 0
    return (head_mean * supported).sum() / supported.sum().clamp_min(1)


# ============================================================
# MOTOR recurrent actor-critic
# ============================================================


# Recurrent actor–critic: incoming module messages support a velocity command.
class MotorPolicy(nn.Module):
    """Recurrent policy producing a direct bounded velocity command.

    Inputs are PPO-trained VIS/HPC/BG messages plus the previous command and
    command change. The VIS message is distinct from vis_head's sensory forecast.
    """

    def __init__(self, cfg: Config, visual_dim: int):
        super().__init__()
        obs_dim = (
            len(cfg.visual_horizons) * visual_dim
            + cfg.motor_context_dim
            + cfg.bg_motor_context_dim
            + 2
        )
        self.gru = nn.GRUCell(obs_dim, cfg.motor_hidden)
        self.actor = nn.Sequential(
            nn.Linear(cfg.motor_hidden, cfg.motor_hidden),
            nn.Tanh(),
            nn.Linear(cfg.motor_hidden, 1),
        )
        self.critic = nn.Sequential(
            nn.Linear(cfg.motor_hidden, cfg.motor_hidden),
            nn.Tanh(),
            nn.Linear(cfg.motor_hidden, 1),
        )
        self.log_std = nn.Parameter(torch.tensor(-0.85))

    def step(self, obs, h):
        h2 = self.gru(obs, h)
        mean = self.actor(h2)
        value = self.critic(h2).squeeze(-1)
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std, value, h2


def squash_velocity(raw, cfg):
    """Direct desired velocity in [0, action_max]."""
    return cfg.action_max * torch.sigmoid(raw)


# Correct Gaussian log probability for the bounded velocity transformation.
def squash_velocity_logprob(dist, raw, cfg):
    """Exact transformed log-probability for v = vmax * sigmoid(raw)."""
    sig = torch.sigmoid(raw)
    logp_raw = dist.log_prob(raw).sum(-1)
    log_jac = math.log(cfg.action_max) + torch.log(sig * (1.0 - sig) + 1e-6).sum(-1)
    return logp_raw - log_jac


# ============================================================
# Representation targets
# ============================================================


# Create future-observation targets and validity masks near the session end.
def future_visual_targets(visual, horizons):
    B, T, V = visual.shape
    target = torch.zeros(B, T, len(horizons), V, device=visual.device)
    mask = torch.zeros(B, T, len(horizons), device=visual.device)
    for j, h in enumerate(horizons):
        if h < T:
            target[:, :-h, j] = visual[:, h:]
            mask[:, :-h, j] = 1.0
    return target, mask


# Summarize future received sensory features at each discount factor.
# The coverage mask excludes targets with too much unobserved future mass.
def sensory_successor_targets(visual, gammas, max_missing_future_mass=0.20):
    """Observed future sensory features, discounted at multiple temporal scales.

    Target[t, gamma] = (1-gamma) * sum_{k>=1} gamma^(k-1) * visual[t+k].
    This is computed ONLY from recorded observations, never physical positions.
    The unobserved tail is omitted (not bootstrapped or renormalized).
    Thus even accepted targets can miss up to the configured discounted mass.
    With T=180 and gamma=.98, only the first 100 states have valid targets.
    Recording endpoints are not assumed to be genuine terminations: mask samples
    where more than `max_missing_future_mass` of the theoretical discount mass
    would lie beyond the available trajectory. No tail is set to a fake terminal.
    """
    B, T, V = visual.shape
    target = torch.zeros(B, T, len(gammas), V, device=visual.device, dtype=visual.dtype)
    mask = torch.zeros(B, T, len(gammas), device=visual.device, dtype=visual.dtype)
    for j, gamma in enumerate(gammas):
        if not 0.0 <= gamma < 1.0:
            raise ValueError("HPC successor gammas must be in [0,1)")
        running = torch.zeros(B, V, device=visual.device, dtype=visual.dtype)
        for t in range(T - 2, -1, -1):
            running = (1.0 - gamma) * visual[:, t + 1] + gamma * running
            target[:, t, j] = running
            # T-t-1 actually observed future samples; remaining mass gamma^K.
            remaining_mass = gamma ** (T - t - 1)
            if remaining_mass <= max_missing_future_mass:
                mask[:, t, j] = 1.0
    return target, mask


# Average prediction error only where teaching targets are defined.
def masked_mse(pred, target, mask):
    err = ((pred - target) ** 2).mean(-1)
    return (err * mask).sum() / mask.sum().clamp_min(1.0)


def hpc_local_loss(prediction, received_sensory, cfg):
    """Only delivered VIS features supply HPC supervision; no environment data API."""
    target, mask = sensory_successor_targets(
        received_sensory.detach(), cfg.hpc_gammas, cfg.hpc_max_missing_future_mass
    )
    # Do not treat startup padding as a real observation or target. After the
    # first arrival all future samples in this uninterrupted session are valid.
    mask[:, : cfg.D_vh] = 0
    loss = (
        prediction.sum() * 0.0
        if cfg.lesion_hpc
        else masked_mse(prediction, target, mask)
    )
    return loss, mask


def representation_loss(rep, visual, actions, cfg):
    """Receiver losses train incoming heads but not the sender recurrence."""
    out = rep.forward_sequence(visual, actions)
    vt, vm = future_visual_targets(visual, cfg.visual_horizons)
    l_vis = masked_mse(out["vis_pred"], vt, vm)
    l_hpc, sm = hpc_local_loss(
        out["successor_feature_pred"], out["received_sensory"], cfg
    )
    activity = out["h_vis"].pow(2).mean() + out["h_hpc"].pow(2).mean()

    total = cfg.w_vis * l_vis + cfg.w_hpc * l_hpc + cfg.w_activity * activity
    return total, {
        "total": total,
        "vis": l_vis,
        "hpc_successor_features": l_hpc,
        "hpc_target_coverage": sm.mean(),
        **{
            f"hpc_coverage_gamma_{gamma:g}": sm[:, :, j].mean()
            for j, gamma in enumerate(cfg.hpc_gammas)
        },
        "activity": activity,
    }


# ============================================================
# Online sensory learning
# ============================================================


def update_representation(rep, opt, data, cfg):
    """Replay complete policy sessions; preserve delay and recurrent history."""
    visual = data["visual"].transpose(0, 1).contiguous()
    # representation_step queues the PREVIOUS command at this observation.
    actions = data["velocity_in"].transpose(0, 1).contiguous()
    rows = []
    for _ in range(cfg.rep_updates_per_rollout):
        order = torch.randperm(visual.shape[0], device=visual.device)
        for start in range(0, len(order), cfg.rep_batch_size):
            ids = order[start : start + cfg.rep_batch_size]
            total, stats = representation_loss(rep, visual[ids], actions[ids], cfg)
            opt.zero_grad(set_to_none=True)
            total.backward()
            params = [p for group in opt.param_groups for p in group["params"]]
            nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            opt.step()
            rows.append({"rep_" + k: float(v.detach()) for k, v in stats.items()})
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


# ============================================================
# Representation inference during policy collection
# ============================================================


@torch.no_grad()
def representation_step(
    rep, visual, velocity_cmd, hV, hH, q_mv, q_mh, q_vh, q_hv, q_vm, q_hm, q_hb, cfg
):
    """Advance local dynamics and push delayed messages during rollout."""
    V = visual.shape[-1]
    mv, mh = q_mv.current(), q_mh.current()
    vh, hv = q_vh.current(), q_hv.current()

    hV = rep.vis_rnn(torch.cat([visual, mv, hv], -1), hV)
    hH = rep.hpc_step(mh, vh, hH)

    evh = rep.vis_hpc_packet(hV, visual)
    ehv = rep.hpc_message(rep.h_to_v, hH.detach())
    evm = rep.v_to_motor(hV).view(visual.shape[0], len(cfg.visual_horizons), V)
    ehm = rep.hpc_message(rep.h_to_motor, hH)
    ehb = rep.hpc_message(rep.h_to_bg, hH)

    q_vh.push(evh)
    q_hv.push(ehv)
    q_vm.push(evm)
    q_hm.push(ehm)
    q_hb.push(ehb)
    # At observation t, velocity_cmd is a[t-1]; receivers get a[t-1-D].
    # With D=2, a[t] arrives at t+3, one observation before its sensory effect.
    q_mv.push(velocity_cmd)
    q_mh.push(velocity_cmd)
    return hV, hH


# ============================================================
# Joint rollout collection and learning
# ============================================================


# Collect on-policy transitions without updating weights. Store detached sender
# states/messages so downstream communication heads can be optimized locally.
@torch.no_grad()
def collect_rollout(
    env,
    rep,
    bg,
    motor,
    cfg,
    hV,
    hH,
    hB,
    hM,
    q_mv,
    q_mh,
    q_vh,
    q_hv,
    q_vm,
    q_hm,
    q_hb,
    q_bm,
    q_src_vm,
    q_src_hm,
    q_src_hb,
    q_src_bm,
    q_valid_vm,
    q_valid_hm,
    q_valid_hb,
    q_valid_bm,
    vis_bg_channel,
):
    """Collect rollout and save source states that generated arrived messages."""
    B = cfg.n_envs
    obs_np = env.observe()
    velocity_cmd = torch.zeros(B, 1, device=DEVICE)
    prev_delta = torch.zeros(B, 1, device=DEVICE)
    q_bg_reward = TensorDelayQueue(cfg.D_bm, (B,), DEVICE)
    q_bg_imminence = TensorDelayQueue(cfg.D_bm, (B,), DEVICE)
    one = torch.ones(B, 1, device=DEVICE)

    buf = {
        k: []
        for k in [
            "visual",
            "hM",
            "raw",
            "logp",
            "value",
            "reward",
            "done",
            "pos",
            "gain",
            "action",
            "delta_v",
            "velocity_in",
            "prev_delta_in",
            "recv_vm_old",
            "recv_hm_old",
            "recv_bm_old",
            "src_hV_vm",
            "src_hH_hm",
            "src_hH_hb",
            "src_hB_bm",
            "valid_vm",
            "valid_hm",
            "valid_hb",
            "valid_bm",
            "hB",
            "bg_reward_event",
            "src_hV_vb",
            "valid_vb",
            "recv_vb_old",
            "vis_reward_tag",
            "reward_site_crossing",
            "end_crossed_now",
            "applied_action",
            "env_reward",
            "bg_arrived_reward",
            "immediate_physical_reward",
            "bg_imminence",
            "bg_vigor_penalty",
        ]
    }

    for _ in range(cfg.rollout_len):
        visual = ten(obs_np["visual"])
        hV, hH = representation_step(
            rep,
            visual,
            velocity_cmd.detach(),
            hV,
            hH,
            q_mv,
            q_mh,
            q_vh,
            q_hv,
            q_vm,
            q_hm,
            q_hb,
            cfg,
        )

        q_src_vm.push(hV.detach())
        q_valid_vm.push(one)
        q_src_hm.push(hH.detach())
        q_valid_hm.push(one)
        q_src_hb.push(hH.detach())
        q_valid_hb.push(one)

        recv_vb, reward_tag, outcome_at_bg, src_hV_vb, valid_vb = vis_bg_channel.step(
            rep, hV, ten(obs_np["reward_tag"]), ten(obs_np["outcome"])
        )
        bg_obs = q_hb.delivered()
        src_hH_hb = q_src_hb.delivered()
        valid_hb = q_valid_hb.delivered()
        hB_before = hB
        bg_values, bg_events, bg_basis, bg_basis_target, bg_context, bg_emit, hB = (
            bg.step(bg_obs, recv_vb, reward_tag, hB)
        )
        q_bm.push(bg_emit)
        # Separate BG -> MOTOR scalar reinforcement channel; not a policy input.
        q_bg_reward.push(outcome_at_bg[:, 0].detach())
        arrived_bg_reward = q_bg_reward.delivered()
        q_src_bm.push(hB.detach())
        q_valid_bm.push(one)

        recv_vm = q_vm.delivered()
        recv_hm = q_hm.delivered()
        recv_bm = q_bm.delivered()
        src_hV_vm = q_src_vm.delivered()
        src_hH_hm = q_src_hm.delivered()
        src_hB_bm = q_src_bm.delivered()
        valid_vm = q_valid_vm.delivered()
        valid_hm = q_valid_hm.delivered()
        valid_bm = q_valid_bm.delivered()

        motor_obs = torch.cat(
            [recv_vm.flatten(1), recv_hm, recv_bm, velocity_cmd, prev_delta], -1
        )
        hM_before = hM
        mean, std, value, hM = motor.step(motor_obs, hM)
        dist = Normal(mean, std)
        raw = dist.rsample()
        new_velocity_cmd = squash_velocity(raw, cfg)
        delta_v = new_velocity_cmd - velocity_cmd
        logp = squash_velocity_logprob(dist, raw, cfg)

        next_obs, rew_np, done_np, info = env.step(
            new_velocity_cmd[:, 0].detach().cpu().numpy()
        )

        # Learned BG reward imminence from future reward-event heads.
        # Detach prevents PPO from changing BG merely to reduce its own penalty.
        bg_event_prob = torch.sigmoid(
            bg_events / max(cfg.bg_imminence_temperature, 1e-6)
        )
        bg_imminence_now = bg_event_prob.mean(dim=-1).detach()
        q_bg_imminence.push(bg_imminence_now)
        bg_imminence = q_bg_imminence.delivered()

        # Dense BG->MOTOR vigor modulation:
        #   r_motor = r_external - lambda * rho_BG * v_cmd^2
        # BG says "reward is imminent"; it does NOT prescribe a velocity.
        bg_vigor_penalty = (
            cfg.bg_vigor_shaping_coef * bg_imminence * new_velocity_cmd[:, 0].pow(2)
        )
        # Reward-site magnitude alone is relayed through VIS -> BG -> MOTOR.
        # Explicitly requested exceptions: movement, overspeed and timeout are
        # immediate trainer rewards, in addition to local motor command costs.
        immediate_physical = (
            ten(info["movement_reward"])
            - ten(info["overspeed_penalty"])
            - ten(info["timeout_penalty_applied"])
        )
        # Local command costs are immediately available to MOTOR.
        prev_accel_local = delta_v - prev_delta
        local_cost = (
            cfg.control_cost * new_velocity_cmd[:, 0].square()
            + cfg.accel_cost * delta_v[:, 0].square()
            + cfg.jerk_cost * prev_accel_local[:, 0].square()
            + cfg.step_cost
        )
        motor_reward = (
            arrived_bg_reward + immediate_physical - local_cost - bg_vigor_penalty
        )

        vals = {
            "visual": visual.detach(),
            "hM": hM_before.detach(),
            "raw": raw.detach(),
            "logp": logp.detach(),
            "value": value.detach(),
            "reward": motor_reward.detach(),
            "env_reward": ten(rew_np),
            "bg_arrived_reward": arrived_bg_reward.detach(),
            "immediate_physical_reward": immediate_physical.detach(),
            "bg_imminence": bg_imminence.detach(),
            "bg_vigor_penalty": bg_vigor_penalty.detach(),
            "done": torch.as_tensor(done_np, dtype=torch.float32, device=DEVICE),
            "pos": ten(obs_np["position"]),
            "gain": ten(obs_np["gain"]),
            "action": new_velocity_cmd.detach(),
            "delta_v": delta_v.detach(),
            "velocity_in": velocity_cmd.detach(),
            "prev_delta_in": prev_delta.detach(),
            "recv_vm_old": recv_vm.detach(),
            "recv_hm_old": recv_hm.detach(),
            "recv_bm_old": recv_bm.detach(),
            "src_hV_vm": src_hV_vm.detach(),
            "src_hH_hm": src_hH_hm.detach(),
            "src_hH_hb": src_hH_hb.detach(),
            "src_hB_bm": src_hB_bm.detach(),
            "valid_vm": valid_vm.detach(),
            "valid_hm": valid_hm.detach(),
            "valid_hb": valid_hb.detach(),
            "valid_bm": valid_bm.detach(),
            "hB": hB_before.detach(),
            # BG supervision comes exclusively from the received VIS tag.
            "bg_reward_event": reward_tag[:, 0].detach(),
            "src_hV_vb": src_hV_vb.detach(),
            "valid_vb": valid_vb.detach(),
            "recv_vb_old": recv_vb.detach(),
            "vis_reward_tag": ten(obs_np["reward_tag"]),
            # Behavioral diagnostics only.
            "reward_site_crossing": ten(info["reward_site_crossing"]),
            "end_crossed_now": ten(info["end_crossed"].astype(np.float32)),
            "applied_action": ten(info["applied_action"]),
        }
        for k, v in vals.items():
            buf[k].append(v)

        prev_delta = delta_v.detach()
        velocity_cmd = new_velocity_cmd.detach()
        obs_np = next_obs

    # Bootstrap is a pre-push read for the next step (terminal states mask it in GAE).
    recv_vm = q_vm.current()
    recv_hm = q_hm.current()
    recv_bm = q_bm.current()
    motor_obs = torch.cat(
        [recv_vm.flatten(1), recv_hm, recv_bm, velocity_cmd, prev_delta], -1
    )
    _, _, last_value, _ = motor.step(motor_obs, hM)

    data = {k: torch.stack(v, 0) for k, v in buf.items()}
    data["last_value"] = last_value.detach()
    # Process the terminal observation too: a crossing on the final action is
    # first visible here. Wait for all in-flight VIS tags before constructing
    # BG targets. The next trial begins with an empty channel.
    final_hV, _ = representation_step(
        rep,
        ten(obs_np["visual"]),
        velocity_cmd,
        hV,
        hH,
        q_mv,
        q_mh,
        q_vh,
        q_hv,
        q_vm,
        q_hm,
        q_hb,
        cfg,
    )
    data["bg_reward_event_tail"] = vis_bg_channel.drain(
        rep, final_hV, ten(obs_np["reward_tag"])
    )
    for q in [
        q_mv,
        q_mh,
        q_vh,
        q_hv,
        q_vm,
        q_hm,
        q_hb,
        q_bm,
        q_src_vm,
        q_src_hm,
        q_src_hb,
        q_src_bm,
        q_valid_vm,
        q_valid_hm,
        q_valid_hb,
        q_valid_bm,
        q_bg_reward,
        q_bg_imminence,
    ]:
        q.detach_all()
    return data, hV.detach(), hH.detach(), hB.detach(), hM.detach()


# Generalized advantage estimation: work backward through rewards and values
# to construct PPO policy advantages and critic regression targets.
def gae(data, cfg):
    r, v, d = data["reward"], data["value"], data["done"]
    T, B = r.shape
    adv = torch.zeros_like(r)
    last = torch.zeros(B, device=DEVICE)
    nv = data["last_value"]
    for t in reversed(range(T)):
        nonterm = 1.0 - d[t]
        delta = r[t] + cfg.gamma_rl * nv * nonterm - v[t]
        last = delta + cfg.gamma_rl * cfg.gae_lambda * nonterm * last
        adv[t] = last
        nv = v[t]
    ret = adv + v
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return adv.detach(), ret.detach()


# Recompute valid arriving messages with gradients; retain recorded values
# for slots without a valid sender state (for example, queue startup).
def _mix_recomputed_message(recomputed, old_message, valid):
    return torch.where(valid.bool(), recomputed, old_message)


# Optimize MOTOR and incoming motor-message heads from the recorded rollout.
# Sender recurrent states stay detached; this is not end-to-end policy training.
def ppo_update(rep, bg, motor, opt, data, cfg):
    """PPO also trains VIS/HPC/BG -> MOTOR communication heads."""
    adv, ret = gae(data, cfg)
    h = data["hM"].reshape(-1, cfg.motor_hidden)
    raw = data["raw"].reshape(-1, 1)
    old_logp = data["logp"].reshape(-1)
    adv, ret = adv.reshape(-1), ret.reshape(-1)
    velocity_in = data["velocity_in"].reshape(-1, 1)
    prev_delta_in = data["prev_delta_in"].reshape(-1, 1)

    src_hV = data["src_hV_vm"].reshape(-1, cfg.vis_hidden)
    src_hH = data["src_hH_hm"].reshape(-1, cfg.hpc_hidden)
    src_hB = data["src_hB_bm"].reshape(-1, cfg.bg_hidden)
    old_vm = data["recv_vm_old"].reshape(-1, len(cfg.visual_horizons), rep.visual_dim)
    old_hm = data["recv_hm_old"].reshape(-1, cfg.motor_context_dim)
    old_bm = data["recv_bm_old"].reshape(-1, cfg.bg_motor_context_dim)
    valid_vm = data["valid_vm"].reshape(-1, 1)
    valid_hm = data["valid_hm"].reshape(-1, 1)
    valid_bm = data["valid_bm"].reshape(-1, 1)

    N = len(adv)
    idx = np.arange(N)
    rows = []
    for _ in range(cfg.ppo_epochs):
        np.random.shuffle(idx)
        for ss in range(0, N, cfg.minibatch_size):
            mb = idx[ss : ss + cfg.minibatch_size]
            vm_new = rep.v_to_motor(src_hV[mb]).view(
                -1, len(cfg.visual_horizons), rep.visual_dim
            )
            hm_new = rep.hpc_message(rep.h_to_motor, src_hH[mb])
            bm_new = bg.to_motor(src_hB[mb])
            vm_msg = _mix_recomputed_message(
                vm_new, old_vm[mb], valid_vm[mb].view(-1, 1, 1)
            )
            hm_msg = _mix_recomputed_message(hm_new, old_hm[mb], valid_hm[mb])
            bm_msg = _mix_recomputed_message(bm_new, old_bm[mb], valid_bm[mb])
            obs = torch.cat(
                [vm_msg.flatten(1), hm_msg, bm_msg, velocity_in[mb], prev_delta_in[mb]],
                -1,
            )

            mean, std, value, _ = motor.step(obs, h[mb])
            dist = Normal(mean, std)
            lp = squash_velocity_logprob(dist, raw[mb], cfg)
            ratio = torch.exp(lp - old_logp[mb])
            s1 = ratio * adv[mb]
            s2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv[mb]
            pi = -torch.min(s1, s2).mean()
            vl = ((value - ret[mb]) ** 2).mean()
            ent = dist.entropy().sum(-1).mean()
            loss = pi + cfg.value_coef * vl - cfg.entropy_coef * ent

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(motor.parameters())
                + list(rep.v_to_motor.parameters())
                + list(rep.h_to_motor.parameters())
                + list(bg.to_motor.parameters()),
                cfg.max_grad_norm,
            )
            opt.step()
            rows.append((float(pi.detach()), float(vl.detach()), float(ent.detach())))
    return np.mean(rows, axis=0)


# Fit BG prediction losses and incoming communication heads on recorded data.
def update_bg(rep, bg, opt_bg, data, cfg):
    """Learn both delayed input heads from BG losses on received VIS tags.

    No environment crossing log is read here. Future horizons refer to tag
    arrivals at BG; the known delay is not subtracted from the teaching signal.
    """
    T = data["bg_reward_event"].shape[0]
    reward = torch.cat([data["bg_reward_event"], data["bg_reward_event_tail"]], 0)
    if cfg.bg_target_rule == "masked_future_v4":
        value_target, value_mask = bg_discounted_targets(
            reward, cfg.bg_value_gammas, cfg.bg_max_missing_future_mass
        )
        event_target, event_mask = bg_event_targets(reward, cfg.bg_reward_horizons)
        value_target, event_target = value_target[:T], event_target[:T]
        value_mask = value_mask[:T].reshape(-1, len(cfg.bg_value_gammas))
        event_mask = event_mask[:T].reshape(-1, len(cfg.bg_reward_horizons))
    elif cfg.bg_target_rule == "legacy_unmasked_v3":
        value_target = bg_discounted_targets(
            reward, cfg.bg_value_gammas, return_mask=False
        )[:T]
        event_target = bg_event_targets(
            reward, cfg.bg_reward_horizons, return_mask=False
        )[:T]
    else:
        raise ValueError(f"Unknown BG target rule: {cfg.bg_target_rule}")

    src_hH = data["src_hH_hb"].reshape(-1, cfg.hpc_hidden)
    valid = data["valid_hb"].reshape(-1, 1)
    bg_obs_new = rep.hpc_message(rep.h_to_bg, src_hH)
    bg_obs = torch.where(valid.bool(), bg_obs_new, torch.zeros_like(bg_obs_new))

    src_hV = data["src_hV_vb"].reshape(-1, cfg.vis_hidden)
    valid_vb = data["valid_vb"].reshape(-1, 1)
    vis_obs_new = rep.v_to_bg(src_hV)
    vis_obs = torch.where(valid_vb.bool(), vis_obs_new, torch.zeros_like(vis_obs_new))
    reward_tag = data["bg_reward_event"].reshape(-1, 1)

    h0 = data["hB"].reshape(-1, cfg.bg_hidden)
    vt = value_target.reshape(-1, len(cfg.bg_value_gammas))
    et = event_target.reshape(-1, len(cfg.bg_reward_horizons))

    values, events, reward_basis, target_basis, context, emit, _ = bg.step(
        bg_obs, vis_obs, reward_tag, h0
    )
    basis_loss = nn.functional.mse_loss(reward_basis, target_basis.detach())
    if cfg.bg_target_rule == "masked_future_v4":
        value_loss = bg_masked_head_mean((values - vt).square(), value_mask)
        event_loss = bg_masked_head_mean(
            nn.functional.binary_cross_entropy_with_logits(
                events, et, reduction="none"
            ),
            event_mask,
        )
    else:
        value_loss = nn.functional.mse_loss(values, vt)
        event_loss = nn.functional.binary_cross_entropy_with_logits(events, et)
    loss = (
        cfg.bg_basis_loss_coef * basis_loss
        + cfg.bg_value_loss_coef * value_loss
        + cfg.bg_event_loss_coef * event_loss
    )

    opt_bg.zero_grad(set_to_none=True)
    loss.backward()
    grad_params = (
        [p for n, p in bg.named_parameters() if not n.startswith("to_motor.")]
        + list(rep.h_to_bg.parameters())
        + list(rep.v_to_bg.parameters())
    )
    nn.utils.clip_grad_norm_(grad_params, cfg.max_grad_norm)
    opt_bg.step()
    return {
        "bg_loss": float(loss.detach()),
        "bg_basis_loss": float(basis_loss.detach()),
        "bg_value_loss": float(value_loss.detach()),
        "bg_event_loss": float(event_loss.detach()),
        "bg_comm_loss": 0.0,
    }


# Joint training loop: each policy rollout supplies BG, MOTOR and representation
# updates. Return trained BG/MOTOR modules and retain diagnostics in out_dir.
def train_motor(rep, cfg: Config, out_dir: Path, resume=None, checkpoint_callback=None):
    if cfg.rollout_len != cfg.horizon:
        raise ValueError(
            "Training requires one full trial per rollout (rollout_len == horizon)"
        )
    print("\nJOINT TRAINING: VIS, HPC, BG and MOTOR learn on every rollout")
    for p in rep.parameters():
        p.requires_grad_(True)
    if cfg.rep_updates_per_rollout < 1 or cfg.rep_batch_size < 1:
        raise ValueError("Representation update count and batch size must be positive")
    rep_modules = (
        rep.vis_rnn,
        rep.hpc_rnn,
        rep.vis_head,
        rep.successor_feature_head,
        rep.v_to_h,
        rep.h_to_v,
    )
    rep_params = [p for module in rep_modules for p in module.parameters()]
    opt_rep = optim.Adam(rep_params, lr=cfg.rep_lr, weight_decay=cfg.rep_weight_decay)

    env = VariableGainCorridor(cfg.n_envs, cfg, cfg.seed + 1000)
    V = env.visual_dim
    bg = BasalGanglia(cfg).to(DEVICE)
    motor = MotorPolicy(cfg, V).to(DEVICE)

    bg_params = [p for n, p in bg.named_parameters() if not n.startswith("to_motor.")]
    opt_bg = optim.Adam(
        [
            {"params": bg_params, "lr": cfg.lr_bg},
            {"params": rep.h_to_bg.parameters(), "lr": cfg.lr_comm_bg},
            {"params": rep.v_to_bg.parameters(), "lr": cfg.lr_comm_bg},
        ]
    )
    opt_motor = optim.Adam(
        [
            {"params": motor.parameters(), "lr": cfg.lr_motor},
            {"params": rep.v_to_motor.parameters(), "lr": cfg.lr_comm_motor},
            {"params": rep.h_to_motor.parameters(), "lr": cfg.lr_comm_motor},
            {"params": bg.to_motor.parameters(), "lr": cfg.lr_comm_motor},
        ]
    )

    hV = torch.zeros(cfg.n_envs, cfg.vis_hidden, device=DEVICE)
    hH = torch.zeros(cfg.n_envs, cfg.hpc_hidden, device=DEVICE)
    hB = torch.zeros(cfg.n_envs, cfg.bg_hidden, device=DEVICE)
    hM = torch.zeros(cfg.n_envs, cfg.motor_hidden, device=DEVICE)

    q_mv = TensorDelayQueue(cfg.D_mv, (cfg.n_envs, 1), DEVICE)
    q_mh = TensorDelayQueue(cfg.D_mh, (cfg.n_envs, 1), DEVICE)
    q_vh = TensorDelayQueue(cfg.D_vh, (cfg.n_envs, rep.vis_hpc_width), DEVICE)
    q_hv = TensorDelayQueue(cfg.D_hv, (cfg.n_envs, cfg.comm_dim), DEVICE)
    q_vm = TensorDelayQueue(cfg.D_vm, (cfg.n_envs, len(cfg.visual_horizons), V), DEVICE)
    q_hm = TensorDelayQueue(cfg.D_hm, (cfg.n_envs, cfg.motor_context_dim), DEVICE)
    q_hb = TensorDelayQueue(cfg.D_hb, (cfg.n_envs, cfg.comm_dim), DEVICE)
    q_bm = TensorDelayQueue(cfg.D_bm, (cfg.n_envs, cfg.bg_motor_context_dim), DEVICE)

    q_src_vm = TensorDelayQueue(cfg.D_vm, (cfg.n_envs, cfg.vis_hidden), DEVICE)
    q_src_hm = TensorDelayQueue(cfg.D_hm, (cfg.n_envs, cfg.hpc_hidden), DEVICE)
    q_src_hb = TensorDelayQueue(cfg.D_hb, (cfg.n_envs, cfg.hpc_hidden), DEVICE)
    q_src_bm = TensorDelayQueue(cfg.D_bm, (cfg.n_envs, cfg.bg_hidden), DEVICE)
    q_valid_vm = TensorDelayQueue(cfg.D_vm, (cfg.n_envs, 1), DEVICE)
    q_valid_hm = TensorDelayQueue(cfg.D_hm, (cfg.n_envs, 1), DEVICE)
    q_valid_hb = TensorDelayQueue(cfg.D_hb, (cfg.n_envs, 1), DEVICE)
    q_valid_bm = TensorDelayQueue(cfg.D_bm, (cfg.n_envs, 1), DEVICE)

    all_queues = [
        q_mv,
        q_mh,
        q_vh,
        q_hv,
        q_vm,
        q_hm,
        q_hb,
        q_bm,
        q_src_vm,
        q_src_hm,
        q_src_hb,
        q_src_bm,
        q_valid_vm,
        q_valid_hm,
        q_valid_hb,
        q_valid_bm,
    ]
    vis_bg_channel = VisBgChannel(cfg, cfg.n_envs, DEVICE)
    hist = []
    start_update = 0
    if resume is not None:
        rep.load_state_dict(resume["representation_state_dict"])
        bg.load_state_dict(resume["bg_state_dict"])
        motor.load_state_dict(resume["motor_state_dict"])
        start_update = resume["completed_updates"]
        hist = resume.get("history", [])
        if "optimizer_states" in resume:
            for opt, state in zip(
                (opt_rep, opt_bg, opt_motor), resume["optimizer_states"]
            ):
                opt.load_state_dict(state)
            env.__dict__.update(resume["environment_state"])
            torch.set_rng_state(resume["torch_rng"])
            np.random.set_state(resume["numpy_rng"])
    for up in range(start_update + 1, cfg.updates + 1):
        data, hV, hH, hB, hM = collect_rollout(
            env,
            rep,
            bg,
            motor,
            cfg,
            hV,
            hH,
            hB,
            hM,
            q_mv,
            q_mh,
            q_vh,
            q_hv,
            q_vm,
            q_hm,
            q_hb,
            q_bm,
            q_src_vm,
            q_src_hm,
            q_src_hb,
            q_src_bm,
            q_valid_vm,
            q_valid_hm,
            q_valid_hb,
            q_valid_bm,
            vis_bg_channel,
        )
        bgstats = update_bg(rep, bg, opt_bg, data, cfg)
        pi, vl, ent = ppo_update(rep, bg, motor, opt_motor, data, cfg)
        # Update representations after PPO so policy epochs use the rollout's
        # unchanged representation states. Next rollout uses refreshed weights.
        repstats = update_representation(rep, opt_rep, data, cfg)
        # ------------------------------------------------------------
        # MOTOR behavioral learning diagnostics at this PPO update.
        # rollout_len == horizon here, so each vectorized environment contributes
        # one complete corridor episode per update.
        # ------------------------------------------------------------
        reward_tb = data["reward"]  # [T,B]
        cross_tb = data["reward_site_crossing"]  # one-shot 75-cm event
        end_tb = data["end_crossed_now"]  # cumulative end flag
        applied_tb = data["applied_action"]  # physical delayed velocity

        episode_return = reward_tb.sum(0)
        crossed_any = cross_tb.amax(0) > 0
        completed = end_tb[-1] > 0

        # Actual plant velocity on the step that physically crosses 75 cm.
        cross_count = cross_tb.sum(0).clamp_min(1.0)
        cross_speed = (applied_tb * cross_tb).sum(0) / cross_count
        valid_cross_speed = cross_speed[crossed_any]

        # First step at which the corridor end was reached.
        end_np = end_tb.detach().cpu().numpy()
        time_to_end = np.full(cfg.n_envs, np.nan, dtype=np.float32)
        for b in range(cfg.n_envs):
            hit = np.flatnonzero(end_np[:, b] > 0.5)
            if len(hit):
                time_to_end[b] = float(hit[0] + 1)

        rec = {
            "update": up,
            "mean_laps_completed": float(env.lap_count.mean()),
            "mean_rewards_per_session": float(env.reward_count.mean()),
            "mean_reward_opportunities_per_session": float(
                env.reward_opportunity_count.mean()
            ),
            "reward_delivery_fraction": (
                float(env.reward_count.sum() / env.reward_opportunity_count.sum())
                if env.reward_opportunity_count.sum()
                else np.nan
            ),
            "mean_distance_cm": float(env.distance.mean()),
            "mean_reward": float(reward_tb.mean().cpu()),
            "mean_episode_return": float(episode_return.mean().cpu()),
            "mean_external_reward": float(data["env_reward"].mean().cpu()),
            "mean_bg_imminence": float(data["bg_imminence"].mean().cpu()),
            "mean_bg_vigor_penalty": float(data["bg_vigor_penalty"].mean().cpu()),
            "completion_rate": float(completed.float().mean().cpu()),
            "reward_crossing_rate": float(crossed_any.float().mean().cpu()),
            "mean_reward_crossing_speed": (
                float(valid_cross_speed.mean().cpu())
                if valid_cross_speed.numel()
                else np.nan
            ),
            "mean_time_to_end": (
                float(np.nanmean(time_to_end))
                if np.isfinite(time_to_end).any()
                else np.nan
            ),
            "policy_loss": float(pi),
            "value_loss": float(vl),
            "entropy": float(ent),
            **bgstats,
            **repstats,
        }
        hist.append(rec)
        if up == 1 or up % 20 == 0:
            print(
                f"update {up:4d}/{cfg.updates} | reward={rec['mean_reward']:+.4f} "
                f"VIS={rec['rep_vis']:.4f} HPC={rec['rep_hpc_successor_features']:.4f} "
                f"BG={rec['bg_loss']:.4f} pi={rec['policy_loss']:+.4f} value={rec['value_loss']:.4f}"
            )
        env.reset()
        hV.zero_()
        hH.zero_()
        hB.zero_()
        hM.zero_()
        for q in all_queues:
            q.reset()
        vis_bg_channel.reset()
        if checkpoint_callback is not None:
            checkpoint_callback(
                up, rep, bg, motor, (opt_rep, opt_bg, opt_motor), env, hist
            )

    df = pd.DataFrame(hist)
    df.to_csv(out_dir / "bg_motor_training.csv", index=False)
    return bg, motor, df


def _moving_average_nan(x, window=15):
    return (
        pd.Series(np.asarray(x, dtype=float))
        .rolling(window, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )


def plot_motor_learning_diagnostics(out_dir: Path):
    """Plot PPO-update behavioral learning from cached bg_motor_training.csv."""
    p = out_dir / "bg_motor_training.csv"
    if not p.exists():
        print("No bg_motor_training.csv found; MOTOR learning diagnostics skipped.")
        return

    df = pd.read_csv(p)
    required = [
        "mean_episode_return",
        "completion_rate",
        "mean_reward_crossing_speed",
        "mean_time_to_end",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(
            "Cached training history predates behavioral diagnostics; missing:",
            ", ".join(missing),
        )
        print("Retrain once with this script to populate the learning curves.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        ("mean_episode_return", "Mean episode return", "Return"),
        ("completion_rate", "Corridor completion rate", "Fraction reaching 100 cm"),
        (
            "mean_reward_crossing_speed",
            "Speed at reward crossing",
            "Applied speed at 75 cm",
        ),
        ("mean_time_to_end", "Time to corridor end", "Steps to 100 cm"),
    ]
    for ax, (col, title, ylabel) in zip(axes.ravel(), panels):
        y = df[col].to_numpy(dtype=float)
        ax.plot(df["update"], y, alpha=0.25, label="raw")
        ax.plot(
            df["update"],
            _moving_average_nan(y, 15),
            linewidth=2,
            label="15-update mean",
        )
        ax.set_title(title)
        ax.set_xlabel("PPO update")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)

    fig.suptitle("MOTOR behavioral learning: intended task criteria")
    fig.tight_layout()
    fig.savefig(out_dir / "motor_behavioral_learning_diagnostics.png", dpi=190)
    plt.close(fig)

    # PPO optimization diagnostics.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col, title in [
        (axes[0], "policy_loss", "PPO policy loss"),
        (axes[1], "value_loss", "PPO value loss"),
        (axes[2], "entropy", "Policy entropy"),
    ]:
        y = df[col].to_numpy(dtype=float)
        ax.plot(df["update"], y, alpha=0.30, label="raw")
        ax.plot(
            df["update"],
            _moving_average_nan(y, 15),
            linewidth=2,
            label="15-update mean",
        )
        ax.set_title(title)
        ax.set_xlabel("PPO update")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "motor_ppo_learning_diagnostics.png", dpi=190)
    plt.close(fig)

    # Reward-site-specific view.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, title, ylabel in [
        (
            axes[0],
            "reward_crossing_rate",
            "Reward-site crossing rate",
            "Fraction crossing 75 cm",
        ),
        (
            axes[1],
            "mean_reward_crossing_speed",
            "Reward-site crossing speed",
            "Applied speed",
        ),
    ]:
        y = df[col].to_numpy(dtype=float)
        ax.plot(df["update"], y, alpha=0.25, label="raw")
        ax.plot(
            df["update"],
            _moving_average_nan(y, 15),
            linewidth=2,
            label="15-update mean",
        )
        ax.set_title(title)
        ax.set_xlabel("PPO update")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "motor_reward_site_learning.png", dpi=190)
    plt.close(fig)

    # Verify that BG actually supplies a learned dense signal to MOTOR.
    if {"mean_bg_imminence", "mean_bg_vigor_penalty", "mean_external_reward"}.issubset(
        df.columns
    ):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, col, title, ylabel in [
            (
                axes[0],
                "mean_bg_imminence",
                "Learned BG reward imminence",
                "Mean rho_BG",
            ),
            (
                axes[1],
                "mean_bg_vigor_penalty",
                "BG-dependent vigor penalty",
                "Penalty / step",
            ),
            (axes[2], "mean_external_reward", "External task reward", "Reward / step"),
        ]:
            y = df[col].to_numpy(dtype=float)
            ax.plot(df["update"], y, alpha=0.25, label="raw")
            ax.plot(
                df["update"],
                _moving_average_nan(y, 15),
                linewidth=2,
                label="15-update mean",
            )
            ax.set(title=title, xlabel="PPO update", ylabel=ylabel)
            ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "bg_vigor_shaping_learning.png", dpi=190)
        plt.close(fig)


# ============================================================
# Evaluation
# ============================================================


# Run frozen modules and collect session trajectories for downstream analyses.
# Evaluation does not step optimizers or change checkpoint weights.
@torch.no_grad()
def evaluate(rep, bg, motor, cfg: Config):
    n = cfg.eval_episodes
    vis_bg_channel = VisBgChannel(cfg, n, DEVICE)
    env = VariableGainCorridor(n, cfg, cfg.seed + 9000)
    V = env.visual_dim
    hV = torch.zeros(n, cfg.vis_hidden, device=DEVICE)
    hH = torch.zeros(n, cfg.hpc_hidden, device=DEVICE)
    hB = torch.zeros(n, cfg.bg_hidden, device=DEVICE)
    hM = torch.zeros(n, cfg.motor_hidden, device=DEVICE)
    q_mv = TensorDelayQueue(cfg.D_mv, (n, 1), DEVICE)
    q_mh = TensorDelayQueue(cfg.D_mh, (n, 1), DEVICE)
    q_vh = TensorDelayQueue(cfg.D_vh, (n, rep.vis_hpc_width), DEVICE)
    q_hv = TensorDelayQueue(cfg.D_hv, (n, cfg.comm_dim), DEVICE)
    q_vm = TensorDelayQueue(cfg.D_vm, (n, len(cfg.visual_horizons), V), DEVICE)
    q_hm = TensorDelayQueue(cfg.D_hm, (n, cfg.motor_context_dim), DEVICE)
    q_hb = TensorDelayQueue(cfg.D_hb, (n, cfg.comm_dim), DEVICE)
    q_bm = TensorDelayQueue(cfg.D_bm, (n, cfg.bg_motor_context_dim), DEVICE)

    velocity_cmd = torch.zeros(n, 1, device=DEVICE)
    prev_delta = torch.zeros(n, 1, device=DEVICE)
    obs = env.observe()
    rec = {
        k: []
        for k in [
            "pos",
            "gain",
            "action",
            "delta_v",
            "VIS",
            "HPC",
            "BG",
            "MOTOR",
            "bg_values",
            "bg_events",
            "bg_basis",
            "vis_reward_tag",
            "bg_reward_tag",
            "distance",
            "lap_count",
        ]
    }

    for _ in range(cfg.horizon):
        visual = ten(obs["visual"])

        hV, hH = representation_step(
            rep,
            visual,
            velocity_cmd,
            hV,
            hH,
            q_mv,
            q_mh,
            q_vh,
            q_hv,
            q_vm,
            q_hm,
            q_hb,
            cfg,
        )

        recv_vb, reward_tag, _, _, _ = vis_bg_channel.step(
            rep, hV, ten(obs["reward_tag"]), ten(obs["outcome"])
        )
        bg_obs = q_hb.delivered()
        bg_values, bg_events, bg_basis, bg_basis_target, bg_context, bg_emit, hB = (
            bg.step(bg_obs, recv_vb, reward_tag, hB)
        )
        q_bm.push(bg_emit)

        recv_vm = q_vm.delivered()
        recv_hm = q_hm.delivered()
        recv_bm = q_bm.delivered()
        mo = torch.cat(
            [recv_vm.flatten(1), recv_hm, recv_bm, velocity_cmd, prev_delta], -1
        )
        mean, _, _, hM = motor.step(mo, hM)
        new_velocity_cmd = squash_velocity(mean, cfg)
        delta_v = new_velocity_cmd - velocity_cmd

        rec["distance"].append(obs["distance"].copy())
        rec["lap_count"].append(obs["lap_count"].copy())
        rec["pos"].append(obs["position"].copy())
        rec["gain"].append(obs["gain"].copy())
        rec["action"].append(new_velocity_cmd[:, 0].cpu().numpy())
        rec["delta_v"].append(delta_v[:, 0].cpu().numpy())
        rec["VIS"].append(hV.cpu().numpy())
        rec["HPC"].append(hH.cpu().numpy())
        rec["BG"].append(hB.cpu().numpy())
        rec["MOTOR"].append(hM.cpu().numpy())
        rec["bg_values"].append(bg_values.cpu().numpy())
        rec["bg_events"].append(torch.sigmoid(bg_events).cpu().numpy())
        rec["bg_basis"].append(bg_basis.cpu().numpy())
        rec["vis_reward_tag"].append(obs["reward_tag"].copy())
        rec["bg_reward_tag"].append(reward_tag[:, 0].cpu().numpy())

        obs, _, _, _ = env.step(new_velocity_cmd[:, 0].cpu().numpy())
        prev_delta = delta_v
        velocity_cmd = new_velocity_cmd

    out = {
        "distance": np.stack(rec["distance"], 1),
        "lap_count": np.stack(rec["lap_count"], 1),
        "pos": np.stack(rec["pos"], 1),
        "gain": np.stack(rec["gain"], 1),
        "action": np.stack(rec["action"], 1),
        "delta_v": np.stack(rec["delta_v"], 1),
        "bg_values": np.stack(rec["bg_values"], 1),
        "bg_events": np.stack(rec["bg_events"], 1),
        "bg_basis": np.stack(rec["bg_basis"], 1),
        "vis_reward_tag": np.stack(rec["vis_reward_tag"], 1),
        "bg_reward_tag": np.stack(rec["bg_reward_tag"], 1),
    }
    for region in ["VIS", "HPC", "BG", "MOTOR"]:
        out[region] = np.stack(rec[region], 1)
    return out


def plot_bg_reward_expectation(ev, cfg, out_dir):
    """Plot BG multi-timescale reward expectation as a function of position."""
    edges = np.linspace(0, cfg.corridor_len, cfg.n_pos_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    pos = ev["pos"].reshape(-1)
    val = ev["bg_values"].reshape(-1, len(cfg.bg_value_gammas))
    valid = pos < cfg.corridor_len
    pos, val = pos[valid], val[valid]
    b = np.digitize(pos, edges[1:-1])
    rows = []
    plt.figure(figsize=(8, 5))
    for j, gamma in enumerate(cfg.bg_value_gammas):
        means = []
        for k in range(cfg.n_pos_bins):
            m = b == k
            y = float(val[m, j].mean()) if m.any() else np.nan
            means.append(y)
            rows.append({"position": centers[k], "gamma": gamma, "value": y})
        plt.plot(centers, means, label=f"gamma={gamma:.2f}")
    plt.axvline(cfg.reward_pos, linestyle="--", linewidth=1, label="reward")
    plt.xlabel("Physical corridor position (cm)")
    plt.ylabel("BG expected discounted reward")
    plt.title("Basal ganglia reward expectation across spatial context")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "bg_reward_expectation_by_position.png", dpi=190)
    plt.close()
    pd.DataFrame(rows).to_csv(
        out_dir / "bg_reward_expectation_by_position.csv", index=False
    )


# ============================================================
# Spatial analysis
# ============================================================


# Convert activity to occupancy-weighted mean responses in position bins.
def tuning(H, pos, episode_mask, cfg):
    edges = np.linspace(0, cfg.corridor_len, cfg.n_pos_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    U = H.shape[-1]
    out = np.full((U, cfg.n_pos_bins), np.nan, np.float32)
    X = H[episode_mask].reshape(-1, U)
    P = pos[episode_mask].reshape(-1)
    valid = P < cfg.corridor_len
    X, P = X[valid], P[valid]
    b = np.digitize(P, edges[1:-1])
    for j in range(cfg.n_pos_bins):
        m = b == j
        if m.any():
            out[:, j] = X[m].mean(0)
    for u in range(U):
        y = out[u]
        good = np.isfinite(y)
        if good.sum() >= 2:
            y[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), y[good])
        elif good.sum() == 1:
            y[:] = y[good][0]
        else:
            y[:] = 0.0
    return centers, out


# Correlate tuning estimates from two subsets to assess repeatable responses.
def split_half_reliability(H, pos, cfg):
    E = H.shape[0]
    if E < 2:
        return np.zeros(H.shape[-1], np.float32)
    even = np.arange(E) % 2 == 0
    odd = ~even
    _, a = tuning(H, pos, even, cfg)
    _, b = tuning(H, pos, odd, cfg)
    rel = np.zeros(H.shape[-1], np.float32)
    for u in range(H.shape[-1]):
        if np.std(a[u]) > 1e-8 and np.std(b[u]) > 1e-8:
            rel[u] = np.corrcoef(a[u], b[u])[0, 1]
    return np.nan_to_num(rel)


def _safe_corr(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# Summarize tuning width, position dependence and edge preference.
# Reliable tuning is not automatically a localized place field.
def place_field_shape_metrics(curve, centers, cfg):
    """Characterize whether a spatial tuning curve is localized or ramp-like.

    Classification is intentionally descriptive, not a biological definition of
    a place cell.  Width is the contiguous region around the peak above half of
    the unit's min-max normalized range.  ramp_r is Pearson correlation with
    physical position.  Edge peaks are flagged rather than automatically thrown
    away so genuine boundary fields remain visible in the CSV.
    """
    y = np.asarray(curve, dtype=np.float64)
    y = np.nan_to_num(y, nan=np.nanmedian(y) if np.isfinite(y).any() else 0.0)
    lo, hi = float(np.min(y)), float(np.max(y))
    norm = (y - lo) / (hi - lo + 1e-8)
    peak = int(np.argmax(norm))

    above = norm >= 0.5
    left = peak
    while left > 0 and above[left - 1]:
        left -= 1
    right = peak
    while right < len(norm) - 1 and above[right + 1]:
        right += 1

    bin_width = float(np.median(np.diff(centers)))
    width = float((right - left + 1) * bin_width)
    ramp_r = _safe_corr(centers, y)
    edge_peak = bool(
        peak < cfg.edge_bins_for_flag or peak >= len(norm) - cfg.edge_bins_for_flag
    )

    # A unit is called localized only when it has a compact half-max field and
    # is not well described as a monotonic position ramp.  Edge fields are
    # retained if they satisfy those criteria; edge_peak is separately reported.
    localized = bool(
        width <= cfg.localized_halfmax_width_cm
        and abs(ramp_r) < cfg.ramp_abs_corr_threshold
    )
    ramp_like = bool(abs(ramp_r) >= cfg.ramp_abs_corr_threshold)

    return {
        "peak_bin": peak,
        "preferred_position": float(centers[peak]),
        "halfmax_width_cm": width,
        "ramp_r": ramp_r,
        "edge_peak": edge_peak,
        "localized": localized,
        "ramp_like": ramp_like,
    }


def classify_units_from_fit(H, pos, fit_mask, cfg):
    centers, fit_tuning = tuning(H, pos, fit_mask, cfg)
    rel = split_half_reliability(H[fit_mask], pos[fit_mask], cfg)
    rows = []
    for u in range(H.shape[-1]):
        met = place_field_shape_metrics(fit_tuning[u], centers, cfg)
        met.update(
            {
                "unit": int(u),
                "reliability": float(rel[u]),
                "reliable": bool(rel[u] > cfg.reliability_threshold),
            }
        )
        met["localized_reliable"] = bool(met["localized"] and met["reliable"])
        rows.append(met)
    return centers, fit_tuning, rel, pd.DataFrame(rows)


def plot_place_fields(ev, cfg, out_dir):
    """Original held-out plot plus field-shape metrics for every unit."""
    E = ev["pos"].shape[0]
    fit = np.arange(E) % 2 == 0
    test = ~fit
    fig, axes = plt.subplots(4, 2, figsize=(14, 14), sharex="col")
    rows = []

    for r, region in enumerate(["VIS", "HPC", "BG", "MOTOR"]):
        centers, a, rel, shape = classify_units_from_fit(
            ev[region], ev["pos"], fit, cfg
        )
        _, b = tuning(ev[region], ev["pos"], test, cfg)
        keep = rel > cfg.reliability_threshold
        # Report all units. Reliability selection and preferred bins use fit data only.
        for unit in range(a.shape[0]):
            preferred_bin = int(np.argmax(a[unit]))
            preferred_pos = float(centers[preferred_bin])
            candidates = [
                q
                for q in (
                    preferred_pos - cfg.motif_length,
                    preferred_pos + cfg.motif_length,
                )
                if 0 <= q <= cfg.corridor_len
            ]
            # GRU states are signed. Use excess activity above the FIT minimum;
            # clamp test excursions below that fixed baseline, without fitting to test.
            test_response = np.maximum(b[unit] - np.min(a[unit]), 0.0)
            contrasts = []
            if keep[unit]:
                for q in candidates:
                    qi = int(np.argmin(np.abs(centers - q)))
                    x, y = float(test_response[preferred_bin]), float(test_response[qi])
                    if x + y > 1e-8:
                        contrasts.append((x - y) / (x + y))
            row = shape.iloc[unit].to_dict()
            row.update(
                region=region,
                spatial_modulation_index=(
                    float(np.mean(contrasts)) if contrasts else np.nan
                ),
                smi_baseline=float(np.min(a[unit])),
                smi_definition="fit_min_shift_then_rectify",
            )
            rows.append(row)

        # No fallback: this plot shows ONLY units that actually satisfy the
        # reliability criterion.  If none pass, the panel is left empty and
        # annotated rather than silently re-including unreliable units.
        if keep.sum() == 0:
            axes[r, 0].text(
                0.5,
                0.5,
                f"No units pass reliability > {cfg.reliability_threshold:.2f}",
                ha="center",
                va="center",
                transform=axes[r, 0].transAxes,
            )
            axes[r, 0].set_ylabel(f"{region} units")
            axes[r, 0].set_title(f"{region}: preferred on split 1, shown on split 2")
            axes[r, 1].text(
                0.5,
                0.5,
                "No reliable units",
                ha="center",
                va="center",
                transform=axes[r, 1].transAxes,
            )
            axes[r, 1].set_title(f"{region}: preferred positions (all reliable)")
            continue

        pref = np.argmax(a[keep], axis=1)
        order = np.argsort(pref)
        B = b[keep]
        Z = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-6)
        axes[r, 0].imshow(
            Z[order],
            aspect="auto",
            origin="lower",
            extent=[0, cfg.corridor_len, 0, len(order)],
            vmin=-2.2,
            vmax=2.2,
        )
        axes[r, 0].axvline(cfg.reward_pos, ls="--", lw=1, color="white")
        axes[r, 0].set_ylabel(f"{region} units")
        axes[r, 0].set_title(f"{region}: preferred on split 1, shown on split 2")

        preferred_positions = centers[pref]
        axes[r, 1].hist(preferred_positions, bins=np.linspace(0, cfg.corridor_len, 21))
        axes[r, 1].axvline(cfg.reward_pos, ls="--", lw=1)
        axes[r, 1].set_title(f"{region}: preferred positions (all reliable)")

    axes[-1, 0].set_xlabel("Physical corridor position (cm)")
    axes[-1, 1].set_xlabel("Preferred physical position (cm)")
    fig.tight_layout()
    fig.savefig(out_dir / "place_fields_heldout.png", dpi=200)
    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "spatial_metrics.csv", index=False)
    df.to_csv(out_dir / "place_field_shape_metrics.csv", index=False)

    if df.empty:
        pd.DataFrame(
            columns=[
                "region",
                "n_units",
                "fraction_reliable",
                "fraction_localized_reliable",
                "fraction_ramp_like",
                "fraction_edge_peak",
                "median_halfmax_width_cm",
                "median_abs_ramp_r",
            ]
        ).to_csv(out_dir / "ramp_vs_localized_summary.csv", index=False)
        return df

    summary = (
        df.groupby("region")
        .agg(
            n_units=("unit", "count"),
            fraction_reliable=("reliable", "mean"),
            fraction_localized_reliable=("localized_reliable", "mean"),
            fraction_ramp_like=("ramp_like", "mean"),
            fraction_edge_peak=("edge_peak", "mean"),
            median_halfmax_width_cm=("halfmax_width_cm", "median"),
            median_abs_ramp_r=("ramp_r", lambda x: float(np.median(np.abs(x)))),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "ramp_vs_localized_summary.csv", index=False)
    return df


def plot_localized_place_fields(ev, metrics, cfg, out_dir):
    """Held-out heatmaps restricted to reliable, compact, non-ramp units."""
    E = ev["pos"].shape[0]
    fit = np.arange(E) % 2 == 0
    test = ~fit
    if metrics.empty:
        metrics = metrics.reindex(
            columns=[
                "region",
                "localized_reliable",
                "unit",
                "halfmax_width_cm",
                "ramp_r",
            ]
        )
    fig, axes = plt.subplots(4, 2, figsize=(14, 14), sharex="col")

    for r, region in enumerate(["VIS", "HPC", "BG", "MOTOR"]):
        centers, a = tuning(ev[region], ev["pos"], fit, cfg)
        _, b = tuning(ev[region], ev["pos"], test, cfg)
        sub = metrics[(metrics.region == region) & metrics.localized_reliable]
        units = sub.unit.astype(int).to_numpy()

        if len(units) == 0:
            axes[r, 0].text(
                0.5, 0.5, "No units pass localized criterion", ha="center", va="center"
            )
            axes[r, 0].set_xlim(0, 1)
            axes[r, 0].set_ylim(0, 1)
            axes[r, 1].text(0.5, 0.5, "No localized units", ha="center", va="center")
            continue

        pref = np.argmax(a[units], axis=1)
        order = np.argsort(pref)
        B = b[units]
        Z = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-6)
        axes[r, 0].imshow(
            Z[order],
            aspect="auto",
            origin="lower",
            extent=[0, cfg.corridor_len, 0, len(units)],
            vmin=-2.2,
            vmax=2.2,
        )
        axes[r, 0].axvline(cfg.reward_pos, ls="--", lw=1, color="white")
        axes[r, 0].set_ylabel(f"{region} units")
        axes[r, 0].set_title(
            f"{region}: localized only (N={len(units)}), split 1 -> split 2"
        )
        axes[r, 1].hist(centers[pref], bins=np.linspace(0, cfg.corridor_len, 21))
        axes[r, 1].axvline(cfg.reward_pos, ls="--", lw=1)
        axes[r, 1].set_title(f"{region}: localized preferred positions")

    axes[-1, 0].set_xlabel("Physical corridor position (cm)")
    axes[-1, 1].set_xlabel("Preferred physical position (cm)")
    fig.tight_layout()
    fig.savefig(out_dir / "place_fields_localized_only.png", dpi=200)
    plt.close(fig)


def plot_cross_gain(ev, cfg, out_dir, metrics=None):
    """Cross-gain test for all units and, separately, localized reliable units."""
    g = ev["gain"][:, 0]
    q1, q2 = np.quantile(g, [1 / 3, 2 / 3])
    fit = np.arange(len(g)) % 2 == 0
    # Unit selection uses fit episodes; high-gain display remains fully held out.
    low, high = (g <= q1) & fit, (g >= q2) & ~fit

    def one_plot(localized_only, filename, csvname):
        fig, axes = plt.subplots(4, 1, figsize=(10, 13.5), sharex=True)
        rows = []
        for ax, region in zip(axes, ["VIS", "HPC", "BG", "MOTOR"]):
            centers, a = tuning(ev[region], ev["pos"], low, cfg)
            _, b = tuning(ev[region], ev["pos"], high, cfg)

            if localized_only:
                if metrics is None:
                    units = np.arange(a.shape[0])
                elif metrics.empty:
                    units = np.array([], dtype=int)
                else:
                    sub = metrics[
                        (metrics.region == region) & metrics.localized_reliable
                    ]
                    units = sub.unit.astype(int).to_numpy()
            else:
                units = np.arange(a.shape[0])

            if len(units) == 0:
                ax.text(
                    0.5,
                    0.5,
                    "No units pass localized criterion",
                    ha="center",
                    va="center",
                )
                continue

            pa = np.argmax(a[units], 1)
            pb = np.argmax(b[units], 1)
            order = np.argsort(pa)
            Zraw = b[units]
            Z = (Zraw - Zraw.mean(1, keepdims=True)) / (
                Zraw.std(1, keepdims=True) + 1e-6
            )
            ax.imshow(
                Z[order],
                aspect="auto",
                origin="lower",
                extent=[0, cfg.corridor_len, 0, Z.shape[0]],
                vmin=-2.2,
                vmax=2.2,
            )
            ax.axvline(cfg.reward_pos, ls="--", lw=1, color="white")
            ax.set_ylabel(region + " units")
            suffix = "localized" if localized_only else "all"
            ax.set_title(
                f"{region}: low-gain fit -> held-out high-gain test ({suffix})"
            )

            for j, unit in enumerate(units):
                rows.append(
                    {
                        "region": region,
                        "unit": int(unit),
                        "localized_only": bool(localized_only),
                        "pref_low": float(centers[pa[j]]),
                        "pref_high": float(centers[pb[j]]),
                        "shift_cm": float(centers[pb[j]] - centers[pa[j]]),
                        "abs_shift_cm": float(abs(centers[pb[j]] - centers[pa[j]])),
                    }
                )
        axes[-1].set_xlabel("Physical corridor position (cm)")
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=200)
        plt.close(fig)
        pd.DataFrame(
            rows,
            columns=[
                "region",
                "unit",
                "localized_only",
                "pref_low",
                "pref_high",
                "shift_cm",
                "abs_shift_cm",
            ],
        ).to_csv(out_dir / csvname, index=False)

    one_plot(False, "place_fields_cross_gain.png", "cross_gain_stability.csv")
    one_plot(
        True,
        "place_fields_cross_gain_localized.png",
        "cross_gain_localized_stability.csv",
    )


def plot_field_shape_scatter(metrics, cfg, out_dir):
    if metrics.empty:
        metrics = metrics.reindex(
            columns=[
                "region",
                "localized_reliable",
                "unit",
                "halfmax_width_cm",
                "ramp_r",
            ]
        )
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5), sharey=True)
    for ax, region in zip(axes, ["VIS", "HPC", "BG", "MOTOR"]):
        sub = metrics[metrics.region == region]
        ax.scatter(sub["halfmax_width_cm"], np.abs(sub["ramp_r"]), s=25, alpha=0.75)
        ax.axvline(cfg.localized_halfmax_width_cm, ls="--", lw=1)
        ax.axhline(cfg.ramp_abs_corr_threshold, ls="--", lw=1)
        ax.set_title(region)
        ax.set_xlabel("Contiguous half-max width (cm)")
    axes[0].set_ylabel("|correlation with position| (ramp score)")
    fig.suptitle("Localized fields vs monotonic ramps")
    fig.tight_layout()
    fig.savefig(out_dir / "localized_vs_ramp_diagnostic.png", dpi=190)
    plt.close(fig)


def plot_behavior(ev, cfg, out_dir):
    g = ev["gain"][:, 0]
    q1, q2 = np.quantile(g, [1 / 3, 2 / 3])
    groups = {"low": g <= q1, "mid": (g > q1) & (g < q2), "high": g >= q2}
    edges = np.linspace(0, cfg.corridor_len, 41)
    centers = 0.5 * (edges[:-1] + edges[1:])
    plt.figure(figsize=(8, 4.8))
    rows = []
    for name, em in groups.items():
        p = ev["pos"][em].reshape(-1)
        a = ev["action"][em].reshape(-1)
        keep = p < cfg.corridor_len
        p, a = p[keep], a[keep]
        b = np.digitize(p, edges[1:-1])
        means = []
        for j in range(len(centers)):
            m = b == j
            val = float(a[m].mean()) if m.any() else np.nan
            means.append(val)
            rows.append(
                {"gain_group": name, "position": centers[j], "wheel_velocity": val}
            )
        plt.plot(centers, means, label=name)
    plt.axvline(cfg.reward_pos, ls="--", lw=1, label="reward")
    plt.axvline(cfg.corridor_len, ls=":", lw=1, label="corridor end")
    plt.xlabel("Physical position (cm)")
    plt.ylabel("Wheel velocity")
    plt.title("Motor velocity under hidden variable gain")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "motor_velocity_by_position_gain.png", dpi=190)
    plt.close()
    pd.DataFrame(rows).to_csv(
        out_dir / "motor_velocity_by_position_gain.csv", index=False
    )


def plot_motor_acceleration_by_position_gain(ev, cfg, out_dir):
    gain_ep = ev["gain"][:, 0]
    q1, q2 = np.quantile(gain_ep, [1 / 3, 2 / 3])
    groups = {
        "low gain": gain_ep <= q1,
        "middle gain": (gain_ep > q1) & (gain_ep < q2),
        "high gain": gain_ep >= q2,
    }
    edges = np.linspace(0, cfg.corridor_len, cfg.n_pos_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    rows = []
    plt.figure(figsize=(8.0, 4.8))
    for name, em in groups.items():
        p = ev["pos"][em].reshape(-1)
        dv = ev["delta_v"][em].reshape(-1)
        valid = p < cfg.corridor_len
        p, dv = p[valid], dv[valid]
        b = np.digitize(p, edges[1:-1])
        means = []
        for j in range(cfg.n_pos_bins):
            m = b == j
            val = float(np.mean(dv[m])) if np.any(m) else np.nan
            means.append(val)
            rows.append(
                {"gain_group": name, "position": centers[j], "mean_delta_v": val}
            )
        plt.plot(centers, means, label=name)
    plt.axhline(0.0, linewidth=0.8)
    plt.axvline(cfg.reward_pos, linestyle="--", linewidth=1.0, label="reward")
    plt.xlabel("Physical corridor position (cm)")
    plt.ylabel(r"Mean MOTOR $\Delta v$")
    plt.title("Learned accelerate / maintain / decelerate policy")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "motor_acceleration_by_position_gain.png", dpi=190)
    plt.close()
    pd.DataFrame(rows).to_csv(
        out_dir / "motor_acceleration_by_position_gain.csv", index=False
    )


# ============================================================
# Training cache helpers
# ============================================================


# Describe settings that determine checkpoint compatibility.
# Do not relax this comparison merely to load a different model generation.
def _training_signature(cfg: Config):
    """Config subset that must match before cached weights are reused.

    Plotting / analysis settings are intentionally excluded so you can edit
    plotting code, bin counts, thresholds, labels, etc. without retraining.
    """
    keys = [
        "sensory_channel_dim",
        "sensory_projection_seed",
        "seed",
        "lesion_hpc",
        "corridor_len",
        "blank_length_cm",
        "reward_pos",
        "reward_probability",
        "gain_min",
        "gain_max",
        "horizon",
        "random_dwell_max",
        "A_positions",
        "B_positions",
        "motif_length",
        "n_visual_feature_units",
        "visibility_length_cm",
        "size_offset_cm",
        "visual_noise",
        "action_max",
        "actuator_delay",
        "process_noise",
        "progress_reward",
        "movement_reward_coef",
        "speed_threshold",
        "overspeed_penalty_coef",
        "reward_cross_bonus",
        "reward_slow_bonus",
        "reward_slow_speed",
        "end_bonus",
        "timeout_penalty",
        "step_cost",
        "control_cost",
        "accel_cost",
        "jerk_cost",
        "D_mv",
        "D_mh",
        "D_vh",
        "D_hv",
        "D_vb",
        "D_vm",
        "D_hm",
        "D_hb",
        "D_bm",
        "vis_hidden",
        "hpc_hidden",
        "bg_hidden",
        "motor_hidden",
        "comm_dim",
        "motor_context_dim",
        "vis_bg_context_dim",
        "bg_motor_context_dim",
        "bg_reward_basis_dim",
        "delta_v_max",
        "visual_horizons",
        "hpc_gammas",
        "hpc_max_missing_future_mass",
        "bg_value_gammas",
        "bg_reward_horizons",
        "rep_batch_size",
        "rep_updates_per_rollout",
        "rep_lr",
        "rep_weight_decay",
        "w_vis",
        "w_hpc",
        "w_context",
        "w_vis_motor_comm",
        "w_hpc_motor_comm",
        "w_activity",
        "n_envs",
        "updates",
        "rollout_len",
        "ppo_epochs",
        "minibatch_size",
        "lr_motor",
        "lr_bg",
        "lr_comm_motor",
        "lr_comm_bg",
        "bg_basis_loss_coef",
        "bg_value_loss_coef",
        "bg_event_loss_coef",
        "bg_comm_loss_coef",
        "bg_vigor_shaping_coef",
        "bg_imminence_temperature",
        "gamma_rl",
        "gae_lambda",
        "clip_eps",
        "entropy_coef",
        "value_coef",
        "max_grad_norm",
    ]
    d = asdict(cfg)
    sig = {k: d[k] for k in keys}
    if cfg.reward_delivery_max_speed is not None:
        sig["reward_delivery_max_speed"] = cfg.reward_delivery_max_speed
        sig["reward_delivery_rule"] = "physical_crossing_applied_speed_gate_v1"
    if cfg.disconnect_hpc_motor:
        sig["disconnect_hpc_motor"] = "both_directions_zero_messages_v1"
    if cfg.sensory_delay:
        sig["sensory_delay"] = cfg.sensory_delay
        sig["sensory_transport_rule"] = "coherent_visual_tag_outcome_zero_padded_v1"
    sig["environment_rule"] = "movement_dependent_blank_segment_probabilistic_reward_v2"
    sig["communication_learning_rule"] = (
        "hpc_module_only_received_vis_fixed_features_v1"
    )
    if cfg.bg_target_rule == "legacy_unmasked_v3":
        sig["bg_reward_supervision"] = "strict_future_vis_tag_targets_terminal_drain_v3"
    elif cfg.bg_target_rule == "masked_future_v4":
        sig["bg_reward_supervision"] = "strict_future_vis_tag_targets_masked_v4"
        sig["bg_max_missing_future_mass"] = cfg.bg_max_missing_future_mass
    else:
        raise ValueError(f"Unknown BG target rule: {cfg.bg_target_rule}")
    sig["training_history_schema"] = "movement_reward_soft_speed_limit_bg_imminence_v1"
    return sig


def config_from_checkpoint(checkpoint):
    """Recover historical supervision explicitly; new Config() defaults to masked BG."""
    values = dict(checkpoint["config"])
    values.setdefault("bg_target_rule", "legacy_unmasked_v3")
    return Config(**values)


def _cache_matches(checkpoint, cfg: Config):
    cached_sig = checkpoint.get("training_signature")
    if cached_sig is None:
        # Backward compatibility with older checkpoint.pt files from this script.
        cached_cfg = checkpoint.get("config")
        if cached_cfg is None:
            return False
        current = _training_signature(cfg)
        return all(cached_cfg.get(k) == v for k, v in current.items())
    # Checkpoints created before lesion support necessarily had an intact HPC.
    cached_sig = dict(cached_sig)
    cached_sig.setdefault("lesion_hpc", False)
    return cached_sig == _training_signature(cfg)


# Require the saved history fields needed by the training diagnostics.
def _behavior_history_cache_is_complete(out_dir: Path):
    """Require historical MOTOR metrics needed by learning-diagnostic plots."""
    p = out_dir / "bg_motor_training.csv"
    if not p.exists():
        return False
    try:
        cols = set(pd.read_csv(p, nrows=2).columns)
    except Exception:
        return False
    required = {
        "mean_episode_return",
        "completion_rate",
        "reward_crossing_rate",
        "mean_reward_crossing_speed",
        "mean_time_to_end",
        "mean_bg_imminence",
        "mean_bg_vigor_penalty",
        "mean_external_reward",
    }
    return required.issubset(cols)


def load_or_train_models(cfg: Config, out_dir: Path):
    """Reuse trained weights when possible; otherwise train and cache them."""
    checkpoint_path = out_dir / "checkpoint.pt"
    if checkpoint_path.exists() and not cfg.force_retrain:
        existing = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
        if not _cache_matches(existing, cfg):
            raise ValueError(
                "Legacy/incompatible checkpoint: use a new output directory "
                "for corrected training, or the archived legacy script to evaluate it."
            )
    V = cfg.n_visual_feature_units + 2
    rep = PredictiveVisHpc(cfg, V).to(DEVICE)

    if (
        cfg.reuse_cached_training
        and not cfg.force_retrain
        and checkpoint_path.exists()
        and _behavior_history_cache_is_complete(out_dir)
    ):
        print(f"\nLoading cached training from: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=DEVICE)
        if _cache_matches(ckpt, cfg):
            bg = BasalGanglia(cfg).to(DEVICE)
            motor = MotorPolicy(cfg, V).to(DEVICE)
            rep.load_state_dict(ckpt["representation_state_dict"])
            bg.load_state_dict(ckpt["bg_state_dict"])
            motor.load_state_dict(ckpt["motor_state_dict"])
            print(
                "Cache matches training configuration; skipping VIS-HPC, BG, and MOTOR training."
            )
            return rep, bg, motor, True
        print(
            "Cached checkpoint does not match the current training configuration; retraining."
        )

    print(
        "\nNo compatible cached training found (or force_retrain=True). Training models..."
    )
    bg, motor, _ = train_motor(rep, cfg, out_dir)
    torch.save(
        {
            "config": asdict(cfg),
            "training_signature": _training_signature(cfg),
            "representation_state_dict": rep.state_dict(),
            "bg_state_dict": bg.state_dict(),
            "motor_state_dict": motor.state_dict(),
        },
        checkpoint_path,
    )
    print(f"Saved training cache to: {checkpoint_path}")
    return rep, bg, motor, False


# ============================================================
# Main
# ============================================================


# Train or restore a compatible cache, then regenerate evaluation diagnostics.
def main():
    cfg = CFG
    set_seed(cfg.seed)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(
        f"Repeated laps: {cfg.corridor_len:g}-cm corridor + {cfg.blank_length_cm:g}-cm blank; {cfg.horizon}-step sessions"
    )
    print(f"Reward delivery probability per crossing: {cfg.reward_probability:.0%}")
    print("Device:", DEVICE)
    print("Hidden variable gain:", cfg.gain_min, "to", cfg.gain_max)
    print("VIS horizons:", cfg.visual_horizons)
    print("HPC received-VIS successor discounts:", cfg.hpc_gammas)
    print(
        "HPC inputs and targets: delayed module messages only; no direct raw sensory supervision."
    )
    print(
        "Training: all modules and communication heads learn from each policy rollout; no pretraining"
    )
    print(
        "Communication delays are imposed only by queues; no sender receives a delay-shifted communication target."
    )
    print(
        "VIS<->HPC learn from receiver prediction losses; HPC/VIS->BG from BG reward loss; VIS/HPC/BG->MOTOR from PPO."
    )
    print(
        f"VIS->BG: {cfg.vis_bg_context_dim}-dim learned state + innate reward tag, delayed {cfg.D_vb} steps."
    )
    print(
        "BG predicts future received reward tags; no direct environment-event supervision."
    )

    rep, bg, motor, used_cache = load_or_train_models(cfg, out)
    if used_cache:
        print(
            "Recomputing evaluation and plots from cached VIS-HPC-BG-MOTOR weights only."
        )

    # Learning curves are read from the cached training history.
    plot_motor_learning_diagnostics(out)

    ev = evaluate(rep, bg, motor, cfg)
    metrics = plot_place_fields(ev, cfg, out)
    plot_localized_place_fields(ev, metrics, cfg, out)
    plot_field_shape_scatter(metrics, cfg, out)
    plot_cross_gain(ev, cfg, out, metrics=metrics)
    plot_behavior(ev, cfg, out)
    plot_motor_acceleration_by_position_gain(ev, cfg, out)
    plot_bg_reward_expectation(ev, cfg, out)

    # Compact diagnostics printed after the figures are saved.
    shape_summary = pd.read_csv(out / "ramp_vs_localized_summary.csv")
    print("\nLocalized-field / ramp summary:")
    print(shape_summary.to_string(index=False))
    cg = pd.read_csv(out / "cross_gain_localized_stability.csv")
    if len(cg):
        cg_summary = (
            cg.groupby("region")["abs_shift_cm"]
            .agg(["median", "mean", "count"])
            .reset_index()
        )
        print("\nCross-gain preferred-position stability, localized units only:")
        print(cg_summary.to_string(index=False))

    print("\nMean held-out SMI by region:")
    print(metrics.groupby("region")["spatial_modulation_index"].mean().to_string())
    print("\nSaved to:", out.resolve())


if __name__ == "__main__":
    import argparse
    from ._paths import ARTIFACTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "training")
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--updates", type=int, default=1200)
    parser.add_argument("--device", default=CFG.device)
    parser.add_argument(
        "--sensory-delay",
        type=int,
        default=0,
        help="Environment-to-VIS sensory packet delay in steps (historical default: 0).",
    )
    parser.add_argument(
        "--communication-delay-scale",
        type=int,
        default=2,
        help="Multiply VIS/HPC/BG pathway delays; preserve MOTOR efference-copy and actuator delays (default: 2).",
    )
    args = parser.parse_args()
    CFG = Config(
        out_dir=str(args.out),
        seed=args.seed,
        updates=args.updates,
        device=args.device,
        sensory_delay=args.sensory_delay,
    )
    from ._delays import scaled_communication_config, delay_description

    if args.communication_delay_scale < 1:
        parser.error("--communication-delay-scale must be >=1")
    CFG = scaled_communication_config(CFG, args.communication_delay_scale)
    print("Effective delay configuration:", delay_description(CFG), flush=True)
    DEVICE = torch.device(CFG.device)
    VIS_W, VIS_B = make_visual_detector_bank(CFG)
    main()
