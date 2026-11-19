"""Causal delayed-control task with configurable persistence and command probes.

New task only: no existing checkpoints or study results are modified.
State x[t] is observed before issuing u[t]; u[t] first affects x[t+DA+1].
All modules must receive the ACTUAL probed command in efference-copy channels.
"""

# Environment and local sensory targets shared by all three conditions.
# TaskConfig contains the task parameters; TrackingTask owns state, target,
# command delays, and random command perturbations (probes). local_sensory_targets
# aligns future sensory teaching values without exposing them as online inputs.
# The selected manuscript parameters are stored in task_config.json.

from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class TaskConfig:
    persistence: float = 0.5
    probe_amplitude: float = 0.5
    probe_probability: float = 0.25
    noise_sd: float = 0.025
    sensory_delay: int = 3
    action_delay: int = 10
    efference_delay: int = 2
    communication_delay: int = 2
    horizon: int = 128
    target_kind: str = "multisine"
    plant_kind: str = "linear"
    steady_state_authority: float = 1.2
    probe_start: int = 20
    probe_mode: str = "bounded_mix"

    def __post_init__(self):
        if not 0 <= self.persistence < 1:
            raise ValueError("Persistence must lie in [0,1).")
        if (
            not 0 <= self.probe_probability <= 1
            or self.probe_amplitude < 0
            or self.noise_sd < 0
        ):
            raise ValueError("Invalid probe/noise settings.")
        if self.target_kind not in ["multisine", "sine"] or self.plant_kind not in [
            "linear",
            "original",
        ]:
            raise ValueError("Unknown target or plant.")
        if self.probe_mode not in ["additive", "bounded_mix"] or (
            self.probe_mode == "bounded_mix" and self.probe_amplitude > 1
        ):
            raise ValueError("Unknown probe mode or mixing amplitude outside [0,1].")
        if (
            min(
                self.sensory_delay,
                self.action_delay,
                self.efference_delay,
                self.communication_delay,
            )
            < 1
        ):
            raise ValueError("This implementation requires positive delays.")

    @property
    def gain(self):
        # Equal maximum deterministic steady-state authority across a values.
        return self.steady_state_authority * (1 - self.persistence) / np.tanh(1.0)

    def to_dict(self):
        return asdict(self)


# Vectorized episodes with independent random streams for targets, noise and probes.
# Keeping probe randomness separate makes matched omission comparisons reproducible.
class TrackingTask:
    def __init__(self, config, episodes, seed):
        self.config, self.n, self.seed = config, episodes, seed
        streams = [
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
        ]
        initial_rng, target_rng, noise_rng, probe_rng = streams
        h = config.horizon
        self.t = 0
        self.x = np.zeros((episodes, h + 1), dtype=np.float64)
        self.x[:, 0] = initial_rng.uniform(-1, 1, episodes)
        phases = target_rng.uniform(0, 2 * np.pi, (episodes, 3))
        periods = target_rng.uniform(
            [40.0, 65.0, 100.0], [65.0, 100.0, 150.0], (episodes, 3)
        )
        weights = target_rng.uniform(0.5, 1.5, (episodes, 3))
        weights = 0.9 * weights / weights.sum(axis=1, keepdims=True)
        time = np.arange(h + 1)[None, :, None]
        if config.target_kind == "multisine":
            self.target = (
                weights[:, None, :]
                * np.sin(2 * np.pi * time / periods[:, None, :] + phases[:, None, :])
            ).sum(axis=2)
        else:
            self.target = 0.9 * np.sin(
                2 * np.pi * np.arange(h + 1)[None, :] / 90 + phases[:, :1]
            )
        self.periods, self.phases, self.weights = periods, phases, weights
        self.noise = noise_rng.normal(0, config.noise_sd, (episodes, h))
        active = probe_rng.random((episodes, h)) < config.probe_probability
        signs = probe_rng.choice([-1.0, 1.0], (episodes, h))
        self.probes = active * signs * config.probe_amplitude
        self.probes[:, : config.probe_start] = 0
        self.nominal = np.zeros((episodes, h))
        self.issued = np.zeros((episodes, h))
        self.applied = np.zeros((episodes, h))
        self.clipped = np.zeros((episodes, h), dtype=bool)

    def observe(self):
        """Only causal sensory values and already-received command copies."""
        c, t = self.config, self.t
        sensory_time = max(0, t - c.sensory_delay)
        sensory = np.column_stack(
            [self.x[:, sensory_time], self.target[:, sensory_time]]
        )
        efference = (
            self.issued[:, t - c.efference_delay].copy()
            if t >= c.efference_delay
            else np.zeros(self.n)
        )
        return sensory, efference

    def step(self, nominal_command):
        c, t = self.config, self.t
        if t >= c.horizon:
            raise ValueError("Episode ended.")
        nominal = np.asarray(nominal_command, dtype=float)
        if (
            nominal.shape != (self.n,)
            or not np.isfinite(nominal).all()
            or (np.abs(nominal) > 1 + 1e-10).any()
        ):
            raise ValueError("Commands must have shape (episodes,) and lie in [-1,1].")
        pulse = self.probes[:, t]
        proposed = (
            (1 - np.abs(pulse)) * nominal + pulse
            if c.probe_mode == "bounded_mix"
            else nominal + pulse
        )
        actual = np.clip(proposed, -1, 1)
        self.nominal[:, t], self.issued[:, t] = nominal, actual
        self.clipped[:, t] = np.abs(proposed) > 1
        applied = (
            self.issued[:, t - c.action_delay]
            if t >= c.action_delay
            else np.zeros(self.n)
        )
        self.applied[:, t] = applied
        x = self.x[:, t]
        if c.plant_kind == "original":
            self.x[:, t + 1] = (
                0.93 * x
                + 0.32 * np.tanh(applied)
                + 0.06 * np.sin(1.7 * x)
                + self.noise[:, t]
            )
        else:
            self.x[:, t + 1] = (
                c.persistence * x + c.gain * np.tanh(applied) + self.noise[:, t]
            )
        self.t += 1
        return actual.copy()


def local_sensory_targets(sensed, objective, horizons=11):
    """Build future sensory targets with shape [T-H, episodes, 2H].

    The manuscript predictive model uses objective='prediction'. Its no-EC
    control reconstructs the current two-dimensional sensory input directly;
    it does not use the repeated-output reconstruction option in this helper.
    """
    if objective not in ["prediction", "reconstruction"]:
        raise ValueError("Objective must be prediction or reconstruction.")
    count = sensed.shape[0] - horizons
    if count <= 0:
        raise ValueError("Not enough time steps.")
    parts = [
        sensed[k : k + count] if objective == "prediction" else sensed[:count]
        for k in range(1, horizons + 1)
    ]
    if isinstance(sensed, np.ndarray):
        return np.concatenate(parts, axis=-1)
    import torch

    return torch.cat(parts, dim=-1)
