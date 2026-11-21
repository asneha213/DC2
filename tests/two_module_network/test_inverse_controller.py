"""Timing and information-boundary checks for the fixed inverse reference."""

from dataclasses import replace
import numpy as np
from two_module_network.task import TaskConfig
from two_module_network.task import TrackingTask
from two_module_network._support.factorial.inverse_controller import command
from two_module_network._support.factorial.inverse_controller import replay


def test_queue_prediction_and_inverse_hit_noiseless_future_target():
    cfg = replace(TaskConfig(), noise_sd=0, probe_probability=0)
    env = replay(cfg, 1103, 8, "preview")
    # Commands issued at zero first affect x[delay+1]. Exact inversion applies
    # whenever the required command is not saturated (startup can saturate).
    valid = np.abs(env.nominal[:, : cfg.horizon - cfg.action_delay]) < 1 - 1e-12
    np.testing.assert_allclose(
        env.x[:, cfg.action_delay + 1 :][valid],
        env.target[:, cfg.action_delay + 1 :][valid],
        atol=1e-12,
        rtol=0,
    )


def test_saturation_and_history_only_inputs():
    cfg = TaskConfig()
    state = np.array([0.3, -0.4])
    history = np.array([[0.7, -0.3], [-0.8, 0.2]])
    nominal, predicted = command(state, history, np.array([100.0, -100.0]), cfg, 2)
    np.testing.assert_allclose(nominal, [1.0, -1.0], atol=1e-15)
    manual = state.copy()
    for k in range(10):
        u = np.zeros(2) if k < 8 else history[:, k - 8]
        manual = cfg.persistence * manual + cfg.gain * np.tanh(u)
    np.testing.assert_array_equal(predicted, manual)
