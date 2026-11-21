"""Validate the matched experimental manipulations and unchanged PPO baseline."""

from types import SimpleNamespace
import numpy as np
import torch
import pytest
from two_module_network.configuration import training_settings
from threadpoolctl import threadpool_limits
from two_module_network import predictive_communication as original
from two_module_network._support.factorial import training
from two_module_network._paths import checkpoint_path
from two_module_network.task import local_sensory_targets


def test_matched_initialization_and_parameter_counts():
    states = []
    for condition in training.CONDITIONS:
        torch.manual_seed(17)
        a, b = training.build_models(condition)
        assert (a.gru.input_size, a.gru.hidden_size, a.local.out_features) == (
            3,
            64,
            22,
        )
        assert (b.gru.input_size, b.gru.hidden_size) == (22, 64)
        states.append([p.detach().clone() for m in (a, b) for p in m.parameters()])
    for state in states[1:]:
        for x, y in zip(states[0], state):
            assert torch.equal(x, y)


def test_target_windows_and_content():
    s = torch.arange(128 * 2 * 2).reshape(128, 2, 2).float()
    prediction = local_sensory_targets(s, "prediction", 11)
    reconstruction = local_sensory_targets(s, "reconstruction", 11)
    assert prediction.shape == reconstruction.shape == (117, 2, 22)
    for k in range(11):
        assert torch.equal(prediction[:, :, 2 * k : 2 * k + 2], s[k + 1 : k + 118])
        assert torch.equal(reconstruction[:, :, 2 * k : 2 * k + 2], s[:117])


def test_predictive_ec_training_matches_original(tmp_path):
    saved = {"args": training_settings()}
    values = {
        **saved["args"],
        "updates": 3,
        "envs": 3,
        "eval_episodes": 5,
        "eval_every": 1,
        "batch_envs": 4,
        "print_every": 3,
    }
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        a = original.run(
            "prediction",
            7,
            SimpleNamespace(**{**values, "out": str(tmp_path / "old")}),
            torch.device("cpu"),
        )
        b = training.run(
            "prediction_ec",
            7,
            SimpleNamespace(**{**values, "out": str(tmp_path / "new")}),
            torch.device("cpu"),
        )
    for model in ("A", "B"):
        assert a[1][model].keys() == b[1][model].keys()
        for k in a[1][model]:
            assert torch.equal(a[1][model][k], b[1][model][k]), k
    for key in ("true_mae", "true_mse", "delayed_return", "local_loss"):
        assert a[0][key] == b[0][key]
    for x, y in zip(a[2], b[2]):
        for key in ("true_mae", "true_mse", "local_loss", "pi", "v", "approx_kl"):
            assert x[key] == y[key]


@pytest.mark.requires_files("results_decorrelated_three_training/prediction_seed_1/checkpoints/prediction_seed_1_best.pt")
def test_replay_matches_manuscript_predictive_model():
    from two_module_network._support.factorial.figure2c_e import replay
    from two_module_network._support._evaluation import replay as old_replay
    from two_module_network._support._evaluation import restore
    a,b,saved=restore(checkpoint_path('prediction',1))
    for remove in (False,True):
        x=old_replay(a,b,saved,91000001,3,remove)
        y=replay(a,b,saved,'prediction_ec',91000001,3,remove)
        for field in ('x','target','issued','nominal','applied'):
            np.testing.assert_array_equal(getattr(x,field),getattr(y,field))


def test_zeroed_ec_is_unavailable_in_both_objectives():
    from two_module_network._support.factorial.figure2c_e import replay
    a,b=training.build_models('prediction_ec')
    saved={'args': training_settings()}
    # With identical weights, both no-EC labels must use exactly the same inputs.
    x=replay(a,b,saved,'prediction_no_ec',91000002,3)
    y=replay(a,b,saved,'reconstruction_no_ec',91000002,3)
    z=replay(a,b,saved,'prediction_ec',91000002,3,remove_ec=True)
    np.testing.assert_array_equal(x.x,y.x)
    np.testing.assert_array_equal(x.x,z.x)
