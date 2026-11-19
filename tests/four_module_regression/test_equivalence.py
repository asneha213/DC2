"""Frozen-source structural and deterministic training regression checks."""

import ast
import importlib.util
import sys
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import torch
import pytest
from four_module_network import predictive_communication as model

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "scrap/four_module_refactor_reference_2026-11-10"


def load_reference(name):
    spec = importlib.util.spec_from_file_location(
        "four_reference_" + name, REFERENCE / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def definitions(path):
    source = path.read_text()
    # The sensory-delay extension aligns reward labels to physical delivery.
    # At zero delay reward_event and vis_reward_tag are identical.
    source = source.replace('''    delay = config.sensory_delay
    expected_tag = np.zeros_like(ev["reward_event"])
    if delay:
        expected_tag[:, delay:] = ev["reward_event"][:, :-delay]
    else:
        expected_tag = ev["reward_event"]
    np.testing.assert_array_equal(expected_tag, ev["vis_reward_tag"])''',
        '    np.testing.assert_array_equal(ev["reward_event"], ev["vis_reward_tag"])')
    source = source.replace('label = float(ev["reward_event"][session, time])',
                            'label = float(ev["vis_reward_tag"][session, time])')
    return {
        n.name: ast.dump(n, include_attributes=False)
        for n in ast.parse(source.replace("model.config_from_checkpoint(checkpoint)", 'model.Config(**checkpoint["config"])')).body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
    }


@pytest.mark.requires_files("scrap/four_module_refactor_reference_2026-11-10")
def test_model_unchanged_outside_explicit_bg_correction():
    # Normalize the earlier target-map freeze; explicitly scope the BG correction
    # below and retain structural equality for every unrelated definition.
    source = Path(model.__file__).read_text()
    freeze = "        self.target_basis_projection.requires_grad_(False)\n"
    assert source.count(freeze) == 1
    current = {
        n.name: ast.dump(n, include_attributes=False)
        for n in ast.parse(source.replace(freeze, "")).body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
    }
    reference = definitions(REFERENCE / "predictive_context_four_module_hpc_module_only.py")
    # Intentional BG finite-window correction, covered by test_bg_target_masks.
    changed = {"Config", "bg_discounted_targets", "bg_event_targets", "update_bg",
               "_training_signature", "bg_masked_head_mean", "config_from_checkpoint",
               "VariableGainCorridor", "PredictiveVisHpc"}  # Sensory transport and HPC<->MOTOR ablation tests.
    assert {k:v for k,v in current.items() if k not in changed} == {
        k:v for k,v in reference.items() if k not in changed}


@pytest.mark.requires_files("scrap/four_module_refactor_reference_2026-11-10")
def test_analysis_calculations_unchanged():
    for new, old, names in [
        ("_cost", "analyze_activity_cost_proxies", None),
        ("_bold", "simulate_activity_bold", None),
        ("_signals", "simulate_rpe_bold", None),
        ("_common", "run_transient_silencing", None),
        (
            "_encoding",
            "analyze_timevarying_selectivity",
            ["normalize", "fit", "score", "run", "draw"],
        ),
        ("_figure6_analysis", "replicate_module_only_figure6", ["collect", "design"]),
        (
            "figure5a_d",
            "plot_four_module_hpc_module_only_placefields",
            ["lap_splits", "sample_tuning"],
        ),
    ]:
        a = definitions(ROOT / "four_module_network" / f"{new}.py")
        b = definitions(REFERENCE / f"{old}.py")
        for name in names or a:
            assert a[name] == b[name], (new, name)


@pytest.mark.requires_files("scrap/four_module_refactor_reference_2026-11-10")
def test_short_training_and_evaluation_bitwise_equal(tmp_path):
    old = load_reference("predictive_context_four_module_hpc_module_only")
    torch.set_num_threads(1)
    outputs = []
    for i, module in enumerate([old, model]):
        out = tmp_path / str(i)
        out.mkdir()
        cfg = replace(
            module.Config(),
            device="cpu",
            n_envs=2,
            horizon=40,
            rollout_len=40,
            updates=3,
            ppo_epochs=1,
            rep_updates_per_rollout=1,
            eval_episodes=2,
            minibatch_size=256,
            out_dir=str(out),
        )
        if module is model:
            cfg = replace(cfg, bg_target_rule="legacy_unmasked_v3")
        module.DEVICE = torch.device("cpu")
        module.set_seed(cfg.seed)
        module.VIS_W, module.VIS_B = module.make_visual_detector_bank(cfg)
        rep, bg, motor, _ = module.load_or_train_models(cfg, out)
        outputs.append(
            (
                [
                    {k: v.clone() for k, v in n.state_dict().items()}
                    for n in [rep, bg, motor]
                ],
                module.evaluate(rep, bg, motor, cfg),
                pd.read_csv(out / "bg_motor_training.csv"),
            )
        )
    for a, b in zip(outputs[0][0], outputs[1][0]):
        assert a.keys() == b.keys()
        for k in a:
            assert torch.equal(a[k], b[k]), k
    for k in outputs[0][1]:
        np.testing.assert_array_equal(outputs[0][1][k], outputs[1][1][k])
    pd.testing.assert_frame_equal(outputs[0][2], outputs[1][2], check_exact=True)
