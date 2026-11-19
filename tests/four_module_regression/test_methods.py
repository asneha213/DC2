"""HPC information boundary, delays, local gradients, and four-module smoke run."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import pytest
from four_module_network import predictive_communication as m
from .test_equivalence import load_reference




class ModuleOnlyHpc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        m.DEVICE = torch.device("cpu")

    def config(self, **kwargs):
        return replace(m.Config(), device="cpu", hpc_gammas=(0.8, 0.9), **kwargs)

    @pytest.mark.requires_files("scrap/four_module_refactor_reference_2026-11-10")
    def test_legacy_training_signature_is_rejected(self):
        original = load_reference("predictive_context_multitimescale_sensory_successor_joint")
        self.assertFalse(m._cache_matches(
            {"training_signature": original._training_signature(original.Config())},
            self.config(),
        ))

    def test_bg_target_projection_is_fixed_across_updates_and_reload(self):
        c = self.config()
        r = m.PredictiveVisHpc(c, 34)
        bg = m.BasalGanglia(c)
        before = {k: v.clone() for k, v in bg.target_basis_projection.state_dict().items()}
        head_before = {k: v.clone() for k, v in bg.reward_basis_head.state_dict().items()}
        self.assertTrue(all(not p.requires_grad for p in bg.target_basis_projection.parameters()))
        # Match production optimizer membership, including the frozen map.
        opt = torch.optim.Adam(
            [p for n, p in bg.named_parameters() if not n.startswith("to_motor.")]
            + list(r.h_to_bg.parameters()) + list(r.v_to_bg.parameters()),
            lr=c.lr_bg,
        )
        t, b = 8, 2
        data = {
            "bg_reward_event": torch.randint(0, 2, (t, b)).float(),
            "bg_reward_event_tail": torch.zeros(c.D_vb + 1, b),
            "src_hH_hb": torch.randn(t, b, c.hpc_hidden),
            "valid_hb": torch.ones(t, b, 1),
            "src_hV_vb": torch.randn(t, b, c.vis_hidden),
            "valid_vb": torch.ones(t, b, 1),
            "hB": torch.randn(t, b, c.bg_hidden),
        }
        for _ in range(3):
            m.update_bg(r, bg, opt, data, c)
            for p in bg.target_basis_projection.parameters():
                self.assertIsNone(p.grad)
                self.assertNotIn(p, opt.state)
            for k, v in bg.target_basis_projection.state_dict().items():
                self.assertTrue(torch.equal(v, before[k]))
        self.assertTrue(any(
            not torch.equal(v, head_before[k])
            for k, v in bg.reward_basis_head.state_dict().items()
        ))
        restored = m.BasalGanglia(c)
        restored.load_state_dict(bg.state_dict())
        self.assertTrue(all(not p.requires_grad for p in restored.target_basis_projection.parameters()))
        for k, v in restored.target_basis_projection.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))

    def test_delivered_features_and_online_replay_match(self):
        c = self.config()
        r = m.PredictiveVisHpc(c, 34)
        v, a = torch.rand(2, 35, 34), torch.rand(2, 35, 1)
        out = r.forward_sequence(v, a)
        expected = torch.zeros(2, 35, c.sensory_channel_dim)
        expected[:, c.D_vh :] = r.sensory_message(v[:, : -c.D_vh])
        torch.testing.assert_close(out["received_sensory"], expected)
        specs = [
            (c.D_mv, (2, 1)),
            (c.D_mh, (2, 1)),
            (c.D_vh, (2, r.vis_hpc_width)),
            (c.D_hv, (2, c.comm_dim)),
            (c.D_vm, (2, len(c.visual_horizons), 34)),
            (c.D_hm, (2, c.motor_context_dim)),
            (c.D_hb, (2, c.comm_dim)),
        ]
        queues = [m.TensorDelayQueue(d, shape, m.DEVICE) for d, shape in specs]
        hv, hh = torch.zeros(2, c.vis_hidden), torch.zeros(2, c.hpc_hidden)
        for t in range(35):
            hv, hh = m.representation_step(r, v[:, t], a[:, t], hv, hh, *queues, c)
            torch.testing.assert_close(hv, out["h_vis"][:, t])
            torch.testing.assert_close(hh, out["h_hpc"][:, t])

    def test_hpc_loss_only_sees_received_features_and_local_gradients(self):
        c = self.config()
        r = m.PredictiveVisHpc(c, 34)
        v, a = torch.rand(2, 40, 34), torch.rand(2, 40, 1)
        received = r.forward_sequence(v, a)["received_sensory"]
        target_fn = m.sensory_successor_targets

        def checked(x, *args):
            self.assertFalse(x.requires_grad)
            torch.testing.assert_close(x, received)
            return target_fn(x, *args)

        with patch.object(m, "sensory_successor_targets", side_effect=checked):
            _, stats = m.representation_loss(r, v, a, c)
        stats["hpc_successor_features"].backward()
        for module in (r.hpc_rnn, r.v_to_h, r.successor_feature_head):
            self.assertGreater(
                sum(
                    p.grad.abs().sum().item()
                    for p in module.parameters()
                    if p.grad is not None
                ),
                0,
            )
        for module in (r.vis_rnn, r.h_to_v):
            self.assertTrue(
                all(p.grad is None or not p.grad.any() for p in module.parameters())
            )
        self.assertNotIn("fixed_sensory_projection", dict(r.named_parameters()))
        _, mask = m.hpc_local_loss(
            torch.zeros(2, 40, 2, c.sensory_channel_dim), received, c
        )
        self.assertFalse(mask[:, : c.D_vh].any())
        self.assertTrue(mask[:, c.D_vh].all())

    def test_blocking_vis_packets_blocks_sensory_access_in_prediction_and_loss(self):
        c = self.config()
        r = m.PredictiveVisHpc(c, 34)
        a = torch.rand(2, 40, 1)

        def blocked(h, visual):
            return torch.zeros(len(h), r.vis_hpc_width)

        with patch.object(r, "vis_hpc_packet", side_effect=blocked):
            x = r.forward_sequence(torch.zeros(2, 40, 34), a)
            y = r.forward_sequence(torch.randn(2, 40, 34) * 100, a)
        for key in ("h_hpc", "successor_feature_pred", "received_sensory"):
            torch.testing.assert_close(x[key], y[key])
        lx, _ = m.hpc_local_loss(x["successor_feature_pred"], x["received_sensory"], c)
        ly, _ = m.hpc_local_loss(y["successor_feature_pred"], y["received_sensory"], c)
        torch.testing.assert_close(lx, ly)

    def test_future_messages_are_targets_only(self):
        c = self.config()
        r = m.PredictiveVisHpc(c, 34)
        v, a = torch.rand(2, 40, 34), torch.rand(2, 40, 1)
        x = r.forward_sequence(v, a)
        changed = v.clone()
        changed[:, 15:] += 10
        y = r.forward_sequence(changed, a)
        torch.testing.assert_close(
            x["h_hpc"][:, : 15 + c.D_vh], y["h_hpc"][:, : 15 + c.D_vh]
        )

    def test_train_evaluate_reload_and_reject_old_cache(self):
        with tempfile.TemporaryDirectory() as d:
            c = self.config(
                n_envs=2,
                horizon=40,
                rollout_len=40,
                updates=1,
                ppo_epochs=1,
                rep_updates_per_rollout=1,
                eval_episodes=2,
                minibatch_size=256,
                out_dir=d,
            )
            m.set_seed(c.seed)
            m.VIS_W, m.VIS_B = m.make_visual_detector_bank(c)
            rep, bg, motor, cached = m.load_or_train_models(c, Path(d))
            self.assertFalse(cached)
            ev = m.evaluate(rep, bg, motor, c)
            for region in ("VIS", "HPC", "BG", "MOTOR"):
                self.assertTrue(np.isfinite(ev[region]).all())
            rep2, _, _, cached = m.load_or_train_models(c, Path(d))
            self.assertTrue(cached)
            torch.testing.assert_close(
                rep.fixed_sensory_projection, rep2.fixed_sensory_projection
            )
            self.assertFalse(
                m._cache_matches(
                    {"training_signature": m._training_signature(c)},
                    replace(c, sensory_channel_dim=9),
                )
            )


if __name__ == "__main__":
    unittest.main()
