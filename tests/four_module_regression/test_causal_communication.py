"""Check intervention arrival times against the original delay queues."""
import numpy as np
import pytest
import torch
from four_module_network import predictive_communication as m
from four_module_network._support.causal_communication import collect
from four_module_network._support.causal_communication import PATHWAYS
from four_module_network._paths import RESULTS


@pytest.mark.requires_files("results_four_module_hpc_module_only_seed18/checkpoint.pt")
@pytest.mark.parametrize('pathway,delay_name,receiver', [
    (PATHWAYS[0], 'D_vm', 'MOTOR'),
    (PATHWAYS[1], 'D_hm', 'MOTOR'),
    (PATHWAYS[2], 'D_hb', 'BG'),
    (PATHWAYS[3], 'D_bm', 'MOTOR'),
])
def test_replacement_preserves_transport_and_only_changes_receiver_first(pathway, delay_name, receiver):
    checkpoint = torch.load(RESULTS / 'checkpoint.pt', map_location='cpu', weights_only=False)
    cfg = m.Config(**checkpoint['config'])
    cfg.eval_episodes, cfg.horizon, cfg.device = 8, 24, 'cpu'
    m.DEVICE = torch.device('cpu')
    torch.set_num_threads(1)
    m.VIS_W, m.VIS_B = m.make_visual_detector_bank(cfg)
    networks = [m.PredictiveVisHpc(cfg, cfg.n_visual_feature_units+2), m.BasalGanglia(cfg), m.MotorPolicy(cfg, cfg.n_visual_feature_units+2)]
    for net, name in zip(networks, ('representation', 'bg', 'motor')):
        net.load_state_dict(checkpoint[f'{name}_state_dict'])
        net.eval().requires_grad_(False)
    intact, _, traces = collect(networks, cfg, record=True)
    changed, _, _ = collect(networks, cfg, replacement={pathway: torch.zeros_like(traces[pathway])})
    delay = getattr(cfg, delay_name)
    for region in ('VIS', 'HPC', 'BG', 'MOTOR'):
        np.testing.assert_array_equal(intact[region][:, :delay], changed[region][:, :delay])
    assert not np.array_equal(intact[receiver][:, delay], changed[receiver][:, delay])
    for region in ('VIS', 'HPC'):
        np.testing.assert_array_equal(intact[region][:, delay], changed[region][:, delay])
    assert all(not head._forward_hooks for head in (networks[0].v_to_motor, networks[0].h_to_motor, networks[0].h_to_bg, networks[1].to_motor))
