from dataclasses import replace
import torch
from four_module_network import predictive_communication as m


def test_both_channels_removed_and_other_heads_preserved():
    cfg=m.Config(device='cpu',disconnect_hpc_motor=True)
    rep=m.PredictiveVisHpc(cfg,cfg.n_visual_feature_units+2)
    state=torch.randn(3,cfg.hpc_hidden)
    packet=torch.randn(3,rep.vis_hpc_width)
    a=rep.hpc_step(torch.zeros(3,1),packet,state)
    b=rep.hpc_step(torch.randn(3,1)*100,packet,state)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    message=rep.hpc_message(rep.h_to_motor,state)
    assert torch.count_nonzero(message)==0
    message.sum().backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad)==0 for p in rep.h_to_motor.parameters())
    for head in (rep.h_to_v,rep.h_to_bg):
        torch.testing.assert_close(rep.hpc_message(head,state),head(state))
    old=replace(cfg,disconnect_hpc_motor=False)
    assert not m._cache_matches({'training_signature':m._training_signature(old)},cfg)
