from dataclasses import asdict
import pytest
import torch
from four_module_network import predictive_communication as m
from four_module_network._support._delays import scaled_communication_config
from four_module_network._support._delays import SCALED_PATHWAYS


@pytest.mark.parametrize("scale", [2, 3])
def test_scaling_preserves_ec_plant_and_all_other_settings(scale):
    cfg=m.Config(device='cpu')
    enlarged=scaled_communication_config(cfg,scale)
    for key,value in asdict(cfg).items():
        assert getattr(enlarged,key)==(scale*value if key in SCALED_PATHWAYS else value)
    assert asdict(scaled_communication_config(cfg,1))==asdict(cfg)
    assert not m._cache_matches({'training_signature':m._training_signature(cfg)},enlarged)
    for factor in (0,-1,1.5,True):
        with pytest.raises(ValueError):
            scaled_communication_config(cfg,factor)


def test_scaled_queues_deliver_impulse_at_configured_time():
    cfg=scaled_communication_config(m.Config(device='cpu'),2)
    for key in SCALED_PATHWAYS:
        delay=getattr(cfg,key)
        q=m.TensorDelayQueue(delay,(1,1),'cpu')
        received=[]
        for t in range(delay+2):
            # Before-push and after-push reads agree for positive transport delay.
            before=q.current().clone()
            q.push(torch.tensor([[float(t==0)]]))
            torch.testing.assert_close(before,q.delivered())
            received.append(q.delivered().item())
        assert [i for i,v in enumerate(received) if v]==[delay]
