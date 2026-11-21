from collections import deque
import numpy as np
import torch

from four_module_network._support.coordination_interventions import permutations
from four_module_network._support.coordination_interventions import intervene


def test_permutations_preserve_multiset_and_gain_group_contrast():
    gain=np.linspace(.5,1.5,24)
    maps=permutations(gain,123)
    group=np.arange(24)//8
    for name,index in maps.items():
        np.testing.assert_array_equal(np.sort(index),np.arange(24))
        assert (index!=np.arange(24)).all()
        if name=='within_gain_swap':
            np.testing.assert_array_equal(group[index],group)
        else:
            assert (group[index]!=group).all()
        message=torch.arange(72.).reshape(24,3)
        swapped=intervene(message,name,index)
        torch.testing.assert_close(swapped.sort(dim=0).values,message.sort(dim=0).values)


def test_extra_delay_is_causal_and_zero_padded():
    history=deque()
    output=[intervene(torch.tensor([float(t+1)]),'delay_3',history=history).item() for t in range(7)]
    assert output==[0,0,0,1,2,3,4]


def test_message_pulse_has_one_emission_tick_and_does_not_mutate_input():
    original=torch.zeros(2,3)
    for t in range(5):
        result=intervene(original,'pulse',time=t,pulse_time=2)
        torch.testing.assert_close(result,torch.full_like(original,.1 if t==2 else 0))
        assert original.count_nonzero()==0


def test_identity_is_exact_and_zero_has_same_shape():
    x=torch.randn(4,3,2)
    assert intervene(x,'identity') is x
    torch.testing.assert_close(intervene(x,'zero'),torch.zeros_like(x))
