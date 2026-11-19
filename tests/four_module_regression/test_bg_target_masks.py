import numpy as np
import pytest
import torch
from dataclasses import replace
from four_module_network import predictive_communication as m
from .test_equivalence import load_reference


def test_discount_mass_boundary_and_truncation():
    reward=torch.ones(184,2,dtype=torch.float64)
    target,mask=m.bg_discounted_targets(reward,(.5,.8,.95,.99))
    for j,gamma in enumerate((.5,.8,.95,.99)):
        k=np.arange(183,-1,-1)
        np.testing.assert_array_equal(mask[:,0,j],(gamma**k<=.20)&(k>0))
        np.testing.assert_allclose(target[:,0,j],1-gamma**k,rtol=1e-6,atol=1e-6)
    assert mask[:180,0,-1].sum()==23
    assert mask[22,0,-1] and not mask[23,0,-1]
    assert not mask[-1].any()
    # Gamma zero still requires one observed future tag.
    _,mask=m.bg_discounted_targets(reward,(0.,))
    assert mask[:-1].all() and not mask[-1].any()


def test_event_mask_requires_full_window_even_for_partial_positive():
    reward=torch.zeros(184,1); reward[-1]=1
    target,mask=m.bg_event_targets(reward,(5,12,24))
    for j,h in enumerate((5,12,24)):
        assert mask[183-h,0,j] and not mask[184-h,0,j]
        assert target[183-h,0,j]==1
    assert mask[:180,:,0].sum()==179
    assert mask[:180,:,1].sum()==172
    assert mask[:180,:,2].sum()==160
    assert target[182,0,2]==1 and not mask[182,0,2]


def test_masked_mean_equal_head_weights_and_zero_invalid_gradients():
    errors=torch.tensor([[2.,10.,5.],[4.,20.,7.]],requires_grad=True)
    mask=torch.tensor([[True,True,False],[True,False,False]])
    loss=m.bg_masked_head_mean(errors,mask)
    assert loss.item()==6.5  # mean(mean(2,4), mean(10))
    loss.backward()
    torch.testing.assert_close(errors.grad,torch.tensor([[.25,.5,0.],[.25,0.,0.]]))
    errors.grad=None
    loss=m.bg_masked_head_mean(errors,torch.zeros_like(mask))
    loss.backward()
    assert loss.item()==0 and errors.grad.count_nonzero()==0


def test_update_bg_masks_gradients_and_leaves_basis_training_active():
    torch.manual_seed(18)
    cfg=m.Config(device='cpu',bg_target_rule='masked_future_v4'); T,B=180,1
    rep=m.PredictiveVisHpc(cfg,34); bg=m.BasalGanglia(cfg)
    opt=torch.optim.SGD(list(rep.parameters())+list(bg.parameters()),lr=.001)
    data={'bg_reward_event':torch.zeros(T,B),'bg_reward_event_tail':torch.ones(4,B),
          'src_hH_hb':torch.randn(T,B,cfg.hpc_hidden),'valid_hb':torch.ones(T,B,1),
          'src_hV_vb':torch.randn(T,B,cfg.vis_hidden),'valid_vb':torch.ones(T,B,1),
          'hB':torch.randn(T,B,cfg.bg_hidden)}
    original=bg.step; observed={}
    def step(*args):
        outputs=original(*args)
        for name,value in zip(('values','events','basis'),outputs[:3]):
            observed[name]=value; value.retain_grad()
        return outputs
    bg.step=step
    m.update_bg(rep,bg,opt,data,cfg)
    assert observed['values'].grad[23:,-1].count_nonzero()==0
    assert observed['values'].grad[:23,-1].count_nonzero()>0
    assert observed['events'].grad[160:,2].count_nonzero()==0
    assert observed['events'].grad[:160,2].count_nonzero()>0
    assert observed['basis'].grad[-1].count_nonzero()>0


@pytest.mark.requires_files("scrap/four_module_refactor_reference_2026-11-10")
def test_legacy_checkpoint_identification_and_rejection_for_new_training():
    old=load_reference('predictive_context_four_module_hpc_module_only')
    from dataclasses import asdict
    checkpoint={'config':asdict(old.Config()),'training_signature':old._training_signature(old.Config())}
    legacy=m.config_from_checkpoint(checkpoint)
    assert legacy.bg_target_rule=='legacy_unmasked_v3'
    assert m._cache_matches(checkpoint,legacy)
    masked=m.Config(bg_target_rule="masked_future_v4")
    assert m._cache_matches(checkpoint,m.Config())
    assert not m._cache_matches(checkpoint,masked)
    current={'training_signature':m._training_signature(masked)}
    assert m._cache_matches(current,masked)
    assert not m._cache_matches(current,replace(masked,bg_max_missing_future_mass=.1))
