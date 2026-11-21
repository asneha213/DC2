import torch
from four_module_network import predictive_communication as m
from four_module_network._support.hpc_input_ablation import mask_hpc_input
from four_module_network._support.hpc_input_ablation import training_runtime


def test_mask_preserves_ec_learned_input_and_targets_in_replay():
    cfg=m.Config(device='cpu')
    torch.set_num_threads(1)
    torch.manual_seed(18)
    rep=m.PredictiveVisHpc(cfg,cfg.n_visual_feature_units+2)
    visual=torch.randn(2,30,rep.visual_dim)
    actions=torch.randn(2,30,1)
    before=rep.forward_sequence(visual,actions)
    handle=mask_hpc_input(rep,'learned_only')
    received=[]
    spy=rep.hpc_rnn.register_forward_pre_hook(lambda module,args: received.append(args[0].detach().clone()))
    after=rep.forward_sequence(visual,actions)
    spy.remove(); handle.remove()
    assert all(torch.count_nonzero(x[:,1+cfg.comm_dim:])==0 for x in received)
    assert any(torch.count_nonzero(x[:,1:1+cfg.comm_dim])>0 for x in received)
    assert any(torch.count_nonzero(x[:,:1])>0 for x in received)
    torch.testing.assert_close(before['received_sensory'],after['received_sensory'],rtol=0,atol=0)
    assert torch.count_nonzero(after['received_sensory'])>0
    assert not torch.equal(before['h_hpc'],after['h_hpc'])
    # Training has a nonzero target and a path into the learned VIS message head.
    rep.zero_grad()
    handle=mask_hpc_input(rep,'learned_only')
    loss,_=m.representation_loss(rep,visual,actions,cfg)
    loss.backward()
    assert rep.v_to_h[0].weight.grad.abs().sum()>0
    assert rep.hpc_rnn.weight_ih.grad[:,1+cfg.comm_dim:].abs().sum()==0
    handle.remove()


def test_training_masks_keep_initial_weights_and_have_distinct_cache_signatures():
    cfg=m.Config(device='cpu')
    states=[]; signatures=[]
    for condition in ('intact','learned_only','fixed_only'):
        runtime=training_runtime(condition)
        torch.manual_seed(18)
        rep=runtime.PredictiveVisHpc(cfg,cfg.n_visual_feature_units+2)
        states.append(rep.state_dict())
        signatures.append(runtime._training_signature(cfg))
        captured=[]
        spy=rep.hpc_rnn.register_forward_pre_hook(lambda module,args: captured.append(args[0].clone()))
        rep.hpc_step(torch.ones(2,1),torch.ones(2,rep.vis_hpc_width),torch.zeros(2,cfg.hpc_hidden))
        spy.remove()
        x=captured[0]
        assert torch.all(x[:,:1]==1)
        assert torch.all(x[:,1:1+cfg.comm_dim]==(0 if condition=='fixed_only' else 1))
        assert torch.all(x[:,1+cfg.comm_dim:]==(0 if condition=='learned_only' else 1))
    for state in states[1:]:
        assert all(torch.equal(state[k],states[0][k]) for k in state)
    assert len({s['hpc_input_ablation'] for s in signatures})==3
