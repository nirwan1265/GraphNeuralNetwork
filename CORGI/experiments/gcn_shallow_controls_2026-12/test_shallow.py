import numpy as np
import torch
from experiment import OneLayerEncoder,NoMessageEncoder,CONFIG,paired_fit,assert_pair,previous


def test_only_one_or_zero_neighbor_aggregations_and_zero_ignores_topology():
    torch.set_num_threads(1);torch.manual_seed(19)
    x=torch.eye(5)
    a=torch.tensor([[0,1,2,3],[1,2,3,4]])
    b=torch.tensor([[0,0,0,0],[1,2,3,4]])
    for cls,expected in [(OneLayerEncoder,1),(NoMessageEncoder,0)]:
        model=cls(5,16,16,.01).eval();calls={name:0 for name in ['conv1','conv2','conv3']}
        def hook(name):
            def record(*_):calls[name]+=1
            return record
        for name in calls:getattr(model,name).register_forward_hook(hook(name))
        va=model(x,a);vb=model(x,b)
        assert calls==dict(conv1=expected*2,conv2=0,conv3=0)
        assert va.shape==(5,16)
        if expected==0:torch.testing.assert_close(va,vb,rtol=0,atol=0)
        else:assert not torch.equal(va,vb)
        va.sum().backward()
        assert all(p.grad is None for p in model.conv2.parameters())
        assert model.conv1.lin.weight.grad is not None and model.conv3.lin.weight.grad is not None


def test_initialization_negatives_and_active_parameters_match_two_layers():
    torch.set_num_threads(1)
    src,dst=np.nonzero(~np.eye(6,dtype=bool))
    prepared=dict(n=6,genes=list('abcdef'),src=src,dst=dst,directed=True)
    ids=np.array([0,6,12]);votes=np.ones(len(src));config={**CONFIG,'epochs':4}
    _,ref=previous.paired_fit(prepared,votes,ids,config,seed=2,depth=2)
    for depth in [1,0]:
        values,audit=paired_fit(prepared,votes,ids,config,seed=2,depth=depth)
        assert_pair(audit,ref)
        assert audit['active_encoder_parameters']==ref['active_encoder_parameters']
        assert audit['middle_gradient_absent'] and audit['middle_parameters_unchanged']
        assert np.isfinite(values).all()
