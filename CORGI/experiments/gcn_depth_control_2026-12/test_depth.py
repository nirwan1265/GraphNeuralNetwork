import numpy as np
import torch
from experiment import TwoLayerEncoder,CONFIG,paired_fit,assert_pair,fit_graph


def test_two_active_convolutions_and_inactive_middle_has_no_gradient():
    torch.set_num_threads(1)
    model=TwoLayerEncoder(5,16,16,.01)
    calls={k:0 for k in ['conv1','conv2','conv3']}
    def hook(name):
        def count(*_):calls[name]+=1
        return count
    for name in calls:getattr(model,name).register_forward_hook(hook(name))
    edges=torch.tensor([[0,1,2,3],[1,2,3,4]])
    out=model(torch.eye(5),edges);assert out.shape==(5,16)
    out.sum().backward()
    assert calls==dict(conv1=1,conv2=0,conv3=1)
    assert all(p.grad is None for p in model.conv2.parameters())
    assert model.conv1.lin.weight.grad is not None and model.conv3.lin.weight.grad is not None


def test_control_reproduces_native_and_pairs_initialization_and_negatives():
    torch.set_num_threads(1)
    src,dst=np.nonzero(~np.eye(6,dtype=bool))
    p=dict(n=6,genes=list('abcdef'),src=src,dst=dst,directed=True)
    ids=np.array([0,6,12]);votes=np.ones(len(src));config={**CONFIG,'epochs':4}
    native=fit_graph(p,votes,ids,config,seed=2)
    three,a=paired_fit(p,votes,ids,config,seed=2,depth=3)
    two,b=paired_fit(p,votes,ids,config,seed=2,depth=2)
    np.testing.assert_array_equal(three,native)
    assert_pair(a,b)
    assert b['middle_parameters_unchanged'] and b['middle_gradient_absent']
    assert b['active_encoder_parameters']==a['active_encoder_parameters']-1056
    assert np.isfinite(two).all() and not np.array_equal(two,three)
