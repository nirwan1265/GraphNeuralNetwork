from types import SimpleNamespace
import numpy as np
import torch
from torch_geometric.nn import GAE
from experiment import support_weights,weighted_loss,fit,previous,CONFIG


def test_weight_rule_and_ties():
    r,w=support_weights(np.arange(101,dtype=float))
    np.testing.assert_array_equal(w[:91],np.ones(91))
    np.testing.assert_allclose(w[[90,95,100]],[1,.55,.1],atol=1e-7)
    r,w=support_weights(np.array([0.,1.,1.,2.]))
    assert r[1]==r[2] and w[1]==w[2]
    assert w.min()>=.1 and w.max()<=1


def test_only_negative_gradients_are_reweighted_and_uniform_matches_mass():
    model=SimpleNamespace(decoder=lambda z,e,sigmoid=True:torch.sigmoid(z[e[0]]))
    pos=torch.tensor([[0,1],[0,1]]);neg=torch.tensor([[2,3],[2,3]])
    z=torch.tensor([.2,-.3,.7,-.2],requires_grad=True)
    native=GAE.recon_loss(model,z,pos,neg)
    original_grad=torch.autograd.grad(native,z)[0]
    ones=weighted_loss(model,z,pos,neg,torch.ones(2),'confidence')
    torch.testing.assert_close(ones,native,rtol=0,atol=0)
    w=torch.tensor([.1,1.])
    confidence=weighted_loss(model,z,pos,neg,w,'confidence')
    grad=torch.autograd.grad(confidence,z)[0]
    torch.testing.assert_close(grad[:2],original_grad[:2])
    torch.testing.assert_close(grad[2:],original_grad[2:]*w)
    uniform=weighted_loss(model,z,pos,neg,w,'uniform')
    grad=torch.autograd.grad(uniform,z)[0]
    torch.testing.assert_close(grad[:2],original_grad[:2])
    torch.testing.assert_close(grad[2:],original_grad[2:]*w.mean())


def test_native_reproduction_and_matched_random_streams():
    torch.set_num_threads(1)
    src,dst=np.nonzero(~np.eye(6,dtype=bool))
    p=dict(n=6,genes=list('abcdef'),src=src,dst=dst,directed=True)
    ids=np.array([0,6,12]);votes=np.ones(len(src));weights=np.linspace(.1,1,len(src),dtype=np.float32)
    config={**CONFIG,'epochs':4}
    expected,a=previous.paired_fit(p,votes,ids,config,2,3)
    audits={}
    for mode in ['native','confidence','uniform']:
        pred,audit=fit(p,votes,ids,weights,2,mode,config)
        previous.assert_pair(audit,a);audits[mode]=audit
        assert np.isfinite(pred).all()
        if mode=='native':np.testing.assert_array_equal(pred,expected)
    assert len({a['negative_weight_batches_sha256'] for a in audits.values()})==1
