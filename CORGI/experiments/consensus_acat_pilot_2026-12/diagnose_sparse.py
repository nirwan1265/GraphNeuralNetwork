"""Numerical audit of identical sparse/dense features; no benchmark labels/data."""
import copy
import json
import numpy as np
import torch
from torch_geometric.nn import GAE
from corgi.features.expression import node_tensor
from corgi.models.encoders import GCNEncoder
from corgi.models.decoders import build_decoder
from corgi.training.train import set_seed
from corgi.topology.threshold import propagation_edges, top_x_percent_edges
from pathlib import Path


def audit(dtype):
    torch.set_num_threads(1)
    X=np.random.default_rng(7).normal(size=(16,10))
    sparse=node_tensor(X,'expression+identity',4).to(dtype)
    dense=sparse.to_dense()
    A=top_x_percent_edges(np.random.default_rng(9).random((16,16)),.3)
    ei,ew=propagation_edges(A); ew=ew.to(dtype)
    # Same fixed negative pairs and initial parameters for both representations.
    neg=torch.tensor(np.array(np.where((A==0)&~np.eye(16,dtype=bool)))[:,:ei.shape[1]])
    set_seed(4)
    m=GAE(GCNEncoder(sparse.shape[1],16,16,.01,pre_normalized=True),build_decoder('bilinear',16)).to(dtype)
    models=[m,copy.deepcopy(m)]
    opts=[torch.optim.Adam(x.parameters(),lr=.01,weight_decay=1e-8) for x in models]
    result=[]
    for epoch in range(3):
        outputs=[]; losses=[]; grads=[]
        for model,opt,features in zip(models,opts,[sparse,dense]):
            set_seed(100+epoch); model.train();opt.zero_grad()
            z=model.encode(features,ei,ew);loss=model.recon_loss(z,ei,neg);loss.backward()
            outputs.append(z.detach().clone());losses.append(loss.item())
            grads.append({n:p.grad.detach().clone() for n,p in model.named_parameters()})
        delta={n:float((grads[0][n]-grads[1][n]).abs().max()) for n in grads[0]}
        bias={n:[float(grads[0][n].abs().max()),float(grads[1][n].abs().max())] for n in grads[0] if 'conv2.bias' in n}
        for opt in opts:opt.step()
        pdelta={n:float((p-dict(models[1].named_parameters())[n]).abs().max().detach()) for n,p in models[0].named_parameters()}
        result.append(dict(epoch=epoch,embedding_max_abs=float((outputs[0]-outputs[1]).abs().max()),
            losses=losses,gradient_differences=delta,conv2_bias_gradients=bias,parameter_differences_after_adam=pdelta))
    return result


if __name__=='__main__':
    report={str(dtype):audit(dtype) for dtype in [torch.float32,torch.float64]}
    Path(__file__).with_name('sparse_numerical_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    for dtype,rows in report.items():
        print(dtype,[(r['epoch'],r['embedding_max_abs'],max(r['gradient_differences'].values()),max(r['parameter_differences_after_adam'].values())) for r in rows])
