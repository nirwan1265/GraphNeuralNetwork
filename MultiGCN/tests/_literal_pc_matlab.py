"""Line-by-line translation of the authors' MATLAB loop (pca_cmi.m / cmi2ni.m), used only to test the vectorised port."""
import sys, numpy as np, itertools; pass
from multigcn.inference.native.conditional import _cmi_stack, _cmi2_stack
def literal(X, measure, inf_value, lamda=0.03, order0=None, sym_loop=False):
    """Line-by-line MATLAB loop (in-loop removal). sym_loop: CMI2NI loops over all i,j."""
    n=X.shape[1]; R=np.corrcoef(X,rowvar=False)
    if order0 is None: order0=int(np.floor(100/n+1+0.5))
    G=np.ones((n,n))-np.eye(n); Gval=G.copy()
    f=lambda v: inf_value if not np.isfinite(v) else v
    order=-1
    while True:
        order+=1
        if order>order0: break
        t=0
        pairs=[(i,j) for i in range(n) for j in range(n) if (sym_loop and i!=j) or j>i]
        for i,j in pairs:
            if G[i,j]==0: continue
            if order==0:
                v=f(measure(R,np.array([i]),np.array([j]),np.empty((1,0),int))[0])
            else:
                adj=[k for k in range(n) if G[i,k]!=0 and G[j,k]!=0]
                if len(adj)<order: continue
                v=0.0
                for S in itertools.combinations(adj,order):
                    v=max(v,f(measure(R,np.array([i]),np.array([j]),np.array([S]))[0]))
            Gval[i,j]=Gval[j,i]=v
            if v<lamda: G[i,j]=G[j,i]=0
            t+=1
        if t==0: break
    return Gval
