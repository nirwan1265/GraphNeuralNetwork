"""
NMF as the fusion step, on the same 24 algorithm matrices the joint GCN uses.

Inputs per algorithm (two versions):
  rank : symmetrised pair ranks in [0, 1]        (all information)
  top  : top-10% binary graph                    (exactly what the GCN sees)

Methods
  jNMF (Wang et al. 2015): X_r ~ W H_r with W shared. Equivalent to plain NMF
        on the horizontally stacked matrix [X_1 | ... | X_R]. Fused = mean_r W H_r.
  symNMF: X_r ~ W diag(d_r) W^T, W >= 0 shared, d_r >= 0 per algorithm - the
        linear, no-graph-convolution counterpart of the joint GCN's DistMult.
Each fused output is reported alone and 50/50 rank-blended with the
agreement-weighted rank-average, as the package does.
"""
import sys, os, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from sklearn.decomposition import NMF
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc
from multigcn.data.loaders import load_edge_list
from multigcn.fusion.combine import agreement_weights, rank_average, blend_with_inputs, _pair_ranks, _from_pairs
from multigcn.topology.threshold import top_x_percent_edges
torch.set_num_threads(1)
S = "/tmp/claude-0/-home-claude/c1e6368b-cbc9-585a-b7e9-153c31ab21cd/scratchpad"; R = "/home/claude/graphneuralnetwork/data"


def score(M, gs):
    iu = np.triu_indices(gs.shape[0], 1); t = np.maximum(gs, gs.T)[iu]; p = np.maximum(M, M.T)[iu]
    return ap(t, p), roc(t, p)


def jnmf(Xs, k, seed):
    n = Xs[0].shape[0]
    m = NMF(k, init="nndsvda", max_iter=800, random_state=seed, tol=1e-5)
    W = m.fit_transform(np.hstack(Xs)); H = m.components_
    return [W @ H[:, r * n:(r + 1) * n] for r in range(len(Xs))]


def symnmf(Xs, k, seed, steps=600):
    g = torch.Generator().manual_seed(seed)
    X = torch.tensor(np.stack(Xs), dtype=torch.float32); R, n, _ = X.shape
    U = torch.nn.Parameter(0.1 * torch.randn(n, k, generator=g))
    V = torch.nn.Parameter(0.1 * torch.randn(R, k, generator=g))
    off = ~torch.eye(n, dtype=torch.bool)
    opt = torch.optim.Adam([U, V], lr=0.05)
    for _ in range(steps):
        opt.zero_grad(); W = torch.nn.functional.softplus(U); D = torch.nn.functional.softplus(V)
        Xh = torch.einsum("ik,rk,jk->rij", W, D, W)
        ((Xh - X)[:, off] ** 2).mean().backward(); opt.step()
    with torch.no_grad():
        W = torch.nn.functional.softplus(U); D = torch.nn.functional.softplus(V)
        return list(torch.einsum("ik,rk,jk->rij", W, D, W).numpy())


rows = []
for net in range(1, 6):
    d = f"{S}/p24/lists_net{net}"
    g = pd.read_csv(f"{R}/Database.DREAM4/GS/dream4_100_0{net}_gs.csv", index_col=0); genes = list(g.index)
    gs = (g.loc[genes, genes].values > 0).astype(int)
    mats = {f[4:-4]: load_edge_list(f"{d}/{f}", genes) for f in sorted(os.listdir(d))}
    names = list(mats); w = agreement_weights(mats); wv = np.array([w[a] for a in names])
    inputs = {"rank": [_from_pairs(_pair_ranks(mats[a]), 100) for a in names],
              "top": [top_x_percent_edges(mats[a], 0.10) for a in names]}
    for inp, Xs in inputs.items():
        for meth, fn in (("jNMF", jnmf), ("symNMF", symnmf)):
            for k in (8, 16, 32):
                rec = [fn(Xs, k, s) for s in (0, 1, 2)]
                per = [np.mean([r[i] for r in rec], 0) for i in range(len(names))]
                per = [(p - p.min()) / (p.max() - p.min() + 1e-12) for p in per]
                for wn, ww in (("flat", np.ones(len(names)) / len(names)), ("agree", wv)):
                    F = np.tensordot(ww, np.stack(per), 1)
                    Bl = blend_with_inputs(F, mats, 0.5, w if wn == "agree" else None)
                    for kind, M in (("alone", F), ("+RA blend", Bl)):
                        a, r = score(M, gs)
                        rows.append(dict(method=meth, input=inp, k=k, weights=wn, kind=kind, net=net, aupr=a, auroc=r))
    print(f"net{net} done", flush=True)
df = pd.DataFrame(rows); df.to_csv(f"{S}/p24/nmf_results.csv", index=False)
t = df.groupby(["method", "input", "k", "weights", "kind"])[["aupr", "auroc"]].mean().round(4)
print(t.sort_values("aupr", ascending=False).head(20).to_string())
