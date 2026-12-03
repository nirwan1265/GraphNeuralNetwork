"""
Per-method graph models, then a vote.

A  wgcn<c>  : R-GCN autoencoder (regulator/target roles) on the method's top
              c x genes links WITH their strengths (rank among the kept links,
              (0, 1]); trained to reproduce the strength (soft-label BCE),
              negatives from regulator -> gene pairs.
B  lgcn<c>  : LightGCN (He et al. 2020) on the bipartite regulator-gene graph
              of the method's top c x genes links; BPR ranking loss.
Each method's model output is scored alone, then all methods' outputs are
combined by the vote (top 1 x genes per method, flat; ties by mean rank).
No labels anywhere. python per_method_models.py <ecoli|dream4>
"""
import os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, warnings
warnings.filterwarnings("ignore")
which = sys.argv[1]
sys.argv = ["x"]
exec(open("/home/claude/dream5/tools/weighting.py").read().split("rows, wtab = [], []")[0])
from torch_geometric.nn import RGCNConv
torch.set_num_threads(2)
OUT = "/home/claude/dream5/permethod"; os.makedirs(OUT, exist_ok=True)


def top_edges(v, I, J, k):
    idx = np.argpartition(-v, k)[:k]
    w = (rankdata(v[idx]) / k).astype(np.float32)          # strength among kept, (0, 1]
    return I[idx], J[idx], w


def wgcn(i, j, w, n, regs, I, J, dim=16, epochs=300, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    m = len(i)
    ei = torch.tensor(np.vstack([np.r_[i, j], np.r_[j, i]]), dtype=torch.long)
    et = torch.tensor(np.r_[np.zeros(m), np.ones(m)], dtype=torch.long)
    c1 = RGCNConv(n, 2 * dim, 2); c2 = RGCNConv(2 * dim, 2 * dim, 2)
    rel = nn.Parameter(torch.ones(dim) + 0.01 * torch.randn(dim))
    opt = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()) + [rel], lr=0.01)
    pi, pj, pw = torch.tensor(i), torch.tensor(j), torch.tensor(w)
    R = torch.tensor(regs)
    for _ in range(epochs):
        opt.zero_grad()
        z = c2(F.relu(c1(None, ei, et)), ei, et); zs, zt = z[:, :dim], z[:, dim:]
        ni = R[torch.randint(0, len(R), (m,))]; nj = torch.randint(0, n, (m,))
        lp = (zs[pi] * rel * zt[pj]).sum(-1); ln = (zs[ni] * rel * zt[nj]).sum(-1)
        loss = F.binary_cross_entropy_with_logits(lp, pw) + F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
        loss.backward(); opt.step()
    with torch.no_grad():
        z = c2(F.relu(c1(None, ei, et)), ei, et); zs, zt = z[:, :dim], z[:, dim:]
        out = np.empty(len(I), np.float32)
        for s in range(0, len(I), 500000):
            a, b = torch.tensor(I[s:s + 500000]), torch.tensor(J[s:s + 500000])
            out[s:s + 500000] = (zs[a] * rel * zt[b]).sum(-1).numpy()
    return out


def lightgcn(i, j, n, regs, I, J, dim=64, layers=3, epochs=60, batch=2048, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    upos = {g: k for k, g in enumerate(regs)}; U = len(regs)
    u = np.array([upos[x] for x in i]); it = U + j
    rows = np.r_[u, it]; cols = np.r_[it, u]
    deg = np.bincount(rows, minlength=U + n).astype(np.float32); deg[deg == 0] = 1
    val = 1 / np.sqrt(deg[rows] * deg[cols])
    A = torch.sparse_coo_tensor(np.vstack([rows, cols]), val, (U + n, U + n)).coalesce()
    E0 = nn.Parameter(0.1 * torch.randn(U + n, dim))
    opt = torch.optim.Adam([E0], lr=5e-3)

    def prop():
        e, acc = E0, E0
        for _ in range(layers):
            e = torch.sparse.mm(A, e); acc = acc + e
        return acc / (layers + 1)

    m = len(u); ut, itt = torch.tensor(u), torch.tensor(it)
    for _ in range(epochs):
        perm = torch.randperm(m)
        for s in range(0, m, batch):
            b = perm[s:s + batch]; E = prop()
            neg = torch.tensor(U + rng.integers(0, n, len(b)))
            eu, ep, en = E[ut[b]], E[itt[b]], E[neg]
            loss = -F.logsigmoid((eu * ep).sum(-1) - (eu * en).sum(-1)).mean() \
                   + 1e-4 * (E0[ut[b]].pow(2).sum() + E0[itt[b]].pow(2).sum() + E0[neg].pow(2).sum()) / len(b)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        E = prop()
        ui = torch.tensor([upos[x] for x in I]); ji = torch.tensor(U + J)
        return (E[ui] * E[ji]).sum(-1).numpy().astype(np.float32)


def vote(X, n, c=1):
    t = 1 - int(round(c * n)) / X.shape[1]
    return (X >= t).mean(0) + 1e-3 * X.mean(0)


MODELS = {"wgcn10": ("w", 10), "wgcn20": ("w", 20), "lgcn2": ("l", 2), "lgcn10": ("l", 10)}
rows, per = [], []
for label, mats, (I0, J0), (si, sj, Y) in datasets():
    if (which == "ecoli") != (label == "E. coli"):
        continue
    names = list(mats); n = mats[names[0]].shape[0]
    if label == "E. coli":
        I, J = I0, J0; regs = np.unique(I)
    else:                                                  # all genes regulate, both directions
        I, J = np.nonzero(~np.eye(n, dtype=bool)); regs = np.arange(n)
    vals = {a: ranks(mats[a], I, J) for a in names}
    keep = [a for a in names if (vals[a][0] > 0).mean() >= 0.10]
    Xr = np.stack([vals[a][1] for a in keep])
    outs = {mname: [] for mname in MODELS}
    for a, xr in zip(keep, Xr):
        for mname, (kind, c) in MODELS.items():
            f = f"{OUT}/{label.replace(' ', '').replace('.', '')}_{a}_{mname}.npy"
            if os.path.exists(f):
                v = np.load(f)
            else:
                t = time.time()
                i, j, w = top_edges(xr, I, J, int(c * n))
                v = wgcn(i, j, w, n, regs, I, J) if kind == "w" else lightgcn(i, j, n, regs, I, J)
                np.save(f, v)
                print(f"  {label} {a:12s} {mname:7s} {time.time()-t:5.0f}s", flush=True)
            outs[mname].append(rankdata(v) / len(v))
    def ev(v, name):
        fm = np.zeros((n, n), np.float32); fm[I, J] = v
        s = np.maximum(fm[si, sj], fm[sj, si])
        rows.append(dict(data=label, method=name, aupr=ap(Y, s), auroc=roc(Y, s)))
    ev(vote(Xr, n), "vote, raw")
    for mname in MODELS:
        Xm = np.stack(outs[mname])
        ev(vote(Xm, n), f"vote, {mname}")
        ev(vote(np.vstack([Xr, Xm]), n), f"vote, raw + {mname}")
        for a, x in zip(keep, Xm):
            fm = np.zeros((n, n), np.float32); fm[I, J] = x
            per.append(dict(data=label, algorithm=a, model=mname, aupr=ap(Y, np.maximum(fm[si, sj], fm[sj, si]))))
    for a, x in zip(keep, Xr):
        fm = np.zeros((n, n), np.float32); fm[I, J] = x
        per.append(dict(data=label, algorithm=a, model="raw", aupr=ap(Y, np.maximum(fm[si, sj], fm[sj, si]))))
    print(label, "done", flush=True)

df = pd.DataFrame(rows); pf = pd.DataFrame(per)
df.to_csv(f"/home/claude/dream5/permethod_{which}.csv", index=False); pf.to_csv(f"/home/claude/dream5/permethod_{which}_per.csv", index=False)
print(df.groupby("method", sort=False)[["aupr", "auroc"]].mean().round(4).to_string())
print(pf.groupby(["algorithm", "model"]).aupr.mean().unstack().round(4).to_string())
