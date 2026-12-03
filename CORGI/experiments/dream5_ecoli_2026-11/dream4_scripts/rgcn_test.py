"""
One multi-relational graph autoencoder over all 23 algorithms (DREAM4 nets 1-5).

Graph   : 100 genes; each algorithm's top-8-neighbour graph is one edge type.
Encoder : R-GCN (Schlichtkrull et al. 2018), identity features, n -> 32 -> 16,
          basis decomposition so relations share weights.
Decoder : DistMult per algorithm, s_r(i, j) = sigmoid(sum_k z_ik * R_rk * z_jk).
          One set of gene vectors z must explain all 23 graphs; R_r says how
          algorithm r reads them.
Loss    : per relation, BCE on its edges vs the same number of random pairs.

Fused output: average over algorithms of each decoder's min-max scores
(flat, or agreement-weighted as before), plus the 50/50 rank blends.

    python rgcn_test.py <net> [bases] [layers]          (original runs)
    python rgcn_test.py <net> --bases 8 --epochs 600 --dim 32 --neg 1 --lr 0.01 --out DIR
"""
import sys, os, time, numpy as np, torch, torch.nn.functional as F
from torch_geometric.nn import RGCNConv
from exp_variants import build_graph, set_seed, HERE
torch.set_num_threads(1)

import argparse
ap_ = argparse.ArgumentParser(); ap_.add_argument("net", type=int)
ap_.add_argument("pos_bases", nargs="?", type=int); ap_.add_argument("pos_layers", nargs="?", type=int)
for k, v in dict(bases=8, layers=2, epochs=300, dim=16, neg=1, lr=0.01).items():
    ap_.add_argument(f"--{k}", type=type(v), default=v)
ap_.add_argument("--out", default=None); ap_.add_argument("--seeds", default="0,1,2")
A_ = ap_.parse_args()
net = A_.net; BASES = A_.pos_bases if A_.pos_bases is not None else A_.bases
LAYERS = A_.pos_layers if A_.pos_layers is not None else A_.layers
EPOCHS, LR, DIM, NEG = A_.epochs, A_.lr, A_.dim, A_.neg
TAG = f"b{BASES}_l{LAYERS}" if A_.out is None else os.path.basename(A_.out)
OUT = f"{HERE}/rgcn_{TAG}" if A_.out is None else A_.out; os.makedirs(OUT, exist_ok=True)

raw = dict(np.load(f"{HERE}/blend/raw_net{net}.npz")); ALGS = sorted(raw); R = len(ALGS)
n = next(iter(raw.values())).shape[0]
pos = []                                       # per relation: (2, E_r) undirected pairs
src, dst, typ = [], [], []
for r, a in enumerate(ALGS):
    W = build_graph(raw[a], "k8"); i, j = np.nonzero(np.triu(W, 1))
    pos.append(torch.tensor(np.vstack([i, j]), dtype=torch.long))
    src += [i, j]; dst += [j, i]; typ += [np.full(2 * len(i), r)]
edge_index = torch.tensor(np.vstack([np.concatenate(src), np.concatenate(dst)]), dtype=torch.long)
edge_type = torch.tensor(np.concatenate(typ), dtype=torch.long)


class Model(torch.nn.Module):
    def __init__(s):
        super().__init__()
        dims = [n, 2 * DIM, DIM] if LAYERS == 2 else [n, 2 * DIM, 2 * DIM, DIM]
        nb = None if BASES == 0 else BASES
        s.convs = torch.nn.ModuleList(RGCNConv(dims[k], dims[k + 1], R, num_bases=nb)
                                      for k in range(len(dims) - 1))
        s.rel = torch.nn.Parameter(torch.ones(R, dims[-1]) + 0.01 * torch.randn(R, dims[-1]))
        s.dp = torch.nn.Dropout(0.01)

    def encode(s, x):
        for k, c in enumerate(s.convs):
            x = c(x, edge_index, edge_type)
            if k < len(s.convs) - 1:
                x = s.dp(F.relu(x))
        return x

    def logits(s, z, e, r):
        return (z[e[0]] * s.rel[r] * z[e[1]]).sum(-1)


for seed in [int(x) for x in A_.seeds.split(",")]:
    set_seed(seed); t0 = time.time()
    m = Model(); opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=1e-8)
    x = torch.eye(n)
    for ep in range(EPOCHS):
        m.train(); opt.zero_grad(); z = m.encode(x); loss = 0.0
        for r in range(R):
            p = pos[r]; neg = torch.randint(0, n, (2, NEG * p.shape[1]))
            lp, ln = m.logits(z, p, r), m.logits(z, neg, r)
            loss = loss + F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp)) \
                        + F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
        (loss / R).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        z = m.encode(x)
        S = torch.sigmoid(torch.einsum("ik,rk,jk->rij", z, m.rel, z)).numpy()
    np.savez(f"{OUT}/net{net}_s{seed}.npz", **{a: S[r].astype(np.float32) for r, a in enumerate(ALGS)})
    print(f"[{TAG}] net{net} seed{seed} loss {loss.item()/R:.3f} ({time.time()-t0:.0f}s)", flush=True)
