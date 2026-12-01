"""
Global vs local normalisation and sparsification, DREAM5 E. coli, existing 18 algorithm
matrices (directed reading from experiments/ecoli_context_density_2026-12). Label-free;
fixed weights; all predictions hashed before the gold standard is read.

Per algorithm k and candidate TF i -> gene j:
  G = percentile over all candidate pairs; T = percentile among the TFs for target j;
  R = percentile among the targets of TF i; mixed = 0.5 G + 0.25 T + 0.25 R (fixed in advance).
E0 vote (global top 4,511 each) | E1 mean G | E2 mean T | E3 mean R | E4 mean mixed |
E5 vote on mixed (top 4,511 each) | E6/E7/E8 R-GCN (package training defaults, directed, TF list,
3 seeds) on graphs of 4,511 edges per algorithm: E6 global top 4,511, E7 each target's top
regulator, E8 global top 2,256 + each target's top regulator until 4,511 (deduplicated).
R-GCN outputs: model alone (agreement-weighted) and pipeline (50/50 with agreement rank-average).
"""
import os, sys, json, time, hashlib, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from scipy import sparse
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from multigcn.training.train import train_joint
torch.set_num_threads(2)
CTX = "/home/claude/dream5/ctx"
BIG = "/home/claude/dream5/localnorm"; os.makedirs(BIG, exist_ok=True)
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."; os.makedirs(f"{EXP}/results", exist_ok=True)
gm = json.load(open("/home/claude/graphneuralnetwork/MultiGCN/experiments/ecoli_context_density_2026-12/results/graphs_manifest.json"))
ALGS, n = gm["algorithms"], gm["n_genes"]; K = 4511
c = np.load(f"{CTX}/candidates.npz"); I, J, tfs = c["I"].astype(np.int64), c["J"].astype(np.int64), c["tfs"]
S = np.load(f"{CTX}/scores.npy"); NC = len(I); idx = np.arange(NC)
pct = lambda v: ((rankdata(v) - 1) / (len(v) - 1)).astype(np.float32)
def grp_pct(v, g):
    return pd.Series(v).groupby(g).rank(pct=True, method="average").to_numpy(np.float32)
topk = lambda v, k: np.lexsort((idx, -v))[:k]

t0 = time.time()
P = {}
Gm = np.zeros(NC); Tm = np.zeros(NC); Rm = np.zeros(NC); Mm = np.zeros(NC)
mixed = {}
for r, a in enumerate(ALGS):
    g, t, rr = pct(S[r]), grp_pct(S[r], J), grp_pct(S[r], I)
    m = 0.5 * g + 0.25 * t + 0.25 * rr
    Gm += g; Tm += t; Rm += rr; Mm += m; mixed[a] = m
A = len(ALGS)
P["E1 global rank-average"] = Gm / A; P["E2 target-specific rank-average"] = Tm / A
P["E3 TF-specific rank-average"] = Rm / A; P["E4 global + local rank-average"] = Mm / A
def vote(score_by_alg, tie):
    v = np.zeros(NC)
    for a in ALGS:
        v[topk(score_by_alg[a], K)] += 1
    return v + 1e-3 * tie
P["E0 vote (global)"] = vote({a: S[r] for r, a in enumerate(ALGS)}, Gm / A)
P["E5 vote (global + local)"] = vote(mixed, Mm / A)
print(f"rank/vote variants done in {time.time() - t0:.0f} s", flush=True)

# agreement weights + raw rank-average for the R-GCN pipeline (same as Dec 1)
X = np.stack([pct(v) for v in S])
w = np.zeros(A)
for r in range(A):
    cons = (X.sum(0) - X[r]) / (A - 1); a_ = X[r] - X[r].mean(); b_ = rankdata(cons); b_ = b_ - b_.mean()
    w[r] = max((a_ * b_).sum() / np.sqrt((a_ * a_).sum() * (b_ * b_).sum()), 0) ** 2
w /= w.sum(); ra = (w @ X).astype(np.float32); del X
rk = lambda v: pct(v)

def per_target_top(v):
    """each target's highest-scoring TF (ties by candidate index)"""
    o = np.lexsort((idx, -v, J))                   # by target, then score desc
    first = np.r_[True, J[o][1:] != J[o][:-1]]
    return o[first]

graphs = {}
for a_i, a in enumerate(ALGS):
    v = S[a_i]
    g = topk(v, K); t = per_target_top(v)
    t = t[np.argsort(-v[t], kind="stable")]       # strongest per-target edges first
    half = g[:K // 2]; extra = t[~np.isin(t, half)][: K - len(half)]
    graphs.setdefault("E6 R-GCN, global top-k", {})[a] = g
    graphs.setdefault("E7 R-GCN, top regulator per target", {})[a] = t[:K]
    graphs.setdefault("E8 R-GCN, half global + per target", {})[a] = np.concatenate([half, extra])
meta = {}
for name, gsets in graphs.items():
    t1 = time.time()
    adjs = {a: sparse.csr_matrix((np.ones(len(e), np.float32), (I[e], J[e])), shape=(n, n)) for a, e in gsets.items()}
    acc = None
    for s in (0, 1, 2):
        out = train_joint(adjs, epochs=300, seed=s, directed=True, regulators=tfs)
        V = np.stack([out[a][I, J] for a in ALGS]).astype(np.float64); del out
        acc = V if acc is None else acc + V
    M = acc / 3
    mm = (M - M.min(1, keepdims=True)) / (M.max(1, keepdims=True) - M.min(1, keepdims=True) + 1e-12)
    model = (w @ mm).astype(np.float32)
    P[f"{name} | model alone"] = model
    P[f"{name} | pipeline"] = 0.5 * rk(model) + 0.5 * rk(ra)
    meta[name] = dict(edges_per_alg=[int(len(e)) for e in gsets.values()],
                      distinct_targets_mean=float(np.mean([len(np.unique(J[e])) for e in gsets.values()])),
                      distinct_tfs_mean=float(np.mean([len(np.unique(I[e])) for e in gsets.values()])),
                      minutes=round((time.time() - t1) / 60, 1))
    print(f"{name}: {meta[name]}", flush=True)
np.savez(f"{BIG}/frozen.npz", **{k: v.astype(np.float32) for k, v in P.items()})
sha = {k: hashlib.sha256(v.astype(np.float32).tobytes()).hexdigest() for k, v in P.items()}
json.dump(dict(sha256=sha, graphs=meta), open(f"{EXP}/results/frozen_manifest.json", "w"), indent=1)
np.savez(f"{BIG}/graph_union.npz", **{k: np.unique(np.concatenate(list(g.values()))) for k, g in graphs.items()})
print("FROZEN", flush=True)

# ------------------------------ evaluation (after freezing) ------------------------------
R_ = "/home/claude/graphneuralnetwork/data/e_coli/DREAM5_network_inference_challenge"
genes = list(pd.read_csv(f"{R_}/Network3/input data/net3_exp_for_geneci.csv", index_col=0, usecols=[0]).index)
gp = {x: i for i, x in enumerate(genes)}
gs = pd.read_csv(f"{R_}/Network3/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv", sep="\t", header=None)
gs = gs[gs[0].isin(gp) & gs[1].isin(gp)]
L = pd.Series(idx, index=I * n + J).reindex(gs[0].map(gp).to_numpy() * n + gs[1].map(gp).to_numpy()).to_numpy().astype(np.int64)
y = gs[2].to_numpy().astype(int)
F = dict(np.load(f"{BIG}/frozen.npz"))
rows = []
for k, v in F.items():
    assert hashlib.sha256(v.tobytes()).hexdigest() == sha[k]
    sel = L[np.lexsort((L, -v[L]))[:1000]]
    rows.append(dict(method=k, aupr=average_precision_score(y, v[L]), auroc=roc_auc_score(y, v[L]),
                     TP_at_1000=int(y[np.isin(L, sel)].sum())))
U = dict(np.load(f"{BIG}/graph_union.npz"))
pos = L[y == 1]
cov = {k: int(np.isin(pos, u).sum()) for k, u in U.items()}
df = pd.DataFrame(rows); df.to_csv(f"{EXP}/results/scores.csv", index=False)
pd.set_option("display.width", 200)
print(df.round(4).to_string(index=False))
print("true edges (of 2,066) in at least one algorithm's training graph:", cov)
