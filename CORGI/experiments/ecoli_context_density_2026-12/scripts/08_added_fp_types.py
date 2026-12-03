"""Error types of the false edges each model ADDS vs the false edges it REMOVES, relative to the raw vote (top 1,000 labelled)."""
import os, json, numpy as np, pandas as pd
from scipy import sparse
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."
BIG = "/home/claude/dream5/ctx"
gm = json.load(open(f"{EXP}/results/graphs_manifest.json")); ALGS, n = gm["algorithms"], gm["n_genes"]
c = np.load(f"{BIG}/candidates.npz"); I, J = c["I"].astype(np.int64), c["J"].astype(np.int64); NC = len(I)
tops = np.load(f"{BIG}/topk.npz"); S = np.load(f"{BIG}/scores.npy")
from scipy.stats import rankdata
raw_mean = np.mean([(rankdata(v) - 1) / (NC - 1) for v in S], 0)
votes = np.zeros(NC, np.float32)
for a in ALGS: votes[tops[a][:4511]] += 1
vote = votes + 1e-3 * raw_mean
Pg = dict(np.load(f"{BIG}/full/frozen_predictions.npz")); Pn = dict(np.load(f"{BIG}/nomp/frozen_predictions.npz"))
models = {"GCN model only (context 2)": Pg["ctx2_tgt2__ensemble__model"], "no message passing": Pn["nomp_tgt2__ensemble__model"],
          "GCN pipeline (context 2)": Pg["ctx2_tgt2__ensemble__pipeline"]}
R = "/home/claude/graphneuralnetwork/data"; D = f"{R}/e_coli/DREAM5_network_inference_challenge/Network3"
genes = list(pd.read_csv(f"{D}/input data/net3_exp_for_geneci.csv", index_col=0, usecols=[0]).index); gp = {g: i for i, g in enumerate(genes)}
gs = pd.read_csv(f"{D}/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv", sep="\t", header=None); gs = gs[gs[0].isin(gp) & gs[1].isin(gp)]
gi, gj, y = gs[0].map(gp).to_numpy(), gs[1].map(gp).to_numpy(), gs[2].to_numpy().astype(int)
L = pd.Series(np.arange(NC), index=I * n + J).reindex(gi * n + gj).to_numpy().astype(np.int64)
lab = np.full(NC, -1, np.int8); lab[L] = y
Pa = sparse.csr_matrix((np.ones(y.sum()), (gi[y == 1], gj[y == 1])), shape=(n, n)); ind = (Pa @ Pa).tocsr(); sh = (Pa.T @ Pa).tocsr()
def types(idx):
    a, b = I[idx], J[idx]
    r = np.asarray(Pa[b, a]).ravel() > 0; i_ = np.asarray(ind[a, b]).ravel() > 0; s_ = np.asarray(sh[a, b]).ravel() > 0
    return dict(n=len(idx), reversed=r.mean(), indirect=i_.mean(), shared_regulator=s_.mean(), any=(r | i_ | s_).mean())
topL = lambda v, N: set(L[np.lexsort((L, -v[L]))[:N]])
V = topL(vote, 1000); rows = []
for m, v in models.items():
    M = topL(v, 1000)
    rows.append(dict(model=m, group="false edges ADDED (model top, not vote top)", **types(np.array([i for i in M - V if lab[i] == 0]))))
    rows.append(dict(model=m, group="false edges REMOVED (vote top, not model top)", **types(np.array([i for i in V - M if lab[i] == 0]))))
negs = L[y == 0]; rows.append(dict(model="-", group="all labelled negatives (base rate)", **types(negs)))
df = pd.DataFrame(rows); df.to_csv(f"{EXP}/results/trace_added_fp_types.csv", index=False)
pd.set_option("display.width", 200); print(df.round(3).to_string(index=False))
