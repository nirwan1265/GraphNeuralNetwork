"""
Vote-preserving test: does the GCN carry useful information inside vote tiers?

  A  existing:  (raw vote count, raw-score tie-breaker)
  B  proposed:  (raw vote count, GCN score, raw-score tie-breaker)
  reference:    (raw vote count, no-message-passing score, raw-score tie-breaker)

Higher first; last tie-breaker the candidate index. Vote count = number of the
18 algorithms with the pair in their top 4,511 (degree 2). Raw-score
tie-breaker = mean rank of the raw scores across algorithms (as in the package
vote). GCN score = frozen degree-2, 3-seed GCN-only ensemble. No retraining, no
tuning. Rankings are frozen (hashed) before the gold standard is read.
"""
import os, json, hashlib, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."
BIG = "/home/claude/dream5/ctx"
gm = json.load(open(f"{EXP}/results/graphs_manifest.json")); ALGS, n = gm["algorithms"], gm["n_genes"]
c = np.load(f"{BIG}/candidates.npz"); I, J = c["I"].astype(np.int64), c["J"].astype(np.int64); NC = len(I)
tops = np.load(f"{BIG}/topk.npz"); S = np.load(f"{BIG}/scores.npy")

def frozen(path, man, key):
    v = np.load(path)[key]
    assert hashlib.sha256(v.tobytes()).hexdigest() == json.load(open(man))["frozen_predictions_sha256"][key.replace("__", "|")]
    return v
gcn = frozen(f"{BIG}/full/frozen_predictions.npz", f"{EXP}/results/run_manifest_full.json", "ctx2_tgt2__ensemble__model")
nomp = frozen(f"{BIG}/nomp/frozen_predictions.npz", f"{EXP}/results/run_manifest_nomp.json", "nomp_tgt2__ensemble__model")

votes = np.zeros(NC, np.int16)
for a in ALGS:
    votes[tops[a][:gm["edge_budget"]["2"]]] += 1
raw_tie = np.mean([(rankdata(v) - 1) / (NC - 1) for v in S], 0)
idx = np.arange(NC)

def ranking(*keys):            # keys most-significant first, all "higher is better"
    order = np.lexsort((-idx,) + tuple(-k for k in reversed(keys)))   # lexsort: last key primary
    score = np.empty(NC, np.float64); score[order] = np.arange(NC, 0, -1)   # NC for the top pair
    return score
R = {"A: (vote, raw tie-breaker)": ranking(votes, raw_tie),
     "B: (vote, GCN score, raw tie-breaker)": ranking(votes, gcn, raw_tie),
     "reference: (vote, no-message-passing score, raw tie-breaker)": ranking(votes, nomp, raw_tie)}
for k, v in R.items():                                     # sanity: vote order preserved
    o = np.argsort(-v); assert np.all(np.diff(votes[o].astype(int)) <= 0), k
json.dump({k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in R.items()},
          open(f"{EXP}/results/tiebreak_frozen_sha256.json", "w"), indent=1)
print("frozen 3 rankings; vote order preserved in all", flush=True)

# ------------------------------- gold standard -------------------------------
Rp = "/home/claude/graphneuralnetwork/data"; D = f"{Rp}/e_coli/DREAM5_network_inference_challenge/Network3"
genes = list(pd.read_csv(f"{D}/input data/net3_exp_for_geneci.csv", index_col=0, usecols=[0]).index); gp = {g: i for i, g in enumerate(genes)}
gs = pd.read_csv(f"{D}/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv", sep="\t", header=None); gs = gs[gs[0].isin(gp) & gs[1].isin(gp)]
L = pd.Series(idx, index=I * n + J).reindex(gs[0].map(gp).to_numpy() * n + gs[1].map(gp).to_numpy()).to_numpy().astype(np.int64)
y = gs[2].to_numpy().astype(int); NPOS = int(y.sum()); lab = np.full(NC, -1, np.int8); lab[L] = y
topL = lambda v, N: L[np.argsort(-v[L], kind="stable")[:N]]      # scores are unique ranks

rows, gl = [], []
A_ = R["A: (vote, raw tie-breaker)"]
for k, v in R.items():
    row = dict(ranking=k, aupr=average_precision_score(y, v[L]), auroc=roc_auc_score(y, v[L]))
    for N in (100, 500, 1000, 2000):
        tp = int((lab[topL(v, N)] == 1).sum())
        row.update({f"TP@{N}": tp, f"FP@{N}": N - tp, f"FN@{N}": NPOS - tp})
    rows.append(row)
    if k != "A: (vote, raw tie-breaker)":
        for N in (100, 500, 1000, 2000):
            new, old = set(topL(v, N)), set(topL(A_, N))
            g_, l_ = [lab[i] for i in new - old], [lab[i] for i in old - new]
            gl.append(dict(ranking=k, budget=N, true_gained=g_.count(1), true_lost=l_.count(1),
                           false_added=g_.count(0), false_removed=l_.count(0)))
res = pd.DataFrame(rows); gl = pd.DataFrame(gl)

# within each vote tier: does the tie-breaker separate true from false labelled pairs?
tiers = []
for t in range(int(votes.max()), 0, -1):
    m = votes[L] == t
    if m.sum() and 0 < y[m].sum() < m.sum():
        tiers.append(dict(votes=t, labelled=int(m.sum()), positives=int(y[m].sum()),
                          raw_tie_auroc=roc_auc_score(y[m], raw_tie[L][m]),
                          gcn_auroc=roc_auc_score(y[m], gcn[L][m]),
                          nomp_auroc=roc_auc_score(y[m], nomp[L][m])))
tiers = pd.DataFrame(tiers)
out = f"{EXP}/results"
res.to_csv(f"{out}/tiebreak_scores.csv", index=False); gl.to_csv(f"{out}/tiebreak_gain_loss.csv", index=False)
tiers.to_csv(f"{out}/tiebreak_within_tiers.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(4).to_string(index=False)); print(gl.to_string(index=False)); print(tiers.round(3).to_string(index=False))
