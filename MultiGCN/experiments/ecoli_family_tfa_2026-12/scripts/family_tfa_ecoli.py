"""
E. coli, label-free, existing 18 algorithm matrices (directed reading). Settings fixed before scoring.

1) FAMILY VOTE. Families by method type (not by accuracy):
   correlation {PEARSON, WGCNA, PCIT, LEAP} | mutual information {CLR, MRNET, MRNETB} |
   trees {GENIE3_RF, GENIE3_ET, GRNBOOST2, DYNGENIE3} | regression {ELASTICNET, PLSNET, TIGRESS_LITE, KBOOST} |
   partial correlation / precision {PORTIA, GENENET} | ANOVA {ANOVA}
   F1 one vote per family: family score = mean member percentile, its top 4,511 pairs get 1 vote
   F2 fractional: each algorithm's top 4,511 vote with weight 1 / family size
   F3 family rank-average: mean over families of the family-mean percentile
2) TF ACTIVITY (TFA). Prior = pairs with >= 2 votes in the 18-algorithm vote.
   For TF t with >= 3 prior targets: sign_j = sign(corr(x_j, PC1 of its z-scored targets)),
   activity A_t(s) = mean_j sign_j x_j(s) (z-scored genes); when scoring t -> j, j is left out of
   A_t (leave-one-out). TFs with < 3 prior targets use their own expression.
   T1 |corr(A_t^-j, x_j)|           vs control C1 |corr(x_t, x_j)| (TF expression)
   T2 per-target ElasticNet on all TF activities (alpha 0.1, l1_ratio 0.5, z-scored, fixed),
      score |beta|                     vs control C2 same ElasticNet on TF expression
   Also each added to the 18-algorithm vote as a 19th voter.
"""
import os, sys, json, time, hashlib, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from scipy.stats import rankdata
from sklearn.linear_model import ElasticNet
from sklearn.metrics import average_precision_score, roc_auc_score
from joblib import Parallel, delayed
CTX = "/home/claude/dream5/ctx"
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."; os.makedirs(f"{EXP}/results", exist_ok=True)
BIG = "/home/claude/dream5/famtfa"; os.makedirs(BIG, exist_ok=True)
gm = json.load(open("/home/claude/graphneuralnetwork/MultiGCN/experiments/ecoli_context_density_2026-12/results/graphs_manifest.json"))
ALGS, n = gm["algorithms"], gm["n_genes"]; K = 4511
FAM = {"correlation": ["PEARSON", "WGCNA", "PCIT", "LEAP"], "mi": ["CLR", "MRNET", "MRNETB"],
       "trees": ["GENIE3_RF", "GENIE3_ET", "GRNBOOST2", "DYNGENIE3"],
       "regression": ["ELASTICNET", "PLSNET", "TIGRESS_LITE", "KBOOST"],
       "partial": ["PORTIA", "GENENET"], "anova": ["ANOVA"]}
assert sorted(sum(FAM.values(), [])) == sorted(ALGS)
c = np.load(f"{CTX}/candidates.npz"); I, J, tfs = c["I"].astype(np.int64), c["J"].astype(np.int64), c["tfs"]
S = np.load(f"{CTX}/scores.npy"); NC = len(I); idx = np.arange(NC)
pct = lambda v: ((rankdata(v) - 1) / (len(v) - 1)).astype(np.float32)
top = lambda v, k=K: np.lexsort((idx, -v))[:k]
X = {a: pct(S[r]) for r, a in enumerate(ALGS)}
meanrank = np.mean(list(X.values()), 0)
P = {}

votes = np.zeros(NC)
for a in ALGS: votes[top(S[ALGS.index(a)])] += 1
P["vote (18 algorithms)"] = votes + 1e-3 * meanrank
fam_score = {f: np.mean([X[a] for a in m], 0) for f, m in FAM.items()}
v1 = np.zeros(NC)
for f, s in fam_score.items(): v1[top(s)] += 1
P["F1 family vote (one vote per family)"] = v1 + 1e-3 * np.mean(list(fam_score.values()), 0)
v2 = np.zeros(NC)
for f, m in FAM.items():
    for a in m: v2[top(S[ALGS.index(a)])] += 1 / len(m)
P["F2 fractional vote (1/family size)"] = v2 + 1e-3 * meanrank
P["F3 family rank-average"] = np.mean(list(fam_score.values()), 0)
print("family variants done", flush=True)

# ---------------------------- TF activity ----------------------------
R_ = "/home/claude/graphneuralnetwork/data/e_coli/DREAM5_network_inference_challenge/Network3"
E = pd.read_csv(f"{R_}/input data/net3_exp_for_geneci.csv", index_col=0)
E.index = [str(g).strip() for g in E.index]
Z = E.to_numpy(np.float64); Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-12)   # genes x samples
ns = Z.shape[1]
prior = votes >= 2
print(f"prior: {int(prior.sum())} TF->gene pairs with >= 2 votes", flush=True)
T = len(tfs); tpos = {t: k for k, t in enumerate(tfs)}
A = np.zeros((T, ns)); sgn = {}; members = {}; ntar = np.zeros(T, int)
for k, t in enumerate(tfs):
    tj = J[(I == t) & prior]
    if len(tj) >= 3:
        M = Z[tj]
        u = np.linalg.svd(M - M.mean(1, keepdims=True), full_matrices=False)[2][0]
        s = np.sign(M @ u); s[s == 0] = 1
        if np.sum(s) < 0: s = -s
        A[k] = (s[:, None] * M).mean(0); sgn[k] = dict(zip(tj, s)); members[k] = tj; ntar[k] = len(tj)
    else:
        A[k] = Z[t]
print(f"activities: {int((ntar >= 3).sum())} of {T} TFs from targets, the rest from own expression", flush=True)

def loo_act(k, j):
    """activity of TF k with target j left out"""
    if ntar[k] >= 3 and j in sgn[k]:
        return (A[k] * ntar[k] - sgn[k][j] * Z[j]) / (ntar[k] - 1)
    return A[k]

zs = lambda v: (v - v.mean()) / (v.std() + 1e-12)
# T1 / C1: correlation scores (vectorised; LOO only where j is a prior target)
Az = (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-12)
ti = np.array([tpos[t] for t in I])
t1 = np.abs((Az @ Z.T / ns)[ti, J])
for p in np.flatnonzero(prior):
    k = tpos[I[p]]
    if ntar[k] >= 3:
        t1[p] = abs(np.mean(zs(loo_act(k, J[p])) * Z[J[p]]))
P["T1 |corr(TF activity, target)|"] = t1.astype(np.float32)
P["C1 |corr(TF expression, target)|"] = np.abs((Z[tfs] @ Z.T / ns)[ti, J]).astype(np.float32)
print("correlation scores done", flush=True)

def en_target(j, use_activity):
    cand = np.flatnonzero(tfs != j)
    if use_activity:
        M = np.stack([loo_act(k, j) for k in cand])
    else:
        M = Z[tfs[cand]]
    M = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-12)
    m = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=3000).fit(M.T, Z[j])
    out = np.zeros(T); out[cand] = np.abs(m.coef_); return out
for name, ua in (("T2 ElasticNet on TF activities", True), ("C2 ElasticNet on TF expression", False)):
    t0 = time.time()
    B = np.column_stack(Parallel(n_jobs=2)(delayed(en_target)(j, ua) for j in range(n)))   # T x n
    P[name] = B[ti, J].astype(np.float32)
    print(f"{name}: {time.time() - t0:.0f} s, nonzero {float((B > 0).mean()):.3f}", flush=True)

for nm in ("T1 |corr(TF activity, target)|", "C1 |corr(TF expression, target)|",
           "T2 ElasticNet on TF activities", "C2 ElasticNet on TF expression"):
    v = votes.copy(); v[top(P[nm])] += 1
    P[f"vote 18 + {nm[:2]}"] = v + 1e-3 * (meanrank * 18 + pct(P[nm])) / 19
np.savez(f"{BIG}/frozen.npz", **{k: np.asarray(v, np.float32) for k, v in P.items()})
sha = {k: hashlib.sha256(np.asarray(v, np.float32).tobytes()).hexdigest() for k, v in P.items()}
json.dump(dict(sha256=sha, prior_pairs=int(prior.sum()), tfs_with_activity=int((ntar >= 3).sum())),
          open(f"{EXP}/results/frozen_manifest.json", "w"), indent=1)
print("FROZEN", flush=True)

# ---------------------------- evaluation (after freezing) ----------------------------
gp = {x: i for i, x in enumerate(E.index)}
gs = pd.read_csv(f"{R_}/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv", sep="\t", header=None)
gs = gs[gs[0].isin(gp) & gs[1].isin(gp)]
L = pd.Series(idx, index=I * n + J).reindex(gs[0].map(gp).to_numpy() * n + gs[1].map(gp).to_numpy()).to_numpy().astype(np.int64)
y = gs[2].to_numpy().astype(int)
F = dict(np.load(f"{BIG}/frozen.npz")); rows = []
for k, v in F.items():
    assert hashlib.sha256(v.tobytes()).hexdigest() == sha[k]
    o = np.lexsort((L, -v[L]))[:1000]
    rows.append(dict(method=k, aupr=average_precision_score(y, v[L]), auroc=roc_auc_score(y, v[L]), TP_at_1000=int(y[o].sum())))
df = pd.DataFrame(rows); df.to_csv(f"{EXP}/results/scores.csv", index=False)
pd.set_option("display.width", 200); print(df.round(4).to_string(index=False))
