"""
Diagnostics on the frozen context-density predictions (no training).

Part A (label-free, frozen and hashed before the gold standard is read):
  raw_vote          each algorithm's top 4,511 (= degree 2), flat votes, ties by mean rank
  raw_multidepth    share of algorithms with the pair in their top k(d), averaged over
                    d = 0.5, 1, 2, 4, 8, 16 (ties by mean rank)
  raw_consensus90_d pairs in the top k(d) of >= 90% of algorithms (>= 17 of 18)
  gcn_persistence   per algorithm: share of the 3 context densities (2, 8, 16) at which
                    the pair is in that algorithm's reconstructed top 4,511 (3-seed mean
                    output); averaged over algorithms (each counts at most 1)
  gcn_persist90     pairs with gcn_persistence >= 0.9
Part B (gold standard): budgets, gains/losses, inside/outside input edges, error types.
"""
import os, sys, json, hashlib, numpy as np, pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."
BIG = "/home/claude/dream5/ctx"
gm = json.load(open(f"{EXP}/results/graphs_manifest.json"))
man = json.load(open(f"{EXP}/results/run_manifest_full.json"))
ALGS, n = gm["algorithms"], gm["n_genes"]
c = np.load(f"{BIG}/candidates.npz"); I, J = c["I"].astype(np.int64), c["J"].astype(np.int64)
NC = len(I); code = I * n + J
tops = np.load(f"{BIG}/topk.npz")
S = np.load(f"{BIG}/scores.npy")
P = {k.replace("__", "|"): v for k, v in np.load(f"{BIG}/full/frozen_predictions.npz").items()}
for k, v in P.items():
    assert hashlib.sha256(v.tobytes()).hexdigest() == man["frozen_predictions_sha256"][k], k
CFG = {"ctx2_tgt2": 2, "ctx8_tgt2": 8, "ctx16_tgt2": 16}
kdeg = lambda d: int(round(d * n / 2))

# ------------------------------- Part A: label-free -------------------------------
X = np.stack([(rankdata(v) - 1) / (NC - 1) for v in S]).astype(np.float32)
meanrank = X.mean(0)
scores = {f"single {a}": S[r] for r, a in enumerate(ALGS)}
scores["raw rank-average (agreement)"] = P["raw_rank_average_agreement"]
votes = np.zeros(NC, np.float32)
for a in ALGS:
    votes[tops[a][:kdeg(2)]] += 1
scores["raw vote (top 4,511 each)"] = votes + 1e-3 * meanrank

def ranked_top(v, k):                         # top k by score, ties by candidate index
    return np.lexsort((np.arange(len(v)), -v))[:k]

DEPTHS = (0.5, 1, 2, 4, 8, 16)
support = {}
for d in DEPTHS:
    cnt = np.zeros(NC, np.int16)
    for r in range(len(ALGS)):
        cnt[ranked_top(S[r], kdeg(d))] += 1    # same ranking as 02_build_graphs
    support[d] = cnt
scores["raw multi-depth agreement"] = (np.mean([support[d] / len(ALGS) for d in DEPTHS], 0)
                                       + 1e-3 * meanrank).astype(np.float32)
need = int(np.ceil(0.9 * len(ALGS)))
subsets = {f"raw >=90% agreement, top k(deg {d})": np.flatnonzero(support[d] >= need) for d in DEPTHS}

ens = {}
for cfg in CFG:
    acc = sum(np.load(f"{BIG}/full/{cfg}_seed{s}.npy").astype(np.float64) for s in (0, 1, 2))
    ens[cfg] = (acc / 3).astype(np.float32)
persist = np.zeros(NC, np.float32)
for r in range(len(ALGS)):
    hit = np.zeros(NC, np.float32)
    for cfg in CFG:
        hit[ranked_top(ens[cfg][r], kdeg(2))] += 1
    persist += hit / len(CFG)
persist /= len(ALGS)
scores["GCN persistence across densities"] = persist + 1e-3 * meanrank
subsets["GCN persistence >= 0.9"] = np.flatnonzero(persist >= 0.9)
for cfg in CFG:
    scores[f"GCN model only, context {CFG[cfg]}"] = P[f"{cfg}|ensemble|model"]
    scores[f"pipeline (GCN + raw blend), context {CFG[cfg]}"] = P[f"{cfg}|ensemble|pipeline"]
del ens
frozen = {k: hashlib.sha256(np.asarray(v).tobytes()).hexdigest() for k, v in scores.items()}
frozen.update({k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in subsets.items()})
json.dump(frozen, open(f"{EXP}/results/diagnostics_frozen_sha256.json", "w"), indent=1)
print("frozen", len(scores), "scores and", len(subsets), "subsets", flush=True)

# input-edge unions (what the GCN was given), per configuration
inp = {}
for cfg, d in CFG.items():
    u = np.zeros(NC, bool)
    for a in ALGS:
        u[tops[a][:kdeg(d)]] = True
    inp[cfg] = u

# ------------------------------- Part B: gold standard -------------------------------
R = "/home/claude/graphneuralnetwork/data"
D = f"{R}/e_coli/DREAM5_network_inference_challenge/Network3"
genes = list(pd.read_csv(f"{D}/input data/net3_exp_for_geneci.csv", index_col=0, usecols=[0]).index)
gpos = {g: i for i, g in enumerate(genes)}
gs = pd.read_csv(f"{D}/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv", sep="\t", header=None)
gs = gs[gs[0].isin(gpos) & gs[1].isin(gpos)]
gi, gj, y = gs[0].map(gpos).to_numpy(), gs[1].map(gpos).to_numpy(), gs[2].to_numpy().astype(int)
cidx = pd.Series(np.arange(NC), index=code).reindex(gi * n + gj).to_numpy()
assert not np.isnan(cidx).any(); L = cidx.astype(np.int64)          # labelled -> candidate index
NPOS = int(y.sum())
label_of = np.full(NC, -1, np.int8); label_of[L] = y

Pa = sparse.csr_matrix((np.ones(NPOS), (gi[y == 1], gj[y == 1])), shape=(n, n))
indirect = (Pa @ Pa).tocsr(); shared = (Pa.T @ Pa).tocsr()
def err_types(idx):                                # flags for candidate pairs idx
    a, b = I[idx], J[idx]
    rev = np.asarray(Pa[b, a]).ravel() > 0
    ind = np.asarray(indirect[a, b]).ravel() > 0
    sh = np.asarray(shared[a, b]).ravel() > 0
    return rev, ind, sh

BUDGETS = (100, 500, 1000, 2000)
def top_labelled(v, N):                            # top N labelled pairs, ties by index
    sv = v[L]
    o = np.lexsort((L, -sv))[:N]
    return L[o]

rows, auc = [], []
for name, v in scores.items():
    s = v[L]
    auc.append(dict(method=name, aupr=average_precision_score(y, s), auroc=roc_auc_score(y, s)))
    for N in BUDGETS:
        sel = top_labelled(v, N); tp = int((label_of[sel] == 1).sum())
        rows.append(dict(method=name, budget=N, TP=tp, FP=N - tp, FN=NPOS - tp,
                         precision=tp / N, recall=tp / NPOS))
budget = pd.DataFrame(rows); aucs = pd.DataFrame(auc)
for name, idx in subsets.items():                   # fixed-size consensus networks
    lab = label_of[idx]; tp = int((lab == 1).sum()); fp = int((lab == 0).sum())
    rows.append(dict(method=name, budget=f"subset: {len(idx)} pairs, {tp + fp} labelled", TP=tp, FP=fp,
                     FN=NPOS - tp, precision=tp / max(tp + fp, 1), recall=tp / NPOS))
budget = pd.DataFrame(rows)

# gains / losses vs raw fusion, and inside vs outside the input edges
gl, io = [], []
for ref in ("raw rank-average (agreement)", "raw vote (top 4,511 each)"):
    for cfg, d in CFG.items():
        for kind in ("GCN model only", "pipeline (GCN + raw blend)"):
            m = f"{kind}, context {d}"
            for N in BUDGETS:
                A_ = set(top_labelled(scores[m], N)); B_ = set(top_labelled(scores[ref], N))
                lab = lambda S_: np.array([label_of[i] for i in S_], int)
                g, l_ = lab(A_ - B_), lab(B_ - A_)
                gl.append(dict(method=m, reference=ref, budget=N,
                               true_gained=int((g == 1).sum()), true_lost=int((l_ == 1).sum()),
                               false_added=int((g == 0).sum()), false_removed=int((l_ == 0).sum()),
                               net_TP=int((g == 1).sum() - (l_ == 1).sum())))
for cfg, d in CFG.items():
    for m in (f"GCN model only, context {d}", f"pipeline (GCN + raw blend), context {d}",
              "raw rank-average (agreement)"):
        for N in BUDGETS:
            sel = top_labelled(scores[m], N); ins = inp[cfg][sel]; lab = label_of[sel]
            io.append(dict(method=m, input_edges=f"context {d} union", budget=N,
                           inside=int(ins.sum()), inside_TP=int((lab[ins] == 1).sum()),
                           outside_new=int((~ins).sum()), outside_TP=int((lab[~ins] == 1).sum()),
                           inside_precision=(lab[ins] == 1).mean() if ins.any() else np.nan,
                           outside_precision=(lab[~ins] == 1).mean() if (~ins).any() else np.nan))
gl = pd.DataFrame(gl); io = pd.DataFrame(io).drop_duplicates()

# false-positive types at budget 1,000 vs all labelled negatives
et = []
negs = L[y == 0]
for name, idx in [("all labelled negatives (base rate)", negs)] + [
        (m, (lambda s_: s_[label_of[s_] == 0])(top_labelled(scores[m], 1000))) for m in
        ["raw rank-average (agreement)", "raw vote (top 4,511 each)", "raw multi-depth agreement",
         "GCN persistence across densities", "single PORTIA", "single PEARSON", "single GENIE3_RF"]
        + [f"GCN model only, context {d}" for d in CFG.values()]
        + [f"pipeline (GCN + raw blend), context {d}" for d in CFG.values()]]:
    rev, ind, sh = err_types(idx)
    et.append(dict(method=name, false_positives=len(idx), reversed_true_edge=rev.mean(),
                   indirect_A_B_C=ind.mean(), shared_regulator=sh.mean(),
                   any_of_these=(rev | ind | sh).mean()))
et = pd.DataFrame(et)

out = f"{EXP}/results"
aucs.to_csv(f"{out}/diag_aupr.csv", index=False); budget.to_csv(f"{out}/diag_budgets.csv", index=False)
gl.to_csv(f"{out}/diag_gain_loss.csv", index=False); io.to_csv(f"{out}/diag_inside_outside.csv", index=False)
et.to_csv(f"{out}/diag_fp_types.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(aucs.sort_values("aupr", ascending=False).round(4).to_string(index=False))
b = budget[budget.budget.astype(str).isin(["1000"]) | budget.budget.astype(str).str.startswith("subset")]
print(b.sort_values("TP", ascending=False).round(4).to_string(index=False))
print(budget[budget.budget.apply(lambda x: not isinstance(x, str))].pivot_table(index="method", columns="budget", values="TP", aggfunc="first").to_string())
print(gl.round(3).to_string(index=False)); print(io.round(3).to_string(index=False))
print(et.round(3).to_string(index=False))
