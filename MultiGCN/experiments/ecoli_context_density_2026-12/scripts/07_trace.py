"""
Where is evidence lost? GCN (context 2) vs the no-message-passing control.

Part A (label-free, hashed before the gold standard is read), per model:
  stage 1  raw vote over the binary degree-2 targets (what the model is given)
  stage 2  vote over each algorithm's reconstruction (its top 4,511)
  stage 3  flat mean of the min-max reconstructions
  stage 4  agreement-weighted model output (frozen, as in the pipeline)
  stage 5  final pipeline (frozen)
  retention: share of each algorithm's own 4,511 targets still in its
             reconstruction's top 4,511
Part B (gold standard): AUPR / TP@1000 per stage; per-seed scores; tracing of
the true edges lost relative to the raw vote at budget 1,000.
"""
import os, json, hashlib, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."
BIG = "/home/claude/dream5/ctx"
gm = json.load(open(f"{EXP}/results/graphs_manifest.json"))
ALGS, n = gm["algorithms"], gm["n_genes"]; A = len(ALGS); K2 = gm["edge_budget"]["2"]
c = np.load(f"{BIG}/candidates.npz"); I, J = c["I"].astype(np.int64), c["J"].astype(np.int64); NC = len(I)
tops = np.load(f"{BIG}/topk.npz"); S = np.load(f"{BIG}/scores.npy")
pct = lambda v: ((rankdata(v) - 1) / (len(v) - 1)).astype(np.float32)
def ranked_top(v, k): return np.lexsort((np.arange(len(v)), -v))[:k]
Xraw = np.stack([pct(v) for v in S]); raw_mean = Xraw.mean(0)
T = np.zeros((A, NC), bool)
for r, a in enumerate(ALGS): T[r, tops[a][:K2]] = True

def frozen(path, man, prefix):
    P = {k.replace("__", "|"): v for k, v in np.load(path).items()}
    m = json.load(open(man))
    for k, v in P.items(): assert hashlib.sha256(v.tobytes()).hexdigest() == m["frozen_predictions_sha256"][k], k
    return {k: v for k, v in P.items() if k.startswith(prefix)}, m
Pg, mg = frozen(f"{BIG}/full/frozen_predictions.npz", f"{EXP}/results/run_manifest_full.json", "ctx2_tgt2")
Pn, mn = frozen(f"{BIG}/nomp/frozen_predictions.npz", f"{EXP}/results/run_manifest_nomp.json", "nomp_tgt2")
MODELS = {"GCN (R-GCN, context 2)": ("full", "ctx2_tgt2", Pg), "no message passing": ("nomp", "nomp_tgt2", Pn)}

scores, recpct, retention = {}, {}, []
scores["stage 1: raw vote over the binary targets"] = T.sum(0) + 1e-3 * raw_mean
for name, (d, cfg, P) in MODELS.items():
    E = sum(np.load(f"{BIG}/{d}/{cfg}_seed{s}.npy").astype(np.float64) for s in (0, 1, 2)) / 3
    E = E.astype(np.float32)
    mm = (E - E.min(1, keepdims=True)) / (E.max(1, keepdims=True) - E.min(1, keepdims=True) + 1e-12)
    Rp = np.stack([pct(e) for e in E]); recpct[name] = Rp
    v = np.zeros(NC, np.float32)
    for r in range(A):
        top = ranked_top(E[r], K2); v[top] += 1
        retention.append(dict(model=name, algorithm=ALGS[r], own_targets_kept_in_top4511=T[r, top].mean(),
                              median_pct_of_own_targets=float(np.median(Rp[r, T[r]]))))
    scores[f"{name} | stage 2: vote over reconstructions"] = v + 1e-3 * Rp.mean(0)
    scores[f"{name} | stage 3: flat mean of reconstructions"] = mm.mean(0)
    scores[f"{name} | stage 4: agreement-weighted model output"] = P[f"{cfg}|ensemble|model"]
    scores[f"{name} | stage 5: final pipeline"] = P[f"{cfg}|ensemble|pipeline"]
    for s in (0, 1, 2):
        scores[f"{name} | seed {s} model"] = P[f"{cfg}|seed{s}|model"]
        scores[f"{name} | seed {s} pipeline"] = P[f"{cfg}|seed{s}|pipeline"]
    del E, mm
ret = pd.DataFrame(retention)
json.dump({k: hashlib.sha256(np.asarray(v).tobytes()).hexdigest() for k, v in scores.items()},
          open(f"{EXP}/results/trace_frozen_sha256.json", "w"), indent=1)
print("frozen", len(scores), "label-free scores", flush=True)
print(ret.groupby("model")[["own_targets_kept_in_top4511", "median_pct_of_own_targets"]].describe()
      .loc[:, (slice(None), ["mean", "min", "max"])].round(3).to_string())

# ------------------------------- gold standard -------------------------------
R = "/home/claude/graphneuralnetwork/data"
D = f"{R}/e_coli/DREAM5_network_inference_challenge/Network3"
genes = list(pd.read_csv(f"{D}/input data/net3_exp_for_geneci.csv", index_col=0, usecols=[0]).index)
gp = {g: i for i, g in enumerate(genes)}
gs = pd.read_csv(f"{D}/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv", sep="\t", header=None)
gs = gs[gs[0].isin(gp) & gs[1].isin(gp)]
L = pd.Series(np.arange(NC), index=I * n + J).reindex(gs[0].map(gp).to_numpy() * n + gs[1].map(gp).to_numpy()).to_numpy().astype(np.int64)
y = gs[2].to_numpy().astype(int); lab = np.full(NC, -1, np.int8); lab[L] = y
def topL(v, N): return L[np.lexsort((L, -v[L]))[:N]]
rows = []
for k, v in scores.items():
    sel = topL(v, 1000)
    rows.append(dict(score=k, aupr=average_precision_score(y, v[L]), auroc=roc_auc_score(y, v[L]),
                     TP_at_1000=int((lab[sel] == 1).sum())))
st = pd.DataFrame(rows); st.to_csv(f"{EXP}/results/trace_stages.csv", index=False)
ret.to_csv(f"{EXP}/results/trace_retention.csv", index=False)
pd.set_option("display.width", 220); print(st.round(4).to_string(index=False))

# trace the true edges lost vs the raw vote at 1,000
vote = set(topL(scores["stage 1: raw vote over the binary targets"], 1000))
tr = []
for name, (d, cfg, P) in MODELS.items():
    mod = set(topL(scores[f"{name} | stage 4: agreement-weighted model output"], 1000))
    groups = {"lost true (in vote top, not model top)": [i for i in vote - mod if lab[i] == 1],
              "kept true (in both)": [i for i in vote & mod if lab[i] == 1],
              "added false (in model top, not vote top)": [i for i in mod - vote if lab[i] == 0]}
    Rp = recpct[name]
    st3 = pct(scores[f"{name} | stage 3: flat mean of reconstructions"])
    st4 = pct(scores[f"{name} | stage 4: agreement-weighted model output"])
    for g, idx in groups.items():
        idx = np.array(idx, int)
        own = [np.median(Rp[T[:, i], i]) if T[:, i].any() else np.nan for i in idx]
        tr.append(dict(model=name, group=g, edges=len(idx),
                       algorithms_with_it_as_target=np.median(T[:, idx].sum(0)),
                       raw_mean_pct=np.median(raw_mean[idx]),
                       reconstruction_pct_where_target=np.nanmedian(own),
                       reconstruction_pct_all_algs=np.median(Rp[:, idx].mean(0)),
                       flat_mean_pct=np.median(st3[idx]), weighted_model_pct=np.median(st4[idx])))
tr = pd.DataFrame(tr); tr.to_csv(f"{EXP}/results/trace_lost_edges.csv", index=False)
print(tr.round(4).to_string(index=False))
