"""
Every fusion flavour on one graph setting, DREAM4 nets 1-5.
    python all_eval.py blend            # top-8-neighbours graphs
    python all_eval.py blend_natural    # 0.2-cutoff graphs

GCN = seed-averaged per-algorithm reconstruction. Rank-average uses the raw
scores and does not depend on the graph setting.
"""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc

ROOT = "/tmp/claude-0/-home-claude/c1e6368b-cbc9-585a-b7e9-153c31ab21cd/scratchpad/native/"
D = ROOT + sys.argv[1]; NETS = range(1, 6)
FAMILY = {"mi": ["ARACNE", "BC3NET", "C3NET", "CLR", "MRNET", "MRNETB"],
          "trees": ["GENIE3_ET", "GENIE3_RF", "GRNBOOST2", "KBOOST", "NONLINEARODES"],
          "regr": ["INFERELATOR", "TIGRESS", "ELASTICNET", "PLSNET"],
          "corr": ["PCIT", "PEARSON", "WGCNA"], "pcor": ["GLASSO"],
          "pid": ["PIDC_UC", "PUC_UC"], "leap": ["LEAP"], "meomi": ["MEOMI"]}


def tri(M):
    iu = np.triu_indices(M.shape[0], 1); return np.maximum(M, M.T)[iu]


def r01(v):
    return (rankdata(v) - 1) / (len(v) - 1)


nets = {}
for n in NETS:
    raw = dict(np.load(f"{D}/raw_net{n}.npz"))
    seeds = [dict(np.load(f"{D}/peralg_net{n}_s{s}.npz")) for s in (0, 1, 2)]
    nets[n] = dict(t=tri(np.load(f"{D}/gs_net{n}.npy")),
                   inp={a: r01(tri(raw[a])) for a in raw},
                   gcn={a: tri(np.mean([s[a] for s in seeds], 0)) for a in raw},
                   katz=r01(tri(np.load(f"{D}/katz_net{n}.npy"))))
ALGS = sorted(nets[1]["inp"])

C = np.mean([[[spearmanr(nets[n]["inp"][a], nets[n]["inp"][b]).statistic for b in ALGS]
              for a in ALGS] for n in NETS], 0)
Z = linkage(squareform(1 - C, checks=False), "average")
clusters = {k: {c: [a for a, l in zip(ALGS, fcluster(Z, k, "maxclust")) if l == c]
                for c in set(fcluster(Z, k, "maxclust"))} for k in (5, 9, 12)}


def weights(d, scheme):
    """per-algorithm weights summing to 1"""
    if scheme == "flat":
        return {a: 1 / len(ALGS) for a in ALGS}
    if scheme.startswith("agree"):
        p = int(scheme[-1]); X = np.array([d["inp"][a] for a in ALGS])
        rho = np.array([spearmanr(X[i], np.delete(X, i, 0).mean(0)).statistic for i in range(len(ALGS))])
        w = np.clip(rho, 0, None) ** p; w /= w.sum(); return dict(zip(ALGS, w))
    groups = FAMILY if scheme == "family" else clusters[int(scheme[7:])]
    return {a: 1 / len(groups) / len(g) for g in groups.values() for a in g}


rows = []
for scheme in ("flat", "family", "cluster5", "cluster9", "cluster12", "agree_p1", "agree_p2", "agree_p4"):
    for n in NETS:
        d = nets[n]; w = weights(d, scheme)
        g = r01(sum(w[a] * d["gcn"][a] for a in ALGS)); r = r01(sum(w[a] * d["inp"][a] for a in ALGS))
        out = {"GCN": g, "no GCN": r, "GCN+RA 50/50": 0.5 * g + 0.5 * r}
        if scheme == "flat":
            out.update({"Katz": d["katz"], "GCN+Katz 50/50": 0.5 * g + 0.5 * d["katz"],
                        "GCN+RA+Katz": 0.5 * g + 0.25 * r + 0.25 * d["katz"]})
        for kind, p in out.items():
            rows.append(dict(scheme=scheme, kind=kind, net=n, aupr=ap(d["t"], p), auroc=roc(d["t"], p)))
df = pd.DataFrame(rows); df.to_csv(f"{D}/all_results.csv", index=False)
m = df.groupby(["scheme", "kind"], sort=False)[["aupr", "auroc"]].mean().round(4)
print(m.to_string())
