"""
Group-then-average fusion on DREAM4 nets 1-5.

flat     : every algorithm weighted 1/23 (current)
family   : average inside each registry family, then families equally
cluster k: same, groups found by clustering the algorithms' input score
           correlations (average linkage, 1 - Spearman) - no gold standard used

Each is done for the GCN reconstructions (seed-averaged, min-max per
algorithm as in production) and for the input scores directly (rank-average,
no GCN), plus the 50/50 rank blend of the two.
"""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import average_precision_score, roc_auc_score

D = "/tmp/claude-0/-home-claude/c1e6368b-cbc9-585a-b7e9-153c31ab21cd/scratchpad/native/blend"
NETS = range(1, 6)
FAMILY = {
    "mutual_info": ["ARACNE", "BC3NET", "C3NET", "CLR", "MRNET", "MRNETB"],
    "trees": ["GENIE3_ET", "GENIE3_RF", "GRNBOOST2", "KBOOST", "NONLINEARODES"],
    "regression": ["INFERELATOR", "TIGRESS", "ELASTICNET", "PLSNET"],
    "correlation": ["PCIT", "PEARSON", "WGCNA"],
    "partial_corr": ["GLASSO"],
    "info_decomp": ["PIDC_UC", "PUC_UC"],
    "LEAP": ["LEAP"],
    "MEOMI": ["MEOMI"],
}


def tri(M):
    n = M.shape[0]; iu = np.triu_indices(n, 1); return np.maximum(M, M.T)[iu]


def r01(v):
    return (rankdata(v) - 1) / (len(v) - 1)


nets = {}
for net in NETS:
    gs = np.load(f"{D}/gs_net{net}.npy")
    raw = dict(np.load(f"{D}/raw_net{net}.npz"))
    seeds = [dict(np.load(f"{D}/peralg_net{net}_s{s}.npz")) for s in (0, 1, 2)]
    algs = sorted(raw)
    nets[net] = dict(t=tri(gs),
                     inp={a: r01(tri(raw[a])) for a in algs},
                     gcn={a: tri(np.mean([s[a] for s in seeds], 0)) for a in algs})
ALGS = sorted(nets[1]["inp"])
assert sorted(sum(FAMILY.values(), [])) == ALGS

# ---- unsupervised clusters from input-score similarity (mean over nets)
C = np.mean([[[spearmanr(nets[n]["inp"][a], nets[n]["inp"][b]).statistic for b in ALGS]
              for a in ALGS] for n in NETS], 0)
Z = linkage(squareform(1 - C, checks=False), "average")
CLUSTERS = {}
for k in (5, 7, 9, 12):
    lab = fcluster(Z, k, "maxclust")
    CLUSTERS[f"cluster{k}"] = {f"c{c}": [a for a, l in zip(ALGS, lab) if l == c] for c in set(lab)}
SCHEMES = {"flat": {a: [a] for a in ALGS}, "family": FAMILY, **CLUSTERS}


def fuse(scores, groups):
    return np.mean([np.mean([scores[a] for a in g], 0) for g in groups.values()], 0)


rows = []
for name, groups in SCHEMES.items():
    for net in NETS:
        d = nets[net]
        g = fuse(d["gcn"], groups); r = fuse(d["inp"], groups)
        for kind, p in (("gcn", g), ("no_gcn", r), ("blend50", 0.5 * r01(g) + 0.5 * r01(r))):
            rows.append(dict(scheme=name, kind=kind, net=net,
                             aupr=average_precision_score(d["t"], p),
                             auroc=roc_auc_score(d["t"], p)))
df = pd.DataFrame(rows); df.to_csv(f"{D}/group_results.csv", index=False)

print("mean over 5 nets")
print(df.groupby(["scheme", "kind"])[["aupr", "auroc"]].mean().unstack().round(4).to_string())
print("\nnets where scheme beats flat (GCN, AUPR):")
p = df[df.kind == "gcn"].pivot(index="net", columns="scheme", values="aupr")
print((p.drop(columns="flat").gt(p.flat, axis=0)).sum().to_string())

print("\nper-algorithm input AUPR (mean over nets), for context only:")
pa = {a: np.mean([average_precision_score(nets[n]["t"], nets[n]["inp"][a]) for n in NETS]) for a in ALGS}
for fam, g in FAMILY.items():
    print(f"  {fam:12s} " + ", ".join(f"{a} {pa[a]:.3f}" for a in g))
for k, groups in CLUSTERS.items():
    print(f"\n{k}: " + " | ".join(", ".join(g) for g in groups.values()))
