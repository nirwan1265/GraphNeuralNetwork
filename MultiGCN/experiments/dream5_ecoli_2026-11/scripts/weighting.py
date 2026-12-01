"""
Unsupervised algorithm weighting for the rank-average (no GCN), tested on
DREAM4 nets 1-5 (23 algorithms, undirected) and DREAM5 E. coli (15 algorithms,
TF -> gene gold-standard pairs). No rule looks at a gold standard.

Rules
  flat              equal weights
  spearman          current: Spearman vs leave-one-out consensus, ^2
  xfam_spearman     same, but the consensus excludes the algorithm's own family
                    (MI clones cannot vouch for each other)
  top               overlap of the algorithm's top-k pairs with the leave-one-out
                    consensus top-k, minus chance, ^2 (k = 1% of candidates) -
                    agreement where it matters, not over the bulk of non-edges
  xfam_top          top, consensus from other families only
Each with and without dropping near-empty outputs (an algorithm that scores
fewer than 10% of candidate pairs above zero).
"""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc
from multigcn.data.loaders import load_edge_list
from multigcn.registry import ALGORITHMS

R = "/home/claude/graphneuralnetwork/data"


def fam(a):
    return ALGORITHMS[a].family if a in ALGORITHMS else a


def datasets():
    for n in range(1, 6):
        g = pd.read_csv(f"{R}/Database.DREAM4/GS/dream4_100_0{n}_gs.csv", index_col=0)
        genes = list(g.index); gs = (g.loc[genes, genes].values > 0).astype(int)
        I, J = np.triu_indices(len(genes), 1)
        Y = np.maximum(gs, gs.T)[I, J]
        d = f"/home/claude/dream5/dream4/net{n}"
        mats = {f[4:-4]: load_edge_list(f"{d}/{f}", genes) for f in sorted(os.listdir(d))}
        # candidates = all pairs; scored = all pairs
        yield f"DREAM4 net{n}", mats, (I, J), (I, J, Y)
    D = f"{R}/e_coli/DREAM5_network_inference_challenge/Network3"
    genes = list(pd.read_csv(f"{D}/input data/net3_exp_for_geneci.csv", index_col=0, usecols=[0]).index)
    pos = {g: i for i, g in enumerate(genes)}
    tfs = sorted({pos[t.strip()] for t in open(f"{D}/input data/net3_transcription_factors.tsv") if t.strip() in pos})
    L = "/home/claude/dream5/net3/lists"
    mats = {f[4:-4]: load_edge_list(f"{L}/{f}", genes).astype(np.float32) for f in sorted(os.listdir(L))}
    tf = np.zeros(len(genes), bool); tf[tfs] = True
    I, J = np.nonzero(tf[:, None] & ~np.eye(len(genes), dtype=bool))   # TF -> any gene
    gsd = pd.read_csv(f"{D}/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv", sep="\t", header=None)
    gsd = gsd[gsd[0].isin(pos) & gsd[1].isin(pos)]
    yield "E. coli", mats, (I, J), (gsd[0].map(pos).to_numpy(), gsd[1].map(pos).to_numpy(), gsd[2].to_numpy())


def ranks(M, I, J):
    v = np.maximum(M[I, J], M[J, I])
    return v, ((rankdata(v) - 1) / (len(v) - 1)).astype(np.float32)


def weights(X, names, rule, power=2.0):
    R_ = len(names); w = np.zeros(R_)
    fams = np.array([fam(a) for a in names])
    k = max(10, int(0.01 * X.shape[1]))
    tops = [set(np.argpartition(-X[r], k)[:k]) for r in range(R_)]
    for r in range(R_):
        others = [o for o in range(R_) if o != r and (not rule.startswith("xfam") or fams[o] != fams[r])]
        if not others:
            others = [o for o in range(R_) if o != r]
        cons = X[others].mean(0)
        if rule.endswith("spearman"):
            a = X[r] - X[r].mean(); b = rankdata(cons); b = b - b.mean()
            w[r] = max((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()), 0) ** power
        else:
            ctop = set(np.argpartition(-cons, k)[:k])
            w[r] = max(len(tops[r] & ctop) / k - k / X.shape[1], 0) ** power
    return w / w.sum() if w.sum() > 0 else np.ones(R_) / R_


rows, wtab = [], []
for label, mats, (I, J), (si, sj, Y) in datasets():
    names = list(mats)
    vals = {a: ranks(mats[a], I, J) for a in names}
    cover = {a: float((vals[a][0] > 0).mean()) for a in names}
    lookup = None
    for drop in (False, True):
        keep = [a for a in names if not drop or cover[a] >= 0.10]
        X = np.stack([vals[a][1] for a in keep])
        for rule in ("flat", "spearman", "xfam_spearman", "top", "xfam_top"):
            w = np.ones(len(keep)) / len(keep) if rule == "flat" else weights(X, keep, rule)
            fused = np.zeros(mats[names[0]].shape, np.float32)
            fused[I, J] = w @ X
            s = np.maximum(fused[si, sj], fused[sj, si])
            rows.append(dict(data=label, rule=rule, drop_sparse=drop, n_algs=len(keep), aupr=ap(Y, s), auroc=roc(Y, s)))
            wtab.append(pd.Series(dict(zip(keep, w)), name=f"{label}|{rule}|{drop}"))
    print(label, "| dropped as near-empty:", [a for a in names if cover[a] < 0.10], flush=True)

df = pd.DataFrame(rows); df.to_csv("/home/claude/dream5/weighting.csv", index=False)
pd.concat(wtab, axis=1).to_csv("/home/claude/dream5/weighting_weights.csv")
df["set"] = np.where(df.data == "E. coli", "E. coli", "DREAM4 (mean 5)")
t = df.groupby(["drop_sparse", "rule", "set"])["aupr"].mean().unstack().round(4)
print(t.to_string())
