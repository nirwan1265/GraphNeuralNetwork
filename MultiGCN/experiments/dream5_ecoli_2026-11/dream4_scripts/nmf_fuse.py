"""
NMF as the FUSION step: 24 adjacency matrices -> 1.

Each algorithm's matrix becomes one column of a (gene pairs x 24) table.
  mean      : flat average of the columns
  agree     : agreement-weighted average (current package default)
  nmf1      : rank-1 NMF, table ~ w h^T -> consensus = w (one score per pair),
              h = learned weight per algorithm
  nmf2/nmf3 : rank-k NMF, consensus = mean over algorithms of the denoised
              table W H
Applied to (a) the joint GCN's 24 rebuilt graphs, (b) the 24 raw algorithm
outputs (rank-normalised). Each consensus is scored alone and 50/50
rank-blended with the agreement-weighted rank-average (package step 4).
"""
import sys, os, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from sklearn.decomposition import NMF
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc
from multigcn import MultiGCN
from multigcn.fusion.combine import _pair_ranks, _from_pairs, blend_with_inputs, minmax
S = "/tmp/claude-0/-home-claude/c1e6368b-cbc9-585a-b7e9-153c31ab21cd/scratchpad"; R = "/home/claude/graphneuralnetwork/data"
iu = np.triu_indices(100, 1)


def fusions(T, w):
    """T: pairs x algorithms, non-negative. Returns {name: consensus vector}."""
    out = {"mean": T.mean(1), "agree": T @ w}
    for k in (1, 2, 3):
        m = NMF(k, init="nndsvda", max_iter=2000, tol=1e-6, random_state=0)
        W = m.fit_transform(T); H = m.components_
        out[f"nmf{k}"] = W[:, 0] if k == 1 else (W @ H).mean(1)
        if k == 1:
            h = H[0] / H[0].sum(); out["_h"] = h
    return out


rows, weights = [], []
for net in range(1, 6):
    d = f"{S}/p24/lists_net{net}"
    g = pd.read_csv(f"{R}/Database.DREAM4/GS/dream4_100_0{net}_gs.csv", index_col=0); genes = list(g.index)
    gs = (g.loc[genes, genes].values > 0).astype(int); t = np.maximum(gs, gs.T)[iu]
    names = sorted(f[4:-4] for f in os.listdir(d))
    m = MultiGCN(methods=names, verbose=False, output_dir=f"{S}/p24/tmp", input_blend=0)
    m.load(d, expression_file=f"{R}/Database.DREAM4/EXP/dream4_100_0{net}_exp.csv"); m.fit_predict()
    names = list(m.matrices); w = np.array([m.weights[a] for a in names])
    tables = {
        "GCN rebuilt graphs": np.column_stack([np.maximum(R_, R_.T)[iu] for R_ in
                                               (minmax(np.mean(m.reconstructions[a]["joint"], 0)) for a in names)]),
        "raw algorithm outputs": np.column_stack([_pair_ranks(m.matrices[a]) for a in names]),
    }
    for src, T in tables.items():
        F = fusions(T, w)
        weights.append(pd.Series(F.pop("_h"), index=names, name=f"{src} net{net}"))
        for fname, v in F.items():
            M = _from_pairs(v, 100)
            for kind, X in (("alone", M), ("+ blend", blend_with_inputs(M, m.matrices, 0.5, m.weights))):
                p = np.maximum(X, X.T)[iu]
                rows.append(dict(input=src, fusion=fname, kind=kind, net=net, aupr=ap(t, p), auroc=roc(t, p)))
    print(f"net{net} done", flush=True)
df = pd.DataFrame(rows); df.to_csv(f"{S}/p24/nmf_fuse.csv", index=False)
pd.concat(weights, axis=1).to_csv(f"{S}/p24/nmf1_weights.csv")
t = df.groupby(["input", "kind", "fusion"], sort=False)[["aupr", "auroc"]].mean().round(4)
print(t.to_string())
for src in tables:
    p = df[(df.input == src) & (df.kind == "alone")].pivot(index="net", columns="fusion", values="aupr")
    print(f"{src}: nmf1 beats agreement average on {int((p.nmf1 > p.agree).sum())}/5, beats flat mean on {int((p.nmf1 > p['mean']).sum())}/5")
W = pd.concat(weights, axis=1)
print("\nrank-1 NMF weight per algorithm (raw outputs, mean over nets) vs flat 1/24 = 0.042:")
print(W[[c for c in W if c.startswith("raw")]].mean(1).sort_values(ascending=False).round(3).to_string())
