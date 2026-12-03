import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
sys.argv = ["x"]; exec(open("/home/claude/dream5/tools/weighting.py").read().split("rows, wtab = [], []")[0])
DIRECT = {"tree_ensemble", "regression", "precision_matrix", "partial_correlation"}
rows = []
for label, mats, (I, J), (si, sj, Y) in datasets():
    names = list(mats); vals = {a: ranks(mats[a], I, J) for a in names}
    cover = {a: float((vals[a][0] > 0).mean()) for a in names}
    for subset, keep in (("all (near-empty dropped)", [a for a in names if cover[a] >= 0.1]),
                         ("direct-dependence only", [a for a in names if cover[a] >= 0.1 and fam(a) in DIRECT])):
        X = np.stack([vals[a][1] for a in keep])
        for rule in ("flat", "spearman"):
            w = np.ones(len(keep)) / len(keep) if rule == "flat" else weights(X, keep, rule)
            f = np.zeros(mats[names[0]].shape, np.float32); f[I, J] = w @ X
            s = np.maximum(f[si, sj], f[sj, si])
            rows.append(dict(data="E. coli" if label == "E. coli" else "DREAM4 (mean 5)", subset=subset, rule=rule, n=len(keep), aupr=ap(Y, s)))
    if label == "E. coli": print("direct-dependence set:", [a for a in names if cover[a] >= 0.1 and fam(a) in DIRECT])
df = pd.DataFrame(rows)
print(df.groupby(["subset", "rule", "data"]).aupr.mean().unstack().round(4).to_string())
