"""
Vote over individual-GCN matrices. E. coli: the 16 per-algorithm GCN outputs
from separate_gcn.py (directed, TF -> gene). DREAM4: the per-algorithm GCN
outputs saved earlier (one GCN per algorithm, 23 algorithms, 3 seeds).
Each matrix -> ranks -> its top (c x genes) pairs get a vote; flat votes, ties
broken by mean rank. Compared: raw matrices, GCN matrices, raw + GCN together.
"""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x"]
exec(open("/home/claude/dream5/tools/weighting.py").read().split("rows, wtab = [], []")[0])
OLD = "/tmp/claude-0/-home-claude/c1e6368b-cbc9-585a-b7e9-153c31ab21cd/scratchpad/native/blend"


def vote(X, n, c):
    kk = int(round(c * n)); t = 1 - kk / X.shape[1]
    return (X >= t).mean(0) + 1e-3 * X.mean(0)


rows = []
for label, mats, (I, J), (si, sj, Y) in datasets():
    names = list(mats); n = mats[names[0]].shape[0]
    vals = {a: ranks(mats[a], I, J) for a in names}
    keep = [a for a in names if (vals[a][0] > 0).mean() >= 0.10]
    if label == "E. coli":
        gcn = {a: np.load(f"/home/claude/dream5/separate/{a}.npy") for a in keep}
    else:
        net = label[-1]
        seeds = [dict(np.load(f"{OLD}/peralg_net{net}_s{s}.npz")) for s in (0, 1, 2)]
        keep = [a for a in keep if a in seeds[0]]
        gcn = {a: np.mean([s[a] for s in seeds], 0) for a in keep}
    Xr = np.stack([vals[a][1] for a in keep])
    Xg = np.stack([ranks(gcn[a], I, J)[1] for a in keep])

    def ev(v, name):
        f = np.zeros((n, n), np.float32); f[I, J] = v
        s = np.maximum(f[si, sj], f[sj, si])
        rows.append(dict(data=label, method=name, aupr=ap(Y, s), auroc=roc(Y, s)))

    ev(Xr.mean(0), f"average, {len(keep)} raw matrices")
    ev(Xg.mean(0), f"average, {len(keep)} GCN matrices")
    for c in (0.5, 1, 2):
        ev(vote(Xr, n, c), f"vote top {c:g} x genes, raw")
        ev(vote(Xg, n, c), f"vote top {c:g} x genes, GCN")
        ev(vote(np.vstack([Xr, Xg]), n, c), f"vote top {c:g} x genes, raw + GCN")
    print(label, len(keep), "algorithms", flush=True)

df = pd.DataFrame(rows)
df["method"] = df.method.str.replace(r", \d+ ", ", ", regex=True)
df["set"] = np.where(df.data == "E. coli", "E. coli", "DREAM4 (mean 5)")
df.to_csv("/home/claude/dream5/vote_gcn.csv", index=False)
print(df.groupby(["method", "set"], sort=False)[["aupr", "auroc"]].mean().unstack().round(4).to_string())
