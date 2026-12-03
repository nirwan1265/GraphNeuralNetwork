"""
Blend GCN with rank-average / Katz on DREAM4 nets 1-5.

Every matrix is symmetrised (max) and put on the same scale by ranking its
upper-triangle pairs to [0, 1]; then score = a * GCN + (1 - a) * other.
GCN = mean of the 3 seeds' fused matrices.

a is reported (i) on a grid, (ii) fixed at 0.5, and (iii) chosen by
leave-one-network-out: pick a on 4 nets, score the 5th - the honest number,
since choosing a on the same nets it is scored on would overfit.
"""
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

D = "/tmp/claude-0/-home-claude/c1e6368b-cbc9-585a-b7e9-153c31ab21cd/scratchpad/native/blend"
NETS = range(1, 6)
GRID = np.round(np.arange(0, 1.01, 0.1), 1)


def tri_rank(M):
    n = M.shape[0]; iu = np.triu_indices(n, 1)
    v = np.maximum(M, M.T)[iu]
    return (rankdata(v) - 1) / (len(v) - 1)


data = {}
for net in NETS:
    gs = np.load(f"{D}/gs_net{net}.npy"); iu = np.triu_indices(gs.shape[0], 1)
    gcn = np.mean([np.load(f"{D}/gcn_net{net}_s{s}.npy") for s in (0, 1, 2)], 0)
    data[net] = dict(t=np.maximum(gs, gs.T)[iu], gcn=tri_rank(gcn),
                     ra=tri_rank(np.load(f"{D}/rankavg_net{net}.npy")),
                     katz=tri_rank(np.load(f"{D}/katz_net{net}.npy")))


def blend(d, a, other):
    if other == "ra+katz":                       # a*GCN + (1-a)/2 * (RA + Katz)
        return a * d["gcn"] + (1 - a) / 2 * (d["ra"] + d["katz"])
    return a * d["gcn"] + (1 - a) * d[other]


rows = []
for other in ("ra", "katz", "ra+katz"):
    for a in GRID:
        for net in NETS:
            d = data[net]; p = blend(d, a, other)
            rows.append(dict(other=other, a=a, net=net,
                             aupr=average_precision_score(d["t"], p),
                             auroc=roc_auc_score(d["t"], p)))
df = pd.DataFrame(rows)
df.to_csv(f"{D}/blend_grid.csv", index=False)

grid = df.groupby(["other", "a"])[["aupr", "auroc"]].mean().round(4)
print(grid.unstack(0).to_string())

print("\nleave-one-network-out a (chosen on AUPR of the other 4 nets):")
for other in ("ra", "katz", "ra+katz"):
    sub = df[df.other == other]; out = []
    for held in NETS:
        tr = sub[sub.net != held].groupby("a").aupr.mean()
        a = tr.idxmax()
        r = sub[(sub.net == held) & (sub.a == a)].iloc[0]
        out.append((held, a, r.aupr, r.auroc))
    o = pd.DataFrame(out, columns=["net", "a", "aupr", "auroc"])
    print(f"  GCN+{other:8s} AUPR {o.aupr.mean():.4f}  AUROC {o.auroc.mean():.4f}  a per net {o.a.tolist()}")

print("\nper-net AUPR at a=0.5 vs pure GCN (a=1) and pure other (a=0):")
for other in ("ra", "katz"):
    s = df[df.other == other].pivot(index="net", columns="a", values="aupr")[[0.0, 0.5, 1.0]]
    s["0.5 beats both"] = (s[0.5] > s[0.0]) & (s[0.5] > s[1.0])
    print(f"-- {other}\n{s.round(4).to_string()}")
