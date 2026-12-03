"""Unsupervised quality weighting: weight each algorithm by how well it agrees
with the consensus of the OTHER algorithms (leave-one-out Spearman), per net.
No gold standard used. w = max(rho, 0)^p ; p=0 is flat."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
import group_eval as G          # reuses loaded nets + helpers (prints its own table first)
rows = []
for net in G.NETS:
    d = G.nets[net]; A = G.ALGS
    X = np.array([d["inp"][a] for a in A])
    rho = np.array([spearmanr(X[i], np.delete(X, i, 0).mean(0)).statistic for i in range(len(A))])
    for p in (0, 1, 2, 4, 8):
        w = np.clip(rho, 0, None) ** p; w /= w.sum()
        g = sum(wi * d["gcn"][a] for wi, a in zip(w, A))
        r = sum(wi * d["inp"][a] for wi, a in zip(w, A))
        for kind, s in (("gcn", g), ("no_gcn", r), ("blend50", 0.5*G.r01(g) + 0.5*G.r01(r))):
            rows.append(dict(p=p, kind=kind, net=net, aupr=average_precision_score(d["t"], s),
                             auroc=roc_auc_score(d["t"], s)))
    if net == 1:
        print("\nnet1 leave-one-out agreement:", ", ".join(f"{a} {x:.2f}" for a, x in sorted(zip(A, rho), key=lambda t: -t[1])))
df = pd.DataFrame(rows)
print("\nconsensus weighting, mean over 5 nets (p=0 = flat)")
print(df.groupby(["p", "kind"])[["aupr", "auroc"]].mean().unstack().round(4).to_string())
pv = df[df.kind == "gcn"].pivot(index="net", columns="p", values="aupr")
print("\nGCN AUPR per net\n" + pv.round(4).to_string())
