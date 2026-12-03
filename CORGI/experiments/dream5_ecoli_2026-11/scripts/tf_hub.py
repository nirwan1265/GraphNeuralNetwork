"""
TF-context lift, label-free. On the regulator x gene table (TF rows on E. coli;
every gene on DREAM4, which has no TF list):

    z_row(i, j) = (S_ij - mean_i) / sd_i      vs. TF i's other targets
    z_col(i, j) = (S_ij - mean_j) / sd_j      vs. gene j's other regulators
    lift(i, j)  = sqrt( max(z_row,0)^2 + max(z_col,0)^2 )      (CLR form)

applied (a) to each algorithm before joining, (b) to the joined matrix, (c) both.
Joining = agreement-weighted rank-average, near-empty algorithms dropped.
"""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x"]
exec(open("/home/claude/dream5/tools/weighting.py").read().split("rows, wtab = [], []")[0])


def lift(S, rows_idx):
    """S: n x n scores (0 outside candidate pairs). Context over regulator rows."""
    T = S[rows_idx].astype(np.float64)                  # regulators x genes
    for k, i in enumerate(rows_idx):
        T[k, i] = np.nan                                # no self-pairs
    zr = (T - np.nanmean(T, 1, keepdims=True)) / (np.nanstd(T, 1, keepdims=True) + 1e-12)
    zc = (T - np.nanmean(T, 0, keepdims=True)) / (np.nanstd(T, 0, keepdims=True) + 1e-12)
    L = np.sqrt(np.clip(zr, 0, None) ** 2 + np.clip(zc, 0, None) ** 2)
    out = np.zeros(S.shape, np.float32); out[rows_idx] = np.nan_to_num(L)
    return out


rows = []
for label, mats, (I, J), (si, sj, Y) in datasets():
    names = list(mats); n = mats[names[0]].shape[0]
    reg = np.unique(I) if label == "E. coli" else np.arange(n)
    directed = label == "E. coli"
    if not directed:                                    # DREAM4: undirected, all ordered pairs
        I, J = np.nonzero(~np.eye(n, dtype=bool))
    vals = {a: ranks(mats[a], I, J) for a in names}
    keep = [a for a in names if (vals[a][0] > 0).mean() >= 0.10]
    X = np.stack([vals[a][1] for a in keep]); w = weights(X, keep, "spearman")

    def to_mat(v):
        M = np.zeros((n, n), np.float32); M[I, J] = v; return M

    def score(M):
        s = M[si, sj] if directed else np.maximum(M[si, sj], M[sj, si])
        return ap(Y, s), roc(Y, s)

    joined = to_mat(w @ X)
    def hub(M, g):
        """multiply each regulator row by (its share of the strongest links)^g"""
        top = M[reg] >= np.quantile(M[reg][M[reg] > 0], 0.99)   # strongest 1% of pairs
        h = top.sum(1).astype(np.float64) + 1.0
        out = np.zeros_like(M); out[reg] = M[reg] * (h / h.max())[:, None] ** g
        return out
    for kind, M in (("join only (current)", joined),
                    ("hub lift, strength 0.5", hub(joined, 0.5)),
                    ("hub lift, strength 1", hub(joined, 1.0))):
        a, r = score(M); rows.append(dict(data=label, method=kind, aupr=a, auroc=r))
    print(label, "done", flush=True)

df = pd.DataFrame(rows); df.to_csv("/home/claude/dream5/tf_hub.csv", index=False)
df["set"] = np.where(df.data == "E. coli", "E. coli", "DREAM4 (mean 5)")
print(df.groupby(["method", "set"], sort=False)[["aupr", "auroc"]].mean().unstack().round(4).to_string())
p = df[df.set != "E. coli"].pivot(index="data", columns="method", values="aupr")
print("\nDREAM4 per net:\n" + p.round(4).to_string())
