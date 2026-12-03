"""Score tuning runs. python tune_eval.py <nets e.g. 1,2,3> <dir>...  (dir 'separate' = 23 separate GCNs)
pipeline = agreement-weighted (p=2) model fusion blended 50/50 with agreement-weighted rank-average."""
import sys, glob, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc
def tri(M): iu = np.triu_indices(M.shape[0], 1); return np.maximum(M, M.T)[iu]
def r01(v): return (rankdata(v) - 1) / (len(v) - 1)
def mm(v): return (v - v.min()) / (v.max() - v.min() + 1e-12)
NETS = [int(x) for x in sys.argv[1].split(",")]; rows = []
cache = {}
for n in NETS:
    raw = dict(np.load(f"blend/raw_net{n}.npz")); A = sorted(raw)
    X = np.column_stack([r01(tri(raw[a])) for a in A])
    rho = np.array([spearmanr(X[:, i], np.delete(X, i, 1).mean(1)).statistic for i in range(len(A))])
    w = np.clip(rho, 0, None) ** 2; w /= w.sum()
    cache[n] = (A, tri(np.load(f"blend/gs_net{n}.npy")), w, r01(X @ w), r01(X.mean(1)))
for D in sys.argv[2:]:
    for n in NETS:
        A, t, w, ra_w, ra_f = cache[n]
        files = [f"blend/peralg_net{n}_s{s}.npz" for s in (0, 1, 2)] if D == "separate" else sorted(glob.glob(f"{D}/net{n}_s*.npz"))
        if not files: continue
        S = [dict(np.load(f)) for f in files]
        M = np.column_stack([mm(tri(np.mean([s[a] for s in S], 0))) for a in A])
        g_w, g_f = r01(M @ w), r01(M.mean(1))
        rows.append(dict(config=D.split("/")[-1], net=n, model_flat=ap(t, g_f), pipeline=ap(t, 0.5 * g_w + 0.5 * ra_w),
                         pipeline_auroc=roc(t, 0.5 * g_w + 0.5 * ra_w)))
df = pd.DataFrame(rows)
out = df.groupby("config")[["model_flat", "pipeline", "pipeline_auroc"]].mean().sort_values("pipeline", ascending=False).round(4)
print(out.to_string())
