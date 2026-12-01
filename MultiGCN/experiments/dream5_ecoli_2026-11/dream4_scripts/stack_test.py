"""Supervised stacking, leave-one-network-out on DREAM4: train on 4 nets' gold
standards, score the 5th. Features per gene pair = 23 input rank-scores, or
+ 23 GCN reconstructions. Shows whether GCN outputs carry signal the inputs lack."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc
D = "blend"
def tri(M): iu = np.triu_indices(M.shape[0], 1); return np.maximum(M, M.T)[iu]
def r01(v): return (rankdata(v) - 1) / (len(v) - 1)
X_in, X_g, Y = {}, {}, {}
for n in range(1, 6):
    raw = dict(np.load(f"{D}/raw_net{n}.npz")); A = sorted(raw)
    seeds = [dict(np.load(f"{D}/peralg_net{n}_s{s}.npz")) for s in (0, 1, 2)]
    X_in[n] = np.column_stack([r01(tri(raw[a])) for a in A])
    X_g[n] = np.column_stack([r01(tri(np.mean([s[a] for s in seeds], 0))) for a in A])
    Y[n] = tri(np.load(f"{D}/gs_net{n}.npy"))
feats = {"inputs": X_in, "GCN only": X_g, "inputs + GCN": {n: np.hstack([X_in[n], X_g[n]]) for n in X_in}}
models = {"logistic": lambda: LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"),
          "boosted trees": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)}
rows = []
for fname, X in feats.items():
    for mname, mk in models.items():
        for held in range(1, 6):
            tr = [n for n in X if n != held]
            m = mk().fit(np.vstack([X[n] for n in tr]), np.concatenate([Y[n] for n in tr]))
            p = m.predict_proba(X[held])[:, 1]
            rows.append(dict(features=fname, model=mname, net=held, aupr=ap(Y[held], p), auroc=roc(Y[held], p)))
df = pd.DataFrame(rows)
print(df.groupby(["model", "features"], sort=False)[["aupr", "auroc"]].mean().round(4).to_string())
print("\nper-net AUPR\n" + df.pivot_table(index="net", columns=["model", "features"], values="aupr").round(4).to_string())
