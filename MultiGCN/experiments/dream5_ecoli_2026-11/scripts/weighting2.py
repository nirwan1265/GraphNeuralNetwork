"""
Three new label-free weighting rules vs the current one, on DREAM4 nets 1-5
(23 algorithms, undirected) and DREAM5 E. coli (19 algorithms, TF -> gene).
Joining = weighted rank-average; near-empty algorithms dropped first.

  agree        current: Spearman vs leave-one-out consensus, ^2
  fam_agree    1. consensus counts each family once (mean of family means)
  predictive   2. each algorithm's top-3 regulators per gene must predict that
               gene's expression (5-fold CV ridge R^2, minus random regulators)
  sml          4. spectral meta-learner (Parisi et al. 2014): leading
               eigenvector of the rank covariance, diagonal refit as rank-1
  sml_fam      4b. same, on one averaged representative per family, each
               family's weight shared among its members
"""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x"]
exec(open("/home/claude/dream5/tools/weighting.py").read().split("rows, wtab = [], []")[0])
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score, KFold

R_ = "/home/claude/graphneuralnetwork/data"


def expression(label, genes):
    if label == "E. coli":
        p = f"{R_}/e_coli/DREAM5_network_inference_challenge/Network3/input data/net3_exp_for_geneci.csv"
    else:
        p = f"{R_}/Database.DREAM4/EXP/dream4_100_0{label[-1]}_exp.csv"
    df = pd.read_csv(p, index_col=0)
    return df.loc[genes].to_numpy(dtype=float).T          # samples x genes


def norm(w):
    w = np.clip(np.nan_to_num(w), 0, None)
    return w / w.sum() if w.sum() > 0 else np.ones(len(w)) / len(w)


def spearman_to(X, r, cons):
    a = X[r] - X[r].mean(); b = rankdata(cons); b = b - b.mean()
    return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())


def w_agree(X, names):
    tot = X.sum(0)
    return norm([max(spearman_to(X, r, (tot - X[r]) / (len(names) - 1)), 0) ** 2
                 for r in range(len(names))])


def w_fam_agree(X, names):
    fams = np.array([fam(a) for a in names]); out = []
    for r in range(len(names)):
        means = []
        for f in np.unique(fams):
            idx = [o for o in np.flatnonzero(fams == f) if o != r]
            if idx:
                means.append(X[idx].mean(0))
        out.append(max(spearman_to(X, r, np.mean(means, 0)), 0) ** 2)
    return norm(out)


def w_predictive(mats_keep, names, E, regs, n_targets=300, k=3, seed=0):
    rng = np.random.default_rng(seed)
    n = E.shape[1]
    Z = (E - E.mean(0)) / (E.std(0) + 1e-12)
    targets = rng.choice(n, size=min(n_targets, n), replace=False)
    cv = KFold(5, shuffle=True, random_state=0)

    def r2(j, cols):
        return cross_val_score(Ridge(1.0), Z[:, cols], Z[:, j], cv=cv, scoring="r2").mean()

    base = []
    for j in targets:                                    # random regulators, same targets
        pool = [g for g in regs if g != j]
        base.append(r2(j, rng.choice(pool, k, replace=False)))
    base = np.mean(base)
    scores = []
    for a in names:
        M = mats_keep[a]; s = []
        for j in targets:
            col = np.maximum(M[regs, j], M[j, regs]); col = np.where(regs == j, -np.inf, col)
            s.append(r2(j, regs[np.argsort(col)[::-1][:k]]))
        scores.append(np.mean(s) - base)
    return norm(np.clip(scores, 0, None) ** 2), dict(zip(names, np.round(scores, 3)))


def sml_vector(X):
    Q = np.cov(X)
    D = np.diag(Q).copy()
    for _ in range(50):                                  # refit diagonal as rank-1
        Qd = Q.copy(); np.fill_diagonal(Qd, D)
        val, vec = np.linalg.eigh(Qd)
        v = vec[:, -1] * np.sqrt(max(val[-1], 0))
        D = v ** 2
    return v if v.sum() >= 0 else -v


def w_sml(X, names):
    return norm(sml_vector(X))


def w_sml_fam(X, names):
    fams = np.array([fam(a) for a in names]); uf = list(np.unique(fams))
    F = np.stack([X[fams == f].mean(0) for f in uf])
    v = np.clip(sml_vector(F), 0, None)
    w = np.array([v[uf.index(f)] / (fams == f).sum() for f in fams])
    return norm(w)


rows, shows = [], {}
for label, mats, (I, J), (si, sj, Y) in datasets():
    names = list(mats); n = mats[names[0]].shape[0]
    vals = {a: ranks(mats[a], I, J) for a in names}
    keep = [a for a in names if (vals[a][0] > 0).mean() >= 0.10]
    X = np.stack([vals[a][1] for a in keep])
    genes_order = None
    if label == "E. coli":
        D = f"{R_}/e_coli/DREAM5_network_inference_challenge/Network3"
        genes_order = list(pd.read_csv(f"{D}/input data/net3_exp_for_geneci.csv", index_col=0, usecols=[0]).index)
        regs = np.unique(I)
    else:
        g = pd.read_csv(f"{R_}/Database.DREAM4/GS/dream4_100_0{label[-1]}_gs.csv", index_col=0)
        genes_order = list(g.index); regs = np.arange(n)
    E = expression(label, genes_order)
    W = {"agree": w_agree(X, keep), "fam_agree": w_fam_agree(X, keep),
         "sml": w_sml(X, keep), "sml_fam": w_sml_fam(X, keep)}
    W["predictive"], raw = w_predictive({a: mats[a] for a in keep}, keep, E, regs)
    W["flat"] = np.ones(len(keep)) / len(keep)
    for rule, w in W.items():
        f = np.zeros((n, n), np.float32); f[I, J] = w @ X
        s = np.maximum(f[si, sj], f[sj, si])
        rows.append(dict(data=label, rule=rule, aupr=ap(Y, s), auroc=roc(Y, s)))
    if label == "E. coli":
        shows = pd.DataFrame({r: dict(zip(keep, np.round(w, 3))) for r, w in W.items()})
        shows["pred_R2_gain"] = pd.Series(raw)
    print(label, "done", flush=True)

df = pd.DataFrame(rows); df.to_csv("/home/claude/dream5/weighting2.csv", index=False)
df["set"] = np.where(df.data == "E. coli", "E. coli", "DREAM4 (mean 5)")
print(df.groupby(["rule", "set"])[["aupr", "auroc"]].mean().unstack().round(4).to_string())
p = df[df.set != "E. coli"].pivot(index="data", columns="rule", values="aupr")
print("\nDREAM4 nets where rule beats agree:", {r: int((p[r] > p["agree"]).sum()) for r in p if r != "agree"})
print("\nE. coli weights:\n" + shows.to_string())
