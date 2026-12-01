"""
Stage 1 of graph-informed adaptive ElasticNet: FIXED priors, no GNN. DREAM4, 5 networks.
Pre-registered before any run (Dec 1 2026). No gold standard is read by this script.

Models (directed: regulator i -> target j, every gene a candidate regulator, i != j)
  M0  vote over the 10 algorithms (top n pairs each, ties by mean rank)
  M1  flat rank-average of the 10 algorithms (continuous percentiles)
  M2  per-target ElasticNet, no prior                        (gamma = 0)
  M3  per-target ElasticNet, prior q = mean algorithm percentile
  M4  per-target ElasticNet, prior q = mean over 5 families of the family-mean percentile
      families: correlation {PEARSON, WGCNA}, precision {PORTIA, GLASSO},
                regression {ELASTICNET, PLSNET, TIGRESS_LITE}, trees {GENIE3_RF, GENIE3_ET},
                anova {ANOVA}
  Penalty weight w_ij = exp(-gamma q_ij), normalised to mean 1 over each target's candidates.
  Weighted L1 via column scaling (X_i / w_ij, then beta = beta' / w_ij); the L2 part is
  then weighted by w^2 (adaptive-ElasticNet approximation).

Splits: 5 outer folds of whole time courses (10 courses of 21 samples; seed 0); inside the
outer-training part, 1 in 5 courses is inner validation (seed 1). Algorithms are re-run on
inner-training samples (priors for tuning) and on all outer-training samples (priors for
the final fit). z-scoring uses training-sample statistics only.

Tuning (inner validation, mean per-gene R^2 vs the training mean): alpha {0.05, 0.1, 0.2,
0.4, 0.8} x l1_ratio {0.5, 0.8, 0.95}; gamma {0, 0.5, 1, 2} for M3/M4. Each gamma gets its
own best (alpha, l1_ratio) - kept for the AUPR-vs-gamma diagnostic. The model's selected
gamma is the one with the best inner-validation R^2.

Edge scores per model and setting, averaged over the 5 outer folds:
  pi     stability: share of 20 refits on random halves of the outer-training time courses
         with beta != 0           <- PRIMARY (ties broken by mean |beta|)
  abs    |beta| from the fit on all outer-training samples
  delta  held-out coefficient-ablation importance on the outer-test samples
  S      pi x ranknorm(max(0, delta))
Baselines also as matched-fold versions (computed on outer-training algorithm outputs,
averaged over folds) and full-data versions (all 210 samples).
"""
import os, sys, json, time, itertools, hashlib, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN/experiments/expr_objective_pilot_2026-12/scripts")
from pilot_lib import grouped_split, standardise, run_algorithms, UNDIRECTED, DATA
from scipy.stats import rankdata
from sklearn.linear_model import ElasticNet
from multigcn.data.loaders import load_edge_list

ALGS = ["PEARSON", "WGCNA", "ELASTICNET", "PORTIA", "ANOVA", "TIGRESS_LITE",
        "GENIE3_RF", "GENIE3_ET", "PLSNET", "GLASSO"]
FAM = {"correlation": ["PEARSON", "WGCNA"], "precision": ["PORTIA", "GLASSO"],
       "regression": ["ELASTICNET", "PLSNET", "TIGRESS_LITE"], "trees": ["GENIE3_RF", "GENIE3_ET"],
       "anova": ["ANOVA"]}
ALPHAS, L1S, GAMMAS = [0.05, 0.1, 0.2, 0.4, 0.8], [0.5, 0.8, 0.95], [0.0, 0.5, 1.0, 2.0]
N_STAB = 20
BIG = "/home/claude/dream5/stage1"
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."


def pct(v):
    return ((rankdata(v) - 1) / (len(v) - 1)).astype(np.float32)


def alg_percentiles(list_dir, genes):
    """{alg: n x n directed percentile matrix over off-diagonal pairs (diag 0)}"""
    n = len(genes); off = ~np.eye(n, dtype=bool); out = {}
    for a in ALGS:
        M = load_edge_list(f"{list_dir}/GRN_{a}.csv", genes)
        if a in UNDIRECTED:
            M = np.maximum(M, M.T)
        P = np.zeros((n, n), np.float32); P[off] = pct(M[off]); out[a] = P
    return out


def priors(P):
    q3 = np.mean([P[a] for a in ALGS], 0)
    q4 = np.mean([np.mean([P[a] for a in fam], 0) for fam in FAM.values()], 0)
    return {"M3": q3, "M4": q4}


def vote(P):
    n = next(iter(P.values())).shape[0]; off = ~np.eye(n, dtype=bool)
    V = np.zeros((n, n), np.float32)
    for a in ALGS:
        v = P[a][off]; top = np.lexsort((np.arange(len(v)), -v))[:n]
        f = np.zeros(len(v), np.float32); f[top] = 1; V[off] += f
    return V + 1e-3 * np.mean([P[a] for a in ALGS], 0)


def fit_targets(Xz, idx, q, gamma, alpha, l1):
    """beta (n x n, regulator x target) and intercepts, per-target weighted ElasticNet."""
    n = Xz.shape[0]; B = np.zeros((n, n)); b = np.zeros(n)
    X = Xz[:, idx].T                                         # samples x genes
    for j in range(n):
        cand = np.flatnonzero(np.arange(n) != j)
        w = np.exp(-gamma * q[cand, j]) if gamma > 0 else np.ones(len(cand))
        w = w / w.mean()
        m = ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=5000, tol=1e-4).fit(X[:, cand] / w, X[:, j])
        B[cand, j] = m.coef_ / w; b[j] = m.intercept_
    return B, b


def r2(Xz, idx, B, b):
    Y = Xz[:, idx]; P = B.T @ Y + b[:, None]
    return float(np.mean(1 - ((Y - P) ** 2).sum(1) / ((Y ** 2).sum(1) + 1e-12)))


def delta(Xz, idx, B, b):
    Y = Xz[:, idx]; Rz = Y - (B.T @ Y + b[:, None]); S = len(idx)
    return 2 * B * (Y @ Rz.T / S) + B ** 2 * (Y ** 2).mean(1, keepdims=True)


def run_network(net):
    X = pd.read_csv(f"{DATA}/Database.DREAM4/EXP/dream4_100_0{net}_exp.csv", index_col=0)
    groups = np.array([int(c.split(".")[1]) for c in X.columns])
    genes = list(X.index); n = len(genes); Xv = X.to_numpy().astype(np.float64)
    settings = [("M2", 0.0)] + [(m, g) for m in ("M3", "M4") for g in GAMMAS if g > 0]
    acc = {}; log = dict(network=net, folds=[])
    for fold in range(5):
        otr, ote = grouped_split(groups, 5, fold, seed=0)
        it_rel, iv_rel = grouped_split(groups[otr], 5, 0, seed=1)
        itr, iva = otr[it_rel], otr[iv_rel]
        assert not set(groups[ote]) & set(groups[otr]) and not set(groups[iva]) & set(groups[itr])
        d = f"{BIG}/net{net}/fold{fold}"
        t0 = time.time()
        run_algorithms(X.iloc[:, itr], ALGS, f"{d}/inner")
        run_algorithms(X.iloc[:, otr], ALGS, f"{d}/outer")
        t_inf = time.time() - t0
        for ph, idx in (("inner", itr), ("outer", otr)):
            used = list(pd.read_csv(f"{d}/{ph}/expr.csv", index_col=0, nrows=1).columns)
            assert used == list(X.columns[idx]), "algorithm input is not exactly the training samples"
        # ---- tuning on inner validation (inner-training priors) ----
        Pi = alg_percentiles(f"{d}/inner/lists", genes); Qi = priors(Pi)
        Xzi = standardise(Xv, itr)
        best = {}
        for (m, g) in settings:
            q = Qi.get(m, Qi["M3"])
            res = [(r2(Xzi, iva, *fit_targets(Xzi, itr, q, g, a, l)), a, l) for a in ALPHAS for l in L1S]
            best[(m, g)] = max(res)
        # ---- outer fit, held-out importance, stability ----
        Po = alg_percentiles(f"{d}/outer/lists", genes); Qo = priors(Po)
        Xzo = standardise(Xv, otr)
        rng = np.random.default_rng(100 * net + fold)
        tr_groups = np.unique(groups[otr])
        halves = [np.flatnonzero(np.isin(groups, rng.choice(tr_groups, len(tr_groups) // 2, replace=False)))
                  for _ in range(N_STAB)]
        frow = dict(fold=fold, inference_seconds=round(t_inf, 1), tuning={})
        for (m, g) in settings:
            q = Qo.get(m, Qo["M3"]); r, a, l = best[(m, g)]
            B, b = fit_targets(Xzo, otr, q, g, a, l)
            D = delta(Xzo, ote, B, b)
            pi = np.mean([fit_targets(Xzo, h, q, g, a, l)[0] != 0 for h in halves], 0)
            key = f"{m}_g{g}"
            for nm, v in (("abs", np.abs(B)), ("delta", D), ("pi", pi)):
                acc.setdefault(f"{key}|{nm}", []).append(v)
            frow["tuning"][key] = dict(inner_val_r2=r, alpha=a, l1_ratio=l,
                                       outer_test_r2=r2(Xzo, ote, B, b), nonzero=float((B != 0).mean()))
        acc.setdefault("M0_matched", []).append(vote(Po))
        acc.setdefault("M1_matched", []).append(np.mean([Po[x] for x in ALGS], 0))
        log["folds"].append(frow)
        print(f"net{net} fold{fold}: inference {t_inf/60:.1f} min | "
              + " ".join(f"{k}:R2 {v['inner_val_r2']:.3f}" for k, v in frow["tuning"].items()), flush=True)
    # ---- aggregate (mean over folds) and pick each model's gamma by mean inner-val R^2 ----
    out = {k: np.mean(v, 0).astype(np.float32) for k, v in acc.items()}
    for m in ("M3", "M4"):
        gr = {g: np.mean([f["tuning"][f"{m}_g{g}"]["inner_val_r2"] for f in log["folds"]]) for g in GAMMAS if g > 0}
        gr[0.0] = np.mean([f["tuning"]["M2_g0.0"]["inner_val_r2"] for f in log["folds"]])
        log[f"{m}_inner_r2_by_gamma"] = gr
        log[f"{m}_selected_gamma"] = max(gr, key=gr.get)
    full = f"/home/claude/dream5/lowsample/n210_r0_net{net}/lists"            # all 210 samples
    Pf = alg_percentiles(full, genes)
    out["M0_full"] = vote(Pf); out["M1_full"] = np.mean([Pf[x] for x in ALGS], 0)
    for a in ALGS:
        out[f"single_{a}_full"] = Pf[a]
    for k in [k for k in out if k.endswith("|pi")]:
        base = k[:-3]
        out[f"{base}|primary"] = out[k] + 1e-3 * pct(out[f"{base}|abs"].ravel()).reshape(n, n)
        out[f"{base}|S"] = out[k] * pct(np.maximum(0, out[f"{base}|delta"]).ravel()).reshape(n, n)
    np.savez(f"{BIG}/net{net}_frozen.npz", **{k.replace("|", "__"): v for k, v in out.items()})
    log["sha256"] = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in out.items()}
    json.dump(log, open(f"{EXP}/results/net{net}_log.json", "w"), indent=1, default=float)
    print(f"net{net} FROZEN, selected gamma M3 {log['M3_selected_gamma']} M4 {log['M4_selected_gamma']}", flush=True)


if __name__ == "__main__":
    os.makedirs(f"{EXP}/results", exist_ok=True); os.makedirs(BIG, exist_ok=True)
    # reuse the pilot's net-1 fold-0 inference (same samples, same seeds)
    src = "/home/claude/dream5/pilot/dream4_net1"
    for ph in ("inner", "outer"):
        dst = f"{BIG}/net1/fold0/{ph}"
        if not os.path.exists(f"{dst}/lists") and os.path.exists(f"{src}/{ph}/lists"):
            os.makedirs(dst, exist_ok=True); os.system(f"cp -r {src}/{ph}/lists {src}/{ph}/expr.csv {dst}/")
    nets = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1,2,3,4,5").split(",")]
    for net in nets:
        if not os.path.exists(f"{BIG}/net{net}_frozen.npz"):
            run_network(net)
    print("ALL FROZEN", flush=True)
