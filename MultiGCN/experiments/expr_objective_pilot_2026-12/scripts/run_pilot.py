"""
One-outer-fold pilot, all four arms, nested. No gold standard is read.

    python run_pilot.py dream4_net1 [--null]
    python run_pilot.py ecoli --algs PEARSON,WGCNA,... [--null]
"""
import os, sys, json, time, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_lib import *

ap = argparse.ArgumentParser()
ap.add_argument("dataset"); ap.add_argument("--null", action="store_true")
ap.add_argument("--algs", default="PEARSON,WGCNA,ELASTICNET,PORTIA,ANOVA,TIGRESS_LITE,GENIE3_RF,GENIE3_ET,PLSNET,GLASSO")
ap.add_argument("--seeds", default="0"); ap.add_argument("--epochs", type=int, default=300)
args = ap.parse_args()
ALGS = args.algs.split(","); SEEDS = [int(s) for s in args.seeds.split(",")]
GRID = {"A1": [0.01, 0.03, 0.1, 0.3, 1.0], "A2": [0.01, 0.1, 1.0, 10.0, 100.0], "A2b": [0.01, 0.1, 1.0, 10.0, 100.0], "A3": [0.01, 0.1, 1.0, 10.0, 100.0]}
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."
tag = args.dataset + ("_null" if args.null else "")
BIG = f"/home/claude/dream5/pilot/{tag}"; os.makedirs(BIG, exist_ok=True)
RES = f"{EXP}/results/pilot_{tag}.json"; os.makedirs(f"{EXP}/results", exist_ok=True)

X, groups, tf, tf_file = load_dataset(args.dataset)
null_info = None
if args.null:
    X, keep = null_permute(X, groups, seed=2026)
    groups = groups[keep]; null_info = dict(samples_kept=int(len(keep)))
genes = list(X.index); n = len(genes)
tf = np.arange(n) if tf is None else tf
T = len(tf)
src_t, dst_g = np.nonzero(tf[:, None] != np.arange(n)[None, :])       # TF position -> gene, no self
src_g = tf[src_t]

outer_train, outer_test = grouped_split(groups, 5, 0, seed=0)
it_rel, iv_rel = grouped_split(groups[outer_train], 5, 0, seed=1)
inner_train, inner_val = outer_train[it_rel], outer_train[iv_rel]
# leakage assertions: disjoint sample sets, whole groups on one side
assert not set(inner_train) & set(inner_val) and not set(outer_train) & set(outer_test)
assert set(inner_train) | set(inner_val) == set(outer_train)
assert not set(groups[outer_test]) & set(groups[outer_train])
assert not set(groups[inner_val]) & set(groups[inner_train])

res = dict(dataset=args.dataset, null=null_info, algorithms=ALGS, seeds=SEEDS, epochs=args.epochs,
           grid=GRID, n_genes=n, n_tfs=int(T), n_pairs=int(len(src_t)),
           samples=dict(inner_train=len(inner_train), inner_val=len(inner_val),
                        outer_train=len(outer_train), outer_test=len(outer_test)),
           groups=dict(inner_train=len(set(groups[inner_train])), inner_val=len(set(groups[inner_val])),
                       outer_test=len(set(groups[outer_test]))),
           inference_seconds={}, tuning=[], chosen={}, outer=[], frozen_sha256={})
prev = json.load(open(RES.replace("_null", ""))) if args.null else None


def phase_inputs(phase, train_idx):
    d = f"{BIG}/{phase}"
    secs = run_algorithms(X.iloc[:, train_idx], ALGS, d, tf_file)
    res["inference_seconds"][phase] = {**res["inference_seconds"].get(phase, {}), **secs}
    used = list(pd.read_csv(f"{d}/expr.csv", index_col=0, nrows=1).columns)
    assert used == list(X.columns[train_idx]), "algorithm input is not exactly the training samples"
    F, raw = edge_features(f"{d}/lists", genes, ALGS, src_g, dst_g)
    Xz = standardise(X.to_numpy().astype(np.float64), train_idx)
    graph = build_graph(raw, ALGS, src_g, dst_g, n, k=n)
    return F, Xz, graph


def coef_stats(C):
    v = np.abs(C[src_t, dst_g])
    return dict(share_above_1e3=float((v > 1e-3).mean()), mean_abs=float(v.mean()), max_abs=float(v.max()))


ARMS = ["A1", "A2", "A2b", "A3"]
if not args.null:
    print("inner phase: inference on inner-training samples", flush=True)
    F, Xz, graph = phase_inputs("inner", inner_train)
    for arm in ARMS:
        best = None
        for lam in GRID[arm]:
            t0 = time.time()
            C, b, info = fit_arm(arm, Xz, inner_train, tf, F, src_t, dst_g, lam, graph, epochs=args.epochs, seed=0)
            r2 = float(np.mean(r2_vs_train_mean(Xz, inner_val, tf, C, b)))
            row = dict(arm=arm, lam=lam, inner_val_r2=r2, seconds=round(time.time() - t0, 1),
                       peak_mb=round(peak_mb()), **coef_stats(C), history=info.get("history"))
            res["tuning"].append(row)
            print(f"  {arm:<4} lam {lam:<5} inner-val R2 {r2:.4f}  {row['seconds']} s  "
                  f"|a|>1e-3 {row['share_above_1e3']:.3f} max|a| {row['max_abs']:.3f} peak {row['peak_mb']} MB", flush=True)
            if best is None or r2 > best[1]:
                best = (lam, r2)
        res["chosen"][arm] = best[0]
    del F, Xz, graph
else:
    res["chosen"] = prev["chosen"]

print("outer phase: inference on all outer-training samples", flush=True)
F, Xz, graph = phase_inputs("outer", outer_train)
for arm in ARMS:
    for s in SEEDS:
        t0 = time.time()
        C, b, info = fit_arm(arm, Xz, outer_train, tf, F, src_t, dst_g, res["chosen"][arm], graph,
                             epochs=args.epochs, seed=s)
        r2 = r2_vs_train_mean(Xz, outer_test, tf, C, b)
        D = ablation_importance(Xz, outer_test, tf, C, b)
        np.save(f"{BIG}/{arm}_seed{s}_delta.npy", D[src_t, dst_g].astype(np.float32))
        np.save(f"{BIG}/{arm}_seed{s}_absC.npy", np.abs(C[src_t, dst_g]).astype(np.float32))
        res["frozen_sha256"][f"{arm}_seed{s}_delta"] = sha(D[src_t, dst_g].astype(np.float32))
        row = dict(arm=arm, seed=s, lam=res["chosen"][arm], outer_test_r2_mean=float(r2.mean()),
                   outer_test_r2_median=float(np.median(r2)), share_genes_r2_pos=float((r2 > 0).mean()),
                   seconds=round(time.time() - t0, 1), peak_mb=round(peak_mb()), **coef_stats(C))
        res["outer"].append(row)
        print(f"  {arm:<4} seed {s} outer-test R2 mean {row['outer_test_r2_mean']:.4f} "
              f"median {row['outer_test_r2_median']:.4f}  {row['seconds']} s peak {row['peak_mb']} MB", flush=True)
np.save(f"{BIG}/pairs.npy", np.vstack([src_g, dst_g]).astype(np.int32))
json.dump(res, open(RES, "w"), indent=1)
print("DONE", RES, flush=True)
