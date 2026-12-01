"""
Low-sample test on DREAM4 (the plant RNA-seq case: few samples).

    python low_sample.py <n_samples> <rep>

Random subset of the 210 time-series samples (as plain expression), every
algorithm that runs in Python here re-run on it, then: each single algorithm,
vote, agreement rank-average, joint GCN pipeline (package default), joint GCN
with masked training. Results appended to low_sample.csv.
"""
import os, sys, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from multigcn import MultiGCN
from multigcn.fusion.combine import rank_average, agreement_weights, rank_vote
from multigcn.evaluation.metrics import load_gold_standard, ranking_metrics

ns, rep = int(sys.argv[1]), int(sys.argv[2])
R = "/home/claude/graphneuralnetwork/data"
OUT = "/home/claude/dream5/lowsample"; os.makedirs(OUT, exist_ok=True)
RES = "/home/claude/dream5/low_sample.csv"
METHODS = ["PEARSON", "WGCNA", "ELASTICNET", "PORTIA", "ANOVA", "TIGRESS_LITE",
           "GENIE3_RF", "GENIE3_ET", "PLSNET", "GLASSO"]
rows = []
NETS = [int(x) for x in os.environ.get('NETS', '1,2,3,4,5').split(',')]
for net in NETS:
    tag = f"n{ns}_r{rep}_net{net}"
    d = f"{OUT}/{tag}"; os.makedirs(d, exist_ok=True)
    X = pd.read_csv(f"{R}/Database.DREAM4/EXP/dream4_100_0{net}_exp.csv", index_col=0)
    rng = np.random.default_rng(1000 * rep + net)
    cols = X.columns[np.sort(rng.choice(X.shape[1], min(ns, X.shape[1]), replace=False))]
    ef = f"{d}/expr.csv"; X[cols].to_csv(ef)
    gs = f"{R}/Database.DREAM4/GS/dream4_100_0{net}_gs.csv"
    t0 = time.time()
    m = MultiGCN(methods=METHODS, verbose=False, allow_slow=True, output_dir=d)
    if not os.path.exists(f"{d}/lists/GRN_PEARSON.csv"):
        m.infer(ef, skip_failures=True)
    m.load(f"{d}/lists", expression_file=ef)
    t_inf = time.time() - t0
    mats = dict(m.matrices)
    G = load_gold_standard(gs, m.genes) if True else None

    def sc(M):
        r = ranking_metrics(M, G, undirected=True)
        return r["aupr"], r["auroc"]

    base = dict(n_samples=ns, rep=rep, net=net, n_algs=len(mats))
    for a, M in mats.items():
        rows.append(dict(base, method=f"single {a}", **dict(zip(("aupr", "auroc"), sc(M)))))
    w = agreement_weights(mats)
    rows.append(dict(base, method="rank-average (agreement)", **dict(zip(("aupr", "auroc"), sc(rank_average(mats, w))))))
    rows.append(dict(base, method="vote", **dict(zip(("aupr", "auroc"), sc(rank_vote(mats, 1.0))))))
    for label, over in [("joint GCN pipeline (default)", {}),
                        ("joint GCN pipeline (masked 0.2)", {"mask": 0.2})]:
        m2 = MultiGCN(methods=METHODS, verbose=False, allow_slow=True, output_dir=d)
        m2.genes, m2.matrices = m.genes, dict(mats)
        if over:
            import multigcn.training.train as T
            orig = T.train_joint
            T.train_joint = lambda *a, **k: orig(*a, mask_ratio=over["mask"], exclude_positives=True, **k)
        try:
            F = m2.fit_predict()
        finally:
            if over:
                T.train_joint = orig
        rows.append(dict(base, method=label, **dict(zip(("aupr", "auroc"), sc(F)))))
    print(f"{tag}: {len(mats)} algs, infer {t_inf/60:.1f} min | vote {rows[-3]['aupr']:.4f} "
          f"RA {rows[-4]['aupr']:.4f} GCN {rows[-2]['aupr']:.4f} GCN-mask {rows[-1]['aupr']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(RES, mode="a", header=not os.path.exists(RES), index=False); rows = []
print("DONE", flush=True)
