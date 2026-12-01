"""
Bagging over expression subsets, DREAM4 nets 1-2, 10 Python algorithms. Reuses the Stage 1
fold-wise algorithm runs (5 x outer-training samples = 168 of 210, whole time courses left out).
B1 full-data rank-average | B2 fold-averaged rank-average | B3 full-data R-GCN pipeline |
B4 R-GCN on each fold's algorithms, ranks averaged | B5 each algorithm's percentiles averaged
over folds, then one R-GCN | B6 stability-adjusted rank-average, mean - 1 x SD over folds
(lambda fixed at 1 in advance) | also vote, full vs fold-averaged. Package defaults throughout.
"""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from scipy.stats import rankdata
from multigcn import MultiGCN
from multigcn.evaluation.metrics import load_gold_standard, ranking_metrics
from multigcn.fusion.combine import rank_vote
from multigcn.data.loaders import load_edge_list

DATA = "/home/claude/graphneuralnetwork/data"
ALGS = ["PEARSON", "WGCNA", "ELASTICNET", "PORTIA", "ANOVA", "TIGRESS_LITE", "GENIE3_RF", "GENIE3_ET", "PLSNET", "GLASSO"]
OUT = os.path.dirname(os.path.abspath(__file__)) + "/../results"


def pmat(M):
    """directed percentile matrix over off-diagonal pairs (undirected algs symmetrised)"""
    n = M.shape[0]; off = ~np.eye(n, dtype=bool); P = np.zeros_like(M, dtype=np.float64)
    P[off] = (rankdata(M[off]) - 1) / (off.sum() - 1); return P


def load(d, genes):
    out = {}
    for a in ALGS:
        M = load_edge_list(f"{d}/GRN_{a}.csv", genes)
        out[a] = np.maximum(M, M.T) if a in ("PEARSON", "WGCNA", "GLASSO") else M
    return out


def rgcn(mats, genes):
    m = MultiGCN(methods=ALGS, verbose=False, allow_slow=True, output_dir="/home/claude/dream5/bag_tmp")
    m.genes, m.matrices = genes, dict(mats)
    return m.fit_predict()


rows = []
for net in [int(x) for x in os.environ.get("NETS", "1,2").split(",")]:
    genes = list(pd.read_csv(f"{DATA}/Database.DREAM4/EXP/dream4_100_0{net}_exp.csv", index_col=0).index)
    G = load_gold_standard(f"{DATA}/Database.DREAM4/GS/dream4_100_0{net}_gs.csv", genes)
    add = lambda name, S: rows.append(dict(net=net, method=name, **ranking_metrics(S, G, undirected=True)))
    full = load(f"/home/claude/dream5/lowsample/n210_r0_net{net}/lists", genes)
    folds = [load(f"/home/claude/dream5/stage1/net{net}/fold{f}/outer/lists", genes) for f in range(5)]
    Pf = {a: pmat(M) for a, M in full.items()}
    Pk = [{a: pmat(M) for a, M in fo.items()} for fo in folds]
    ra = lambda P: np.mean([P[a] for a in ALGS], 0)
    add("B1 rank-average, all samples", ra(Pf))
    add("B2 rank-average, averaged over 5 subsets", np.mean([ra(P) for P in Pk], 0))
    stack = np.stack([ra(P) for P in Pk])
    add("B6 rank-average, mean - 1 SD over subsets", stack.mean(0) - stack.std(0))
    add("vote, all samples", rank_vote(full, 1.0))
    add("vote, averaged over 5 subsets", np.mean([rank_vote(fo, 1.0) for fo in folds], 0))
    add("B3 R-GCN pipeline, all samples", rgcn(full, genes))
    per = [rgcn(fo, genes) for fo in folds]
    add("B4 R-GCN per subset, ranks averaged", np.mean([pmat(S) for S in per], 0))
    avgP = {a: np.mean([P[a] for P in Pk], 0) for a in ALGS}
    add("B5 R-GCN on subset-averaged algorithm scores", rgcn(avgP, genes))
    add("B5b same + all-sample scores in the average", rgcn({a: (5 * avgP[a] + Pf[a]) / 6 for a in ALGS}, genes))
    print(f"net{net} done", flush=True)
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/bagging_dream4_nets" + os.environ.get("NETS", "1,2").replace(",", "") + ".csv", index=False)
pd.set_option("display.width", 200)
t = df.pivot_table(index="method", columns="net", values="aupr", sort=False); t["mean"] = t.mean(1)
a = df.pivot_table(index="method", columns="net", values="auroc", sort=False).mean(1).rename("auroc mean")
print(pd.concat([t, a], axis=1).round(4).to_string())
