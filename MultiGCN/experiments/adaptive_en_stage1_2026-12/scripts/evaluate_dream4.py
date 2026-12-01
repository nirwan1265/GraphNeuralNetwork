"""Separate evaluator for Stage 1 DREAM4. Reads frozen predictions (hash-checked), then the gold standard."""
import os, sys, json, hashlib, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from multigcn.evaluation.metrics import load_gold_standard, ranking_metrics
DATA = "/home/claude/graphneuralnetwork/data"
BIG = "/home/claude/dream5/stage1"
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."
rows = []
for net in [int(x) for x in os.environ.get("NETS", "1,2,3,4,5").split(",")]:
    log = json.load(open(f"{EXP}/results/net{net}_log.json"))
    P = {k.replace("__", "|"): v for k, v in np.load(f"{BIG}/net{net}_frozen.npz").items()}
    for k, v in P.items():
        assert hashlib.sha256(v.tobytes()).hexdigest() == log["sha256"][k], k
    genes = list(pd.read_csv(f"{DATA}/Database.DREAM4/EXP/dream4_100_0{net}_exp.csv", index_col=0).index)
    G = load_gold_standard(f"{DATA}/Database.DREAM4/GS/dream4_100_0{net}_gs.csv", genes)
    n = len(genes); off = ~np.eye(n, dtype=bool)
    for k, v in P.items():
        u = ranking_metrics(v, G, undirected=True)
        s, t = v[off], (G[off] > 0)
        order = np.lexsort((np.arange(len(s)), -s))
        tp = {f"TP@{N}": int(t[order[:N]].sum()) for N in (50, 100, 200)}
        d = ranking_metrics(v, G, undirected=False)
        rows.append(dict(net=net, score=k, aupr_undirected=u["aupr"], auroc_undirected=u["auroc"],
                         aupr_directed=d["aupr"], auroc_directed=d["auroc"], **tp))
    for m in ("M3", "M4"):
        rows.append(dict(net=net, score=f"{m}_selected_gamma", aupr_undirected=log[f"{m}_selected_gamma"]))
df = pd.DataFrame(rows); df.to_csv(f"{EXP}/results/dream4_scores_" + os.environ.get("NETS", "all").replace(",", "") + ".csv", index=False)
num = df[~df.score.str.endswith("selected_gamma")]
mean = num.groupby("score")[["aupr_undirected", "auroc_undirected", "aupr_directed", "TP@100"]].mean()
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print(mean.sort_values("aupr_undirected", ascending=False).round(4).to_string())
print(df[df.score.str.endswith("selected_gamma")][["net", "score", "aupr_undirected"]].rename(columns={"aupr_undirected": "gamma"}).to_string(index=False))
