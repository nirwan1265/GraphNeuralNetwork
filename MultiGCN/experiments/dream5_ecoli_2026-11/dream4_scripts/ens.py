"""Ensembles with the knockout algorithms. python ens.py <label> <algs: all|ko|expr> [Config k=v]..."""
import os, sys, json, numpy as np, pandas as pd
from multigcn import MultiGCN
from multigcn.fusion.combine import agreement_weights
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc
S = "/tmp/claude-0/-home-claude/c1e6368b-cbc9-585a-b7e9-153c31ab21cd/scratchpad"
R = "/home/claude/graphneuralnetwork/data"
label, which = sys.argv[1], sys.argv[2]; over = {}
for kv in sys.argv[3:]:
    k, v = kv.split("="); over[k] = json.loads(v) if v[0] in "0123456789.-[" else v
def sc(M, gs):
    n = gs.shape[0]; iu = np.triu_indices(n, 1); off = ~np.eye(n, dtype=bool)
    return dict(aupr_und=ap(np.maximum(gs, gs.T)[iu], np.maximum(M, M.T)[iu]),
                aupr_dir=ap(gs[off], M[off]), auroc_und=roc(np.maximum(gs, gs.T)[iu], np.maximum(M, M.T)[iu]))
rows = []
for n in range(1, 6):
    d = f"{S}/ko/lists_net{n}"; os.makedirs(d, exist_ok=True)
    for f in os.listdir(f"{S}/pkg/lists/net{n}"):
        if not os.path.exists(f"{d}/{f}"): os.symlink(os.path.realpath(f"{S}/pkg/lists/net{n}/{f}"), f"{d}/{f}")
    for a in ("PORTIA", "KO_ZSCORE"):
        if not os.path.exists(f"{d}/GRN_{a}.csv"): os.symlink(f"{S}/ko/net{n}/out_ko/lists/GRN_{a}.csv", f"{d}/GRN_{a}.csv")
    allm = sorted(f[4:-4] for f in os.listdir(d))
    meth = {"all": allm, "ko": ["PORTIA", "KO_ZSCORE"], "expr": [a for a in allm if a not in ("PORTIA", "KO_ZSCORE")]}[which]
    g = pd.read_csv(f"{R}/Database.DREAM4/GS/dream4_100_0{n}_gs.csv", index_col=0); genes = list(g.index)
    gs = (g.loc[genes, genes].values > 0).astype(int)
    m = MultiGCN(methods=meth, verbose=False, output_dir=f"{S}/ko/tmp", **over)
    m.load(d, expression_file=f"{S}/ko/net{n}/expression.csv"); assert m.genes == genes
    m.fit_predict()
    w = m.weights or agreement_weights(m.matrices)
    rows.append(dict(label=label, net=n, **sc(m.fused, gs),
                     w_portia=w.get("PORTIA", np.nan), w_ko=w.get("KO_ZSCORE", np.nan)))
df = pd.DataFrame(rows); df.to_csv(f"{S}/ko/ens_{label}.csv", index=False)
print(label, df.drop(columns=["net", "label"]).mean().round(3).to_dict(), flush=True)
