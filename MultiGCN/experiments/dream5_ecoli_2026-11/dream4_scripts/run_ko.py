import time, numpy as np, pandas as pd
from multigcn import MultiGCN
from multigcn.data.loaders import load_edge_list
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc
S = "/tmp/claude-0/-home-claude/c1e6368b-cbc9-585a-b7e9-153c31ab21cd/scratchpad/ko"
R = "/home/claude/graphneuralnetwork/data"
P = "/home/claude/antoinepassemiers/portia-manuscript/inferred-networks/dream4/portia"
def sc(M, gs):
    n = gs.shape[0]; iu = np.triu_indices(n, 1); off = ~np.eye(n, dtype=bool)
    return dict(aupr_und=ap(np.maximum(gs, gs.T)[iu], np.maximum(M, M.T)[iu]),
                aupr_dir=ap(gs[off], M[off]), auroc_und=roc(np.maximum(gs, gs.T)[iu], np.maximum(M, M.T)[iu]))
rows = []
for n in range(1, 6):
    d = f"{S}/net{n}"
    g = pd.read_csv(f"{R}/Database.DREAM4/GS/dream4_100_0{n}_gs.csv", index_col=0); genes = list(g.index)
    gs = (g.loc[genes, genes].values > 0).astype(int)
    for label, ko in (("with KO", f"{d}/knockouts.tsv"), ("no KO", None)):
        meth = ["PORTIA", "KO_ZSCORE"] if ko else ["PORTIA"]
        m = MultiGCN(methods=meth, verbose=False, output_dir=f"{d}/out_{'ko' if ko else 'noko'}")
        t0 = time.time(); m.infer(f"{d}/expression.csv", knockouts=ko)
        for a in meth:
            M = load_edge_list(f"{d}/out_{'ko' if ko else 'noko'}/lists/GRN_{a}.csv", genes)
            rows.append(dict(net=n, method=a, data=label, secs=round(time.time() - t0, 1), **sc(M, gs)))
    pub = pd.read_csv(f"{P}/{n}.txt", sep="\t", header=None, names=["s", "t", "w"]); idx = {x: i for i, x in enumerate(genes)}
    M = np.zeros((100, 100)); M[pub.s.map(idx), pub.t.map(idx)] = pub.w.values
    rows.append(dict(net=n, method="PORTIA (published)", data="with KO", **sc(M, gs)))
df = pd.DataFrame(rows); df.to_csv(f"{S}/ko_single.csv", index=False)
print(df.groupby(["method", "data"])[["aupr_und", "aupr_dir", "auroc_und", "secs"]].mean().round(3).to_string())
