"""PORTIA-style combination: expression network x (knockout Z-score)^2, as in
PORTIA's own final step (M_bar = M * Z^2). Fixed a priori, no tuning."""
import os, numpy as np, pandas as pd
from multigcn import MultiGCN
from multigcn.data.loaders import load_edge_list
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc
S = "/tmp/claude-0/-home-claude/c1e6368b-cbc9-585a-b7e9-153c31ab21cd/scratchpad"; R = "/home/claude/graphneuralnetwork/data"
def sc(M, gs):
    n = gs.shape[0]; iu = np.triu_indices(n, 1); off = ~np.eye(n, dtype=bool)
    return dict(aupr_und=ap(np.maximum(gs, gs.T)[iu], np.maximum(M, M.T)[iu]), aupr_dir=ap(gs[off], M[off]),
                auroc_und=roc(np.maximum(gs, gs.T)[iu], np.maximum(M, M.T)[iu]), auroc_dir=roc(gs[off], M[off]))
def norm(M): M = M.copy(); np.fill_diagonal(M, 0); return M / (M.max() + 1e-12)
rows = []
for n in range(1, 6):
    g = pd.read_csv(f"{R}/Database.DREAM4/GS/dream4_100_0{n}_gs.csv", index_col=0); genes = list(g.index)
    gs = (g.loc[genes, genes].values > 0).astype(int)
    f = f"{S}/ko/fused_expr23_net{n}.npy"
    if not os.path.exists(f):
        d = f"{S}/pkg/lists/net{n}"; meth = sorted(x[4:-4] for x in os.listdir(d))
        m = MultiGCN(methods=meth, verbose=False, output_dir=f"{S}/ko/tmp")
        m.load(d, expression_file=f"{S}/ko/net{n}/expression.csv"); m.fit_predict(); np.save(f, m.fused)
    F = np.load(f)
    Z = load_edge_list(f"{S}/ko/net{n}/out_ko/lists/GRN_KO_ZSCORE.csv", genes)
    P_ko = load_edge_list(f"{S}/ko/net{n}/out_ko/lists/GRN_PORTIA.csv", genes)
    P_no = load_edge_list(f"{S}/ko/net{n}/out_noko/lists/GRN_PORTIA.csv", genes)
    Zn = norm(Z)
    cand = {"KO Z-score alone": Z, "PORTIA (with KO)": P_ko, "PORTIA no-KO network x Z^2": norm(P_no) * Zn ** 2,
            "MultiGCN (expression only)": F, "MultiGCN x Z^2": norm(F) * Zn ** 2, "MultiGCN x Z": norm(F) * Zn,
            "MultiGCN x PORTIA": norm(F) * norm(P_ko)}
    for k, M in cand.items(): rows.append(dict(method=k, net=n, **sc(M, gs)))
df = pd.DataFrame(rows); df.to_csv(f"{S}/ko/combine_ko.csv", index=False)
t = df.groupby("method", sort=False)[["aupr_und", "aupr_dir", "auroc_und", "auroc_dir"]].mean().round(3); print(t.to_string())
p = df.pivot(index="net", columns="method", values="aupr_dir")
print("\nMultiGCN x Z^2 beats PORTIA (directed AUPR) on", int((p["MultiGCN x Z^2"] > p["PORTIA (with KO)"]).sum()), "/5 nets")
print(p[["PORTIA (with KO)", "MultiGCN x Z^2", "MultiGCN x PORTIA"]].round(3).to_string())
