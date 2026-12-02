"""E. coli: does keeping only the most variable genes help? Label-free filter
(gene variance across the 805 arrays), applied after inference to cached scores
(the algorithms are NOT re-run on the smaller set). Scored two ways:
full = every gold-standard pair, removed pairs ranked last;
kept = only pairs among the kept genes (what you would see if you only kept those)."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from sklearn.metrics import average_precision_score
from multigcn.fusion.combine import acat
R5 = "/home/claude/graphneuralnetwork/data/e_coli/DREAM5_network_inference_challenge"; CTX = "/home/claude/dream5/ctx"
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."
gm = json.load(open(f"{EXP}/../ecoli_context_density_2026-12/results/graphs_manifest.json"))
X = pd.read_csv(f"{R5}/Network3/input data/net3_exp_for_geneci.csv", index_col=0)
genes = list(X.index); n = len(genes); var = X.var(axis=1).to_numpy()
c = np.load(f"{CTX}/candidates.npz"); I, J = c["I"].astype(np.int64), c["J"].astype(np.int64)
raw = np.load(f"{CTX}/scores.npy")
rec = sum(np.load(f"{CTX}/full/ctx2_tgt2_seed{s}.npy").astype(np.float64) for s in (0, 1, 2)) / 3
portia = raw[gm["algorithms"].index("PORTIA")]
gp = {g: i for i, g in enumerate(genes)}
gs = pd.read_csv(f"{R5}/Network3/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv", sep="\t", header=None)
gs = gs[gs[0].isin(gp) & gs[1].isin(gp)]
Lx = pd.Series(np.arange(len(I)), index=I * n + J).reindex(gs[0].map(gp).to_numpy() * n + gs[1].map(gp).to_numpy())
ok = Lx.notna().to_numpy(); Lx = Lx[ok].to_numpy().astype(np.int64); y = gs[2].to_numpy().astype(int)[ok]
rows = []
for top in (1.0, 0.75, 0.5, 0.25):
    keep_g = var >= np.quantile(var, 1 - top) if top < 1 else np.ones(n, bool)
    sel = keep_g[I] & keep_g[J]
    scores = {"PORTIA alone": portia[sel], "raw, ACAT": acat(list(raw[:, sel])),
              "raw + R-GCN, ACAT (default)": acat(list(raw[:, sel]) + list(rec[:, sel]))}
    pos = np.full(len(I), -1, np.int64); pos[np.flatnonzero(sel)] = np.arange(sel.sum())
    p = pos[Lx]; inside = p >= 0
    for k, v in scores.items():
        full = np.where(inside, v[np.maximum(p, 0)], -np.inf)
        rows.append(dict(genes_kept=f"{top:.0%} ({keep_g.sum()})", method=k,
                         true_edges_kept=f"{y[inside].sum()}/{y.sum()}",
                         aupr_full_gold=average_precision_score(y, np.nan_to_num(full, neginf=-1e9)),
                         aupr_kept_genes_only=average_precision_score(y[inside], v[p[inside]])))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{EXP}/results/ecoli_gene_filter.csv", index=False)
