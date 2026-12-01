"""
Directed TF->gene candidate scores, fixed degree-2 targets, nested context graphs.

Directed algorithms: score(TF i -> gene j) = M[i, j]  (no max(M, M.T)).
Undirected algorithms: max(M[i, j], M[j, i]), then restricted to TF sources.
Ranking: score descending, ties broken by candidate index (deterministic);
only nonzero scores are eligible (no zero-score padding).
"""
import os, sys, json, hashlib, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from multigcn.data.loaders import load_edge_list
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."
BIG = "/home/claude/dream5/ctx"                           # large files, outside Git
R = "/home/claude/graphneuralnetwork/data"
D = f"{R}/e_coli/DREAM5_network_inference_challenge/Network3"
L = "/home/claude/dream5/net3/lists"
man = json.load(open(f"{EXP}/results/inputs_manifest.json"))
ALGS = man["algorithms"]
DIRECTED = {"ANOVA", "DYNGENIE3", "ELASTICNET", "GENIE3_ET", "GENIE3_RF", "GRNBOOST2",
            "KBOOST", "LEAP", "PLSNET", "PORTIA", "TIGRESS_LITE"}
UNDIRECTED = {"CLR", "GENENET", "MRNET", "MRNETB", "PCIT", "PEARSON", "WGCNA"}
assert set(ALGS) == DIRECTED | UNDIRECTED and len(ALGS) == 18
genes = list(pd.read_csv(f"{D}/input data/net3_exp_for_geneci.csv", index_col=0, usecols=[0]).index)
pos = {g: i for i, g in enumerate(genes)}
tfs = sorted({pos[t.strip()] for t in open(f"{D}/input data/net3_transcription_factors.tsv") if t.strip() in pos})
n = len(genes); tf = np.zeros(n, bool); tf[tfs] = True
I, J = np.nonzero(tf[:, None] & ~np.eye(n, dtype=bool))      # TF -> gene, no self
K = {d: int(round(d * n / 2)) for d in (2, 8, 16)}
h = lambda idx: hashlib.sha256(np.sort(I[idx].astype(np.int64) * n + J[idx]).tobytes()).hexdigest()

S = np.zeros((len(ALGS), len(I)), np.float32)
tops, rows = {}, []
for r, a in enumerate(ALGS):
    M = load_edge_list(f"{L}/GRN_{a}.csv", genes)
    v = M[I, J] if a in DIRECTED else np.maximum(M[I, J], M[J, I])
    del M
    S[r] = v
    elig = np.flatnonzero(v != 0)
    order = elig[np.lexsort((elig, -v[elig]))]                # score desc, index asc
    top = order[:K[16]]
    tops[a] = top.astype(np.int32)
    row = dict(algorithm=a, direction="directed" if a in DIRECTED else "undirected",
               eligible_nonzero=len(elig), negative_scores=int((v < 0).sum()))
    for d in (2, 8, 16):
        sel = top[:K[d]]
        row[f"edges_deg{d}"] = len(sel); row[f"sha_deg{d}"] = h(sel)
    rows.append(row); print(row["algorithm"], row["eligible_nonzero"], row["edges_deg2"],
                            row["edges_deg8"], row["edges_deg16"], flush=True)
np.save(f"{BIG}/scores.npy", S)
np.savez(f"{BIG}/topk.npz", **tops)
np.savez(f"{BIG}/candidates.npz", I=I.astype(np.int32), J=J.astype(np.int32), tfs=np.array(tfs))
df = pd.DataFrame(rows); df.to_csv(f"{EXP}/results/graphs.csv", index=False)
json.dump(dict(algorithms=ALGS, directed=sorted(DIRECTED), undirected=sorted(UNDIRECTED),
               n_genes=n, n_tfs=len(tfs), n_candidates=int(len(I)), edge_budget=K,
               scores_sha256=hashlib.sha256(S.tobytes()).hexdigest()),
          open(f"{EXP}/results/graphs_manifest.json", "w"), indent=1)
