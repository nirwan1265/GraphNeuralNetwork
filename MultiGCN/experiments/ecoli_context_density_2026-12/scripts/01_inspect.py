"""Fix the algorithm set (Dec 1 rule), record input hashes and each output's symmetry."""
import os, sys, json, hashlib, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from multigcn.data.loaders import load_edge_list
R = "/home/claude/graphneuralnetwork/data"
D = f"{R}/e_coli/DREAM5_network_inference_challenge/Network3"
L = "/home/claude/dream5/net3/lists"
OUT = os.path.dirname(os.path.abspath(__file__)) + "/../results"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
expr = f"{D}/input data/net3_exp_for_geneci.csv"; tff = f"{D}/input data/net3_transcription_factors.tsv"
genes = list(pd.read_csv(expr, index_col=0, usecols=[0]).index)
pos = {g: i for i, g in enumerate(genes)}
tfs = sorted({pos[t.strip()] for t in open(tff) if t.strip() in pos})
n = len(genes); tf = np.zeros(n, bool); tf[tfs] = True
I, J = np.nonzero(tf[:, None] & ~np.eye(n, dtype=bool))
rows = []
for f in sorted(os.listdir(L)):
    a = f[4:-4]; M = load_edge_list(f"{L}/{f}", genes)
    nz = M != 0; both = nz & nz.T; np.fill_diagonal(both, False)
    n_nz = int(nz.sum() - np.count_nonzero(np.diag(M)))
    sym_equal = float(np.isclose(M[both], M.T[both], rtol=1e-4, atol=1e-7).mean()) if both.any() else float("nan")
    cov_dec1 = float((np.maximum(M[I, J], M[J, I]) > 0).mean())      # Dec 1 rule (max-sym)
    rows_with = int(np.count_nonzero(nz.any(1)))
    rows.append(dict(algorithm=a, sha256=sha(f"{L}/{f}"), nonzero=n_nz,
                     frac_pairs_with_reverse=float(both.sum() / max(n_nz, 1)),
                     reverse_equal=sym_equal, source_rows=rows_with,
                     source_rows_all_tf=bool(set(np.flatnonzero(nz.any(1))) <= set(tfs)),
                     coverage_dec1=cov_dec1, in_set=cov_dec1 >= 0.10))
    print(rows[-1], flush=True); del M, nz, both
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/inputs.csv", index=False)
json.dump(dict(n_genes=n, n_tfs=len(tfs), n_candidates=int(len(I)),
               expression_sha256=sha(expr), tf_list_sha256=sha(tff),
               algorithms=df[df.in_set].algorithm.tolist(),
               excluded_low_coverage=df[~df.in_set].algorithm.tolist()),
          open(f"{OUT}/inputs_manifest.json", "w"), indent=1)
