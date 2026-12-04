"""GCN trained 100x per algorithm network: mean of 10 vs 100 runs, top-k frequency
(stability selection), and 80%-input-edge bagging. Gold read only for scoring.
    python repeats.py <dataset> <ALG> <runs> <results_dir>     -> one JSON line
Run from CORGI/ (reads benchmarks/<dataset>)."""
import sys, time, numpy as np, torch, pandas as pd
from pathlib import Path
from sklearn.metrics import average_precision_score as ap
from corgi.data.loaders import load_edge_list
from corgi.evaluation.metrics import load_gold_standard
from corgi.topology.threshold import top_x_percent_edges, normalized_laplacian_edge_index
from corgi.training.train import train_gae
torch.set_num_threads(1)
d, alg, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
b = Path("benchmarks")/d
genes = list(pd.read_csv(b/"expression.csv", index_col=0, usecols=[0]).index); n=len(genes)
iu = np.triu_indices(n,1); G = load_gold_standard(next(p for p in b.iterdir() if p.stem=="gold"), genes); y=(np.maximum(G,G.T)[iu]>0).astype(int)
sym = lambda M: np.maximum(M, M.T)[iu]
C = load_edge_list(Path(sys.argv[4]) / d / "lists" / f"GRN_{alg}.csv", genes)
adj = top_x_percent_edges(np.maximum(C,C.T), 0.10, False, symmetric=True)
k = int(np.count_nonzero(np.triu(adj,1)))
rng = np.random.default_rng(0)
def runs(bag):
    out=[]
    for it in range(N):
        A = adj
        if bag:                                   # drop 20% of input edges per run
            i,j = np.nonzero(np.triu(adj,1)); keep = rng.random(len(i)) < 0.8
            A = np.zeros_like(adj); A[i[keep],j[keep]]=1; A=np.maximum(A,A.T)
        ei = normalized_laplacian_edge_index(A)
        for dec in ("bilinear","distance"):
            out.append(sym(train_gae(ei, n, decoder=dec, seed=1000*bag+it)))
    return np.array(out)                          # (2N, pairs), each run's pair scores
def freq(R):                                     # fraction of runs with the pair in that run's top k
    top = np.zeros_like(R, bool)
    for r in range(len(R)): top[r, np.argpartition(R[r], -k)[-k:]] = True
    return top.mean(0)
t=time.time(); R = runs(False); Rb = runs(True); T=time.time()-t
raw = sym(C); m10, m = R[:20].mean(0), R.mean(0); f = freq(R); fb = freq(Rb)
row = dict(dataset=d, alg=alg, raw=ap(y,raw), mean_10runs=ap(y,m10), mean_N=ap(y,m),
           freq_N=ap(y, f + 1e-6*m), bag_mean_N=ap(y,Rb.mean(0)), bag_freq_N=ap(y, fb + 1e-6*Rb.mean(0)))
for name, F, M in (("freq", f, m), ("bagfreq", fb, Rb.mean(0))):   # hard 80% cut vs same-size top of mean
    s = F >= 0.8; ns = int(s.sum()); top = np.argsort(-M)[:ns]
    row[f"{name}80_n"] = ns; row[f"{name}80_prec"] = y[s].mean() if ns else np.nan
    row[f"{name}80_rec"] = y[s].sum()/y.sum(); row[f"mean_top{name}_prec"] = y[top].mean() if ns else np.nan
row["seconds"]=T
print(pd.Series(row).to_json())
