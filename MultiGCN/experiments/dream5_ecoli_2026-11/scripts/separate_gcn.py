"""
One GCN per algorithm on DREAM5 E. coli: each algorithm's own graph goes
through its own autoencoder (same architecture as the joint model: R-GCN,
regulator/target roles, negatives from TF -> gene pairs, ~2 links per gene),
giving one rebuilt network per algorithm. Then: per algorithm, before vs after
the GCN; and several ways of combining the rebuilt networks.
"""
import os, sys, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from scipy import sparse
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc
from multigcn import MultiGCN
from multigcn.training.train import train_joint
from multigcn.fusion.combine import agreement_weights, rank_average, _pair_ranks, _from_pairs
from multigcn.inference.native._io import read_regulators

D = "/home/claude/graphneuralnetwork/data/e_coli/DREAM5_network_inference_challenge/Network3"
L = "/home/claude/dream5/net3/lists"; OUT = "/home/claude/dream5/separate"; os.makedirs(OUT, exist_ok=True)
meth = sorted(f[4:-4] for f in os.listdir(L) if f.startswith("GRN_"))
m = MultiGCN(methods=meth, verbose=False, output_dir="/home/claude/dream5/tmp", allow_slow=True)
m.load(L, expression_file=f"{D}/input data/net3_exp_for_geneci.csv")
genes = m.genes; n = len(genes); pos = {g: i for i, g in enumerate(genes)}
tfs = read_regulators(f"{D}/input data/net3_transcription_factors.tsv", genes)
rows_tf = np.zeros(n, bool); rows_tf[tfs] = True
gs = pd.read_csv(f"{D}/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv", sep="\t", header=None)
gs = gs[gs[0].isin(pos) & gs[1].isin(pos)]
I, J, Y = gs[0].map(pos).to_numpy(), gs[1].map(pos).to_numpy(), gs[2].to_numpy()
score = lambda M: (ap(Y, M[I, J]), roc(Y, M[I, J]))          # directed TF -> gene

cand = {}
for a, M in m.matrices.items():
    C = np.maximum(M, M.T); C[~rows_tf] = 0; np.fill_diagonal(C, 0); cand[a] = C
cover = {a: np.count_nonzero(C) / (rows_tf.sum() * (n - 1)) for a, C in cand.items()}
keep = [a for a in meth if cover[a] >= 0.10]
print("kept", len(keep), "dropped", [a for a in meth if a not in keep], flush=True)

k = n                                                     # ~2 links per gene, as before
rec, rows = {}, []
for a in keep:
    f = f"{OUT}/{a}.npy"
    if os.path.exists(f):
        rec[a] = np.load(f); continue
    C = cand[a].ravel(); kk = min(k, int(np.count_nonzero(C)))
    idx = np.argpartition(C, -kk)[-kk:]; i, j = np.unravel_index(idx, (n, n))
    adj = sparse.csr_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n, n))
    t = time.time(); acc = None
    for s in (0, 1, 2):
        r = train_joint({a: adj}, epochs=300, seed=s, directed=True, regulators=tfs)[a]
        acc = r if acc is None else acc + r
    rec[a] = acc / 3; np.save(f, rec[a])
    print(f"  {a:12s} trained ({time.time()-t:.0f}s)", flush=True)

for a in keep:
    b_ap, b_roc = score(cand[a]); g_ap, g_roc = score(rec[a])
    rows.append(dict(algorithm=a, raw_aupr=b_ap, gcn_aupr=g_ap, raw_auroc=b_roc, gcn_auroc=g_roc))
per = pd.DataFrame(rows).sort_values("raw_aupr", ascending=False)
print("\nper algorithm, before -> after its own GCN (directed TF -> gene):")
print(per.round(4).to_string(index=False))
print("GCN improved", int((per.gcn_aupr > per.raw_aupr).sum()), "of", len(per), "algorithms")

C_keep = {a: cand[a] for a in keep}; R_keep = {a: rec[a] for a in keep}
w = agreement_weights(C_keep, symmetric=False)
ra = rank_average(C_keep, w, symmetric=False)
combos = {
    "rank-average of raw outputs (agreement)": ra,
    "rebuilt networks, flat average": rank_average(R_keep, None, symmetric=False),
    "rebuilt networks, agreement-weighted": rank_average(R_keep, w, symmetric=False),
    "rebuilt networks, agreement on rebuilt": rank_average(R_keep, agreement_weights(R_keep, symmetric=False), symmetric=False),
}
sup = np.nonzero(np.broadcast_to(rows_tf[:, None], (n, n)) & ~np.eye(n, dtype=bool))
for name in list(combos):
    if name.startswith("rebuilt"):
        v = 0.5 * _pair_ranks(combos[name], False, sup) + 0.5 * _pair_ranks(ra, False, sup)
        combos[name + " + 50/50 raw"] = _from_pairs(v, n, False, sup)
print("\ncombining:")
for name, M in combos.items():
    a_, r_ = score(M); print(f"  {name:55s} AUPR {a_:.4f}  AUROC {r_:.4f}")
print("  (joint model, same settings, for reference:  AUPR 0.0867)")
