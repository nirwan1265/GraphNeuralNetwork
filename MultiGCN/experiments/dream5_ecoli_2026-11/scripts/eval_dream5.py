"""
DREAM5 E. coli (network 3): every algorithm alone, rank-average baselines, and
the joint model, scored on the official gold-standard pairs (2,066 true
TF -> gene edges, 150,214 labelled negatives). A pair's score is
max(M[tf, gene], M[gene, tf]), so undirected and directed outputs are treated
alike.
    python eval_dream5.py <label> [Config k=v ...]
"""
import os, sys, json, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc
from multigcn import MultiGCN
from multigcn.fusion.combine import agreement_weights, rank_average
D = "/home/claude/graphneuralnetwork/data/e_coli/DREAM5_network_inference_challenge/Network3"
L = "/home/claude/dream5/net3/lists"
label = sys.argv[1]; over = {}
for kv in sys.argv[2:]:
    k, v = kv.split("="); over[k] = json.loads(v) if v[0] in "0123456789.-[" or v in ("true", "false") else v

meth = sorted(f[4:-4] for f in os.listdir(L) if f.startswith("GRN_"))
m = MultiGCN(methods=meth, verbose=False, output_dir="/home/claude/dream5/tmp", allow_slow=True, **over)
t0 = time.time()
m.load(L, expression_file=f"{D}/input data/net3_exp_for_geneci.csv", regulators=f"{D}/input data/net3_transcription_factors.tsv")
for a in m.matrices: m.matrices[a] = m.matrices[a].astype(np.float32)
pos = {g: i for i, g in enumerate(m.genes)}
gs = pd.read_csv(f"{D}/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv", sep="\t", header=None)
gs = gs[gs[0].isin(pos) & gs[1].isin(pos)]
I, J, Y = gs[0].map(pos).to_numpy(), gs[1].map(pos).to_numpy(), gs[2].to_numpy()
def score(M):
    s = np.maximum(M[I, J], M[J, I]); d = M[I, J]
    return dict(aupr=ap(Y, s), auroc=roc(Y, s), aupr_dir=ap(Y, d), auroc_dir=roc(Y, d))
print(f"{len(meth)} algorithms, {len(m.genes)} genes, {Y.sum()} true / {len(Y)} labelled pairs, load {time.time()-t0:.0f}s", flush=True)
rows = []
if label.startswith("inputs"):
    for a in meth: rows.append(dict(method=a, **score(m.matrices[a])))
    rows.append(dict(method="rank-average (flat)", **score(rank_average(m.matrices))))
    w = agreement_weights(m.matrices)
    rows.append(dict(method="rank-average (agreement)", **score(rank_average(m.matrices, w))))
    print("agreement weights:", {a: round(v, 3) for a, v in sorted(w.items(), key=lambda t: -t[1])})
else:
    t0 = time.time(); m.fit_predict()
    rows.append(dict(method=f"joint {label}", **score(m.fused), secs=round(time.time() - t0)))
    rows.append(dict(method=f"joint {label} (model only)", **score(m.model_output)))
    print("dropped:", m.dropped, "| weights:", {a: round(v, 3) for a, v in sorted((m.weights or {}).items(), key=lambda t: -t[1])})
df = pd.DataFrame(rows); df.to_csv(f"/home/claude/dream5/res_{label}.csv", index=False)
print(df.round(4).sort_values("aupr", ascending=False).to_string(index=False), flush=True)
