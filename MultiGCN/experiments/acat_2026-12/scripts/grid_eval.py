"""
Inputs x combiner grid, label-free, settings fixed before scoring; hashed before the gold standard.
Inputs per algorithm: A raw | B R-GCN reconstruction | C raw and R-GCN as separate members |
D mean of raw and R-GCN percentiles. Combiners: vote (top n_genes per member, ties by mean rank) |
rank-average | ACAT (equal weights, empirical p-values). Reference: R-GCN pipeline.
DREAM4 1-5 (23 lists, undirected pairs) | E. coli (18, TF -> gene, Dec 1 frozen R-GCN) |
DREAM5 network 1 (7 fast algorithms, TF -> gene, R-GCN directed degree 2, package defaults).
"""
import os, sys, json, hashlib, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from multigcn import MultiGCN
from multigcn.config import Config
from multigcn.data.loaders import load_edge_list
from multigcn.evaluation.metrics import load_gold_standard
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."
DATA = "/home/claude/graphneuralnetwork/data"; R5 = f"{DATA}/e_coli/DREAM5_network_inference_challenge"
UNDIRECTED = {"PEARSON", "WGCNA", "PCIT", "CLR", "MRNET", "MRNETB", "GENENET", "GLASSO"}
pct = lambda v: (rankdata(v) - 1) / (len(v) - 1)
pval = lambda v: (len(v) - rankdata(v) + 1) / (len(v) + 1)
cauchy = lambda p: np.where(p < 1e-16, 1 / (np.maximum(p, 1e-300) * np.pi), np.tan((0.5 - p) * np.pi))


def combiners(members, k):
    idx = np.arange(len(members[0])); v = np.zeros(len(idx)); R = [pct(m) for m in members]
    for m in members:
        v[np.lexsort((idx, -m))[:k]] += 1
    return {"vote": v + 1e-3 * np.mean(R, 0), "rank-average": np.mean(R, 0),
            "ACAT": np.mean([cauchy(pval(m)) for m in members], 0)}


def grid(raw, rec, k, pipeline):
    R = [pct(r) for r in raw]; G = [pct(g) for g in rec]
    inputs = {"A raw": raw, "B R-GCN": rec, "C raw + R-GCN separately": list(raw) + list(rec),
              "D mean(raw, R-GCN)": [(a + b) / 2 for a, b in zip(R, G)]}
    out = {f"{i} | {c}": s for i, mem in inputs.items() for c, s in combiners(mem, k).items()}
    out["R-GCN pipeline (reference)"] = np.asarray(pipeline, np.float64)
    return out


rows, sha = [], {}
def score(data, P, y, sel=None):
    for k, v in P.items():
        sha[f"{data}|{k}"] = hashlib.sha256(np.asarray(v, np.float64).tobytes()).hexdigest()
    for k, v in P.items():
        s = v if sel is None else v[sel]
        rows.append(dict(data=data, method=k, aupr=average_precision_score(y, s), auroc=roc_auc_score(y, s)))

# DREAM4
for net in range(1, 6):
    L = f"/home/claude/dream5/dream4/net{net}"
    algs = sorted(f[4:-4] for f in os.listdir(L) if f.startswith("GRN_"))
    m = MultiGCN(methods=algs, verbose=False, allow_slow=True, output_dir=f"/home/claude/dream5/pv_net{net}")
    m.load(L, expression_file=f"{DATA}/Database.DREAM4/EXP/dream4_100_0{net}_exp.csv")
    pipe = m.fit_predict(); keep = list(m.reconstructions)
    n = len(m.genes); iu = np.triu_indices(n, 1); sym = lambda M: np.maximum(M, M.T)[iu]
    P = grid([sym(m.matrices[a]) for a in keep], [sym(m.reconstructions[a]["joint"][0]) for a in keep], n, sym(pipe))
    G = load_gold_standard(f"{DATA}/Database.DREAM4/GS/dream4_100_0{net}_gs.csv", m.genes)
    score(f"DREAM4 net{net}", P, sym(G) > 0)
    print(f"DREAM4 net{net} done", flush=True)

def labelled(I, J, n, genes, gsf):
    gp = {g: i for i, g in enumerate(genes)}
    gs = pd.read_csv(gsf, sep="\t", header=None); gs = gs[gs[0].isin(gp) & gs[1].isin(gp)]
    Lx = pd.Series(np.arange(len(I)), index=I * n + J).reindex(gs[0].map(gp).to_numpy() * n + gs[1].map(gp).to_numpy())
    ok = Lx.notna().to_numpy()
    return Lx[ok].to_numpy().astype(np.int64), gs[2].to_numpy().astype(int)[ok]

# E. coli
CTX = "/home/claude/dream5/ctx"
gm = json.load(open("/home/claude/graphneuralnetwork/MultiGCN/experiments/ecoli_context_density_2026-12/results/graphs_manifest.json"))
n = gm["n_genes"]; c = np.load(f"{CTX}/candidates.npz"); I, J = c["I"].astype(np.int64), c["J"].astype(np.int64)
rec = sum(np.load(f"{CTX}/full/ctx2_tgt2_seed{s}.npy").astype(np.float64) for s in (0, 1, 2)) / 3
P = grid(list(np.load(f"{CTX}/scores.npy")), list(rec), 4511,
         np.load(f"{CTX}/full/frozen_predictions.npz")["ctx2_tgt2__ensemble__pipeline"]); del rec
genes = list(pd.read_csv(f"{R5}/Network3/input data/net3_exp_for_geneci.csv", index_col=0, usecols=[0]).index)
Lx, y = labelled(I, J, n, genes, f"{R5}/Network3/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv")
score("E. coli", P, y, Lx); del P
print("E. coli done", flush=True)

# DREAM5 network 1
L = "/home/claude/dream5/net1/lists"; EXPR = "/home/claude/dream5/net1/net1_exp.csv"
TFF = f"{R5}/Network1/input data/net1_transcription_factors.tsv"
algs = sorted(f[4:-4] for f in os.listdir(L) if f.startswith("GRN_"))
genes = list(pd.read_csv(EXPR, index_col=0, usecols=[0]).index); n = len(genes); gp = {g: i for i, g in enumerate(genes)}
tfs = np.array(sorted({gp[t.strip()] for t in open(TFF) if t.strip() in gp})); tfm = np.zeros(n, bool); tfm[tfs] = True
I, J = np.nonzero(tfm[:, None] & ~np.eye(n, dtype=bool))
m = MultiGCN(methods=algs, verbose=False, allow_slow=True, output_dir="/home/claude/dream5/net1", config=Config(directed=True, degree=2))
m.load(L, expression_file=EXPR, regulators=TFF); pipe = m.fit_predict(); keep = list(m.reconstructions)
raw = []
for a in keep:
    M = load_edge_list(f"{L}/GRN_{a}.csv", genes)
    raw.append(np.maximum(M[I, J], M[J, I]) if a in UNDIRECTED else M[I, J])
P = grid(raw, [m.reconstructions[a]["joint"][0][I, J] for a in keep], n, pipe[I, J])
Lx, y = labelled(I, J, n, genes, f"{R5}/Network1/gold standard/DREAM5_NetworkInference_GoldStandard_Network1.tsv")
score("DREAM5 net1", P, y, Lx)
print(f"net1 done ({len(keep)} algorithms)", flush=True)

json.dump(sha, open(f"{EXP}/results/grid_sha256.json", "w"), indent=1)
df = pd.DataFrame(rows); df.to_csv(f"{EXP}/results/grid_scores.csv", index=False)
t = df.pivot_table(index="method", columns="data", values="aupr", sort=False)
out = pd.DataFrame({"DREAM4 mean": t[[c for c in t if c.startswith("DREAM4")]].mean(1),
                    "E. coli": t["E. coli"], "DREAM5 net1": t["DREAM5 net1"]})
pd.set_option("display.width", 200); print(out.round(4).to_string())
