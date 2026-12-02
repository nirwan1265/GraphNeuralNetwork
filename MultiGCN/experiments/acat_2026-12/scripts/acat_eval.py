"""
ACAT and weighted ACAT vs vote / rank-average / Fisher / R-GCN. Label-free, fixed before scoring;
predictions hashed before the gold standard is read.

    python acat_eval.py ecoli | net1

Candidate pairs: TF -> gene, no self (directed reading; undirected algorithms max-symmetrised).
p_a = (rank from the top) / (N + 1);  ACAT term t(p) = tan((0.5 - p) pi), 1/(p pi) if p < 1e-16.
  vote          each algorithm's top n_genes pairs, ties by mean rank
  rank-average  mean percentile;   Fisher  sum -2 log p
  ACAT          equal weights
  ACAT-family   weight 1 / family size (families by method type)
  ACAT-hub      ACAT p-value divided by a TF prior w_TF = log(2 + d_TF) / mean, d_TF = number of
                the TF's pairs with >= 2 votes; score = -log p_ACAT + log w_TF
  R-GCN         directed, TF list, degree 2, package training defaults, agreement weights,
                50/50 blend (E. coli: the frozen Dec 1 run)
"""
import os, sys, json, hashlib, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
DS = sys.argv[1]
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."; os.makedirs(f"{EXP}/results", exist_ok=True)
R5 = "/home/claude/graphneuralnetwork/data/e_coli/DREAM5_network_inference_challenge"
UNDIRECTED = {"PEARSON", "WGCNA", "PCIT", "CLR", "MRNET", "MRNETB", "GENENET", "GLASSO"}
FAMILY = {"PEARSON": "corr", "WGCNA": "corr", "PCIT": "corr", "LEAP": "corr", "CLR": "mi", "MRNET": "mi",
          "MRNETB": "mi", "GENIE3_RF": "trees", "GENIE3_ET": "trees", "GRNBOOST2": "trees",
          "DYNGENIE3": "trees", "ELASTICNET": "regr", "PLSNET": "regr", "TIGRESS_LITE": "regr",
          "KBOOST": "regr", "PORTIA": "partial", "GENENET": "partial", "ANOVA": "anova"}
pct = lambda v: (rankdata(v) - 1) / (len(v) - 1)
pval = lambda v: (len(v) - rankdata(v) + 1) / (len(v) + 1)
def cauchy(p):
    return np.where(p < 1e-16, 1 / (np.maximum(p, 1e-300) * np.pi), np.tan((0.5 - p) * np.pi))
def acat_p(T):                       # ACAT combined p-value from the weighted-mean statistic
    return np.clip(0.5 - np.arctan(T) / np.pi, 1e-300, 1)

if DS == "ecoli":
    CTX = "/home/claude/dream5/ctx"
    gm = json.load(open("/home/claude/graphneuralnetwork/MultiGCN/experiments/ecoli_context_density_2026-12/results/graphs_manifest.json"))
    ALGS, n = gm["algorithms"], gm["n_genes"]
    c = np.load(f"{CTX}/candidates.npz"); I, J, tfs = c["I"].astype(np.int64), c["J"].astype(np.int64), c["tfs"]
    raw = list(np.load(f"{CTX}/scores.npy"))
    rgcn = np.load(f"{CTX}/full/frozen_predictions.npz")["ctx2_tgt2__ensemble__pipeline"]
    genes = list(pd.read_csv(f"{R5}/Network3/input data/net3_exp_for_geneci.csv", index_col=0, usecols=[0]).index)
    gsf = f"{R5}/Network3/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv"
else:
    from multigcn import MultiGCN
    from multigcn.config import Config
    from multigcn.data.loaders import load_edge_list
    L = os.environ.get("NET1_LISTS", "/home/claude/dream5/net1/lists"); EXPR = "/home/claude/dream5/net1/net1_exp.csv"
    TFF = f"{R5}/Network1/input data/net1_transcription_factors.tsv"
    ALGS = sorted(f[4:-4] for f in os.listdir(L) if f.startswith("GRN_"))
    genes = list(pd.read_csv(EXPR, index_col=0, usecols=[0]).index); n = len(genes); gp = {g: i for i, g in enumerate(genes)}
    tfs = np.array(sorted({gp[t.strip()] for t in open(TFF) if t.strip() in gp}))
    tfm = np.zeros(n, bool); tfm[tfs] = True
    I, J = np.nonzero(tfm[:, None] & ~np.eye(n, dtype=bool))
    raw = []
    for a in ALGS:
        M = load_edge_list(f"{L}/GRN_{a}.csv", genes)
        raw.append((np.maximum(M[I, J], M[J, I]) if a in UNDIRECTED else M[I, J]).astype(np.float64))
    m = MultiGCN(methods=ALGS, verbose=False, allow_slow=True, output_dir="/home/claude/dream5/net1",
                 config=Config(directed=True, degree=2))
    m.load(L, expression_file=EXPR, regulators=TFF)
    rgcn = m.fit_predict()[I, J]
    gsf = f"{R5}/Network1/gold standard/DREAM5_NetworkInference_GoldStandard_Network1.tsv"
NC = len(I); idx = np.arange(NC); K = n
print(f"{DS}: {len(ALGS)} algorithms {ALGS}, {NC} candidate pairs", flush=True)

R = [pct(r) for r in raw]; Pv = [pval(r) for r in raw]; C = [cauchy(p) for p in Pv]
votes = np.zeros(NC)
for r in raw:
    votes[np.lexsort((idx, -r))[:K]] += 1
fam = [FAMILY[a] for a in ALGS]; fsize = {f: fam.count(f) for f in set(fam)}
wf = np.array([1 / fsize[f] for f in fam]); wf /= wf.sum()
T_eq = np.mean(C, 0); T_fam = np.tensordot(wf, np.stack(C), 1)
deg = np.bincount(I[votes >= 2], minlength=n).astype(float)
w_tf = np.log(2 + deg); w_tf /= w_tf[tfs].mean()
P = {"vote": votes + 1e-3 * np.mean(R, 0), "rank-average": np.mean(R, 0),
     "Fisher": np.sum([-2 * np.log(p) for p in Pv], 0), "ACAT": T_eq, "ACAT-family": T_fam,
     "ACAT-hub": -np.log(acat_p(T_eq)) + np.log(w_tf[I]), "R-GCN pipeline": np.asarray(rgcn, np.float64)}
for a, r in zip(ALGS, raw):
    P[f"single {a}"] = r
P = {k: np.asarray(v, np.float64) for k, v in P.items()}
sha = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in P.items()}
json.dump(dict(algorithms=ALGS, family_weights=dict(zip(ALGS, wf.round(4).tolist())), sha256=sha),
          open(f"{EXP}/results/{DS}{os.environ.get('TAG', '')}_frozen.json", "w"), indent=1)
print("FROZEN", flush=True)

gp = {g: i for i, g in enumerate(genes)}
gs = pd.read_csv(gsf, sep="\t", header=None); gs = gs[gs[0].isin(gp) & gs[1].isin(gp)]
Lx = pd.Series(idx, index=I * n + J).reindex(gs[0].map(gp).to_numpy() * n + gs[1].map(gp).to_numpy())
ok = Lx.notna().to_numpy(); Lx = Lx[ok].to_numpy().astype(np.int64); y = gs[2].to_numpy().astype(int)[ok]
print(f"labelled pairs {len(y)} ({y.sum()} positive) inside the candidate set", flush=True)
rows = []
for k, v in P.items():
    assert hashlib.sha256(v.tobytes()).hexdigest() == sha[k]
    o = np.lexsort((Lx, -v[Lx]))[:1000]
    rows.append(dict(method=k, aupr=average_precision_score(y, v[Lx]), auroc=roc_auc_score(y, v[Lx]), TP_at_1000=int(y[o].sum())))
df = pd.DataFrame(rows); df.to_csv(f"{EXP}/results/{DS}{os.environ.get('TAG', '')}_scores.csv", index=False)
pd.set_option("display.width", 200); print(df.round(4).to_string(index=False))
