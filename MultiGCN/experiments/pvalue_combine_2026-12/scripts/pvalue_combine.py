"""
Idea 1 (p-values / edge evidence) and idea 2 (raw + R-GCN per algorithm), E. coli and DREAM4 1-5.
Label-free; settings fixed before scoring; predictions hashed before the gold standard is read.

Per algorithm a, over candidate pairs (DREAM4: unordered pairs, max-symmetrised; E. coli:
TF -> gene, directed reading):
  p_a        = (rank from the top) / (N + 1)                        empirical p-value
  evidence_a = log f(z) - log phi(z), z = robust z of log(|score| + eps) over scored pairs
               (median / 1.4826 MAD), f = smoothed histogram density of z: a two-group
               local-fdr style likelihood ratio with a N(0, 1) null (assumes most pairs are non-edges)
IDEA 1   P1 Fisher: sum_a -2 log p_a     P2 Stouffer: sum_a Phi^-1(1 - p_a)
         P3 naive-Bayes evidence: sum_a evidence_a (treats algorithms as independent)
         P4 ACAT: mean_a tan((0.5 - p_a) pi)  (Liu & Xie 2020; ranking by the statistic)
IDEA 2   per algorithm: raw percentile R_a, R-GCN reconstruction percentile G_a
         C1 vote over mean(R_a, G_a)   C2 rank-average of mean(R_a, G_a)
         C5 ACAT over mean(R_a, G_a) as p-values
         C3 vote over max(R_a, G_a)    C4 rank-average of max(R_a, G_a)
Baselines: vote, flat rank-average, R-GCN pipeline. Vote = each algorithm's top k pairs
(k = 4,511 on E. coli, 100 on DREAM4), ties by mean rank.
R-GCN reconstructions: DREAM4 = package defaults (23 lists, coverage filter); E. coli = the
Dec 1 frozen degree-2 run (3 seeds, directed, TF list).
"""
import os, sys, json, hashlib, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from scipy.stats import rankdata, norm
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import average_precision_score, roc_auc_score
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."; os.makedirs(f"{EXP}/results", exist_ok=True)
DATA = "/home/claude/graphneuralnetwork/data"


def pct(v):
    return (rankdata(v) - 1) / (len(v) - 1)


def pval(v):
    return (len(v) - rankdata(v) + 1) / (len(v) + 1)


def evidence(v):
    a = np.abs(v); sc = a > 0
    out = np.full(len(v), np.nan)
    if sc.sum() < 100:
        return np.zeros(len(v))
    l = np.log(a[sc] + 1e-12)
    med = np.median(l); mad = 1.4826 * np.median(np.abs(l - med)) + 1e-12
    z = (l - med) / mad
    edges = np.linspace(z.min() - 1e-9, z.max() + 1e-9, 201)
    h, _ = np.histogram(z, edges, density=True)
    h = gaussian_filter1d(h, 2) + 1e-12
    b = np.clip(np.digitize(z, edges) - 1, 0, 199)
    ev = np.log(h[b]) - norm.logpdf(z)
    out[sc] = ev
    out[~sc] = np.nanmin(ev) if np.isfinite(np.nanmin(ev)) else 0
    return out


def cauchy_stat(p):
    """ACAT term tan((0.5 - p) pi); 1 / (p pi) for p < 1e-16, as in the ACAT R package"""
    p = np.asarray(p, np.float64)
    return np.where(p < 1e-16, 1 / (np.maximum(p, 1e-300) * np.pi), np.tan((0.5 - p) * np.pi))


def vote(rows, k):
    v = np.zeros(len(rows[0])); idx = np.arange(len(v))
    for r in rows:
        v[np.lexsort((idx, -r))[:k]] += 1
    return v + 1e-3 * np.mean([pct(r) for r in rows], 0)


def all_scores(raw, recon, k, pipeline):
    P = {}
    R = [pct(r) for r in raw]
    P["vote"] = vote(raw, k); P["flat rank-average"] = np.mean(R, 0); P["R-GCN pipeline"] = pipeline
    P["P1 Fisher"] = np.sum([-2 * np.log(pval(r)) for r in raw], 0)
    P["P2 Stouffer"] = np.sum([norm.isf(pval(r)) for r in raw], 0)
    P["P4 ACAT (Cauchy combination)"] = np.mean([cauchy_stat(pval(r)) for r in raw], 0)
    P["P3 naive-Bayes evidence"] = np.sum([evidence(r) for r in raw], 0)
    G = [pct(g) for g in recon]
    mean_ = [(a + b) / 2 for a, b in zip(R, G)]; max_ = [np.maximum(a, b) for a, b in zip(R, G)]
    P["C1 vote over mean(raw, R-GCN)"] = vote(mean_, k); P["C2 rank-average of mean(raw, R-GCN)"] = np.mean(mean_, 0)
    P["C5 ACAT of mean(raw, R-GCN)"] = np.mean([cauchy_stat(pval(r)) for r in mean_], 0)
    P["C3 vote over max(raw, R-GCN)"] = vote(max_, k); P["C4 rank-average of max(raw, R-GCN)"] = np.mean(max_, 0)
    return {k_: np.asarray(v, np.float32) for k_, v in P.items()}


rows, sha = [], {}
# ------------------------------------------------ DREAM4 ------------------------------------------------
from multigcn import MultiGCN
from multigcn.evaluation.metrics import load_gold_standard
for net in range(1, 6):
    L = f"/home/claude/dream5/dream4/net{net}"
    algs = sorted(f[4:-4] for f in os.listdir(L) if f.startswith("GRN_"))
    m = MultiGCN(methods=algs, verbose=False, allow_slow=True, output_dir=f"/home/claude/dream5/pv_net{net}")
    m.load(L, expression_file=f"{DATA}/Database.DREAM4/EXP/dream4_100_0{net}_exp.csv")
    pipe = m.fit_predict()
    keep = list(m.reconstructions)
    n = len(m.genes); iu = np.triu_indices(n, 1)
    sym = lambda M: np.maximum(M, M.T)[iu]
    raw = [sym(m.matrices[a]) for a in keep]
    rec = [sym(m.reconstructions[a]["joint"][0]) for a in keep]
    P = all_scores(raw, rec, n, sym(pipe))
    sha.update({f"dream4_net{net}|{k}": hashlib.sha256(v.tobytes()).hexdigest() for k, v in P.items()})
    G = load_gold_standard(f"{DATA}/Database.DREAM4/GS/dream4_100_0{net}_gs.csv", m.genes)
    y = sym(G) > 0                                           # frozen above; gold standard read here
    for k, v in P.items():
        rows.append(dict(data=f"DREAM4 net{net}", method=k, aupr=average_precision_score(y, v), auroc=roc_auc_score(y, v)))
    print(f"DREAM4 net{net}: {len(keep)} algorithms", flush=True)

# ------------------------------------------------ E. coli ------------------------------------------------
CTX = "/home/claude/dream5/ctx"
gm = json.load(open("/home/claude/graphneuralnetwork/MultiGCN/experiments/ecoli_context_density_2026-12/results/graphs_manifest.json"))
n = gm["n_genes"]
c = np.load(f"{CTX}/candidates.npz"); I, J = c["I"].astype(np.int64), c["J"].astype(np.int64)
S = np.load(f"{CTX}/scores.npy")
rec = sum(np.load(f"{CTX}/full/ctx2_tgt2_seed{s}.npy").astype(np.float64) for s in (0, 1, 2)) / 3
pipe = np.load(f"{CTX}/full/frozen_predictions.npz")["ctx2_tgt2__ensemble__pipeline"]
P = all_scores(list(S), list(rec), 4511, pipe); del rec
sha.update({f"ecoli|{k}": hashlib.sha256(v.tobytes()).hexdigest() for k, v in P.items()})
json.dump(sha, open(f"{EXP}/results/frozen_sha256.json", "w"), indent=1)
R_ = f"{DATA}/e_coli/DREAM5_network_inference_challenge/Network3"
genes = list(pd.read_csv(f"{R_}/input data/net3_exp_for_geneci.csv", index_col=0, usecols=[0]).index)
gp = {x: i for i, x in enumerate(genes)}
gs = pd.read_csv(f"{R_}/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv", sep="\t", header=None)
gs = gs[gs[0].isin(gp) & gs[1].isin(gp)]
Lx = pd.Series(np.arange(len(I)), index=I * n + J).reindex(gs[0].map(gp).to_numpy() * n + gs[1].map(gp).to_numpy()).to_numpy().astype(np.int64)
y = gs[2].to_numpy().astype(int)
for k, v in P.items():
    o = np.lexsort((Lx, -v[Lx]))[:1000]
    rows.append(dict(data="E. coli", method=k, aupr=average_precision_score(y, v[Lx]), auroc=roc_auc_score(y, v[Lx]), TP_at_1000=int(y[o].sum())))
df = pd.DataFrame(rows); df.to_csv(f"{EXP}/results/scores.csv", index=False)
d4 = df[df.data.str.startswith("DREAM4")].pivot_table(index="method", columns="data", values="aupr", sort=False)
d4["DREAM4 mean"] = d4.mean(1)
ec = df[df.data == "E. coli"].set_index("method")[["aupr", "auroc", "TP_at_1000"]].add_prefix("E. coli ")
pd.set_option("display.width", 220)
print(pd.concat([d4, ec], axis=1).round(4).to_string())
