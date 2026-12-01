"""
Network deconvolution (Feizi et al. 2013) and RENDOR (Yu et al. 2024) on DREAM4, label-free,
published defaults only: ND beta = 0.99, alpha = 1; RENDOR m = 4, eps = smallest positive value.
Ports of the reference code (Network-Deconvolution/R/ND.R, Wu-Lab/RENDOR/R/RENDOR.R); ND uses
|lambda_min| as in Feizi's original MATLAB. Both outputs are symmetric, so scoring is undirected
(as for every DREAM4 result so far).

D0 raw algorithms -> consensus | D1 denoise each algorithm -> consensus |
D2 consensus -> denoise | D3 R-GCN pipeline output -> denoise.
"""
import os, sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from scipy.stats import rankdata
from scipy.sparse.csgraph import connected_components
from multigcn import MultiGCN
from multigcn.config import Config
from multigcn.evaluation.metrics import load_gold_standard, ranking_metrics
from multigcn.fusion.combine import rank_average, agreement_weights, rank_vote

DATA = "/home/claude/graphneuralnetwork/data"
LISTS = "/home/claude/dream5/dream4"
OUT = os.path.dirname(os.path.abspath(__file__)) + "/../results"; os.makedirs(OUT, exist_ok=True)


def nd(mat, beta=0.99, alpha=1.0):
    mat = np.abs(np.asarray(mat, np.float64)).copy()
    lo, hi = mat.min(), mat.max()
    mat = (mat - lo) / (hi - lo)
    np.fill_diagonal(mat, 0)
    y = np.quantile(mat, 1 - alpha)
    th = np.where(mat >= y, mat, 0.0); th = (th + th.T) / 2
    D, U = np.linalg.eigh(th)
    lam_n, lam_p = abs(min(D.min(), 0)), abs(max(D.max(), 0))
    m = max(lam_p * (1 - beta) / beta, lam_n * (1 + beta) / beta)
    new1 = (U * (D / (D + m))) @ U.T
    non = th == 0
    m1 = (mat * non).max(); m2 = new1.min()
    new2 = new1 + max(m1 - m2, 0); new2[non] = mat[non]
    out = (new2 - new2.min()) / (new2.max() - new2.min())
    np.fill_diagonal(out, 0)
    return out


def rendor(mat, m=4.0):
    mat = np.abs(np.asarray(mat, np.float64)).copy()
    n = mat.shape[0]
    pos = mat[mat > 0]
    if pos.size == 0:
        return np.zeros((n, n))
    eps1 = eps2 = pos.min()
    mat = (mat + mat.T) / 2; np.fill_diagonal(mat, 0)
    ncomp, lab = connected_components(mat > 0, directed=False)
    out = np.zeros((n, n))
    for c in range(ncomp):
        idx = np.flatnonzero(lab == c)
        if len(idx) == 1:
            continue
        S = mat[np.ix_(idx, idx)]
        S = (S - S.min()) / (S.max() - S.min()) + eps1 + eps2 * np.eye(len(idx))
        P1 = S / S.sum(1, keepdims=True)
        P2 = m * np.linalg.pinv((m - 1) * np.eye(len(idx)) + P1) @ P1
        P2 = P2 - np.minimum(P2.min(1, keepdims=True), 0)
        P2 = P2 / P2.sum(1, keepdims=True)
        new = np.diag(S.sum(1)) @ P2
        new = (new - new.min()) / (new.max() - new.min())
        out[np.ix_(idx, idx)] = new + new.T
    np.fill_diagonal(out, 0)
    return out


DEN = {"none": lambda M: M, "ND": nd, "RENDOR": rendor}
rows = []
for net in (1, 2):
    expr = f"{DATA}/Database.DREAM4/EXP/dream4_100_0{net}_exp.csv"
    algs = sorted(f[4:-4] for f in os.listdir(f"{LISTS}/net{net}") if f.startswith("GRN_"))
    m = MultiGCN(methods=algs, verbose=False, allow_slow=True, output_dir=f"/home/claude/dream5/den_net{net}")
    m.load(f"{LISTS}/net{net}", expression_file=expr)
    genes = m.genes
    mats = {}
    for a, M in m.matrices.items():                      # same coverage rule as the pipeline (10%)
        U = np.triu(np.maximum(M, M.T), 1)
        if np.count_nonzero(U) / (len(genes) * (len(genes) - 1) / 2) >= 0.10:
            mats[a] = M
    G = load_gold_standard(f"{DATA}/Database.DREAM4/GS/dream4_100_0{net}_gs.csv", genes)
    score = lambda S: ranking_metrics(S, G, undirected=True)
    def add(cfg, method, S):
        r = score(S); rows.append(dict(net=net, config=cfg, method=method, aupr=r["aupr"], auroc=r["auroc"]))
    # R-GCN pipeline (package defaults) on the same algorithms
    mg = MultiGCN(methods=algs, verbose=False, allow_slow=True, output_dir=f"/home/claude/dream5/den_net{net}")
    mg.genes, mg.matrices = genes, dict(mats)
    rgcn = mg.fit_predict()
    for dn, f in DEN.items():
        D = {a: f(M) for a, M in mats.items()}                       # D1 (or D0 when dn == none)
        cfg = "D0 raw" if dn == "none" else f"D1 {dn} each algorithm"
        for a, M in D.items():
            add(cfg, f"single {a}", M)
        add(cfg, "vote", rank_vote(D, 1.0))
        add(cfg, "flat rank-average", rank_average(D, None))
        add(cfg, "agreement rank-average", rank_average(D, agreement_weights(D)))
        if dn != "none":                                              # D2, D3
            add(f"D2 consensus then {dn}", "vote", f(rank_vote(mats, 1.0)))
            add(f"D2 consensus then {dn}", "flat rank-average", f(rank_average(mats, None)))
            add(f"D2 consensus then {dn}", "agreement rank-average", f(rank_average(mats, agreement_weights(mats))))
            add(f"D3 R-GCN then {dn}", "R-GCN pipeline", f(rgcn))
        else:
            add(cfg, "R-GCN pipeline", rgcn)
    print(f"net{net}: {len(mats)} algorithms", flush=True)
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/denoise_dream4_nets12.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 300)
cons = df[~df.method.str.startswith("single")]
print(cons.pivot_table(index=["config", "method"], columns="net", values="aupr").round(4).to_string())
sg = df[df.method.str.startswith("single")].pivot_table(index="method", columns=["config", "net"], values="aupr")
print(sg.round(3).to_string())
