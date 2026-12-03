"""
Model-variant experiments on DREAM4 100-gene networks 1-5, 23 algorithms.

    python exp_variants.py <config> [seeds...]

configs
  binary_k8         current model: binary graph (A+I pattern), 3-layer GCN
  weighted_k8       same graph, edge confidence passed to every GCNConv
  weighted_natural  every pair with score >= 0.2 kept (algorithm's own density)
  appnp_k8          weighted graph, APPNP encoder: hop k weighted alpha(1-alpha)^k
  controls          no-GCN rank-average + Katz on each algorithm's graph (seed-free)

k8 = top 8 neighbours per gene on average (global top_x = 8 / (n - 1)).
Fusion = min-max each reconstruction, average (production). Scoring: undirected,
truth and prediction both symmetrised.
"""
import os, sys, time, random, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.nn import BatchNorm1d, Linear
from torch_geometric.nn import GCNConv, GAE, APPNP
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score
torch.set_num_threads(1)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "/home/claude/graphneuralnetwork/data"
ALGS = ("ARACNE,BC3NET,C3NET,CLR,GENIE3_ET,GENIE3_RF,GRNBOOST2,INFERELATOR,KBOOST,LEAP,"
        "MEOMI,MRNET,MRNETB,NONLINEARODES,PCIT,TIGRESS,"
        "PEARSON,WGCNA,GLASSO,ELASTICNET,PLSNET,PIDC_UC,PUC_UC").split(",")
EMBED, EPOCHS, DEGREE, NATURAL_CUT = 16, 300, 8, 0.2


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def find(net, alg):
    for p in (f"{HERE}/lists/net{net}/GRN_{alg}.csv",
              f"{REPO}/inferred_networks/dream4_100_0{net}_exp/lists/GRN_{alg}.csv"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{alg} net{net}")


def load_list(path, idx, n):
    df = pd.read_csv(path, header=None, names=["s", "t", "w"])
    df = df[df.s.isin(idx) & df.t.isin(idx)]
    m = np.zeros((n, n)); m[df.s.map(idx), df.t.map(idx)] = df.w.values
    return m


def score(pred, gs):
    n = gs.shape[0]; tri = np.triu_indices(n, 1)
    t = np.maximum(gs, gs.T)[tri]; p = np.maximum(pred, pred.T)[tri]
    return average_precision_score(t, p), roc_auc_score(t, p)


def rank01(v):
    return (rankdata(v, method="average") - 1) / max(len(v) - 1, 1)


# ------------------------------------------------------------------ graphs

def build_graph(m, mode):
    """Symmetric weighted adjacency W (zeros = no edge), rank weights in [0.1, 1]."""
    n = m.shape[0]; s = np.maximum(m, m.T); tri = np.triu_indices(n, 1); sc = s[tri]
    if mode == "k8":
        k = max(1, int(round(DEGREE * n / 2)))          # n*deg/2 undirected edges
        keep = np.argsort(sc)[::-1][:k]
        keep = keep[sc[keep] > 0]
    elif mode == "natural":
        keep = np.flatnonzero(sc >= NATURAL_CUT)
        if len(keep) == 0:
            keep = np.argsort(sc)[::-1][:n]
    W = np.zeros((n, n))
    W[tri[0][keep], tri[1][keep]] = 0.1 + 0.9 * rank01(sc[keep])
    return W + W.T


def to_pyg(W, weighted):
    """edge_index over A + I (production pattern); weights only if weighted."""
    n = W.shape[0]
    A = W.copy(); np.fill_diagonal(A, 1.0)
    r, c = np.nonzero(A)
    ei = torch.tensor(np.vstack([r, c]), dtype=torch.long)
    ew = torch.tensor(A[r, c], dtype=torch.float) if weighted else None
    return ei, ew


# ------------------------------------------------------------------ models

class GCN3(torch.nn.Module):
    """Production encoder; forwards edge weights when given."""
    def __init__(s, n, h=16, o=16, p=0.01):
        super().__init__()
        s.c1 = GCNConv(n, 2*h); s.c2 = GCNConv(2*h, 2*h); s.c3 = GCNConv(2*h, o)
        s.bn = BatchNorm1d(2*h); s.dp = torch.nn.Dropout(p)
    def forward(s, x, e, w=None):
        x1 = F.relu(s.c1(x, e, w)); x2 = F.relu(s.bn(s.c2(x1, e, w)))
        x2 = s.dp(x2) + x1
        return F.relu(s.c3(x2, e, w))


class APPNPEnc(torch.nn.Module):
    """
    Predict-then-propagate (Gasteiger et al. 2019). A 2-layer MLP gives each gene
    a 16-d vector; APPNP then mixes in neighbours with hop k weighted
    alpha * (1 - alpha)^k, so near neighbours count most and far ones fade out.
    K = 10 hops, alpha = 0.1.
    """
    def __init__(s, n, h=16, o=16, K=10, alpha=0.1, p=0.01):
        super().__init__()
        s.l1 = Linear(n, 2*h); s.l2 = Linear(2*h, o); s.dp = torch.nn.Dropout(p)
        s.prop = APPNP(K=K, alpha=alpha)
    def forward(s, x, e, w=None):
        z = s.l2(s.dp(F.relu(s.l1(x))))
        return s.prop(z, e, w)


class Bil(torch.nn.Module):
    def __init__(s, d): super().__init__(); s.W = torch.nn.Parameter(torch.eye(d) + 0.01*torch.randn(d, d))
    def forward(s, z, e, sigmoid=True):
        v = torch.sum((z[e[0]] @ s.W) * z[e[1]], -1); return torch.sigmoid(v) if sigmoid else v
    def forward_all(s, z, sigmoid=True):
        v = (z @ s.W) @ z.t(); return torch.sigmoid(v) if sigmoid else v


class Dist(torch.nn.Module):
    def forward(s, z, e, sigmoid=True):
        v = -((z[e[0]] - z[e[1]])**2).sum(-1); return torch.sigmoid(v) if sigmoid else v
    def forward_all(s, z, sigmoid=True):
        v = -(torch.cdist(z, z)**2); return torch.sigmoid(v) if sigmoid else v


def train(enc_cls, dec, ei, ew, n):
    m = GAE(enc_cls(n), dec)
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=1e-8)
    x = torch.eye(n); m.train()
    for _ in range(EPOCHS):
        opt.zero_grad(); z = m.encoder(x, ei, ew)
        m.recon_loss(z, ei).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        r = m.decoder.forward_all(m.encoder(x, ei, ew)).numpy()
    return (r - r.min()) / (r.max() - r.min() + 1e-12)


def katz(W):
    """Sum over walk lengths k of beta^k W^k, beta = 0.5 / spectral radius."""
    lam = np.max(np.abs(np.linalg.eigvalsh(W)))
    beta = 0.5 / lam if lam > 0 else 0.0
    n = W.shape[0]
    return np.linalg.inv(np.eye(n) - beta * W) - np.eye(n)


def minmax(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-12)


CONFIGS = {
    "binary_k8": (GCN3, "k8", False),
    "weighted_k8": (GCN3, "k8", True),
    "weighted_natural": (GCN3, "natural", True),
    "appnp_k8": (APPNPEnc, "k8", True),
}


def load_net(net):
    gsdf = pd.read_csv(f"{REPO}/Database.DREAM4/GS/dream4_100_0{net}_gs.csv", index_col=0)
    genes = list(gsdf.index); n = len(genes); idx = {g: i for i, g in enumerate(genes)}
    gs = (gsdf.loc[genes, genes].values > 0).astype(int)
    return gs, n, {a: load_list(find(net, a), idx, n) for a in ALGS}


if __name__ == "__main__":
    cfg = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]] or [0, 1, 2]
    rows = []
    for net in range(1, 6):
        gs, n, mats = load_net(net)
        if cfg == "controls":
            ra = np.mean([rank01(np.maximum(m, m.T).ravel()).reshape(n, n) for m in mats.values()], 0)
            rows.append(dict(config="no_gcn_rankavg", net=net, seed=-1, **dict(zip(["aupr", "auroc"], score(ra, gs)))))
            for mode in ("k8", "natural"):
                Ws = [build_graph(m, mode) for m in mats.values()]
                k = np.mean([minmax(katz(W)) for W in Ws], 0)
                rows.append(dict(config=f"katz_{mode}", net=net, seed=-1, **dict(zip(["aupr", "auroc"], score(k, gs)))))
                dens = np.mean([(W > 0).sum() / (n * (n - 1)) for W in Ws])
                rows[-1]["mean_density"] = dens
            print(f"[controls] net{net} done", flush=True)
            continue
        enc, mode, weighted = CONFIGS[cfg]
        graphs = [to_pyg(build_graph(m, mode), weighted) for m in mats.values()]
        for seed in seeds:
            set_seed(seed); t0 = time.time(); recons = []
            for ei, ew in graphs:
                recons += [train(enc, Bil(EMBED), ei, ew, n), train(enc, Dist(), ei, ew, n)]
            ap, roc = score(np.mean(recons, 0), gs)
            rows.append(dict(config=cfg, net=net, seed=seed, aupr=ap, auroc=roc))
            print(f"[{cfg}] net{net} seed{seed}: AUPR {ap:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(f"{HERE}/var_{cfg}.csv", index=False)
    print(f"[{cfg}] DONE", flush=True)
