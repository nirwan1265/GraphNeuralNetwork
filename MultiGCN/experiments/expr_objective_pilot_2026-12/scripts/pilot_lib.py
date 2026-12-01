"""
Shared code for the expression-prediction pilot (spec: "MultiGCN: expression-
prediction objective - design spec for review", Dec 1 2026). No gold standard
is read anywhere in this module.
"""
import os, sys, time, json, hashlib, resource, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
import torch
torch.set_num_threads(2)

DATA = "/home/claude/graphneuralnetwork/data"
EC = f"{DATA}/e_coli/DREAM5_network_inference_challenge/Network3/input data"
UNDIRECTED = {"PEARSON", "WGCNA", "GLASSO"}           # symmetric outputs; the rest are directed


# ------------------------------------------------------------------ data
def load_dataset(name):
    """-> X (genes x samples DataFrame), groups (array per sample), tf (gene indices or None), tf_file"""
    if name == "dream4_net1":
        X = pd.read_csv(f"{DATA}/Database.DREAM4/EXP/dream4_100_01_exp.csv", index_col=0)
        groups = np.array([int(c.split(".")[1]) for c in X.columns])     # time course number
        return X, groups, None, None
    if name == "ecoli":
        X = pd.read_csv(f"{EC}/net3_exp_for_geneci.csv", index_col=0)
        X.index = [str(g).strip() for g in X.index]
        feat = pd.read_csv(f"{EC}/net3_chip_features.tsv", sep="\t")
        assert len(feat) == X.shape[1]
        groups = feat["#Experiment"].to_numpy()                        # cond k = row k
        pos = {g: i for i, g in enumerate(X.index)}
        tf_file = f"{EC}/net3_transcription_factors.tsv"
        tf = np.array(sorted({pos[t.strip()] for t in open(tf_file) if t.strip() in pos}))
        return X, groups, tf, tf_file
    raise ValueError(name)


def grouped_split(groups, n_folds, fold, seed):
    """Sample indices (train, test) for one fold; whole groups go to one side."""
    ug = np.unique(groups)
    perm = np.random.default_rng(seed).permutation(ug)
    test_groups = np.array_split(perm, n_folds)[fold]
    test = np.flatnonzero(np.isin(groups, test_groups))
    train = np.flatnonzero(~np.isin(groups, test_groups))
    assert not set(train) & set(test)
    return train, test


def null_permute(X, groups, seed):
    """Per gene, permute whole groups among groups of the same size (time order kept).
    Samples in unique-size groups are dropped. -> (X_null, kept sample indices)."""
    rng = np.random.default_rng(seed)
    sizes = pd.Series(groups).groupby(groups).size()
    shared = sizes[sizes.map(sizes.value_counts()) > 1]
    keep = np.flatnonzero(np.isin(groups, shared.index))
    V = X.to_numpy()[:, keep].copy(); g = groups[keep]
    out = np.empty_like(V)
    members = {k: np.flatnonzero(g == k) for k in np.unique(g)}          # in file (time) order
    by_size = {}
    for k, idx in members.items():
        by_size.setdefault(len(idx), []).append(k)
    for gi in range(V.shape[0]):
        for size, ks in by_size.items():
            src = rng.permutation(ks)
            for dst_k, src_k in zip(ks, src):
                out[gi, members[dst_k]] = V[gi, members[src_k]]
    return pd.DataFrame(out, index=X.index, columns=X.columns[keep]), keep


# ------------------------------------------------------------------ inference
def run_algorithms(Xsub, algs, out_dir, tf_file=None, timings=None):
    """Run each algorithm on Xsub (genes x samples) alone; returns {alg: seconds}."""
    from multigcn import MultiGCN
    os.makedirs(out_dir, exist_ok=True)
    ef = f"{out_dir}/expr.csv"; Xsub.to_csv(ef)
    secs = {}
    for a in algs:
        dst = f"{out_dir}/lists/GRN_{a}.csv"
        if os.path.exists(dst):
            continue
        t0 = time.time()
        m = MultiGCN(methods=[a], verbose=False, allow_slow=True, output_dir=out_dir)
        m.infer(ef, regulators=tf_file, skip_failures=False)
        secs[a] = time.time() - t0
        print(f"    {a:<13} {secs[a]:7.1f} s", flush=True)
    if timings is not None:
        timings.update(secs)
    return secs


def edge_features(list_dir, genes, algs, src, dst):
    """Within-algorithm percentiles of each algorithm's score for pairs src -> dst."""
    from scipy.stats import rankdata
    from multigcn.data.loaders import load_edge_list
    F = np.zeros((len(src), len(algs)), np.float32)
    raw = {}
    for k, a in enumerate(algs):
        M = load_edge_list(f"{list_dir}/GRN_{a}.csv", genes)
        v = np.maximum(M[src, dst], M[dst, src]) if a in UNDIRECTED else M[src, dst]
        F[:, k] = (rankdata(v) - 1) / (len(v) - 1)
        raw[a] = v.astype(np.float32)
    return F, raw


# ------------------------------------------------------------------ model
def standardise(X, train_idx):
    mu = X[:, train_idx].mean(1, keepdims=True); sd = X[:, train_idx].std(1, keepdims=True) + 1e-8
    return (X - mu) / sd


class CoefNet(torch.nn.Module):
    """a_ij = w2 . relu(We e_ij + Wi h_i + Wj h_j + b1) + b2  (factorised first layer:
    no 1.5M x (A + 2d) concatenation is ever built)."""

    def __init__(self, n_feat, dim, hidden=32):
        super().__init__()
        self.We = torch.nn.Linear(n_feat, hidden)
        self.Wi = torch.nn.Linear(dim, hidden, bias=False) if dim else None
        self.Wj = torch.nn.Linear(dim, hidden, bias=False) if dim else None
        self.out = torch.nn.Linear(hidden, 1)
        torch.nn.init.normal_(self.out.weight, std=0.01); torch.nn.init.zeros_(self.out.bias)

    def forward(self, E, ti, gj, Hi=None, Hj=None):
        h = self.We(E)
        if self.Wi is not None:
            h = h + self.Wi(Hi)[ti] + self.Wj(Hj)[gj]
        return self.out(torch.relu(h)).squeeze(-1)


def build_graph(raw, algs, src, dst, n, k):
    """Each algorithm's top-k pairs (src -> dst) -> R-GCN edge_index / edge_type (forward r, reverse r+R)."""
    R = len(algs); s_, d_, t_ = [], [], []
    for r, a in enumerate(algs):
        v = raw[a]; top = np.lexsort((np.arange(len(v)), -v))[:k]
        s_ += [src[top], dst[top]]; d_ += [dst[top], src[top]]
        t_ += [np.full(k, r), np.full(k, r + R)]
    ei = torch.tensor(np.vstack([np.concatenate(s_), np.concatenate(d_)]), dtype=torch.long)
    return ei, torch.tensor(np.concatenate(t_), dtype=torch.long), 2 * R


def fit_arm(arm, Xz, train_idx, tf, F, src_t, dst_g, lam1, graph=None, dim=16,
            epochs=300, lr=0.01, seed=0):
    """Train one arm on training samples. Returns coefficient matrix C (T x n) and bias b (n)."""
    n = Xz.shape[0]; T = len(tf)
    Y = torch.tensor(Xz[:, train_idx], dtype=torch.float32)          # n x S
    XT = Y[tf]                                                        # T x S
    if arm == "A1":
        from sklearn.linear_model import ElasticNet
        C = np.zeros((T, n), np.float32); b = np.zeros(n, np.float32)
        Xs = Xz[tf][:, train_idx].T                                   # S x T
        for j in range(n):
            cols = np.flatnonzero(tf != j)
            m = ElasticNet(alpha=lam1, l1_ratio=0.5, max_iter=2000).fit(Xs[:, cols], Xz[j, train_idx])
            C[cols, j] = m.coef_; b[j] = m.intercept_
        return C, b, {}
    torch.manual_seed(seed); np.random.seed(seed)
    from multigcn.models.relational import JointEncoder
    net = CoefNet(F.shape[1], 0 if arm == "A2" else dim)
    params = list(net.parameters())
    Hreg = Htgt = enc = None
    if arm == "A2b":
        Hreg = torch.nn.Parameter(torch.randn(n, dim) * 0.1); Htgt = torch.nn.Parameter(torch.randn(n, dim) * 0.1)
        params += [Hreg, Htgt]
    if arm == "A3":
        ei, et, nrel = graph
        enc = JointEncoder(n, nrel, dim, 8, 0.01, n_roles=2); params += list(enc.parameters())
    bias = torch.nn.Parameter(torch.zeros(n, 1)); params.append(bias)
    opt = torch.optim.Adam(params, lr=lr)
    Ft = torch.tensor(F); ti = torch.tensor(src_t); gj = torch.tensor(dst_g)
    hist = []
    for ep in range(epochs):
        opt.zero_grad()
        if arm == "A3":
            z = enc(None, ei, et); Hreg, Htgt = z[:, :dim], z[:, dim:]
        a = net(Ft, ti, gj, None if Hreg is None else Hreg[tf], Htgt)
        C = torch.zeros(T, n).index_put((ti, gj), a)                  # self pairs stay 0
        pred = C.t() @ XT + bias
        mse = ((pred - Y) ** 2).mean()
        loss = mse + lam1 * a.abs().mean() + 0.1 * lam1 * (a ** 2).mean()
        loss.backward(); opt.step()
        if ep % 50 == 0 or ep == epochs - 1:
            hist.append((ep, mse.item(), a.abs().mean().item()))
    with torch.no_grad():
        if arm == "A3":
            z = enc(None, ei, et); Hreg, Htgt = z[:, :dim], z[:, dim:]
        a = net(Ft, ti, gj, None if Hreg is None else Hreg[tf], Htgt)
        C = torch.zeros(T, n).index_put((ti, gj), a).numpy()
    return C, bias.detach().numpy().ravel(), {"history": hist}


def r2_vs_train_mean(Xz, idx, tf, C, b):
    """Per-gene R^2 on samples idx against predicting the training mean (0 after z-scoring)."""
    Y = Xz[:, idx]; P = C.T @ Xz[tf][:, idx] + b[:, None]
    return 1 - ((Y - P) ** 2).sum(1) / ((Y ** 2).sum(1) + 1e-12)


def ablation_importance(Xz, idx, tf, C, b):
    """Delta_ij = 2 a_ij mean(r_j x_i) + a_ij^2 mean(x_i^2) on samples idx (T x n)."""
    Y = Xz[:, idx]; XT = Xz[tf][:, idx]; Rz = Y - (C.T @ XT + b[:, None])
    S = len(idx)
    return 2 * C * (XT @ Rz.T / S) + C ** 2 * (XT ** 2).mean(1, keepdims=True)


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
