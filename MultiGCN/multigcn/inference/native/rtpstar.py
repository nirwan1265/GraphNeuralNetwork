"""
RTP-STAR: Regression Tree Pipeline for Spatial, Temporal and Replicate data
(Clark N.M. et al.; distributed in TuxNet, Spurney R.J. et al. 2020, Plant J
101:716-730; MIT License, Copyright (c) 2019 Natalie Clark).

Ported from the MATLAB in TuxNet-MATLAB/RTP-STAR (RTPSTAR_MAIN.m,
regression_tree_pipeline.m, run_regressiontree.m, clustering.m). One round:

  1. Cluster genes: k-means on each gene's z-scored profile, the number of
     clusters chosen by the silhouette over floor(n/10) +- 5 (clustering.m).
  2. In every cluster with a regulator, GENIE3 random forest (max_features =
     sqrt) with the cluster's regulators as inputs. Keep the strongest edges:
     0.5 n, 1.5 n or 2 n of them for a cluster of n genes when regulators are
     < 25%, 25-50% or >= 50% of it (1 for n <= 2, 5 for n = 3).
  3. The regulator(s) with the most kept out-edges is the cluster hub. GENIE3
     is run once more on the hubs alone, with the same edge rule, to connect
     the clusters (connecthubs).
  4. Repeat with fresh random clusterings; an edge's weight is the share of
     rounds that kept it (RTPSTAR_MAIN.m).

Output for MultiGCN: weight = share of rounds, ties broken by the mean GENIE3
importance (a full ranking instead of the MATLAB's cut at maxprop = 0.33).
Only pairs that land in the same cluster, or are hubs, are ever scored, so
most pairs score 0.

Differences, for cost: 1,000 trees per forest (MATLAB 10,000) and 10 rounds
(MATLAB default 1; TuxNet users often run more) - both are parameters.
Above 2,000 genes the silhouette is computed on a 2,000-gene sample.
Clustering uses the expression data itself (TuxNet can take separate spatial
data). The time-course step only colours edges as activation / repression,
which does not change the ranking, so it is not ported.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def _n_keep(n: int, n_tf: int, edge_number) -> int:
    if n <= 2:
        return 1
    if n == 3:
        return 5
    r = n_tf / n
    f = edge_number[0] if r < 0.25 else edge_number[1] if r < 0.5 else edge_number[2]
    return int(np.floor(f * n))


def _genie3_block(Xz, genes, is_tf, n_trees, rng):
    """GENIE3 (RF, sqrt) on a gene subset. Returns W[len(genes), len(genes)],
    W[regulator, target] = mean unnormalised impurity decrease (as genie3.m)."""
    from sklearn.ensemble import RandomForestRegressor
    m = len(genes)
    W = np.zeros((m, m))
    tf_local = np.flatnonzero(is_tf)
    for t in range(m):
        inputs = tf_local[tf_local != t]
        if len(inputs) == 0:
            continue
        y = Xz[:, genes[t]]
        rf = RandomForestRegressor(n_estimators=n_trees, max_features="sqrt",
                                   random_state=int(rng.integers(2**31 - 1)), n_jobs=1)
        rf.fit(Xz[:, genes[inputs]], y)
        imp = np.mean([e.tree_.compute_feature_importances(normalize=False)
                       for e in rf.estimators_], axis=0)
        W[inputs, t] = imp
    return W


def _keep(W, n_genes, n_tf, edge_number):
    """run_regressiontree.m: threshold at the numtokeep-th strongest edge."""
    w = np.sort(W[W > 0])[::-1]
    if len(w) == 0:
        return np.zeros_like(W, bool), []
    k = _n_keep(n_genes, n_tf, edge_number)
    thr = 0.0 if k > len(w) else w[k - 1]
    K = (W >= thr) & (W > 0)
    out = K.sum(1)
    hubs = list(np.flatnonzero(out == out.max())) if out.max() > 0 else []
    return K, hubs


def _clusters(Z, rng, max_sil_genes=2000):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    n = Z.shape[0]
    kmax = int(np.floor(n / 10 + 5))
    kmin = int(np.floor(n / 10)) if np.floor(n / 10) <= 5 else int(np.floor(n / 10 - 5))
    if kmin > kmax:
        kmin = max(1, kmax - 10)
    ks = [k for k in range(max(2, kmin), min(kmax, n - 1) + 1)]
    if not ks:
        return np.zeros(n, int)
    best, best_s = None, -np.inf
    sample = None
    if n > max_sil_genes:
        sample = rng.choice(n, max_sil_genes, replace=False)
    for k in ks:
        lab = KMeans(k, n_init=1, random_state=int(rng.integers(2**31 - 1))).fit_predict(Z)
        if len(np.unique(lab)) < 2:
            continue
        idx = sample if sample is not None else slice(None)
        s = silhouette_score(Z[idx], lab[idx], metric="sqeuclidean")
        if s > best_s:
            best, best_s = lab, s
    return best if best is not None else np.zeros(n, int)


def rtpstar(X: np.ndarray, regulators: Optional[Sequence[int]] = None, iterations: int = 10,
            n_trees: int = 1000, connect_hubs: bool = True, seed: int = 1,
            edge_number=(0.5, 1.5, 2.0), n_jobs: int = -1, **_) -> np.ndarray:
    """X: samples x genes. Returns S[regulator, target]."""
    from joblib import Parallel, delayed
    n = X.shape[1]
    Xz = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)      # genie3.m: unit variance
    Z = Xz.T                                                           # genes x samples, z-scored
    is_tf = np.ones(n, bool) if regulators is None or not len(regulators) else np.isin(np.arange(n), regulators)
    rng = np.random.default_rng(seed)
    count = np.zeros((n, n))
    wsum = np.zeros((n, n))

    def run_block(genes, sub_seed):
        g = np.asarray(genes)
        if len(g) < 2 or not is_tf[g].any():
            return g, None, []
        W = _genie3_block(Xz, g, is_tf[g], n_trees, np.random.default_rng(sub_seed))
        K, hubs = _keep(W, len(g), int(is_tf[g].sum()), edge_number)
        return g, np.where(K, W, 0.0), [int(g[h]) for h in hubs]

    for it in range(iterations):
        lab = _clusters(Z, rng)
        blocks = [np.flatnonzero(lab == c) for c in np.unique(lab)]
        seeds = rng.integers(2**31 - 1, size=len(blocks) + 1)
        res = Parallel(n_jobs=n_jobs)(delayed(run_block)(b, s) for b, s in zip(blocks, seeds))
        kept = np.zeros((n, n))
        hubs = []
        for g, K, h in res:
            if K is not None:
                kept[np.ix_(g, g)] = np.maximum(kept[np.ix_(g, g)], K)
            hubs += h
        if connect_hubs and len(set(hubs)) > 1 and len(blocks) > 1:
            g, K, _ = run_block(sorted(set(hubs)), seeds[-1])
            if K is not None:
                kept[np.ix_(g, g)] = np.maximum(kept[np.ix_(g, g)], K)
        count += kept > 0
        wsum += kept

    S = count / iterations
    meanw = np.divide(wsum, count, out=np.zeros_like(wsum), where=count > 0)
    if meanw.max() > 0:
        S = S + 1e-3 * meanw / meanw.max()        # tie-break below one round (1/iterations)
    np.fill_diagonal(S, 0.0)
    return S
