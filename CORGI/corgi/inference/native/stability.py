"""
Stability-selection regression (TIGRESS, Haury et al. 2012) and ANOVA-based
dependence (in the spirit of ANOVerence, Kueffner et al. 2012).

TIGRESS_LITE keeps TIGRESS's scoring but makes it fast enough for thousands of
genes: the random sample halves are shared by every target, so each half's
standardised Gram matrix X'X and cross-products X'Y are computed once and LARS
runs on them directly (sklearn's lars_path_gram) instead of on the data.
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed


def _std(A):
    return (A - A.mean(0)) / (A.std(0) + 1e-12)


def _tigress_targets(G_list, XY_list, n_half, targets, regs, n_steps, alpha, seed):
    from sklearn.linear_model import lars_path_gram
    rng = np.random.default_rng(seed)
    R = len(regs)
    pos = {g: k for k, g in enumerate(regs)}
    out = np.zeros((len(targets), R))
    for t_k, j in enumerate(targets):
        keep = np.array([k for k in range(R) if regs[k] != j]) if j in pos else np.arange(R)
        freq = np.zeros((n_steps, len(keep)))
        runs = 0
        for G, XY in zip(G_list, XY_list):
            w = rng.uniform(alpha, 1.0, len(keep))            # randomised lasso weights
            Gw = G[np.ix_(keep, keep)] * np.outer(w, w)
            xy = XY[keep, t_k] * w
            _, active, _ = lars_path_gram(xy, Gw, n_samples=n_half, max_iter=n_steps,
                                          method="lar")
            for step, k in enumerate(active[:n_steps]):
                freq[step:, k] += 1                          # selected within first l steps
            runs += 1
        out[t_k, keep] = (freq / runs).mean(0)               # TIGRESS "area" score
    return out


def tigress_lite(X: np.ndarray, n_runs: int = 50, n_steps: int = 5, alpha: float = 0.2,
                 seed: int = 777, n_jobs: int = -1, regulators=None, **_) -> np.ndarray:
    """
    For every target, LARS on randomly reweighted predictors (weights in
    [alpha, 1]) over n_runs random sample halves (n_runs / 2 splits, both
    halves used); score = mean over steps 1..n_steps of the fraction of runs in
    which the regulator entered within that many steps.
    """
    N, p = X.shape
    regs = np.arange(p) if regulators is None else np.asarray(regulators)
    rng = np.random.default_rng(seed)
    half = N // 2
    G_list, XY_all = [], []
    for _ in range(max(1, n_runs // 2)):
        perm = rng.permutation(N)
        for idx in (perm[:half], perm[half:2 * half]):
            Z = _std(X[idx])
            Zr = Z[:, regs]
            G_list.append(Zr.T @ Zr)
            XY_all.append(Zr.T @ Z)                          # regs x all targets
    chunks = [c for c in np.array_split(np.arange(p), max(1, min(p, 64))) if len(c)]
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_tigress_targets)(G_list, [XY[:, c] for XY in XY_all], half, c, regs,
                                  n_steps, alpha, int(rng.integers(1 << 31)))
        for c in chunks)
    S = np.zeros((p, p))
    S[np.ix_(regs, np.concatenate(chunks))] = np.vstack(parts).T
    np.fill_diagonal(S, 0.0)
    return S


def anova_eta(X: np.ndarray, n_bins: int = 0, regulators=None, **_) -> np.ndarray:
    """
    eta^2 (correlation ratio) of each gene's expression grouped by a
    regulator's expression level: the regulator is cut into n_bins
    equal-frequency bins (0 = N^(1/3)), and eta^2 = between-bin sum of squares
    / total sum of squares. Captures non-linear (threshold, saturating)
    dependence that correlation misses. Row = regulator, column = target.
    """
    N, p = X.shape
    regs = np.arange(p) if regulators is None else np.asarray(regulators)
    B = n_bins if n_bins > 0 else max(2, int(round(N ** (1 / 3))))
    Xc = X - X.mean(0)
    ss_tot = (Xc ** 2).sum(0) + 1e-12
    S = np.zeros((p, p))
    for i in regs:
        ranks = np.argsort(np.argsort(X[:, i], kind="stable"), kind="stable")
        bins = np.minimum(ranks * B // N, B - 1)
        O = np.zeros((N, B)); O[np.arange(N), bins] = 1.0
        cnt = O.sum(0)
        means = (O.T @ Xc) / np.maximum(cnt, 1)[:, None]     # bins x genes
        S[i] = (cnt[:, None] * means ** 2).sum(0) / ss_tot
    np.fill_diagonal(S, 0.0)
    return S
