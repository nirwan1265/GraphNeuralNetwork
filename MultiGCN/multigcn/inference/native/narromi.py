"""
NARROMI: noise and redundancy reduction by recursive optimisation and mutual
information (Zhang X. et al. 2013, Bioinformatics 29(1):106-113).

Ported from the authors' MATLAB (narromi.m, as distributed with GENECI,
components/infer_network/NARROMI). Per target gene y:

  1. MI(y, x_j) with every candidate regulator (Gaussian, |MI|, inf -> 10).
  2. Regulators with MI >= alpha (0.05) go into recursive optimisation:
     min ||y - X J||_1 + lamda ||J||_1   (lamda = 1; a linear program, as in
     LP_TGN), then refit on the regulators with |J| >= beta (0.05), until none
     falls below beta. A dropped regulator keeps its last coefficient.
  3. Regulatory strength = sign(v) (|v| t + MI (1 - t)), t = 0.6, where v is
     the optimisation coefficient (or the MI for regulators filtered in step 1).
  4. Significance (optional): the authors' z / normal-cdf combination of the
     two scores, kept for `significance=`.

Output: |strength| for every regulator -> target pair (row = regulator), a
full ranking like every other MultiGCN algorithm. Differences from GENECI's
wrapper (main.m): it wrote only pairs with significance <= 0.05, and for
regulators after the target in gene order it wrote the optimisation
coefficient instead of the combined strength (`network_v(i, i+1:end) =
net(i:end)`, an indexing slip). Here every pair gets the combined strength;
pass significance=0.05 to reproduce the cut.

The LP is solved with HiGHS (scipy.optimize.linprog) instead of MATLAB's
linprog; where the L1 optimum is not unique the two may return different
optimal coefficients. Raw (unscaled) expression is used, as in the MATLAB.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.stats import norm


def lad_lasso(y: np.ndarray, X: np.ndarray, lamda: float) -> np.ndarray:
    """LP_TGN: argmin_J ||y - X J||_1 + lamda ||J||_1 (no intercept). X: m x p."""
    m, p = X.shape
    if p == 0:
        return np.zeros(0)
    c = np.concatenate([np.ones(2 * m), np.full(2 * p, float(lamda))])
    I = sp.identity(m, format="csr")
    Xs = sp.csr_matrix(X)
    A = sp.hstack([I, -I, Xs, -Xs], format="csr")
    res = linprog(c, A_eq=A, b_eq=y, bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(f"NARROMI LP failed: {res.message}")
    x = res.x
    return x[2 * m:2 * m + p] - x[2 * m + p:]


def reoptim(y: np.ndarray, X: np.ndarray, lamda: float, beta: float):
    """Recursive optimisation (MATLAB reoptim): returns (J_sparse, J_value)."""
    J = lad_lasso(y, X, lamda)
    p = len(J)
    J_sparse, J_value = np.zeros(p), np.zeros(p)
    index, index_c = np.flatnonzero(np.abs(J) >= beta), np.flatnonzero(np.abs(J) < beta)
    J_sparse[index] = J[index]
    J_value[index_c] = J[index_c]
    while len(index_c):
        J1 = lad_lasso(y, X[:, index], lamda)
        keep = np.abs(J1) >= beta
        index_c, index = index[~keep], index[keep]
        J_sparse[index] = J1[keep]
        J_sparse[index_c] = 0.0
        J_value[index_c] = J1[~keep]
    return J_sparse, J_sparse + J_value


def _gaussian_mi(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """|0.5 log(var(y) var(x) / det cov(y, x))| per column; inf -> 10."""
    yc, Xc = y - y.mean(), X - X.mean(0)
    r = (Xc * yc[:, None]).sum(0) / np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.abs(-0.5 * np.log1p(-np.minimum(r * r, 1.0)))
    mi = np.where(np.isinf(mi), 10.0, mi)
    return np.nan_to_num(mi, nan=0.0)


def _sig(z: np.ndarray) -> np.ndarray:
    z = np.abs(z)
    rng = z.max() - z.min()
    z = (z - z.min()) / rng if rng > 0 else np.zeros_like(z)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = 0.5 * np.log2((1 + z) / (1 - z))
    top = z.max()
    rest = z[z != top]
    if len(rest):
        z[z == top] = rest.max()
    mu, sigma = z.mean(), z.var(ddof=1)                     # MATLAB passes var as sigma
    return 1 - norm.cdf(z, mu, sigma) if sigma > 0 else np.ones_like(z)


def narromi_target(y, X, lamda=1.0, alpha=0.05, beta=0.05, t=0.6):
    """MATLAB narromi(y, X, ...): returns (net, net_value, sig) over X's columns."""
    G1 = _gaussian_mi(y, X)
    net = np.zeros(X.shape[1])
    net_value = G1.copy()
    index = np.flatnonzero(np.abs(G1) >= alpha)
    J_sparse, J_value = reoptim(y, X[:, index], lamda, beta)
    net[index] = J_sparse
    net_value[index] = J_value
    net_value1 = net_value.copy()
    net_value = np.sign(net_value) * (np.abs(net_value) * t + G1 * (1 - t))
    sig = np.sqrt(_sig(net_value1) ** 2 + _sig(G1) ** 2)
    return net, net_value, np.maximum(sig, 1e-32)


def narromi(X: np.ndarray, lamda: float = 1.0, alpha: float = 0.05, beta: float = 0.05,
            t: float = 0.6, significance: float = 0.0, regulators: Optional[Sequence[int]] = None,
            n_jobs: int = -1, **_) -> np.ndarray:
    """
    X: samples x genes. Returns S (genes x genes), S[regulator, target] =
    |NARROMI regulatory strength|. significance > 0 zeroes pairs whose
    significance exceeds it (GENECI used 0.05).
    """
    from joblib import Parallel, delayed
    m, n = X.shape
    regs = np.arange(n) if regulators is None or not len(regulators) else np.asarray(sorted(regulators))

    def one(i):
        cand = regs[regs != i]
        _, v, s = narromi_target(X[:, i], X[:, cand], lamda, alpha, beta, t)
        col = np.zeros(n)
        v = np.abs(v)
        if significance > 0:
            v = np.where(s <= significance, v, 0.0)
        col[cand] = v
        return col

    cols = Parallel(n_jobs=n_jobs)(delayed(one)(i) for i in range(n))
    S = np.column_stack(cols)
    np.fill_diagonal(S, 0.0)
    return S
