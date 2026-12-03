"""
PCA-CMI and CMI2NI: network inference by the path-consistency algorithm on
conditional mutual information.

    PCA-CMI  Zhang X. et al. (2012) Bioinformatics 28(1):98-104
             "Inferring gene regulatory networks from gene expression data by
             path consistency algorithm based on conditional mutual information"
    CMI2NI   Zhang X. et al. (2015) Nucleic Acids Research 43(5):e31
             "Conditional mutual inclusive information enables accurate
             quantification of associations in gene regulatory networks"

Ported from the authors' MATLAB code as distributed with GENECI
(components/infer_network/PCACMI/pcacmi_code/pca_cmi.m + main.m and
CMI2NI/cmi2ni_code/cmi2ni.m + main.m). What is kept exactly:

  * Gaussian information measures from (co)variance determinants.
  * lamda = 0.03 and order0 = round(100 / n_genes + 1), as in main.m.
  * Start from the complete graph. Order 0: every pair is scored by MI and
    pairs with MI < lamda leave the graph. Order L >= 1: every edge still in
    the graph with at least L common neighbours is scored by the MAXIMUM, over
    all L-subsets of common neighbours, of CMI (PCA-CMI) or CMI2 (CMI2NI); an
    edge scoring below lamda leaves the graph.
  * Stop after order0, or earlier when an order tests no edge.
  * Output: the last score of every pair - a removed pair keeps the score that
    removed it - min-max scaled to [0, 1]. Infinite values become 1 (PCA-CMI)
    or 1e10 (CMI2NI), as in the MATLAB.

Deliberate differences:

  * Up to `exact_below` genes (default 2000) edges are tested one at a time
    and removed inside the loop, exactly like the MATLAB (PCA-CMI visits each
    pair once, i < j; CMI2NI visits both orders). Above it, the graph is frozen
    within an order and edges are tested in vectorised blocks (the
    order-independent "PC-stable" variant, Colombo & Maathuis 2014), since a
    Python loop over millions of edges is too slow. Checked: identical scores
    to a line-by-line translation of the MATLAB on DREAM4 networks.
  * With `regulators`, only pairs touching a regulator are tested at order
    >= 1; other pairs keep their order-0 score and graph status. Above 200
    genes order0 is 1 and order 1 conditions on the order-0 graph, so the
    tested pairs score exactly as without the restriction.
  * `max_subsets` caps the L-subsets per edge at order >= 2 (default 5000,
    which enumerates every subset at the 100-gene scale order 2 is used at);
    above it, the subsets come from the common neighbours most correlated with
    both genes.

Covariances are replaced by correlations: both measures are invariant to
rescaling each gene, so the scores are identical.
"""
from __future__ import annotations

from itertools import combinations
from math import comb
from typing import Optional, Sequence

import numpy as np


# ----------------------------------------------------------------------------
# information measures on stacks of correlation submatrices
# ----------------------------------------------------------------------------

def _logdet(M: np.ndarray) -> np.ndarray:
    sign, ld = np.linalg.slogdet(M)
    return np.where(sign > 0, ld, -np.inf)


def _cmi_stack(R: np.ndarray, I: np.ndarray, J: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """CMI(i, j | Z) for stacks; Z is (B, L). 0.5 log(|C_iZ||C_jZ| / (|C_Z||C_ijZ|))."""
    if Z.shape[1] == 0:
        r = R[I, J]
        with np.errstate(divide="ignore"):
            return -0.5 * np.log1p(-np.minimum(r * r, 1.0))
    iz = np.concatenate([I[:, None], Z], 1)
    jz = np.concatenate([J[:, None], Z], 1)
    ijz = np.concatenate([I[:, None], J[:, None], Z], 1)
    sub = lambda idx: R[idx[:, :, None], idx[:, None, :]]
    with np.errstate(invalid="ignore"):
        return 0.5 * (_logdet(sub(iz)) + _logdet(sub(jz)) - _logdet(sub(Z)) - _logdet(sub(ijz)))


def _cas(C: np.ndarray) -> np.ndarray:
    """MATLAB cas(x, y, z) on stacks C (B, n, n) ordered [x, y, z...]:
    divergence from the joint after removing x's influence on y (CMI2 paper)."""
    B, n, _ = C.shape
    n1 = n - 2
    xz = [0] + list(range(2, n))
    Cov = C[:, 0, 0]
    Inv = np.linalg.inv(C)
    Inv1 = np.linalg.inv(C[:, xz][:, :, xz])
    d = Inv[:, 0, 0] - Inv1[:, 0, 0] + 1.0 / Cov
    u = Inv[:, 0, 2:] - Inv1[:, 0, 1:]                       # (B, n1)
    C11 = Inv1[:, 0, 0]
    C13 = Inv1[:, 0, 1:]
    C23 = Inv[:, 1, 2:] - (Inv[:, 0, 1] / d)[:, None] * u
    C22 = Inv[:, 1, 1] - Inv[:, 0, 1] ** 2 / d
    C33 = Inv[:, 2:, 2:] - (1.0 / d)[:, None, None] * (u[:, :, None] * u[:, None, :])
    InvC = np.zeros_like(C)
    InvC[:, 0, 0] = C11
    InvC[:, 0, 2:] = C13; InvC[:, 2:, 0] = C13
    InvC[:, 1, 1] = C22
    InvC[:, 1, 2:] = C23; InvC[:, 2:, 1] = C23
    InvC[:, 2:, 2:] = C33
    C0 = Cov * d
    tr = np.einsum("bij,bji->b", InvC, C)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * (tr + np.log(C0) - n)


def _cmi2_stack(R: np.ndarray, I: np.ndarray, J: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """MI2(x, y | Z) = (cas(x, y, Z) + cas(y, x, Z)) / 2. Order 0 uses plain MI,
    as in the MATLAB."""
    if Z.shape[1] == 0:
        return _cmi_stack(R, I, J, Z)
    xyz = np.concatenate([I[:, None], J[:, None], Z], 1)
    yxz = np.concatenate([J[:, None], I[:, None], Z], 1)
    sub = lambda idx: R[idx[:, :, None], idx[:, None, :]]
    return 0.5 * (_cas(sub(xyz)) + _cas(sub(yxz)))


# ----------------------------------------------------------------------------
# path-consistency skeleton shared by both methods
# ----------------------------------------------------------------------------

def _subsets(R, i, j, common, L, max_subsets):
    if comb(len(common), L) > max_subsets:                   # keep the most connected
        k = L
        while k < len(common) and comb(k + 1, L) <= max_subsets:
            k += 1
        strength = np.minimum(np.abs(R[i, common]), np.abs(R[j, common]))
        common = common[np.argsort(-strength, kind="stable")[:k]]
    return np.array(list(combinations(common, L)), dtype=int)


def _sequential(R, val0, measure, fix, lamda, order0, reg, both_orders,
                max_subsets, verbose):
    """The MATLAB loop: edges removed as soon as they fail."""
    n = R.shape[0]
    iu, ju = np.triu_indices(n, 1)
    Gv = np.zeros((n, n)); Gv[iu, ju] = val0; Gv = Gv + Gv.T
    G = Gv >= lamda
    np.fill_diagonal(G, False)
    if verbose:
        print(f"  order 0: {G[iu, ju].sum()} of {len(iu)} pairs kept (MI >= {lamda})")
    pairs = ([(i, j) for i in range(n) for j in range(n) if i != j] if both_orders
             else list(zip(iu.tolist(), ju.tolist())))
    if reg is not None:
        pairs = [(i, j) for i, j in pairs if reg[i] or reg[j]]
    for L in range(1, order0 + 1):
        t = 0
        for i, j in pairs:
            if not G[i, j]:
                continue
            common = np.flatnonzero(G[i] & G[j])
            if len(common) < L:
                continue
            Z = _subsets(R, i, j, common, L, max_subsets)
            v = fix(measure(R, np.full(len(Z), i), np.full(len(Z), j), Z))
            v = max(0.0, float(v.max()))
            Gv[i, j] = Gv[j, i] = v
            if v < lamda:
                G[i, j] = G[j, i] = False
            t += 1
        if verbose:
            print(f"  order {L}: tested {t}, {G[iu, ju].sum()} edges kept")
        if t == 0:
            break
    return Gv[iu, ju]


def _pc_skeleton(X: np.ndarray, measure, inf_value: float, lamda: float,
                 order0: Optional[int], regulators: Optional[Sequence[int]],
                 max_subsets: int, block: int, verbose: bool,
                 both_orders: bool = False, exact_below: int = 2000) -> np.ndarray:
    n = X.shape[1]
    R = np.corrcoef(X, rowvar=False)
    R = np.nan_to_num(R, nan=0.0)
    np.fill_diagonal(R, 1.0)
    if order0 is None:
        order0 = int(np.floor(100.0 / n + 1 + 0.5))          # MATLAB round()

    iu, ju = np.triu_indices(n, 1)
    reg = None
    if regulators is not None and len(regulators):
        reg = np.zeros(n, bool); reg[list(regulators)] = True
        testable = reg[iu] | reg[ju]
    else:
        testable = np.ones(len(iu), bool)

    def fix(v):
        v = np.where(np.isfinite(v), v, inf_value)
        return np.where(np.isnan(v), 0.0, v)

    # order 0: every pair, MI
    val = fix(measure(R, iu, ju, np.empty((len(iu), 0), int)))
    if n <= exact_below:
        val = _sequential(R, val, measure, fix, lamda, order0, reg, both_orders,
                          max_subsets, verbose)
        order0 = 0                                            # skip the block version
    alive = val >= lamda
    if verbose and order0:
        print(f"  order 0: {alive.sum()} of {len(iu)} pairs kept (MI >= {lamda})")

    for L in range(1, order0 + 1):
        A = np.zeros((n, n), bool)                                # graph frozen for this order
        A[iu[alive], ju[alive]] = True
        A |= A.T
        cand = np.flatnonzero(alive & testable)
        new_val = val.copy()
        tested = np.zeros(len(iu), bool)
        if L == 1:
            for s in range(0, len(cand), block):
                e = cand[s:s + block]
                common = A[iu[e]] & A[ju[e]]                      # (b, n)
                ee, kk = np.nonzero(common)
                if len(ee) == 0:
                    continue
                v = fix(measure(R, iu[e][ee], ju[e][ee], kk[:, None]))
                best = np.full(len(e), -np.inf)
                np.maximum.at(best, ee, v)
                has = common.any(1)
                best = np.maximum(best, 0.0)                      # MATLAB starts cmiv at 0
                new_val[e[has]] = best[has]
                tested[e[has]] = True
        else:
            for e in cand:
                i, j = iu[e], ju[e]
                common = np.flatnonzero(A[i] & A[j])
                if len(common) < L:
                    continue
                Z = _subsets(R, i, j, common, L, max_subsets)
                v = fix(measure(R, np.full(len(Z), i), np.full(len(Z), j), Z))
                new_val[e] = max(0.0, float(v.max()))
                tested[e] = True
        if not tested.any():
            if verbose:
                print(f"  order {L}: no edge has {L} common neighbours - finished")
            break
        val = new_val
        alive = alive & ~(tested & (val < lamda))
        if verbose:
            print(f"  order {L}: tested {tested.sum()}, {alive.sum()} edges kept")

    S = np.zeros((n, n))
    S[iu, ju] = val
    S = S + S.T
    lo, hi = S[iu, ju].min(), S[iu, ju].max()
    if hi > lo:
        S = (S - lo) / (hi - lo)
        np.fill_diagonal(S, 0.0)
    return S


def pcacmi(X: np.ndarray, lamda: float = 0.03, order0: int = 0, regulators=None,
           max_subsets: int = 5000, exact_below: int = 2000, block: int = 500,
           verbose: bool = True, **_) -> np.ndarray:
    """PCA-CMI. X: samples x genes. order0 = 0 means round(100 / n + 1)."""
    return _pc_skeleton(X, _cmi_stack, 1.0, lamda, order0 or None, regulators,
                        max_subsets, block, verbose, both_orders=False,
                        exact_below=exact_below)


def cmi2ni(X: np.ndarray, lamda: float = 0.03, order0: int = 0, regulators=None,
           max_subsets: int = 5000, exact_below: int = 2000, block: int = 500,
           verbose: bool = True, **_) -> np.ndarray:
    """CMI2NI. X: samples x genes. order0 = 0 means round(100 / n + 1)."""
    return _pc_skeleton(X, _cmi2_stack, 1e10, lamda, order0 or None, regulators,
                        max_subsets, block, verbose, both_orders=True,
                        exact_below=exact_below)
