"""Fixed label-free ensemble variants for the multifactorial pilot."""
import numpy as np
from scipy.stats import rankdata
from corgi.fusion.combine import _rank_pvalues, _cauchy


def weighted_acat(members, weights):
    arrays = [np.asarray(m, dtype=np.float64) for m in members]
    w = np.asarray(weights, dtype=np.float64)
    if not arrays or w.shape != (len(arrays),):
        raise ValueError('One weight required per nonempty member list')
    if arrays[0].ndim != 1 or not arrays[0].size:
        raise ValueError('Nonempty score vectors required')
    if any(a.shape != arrays[0].shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError('Aligned finite score vectors required')
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError('Finite nonnegative weights with positive sum required')
    w = w / w.sum()
    total = sum(wi * _cauchy(_rank_pvalues(a)) for wi, a in zip(w, arrays) if wi > 0)
    p = np.empty_like(total)
    positive = total > 0
    p[positive] = np.arctan(1 / total[positive]) / np.pi
    p[~positive] = .5 - np.arctan(total[~positive]) / np.pi
    return -np.log10(np.maximum(p, 1e-300))


def redundancy_weights(members):
    """Inverse positive squared rank-correlation mass; constants have zero rho.

    rho is over ALL eligible pairs. Each member contributes one self unit.
    This corrects redundancy, not estimated biological quality.
    """
    ranks = np.stack([rankdata(m) for m in members]).astype(np.float64)
    ranks -= ranks.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(ranks, axis=1, keepdims=True)
    ranks = np.divide(ranks, norms, out=np.zeros_like(ranks), where=norms > 0)
    rho = np.clip(ranks @ ranks.T, -1, 1)
    rho[np.abs(rho) < 1e-12] = 0  # numerical zero, not a tuned cutoff
    np.fill_diagonal(rho, 0)
    weights = 1 / (1 + (np.maximum(rho, 0)**2).sum(axis=1))
    weights /= weights.sum()
    return weights, rho


def supported_members(rho):
    """Retain a member iff it has positive rank agreement with another.

    If no member qualifies, retain all and explicitly record the fallback.
    """
    keep = (rho > 0).any(axis=1)
    fallback = not keep.any()
    if fallback:
        keep[:] = True
    return keep, fallback
