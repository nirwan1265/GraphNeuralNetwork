"""Expression-only gene features; samples are coordinates, genes are PCA rows."""
import numpy as np
from sklearn.decomposition import PCA


def expression_features(expression, n_components=32):
    X = np.asarray(expression, dtype=np.float64)
    if X.ndim != 2 or min(X.shape) < 2 or not np.isfinite(X).all():
        raise ValueError("Expression must be a finite genes x samples matrix with both dimensions >= 2")
    if n_components < 1:
        raise ValueError("n_components must be positive")
    sd = X.std(axis=1, keepdims=True)
    constant = sd[:, 0] < 1e-8
    X = (X - X.mean(axis=1, keepdims=True)) / np.where(sd < 1e-8, 1, sd)
    X[constant] = 0
    k = min(int(n_components), X.shape[0]-1, X.shape[1]-1)
    if np.all(constant):
        return np.zeros((len(X), k), dtype=np.float32)
    F = PCA(n_components=k, svd_solver="randomized", random_state=0).fit_transform(X)
    F[constant] = 0
    return F.astype(np.float32)


def node_input(expression, mode="identity", n_components=32):
    if mode == "identity":
        return None
    if mode not in ("expression", "expression+identity"):
        raise ValueError(f"Unsupported expression feature mode: {mode}")
    F = expression_features(expression, n_components)
    if mode == "expression+identity":
        F = np.concatenate([np.eye(len(F), dtype=np.float32), F], axis=1)
    return F


def node_tensor(expression, mode="identity", n_components=32, num_nodes=None):
    """Avoid dense one-hot matrix multiplication for thousands of genes.

    This is the same identity / concatenated feature matrix, stored as COO.
    GCNConv's first linear layer accepts sparse input and returns dense output.
    """
    import torch
    n = len(expression) if expression is not None else num_nodes
    if n is None:
        raise ValueError("Need expression or num_nodes")
    if mode == "expression":
        return torch.from_numpy(expression_features(expression, n_components))
    if mode not in ("identity", "expression+identity"):
        raise ValueError(f"Unsupported expression feature mode: {mode}")
    diagonal = torch.arange(n)
    indices = torch.stack([diagonal, diagonal])
    values = torch.ones(n)
    width = n
    if mode == "expression+identity":
        F = torch.from_numpy(expression_features(expression, n_components))
        k = F.shape[1]
        block = torch.stack([diagonal.repeat_interleave(k), torch.arange(k).repeat(n)+n])
        indices = torch.cat([indices, block], dim=1)
        values = torch.cat([values, F.reshape(-1)])
        width += k
    return torch.sparse_coo_tensor(indices, values, (n, width)).coalesce()
