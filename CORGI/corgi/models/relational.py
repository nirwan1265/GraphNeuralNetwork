"""
Joint multi-relational graph autoencoder: one model over every algorithm.

Each algorithm's graph is one edge type in a single multigraph on the genes.
An R-GCN encoder (Schlichtkrull et al. 2018) gives every gene ONE embedding
that has to explain all the graphs at once; a DistMult decoder per algorithm
reads that shared embedding in its own way:

    s_r(i, j) = sigmoid( sum_k  z_ik * R_rk * z_jk )

Why this and not one GAE per algorithm: a separate GAE only ever sees its own
algorithm's graph and is trained to rebuild that same graph, so it can do
little more than smooth it (it ties with the closed-form Katz index). Sharing
the gene embeddings across algorithms forces the model to keep the structure
the algorithms agree on, which is where the predicted new edges come from.

Basis decomposition (num_bases) makes the relations share weights. It is
essential: without it each relation gets its own weights, the model is back
to separate graphs, and DREAM4 AUPR fell from 0.164 to 0.107.

DistMult is symmetric, so this model scores undirected pairs only.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import RGCNConv
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "Corgi needs torch-geometric. Install it matching your torch/CUDA "
        "build: https://pytorch-geometric.readthedocs.io/en/latest/install/"
    ) from e


class WeightedRGCNConv(RGCNConv):
    """RGCN parameters with explicit weighted per-relation aggregation.

    PyG RGCNConv does not accept edge_weight. Keep its basis/root/bias
    parameters, normalize each relation's incoming messages explicitly, and
    retain the ordinary RGCN path when no weights are supplied.
    """
    def __init__(self, *args, normalization="symmetric", **kwargs):
        super().__init__(*args, **kwargs)
        if normalization not in ("symmetric", "random-walk"):
            raise ValueError("Unknown relational normalization")
        self.normalization = normalization

    def forward(self, x, edge_index, edge_type, edge_weight=None):
        if edge_weight is None:
            return super().forward(x, edge_index, edge_type)
        weights = self.weight
        if self.num_bases is not None:
            weights = (self.comp @ weights.view(self.num_bases, -1)).view(
                self.num_relations, self.in_channels_l, self.out_channels)
        n = self.in_channels_l if x is None else x.shape[0]
        out = weights.new_zeros((n, self.out_channels))
        for r in range(self.num_relations):
            mask = edge_type == r
            src, dst = edge_index[:, mask]
            ew = edge_weight[mask]
            if not len(src):
                continue
            incoming = ew.new_zeros(n).index_add_(0, dst, ew)
            if self.normalization == "random-walk":
                norm = incoming[dst]
            else:
                outgoing = ew.new_zeros(n).index_add_(0, src, ew)
                norm = (outgoing[src] * incoming[dst]).sqrt()
            msg = weights[r][src] if x is None else x[src] @ weights[r]
            out.index_add_(0, dst, msg * (ew / norm.clamp_min(1e-12))[:, None])
        if self.root is not None:
            out = out + (self.root if x is None else x @ self.root)
        if self.bias is not None:
            out = out + self.bias
        return out


class JointEncoder(nn.Module):
    """Two R-GCN layers, n -> 2*dim -> dim, ReLU + dropout in between."""

    def __init__(self, num_nodes: int, num_relations: int, dim: int = 16,
                 num_bases: int = 8, dropout: float = 0.01, n_roles: int = 1,
                 feat_dim: int = 0, use_identity: bool = True,
                 weighted: bool = False, normalization: str = "symmetric"):
        """
        n_roles=2: the output is [regulator vector | target vector] per gene.
        feat_dim > 0: genes also have a feature vector (e.g. sequence
        embeddings), read by its own first-layer convolution; use_identity
        keeps the per-gene one-hot input alongside it (or alone, the default).
        """
        super().__init__()
        if not use_identity and feat_dim <= 0:
            raise ValueError("need identity input, features, or both")
        nb = num_bases if num_bases and num_bases < num_relations else None
        conv = lambda *a, **kw: (WeightedRGCNConv(*a, normalization=normalization, **kw)
                                 if weighted else RGCNConv(*a, **kw))
        self.conv1 = (conv(num_nodes, 2 * dim, num_relations, num_bases=nb)
                      if use_identity else None)
        self.conv1_feat = (conv(feat_dim, 2 * dim, num_relations, num_bases=nb)
                           if feat_dim > 0 else None)
        self.conv2 = conv(2 * dim, n_roles * dim, num_relations, num_bases=nb)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_type, edge_weight=None):
        """x: gene features (n x feat_dim) or None. The identity branch passes
        None to RGCNConv, which then indexes its weights directly instead of
        multiplying by an n x n identity matrix."""
        h = 0
        extra = {} if edge_weight is None else {"edge_weight": edge_weight}
        if self.conv1 is not None:
            h = h + self.conv1(None, edge_index, edge_type, **extra)
        if self.conv1_feat is not None:
            h = h + self.conv1_feat(x, edge_index, edge_type, **extra)
        h = self.dropout(F.relu(h))
        return self.conv2(h, edge_index, edge_type, **extra)


class DirectEmbedding(nn.Module):
    """
    No-message-passing control: every gene has free trainable vectors
    ([regulator | target] when n_roles=2), learned directly from the edges they
    must reconstruct. Same output shape as JointEncoder; the graph is ignored.
    """

    def __init__(self, num_nodes: int, dim: int = 16, dropout: float = 0.01, n_roles: int = 1):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_nodes, n_roles * dim))
        nn.init.xavier_uniform_(self.weight)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_type, edge_weight=None):
        return self.dropout(self.weight)


class DistMultDecoder(nn.Module):
    """
    One diagonal relation vector per algorithm, initialised near ones.

    Called with one embedding (z) the score is symmetric. Called with separate
    regulator and target embeddings (z_src, z_dst) it scores i -> j:
    s_r(i, j) = sigmoid(sum_k z_src_ik * R_rk * z_dst_jk).
    """

    def __init__(self, num_relations: int, dim: int = 16, init_noise: float = 0.01):
        super().__init__()
        self.rel = nn.Parameter(torch.ones(num_relations, dim)
                                + init_noise * torch.randn(num_relations, dim))

    def forward(self, z, edge_index, relation: int, z_dst=None):
        """Logits for the given pairs under one relation."""
        z_dst = z if z_dst is None else z_dst
        return (z[edge_index[0]] * self.rel[relation] * z_dst[edge_index[1]]).sum(-1)

    def forward_all(self, z):
        """Probabilities for every pair under every relation: (R, n, n)."""
        return torch.sigmoid(torch.einsum("ik,rk,jk->rij", z, self.rel, z))

    def forward_relation(self, z, relation: int, z_dst=None):
        """Probabilities for every pair under one relation: (n, n)."""
        z_dst = z if z_dst is None else z_dst
        return torch.sigmoid((z * self.rel[relation]) @ z_dst.t())
