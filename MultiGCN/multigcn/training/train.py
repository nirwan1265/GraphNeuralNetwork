"""GAE training loop."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from ..models.decoders import build_decoder
from ..models.encoders import GCNEncoder, identity_features


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_gae(
    edge_index: torch.Tensor,
    num_nodes: int,
    decoder: str = "bilinear",
    epochs: int = 300,
    lr: float = 0.01,
    weight_decay: float = 1e-8,
    hidden: int = 16,
    out_channels: int = 16,
    dropout: float = 0.01,
    seed: Optional[int] = None,
    device: Optional[str] = None,
    x: Optional[torch.Tensor] = None,
    verbose: bool = False,
) -> np.ndarray:
    """
    Train one GAE and return its dense reconstruction, min-max scaled to [0,1].

    Uses torch_geometric's GAE.recon_loss, which scores the observed edges as
    positives and draws an equal number of uniform random non-edges as
    negatives each epoch. Deliberately uniform: model-score-based hard-negative
    mining failed catastrophically, because it punishes the encoder for
    confidently proposing genuine hidden links - exactly the behaviour the
    method depends on.

    Defaults are the validated production settings. 300 epochs (not 150)
    because every decoder variant tested still improved past 150.
    """
    from torch_geometric.nn import GAE

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if seed is not None:
        set_seed(seed)

    edge_index = edge_index.to(device)
    if x is None:
        x = identity_features(num_nodes, device=device)
    else:
        x = x.to(device)

    encoder = GCNEncoder(num_nodes, hidden, out_channels, dropout)
    model = GAE(encoder, build_decoder(decoder, out_channels)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for epoch in range(epochs):
        opt.zero_grad()
        z = model.encode(x, edge_index)
        loss = model.recon_loss(z, edge_index)
        loss.backward()
        opt.step()
        if verbose and (epoch + 1) % 50 == 0:
            print(f"    epoch {epoch + 1:4d}/{epochs}  loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        z = model.encode(x, edge_index)
        recon = model.decoder.forward_all(z).cpu().numpy()

    span = recon.max() - recon.min()
    return ((recon - recon.min()) / (span + 1e-12)).astype(np.float32)


def train_joint(
    adjacencies: Dict[str, np.ndarray],
    epochs: int = 300,
    lr: float = 0.01,
    weight_decay: float = 1e-8,
    dim: int = 16,
    num_bases: int = 8,
    dropout: float = 0.01,
    negatives: int = 1,
    seed: Optional[int] = None,
    device: Optional[str] = None,
    verbose: bool = False,
    directed: bool = False,
    regulators=None,
    node_features: Optional[np.ndarray] = None,
    use_identity: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Train ONE multi-relational GAE over every algorithm's graph.

    adjacencies[name] is that algorithm's symmetric 0/1 (or weighted, >0)
    input topology; each becomes one edge type. Per epoch and per algorithm,
    its edges are positives and `negatives` x as many uniform random pairs are
    negatives (binary cross-entropy), averaged over algorithms.

    Returns {name: dense reconstruction under that algorithm's decoder,
    min-max scaled to [0, 1]}.

    directed=True: adjacencies are regulator -> target (row -> column). Every
    gene gets a regulator vector and a target vector, message passing uses one
    edge type per direction per algorithm, and pairs are scored
    regulator -> target. With regulators (gene indices, e.g. TFs), negatives
    are drawn from regulator -> gene pairs only and only regulator rows are
    scored - the training task then matches the evaluation.

    Defaults are the DREAM4-validated settings. Longer training and larger
    embeddings lower the loss but lower AUPR too (1200 epochs / dim 64: loss
    0.44, AUPR 0.151 vs 0.166) - a model that can rebuild every graph exactly
    has memorised them instead of keeping what they share.
    """
    from ..models.relational import DistMultDecoder, JointEncoder

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if seed is not None:
        set_seed(seed)

    names = list(adjacencies)
    n = next(iter(adjacencies.values())).shape[0]
    pos, src, dst, typ = [], [], [], []
    R = len(names)
    for r, name in enumerate(names):
        A = adjacencies[name]
        if hasattr(A, "tocoo"):                       # scipy.sparse
            A = A.tocoo()
            keep = (A.col != A.row) if directed else (A.col > A.row)
            i, j = A.row[keep], A.col[keep]
        else:
            i, j = np.nonzero(A if directed else np.triu(A, 1))
            keep = i != j; i, j = i[keep], j[keep]
        if len(i) == 0:
            raise ValueError(f"{name}: empty input topology")
        pos.append(torch.tensor(np.vstack([i, j]), dtype=torch.long, device=device))
        src += [i, j]; dst += [j, i]
        typ.append(np.r_[np.full(len(i), r), np.full(len(i), r + R if directed else r)])
    edge_index = torch.tensor(np.vstack([np.concatenate(src), np.concatenate(dst)]),
                              dtype=torch.long, device=device)
    edge_type = torch.tensor(np.concatenate(typ), dtype=torch.long, device=device)

    feat_dim = 0 if node_features is None else node_features.shape[1]
    encoder = JointEncoder(n, 2 * R if directed else R, dim, num_bases, dropout,
                           n_roles=2 if directed else 1, feat_dim=feat_dim,
                           use_identity=use_identity).to(device)
    reg = (torch.tensor(sorted(regulators), dtype=torch.long, device=device)
           if directed and regulators is not None else None)
    decoder = DistMultDecoder(R, dim).to(device)
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    # identity input is handled inside RGCNConv; x carries only real features
    x = (None if node_features is None else
         torch.tensor(np.asarray(node_features, dtype=np.float32), device=device))
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    for epoch in range(epochs):
        encoder.train(); opt.zero_grad()
        z = encoder(x, edge_index, edge_type)
        zs, zt = (z[:, :dim], z[:, dim:]) if directed else (z, None)
        loss = 0.0
        for r in range(R):
            p = pos[r]
            m = negatives * p.shape[1]
            if reg is not None:
                neg = torch.stack([reg[torch.randint(0, len(reg), (m,), device=device)],
                                   torch.randint(0, n, (m,), device=device)])
            else:
                neg = torch.randint(0, n, (2, m), device=device)
            lp, ln = decoder(zs, p, r, zt), decoder(zs, neg, r, zt)
            loss = loss + bce(lp, torch.ones_like(lp)) + bce(ln, torch.zeros_like(ln))
        loss = loss / R
        loss.backward(); opt.step()
        if verbose and (epoch + 1) % 50 == 0:
            print(f"    epoch {epoch + 1:4d}/{epochs}  loss {loss.item():.4f}")

    encoder.eval()
    out = {}
    rows = None
    if directed and regulators is not None:
        rows = np.zeros(n, dtype=bool); rows[list(regulators)] = True
    with torch.no_grad():
        z = encoder(x, edge_index, edge_type)
        zs, zt = (z[:, :dim], z[:, dim:]) if directed else (z, None)
        for r, name in enumerate(names):          # one n x n matrix at a time
            s = decoder.forward_relation(zs, r, zt).cpu().numpy().astype(np.float32)
            np.fill_diagonal(s, np.nan)
            ref = s[rows] if rows is not None else s
            lo, hi = float(np.nanmin(ref)), float(np.nanmax(ref))
            s -= lo; s /= (hi - lo + 1e-12)
            np.fill_diagonal(s, 0.0)
            if rows is not None:
                s[~rows] = 0.0
            out[name] = s
    return out
