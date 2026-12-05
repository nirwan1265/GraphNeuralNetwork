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
    positive_edge_index: Optional[torch.Tensor] = None,
    negative_pool: Optional[torch.Tensor] = None,
    edge_weight: Optional[torch.Tensor] = None,
    pre_normalized: bool = False,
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
    ew = None if edge_weight is None else edge_weight.to(device)
    positives = edge_index if positive_edge_index is None else positive_edge_index.to(device)
    pool = None if negative_pool is None else negative_pool.to(device)
    if pool is not None and pool.shape[1] == 0:
        raise ValueError("Empty training negative pool")
    if x is None:
        x = identity_features(num_nodes, device=device)
    else:
        x = x.to(device)

    encoder = GCNEncoder(x.shape[1], hidden, out_channels, dropout, pre_normalized=pre_normalized)
    model = GAE(encoder, build_decoder(decoder, out_channels)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for epoch in range(epochs):
        opt.zero_grad()
        z = model.encode(x, edge_index, ew)
        neg = None if pool is None else pool[:, torch.randint(pool.shape[1], (positives.shape[1],), device=device)]
        loss = model.recon_loss(z, positives, neg)
        loss.backward()
        opt.step()
        if verbose and (epoch + 1) % 50 == 0:
            print(f"    epoch {epoch + 1:4d}/{epochs}  loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        z = model.encode(x, edge_index, ew)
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
    mask_ratio: float = 0.0,
    val_frac: float = 0.0,
    exclude_positives: bool = False,
    eval_every: int = 25,
    return_info: bool = False,
    target_adjacencies: Optional[dict] = None,
    neg_seed: Optional[int] = None,
    encoder_type: str = "rgcn",
    keep_weights: bool = False,
    normalization: Optional[str] = None,
):
    """
    Train ONE multi-relational GAE over every algorithm's graph.

    adjacencies[name] is that algorithm's symmetric 0/1 (or weighted, >0)
    input topology; each becomes one edge type. Per epoch and per algorithm,
    its edges are positives and `negatives` x as many uniform random pairs are
    negatives (binary cross-entropy), averaged over algorithms.

    Returns {name: dense reconstruction under that algorithm's decoder,
    min-max scaled to [0, 1]} (and, with return_info, a dict with the
    validation history).

    directed=True: adjacencies are regulator -> target (row -> column). Every
    gene gets a regulator vector and a target vector, message passing uses one
    edge type per direction per algorithm, and pairs are scored
    regulator -> target. With regulators (gene indices, e.g. TFs), negatives
    are drawn from regulator -> gene pairs only and only regulator rows are
    scored - the training task then matches the evaluation.

    Self-supervised options (all label-free; targets are the algorithms' own
    predicted links, never known biology):
      mask_ratio   each epoch, hide this share of every algorithm's training
                   edges from message passing (both directions) and train the
                   decoder to recover exactly those (MaskGAE-style). Inference
                   uses the full training graph.
      val_frac     hold out this share of the distinct predicted links, removed
                   from EVERY algorithm's graph so no channel can leak them;
                   every eval_every epochs the model's AUROC on them (vs fixed
                   non-links) picks the checkpoint that is returned.
      exclude_positives  never sample a selected link as a negative: True or
                         "union" excludes every algorithm's links (on small
                         networks the union covers most pairs, leaving only
                         pairs nobody picked - DREAM4 net 3 AUPR 0.22 -> 0.14);
                         "relation" excludes only that algorithm's own links.

    Context vs targets (experimental, off by default):
      target_adjacencies  {name: adjacency}; when given, `adjacencies` is only
                          the message-passing context and the positives of the
                          loss come from these targets alone (context-only
                          edges are never positives). "relation" negative
                          exclusion then excludes the relation's targets.
                          Not combined with mask_ratio / val_frac.
      neg_seed            draw negatives from a separate CPU generator with
                          this seed, so matched runs get identical negatives
                          whatever the context graph.
      encoder_type        "rgcn" (default) or "none": the no-message-passing
                          control, free per-gene vectors with the same decoder,
                          targets and negatives.
    info also carries per-epoch losses and SHA-256 fingerprints of the positive
    pairs and of every negative sample used.

    Defaults are the DREAM4-validated settings. Longer training and larger
    embeddings lower the loss but lower AUPR too (1200 epochs / dim 64: loss
    0.44, AUPR 0.151 vs 0.166) - a model that can rebuild every graph exactly
    has memorised them instead of keeping what they share.
    """
    import copy, hashlib
    from ..models.relational import DirectEmbedding, DistMultDecoder, JointEncoder

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if seed is not None:
        set_seed(seed)

    names = list(adjacencies)
    n = next(iter(adjacencies.values())).shape[0]
    R = len(names)
    if target_adjacencies is not None:
        if set(target_adjacencies) != set(names):
            raise ValueError("target_adjacencies must have the same algorithms as adjacencies")
        if mask_ratio > 0 or val_frac > 0:
            raise ValueError("target_adjacencies is not combined with mask_ratio / val_frac")

    def edges_of(A, name):
        if hasattr(A, "tocoo"):                       # scipy.sparse
            A = A.tocoo()
            keep = (A.col != A.row) if directed else (A.col > A.row)
            i, j = A.row[keep], A.col[keep]
        else:
            i, j = np.nonzero(A if directed else np.triu(A, 1))
            keep = i != j; i, j = i[keep], j[keep]
        if len(i) == 0:
            raise ValueError(f"{name}: empty input topology")
        return i.astype(np.int64), j.astype(np.int64)

    ij = []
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
        ij.append((i.astype(np.int64), j.astype(np.int64)))

    code = lambda i, j: i * n + j                     # pair id (i < j when undirected)
    union = np.unique(np.concatenate([code(i, j) for i, j in ij]))
    tij = ([edges_of(target_adjacencies[a], a) for a in names]
           if target_adjacencies is not None else None)
    rel_codes = [torch.tensor(np.sort(code(i, j)), device=device) for i, j in (tij or ij)]
    if exclude_positives not in (False, True, "union", "relation"):
        raise ValueError("exclude_positives must be False, True/'union' or 'relation'")
    rng = np.random.default_rng(0 if seed is None else seed)

    # fixed validation links, removed from every channel
    val_codes = np.array([], dtype=np.int64)
    if val_frac > 0:
        val_codes = rng.choice(union, size=max(1, int(round(val_frac * len(union)))),
                               replace=False)
        ij = [(i[~np.isin(code(i, j), val_codes)], j[~np.isin(code(i, j), val_codes)])
              for i, j in ij]
    pos = [torch.tensor(np.vstack([i, j]), dtype=torch.long, device=device) for i, j in ij]
    pos_tgt = (pos if tij is None else
               [torch.tensor(np.vstack([i, j]), dtype=torch.long, device=device) for i, j in tij])
    neg_gen = (None if neg_seed is None
               else torch.Generator(device="cpu").manual_seed(int(neg_seed)))
    union_t = torch.tensor(np.sort(union), device=device)

    def mp_graph(edges):
        """message-passing graph from per-relation (2, m) edge tensors"""
        src, dst, typ = [], [], []
        for r, e in enumerate(edges):
            src += [e[0], e[1]]; dst += [e[1], e[0]]
            typ += [torch.full((e.shape[1],), r, device=device),
                    torch.full((e.shape[1],), r + R if directed else r, device=device)]
        return torch.stack([torch.cat(src), torch.cat(dst)]), torch.cat(typ)

    weighted = keep_weights or normalization is not None
    weight_lookup = []
    if weighted:
        from scipy.stats import rankdata
        for name in names:
            wi, wj = edges_of(adjacencies[name], name)
            A = adjacencies[name]
            if hasattr(A, "tocsr"):
                A = A.tocsr()
            vals = np.asarray(A[wi, wj]).ravel()
            vals = rankdata(vals) / len(vals) if keep_weights else np.ones(len(vals))
            codes = code(wi, wj); order = np.argsort(codes)
            weight_lookup.append((torch.tensor(codes[order], device=device),
                                  torch.tensor(vals[order], dtype=torch.float32, device=device)))

    def mp_weights(edges):
        if not weighted:
            return None
        out = []
        for r, e in enumerate(edges):
            keys, vals = weight_lookup[r]
            w = vals[torch.searchsorted(keys, code(e[0], e[1]))]
            out.extend([w, w])
        return torch.cat(out)

    edge_index, edge_type = mp_graph(pos)
    edge_weight = mp_weights(pos)

    feat_dim = 0 if node_features is None else node_features.shape[1]
    if encoder_type == "rgcn":
        encoder = JointEncoder(n, 2 * R if directed else R, dim, num_bases, dropout,
                               n_roles=2 if directed else 1, feat_dim=feat_dim,
                               use_identity=use_identity, weighted=weighted,
                               normalization=normalization or "symmetric").to(device)
    elif encoder_type == "none":
        if node_features is not None:
            raise ValueError("encoder_type='none' takes no node features")
        encoder = DirectEmbedding(n, dim, dropout, n_roles=2 if directed else 1).to(device)
    else:
        raise ValueError("encoder_type must be 'rgcn' or 'none'")
    reg = (torch.tensor(sorted(regulators), dtype=torch.long, device=device)
           if directed and regulators is not None else None)
    decoder = DistMultDecoder(R, dim).to(device)
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    # identity input is handled inside RGCNConv; x carries only real features
    x = (None if node_features is None else
         torch.tensor(np.asarray(node_features, dtype=np.float32), device=device))
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def sample_neg(m, r):
        if neg_gen is not None:                   # independent stream, CPU
            if reg is not None:
                neg = torch.stack([reg.cpu()[torch.randint(0, len(reg), (m,), generator=neg_gen)],
                                   torch.randint(0, n, (m,), generator=neg_gen)]).to(device)
            else:
                neg = torch.randint(0, n, (2, m), generator=neg_gen).to(device)
        elif reg is not None:
            neg = torch.stack([reg[torch.randint(0, len(reg), (m,), device=device)],
                               torch.randint(0, n, (m,), device=device)])
        else:
            neg = torch.randint(0, n, (2, m), device=device)
        if exclude_positives:
            a, b = neg
            if not directed:
                a, b = torch.minimum(a, b), torch.maximum(a, b)
            excl = rel_codes[r] if exclude_positives == "relation" else union_t
            bad = torch.isin(a * n + b, excl) | (neg[0] == neg[1])
            neg = neg[:, ~bad]
        return neg

    # validation: held-out links vs fixed non-links, scored by the mean logit
    # over all algorithm decoders
    info = {"val_auroc": [], "loss": []}
    neg_hash = hashlib.sha256()
    info["positive_sha256"] = [hashlib.sha256(np.sort((p[0] * n + p[1]).cpu().numpy()).tobytes()).hexdigest()
                               for p in pos_tgt]
    info["n_positive"] = [int(p.shape[1]) for p in pos_tgt]
    info["n_context"] = [int(p.shape[1]) for p in pos]
    if val_frac > 0:
        vi, vj = torch.tensor(val_codes // n, device=device), torch.tensor(val_codes % n, device=device)
        g = torch.Generator(device="cpu").manual_seed(12345)
        cand = []
        while sum(len(c[0]) for c in cand) < len(val_codes):
            m = 4 * len(val_codes)
            a = (reg[torch.randint(0, len(reg), (m,), generator=g)] if reg is not None
                 else torch.randint(0, n, (m,), generator=g))
            b = torch.randint(0, n, (m,), generator=g)
            if not directed:
                a, b = torch.minimum(a, b), torch.maximum(a, b)
            ok = (a != b) & ~torch.isin(a * n + b, union_t.cpu())
            cand.append((a[ok], b[ok]))
        ni = torch.cat([c[0] for c in cand])[:len(val_codes)].to(device)
        nj = torch.cat([c[1] for c in cand])[:len(val_codes)].to(device)
        val_pairs = torch.stack([torch.cat([vi, ni]), torch.cat([vj, nj])])
        val_y = np.r_[np.ones(len(val_codes)), np.zeros(len(ni))]
        best, best_state = -1.0, None

    def val_score():
        from sklearn.metrics import roc_auc_score
        encoder.eval()
        with torch.no_grad():
            z = encoder(x, edge_index, edge_type, edge_weight)
            zs, zt = (z[:, :dim], z[:, dim:]) if directed else (z, None)
            s = torch.stack([decoder(zs, val_pairs, r, zt) for r in range(R)]).mean(0)
        return roc_auc_score(val_y, s.cpu().numpy())

    for epoch in range(epochs):
        encoder.train(); opt.zero_grad()
        if mask_ratio > 0:
            vis, tgt = [], []
            for p in pos:
                perm = torch.randperm(p.shape[1], device=device)
                k = max(1, int(round(mask_ratio * p.shape[1])))
                tgt.append(p[:, perm[:k]]); vis.append(p[:, perm[k:]])
            ei, et = mp_graph(vis)
            ew = mp_weights(vis)
        else:
            tgt, ei, et = pos_tgt, edge_index, edge_type
            ew = edge_weight
        z = encoder(x, ei, et, ew)
        zs, zt = (z[:, :dim], z[:, dim:]) if directed else (z, None)
        loss = 0.0
        for r in range(R):
            p = tgt[r]
            neg = sample_neg(negatives * p.shape[1], r)
            neg_hash.update(neg.cpu().numpy().tobytes())
            lp, ln = decoder(zs, p, r, zt), decoder(zs, neg, r, zt)
            loss = loss + bce(lp, torch.ones_like(lp)) + bce(ln, torch.zeros_like(ln))
        loss = loss / R
        loss.backward(); opt.step()
        info["loss"].append(float(loss.item()))
        if val_frac > 0 and ((epoch + 1) % eval_every == 0 or epoch + 1 == epochs):
            v = val_score(); info["val_auroc"].append((epoch + 1, v))
            if v > best:
                best = v
                best_state = (copy.deepcopy(encoder.state_dict()),
                              copy.deepcopy(decoder.state_dict()))
        if verbose and (epoch + 1) % 50 == 0:
            print(f"    epoch {epoch + 1:4d}/{epochs}  loss {loss.item():.4f}")

    if val_frac > 0 and best_state is not None:
        encoder.load_state_dict(best_state[0]); decoder.load_state_dict(best_state[1])
        info["best_val_auroc"] = best
        info["best_epoch"] = max(info["val_auroc"], key=lambda t: t[1])[0]

    info["negative_sha256"] = neg_hash.hexdigest()
    encoder.eval()
    out = {}
    rows = None
    if directed and regulators is not None:
        rows = np.zeros(n, dtype=bool); rows[list(regulators)] = True
    with torch.no_grad():
        z = encoder(x, edge_index, edge_type, edge_weight)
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
    return (out, info) if return_info else out
