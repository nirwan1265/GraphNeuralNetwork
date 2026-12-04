"""Label-free selection against fixed, hidden algorithm-prediction panels.

Only expression and inferred networks enter this module. Cross recovery uses
an ACAT consensus of every OTHER algorithm, with one single-graph GAE. This
is a proxy task, not a claim that algorithm agreement establishes regulation.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.metrics import average_precision_score

from ..fusion.combine import _cauchy, _rank_pvalues, candidate_pairs
from ..steps import _collect, _regulator_rows, _to_matrices, save_reconstructions
from ..topology.threshold import edge_index_from_adj, normalized_laplacian_edge_index
from ..training.train import train_gae


def expand_grid(grid):
    """Explicit list of configs, or a mapping of parameter -> candidate values."""
    if isinstance(grid, list):
        configs = [dict(c) for c in grid]
    else:
        keys = sorted(grid)
        configs = [dict(zip(keys, vals)) for vals in itertools.product(
            *[v if isinstance(v, list) else [v] for v in (grid[k] for k in keys)])]
    if not configs:
        raise ValueError("Empty configuration grid")
    allowed = {"top_x", "degree", "epochs", "hidden", "embedding_dim", "dropout", "lr",
               "weight_decay", "laplacian", "decoder"}
    for c in configs:
        if set(c) - allowed:
            raise ValueError(f"Unsupported tuning options: {sorted(set(c) - allowed)}")
        if not 0 < c.get("top_x", .1) <= 1 or c.get("degree", 1) <= 0:
            raise ValueError("top_x must be in (0,1], degree positive")
    return configs


def top_ids(values, n, config):
    budget = (config["degree"] * n / 2 if config.get("degree") is not None
              else config.get("top_x", .1) * n * (n - 1) / 2)
    valid = np.flatnonzero(np.isfinite(values) & (values > 0))
    k = min(len(valid), max(1, int(round(budget))))
    # Stable tie breaking and prefix consistency across density candidates.
    return valid[np.lexsort((valid, -values[valid]))[:k]]


def stratified_hide(ids, source, rng, fraction=.1):
    hidden = []
    for gene in np.unique(source[ids]):
        group = ids[source[ids] == gene]
        if len(group) > 1:
            hidden.extend(rng.choice(group, min(len(group) - 1, max(1, int(round(fraction * len(group))))), replace=False))
    if not hidden and len(ids) > 1:
        hidden = [rng.choice(ids)]
    return np.sort(np.asarray(hidden, dtype=np.int64))


def _digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def prepare(networks, genes, configs, regulators=None, masks=3, seed=0, target_top_x=.1,
            target_degree=None):
    """Freeze identical validation pairs across the ENTIRE configuration grid.

    Cross positives are the held-out algorithm's fixed top edges absent from
    EVERY candidate consensus topology. Evaluation negatives exclude those
    top edges and every candidate training edge. Both validation classes are
    excluded from training negatives. Masks split unordered pairs together.
    """
    genes, raw = _to_matrices(_collect(networks), genes)
    raw = {k: raw[k] for k in sorted(raw)}
    if len(raw) < 2 or masks < 1:
        raise ValueError("Need at least two algorithms and one mask")
    _, directed, rows = _regulator_rows(genes, regulators, None)
    n = len(genes)
    src, dst = candidate_pairs(n, not directed, rows)
    vectors = {k: (M[src, dst] if directed else np.maximum(M[src, dst], M[dst, src])) for k, M in raw.items()}
    del raw
    transformed = {k: _cauchy(_rank_pvalues(v)) for k, v in vectors.items()}
    ref = {"top_x": target_top_x}
    if target_degree is not None:
        ref = {"degree": target_degree}
    panels = []
    all_ids = np.arange(len(src))
    reference = next((k for k, v in vectors.items() if len(top_ids(v, n, ref)) >= 2), None)
    if reference is None:
        raise ValueError("No algorithm has enough edges for held-out recovery")
    density_configs = list({json.dumps({k: c[k] for k in ("top_x", "degree") if k in c}, sort_keys=True):
                           {k: c[k] for k in ("top_x", "degree") if k in c} for c in configs}.values())
    for ai, (name, own) in enumerate(vectors.items()):
        target = top_ids(own, n, ref)
        # Sum others directly: sum(all)-own can let own-dependent floating
        # cancellation break ties in an ostensibly held-out input.
        other = sum(v for k, v in transformed.items() if k != name) / (len(vectors) - 1)
        # A monotone positive map of the Cauchy statistic, preserving its order.
        other = _rank_pvalues(-other)
        for kind, values in (("heldout", own), ("cross", other)):
            # The plan's within-algorithm diagnostic is three masks of one
            # fixed reference algorithm. Selection averages leave-one-out
            # cross recovery over ALL algorithms, with a fixed negative panel.
            if kind == "heldout" and name != reference:
                continue
            largest = np.unique(np.concatenate([top_ids(values, n, c) for c in density_configs]))
            absent = np.setdiff1d(target, largest) if kind == "cross" else target
            eligible_neg = np.setdiff1d(all_ids, np.union1d(target, largest))
            for mask in range(masks if kind == "heldout" else 1):
                rng = np.random.default_rng(seed + ai * 1009 + mask * 37 + (kind == "cross") * 100003)
                pos = absent if kind == "cross" else stratified_hide(absent, src, rng)
                if not len(pos) or len(eligible_neg) < 5 * len(pos):
                    panels.append(dict(algorithm=name, kind=kind, mask=mask, skipped="no positives or insufficient 5:1 negatives"))
                    continue
                neg = np.sort(rng.choice(eligible_neg, 5 * len(pos), replace=False))
                pool = np.setdiff1d(all_ids, np.union1d(np.union1d(target, largest), neg))
                panels.append(dict(algorithm=name, kind=kind, mask=mask, positive=pos, negative=neg,
                                   pool=pool, values=values, positive_sha256=_digest(pos), negative_sha256=_digest(neg)))
    return dict(genes=genes, src=src, dst=dst, n=n, directed=directed,
                panels=panels, vectors=vectors, masks=masks, seed=seed,
                configs=configs, target=ref, heldout_reference=reference,
                input_sha256={k: _digest(v) for k, v in vectors.items()})


def edge_tensor(ids, prepared, mirror=False):
    src, dst = prepared["src"][ids], prepared["dst"][ids]
    if mirror:
        src, dst = np.r_[src, dst], np.r_[dst, src]
    return torch.tensor(np.vstack([src, dst]), dtype=torch.long)


def fit_graph(prepared, values, ids, config, seed, negative_pool=None, expression=None):
    n = prepared["n"]
    i, j = prepared["src"][ids], prepared["dst"][ids]
    adj = sparse.csr_matrix((np.ones(len(ids), np.float32), (i, j)), shape=(n, n))
    # Propagation may traverse either way, while directed loss targets stay ordered.
    if not prepared["directed"]:
        adj = adj + adj.T
    ei = (normalized_laplacian_edge_index(adj.toarray()) if config.get("laplacian", True)
          else edge_index_from_adj(adj.toarray()))
    positives = edge_tensor(ids, prepared, mirror=not prepared["directed"])
    if negative_pool is None:
        negative_pool = np.setdiff1d(np.arange(len(prepared["src"])), ids)
    pool = edge_tensor(negative_pool, prepared, mirror=not prepared["directed"])
    kwargs = dict(epochs=config.get("epochs", 300), hidden=config.get("hidden", 16),
                  out_channels=config.get("embedding_dim", 16), dropout=config.get("dropout", .01),
                  lr=config.get("lr", .01), weight_decay=config.get("weight_decay", 1e-8), seed=seed,
                  device="cpu", positive_edge_index=positives, negative_pool=pool)
    decoders = [config["decoder"]] if "decoder" in config else (["bilinear"] if prepared["directed"] else ["bilinear", "distance"])
    result = sum(train_gae(ei, n, decoder=d, **kwargs) for d in decoders) / len(decoders)
    np.fill_diagonal(result, 0)
    if prepared["directed"]:
        allowed = np.unique(prepared["src"])
        result[np.setdiff1d(np.arange(n), allowed)] = 0
    return result


def score_config(prepared, config, expression=None):
    start = time.monotonic()
    details = []
    for panel in prepared["panels"]:
        base = {k: v for k, v in panel.items() if k in ("algorithm", "kind", "mask", "skipped", "positive_sha256", "negative_sha256")}
        if "skipped" in panel:
            details.append(base); continue
        ids = np.setdiff1d(top_ids(panel["values"], prepared["n"], config), panel["positive"])
        if not len(ids) or not len(panel["pool"]):
            raise ValueError(f"Empty training graph or negative pool: {base}")
        assert not np.intersect1d(ids, panel["positive"]).size
        assert not np.intersect1d(ids, panel["negative"]).size
        pred = fit_graph(prepared, panel["values"], ids, config,
                         prepared["seed"] + panel["mask"], panel["pool"], expression)
        ev = np.r_[panel["positive"], panel["negative"]]
        scores = pred[prepared["src"][ev], prepared["dst"][ev]]
        if not prepared["directed"]:
            scores = np.maximum(scores, pred[prepared["dst"][ev], prepared["src"][ev]])
        y = np.r_[np.ones(len(panel["positive"])), np.zeros(len(panel["negative"]))]
        details.append({**base, "ap": float(average_precision_score(y, scores)),
                        "positive_count": int(y.sum()), "negative_count": int((1-y).sum()),
                        "training_count": len(ids)})
    scores = {}
    for kind in ("heldout", "cross"):
        by_alg = {}
        for r in details:
            if r["kind"] == kind and "ap" in r:
                by_alg.setdefault(r["algorithm"], []).append(r["ap"])
        if not by_alg:
            raise ValueError(f"No eligible {kind} panels; cannot select a model")
        scores[kind + "_score"] = float(np.mean([np.mean(v) for v in by_alg.values()]))
        scores[kind + "_algorithms"] = len(by_alg)
    return dict(config=config, **scores, seconds=time.monotonic()-start, panels=details)


def parameter_count(config, n, expression_columns=None):
    d, h = config.get("embedding_dim", 16), 2*config.get("hidden", 16)
    return n*h + h + h*h + h + h*d + d + 2*h + d*d


def choose(results, n, tolerance=.005):
    if not results or not all(np.isfinite(r["cross_score"]) for r in results):
        raise ValueError("Selection requires complete finite cross scores")
    best = max(r["cross_score"] for r in results)
    tied = [r for r in results if r["cross_score"] >= best-tolerance]
    return min(tied, key=lambda r: (parameter_count(r["config"], n),
                                    r["config"].get("epochs", 300), json.dumps(r["config"], sort_keys=True)))


def collect_results(paths):
    """Fail closed on incomplete arrays or mixed inputs/protocols."""
    reports = [json.loads(Path(p).read_text()) for p in paths]
    if not reports:
        raise ValueError("No tuning reports")
    first = reports[0]
    for report in reports[1:]:
        for key in ("input_sha256", "genes_sha256", "configs", "masks", "seed", "target", "n_genes"):
            if report[key] != first[key]:
                raise ValueError(f"Mismatched tuning tasks: {key}")
    results = [r for report in reports for r in report["results"]]
    if sorted(r["config_index"] for r in results) != list(range(len(first["configs"]))):
        raise ValueError("Incomplete or duplicate tuning configuration tasks")
    selected = choose(results, first["n_genes"])
    return {**first, "results": sorted(results, key=lambda r: r["config_index"]),
            "selected": {k: selected[k] for k in ("config", "cross_score", "heldout_score", "config_index")}}


def tune(networks, genes, configs, regulators=None, expression=None, masks=3, seed=0,
         target_top_x=.1, target_degree=None, config_index=None, output=None, save=None):
    configs = expand_grid(configs)
    prepared = prepare(networks, genes, configs, regulators, masks, seed, target_top_x, target_degree)
    indexes = range(len(configs)) if config_index is None else [config_index]
    results = []
    for idx in indexes:
        r = score_config(prepared, configs[idx], expression); r["config_index"] = idx
        results.append(r)
        print(f"config {idx}: cross={r['cross_score']:.4f} heldout={r['heldout_score']:.4f} {r['seconds']:.1f}s", flush=True)
    report = dict(protocol="algorithm recovery; fixed panels; five negatives per positive; no biological labels",
                  input_sha256=prepared["input_sha256"], genes_sha256=_digest(np.asarray(prepared["genes"], dtype="U")),
                  masks=masks, seed=seed, target=prepared["target"], n_genes=prepared["n"],
                  heldout_reference=prepared["heldout_reference"], configs=configs, results=results)
    if config_index is None:
        selected = choose(results, prepared["n"])
        report["selected"] = {k: selected[k] for k in ("config", "cross_score", "heldout_score", "config_index")}
        if save:
            recs = {}
            for name, values in prepared["vectors"].items():
                ids = top_ids(values, prepared["n"], selected["config"])
                pred = fit_graph(prepared, values, ids, selected["config"], seed, expression=expression)
                recs[name] = pd.DataFrame(pred, index=genes, columns=genes)
            save_reconstructions(recs, save, regulators=regulators, meta={"tuning": report["selected"]})
    elif save:
        raise ValueError("An array task cannot select or save final reconstructions")
    if output:
        path = Path(output); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
    return report
