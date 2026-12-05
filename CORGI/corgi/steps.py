"""
CORGI in three separate steps:

    nets = corgi.run_algorithms(X, genes=..., regulators=...)   # one matrix per algorithm
    recs = corgi.reconstruct(nets, regulators=...)              # one R-GCN matrix per algorithm
    final = corgi.combine(nets, gcn=True)                       # ACAT over raw (+ R-GCN) matrices

combine() takes any matrices or edge lists - from CORGI, from a cluster run,
or from other tools - so each step can be used on its own.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

Network = Union[np.ndarray, pd.DataFrame, str, Path]
METHODS = ("acat", "rank_average", "vote")


def _read_edges(path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None)
    if not pd.api.types.is_numeric_dtype(df.iloc[:, 2]):              # header row present
        df = pd.read_csv(path)
    return df


def _edge_frame(x) -> Optional[pd.DataFrame]:
    """A 3-column edge list (regulator, target, score), or None for a matrix."""
    if isinstance(x, (str, Path)):
        return _read_edges(x)
    if isinstance(x, pd.DataFrame) and x.shape[1] == 3 and not pd.api.types.is_numeric_dtype(
            x.iloc[:, 0]):
        return x
    return None


def _collect(networks) -> Dict[str, object]:
    if isinstance(networks, (str, Path)) and str(networks).endswith(".npz"):
        return load_reconstructions(networks)
    if isinstance(networks, (str, Path)) and Path(networks).is_dir() \
            and not any(Path(networks).glob("GRN_*.csv")) and any(Path(networks).glob("*.npz")):
        out = {}
        for f in sorted(Path(networks).glob("*.npz")):      # one GCN file per algorithm
            out.update(load_reconstructions(f))
        return out
    if isinstance(networks, (str, Path)) and Path(networks).is_dir():
        files = sorted(Path(networks).glob("GRN_*.csv"))
        if not files:
            raise ValueError(f"No GRN_<name>.csv edge lists in {networks}")
        return {f.stem[4:]: f for f in files}
    if isinstance(networks, dict):
        return dict(networks)
    if isinstance(networks, (list, tuple)):
        out = {}
        for i, x in enumerate(networks):
            name = Path(x).stem.replace("GRN_", "") if isinstance(x, (str, Path)) else f"network_{i + 1}"
            out[name] = x
        return out
    raise TypeError("networks: a dict {name: matrix / edge list / file}, a list of them, "
                    "or a folder of GRN_<name>.csv files")


def _to_matrices(nets: Dict[str, object], genes: Optional[Sequence[str]]):
    edges = {k: _edge_frame(v) for k, v in nets.items()}
    if genes is None:
        g = None
        for k, v in nets.items():                       # a labelled matrix fixes the order
            if edges[k] is None and isinstance(v, pd.DataFrame):
                g = [str(x) for x in v.index]
                break
        if g is None:
            ids = set()
            for k, e in edges.items():
                if e is not None:
                    ids |= set(e.iloc[:, 0].astype(str)) | set(e.iloc[:, 1].astype(str))
            if not ids:
                raise ValueError("Unlabelled numpy matrices need genes=[...]")
            g = sorted(ids)
        genes = g
    genes = [str(x) for x in genes]
    idx = {x: i for i, x in enumerate(genes)}
    n = len(genes)
    mats = {}
    for k, v in nets.items():
        e = edges[k]
        if e is not None:
            r = e.iloc[:, 0].astype(str).map(idx)
            c = e.iloc[:, 1].astype(str).map(idx)
            ok = r.notna() & c.notna()
            if (~ok).any():
                raise ValueError(f"{k}: {int((~ok).sum())} edges name genes not in the gene list, "
                                 f"e.g. {e[~ok].iloc[0, :2].tolist()}")
            M = np.zeros((n, n), np.float32)
            M[r.to_numpy(int), c.to_numpy(int)] = e.iloc[:, 2].to_numpy(np.float32)
        else:
            if isinstance(v, pd.DataFrame):
                v = v.copy()
                v.index, v.columns = v.index.astype(str), v.columns.astype(str)
                v = v.reindex(index=genes, columns=genes).fillna(0.0)
            M = np.asarray(v, dtype=np.float32)
            if M.shape != (n, n):
                raise ValueError(f"{k}: matrix is {M.shape}, expected {n} x {n} genes")
        M = np.nan_to_num(M, nan=0.0)
        np.fill_diagonal(M, 0.0)
        mats[k] = M
    return genes, mats


def _pairs_and_scores(mats, symmetric, rows):
    from .fusion.combine import candidate_pairs
    n = next(iter(mats.values())).shape[0]
    i, j = candidate_pairs(n, symmetric, rows)
    get = (lambda M: np.maximum(M[i, j], M[j, i])) if symmetric else (lambda M: M[i, j])
    return i, j, [get(M) for M in mats.values()]


def _regulator_rows(genes, regulators, directed):
    reg_ids = None
    if regulators is not None:
        if isinstance(regulators, (str, Path)) and Path(regulators).exists():
            reg_ids = [l.strip() for l in open(regulators) if l.strip()]
        else:
            reg_ids = [str(r) for r in regulators]
    if directed is None:
        directed = reg_ids is not None
    rows = None
    if directed:
        rows = np.ones(len(genes), bool)
        if reg_ids is not None:
            rows = np.isin(genes, reg_ids)
            if not rows.any():
                raise ValueError("None of the regulators are among the genes.")
    return reg_ids, directed, rows


def _fitted_model(mats, genes, reg_ids, directed, output_dir, verbose, options):
    """Train the R-GCN on the given networks; returns the fitted Corgi."""
    from .pipeline import Corgi
    out = Path(output_dir or tempfile.mkdtemp(prefix="corgi_"))
    out.mkdir(parents=True, exist_ok=True)
    options = dict(options)
    options.setdefault("directed", directed)
    if len(genes) > 1000 and "degree" not in options and "top_x" not in options:
        options["degree"] = 2.0
    # No inference happens here; the method list only satisfies the
    # constructor. The networks are injected directly.
    m = Corgi(methods=["PEARSON"], output_dir=str(out), verbose=verbose, **options)
    m.genes = list(genes)
    m.matrices = dict(mats)
    if reg_ids is not None:
        rp = out / "regulators.txt"
        rp.write_text("\n".join(reg_ids) + "\n")
        m.regulators = rp.resolve()
    m.fit_predict()
    return m


def run_algorithms(expression, genes: Optional[Sequence[str]] = None,
                   regulators=None, methods: Union[str, Sequence[str]] = "all",
                   output_dir: Union[str, Path] = "corgi_out", samples_as_rows: bool = False,
                   time_series=None, knockouts=None, skip_slow: bool = False,
                   containers: bool = False, verbose: bool = True, **params) -> Dict[str, pd.DataFrame]:
    """
    Step 1: run the individual algorithms.

    expression: n genes x m samples (numpy array, DataFrame with gene ids as
        index, or CSV path); samples_as_rows=True for m x n.
    methods: "all" (every algorithm that fits the data), "steadystate",
        "timeseries", "fast", or names such as "GENIE3_ET,CLR,PCACMI".
    params: algorithm parameters, e.g. genie3_ntrees=500.

    Returns {algorithm: genes x genes DataFrame} (rows = regulators). Edge
    lists are also written to output_dir/lists/GRN_<name>.csv. Algorithms that
    fail are reported and left out.
    """
    from .api import _as_frame
    from .cli import CONTAINER_RUNTIMES, resolve_selection
    from .pipeline import Corgi
    from .registry import ALGORITHMS
    from .selection import select_for_data, write_selection, validate_input_paths
    from .data.dream4 import is_time_series, to_time_series
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    expr = _as_frame(expression, genes, samples_as_rows)
    expr_path = out / "expression.csv"
    expr.to_csv(expr_path)
    reg_path = None
    if regulators is not None:
        if isinstance(regulators, (str, Path)) and Path(regulators).exists():
            reg_path = Path(regulators)
        else:
            reg_path = out / "regulators.txt"
            reg_path.write_text("\n".join(map(str, regulators)) + "\n")
    validate_input_paths(time_series=time_series, knockouts=knockouts)
    if isinstance(methods, str):
        named = {t.strip() for t in methods.split(",") if t.strip() in ALGORITHMS}
        methods = resolve_selection(methods + (",containers" if containers else ""), out / "lists")
    else:
        named = set(methods)
    if time_series is None and is_time_series(expr_path):
        time_series = to_time_series(expr_path, out / "timeseries.csv")
    keep, dropped = select_for_data(methods, time_series=time_series is not None,
                                   knockouts=knockouts is not None, explicit=named)
    if skip_slow:
        dropped.update({a: "slow method excluded (skip_slow=True)" for a in keep if ALGORITHMS[a].slow})
        keep = [a for a in keep if not ALGORITHMS[a].slow]
    if not keep:
        raise ValueError("No compatible algorithms selected for the supplied data.")
    selection_file = out / "algorithm_selection.json"
    write_selection(selection_file, keep, dropped, time_series=time_series is not None,
                    knockouts=knockouts is not None)
    m = Corgi(methods=keep, allow_slow=True, verbose=verbose, output_dir=str(out), **params)
    m.infer(expr_path, time_series=time_series, knockouts=knockouts,
            regulators=reg_path, skip_failures=True)
    m.load(out / "lists", expression_file=expr_path, regulators=reg_path)
    write_selection(selection_file, keep, dropped, time_series=time_series is not None,
                    knockouts=knockouts is not None, loaded=m.matrices)
    g = list(m.genes)
    return {k: pd.DataFrame(v, index=g, columns=g) for k, v in m.matrices.items()}


def save_reconstructions(recs: Dict[str, pd.DataFrame], path, regulators=None, meta=None) -> Path:
    """Write R-GCN matrices to one compressed .npz (only regulator rows when
    regulators are given, which keeps DREAM5-size files small)."""
    import json
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(recs)
    genes = list(recs[names[0]].index)
    rows = np.arange(len(genes))
    if regulators is not None:
        rows = np.flatnonzero(np.isin(genes, list(regulators)))
    stack = np.stack([recs[k].to_numpy(np.float32)[rows] for k in names])
    np.savez_compressed(path, genes=np.array(genes), names=np.array(names), rows=rows,
                        values=stack, meta=np.array(json.dumps(meta or {})))
    return path


def load_reconstructions(path) -> Dict[str, pd.DataFrame]:
    """Read save_reconstructions() output back as {name: genes x genes DataFrame}."""
    z = np.load(path, allow_pickle=False)
    genes = [str(g) for g in z["genes"]]
    n = len(genes)
    out = {}
    for k, name in enumerate(z["names"]):
        M = np.zeros((n, n), np.float32)
        M[z["rows"]] = z["values"][k]
        out[str(name)] = pd.DataFrame(M, index=genes, columns=genes)
    return out


def reconstruct(networks, genes: Optional[Sequence[str]] = None, regulators=None,
                directed: Optional[bool] = None, output_dir=None, verbose: bool = False,
                save=None, expression=None, **options) -> Dict[str, pd.DataFrame]:
    """
    Step 2: the R-GCN. One relational graph autoencoder is trained on all the
    networks together (each network = one edge type); it returns each
    network's reconstruction - the network as the model rebuilds it from
    what all the networks share.

    networks: as for combine(). options: epochs=, iterations= (independent
    trainings averaged, default 3), seed=, degree=, ...
    save: path of a .npz to write them to (read back with load_reconstructions;
    combine(reconstructions=path) reads it directly).

    Returns {name: genes x genes DataFrame}. Networks that score too few pairs
    (coverage filter) get no reconstruction and are reported.
    """
    genes, mats = _to_matrices(_collect(networks), genes)
    reg_ids, directed, _ = _regulator_rows(genes, regulators, directed)
    if expression is not None:
        options["expression_file"] = str(expression)
    m = _fitted_model(mats, genes, reg_ids, directed, output_dir, verbose, options)
    from .fusion.combine import continuous_average
    if m.dropped:
        print(f"no reconstruction (too few scored pairs): {', '.join(m.dropped)}")
    recs = {a: pd.DataFrame(continuous_average(r for runs in d.values() for r in runs),
                            index=genes, columns=genes)
            for a, d in m.reconstructions.items()}
    if save is not None and recs:
        save_reconstructions(recs, save, regulators=reg_ids if directed else None,
                             meta={"dropped": list(m.dropped), "directed": bool(directed),
                                   "iterations": m.config.iterations, "epochs": m.config.epochs,
                                   "seed": m.config.seed, "config": m.config.to_dict()})
    return recs


def combine(networks, gcn: bool = True, method: str = "acat",
            genes: Optional[Sequence[str]] = None, regulators=None,
            directed: Optional[bool] = None, reconstructions=None,
            as_matrix: bool = False, output_dir=None, verbose: bool = False, **options):
    """
    Step 3: combine many networks into one.

    networks : any of
        - {name: network}; a network is a genes x genes matrix (numpy array,
          or DataFrame with gene ids as index and columns; rows = regulators,
          columns = targets), a 3-column edge list (regulator, target, score),
          or the path of an edge-list CSV;
        - a list of the same (names from file names);
        - a folder of GRN_<name>.csv edge lists (CORGI / GENECI output).
    gcn : True (CORGI's default) - also train the R-GCN on the networks and
        combine each network's raw scores AND its reconstruction as separate
        members. False - combine the given matrices only (any matrices work).
    method : "acat" (Cauchy combination, default), "rank_average", "vote".
    reconstructions : R-GCN matrices you already have (from reconstruct()),
        added as members instead of training again.
    genes : gene order, needed only for unlabelled numpy matrices.
    regulators : candidate regulators (ids or a file); scores regulator ->
        target pairs (directed). Default: undirected pairs.
    options : R-GCN settings (epochs=, iterations=, seed=, degree=, ...).

    Returns the ranked edge list (regulator, target, score, rank), or the
    genes x genes DataFrame with as_matrix=True. Scores rank pairs; they are
    not probabilities.
    """
    from .fusion.combine import acat_combine
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    nets = _collect(networks)
    if len(nets) < 2 and not gcn and reconstructions is None:
        raise ValueError("Need at least two networks to combine.")
    genes, mats = _to_matrices(nets, genes)
    n = len(genes)
    reg_ids, directed, rows = _regulator_rows(genes, regulators, directed)
    symmetric = not directed

    raw, recs = dict(mats), {}
    if reconstructions is not None:
        _, recs = _to_matrices(_collect(reconstructions), genes)
    elif gcn:
        m = _fitted_model(mats, genes, reg_ids, directed, output_dir, verbose,
                          {**options, "combine": "acat"})
        if method == "acat":
            F = m.fused                          # identical to `corgi run`
            raw = None
        else:
            from .fusion.combine import continuous_average
            recs = {a: continuous_average(r for runs in d.values() for r in runs)
                    for a, d in m.reconstructions.items()}
            raw = {a: M for a, M in raw.items() if a not in m.dropped}
    if raw is not None:
        members = {**raw, **{f"{k} (R-GCN)": v for k, v in recs.items()}}
        if method == "acat":
            F = acat_combine(raw, recs, symmetric=symmetric, rows=rows)
        else:
            i, j, vals = _pairs_and_scores(members, symmetric, rows)
            if method == "rank_average":
                v = np.mean([pd.Series(x).rank().to_numpy() for x in vals], 0) / len(vals[0])
            else:
                v = np.zeros(len(vals[0]))
                for x in vals:
                    v[np.lexsort((np.arange(len(x)), -x))[:n]] += 1
                v += 1e-3 * np.mean([pd.Series(x).rank(pct=True).to_numpy() for x in vals], 0)
            F = np.zeros((n, n), np.float32)
            F[i, j] = v
            if symmetric:
                F[j, i] = v

    if as_matrix:
        return pd.DataFrame(F, index=genes, columns=genes)
    if symmetric:
        a, b = np.triu_indices(n, 1)
    else:
        a, b = np.nonzero(~np.eye(n, dtype=bool) & (rows[:, None] if rows is not None else True))
    v = F[a, b]
    keep = v > 0
    a, b, v = a[keep], b[keep], v[keep]
    o = np.argsort(-v, kind="stable")
    g = np.asarray(genes)
    return pd.DataFrame({"regulator": g[a[o]], "target": g[b[o]], "score": v[o],
                         "rank": np.arange(1, len(o) + 1)})
