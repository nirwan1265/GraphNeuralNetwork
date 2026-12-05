"""One-call interface: expression matrix in, ranked regulatory edges out."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

LARGE = 1000   # genes; above this the input graphs use degree=2 (validated on DREAM5)


def _as_frame(expression, genes, samples_as_rows):
    if isinstance(expression, (str, Path)):
        df = pd.read_csv(expression, index_col=0)
    elif isinstance(expression, pd.DataFrame):
        df = expression.copy()
    else:
        X = np.asarray(expression, dtype=float)
        if X.ndim != 2:
            raise ValueError("expression must be a 2-D genes x samples matrix")
        df = pd.DataFrame(X)
        if samples_as_rows:
            df = df.T
        if genes is None:
            genes = [f"G{i + 1}" for i in range(df.shape[0])]
        df.index = list(genes)
        df.columns = [f"S{k + 1}" for k in range(df.shape[1])]
        return df
    if samples_as_rows:
        df = df.T
    if genes is not None:
        df.index = list(genes)
    return df


def infer_grn(expression: Union[np.ndarray, pd.DataFrame, str, Path],
              genes: Optional[Sequence[str]] = None,
              regulators: Optional[Union[Sequence[str], str, Path]] = None,
              methods: Union[str, Sequence[str]] = "all",
              output_dir: Union[str, Path] = "corgi_out",
              samples_as_rows: bool = False,
              time_series: Optional[Union[str, Path]] = None,
              knockouts: Optional[Union[str, Path]] = None,
              allow_slow: bool = True,
              use_cached: bool = False,
              top: Optional[int] = None,
              verbose: bool = True,
              **options) -> pd.DataFrame:
    """
    Infer a gene regulatory network from an expression matrix.

    expression: n genes x m samples (numpy array, DataFrame with gene ids as
        the index, or a CSV path). samples_as_rows=True for m x n.
    genes: gene ids for a numpy array (default G1..Gn).
    regulators: candidate regulators (e.g. TFs), a list of ids or a file with
        one per line. When given, edges are scored regulator -> target.
    methods: algorithm names and/or keywords: "all" (default; every algorithm
        that fits the data), "steadystate", "timeseries", "fast" (no slow
        ones), or names like "GENIE3_ET,CLR"; see `corgi list`.
    use_cached: reuse edge lists already in output_dir/lists (e.g. written by
        HPC jobs) instead of running the algorithms.
    options: any Config field or algorithm parameter, e.g. combine="blend",
        epochs=300, genie3_ntrees=500.

    Returns the ranked edge list (regulator, target, score, rank); also written
    to output_dir/fused_edges.csv. Score = -log10 of the ACAT-combined rank
    p-value of every algorithm's raw scores and its R-GCN reconstruction
    (combine="acat", default).
    """
    from .cli import resolve_selection
    from .pipeline import Corgi

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    expr = _as_frame(expression, genes, samples_as_rows)
    if expr.index.duplicated().any():
        raise ValueError("gene ids must be unique")
    expr_path = out / "expression.csv"
    expr.to_csv(expr_path)

    reg_path = None
    if regulators is not None:
        if isinstance(regulators, (str, Path)) and Path(regulators).exists():
            reg_path = Path(regulators)
        else:
            reg_path = out / "regulators.txt"
            reg_path.write_text("\n".join(map(str, regulators)) + "\n")

    from .registry import ALGORITHMS
    from .selection import select_for_data, write_selection, validate_input_paths
    from .data.dream4 import is_time_series, to_time_series
    validate_input_paths(time_series=time_series, knockouts=knockouts)
    if isinstance(methods, str):
        explicit = {t.strip() for t in methods.split(",") if t.strip() in ALGORITHMS}
        methods = resolve_selection(methods, out / "lists")
    else:
        explicit = set(methods)
    if time_series is None and is_time_series(expr_path):
        time_series = to_time_series(expr_path, out / "timeseries.csv")
    methods, skipped = select_for_data(methods, time_series=time_series is not None,
                                      knockouts=knockouts is not None, explicit=explicit,
                                      cache_dir=out / "lists" if use_cached else None)
    if not methods:
        raise ValueError("No compatible algorithms selected for the supplied data.")
    if skipped and verbose:
        for name, reason in skipped.items():
            print(f"skipping {name}: {reason}")
    selection_file = out / "algorithm_selection.json"
    write_selection(selection_file, methods, skipped, time_series=time_series is not None,
                    knockouts=knockouts is not None)
    options.setdefault("directed", reg_path is not None)
    if len(expr) > LARGE and "degree" not in options and "top_x" not in options:
        options["degree"] = 2.0
    m = Corgi(methods=list(methods), allow_slow=allow_slow, verbose=verbose,
                 output_dir=str(out), **options)
    if not use_cached:
        m.infer(expr_path, time_series=time_series, knockouts=knockouts,
                regulators=reg_path, skip_failures=True)
    m.load(out / "lists", expression_file=expr_path, regulators=reg_path)
    write_selection(selection_file, methods, skipped, time_series=time_series is not None,
                    knockouts=knockouts is not None, loaded=m.matrices)
    m.fit_predict()
    m.save_edges(top=top)
    return m.edges(top)
