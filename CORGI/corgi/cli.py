"""
CORGI command line interface.

One entry point. Algorithm selection is a single `--algorithms` flag, and every
algorithm parameter follows the same `--<package>-<param>` pattern.

    corgi list
    corgi run expression.csv --all                 # every algorithm that fits the data (default)
    corgi run expression.csv --steady-state        # expression-only algorithms
    corgi run expression.csv --timeseries-only --time-series ts.csv
    corgi run expression.csv -a GENIE3_RF,CLR,PCACMI          # individual algorithms
    corgi run expression.csv --steady-state -a SWING --time-series ts.csv   # mix
    corgi run expression.csv --all --skip-slow     # leave out the slow ones
    corgi run expression.csv --all --containers    # add the MATLAB container tools
    corgi run expression.csv --all --genie3-ntrees 500        # algorithm parameter

Groups include slow algorithms and leave out container-only ones unless
--containers is given. Time-series and knockout algorithms are dropped (with a
note) when the run has no time series / knockouts.

Selection keywords are derived from the registry, never hardcoded, so a newly
registered algorithm joins the right groups automatically.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import Config
from .params import split_prefixed
from .pipeline import Corgi
from .registry import (ALGORITHMS, DataRequirement, Runtime, by_family,
                       by_runtime)

# --------------------------------------------------------------------------
# Algorithm selection
# --------------------------------------------------------------------------

#: Runtimes that execute inside a container rather than on the host.
CONTAINER_RUNTIMES = (Runtime.DOCKER, Runtime.PYTHON_ISOLATED)


def _keyword_groups(lists_dir: Path | None = None) -> dict:
    """Selection keywords, computed from the registry."""
    host = {n: s for n, s in ALGORITHMS.items() if s.runtime not in CONTAINER_RUNTIMES}
    steady = [n for n, s in host.items()
              if s.requires in (DataRequirement.STEADY_STATE, DataRequirement.EITHER)]
    ts = [n for n, s in host.items() if s.requires is DataRequirement.TIME_SERIES]
    ko = [n for n, s in host.items() if s.requires is DataRequirement.KNOCKOUT]
    groups = {
        # Every host algorithm, slow ones included; algorithms whose data the
        # run lacks (time series, knockouts) are dropped later in cmd_run.
        "all": steady + ts + ko,
        "steadystate": steady,
        "timeseries": ts,
        "knockout": ko,
        "fast": [n for n in steady + ts + ko if not ALGORITHMS[n].slow],
        "local": [n for n in steady + ts + ko if not ALGORITHMS[n].slow],   # old name of 'fast'
        "python": [n for n, s in host.items() if s.runtime is Runtime.PYTHON],
        "r": [n for n, s in host.items() if s.runtime is Runtime.R],
        "containers": [n for n, s in ALGORITHMS.items() if s.runtime in CONTAINER_RUNTIMES],
        "everything": list(ALGORITHMS),
    }
    groups["docker"] = groups["containers"]
    for family, names in by_family().items():
        groups.setdefault(family, [n for n in names if n in host])
    groups["slow"] = sorted(n for n, s in ALGORITHMS.items() if s.slow)
    if lists_dir and lists_dir.is_dir():
        groups["cached"] = sorted(p.stem[len("GRN_"):]
                                  for p in lists_dir.glob("GRN_*.csv"))
    return groups


def resolve_selection(value: str, lists_dir: Path | None = None) -> list:
    """
    '--algorithms' accepts a keyword, an explicit comma-separated list, or a
    mix. Unknown names fail loudly rather than being silently dropped: a
    quietly missing algorithm looks exactly like a bad result downstream.
    """
    groups = _keyword_groups(lists_dir)
    selected, unknown = [], []
    for token in (t.strip() for t in value.split(",") if t.strip()):
        if token in groups:
            selected.extend(groups[token])
        elif token in ALGORITHMS:
            selected.append(token)
        else:
            unknown.append(token)

    if unknown:
        raise SystemExit(
            f"Unknown algorithm or keyword: {', '.join(unknown)}\n"
            f"Keywords: {', '.join(sorted(groups))}\n"
            f"Algorithms: {', '.join(sorted(ALGORITHMS))}"
        )
    # De-duplicate, preserving order.
    return list(dict.fromkeys(selected))


# --------------------------------------------------------------------------
# --<package>-<param> parsing
# --------------------------------------------------------------------------

def parse_algorithm_params(extras: list) -> dict:
    """
    Turn ['--genie3-ntrees', '500', '--bnlearn-R', '20'] into
    {'genie3_ntrees': 500, 'bnlearn_R': 20}.

    Values are left as strings where ambiguous; ParamSpec.validate casts and
    range-checks them before anything runs.
    """
    prefixes = {s.param_prefix for s in ALGORITHMS.values() if s.param_prefix}
    out, i = {}, 0
    while i < len(extras):
        token = extras[i]
        if not token.startswith("--"):
            raise SystemExit(f"Unexpected argument: {token}")
        body = token[2:]
        value = None
        if "=" in body:
            body, value = body.split("=", 1)

        key = body.replace("-", "_")
        # Prefix may itself contain an underscore, so match against the
        # registry rather than splitting on the first separator.
        if split_prefixed(key, list(prefixes)) is None:
            raise SystemExit(
                f"Unknown option --{body}. Algorithm parameters are "
                f"--<package>-<param>, e.g. --genie3-ntrees 500.\n"
                f"Known packages: {', '.join(sorted(prefixes))}"
            )
        if value is None:
            if i + 1 >= len(extras):
                raise SystemExit(f"--{body} needs a value")
            value = extras[i + 1]
            i += 1
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except (TypeError, ValueError):
                continue
        out[key] = value
        i += 1
    return out


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def cmd_list(args, extras):
    print(f"{len(ALGORITHMS)} registered algorithm(s)\n")
    for family, names in by_family().items():
        print(f"  {family}")
        for n in names:
            s = ALGORITHMS[n]
            need = "" if s.requires is DataRequirement.STEADY_STATE \
                else f"  <{s.requires.value}>"
            params = (f"  [--{s.param_prefix}-*]" if s.param_prefix else "")
            print(f"    {s.name:<15} {s.runtime.value:<16} "
                  f"{s.library:<22}{need}{params}")
        print()
    print("Selection keywords for --algorithms:")
    for key, names in sorted(_keyword_groups().items()):
        print(f"  {key:<20} {len(names):>2}")


def cmd_run(args, extras):
    if args.gold_standard:
        raise SystemExit("Use hpc/score_benchmarks.py after freezing predictions; run never reads labels.")
    algo_params = parse_algorithm_params(extras)
    output = Path(args.output)
    lists_dir = output / "lists"
    tokens = [t for t in (args.algorithms or "").split(",") if t.strip()]
    group_flags = [g for g, on in (("all", args.all), ("steadystate", args.steady_state),
                                   ("timeseries", args.timeseries_only)) if on]
    if args.containers:
        group_flags.append("containers")
    if not tokens and not group_flags:
        group_flags = ["all"]
    named = {t for t in tokens if t in ALGORITHMS}          # asked for by name
    methods = resolve_selection(",".join(group_flags + tokens), lists_dir)
    if args.skip_slow:
        methods = [m for m in methods if not ALGORITHMS[m].slow or m in named]

    # Filter both fresh and cached runs; incompatible explicit names fail loudly.
    from .data.dream4 import is_time_series
    from .selection import select_for_data, write_selection, validate_input_paths
    have_ts = bool(args.time_series) or is_time_series(args.expression)
    try:
        validate_input_paths(time_series=args.time_series, knockouts=args.knockouts)
        methods, dropped = select_for_data(methods, time_series=have_ts,
                                          knockouts=bool(args.knockouts), explicit=named,
                                          cache_dir=lists_dir if args.use_cached else None)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if dropped:
        print("Excluded by input requirements:")
        for name, reason in dropped.items():
            print(f"  {name}: {reason}")
    if not methods:
        raise SystemExit("No algorithms selected.")
    slow = [m for m in methods if ALGORITHMS[m].slow]
    if slow:
        print(f"Slow ({len(slow)}): {', '.join(slow)} - --skip-slow leaves them out\n")

    n_container = sum(1 for m in methods
                      if ALGORITHMS[m].runtime in CONTAINER_RUNTIMES)
    if n_container:
        print(f"{n_container} of {len(methods)} selected algorithm(s) run in a "
              f"container (Docker, or Apptainer on HPC); images are pulled on "
              f"first use.\n")

    cfg = Config.from_file(args.config) if args.config else Config()
    cfg.output_dir = str(output)
    if args.top_x is not None:
        cfg.top_x = args.top_x
    if args.degree is not None:
        cfg.degree = args.degree
    elif args.top_x is None and cfg.degree is None:
        with open(args.expression) as fh:          # gene count without loading
            n_genes = sum(1 for _ in fh) - 1
        if n_genes > 1000:                         # 10% of thousands of genes is
            cfg.degree = 2.0                       # millions of edges; degree 2
            print(f"{n_genes} genes: input graphs use degree 2 (--degree to change)")
    if args.directed or (args.regulators and not args.undirected):
        cfg.directed = True
    cfg.epochs = args.epochs
    cfg.iterations = args.iterations
    if args.device:
        cfg.device = args.device
    for key in ("model", "combine", "fusion_weights", "input_blend", "vote_depth",
                "feature_mode", "n_components", "keep_weights", "normalization"):
        if getattr(args, key) is not None:
            setattr(cfg, key, getattr(args, key))

    try:
        model = Corgi(methods=methods, config=cfg, allow_slow=True,
                         **algo_params)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    print(model.plan(), "\n")
    if args.dry_run:
        return

    selection_file = output / "algorithm_selection.json"
    write_selection(selection_file, methods, dropped, time_series=have_ts,
                    knockouts=bool(args.knockouts))
    start = time.time()

    # Time series: convert automatically when the input looks like DREAM4 and
    # anything selected needs it.
    ts_path = args.time_series
    needs_ts = any(ALGORITHMS[m].requires is DataRequirement.TIME_SERIES
                   for m in methods)
    if needs_ts and ts_path is None:
        from .data.dream4 import is_time_series, to_time_series
        if is_time_series(args.expression):
            ts_path = (output / (Path(args.expression).stem
                                 + "_timeseries.csv")).resolve()
            ts_path.parent.mkdir(parents=True, exist_ok=True)
            to_time_series(args.expression, ts_path)
            print(f"Time-series view -> {ts_path}\n")

    if not args.use_cached:
        model.infer(args.expression, time_series=ts_path,
                    knockouts=args.knockouts, regulators=args.regulators,
                    skip_failures=not args.strict)

    model.load(lists_dir, expression_file=args.expression, regulators=args.regulators)
    write_selection(selection_file, methods, dropped, time_series=have_ts,
                    knockouts=bool(args.knockouts), loaded=model.matrices)
    print(f"\n{len(model.matrices)} algorithm matrices: "
          f"{', '.join(sorted(model.matrices))}")

    if args.no_fuse:
        print(f"\nInference only. Edge lists -> {lists_dir}")
        print(f"elapsed {time.time() - start:.0f}s")
        return

    model.fit_predict()
    print(f"\nRanked edges  -> {model.save_edges()}")
    n = len(model.genes)
    if args.save_matrices == "yes" or (args.save_matrices == "auto" and n <= 2000):
        print(f"Fused network -> {model.save()}")
        model.save_matrices()
    else:
        print("(dense genes x genes matrices not written at this size; "
              "--save-matrices yes to force)")

    print(f"\nelapsed {time.time() - start:.0f}s")


def _gene_order(expression):
    import pandas as pd
    return [str(g) for g in pd.read_csv(expression, index_col=0, usecols=[0]).index]


def _regs(path):
    return [l.strip() for l in open(path) if l.strip()] if path else None


def cmd_reconstruct(args, extras):
    """R-GCN on a folder of edge lists -> one .npz of reconstructions."""
    from .steps import reconstruct
    opts = {"epochs": args.epochs, "iterations": args.iterations, "seed": args.seed}
    if args.degree is not None:
        opts["degree"] = args.degree
    if args.device:
        opts["device"] = args.device
    for key in ("feature_mode", "n_components", "keep_weights", "normalization", "model"):
        if getattr(args, key, None) is not None:
            opts[key] = getattr(args, key)
    genes = _gene_order(args.expression)
    regs = _regs(args.regulators)
    recs = reconstruct(args.lists, genes=genes, regulators=regs, save=args.output, expression=args.expression,
                       verbose=True, output_dir=None, **opts)   # private temp dir: parallel jobs never collide
    print(f"\n{len(recs)} R-GCN matrices -> {args.output}" if recs else
          "\nNo R-GCN matrix: the network scores too few pairs (coverage filter).")


def cmd_combine(args, extras):
    """ACAT (or rank_average / vote) over edge lists and, optionally, saved R-GCN matrices."""
    from .steps import combine
    genes = _gene_order(args.expression)
    regs = _regs(args.regulators)
    e = combine(args.lists, gcn=False, method=args.method, genes=genes, regulators=regs,
                reconstructions=args.reconstructions)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    e.to_csv(args.output, index=False)
    print(f"{len(e)} ranked edges -> {args.output}")


def cmd_tune(args, extras):
    if extras:
        raise SystemExit(f"Unexpected tuning arguments: {extras}")
    import pandas as pd
    import torch
    import yaml
    from .tuning.heldout import tune
    torch.set_num_threads(args.threads)
    expr = pd.read_csv(args.expression, index_col=0)
    grid = yaml.safe_load(Path(args.grid).read_text())
    tune(args.lists, list(expr.index.astype(str)), grid, regulators=_regs(args.regulators),
         expression=expr.to_numpy(), masks=args.masks, seed=args.seed,
         target_top_x=args.target_top_x, target_degree=args.target_degree,
         config_index=args.config_index, output=args.output, save=args.save)


def main():
    ap = argparse.ArgumentParser(
        prog="corgi",
        description="CORGI: GRN inference by combining many algorithms (R-GCN + ACAT).",
        epilog="Algorithm parameters use --<package>-<param>, "
               "e.g. --genie3-ntrees 500 --bnlearn-R 20. "
               "Run `corgi list` to see them all.")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="Show algorithms and selection keywords") \
        .set_defaults(func=cmd_list)

    t = sub.add_parser("tune", help="Select GCN settings by held-out algorithm edges only")
    t.add_argument("lists")
    t.add_argument("--expression", required=True)
    t.add_argument("--grid", required=True, help="YAML/JSON grid or explicit configuration list")
    t.add_argument("--regulators")
    t.add_argument("--masks", type=int, default=3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threads", type=int, default=1)
    t.add_argument("--target-top-x", type=float, default=.1)
    t.add_argument("--target-degree", type=float)
    t.add_argument("--config-index", type=int, help="one grid entry per Slurm array task")
    t.add_argument("--save", help="save selected per-algorithm reconstructions with tuning metadata")
    t.add_argument("-o", "--output", default="tuning.json")
    t.set_defaults(func=cmd_tune)

    p = sub.add_parser("run", help="Run the pipeline")
    p.add_argument("expression", help="Expression CSV (genes x samples)")
    sel = p.add_argument_group("algorithm selection (combine freely; default --all)")
    sel.add_argument("--all", action="store_true",
                     help="every algorithm that fits the data: expression-only ones always, "
                          "time-series ones with --time-series, knockout ones with --knockouts")
    sel.add_argument("--steady-state", action="store_true",
                     help="the expression-only algorithms")
    sel.add_argument("--timeseries-only", action="store_true",
                     help="the algorithms that need a time series (give --time-series)")
    sel.add_argument("-a", "--algorithms", default="",
                     help="individual algorithms and/or keywords, comma separated "
                          "(e.g. GENIE3_ET,CLR,PCACMI or python, r, fast, mutual_information; "
                          "see `corgi list`)")
    sel.add_argument("--skip-slow", action="store_true",
                     help="leave out slow algorithms that were not named individually")
    sel.add_argument("--containers", action="store_true",
                     help="add the container-only MATLAB tools (Docker or Apptainer)")
    p.add_argument("-o", "--output", default="corgi_output")
    p.add_argument("-g", "--gold-standard",
                   help="disabled here; score separately with hpc/score_benchmarks.py")
    p.add_argument("-c", "--config", help="JSON/YAML config file")
    p.add_argument("--time-series", type=Path,
                   help="Explicit time-series CSV (first column 'time'). "
                        "Auto-generated for DREAM4 input when needed.")
    p.add_argument("--allow-slow", action="store_true",
                   help=argparse.SUPPRESS)   # slow algorithms are always allowed now; kept for old scripts
    p.add_argument("--regulators", type=Path,
                   help="Candidate regulators (e.g. TFs), one gene id per line. "
                        "GENIE3_RF/ET, GRNBOOST2, ELASTICNET and PORTIA use only "
                        "these as predictors.")
    p.add_argument("--knockouts", type=Path,
                   help="Single-gene knockout experiments (one row each; DREAM "
                        "layout or a first column 'knockout'). Needed by "
                        "KO_ZSCORE, used by PORTIA.")
    p.add_argument("--no-fuse", action="store_true",
                   help="Run inference only; skip the GCN and fusion")
    p.add_argument("--use-cached", action="store_true",
                   help="Skip inference; use existing edge lists")
    p.add_argument("--strict", action="store_true",
                   help="Stop on the first algorithm failure")
    p.add_argument("--dry-run", action="store_true",
                   help="Show the plan and exit")
    p.add_argument("--top-x", type=float,
                   help="share of pairs kept per input graph (default 0.10; "
                        "above 1,000 genes degree 2 is used instead)")
    p.add_argument("--degree", type=float,
                   help="average neighbours per gene in each input graph "
                        "(overrides --top-x)")
    p.add_argument("--directed", action="store_true",
                   help="score regulator -> target (default when --regulators is given)")
    p.add_argument("--undirected", action="store_true",
                   help="score undirected pairs even with --regulators")
    p.add_argument("--save-matrices", choices=["auto", "yes", "no"], default="auto",
                   help="write dense genes x genes CSVs per algorithm "
                        "(auto: only up to 2,000 genes)")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--device")
    p.add_argument("--feature-mode", choices=["identity", "expression", "expression+identity"])
    p.add_argument("--n-components", type=int)
    p.add_argument("--keep-weights", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--normalization", choices=["symmetric", "random-walk"])
    p.add_argument("--model", choices=["joint", "separate", "vote"],
                   help="joint (default): one GAE over all algorithms; "
                        "separate: one GAE per algorithm; vote: no model, "
                        "each algorithm votes for its top pairs")
    p.add_argument("--vote-depth", type=float,
                   help="model=vote: votes per algorithm = depth x n_genes (default 1)")
    p.add_argument("--combine", choices=["acat", "blend"],
                   help="acat (default): ACAT of raw scores and reconstructions; "
                        "blend: previous default (weighted reconstructions + "
                        "50/50 raw rank-average)")
    p.add_argument("--fusion-weights", choices=["agreement", "flat"])
    p.add_argument("--input-blend", type=float,
                   help="combine=blend: share of the raw-score rank-average "
                        "(default 0.5; 0 = model only)")
    p.set_defaults(func=cmd_run)

    r = sub.add_parser("reconstruct",
                       help="R-GCN on saved edge lists -> GCN matrices (.npz); no combining")
    r.add_argument("lists", help="folder of GRN_<name>.csv edge lists")
    r.add_argument("--expression", required=True, help="expression CSV (for the gene order)")
    r.add_argument("--regulators", help="regulators file -> directed regulator -> target")
    r.add_argument("-o", "--output", default="rgcn.npz")
    r.add_argument("--epochs", type=int, default=300)
    r.add_argument("--iterations", type=int, default=3, help="independent trainings averaged")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--degree", type=float, help="input graph density (auto: 2 above 1,000 genes)")
    r.add_argument("--device")
    r.add_argument("--model", choices=["joint", "separate"])
    r.add_argument("--feature-mode", choices=["identity", "expression", "expression+identity"])
    r.add_argument("--n-components", type=int)
    r.add_argument("--keep-weights", action=argparse.BooleanOptionalAction, default=None)
    r.add_argument("--normalization", choices=["symmetric", "random-walk"])
    r.set_defaults(func=cmd_reconstruct)

    c = sub.add_parser("combine", help="combine edge lists (+ saved GCN matrices) into one network")
    c.add_argument("lists", help="folder of GRN_<name>.csv edge lists")
    c.add_argument("--expression", required=True, help="expression CSV (for the gene order)")
    c.add_argument("--reconstructions", help="GCN matrices from `corgi reconstruct`: one .npz, "
                                            "or a folder of them (one per algorithm)")
    c.add_argument("--regulators")
    c.add_argument("--method", choices=["acat", "rank_average", "vote"], default="acat")
    c.add_argument("-o", "--output", default="fused_edges.csv")
    c.set_defaults(func=cmd_combine)

    args, extras = ap.parse_known_args()
    if args.command == "list" and extras:
        raise SystemExit(f"Unexpected argument: {extras[0]}")
    args.func(args, extras)


if __name__ == "__main__":
    main()
