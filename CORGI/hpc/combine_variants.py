"""
Every way of combining a dataset's networks, in one process (networks loaded once):

    method: acat | vote | rank_average
    GCN:    none      the algorithms' raw networks only
            separate  raw + each algorithm's own GCN       (results/<d>/gcn/*.npz)
            joint     raw + the joint GCN over all of them (results/<d>/rgcn.npz)

Writes results/<dataset>/fused/<method>_gcn-<mode>.csv (ranked edges). Modes
whose GCN files do not exist yet are skipped. The gold standard is not read.

    python hpc/combine_variants.py --bench benchmarks --results results [--dataset d ...]
        [--methods acat,vote,rank_average] [--gcn none,separate,joint]
"""
import argparse, json, time
from pathlib import Path

import pandas as pd

from corgi.steps import _collect, _to_matrices, combine
from corgi.registry import ALGORITHMS
from corgi.selection import select_for_data, write_selection


def gene_order(expr):
    return [str(g) for g in pd.read_csv(expr, index_col=0, usecols=[0]).index]


def run(bench: Path, results: Path, d: str, methods, modes, matched=True,
        data_aware=True, output_subdir="fused"):
    if set(modes) - {"none", "separate", "joint"}:
        raise ValueError("Unknown GCN mode")
    b, r = bench / d, results / d
    if not (r / "lists").is_dir():
        return
    genes = gene_order(b / "expression.csv")
    regs = [l.strip() for l in open(b / "regulators.txt") if l.strip()] \
        if (b / "regulators.txt").exists() else None
    t = time.time()
    _, raw = _to_matrices(_collect(r / "lists"), genes)
    meta_file = b / "meta.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    have_ts = bool(meta.get("time_series", (b / "timeseries.csv").exists()))
    excluded = {}
    if data_aware:
        known = [name for name in raw if name in ALGORITHMS]
        selected_names, excluded = select_for_data(known, time_series=have_ts,
                                                   cache_dir=r / "lists")
        raw = {name: matrix for name, matrix in raw.items()
               if name not in ALGORITHMS or name in selected_names}
        for name, why in excluded.items():
            print(f"   excluded by data requirements {name}: {why}")
        if not raw:
            raise ValueError(f"{d}: no compatible raw algorithms for the supplied data")
    src = {"none": None,
           "separate": r / "gcn" if (r / "gcn").is_dir() and any((r / "gcn").glob("*.npz")) else None,
           "joint": r / "rgcn.npz" if (r / "rgcn.npz").exists() else None}
    if Path(output_subdir).name != output_subdir or output_subdir in ("", ".", ".."):
        raise ValueError("output_subdir must be a single directory name")
    out = r / output_subdir; out.mkdir(exist_ok=True)
    print(f"== {d}: {len(raw)} networks ({time.time() - t:.0f}s to load)", flush=True)
    available = {}
    for mode in modes:
        if mode != "none" and src[mode] is None:
            print(f"   gcn-{mode}: no GCN files yet - skipped"); continue
        recs = {}
        if mode != "none":
            _, recs = _to_matrices(_collect(src[mode]), genes)
            recs = {k: v for k, v in recs.items() if k.split(" [")[0] in raw}
        available[mode] = recs
    common = set(raw)
    for mode, recs in available.items():
        if mode != "none":
            common &= {k.split(" [")[0] for k in recs}
    reasons = {}
    for name in sorted(set(raw) - common):
        reasons[name] = [f"missing {mode} reconstruction" for mode, recs in available.items()
                         if mode != "none" and name not in {k.split(" [")[0] for k in recs}]
        if (r / "gcn" / f"{name}.none").exists():
            reasons[name].append("separate coverage skip (.none)")
        print(f"   {'dropped' if matched else 'unmatched'} {name}: {', '.join(reasons[name])}")
    if matched and not common:
        raise ValueError(f"{d}: no common algorithms across {list(available)}")
    selected = {k: raw[k] for k in sorted(common if matched else raw)}
    if data_aware:
        write_selection(out / "algorithm_selection.json", sorted(raw), excluded,
                        time_series=have_ts, loaded=selected)
    print(f"   matched={matched}; available modes={','.join(available)}; algorithms={len(selected)}")
    records = []
    for mode, recs in available.items():
        if matched:
            recs = {k: v for k, v in recs.items() if k.split(" [")[0] in common}
        for m in methods:
            if len(selected) == 1 and not recs:
                # A one-member matched baseline remains a valid ranking.
                e = combine(selected, genes=genes, gcn=False, method=m, regulators=regs,
                            reconstructions={})
            else:
                e = combine(selected, genes=genes, gcn=False, method=m, regulators=regs,
                        reconstructions=recs if recs else None)
            stem = out / f"{m}_gcn-{mode}"
            e.to_csv(stem.with_suffix(".csv"), index=False)
            stem.with_suffix(".members.txt").write_text("\n".join(selected) + "\n")
            record = dict(dataset=d, method=m, mode=mode, matched=matched,
                          data_aware=data_aware, data_excluded=excluded,
                          unclassified_members=sorted(k for k in selected if k not in ALGORITHMS),
                          available_modes=list(available), raw_members=list(selected),
                          reconstruction_members=sorted(recs), dropped=reasons if matched else {})
            stem.with_suffix(".members.json").write_text(json.dumps(record, indent=2) + "\n")
            records.append(record)
            print(f"   {m:12s} gcn-{mode:8s} ({len(selected)} raw + {len(recs)} GCN members)", flush=True)
    return records


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, default=Path("benchmarks"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--dataset", action="append")
    ap.add_argument("--methods", default="acat,vote,rank_average")
    ap.add_argument("--gcn", default="none,separate,joint")
    ap.add_argument("--matched", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--data-aware", action=argparse.BooleanOptionalAction, default=True,
                    help="filter registered methods by input requirements (default); disable only to reproduce legacy runs")
    ap.add_argument("--output-subdir", default="fused", help="e.g. fused_data_type_filtered to preserve prior outputs")
    a = ap.parse_args()
    names = a.dataset or sorted(p.name for p in a.results.iterdir() if (p / "lists").is_dir())
    for d in names:
        run(a.bench, a.results, d, a.methods.split(","), a.gcn.split(","), a.matched,
            a.data_aware, a.output_subdir)
