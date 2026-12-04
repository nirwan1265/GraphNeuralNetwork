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
import argparse, time
from pathlib import Path

import pandas as pd

from corgi.steps import _collect, _to_matrices, combine


def gene_order(expr):
    return [str(g) for g in pd.read_csv(expr, index_col=0, usecols=[0]).index]


def run(bench: Path, results: Path, d: str, methods, modes):
    b, r = bench / d, results / d
    if not (r / "lists").is_dir():
        return
    genes = gene_order(b / "expression.csv")
    regs = [l.strip() for l in open(b / "regulators.txt") if l.strip()] \
        if (b / "regulators.txt").exists() else None
    t = time.time()
    _, raw = _to_matrices(_collect(r / "lists"), genes)
    src = {"none": None,
           "separate": r / "gcn" if (r / "gcn").is_dir() and any((r / "gcn").glob("*.npz")) else None,
           "joint": r / "rgcn.npz" if (r / "rgcn.npz").exists() else None}
    out = r / "fused"; out.mkdir(exist_ok=True)
    print(f"== {d}: {len(raw)} networks ({time.time() - t:.0f}s to load)", flush=True)
    for mode in modes:
        if mode != "none" and src[mode] is None:
            print(f"   gcn-{mode}: no GCN files yet - skipped"); continue
        recs = None
        if mode != "none":
            _, recs = _to_matrices(_collect(src[mode]), genes)
            recs = {k: v for k, v in recs.items() if k.split(" [")[0] in raw}
        for m in methods:
            e = combine(raw, genes=genes, gcn=False, method=m, regulators=regs,
                        reconstructions=recs if recs else None)
            e.to_csv(out / f"{m}_gcn-{mode}.csv", index=False)
            print(f"   {m:12s} gcn-{mode:8s} ({len(raw)} raw + {len(recs or {})} GCN members)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, default=Path("benchmarks"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--dataset", action="append")
    ap.add_argument("--methods", default="acat,vote,rank_average")
    ap.add_argument("--gcn", default="none,separate,joint")
    a = ap.parse_args()
    names = a.dataset or sorted(p.name for p in a.results.iterdir() if (p / "lists").is_dir())
    for d in names:
        run(a.bench, a.results, d, a.methods.split(","), a.gcn.split(","))
