"""
Write the Slurm job lists: one line per (dataset, algorithm).

    jobs/fast.tsv   jobs/slow.tsv   jobs/datasets.txt

Every registered algorithm that can run on the dataset is included: time-series
methods only where the benchmark has a time-series view, knockout methods
never (expression only), container methods only with --containers.
"""
import argparse, json
from pathlib import Path

from corgi.registry import ALGORITHMS, DataRequirement, Runtime
from corgi.selection import select_for_data, write_selection

CONTAINER = {Runtime.DOCKER, Runtime.PYTHON_ISOLATED}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, default=Path("benchmarks"))
    ap.add_argument("--out", type=Path, default=Path("jobs"))
    ap.add_argument("--datasets", help="comma separated (default: all in --bench)")
    ap.add_argument("-a", "--algorithms", help="comma separated subset (default: all)")
    ap.add_argument("--containers", action="store_true", help="include container-only algorithms (Apptainer)")
    a = ap.parse_args()
    names = a.datasets.split(",") if a.datasets else sorted(p.name for p in a.bench.iterdir() if (p / "expression.csv").exists())
    only = set(a.algorithms.split(",")) if a.algorithms else None
    a.out.mkdir(parents=True, exist_ok=True)
    fast, slow = [], []
    if only and only - set(ALGORITHMS):
        ap.error("Unknown algorithms: " + ", ".join(sorted(only - set(ALGORITHMS))))
    for d in names:
        mf = a.bench / d / "meta.json"          # optional for your own data
        meta = json.load(open(mf)) if mf.exists() else {"time_series": (a.bench / d / "timeseries.csv").exists()}
        requested = [alg for alg in ALGORITHMS if not only or alg in only]
        selected, excluded = select_for_data(requested, time_series=bool(meta.get("time_series")))
        if meta.get("time_series") and not (a.bench / d / "timeseries.csv").is_file():
            ap.error(f"{d}: meta.json declares time_series but timeseries.csv is missing")
        scheduled = []
        for alg in selected:
            s = ALGORITHMS[alg]
            if s.runtime in CONTAINER and not a.containers:
                excluded[alg] = "container runtime not enabled (--containers)"
                continue
            scheduled.append(alg)
            ts = int(bool(meta.get("time_series")) and s.requires in (DataRequirement.TIME_SERIES, DataRequirement.EITHER))
            (slow if s.slow else fast).append(f"{d}\t{alg}\t{ts}")
        write_selection(a.out / "selection" / f"{d}.json", scheduled, excluded,
                        time_series=bool(meta.get("time_series")))
    (a.out / "fast.tsv").write_text("\n".join(fast) + ("\n" if fast else ""))
    (a.out / "slow.tsv").write_text("\n".join(slow) + ("\n" if slow else ""))
    (a.out / "datasets.txt").write_text("\n".join(names) + "\n")
    print(f"{len(names)} datasets: {len(fast)} fast jobs, {len(slow)} slow jobs -> {a.out}/")
