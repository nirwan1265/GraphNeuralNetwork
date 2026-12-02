"""
Build the benchmark inputs in the layout the Slurm scripts expect:

    benchmarks/<name>/expression.csv   genes x samples (first column = gene id)
    benchmarks/<name>/regulators.txt   candidate regulators (DREAM5 only)
    benchmarks/<name>/timeseries.csv   time-series view (DREAM4 only)
    benchmarks/<name>/gold.tsv         gold standard - used ONLY for scoring
    benchmarks/<name>/meta.json        how to score (undirected / directed)

Usage:
    python hpc/prepare_benchmarks.py --dream4 path/to/Database.DREAM4 \
        --dream5 path/to/DREAM5_network_inference_challenge --out benchmarks
"""
import argparse, json, shutil, sys
from pathlib import Path

import pandas as pd


def dream4(src: Path, out: Path):
    from multigcn.data.dream4 import to_time_series
    for k in range(1, 6):
        d = out / f"dream4_{k}"; d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / "EXP" / f"dream4_100_0{k}_exp.csv", d / "expression.csv")
        to_time_series(d / "expression.csv", d / "timeseries.csv")
        shutil.copyfile(src / "GS" / f"dream4_100_0{k}_gs.csv", d / "gold.tsv")
        json.dump({"name": f"DREAM4 size100 network {k}", "eval": "undirected",
                   "regulators": False, "time_series": True}, open(d / "meta.json", "w"), indent=1)
        print(f"dream4_{k}: {sum(1 for _ in open(d / 'expression.csv')) - 1} genes")


D5 = {1: ("dream5_net1_insilico", "in silico"), 3: ("dream5_net3_ecoli", "E. coli"),
      4: ("dream5_net4_yeast", "S. cerevisiae")}


def dream5(src: Path, out: Path):
    for net, (name, org) in D5.items():
        base = src / f"Network{net}"
        d = out / name; d.mkdir(parents=True, exist_ok=True)
        X = pd.read_csv(base / "input data" / f"net{net}_expression_data.tsv", sep="\t")
        X.T.to_csv(d / "expression.csv", index_label="gene")        # samples x genes -> genes x samples
        tfs = [t.strip() for t in open(base / "input data" / f"net{net}_transcription_factors.tsv") if t.strip()]
        tfs = [t for t in tfs if t in set(X.columns)]
        (d / "regulators.txt").write_text("\n".join(tfs) + "\n")
        shutil.copyfile(base / "gold standard" / f"DREAM5_NetworkInference_GoldStandard_Network{net}.tsv", d / "gold.tsv")
        json.dump({"name": f"DREAM5 network {net} ({org})", "eval": "directed",
                   "regulators": True, "time_series": False}, open(d / "meta.json", "w"), indent=1)
        print(f"{name}: {X.shape[1]} genes x {X.shape[0]} samples, {len(tfs)} regulators")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dream4", type=Path, help="folder with EXP/ and GS/ (Database.DREAM4)")
    ap.add_argument("--dream5", type=Path, help="DREAM5_network_inference_challenge folder")
    ap.add_argument("--out", type=Path, default=Path("benchmarks"))
    a = ap.parse_args()
    if not (a.dream4 or a.dream5):
        sys.exit("give --dream4 and/or --dream5")
    if a.dream4: dream4(a.dream4, a.out)
    if a.dream5: dream5(a.dream5, a.out)
