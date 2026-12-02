"""
Build the benchmark inputs in the layout the Slurm scripts expect:

    benchmarks/<name>/expression.csv   genes x samples (first column = gene id)
    benchmarks/<name>/regulators.txt   candidate regulators (DREAM5 only)
    benchmarks/<name>/timeseries.csv   time-series view (DREAM4 time series only)
    benchmarks/<name>/gold.tsv         gold standard - used ONLY for scoring
    benchmarks/<name>/meta.json        how to score (undirected / directed)

Usage:
    python hpc/prepare_benchmarks.py --dream4 path/to/Database.DREAM4 \
        --dream4-multifactorial path/to/DREAM4_InSilico_Size100_Multifactorial \
        --dream4-gold path/to/DREAM4_Challenge2_GoldStandards \
        --dream5 path/to/DREAM5_network_inference_challenge --out benchmarks
"""
import argparse, json, shutil, sys
from pathlib import Path

import pandas as pd


def _meta(d, name, ts):
    json.dump({"name": name, "eval": "undirected", "regulators": False, "time_series": ts},
              open(d / "meta.json", "w"), indent=1)


def dream4_timeseries(src: Path, out: Path):
    """DREAM4 time series, 10 and 100 genes (Database.DREAM4/EXP + GS)."""
    from multigcn.data.dream4 import to_time_series
    for size in (10, 100):
        for k in range(1, 6):
            d = out / f"dream4_ts{size}_{k}"; d.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / "EXP" / f"dream4_{size:03d}_0{k}_exp.csv", d / "expression.csv")
            to_time_series(d / "expression.csv", d / "timeseries.csv")
            shutil.copyfile(src / "GS" / f"dream4_{size:03d}_0{k}_gs.csv", d / "gold.csv")
            _meta(d, f"DREAM4 time series, {size} genes, network {k}", True)
            X = pd.read_csv(d / "expression.csv", index_col=0)
            print(f"{d.name}: {X.shape[0]} genes x {X.shape[1]} samples (time series)")


def dream4_multifactorial(src: Path, gold: Path, out: Path):
    """DREAM4 multifactorial, 100 genes: steady state, no time series."""
    for k in range(1, 6):
        d = out / f"dream4_mf100_{k}"; d.mkdir(parents=True, exist_ok=True)
        X = pd.read_csv(src / f"insilico_size100_{k}_multifactorial.tsv", sep="\t")
        X.index = [f"S{i + 1}" for i in range(len(X))]
        X.T.to_csv(d / "expression.csv", index_label="gene")    # samples x genes -> genes x samples
        shutil.copyfile(gold / "Size 100 multifactorial" / f"DREAM4_GoldStandard_InSilico_Size100_multifactorial_{k}.tsv",
                        d / "gold.tsv")
        _meta(d, f"DREAM4 multifactorial, 100 genes, network {k}", False)
        print(f"{d.name}: {X.shape[1]} genes x {X.shape[0]} samples (steady state)")


D5 = {1: ("dream5_net1_insilico", "in silico"), 3: ("dream5_net3_ecoli", "E. coli"),
      4: ("dream5_net4_yeast", "S. cerevisiae")}


def dream5(src: Path, out: Path):
    for net, (name, org) in D5.items():
        base = src / f"Network{net}"
        d = out / name; d.mkdir(parents=True, exist_ok=True)
        X = pd.read_csv(base / "input data" / f"net{net}_expression_data.tsv", sep="\t")
        X.index = [f"S{i + 1}" for i in range(len(X))]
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
    ap.add_argument("--dream4", type=Path, help="folder with EXP/ and GS/ (Database.DREAM4): time series, 10 + 100 genes")
    ap.add_argument("--dream4-multifactorial", type=Path,
                    help="folder with insilico_size100_<k>_multifactorial.tsv")
    ap.add_argument("--dream4-gold", type=Path,
                    help="DREAM4_Challenge2_GoldStandards folder (for the multifactorial gold standards)")
    ap.add_argument("--dream5", type=Path, help="DREAM5_network_inference_challenge folder")
    ap.add_argument("--out", type=Path, default=Path("benchmarks"))
    a = ap.parse_args()
    if not (a.dream4 or a.dream5 or a.dream4_multifactorial):
        sys.exit("give --dream4, --dream4-multifactorial (+ --dream4-gold) and/or --dream5")
    if a.dream4: dream4_timeseries(a.dream4, a.out)
    if a.dream4_multifactorial:
        if not a.dream4_gold:
            sys.exit("--dream4-multifactorial needs --dream4-gold")
        dream4_multifactorial(a.dream4_multifactorial, a.dream4_gold, a.out)
    if a.dream5: dream5(a.dream5, a.out)
