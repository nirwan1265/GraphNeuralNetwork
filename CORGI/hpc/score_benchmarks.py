"""
Score every algorithm and the Corgi output against the gold standard.
The gold standard is read here and nowhere else in the pipeline.

DREAM4 (eval "undirected"): every gene pair once, both directions merged.
A "<family> mean" column averages the 5 networks of each DREAM4 set.
DREAM5 (eval "directed"): regulator -> target pairs listed in the gold
standard (the official DREAM5 convention: unlabelled pairs are not scored).

Usage:
    python hpc/score_benchmarks.py --bench benchmarks --results results [--dataset dream4_ts100_1]
Writes results/<dataset>/scores.csv and results/summary.csv.
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from corgi.data.loaders import load_edge_list
from corgi.evaluation.metrics import load_gold_standard

# Algorithms whose scores have no direction (pair scored by the max of both orders)
UNDIRECTED = {"PEARSON", "WGCNA", "PCIT", "CLR", "MRNET", "MRNETB", "ARACNE", "C3NET",
              "BC3NET", "GENENET", "GLASSO", "PPCOR", "PIDC", "PUC", "BNLEARN"}


def genes_of(expr):
    return list(pd.read_csv(expr, index_col=0, usecols=[0]).index)


def score_dataset(bench: Path, results: Path, name: str) -> pd.DataFrame:
    b, r = bench / name, results / name
    meta = json.load(open(b / "meta.json"))
    genes = genes_of(b / "expression.csv"); n = len(genes); gp = {g: i for i, g in enumerate(genes)}
    gold = next(p for p in b.iterdir() if p.stem == "gold")
    if meta["eval"] == "undirected":
        G = load_gold_standard(gold, genes); iu = np.triu_indices(n, 1)
        y = (np.maximum(G, G.T)[iu] > 0).astype(int)
        pick = lambda M, alg: np.maximum(M, M.T)[iu]
    else:
        gs = pd.read_csv(gold, sep="\t", header=None)
        gs = gs[gs[0].isin(gp) & gs[1].isin(gp)]
        I, J = gs[0].map(gp).to_numpy(), gs[1].map(gp).to_numpy(); y = gs[2].to_numpy().astype(int)
        pick = lambda M, alg: np.maximum(M[I, J], M[J, I]) if alg in UNDIRECTED else M[I, J]
    rows = []
    for f in sorted((r / "lists").glob("GRN_*.csv")):
        alg = f.stem[4:]
        try:
            s = pick(load_edge_list(f, genes), alg)
        except Exception as e:                      # a broken list is reported, not fatal
            rows.append(dict(dataset=name, method=alg, kind="algorithm", error=str(e)[:200])); continue
        rows.append(dict(dataset=name, method=alg, kind="algorithm", coverage=float((s > 0).mean()),
                         aupr=average_precision_score(y, s), auroc=roc_auc_score(y, s)))
    from corgi.steps import load_reconstructions
    gcn = {}
    for f in sorted((r / "gcn").glob("*.npz")) if (r / "gcn").is_dir() else []:
        gcn.update(load_reconstructions(f))          # one GCN per algorithm (default)
    if (r / "rgcn.npz").exists():
        gcn.update({f"{k} [joint]": v for k, v in load_reconstructions(r / "rgcn.npz").items()})
    if gcn:                                          # each algorithm after its GCN
        for alg, M in gcn.items():
            Mv = M.reindex(index=genes, columns=genes).fillna(0).to_numpy()
            s = pick(Mv, alg)
            rows.append(dict(dataset=name, method=f"{alg} (GCN)", kind="gcn",
                             aupr=average_precision_score(y, s), auroc=roc_auc_score(y, s)))
    fused = sorted((r / "fused").glob("*.csv")) if (r / "fused").is_dir() else []
    if not fused and (r / "fused_edges.csv").exists():
        fused = [r / "fused_edges.csv"]
    for fe in fused:                                  # every CORGI variant
        label = "CORGI" if fe.name == "fused_edges.csv" else f"CORGI {fe.stem}"
        e = pd.read_csv(fe)
        M = np.zeros((n, n), np.float32)
        M[e.regulator.map(gp).to_numpy(), e.target.map(gp).to_numpy()] = e.score.to_numpy()
        if meta["eval"] == "undirected":
            M = np.maximum(M, M.T)
        s = pick(M, "CORGI") if meta["eval"] == "undirected" else M[I, J]
        rows.append(dict(dataset=name, method=label, kind="combined",
                         aupr=average_precision_score(y, s), auroc=roc_auc_score(y, s)))
    df = pd.DataFrame(rows)
    if "aupr" in df:
        df = df.sort_values("aupr", ascending=False)
    df["positives"] = int(y.sum()); df["scored_pairs"] = len(y)
    df.to_csv(r / "scores.csv", index=False)
    return df


def summary(results: Path) -> pd.DataFrame:
    parts = [pd.read_csv(p) for p in sorted(results.glob("*/scores.csv"))]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts)
    t = df.pivot_table(index="method", columns="dataset", values="aupr")
    import re
    fams = {}
    for c in t.columns:                      # dream4_ts100_3 -> family dream4_ts100
        m = re.match(r"(.+)_\d+$", c)
        if m:
            fams.setdefault(m.group(1), []).append(c)
    for i, (fam, cols) in enumerate(sorted(fams.items())):
        if len(cols) > 1:
            t.insert(i, f"{fam} mean", t[cols].mean(axis=1))
    t = t.sort_values(t.columns[0], ascending=False)
    t.round(4).to_csv(results / "summary.csv")
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, default=Path("benchmarks"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--dataset", action="append", help="default: every dataset with results")
    a = ap.parse_args()
    names = a.dataset or sorted(p.name for p in a.results.iterdir() if (p / "lists").is_dir())
    for nm in names:
        df = score_dataset(a.bench, a.results, nm)
        print(f"\n== {nm} ==")
        print(df[[c for c in ("method", "aupr", "auroc", "coverage", "error") if c in df]].round(4).to_string(index=False))
    t = summary(a.results)
    if len(t):
        print("\nAUPR summary ->", a.results / "summary.csv")
        print(t.round(4).to_string())
