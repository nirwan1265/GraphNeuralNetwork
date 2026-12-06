"""Fixed, expression-only comparison. This program never opens edge labels.

Run prepare, then infer (resumable), then aggregate. Evaluation is a separate
program and is run only after all six prediction vectors are frozen.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import warnings

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from joblib import parallel_backend

SEED = 20261130
B = 12
FRACTION = 0.8
METHODS = ("PORTIA", "ELASTICNET")
PARAMS = {
    "PORTIA": {"method": "fast", "lambda1": 0.8, "normalize": True},
    "ELASTICNET": {"l1_ratio": 0.5, "n_alphas": 50, "eps": 0.001, "n_jobs": 4},
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def inputs(repo):
    d = repo / "data/e_coli/DREAM5_network_inference_challenge/Network3/input data"
    return {"expression": d / "net3_exp_for_geneci.csv",
            "original_expression": d / "net3_expression_data.tsv",
            "metadata": d / "net3_chip_features.tsv",
            "regulators": d / "net3_transcription_factors.tsv"}


def get_data(repo):
    files = inputs(repo)
    df = pd.read_csv(files["expression"], index_col=0)
    genes = df.index.astype(str).to_numpy()
    X = df.to_numpy(dtype=np.float64).T
    original = pd.read_csv(files["original_expression"], sep="\t")
    assert original.columns.tolist() == genes.tolist()
    np.testing.assert_allclose(X, original.to_numpy(), rtol=0, atol=1e-12)
    feat = pd.read_csv(files["metadata"], sep="\t", keep_default_na=False)
    assert len(feat) == len(X)
    assert np.isfinite(X).all() and np.all(X.std(axis=0) > 0)
    tf_names = set(files["regulators"].read_text().split())
    assert tf_names.issubset(set(genes))
    reg = np.array([i for i, g in enumerate(genes) if g in tf_names], dtype=int)
    mask = np.ones((len(reg), len(genes)), dtype=bool)
    mask[np.arange(len(reg)), reg] = False
    return X, genes, feat, reg, mask


def prepare(repo, out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "protocol.json").exists():
        raise RuntimeError("Protocol already frozen; use infer/aggregate to resume.")
    X, genes, feat, reg, mask = get_data(repo)
    groups = feat["#Experiment"].astype(str).to_numpy()
    unique = np.unique(groups)
    k = int(round(FRACTION * len(unique)))
    rng = np.random.default_rng(SEED)
    splits = [{"run": "full", "samples": list(range(len(X))), "groups": unique.tolist()}]
    for b in range(B):
        chosen = np.sort(rng.choice(unique, size=k, replace=False))
        idx = np.flatnonzero(np.isin(groups, chosen))
        splits.append({"run": f"resample_{b+1:02d}", "samples": idx.tolist(), "groups": chosen.tolist()})
    src = repo / "MultiGCN/multigcn/inference/native"
    files = {**inputs(repo), "native_regression": src / "regression.py",
             "native_portia": src / "perturbation.py", "native_io": src / "_io.py",
             "inference_script": Path(__file__).resolve()}
    versions = {p: importlib.metadata.version(p) for p in
                ["numpy", "scipy", "pandas", "scikit-learn", "portia-grn", "joblib", "threadpoolctl"]}
    protocol = {"seed": SEED, "resamples": B, "group_fraction": FRACTION,
                "group_key": "#Experiment (all conditions, repeats and times kept together)",
                "groups_total": len(unique), "groups_per_resample": k,
                "samples": len(X), "genes": len(genes), "regulators": len(reg),
                "candidate_pairs": int(mask.sum()), "parameters": PARAMS,
                "aggregation": "Mean global candidate ranks within method across 12 resamples; equal mean across two methods. Full-data fit is not included in resampled average.",
                "rank_ties": "average", "ranking_scope": "all TF->gene pairs except self, never just evaluated pairs",
                "direction": "source row -> target column, no symmetrisation",
                "python": sys.version, "versions": versions,
                "files": {k: {"path": str(p), "sha256": sha(p)} for k, p in files.items()},
                "splits": splits}
    np.savez_compressed(out / "candidates.npz", genes=genes.astype(str), regulators=reg, mask=mask)
    dump(out / "protocol.json", protocol)
    print(json.dumps({k: protocol[k] for k in ["samples", "genes", "regulators", "candidate_pairs", "groups_total", "groups_per_resample"]}), flush=True)
    print("Resample sample counts:", [len(s["samples"]) for s in splits[1:]], flush=True)


def verify_protocol(out):
    protocol = json.loads((out / "protocol.json").read_text())
    for key, item in protocol["files"].items():
        assert sha(item["path"]) == item["sha256"], f"Source/input changed: {key}"
    assert protocol["parameters"] == PARAMS and protocol["resamples"] == B
    return protocol


def infer(repo, out, only=None):
    protocol = verify_protocol(out)
    X, genes, feat, reg, mask = get_data(repo)
    sys.path.insert(0, str(repo / "MultiGCN"))
    from multigcn.inference.native.perturbation import portia
    from multigcn.inference.native.regression import elasticnet
    funcs = {"PORTIA": portia, "ELASTICNET": elasticnet}
    raw = out / "raw"
    raw.mkdir(exist_ok=True)
    for split in protocol["splits"]:
        if only and split["run"] != only:
            continue
        A = np.ascontiguousarray(X[split["samples"]])
        for method in METHODS:
            dst = raw / f"{split['run']}__{method}.npz"
            meta = dst.with_suffix(".json")
            if dst.exists() and meta.exists():
                m = json.loads(meta.read_text())
                assert sha(dst) == m["sha256"]
                print("Cached", dst.name, flush=True)
                continue
            print(f"START {split['run']} {method}, {len(A)} samples", flush=True)
            t = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with threadpool_limits(limits=4 if method == "PORTIA" else 1):
                    with parallel_backend("threading", n_jobs=4):
                        S = funcs[method](A.copy(), regulators=reg, **PARAMS[method])
            assert S.shape == (len(genes), len(genes))
            scores = S[reg, :][mask]
            assert np.isfinite(scores).all() and np.ptp(scores) > 0
            np.savez_compressed(dst, scores=scores.astype(np.float64))
            seconds = time.perf_counter() - t
            counts = {}
            for w in caught:
                key = f"{w.category.__name__}: {w.message}"
                counts[key] = counts.get(key, 0) + 1
            dump(meta, {"run": split["run"], "method": method, "samples": len(A),
                        "seconds": seconds, "warnings": counts, "sha256": sha(dst)})
            del S, scores
            print(f"DONE {split['run']} {method}: {seconds:.1f}s, {len(caught)} warnings", flush=True)


def ranks(v):
    return (rankdata(v, method="average") - 1) / (len(v) - 1)


def aggregate(out):
    protocol = verify_protocol(out)
    arrays = {}
    files = {}
    timing = []
    for method in METHODS:
        total = None
        for split in protocol["splits"]:
            p = out / "raw" / f"{split['run']}__{method}.npz"
            m = json.loads(p.with_suffix(".json").read_text())
            assert sha(p) == m["sha256"]
            files[str(p.relative_to(out))] = m["sha256"]
            timing.append({k: m[k] for k in ["run", "method", "samples", "seconds"]})
            with np.load(p) as z:
                v = ranks(z["scores"])
            if split["run"] == "full":
                arrays[method] = v
            else:
                total = v.copy() if total is None else total + v
        arrays[method + "_resampled"] = total / B
    arrays["PORTIA_ELASTICNET"] = (arrays["PORTIA"] + arrays["ELASTICNET"]) / 2
    arrays["PORTIA_ELASTICNET_resampled"] = (arrays["PORTIA_resampled"] + arrays["ELASTICNET_resampled"]) / 2
    pred = out / "predictions.npz"
    np.savez_compressed(pred, **arrays)
    pd.DataFrame(timing).to_csv(out / "timings.csv", index=False)
    dump(out / "FROZEN_PREDICTIONS.json", {"protocol_sha256": sha(out / "protocol.json"),
         "candidates_sha256": sha(out / "candidates.npz"), "predictions_sha256": sha(pred),
         "methods": list(arrays), "raw_files": files,
         "message": "All predictions saved before separate labelled-pair evaluation."})
    print("FROZEN", list(arrays), "total inference seconds", sum(t["seconds"] for t in timing), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "infer", "aggregate"])
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", help="Optional named split for runtime pilot, e.g. resample_01")
    args = ap.parse_args()
    if args.stage == "prepare": prepare(args.repo.resolve(), args.out.resolve())
    elif args.stage == "infer": infer(args.repo.resolve(), args.out.resolve(), args.only)
    else: aggregate(args.out.resolve())
