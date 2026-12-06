"""COVID-positive longitudinal inference. No regulatory labels or model fitting here
except in the explicitly invoked `run`/`worker` commands. Prepare never infers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
DATA = PACKAGE.parent / "data/COVID19_data"
sys.path.insert(0, str(PACKAGE))
CPUS = 8
SEED = 777
TIMEOUT = 23 * 3600
# Explicit and fixed before inference: package fast, local, expression-compatible
# methods, minus GENENET and two unavailable R dependencies, plus a trajectory adapter.
POOLED = "ANOVA ARACNE C3NET CLR CMI2NI ELASTICNET GENIE3_ET GENIE3_RF GRNBOOST2 INFERELATOR KBOOST MRNET MRNETB NARROMI PCACMI PEARSON PORTIA PPCOR TIGRESS_LITE WGCNA".split()
MEMBERS = sorted(POOLED + ["DYNGENIE3"])
# These methods estimate undirected associations, even when the wrapper exports
# only one orientation. Other methods retain their ordered scores.
SYMMETRIC = set("ARACNE C3NET CLR CMI2NI MRNET MRNETB PCACMI PEARSON PPCOR WGCNA".split())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def sheet(book, name):
    rows = book[name].values
    return pd.DataFrame(rows, columns=next(rows))


def qc_mask(q):
    return ((q["percent.mt"] < 20) & (q["Genes.Detected"] > 10000)
            & (q["Median.Exon.CV"] < 1) & (q["Exon.CV.MAD"] < .75)
            & (q["Exonic.Rate"] > .25) & (q["Median.3..bias"] < .9))


def make_inputs(tpm, metadata, qc):
    """Average same-patient/day TPM first; keep actual days and patient bounds."""
    if tpm.index.has_duplicates or tpm.columns.has_duplicates:
        raise ValueError("Duplicate expression identifiers")
    if not np.isfinite(tpm.to_numpy()).all() or (tpm.to_numpy() < 0).any():
        raise ValueError("TPM must be finite and nonnegative")
    if metadata["Public.Sample.ID"].duplicated().any() or qc["Public.Sample.ID"].duplicated().any():
        raise ValueError("Duplicate metadata/QC sample IDs")
    if set(tpm.columns) != set(metadata["Public.Sample.ID"]) or set(tpm.columns) != set(qc["Public.Sample.ID"]):
        raise ValueError("Expression, metadata and QC sample sets differ")
    audit = metadata[["Public.Sample.ID", "Public.ID", "Day", "COVID"]].copy()
    good = set(qc.loc[qc_mask(qc), "Public.Sample.ID"])
    audit["passes_qc"] = audit["Public.Sample.ID"].isin(good)
    audit["selected"] = audit.passes_qc & audit.COVID.eq(1) & audit.Day.isin(["D0", "D3", "D7"])
    selected = audit[audit.selected].copy()
    if selected.empty or selected["Public.ID"].isna().any():
        raise ValueError("No eligible samples or missing patient IDs")
    selected["patient"] = selected["Public.ID"].map(lambda x: str(int(x)))
    selected["day"] = selected.Day.map({"D0": 0, "D3": 3, "D7": 7})
    values, observations = [], []
    for (patient, day), group in selected.groupby(["patient", "day"], sort=True):
        samples = sorted(group["Public.Sample.ID"])
        values.append(np.log2(tpm[samples].mean(axis=1).to_numpy() + 1))
        observations.append(dict(observation=f"{patient}_D{day}", patient=patient,
                                 day=int(day), samples=";".join(samples), n_samples=len(samples)))
    obs = pd.DataFrame(observations)
    expression = pd.DataFrame(np.asarray(values).T, index=tpm.index, columns=obs.observation)
    if (expression.std(axis=1) == 0).any():
        raise ValueError("Constant genes after selection: review gene universe before inference")
    sizes = obs.groupby("patient").size()
    temporal = obs[obs.patient.isin(sizes[sizes >= 2].index)].copy().reset_index(drop=True)
    if temporal.empty:
        raise ValueError("No patients with repeated visits")
    ts = expression[temporal.observation].T.reset_index(drop=True)
    ts.insert(0, "time", temporal.day.to_numpy())
    # Existing dynGENIE3 wrapper splits at non-increasing time. Prove that this
    # serialization gives EXACTLY the intended patients, not just the same count.
    from corgi.inference.scripts.python.DYNGENIE3 import split_experiments
    slices = split_experiments(ts, "time")
    groups = [temporal.iloc[s].patient.unique().tolist() for s in slices]
    expected = [[p] for p in temporal.patient.drop_duplicates()]
    if groups != expected or any(len(ts.iloc[s]) < 2 for s in slices):
        raise ValueError("Serialized trajectories cross patient boundaries")
    summary = dict(genes=len(tpm), qc_samples=len(good), selected_samples=len(selected),
                   observations=len(obs), patients=len(sizes),
                   visits_per_patient={str(k): int(v) for k, v in sizes.value_counts().items()},
                   duplicate_patient_days=int((obs.n_samples > 1).sum()),
                   temporal_patients=len(slices), temporal_observations=len(temporal),
                   within_patient_intervals=len(temporal) - len(slices),
                   day_counts={str(k): int(v) for k, v in obs.day.value_counts().items()})
    return expression, ts, obs, temporal, audit, summary


def selection():
    from corgi.registry import ALGORITHMS
    selected, excluded = {}, {}
    for name, spec in sorted(ALGORITHMS.items()):
        if name in MEMBERS:
            if spec.slow or spec.runtime.value not in ("python", "r"):
                raise ValueError(f"Compatibility changed for {name}")
            params = {k: v.default for k, v in spec.params.items()}
            for key in ("n_jobs", "nthreads"):
                if key in params:
                    params[key] = CPUS
            selected[name] = dict(mode="trajectory" if name == "DYNGENIE3" else "pooled",
                                  params=params, symmetric=name in SYMMETRIC,
                                  script=spec.script, runtime=spec.runtime.value,
                                  extra_args=list(spec.extra_args))
        elif name in ("DYNUGENE", "PCIT"):
            excluded[name] = "Dependency cannot load in the target server environment (dynUGENE / CeTF); excluded before inference"
        elif name == "GENENET":
            excluded[name] = "User-requested exclusion retained"
        elif spec.requires.value == "knockout":
            excluded[name] = "No knockout experiments"
        elif spec.requires.value == "time_series":
            excluded[name] = "Current wrapper not validated for incomplete patient trajectories with only 2-3 unequally spaced visits"
        elif spec.runtime.value not in ("python", "r"):
            excluded[name] = "Container-only method excluded from this local-runtime run"
        elif spec.slow:
            excluded[name] = "Registry slow flag: excluded from the fast first run"
        else:
            raise ValueError(f"Unreviewed method: {name}")
    if set(selected) != set(MEMBERS):
        raise ValueError("Selected method missing from registry")
    return selected, excluded


def prepare(out):
    import openpyxl
    provenance = json.loads((HERE / "input_provenance.json").read_text())
    for name, digest in provenance["files"].items():
        if sha(DATA / name) != digest:
            raise ValueError(f"Source data changed: {name}")
    if sha(HERE / "gene_mapping.csv") != provenance["mapping_sha256"]:
        raise ValueError("Gene mapping changed")
    mapping = pd.read_csv(HERE / "gene_mapping.csv", dtype=str)
    deg = pd.read_csv(DATA / "DEG.csv")
    book = openpyxl.load_workbook(DATA / "Supp1_mmc2.xlsx", read_only=True, data_only=True)
    de = sheet(book, "1O-COVID+- DESeq2")
    selected_de = de[(de.padj < .05) & (de["log2FoldChange_COVID+_COVID-"] > 0)]
    if set(deg.GeneID) != set(selected_de.GeneID) or set(deg.GeneID) != set(mapping.gene_id):
        raise ValueError("DEG list differs from the study's significant upregulated set")
    if mapping.gene_id.duplicated().any() or mapping.expression_symbol.duplicated().any():
        raise ValueError("Gene mapping is not one-to-one")
    tpm = pd.read_csv(DATA / "COVID_DE_expression.csv", index_col=0)
    if set(tpm.index) != set(mapping.expression_symbol):
        raise ValueError("Expression/mapping gene sets differ")
    tpm = tpm.loc[mapping.expression_symbol].copy()
    tpm.index = mapping.gene_id.to_numpy()
    tpm.index.name = "gene_id"
    meta, qc = sheet(book, "1C-Sample Level Metadata"), sheet(book, "1F-QC")
    expected_qc = set(sheet(book, "1I-Genomic Parameters")["Public.Sample.ID"])
    if set(qc.loc[qc_mask(qc), "Public.Sample.ID"]) != expected_qc:
        raise ValueError("Study QC reproduction failed")
    expr, ts, obs, temporal, audit, summary = make_inputs(tpm, meta, qc)
    book.close()
    selected, excluded = selection()
    # Validate all inputs before creating output. Never mix with an old run.
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "inputs"
    inputs.mkdir()
    expr.to_csv(inputs / "expression.csv", float_format="%.17g")
    ts.to_csv(inputs / "timeseries.csv", index=False, float_format="%.17g")
    obs.to_csv(inputs / "observations.csv", index=False)
    temporal.to_csv(inputs / "temporal_observations.csv", index=False)
    audit.to_csv(inputs / "sample_selection.csv", index=False)
    mapping.to_csv(inputs / "genes.csv", index=False)
    sources = list((PACKAGE / "corgi").rglob("*.py")) + list((PACKAGE / "corgi").rglob("*.R"))
    sources += [HERE / n for n in ("pipeline.py", "input_provenance.json", "gene_mapping.csv")]
    protocol = dict(members=MEMBERS, methods=selected, excluded=excluded, summary=summary,
                    cpus=CPUS, seed=SEED, timeout_seconds=TIMEOUT,
                    inputs={p.name: sha(p) for p in inputs.iterdir()},
                    source_hashes={str(p.relative_to(PACKAGE)): sha(p) for p in sources},
                    input_provenance=provenance, python=sys.version,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PACKAGE, text=True).strip(),
                    normalization="mean TPM within patient/day, then log2(TPM+1)",
                    candidates="all ordered non-self pairs; no external TF list or edge priors",
                    fusion="equal-weight raw rank ACAT; not calibrated significance",
                    temporal_expression="log2(TPM+1); describes transformed-expression changes, not physical transcription/decay rates",
                    no_gold=True)
    write_json(out / "protocol.json", protocol)
    write_json(out / "cohort_summary.json", summary)
    (out / "members.txt").write_text("\n".join(MEMBERS) + "\n")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (out / "python_environment.txt").write_text(freeze.stdout + freeze.stderr)
    print(json.dumps(summary, indent=2))
    print(f"Prepared {len(MEMBERS)} independent algorithm tasks. No inference executed.")


def verify(out):
    p = json.loads((out / "protocol.json").read_text())
    if (out / "members.txt").exists() and (out / "members.txt").read_text().splitlines() != p["members"]:
        raise ValueError("Member list changed after preparation")
    for name, digest in p["inputs"].items():
        if sha(out / "inputs" / name) != digest:
            raise ValueError(f"Prepared input changed: {name}")
    for name, digest in p["source_hashes"].items():
        if sha(PACKAGE / name) != digest:
            raise ValueError(f"Source changed after preparation: {name}")
    return p


def worker(out, algorithm):
    """One wrapper, with explicit parameters; dynGENIE3 gets no fake SS_data."""
    p = verify(out)
    spec = p["methods"][algorithm]
    dest = out / "tasks" / algorithm / "lists"
    dest.mkdir(parents=True, exist_ok=True)
    script = PACKAGE / "corgi/inference/scripts" / spec["script"]
    args = [str(out / "inputs/expression.csv"), str(dest)] + spec["extra_args"]
    if algorithm == "DYNGENIE3":
        args = ["-", str(dest), str(out / "inputs/timeseries.csv")]
        external = Path(os.environ["DYNGENIE3_PATH"]) / "dynGENIE3.py"
        if not external.is_file():
            raise ValueError(f"Missing dynGENIE3 source: {external}")
        write_json(dest.parent / "external_source.json", dict(path=str(external), sha256=sha(external)))
    args.append(json.dumps(spec["params"]))
    if spec["runtime"] == "r":
        # Preserve the existing R wrappers' algorithm-specific seed defaults.
        cmd = ["Rscript", "--vanilla", str(script)] + args
        subprocess.run(cmd, check=True, cwd=PACKAGE)
    else:
        np.random.seed(p["seed"])
        import random
        random.seed(p["seed"])
        sys.argv = [str(script)] + args
        runpy.run_path(str(script), run_name="__main__")


def read_edges(path, genes, symmetric=False):
    edges = pd.read_csv(path, header=None)
    if edges.empty or edges.shape[1] != 3:
        raise ValueError("Expected nonempty three-column edge list")
    if edges.iloc[:, :2].duplicated().any():
        raise ValueError("Duplicate ordered edges")
    if not set(edges[0]).union(edges[1]).issubset(set(genes)):
        raise ValueError("Unknown gene identifier")
    scores = pd.to_numeric(edges[2], errors="raise").to_numpy()
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Invalid edge score")
    if edges[0].eq(edges[1]).any():
        raise ValueError("Self edges are excluded")
    pos = {g: i for i, g in enumerate(genes)}
    mat = np.zeros((len(genes), len(genes)), dtype=np.float64)
    mat[edges[0].map(pos), edges[1].map(pos)] = scores
    if symmetric:
        mat = np.maximum(mat, mat.T)
    mask = ~np.eye(len(genes), dtype=bool)
    vector = mat[mask]
    if np.ptp(vector) == 0:
        raise ValueError("Constant network scores")
    return vector, dict(rows=len(edges), distinct_scores=len(np.unique(vector)),
                        omitted_ordered_pairs=len(vector) - len(edges), sha256=sha(path))


def run(out, algorithm):
    p = verify(out)
    if algorithm not in p["members"]:
        raise ValueError("Algorithm outside frozen member set")
    if int(os.environ.get("SLURM_CPUS_PER_TASK", CPUS)) != CPUS:
        raise ValueError("Expected eight allocated CPUs")
    task = out / "tasks" / algorithm
    task.mkdir(parents=True, exist_ok=False)
    record = dict(algorithm=algorithm, status="running", protocol_sha256=sha(out / "protocol.json"),
                  hostname=platform.node(), job_id=os.environ.get("SLURM_JOB_ID"),
                  started_unix=time.time(), python=sys.version)
    write_json(task / "record.json", record)
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"  # avoid nested BLAS oversubscription inside eight workers
    env["LOKY_MAX_CPU_COUNT"] = str(CPUS)
    env["PYTHONHASHSEED"] = str(SEED)
    env["PYTHONPATH"] = str(PACKAGE) + os.pathsep + env.get("PYTHONPATH", "")
    start = time.monotonic()
    try:
        with (task / "algorithm.log").open("w") as log:
            proc = subprocess.Popen([sys.executable, str(HERE / "pipeline.py"), "worker",
                                     "--out", str(out), "--algorithm", algorithm],
                                    env=env, cwd=PACKAGE, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                rc = proc.wait(timeout=p["timeout_seconds"])
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise TimeoutError("23-hour algorithm limit reached")
        if rc:
            raise RuntimeError(f"Wrapper exited {rc}; see algorithm.log")
        genes = pd.read_csv(out / "inputs/genes.csv").gene_id.tolist()
        _, stats = read_edges(task / "lists" / f"GRN_{algorithm}.csv", genes,
                              p["methods"][algorithm]["symmetric"])
        record.update(status="ok", output=stats)
    except Exception as exc:
        record.update(status="failed", error=repr(exc))
    record.update(wall_seconds=time.monotonic() - start, ended_unix=time.time())
    write_json(task / "record.json", record)
    print(json.dumps(record, indent=2))
    return 0 if record["status"] == "ok" else 1


def records(out, p):
    result = []
    for name in p["members"]:
        path = out / "tasks" / name / "record.json"
        r = json.loads(path.read_text()) if path.exists() else dict(algorithm=name, status="not_started")
        if path.exists() and r["protocol_sha256"] != sha(out / "protocol.json"):
            raise ValueError(f"Task protocol mismatch: {name}")
        result.append(r)
    return result


def status(out):
    rows = records(out, verify(out))
    table = pd.DataFrame(rows).drop(columns=["output", "protocol_sha256"], errors="ignore")
    table.to_csv(out / "status.csv", index=False)
    print(table.to_string(index=False))
    print(f"Validated successes: {sum(r['status'] == 'ok' for r in rows)}/{len(rows)}")


def combine(out):
    from corgi.fusion.combine import acat
    p = verify(out)
    rows = records(out, p)
    unfinished = [r["algorithm"] for r in rows if r["status"] != "ok"]
    if unfinished:
        raise ValueError(f"Refusing partial ensemble; resolve failed/unfinished members: {unfinished}")
    genes = pd.read_csv(out / "inputs/genes.csv").gene_id.to_numpy()
    vectors, hashes = [], {}
    for r in rows:
        name = r["algorithm"]
        path = out / "tasks" / name / "lists" / f"GRN_{name}.csv"
        if sha(path) != r["output"]["sha256"]:
            raise ValueError(f"Algorithm output changed: {name}")
        v, _ = read_edges(path, genes, p["methods"][name]["symmetric"])
        vectors.append(v)
        hashes[name] = sha(path)
    score = acat(vectors)
    i, j = np.nonzero(~np.eye(len(genes), dtype=bool))
    order = np.argsort(-score, kind="stable")
    result = pd.DataFrame(dict(source=genes[i[order]], target=genes[j[order]],
                               acat_rank_score=score[order]))
    dest = out / "combined"
    dest.mkdir(exist_ok=False)
    result.to_csv(dest / "filtered_raw_acat.csv.gz", index=False)
    result.head(1000).to_csv(dest / "top1000.csv", index=False)
    (dest / "members.txt").write_text("\n".join(p["members"]) + "\n")
    write_json(dest / "manifest.json", dict(members=p["members"], member_hashes=hashes,
               protocol_sha256=sha(out / "protocol.json"), ordered_pairs=len(result),
               output_sha256=sha(dest / "filtered_raw_acat.csv.gz"),
               score_meaning="Uncalibrated rank-based ACAT score; higher is stronger, not a biological probability"))
    print(f"Saved {len(result)} ordered pairs to {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "worker", "status", "combine"])
    parser.add_argument("--out", type=Path, default=HERE / "artifacts")
    parser.add_argument("--algorithm")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.command in ("worker", "run"):
        if args.algorithm not in MEMBERS:
            parser.error("--algorithm must name a frozen member")
        return globals()[args.command](out, args.algorithm)
    globals()[args.command](out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
