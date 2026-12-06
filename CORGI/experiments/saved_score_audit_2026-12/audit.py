"""Read-only audit of saved original/null edge scores. No inference or gold."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]
DATASET = "dream4_mf100_1"
PILOT = PACKAGE / "experiments/shuffle_runtime_pilot_2026-12/artifacts"
WP2 = PACKAGE / "experiments/gcn_features_2026-12"
NATIVE = {
    "ANOVA": "stability", "CMI2NI": "conditional", "ELASTICNET": "regression",
    "GLASSO": "graphical", "NARROMI": "narromi", "NONLINEARODES": "trees",
    "PCACMI": "conditional", "PEARSON": "correlation", "PIDC": "information",
    "PLSNET": "regression", "PORTIA": "perturbation", "PUC": "information",
    "RTPSTAR": "rtpstar", "TIGRESS_LITE": "stability", "WGCNA": "correlation"}
R_METHODS = set("ARACNE BC3NET BNLEARN C3NET CLR KBOOST MRNET MRNETB PPCOR TIGRESS".split())
TREES = {"GENIE3_RF", "GENIE3_ET", "GRNBOOST2"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, expected, hashes):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"Hash mismatch: {path}")
    hashes[str(path)] = actual
    return path


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_pairs(path, genes):
    """Match baseline float32, zero fill, then max(A->B,B->A); retain presence."""
    n = len(genes)
    matrix = np.zeros((n, n), dtype=np.float32)
    present = np.zeros((n, n), dtype=bool)
    try:
        frame = pd.read_csv(path, header=None)
    except pd.errors.EmptyDataError:
        frame = pd.DataFrame(columns=[0, 1, 2])
    if frame.shape[1] != 3:
        raise ValueError(f"Expected three columns: {path}")
    pos = {g: i for i, g in enumerate(genes)}
    r = frame[0].astype(str).map(pos)
    c = frame[1].astype(str).map(pos)
    if r.isna().any() or c.isna().any():
        raise ValueError(f"Unknown gene in {path}")
    if frame.iloc[:, :2].duplicated().any():
        raise ValueError(f"Duplicate ordered pairs in {path}")
    scores = pd.to_numeric(frame[2], errors="raise").to_numpy(dtype=np.float32)
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError(f"Nonfinite/negative score in {path}; zero-fill convention would be ambiguous")
    ri, ci = r.to_numpy(dtype=int), c.to_numpy(dtype=int)
    keep = ri != ci
    matrix[ri[keep], ci[keep]] = scores[keep]
    present[ri[keep], ci[keep]] = True
    i, j = np.triu_indices(n, 1)
    pair_present = present[i, j] | present[j, i]
    values = np.maximum(matrix[i, j], matrix[j, i])
    info = dict(rows=len(frame), self_rows_ignored=int((~keep).sum()),
                omitted_directed_pairs=int(n*(n-1)-present.sum()),
                explicit_zero_rows=int(np.sum((scores == 0) & keep)),
                omitted_undirected_pairs=int((~pair_present).sum()),
                stored_zero_undirected_pairs=int(np.sum(pair_present & (values == 0))),
                zero_filled_pairs=int(np.sum(values == 0)), distinct_scores=int(len(np.unique(values))),
                constant_vector=bool(np.all(values == values[0])), empty_file=frame.empty)
    return values, pair_present, info


def distribution(values):
    q = np.quantile(values, [0, .25, .5, .75, .95, .99, 1])
    return dict(zip(["min", "q25", "median", "q75", "q95", "q99", "max"], map(float, q)))


def compare(observed, null, observed_present, null_present):
    if null.shape != (5, len(observed)):
        raise ValueError("Expected exactly five matched null vectors")
    # Integer numerator avoids floating-point equality ambiguities for bins.
    numerator = 1 + np.sum(null >= observed[None, :], axis=0)
    wins = numerator == 1  # strictly greater than EVERY null score, not >=
    tied = np.any(null == observed[None, :], axis=0)
    common = observed_present & null_present.all(axis=0)
    row = dict(pairs=len(observed), beats_all_five=int(wins.sum()),
               fraction_beats_all_five=float(wins.mean()),
               any_null_tie=int(tied.sum()), pairs_present_in_all_six=int(common.sum()),
               common_fraction_beats_all_five=float(wins[common].mean()) if common.any() else None,
               diagnostic_p_bins_used=int(len(np.unique(numerator))),
               largest_diagnostic_p_tie_group=int(np.bincount(numerator, minlength=7)[1:].max()))
    for k in (100, 500, 1000):
        # Include every edge tied at the boundary: do not invent a top-k order.
        cutoff = np.sort(observed)[-min(k, len(observed))]
        top = observed >= cutoff
        row[f"top{k}_including_ties_n"] = int(top.sum())
        row[f"top{k}_fraction_beats_all_five"] = float(wins[top].mean())
    bins = [dict(numerator=k, denominator=6, count=int(np.sum(numerator == k))) for k in range(1, 7)]
    return row, bins


def wrapper_note(name):
    base = "corgi/inference/"
    if name in NATIVE:
        paths = [base+"native/_io.py", base+f"native/{NATIVE[name]}.py"]
        kind = "per_network_minmax"
        note = "Native writer rescales finite off-diagonal scores to [0,1], drops zeros/nonfinite entries; underlying estimator may also transform scores."
    elif name in R_METHODS:
        paths = [base+"scripts/r/_corgi_common.R", base+f"scripts/r/{name}.R"]
        if name in {"ARACNE", "CLR", "MRNET", "MRNETB"}:
            paths.append(base+"scripts/r/_minet_core.R")
        kind = "per_network_minmax"
        note = "R ProcessList removes missing/self entries, rescales returned scores to [0,1], drops zeros; upstream pruning/omissions cannot be recovered."
    elif name in TREES:
        paths = [base+"scripts/python/GENIE3.py"]
        kind = "per_network_minmax"
        note = "Wrapper min-max rescales network feature-importance scores and drops zeros; importances already have model-specific normalization."
    elif name == "INFERELATOR":
        paths = [base+"scripts/python/INFERELATOR.py"]
        kind = "library_combined_confidences"
        note = "Exports library combined_confidences (fallback third column), with no extra wrapper min-max; upstream library scaling/filtering remains unverified."
    else:
        raise ValueError(f"Unreviewed wrapper: {name}")
    return kind, note, paths


def audit(pilot, wp2, out):
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}; use a new --out directory")
    hashes = {}
    protocol_path = pilot / "protocol.json"
    p = json.loads(protocol_path.read_text())
    hashes[str(protocol_path)] = sha(protocol_path)
    if p["dataset"] != DATASET or len(p["seeds"]) != 5:
        raise ValueError("Unexpected pilot dataset/replicates")
    members = [a for a in p["members"] if a != "GENENET"]
    if len(set(members)) != 29 or len(members) != 29:
        raise ValueError("Expected exactly 29 members after excluding GENENET")
    frozen_members = (PACKAGE / "experiments/filtered_acat_2026-12/records" / DATASET / "filtered.members.txt").read_text().splitlines()
    if p["members"] != frozen_members:
        raise ValueError("Pilot membership differs from filtered baseline")
    snapshot = wp2 / "artifacts" / DATASET
    record = wp2 / "records" / DATASET
    inputs_path = record / "inputs.json"
    frozen_path = record / "frozen.json"
    inputs = json.loads(inputs_path.read_text())
    frozen = json.loads(frozen_path.read_text())
    for f in (inputs_path, frozen_path):
        hashes[str(f)] = sha(f)
    if frozen["directed"]:
        raise ValueError("Expected undirected multifactorial benchmark")
    expression = checked(snapshot / "expression.csv", inputs["files"]["expression.csv"], hashes)
    if sha(expression) != p["expression_sha256"]:
        raise ValueError("Pilot and original expression differ")
    pairfile = checked(snapshot / "predictions/pairs.npz", frozen["files"]["pairs.npz"], hashes)
    with np.load(pairfile, allow_pickle=False) as z:
        genes = z["genes"].astype(str).tolist()
        i, j = np.triu_indices(len(genes), 1)
        if len(i) != 4950 or not np.array_equal(i, z["source"]) or not np.array_equal(j, z["target"]):
            raise ValueError("Candidate pair order mismatch")
    original_gene_ids = pd.read_csv(expression, usecols=[0]).iloc[:, 0].astype(str).tolist()
    if original_gene_ids != genes:
        raise ValueError("Expression and frozen pair gene order mismatch")
    rows, distributions, bins, wrappers, snippets = [], [], [], [], []
    for name in members:
        kind, note, paths = wrapper_note(name)
        for rel in paths:
            if rel not in p["source_hashes"]:
                raise ValueError(f"Wrapper not covered by pilot source freeze: {rel}")
            source = checked(PACKAGE / rel, p["source_hashes"][rel], hashes)
            # Text inspection only: do not import or execute inference modules.
            snippets.append(f"\n## {name}: {rel}\n\n```text\n" + "\n".join(
                f"{n}: {s}" for n, s in enumerate(source.read_text().splitlines(), 1)
                if any(word in s.lower() for word in ("min", "max", "rank", "scale", "conf", "write", "threshold", "filter", "score", "zero"))) + "\n```\n")
        wrappers.append(dict(algorithm=name, saved_score_type=kind, note=note, sources=";".join(paths)))
        original = checked(snapshot / "lists" / f"GRN_{name}.csv", inputs["files"][f"lists/GRN_{name}.csv"], hashes)
        obs, present, info = read_pairs(original, genes)
        ref = checked(snapshot / "predictions" / f"raw__{name}.npy", frozen["files"][f"raw__{name}.npy"], hashes)
        if not np.array_equal(obs, np.load(ref, allow_pickle=False)):
            raise ValueError(f"Original scores fail bitwise baseline reproduction: {name}")
        distributions.append(dict(algorithm=name, run="original", **info, **distribution(obs)))
        null, null_present, null_info = [], [], []
        for rep in range(5):
            tasks = [t for t in p["tasks"] if t["algorithm"] == name and t["shuffle"] == rep]
            if len(tasks) != 1:
                raise ValueError(f"Missing/duplicate task for {name}/{rep}")
            task = pilot / "tasks" / f"{tasks[0]['id']:03d}"
            meta_path = task / "record.json"
            meta = json.loads(meta_path.read_text())
            hashes[str(meta_path)] = sha(meta_path)
            if meta["status"] != "ok" or meta["protocol_sha256"] != sha(protocol_path):
                raise ValueError(f"Incomplete/mixed-protocol task {name}/{rep}")
            if (meta["algorithm"], meta["shuffle"], meta["id"]) != (name, rep, tasks[0]["id"]):
                raise ValueError("Task identity mismatch")
            path = checked(task / "run/lists" / f"GRN_{name}.csv", meta["output"]["sha256"], hashes)
            v, mask, details = read_pairs(path, genes)
            null.append(v); null_present.append(mask); null_info.append(details)
            distributions.append(dict(algorithm=name, run=f"shuffle_{rep}", **details, **distribution(v)))
        stats, counts = compare(obs, np.stack(null), present, np.stack(null_present))
        rows.append(dict(algorithm=name, saved_score_type=kind,
                         original_omitted_pairs=info["omitted_undirected_pairs"],
                         null_mean_omitted_pairs=float(np.mean([v["omitted_undirected_pairs"] for v in null_info])),
                         constant_null_runs=sum(v["constant_vector"] for v in null_info),
                         **stats))
        bins.extend(dict(algorithm=name, **b) for b in counts)
    out.mkdir(parents=True)
    for filename, values in [("audit_summary.csv", rows), ("score_distributions.csv", distributions),
                             ("diagnostic_tie_counts.csv", bins), ("wrapper_review.csv", wrappers)]:
        pd.DataFrame(values).to_csv(out / filename, index=False)
    (out / "wrapper_source_excerpts.md").write_text("# Source evidence (text only)\n" + "".join(snippets))
    (out / "members.txt").write_text("\n".join(members)+"\n")
    json_write(out / "manifest.json", dict(dataset=DATASET, members=members, excluded=["GENENET"],
        original_pair_vectors_bitwise_reproduced=True, input_hashes=hashes, audit_code_sha256=sha(Path(__file__)),
        note="No inference, gold, biological accuracy evaluation or calibrated significance. Original inference code/environment equivalence is not established by cached-output hashes."))
    lines = ["# Saved-score calibration feasibility audit", "",
        "29 algorithms; GENENET excluded from BOTH original and shuffled inputs. All 4,950 original undirected pair vectors reproduce the frozen baseline bit-for-bit.", "",
        "Scores below are the SAVED wrapper outputs. Omitted ordered pairs are zero-filled only to reproduce the baseline; missing and explicit-zero counts are reported separately.", "",
        "| Algorithm | Saved score type | Original omitted pairs | Null mean omitted pairs | Beats all five | % | Present in all six | % beating all five among present |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        common = r["common_fraction_beats_all_five"]
        common_text = "NA" if common is None else f"{100*common:.1f}"
        lines.append(f"| {r['algorithm']} | {r['saved_score_type']} | {r['original_omitted_pairs']} | {r['null_mean_omitted_pairs']:.1f} | {r['beats_all_five']} | {100*r['fraction_beats_all_five']:.1f} | {r['pairs_present_in_all_six']} | {common_text} |")
    lines += ["", "## Interpretation limits", "",
        "- 28 wrappers perform per-network min-max scaling at export; INFERELATOR exports library combined confidences with upstream scaling unresolved. Original pre-export magnitudes cannot generally be recovered from these files.",
        "- Per-network scaling is not automatically an invalid permutation statistic, but these comparisons test relative network scores, not preserved absolute association strengths. This audit does not validate the null model.",
        "- Unlisted edges may reflect dropped minima, upstream pruning, or nonfinite results. Their original values are unknown; the common-present subset is a descriptive sensitivity view, not an unbiased statistical test.",
        "- Diagnostic (1 + count(null >= observed))/6 values have only six levels. They are not reported as significance evidence or probabilities of direct regulation. Equality counts against beating the null.",
        "- Top-100/500/1000 summaries include ALL boundary ties; the actual counts are reported in audit_summary.csv.",
        "- An empty/failed included run or changed input/source stops the audit rather than silently changing members. GENENET is excluded in advance by user request.",
        "- Five null draws do not predict how many values will saturate at 100 draws. Reconstructed biological accuracy is not measured here.",
        "- STOP: review score transformations, omissions, tie saturation and runtime before authorizing new inference. No automatic 100-shuffle run."]
    (out / "AUDIT_REPORT.md").write_text("\n".join(lines)+"\n")
    print(f"Audit complete. Read {out / 'AUDIT_REPORT.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", type=Path, default=PILOT)
    ap.add_argument("--wp2", type=Path, default=WP2)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts")
    args = ap.parse_args()
    audit(args.pilot.resolve(), args.wp2.resolve(), args.out.resolve())
