"""Score frozen predictions on labelled directed pairs; never fit any model."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from run_inference import sha, dump

BOOTSTRAPS = 1000
BOOTSTRAP_SEED = 20261131


class WeightedAP:
    """Fast exact weighted average precision, retaining tied score blocks."""
    def __init__(self, y, scores, groups):
        order = np.argsort(-scores, kind="stable")
        s = np.asarray(scores)[order]
        self.y = np.asarray(y, dtype=float)[order]
        self.groups = np.asarray(groups)[order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]

    def __call__(self, group_weights):
        weights = np.asarray(group_weights)[self.groups]
        positives = np.add.reduceat(weights * self.y, self.starts)
        totals = np.add.reduceat(weights, self.starts)
        cp, ct = np.cumsum(positives), np.cumsum(totals)
        if cp[-1] == 0:
            return np.nan
        precision = np.divide(cp, ct, out=np.zeros_like(cp), where=ct > 0)
        return float(np.sum(precision * positives) / cp[-1])


def self_test():
    rng = np.random.default_rng(100)
    for n in [20, 100, 1000]:
        y = rng.integers(0, 2, n)
        scores = rng.integers(0, 12, n).astype(float)
        group = rng.integers(0, 6, n)
        fast = WeightedAP(y, scores, group)
        for _ in range(10):
            w = rng.multinomial(6, [1 / 6] * 6)
            expected = average_precision_score(y, scores, sample_weight=w[group])
            np.testing.assert_allclose(fast(w), expected, atol=1e-12)
    # Direction and missing-label check: reverse scores must not be substituted;
    # the unlabelled third candidate is deliberately excluded from evaluation.
    table = np.array([[0., .9, .8], [.1, 0., .2], [.3, .4, 0.]])
    i, j, y = np.array([0, 1]), np.array([1, 0]), np.array([1, 0])
    assert average_precision_score(y, table[i, j]) == 1.
    assert average_precision_score(y, np.maximum(table[i, j], table[j, i])) == .5
    print("Scoring self-tests passed (ties, weighted AP, direction, labelled subset).")


def evaluate(out, gold):
    freeze = json.loads((out / "FROZEN_PREDICTIONS.json").read_text())
    for name, key in [("protocol.json", "protocol_sha256"), ("candidates.npz", "candidates_sha256"),
                      ("predictions.npz", "predictions_sha256")]:
        assert sha(out / name) == freeze[key], f"Frozen file changed: {name}"
    plan = {"primary_comparison": "PORTIA_ELASTICNET_resampled minus PORTIA",
            "metric": "sklearn average_precision_score on explicitly labelled directed pairs",
            "bootstrap": "paired resampling of source-TF clusters, conditional on this gold standard",
            "bootstrap_repetitions": BOOTSTRAPS, "bootstrap_seed": BOOTSTRAP_SEED,
            "evaluator_sha256": sha(__file__), "frozen_manifest_sha256": sha(out / "FROZEN_PREDICTIONS.json")}
    plan_path = out / "evaluation_plan.json"
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == plan
    else:
        dump(plan_path, plan)
    with np.load(out / "candidates.npz") as c:
        genes, reg, mask = c["genes"], c["regulators"], c["mask"]
    with np.load(out / "predictions.npz") as z:
        predictions = {m: z[m] for m in freeze["methods"]}
    assert all(v.shape == (int(mask.sum()),) and np.isfinite(v).all() for v in predictions.values())

    # First and only entry point for edge labels: predictions already frozen.
    gs = pd.read_csv(gold, sep="\t", header=None, names=["source", "target", "label"])
    assert not gs.duplicated(["source", "target"]).any()
    assert set(gs.label) == {0, 1}
    gene_lookup = {g: i for i, g in enumerate(genes)}
    reg_lookup = {genes[g]: i for i, g in enumerate(reg)}
    assert gs.source.isin(reg_lookup).all() and gs.target.isin(gene_lookup).all()
    ii = gs.source.map(reg_lookup).to_numpy()
    jj = gs.target.map(gene_lookup).to_numpy()
    lookup = np.full(mask.shape, -1, dtype=np.int64)
    lookup[mask] = np.arange(mask.sum())
    select = lookup[ii, jj]
    assert (select >= 0).all()
    y = gs.label.to_numpy(dtype=int)
    sources, group = np.unique(gs.source.to_numpy(), return_inverse=True)
    scores = {m: v[select] for m, v in predictions.items()}
    rows = []
    baseline = average_precision_score(y, scores["PORTIA"])
    for m, v in scores.items():
        ap = average_precision_score(y, v)
        rows.append({"method": m, "average_precision": ap, "auroc": roc_auc_score(y, v),
                     "delta_ap_vs_PORTIA": ap - baseline, "relative_change_percent": 100 * (ap / baseline - 1)})
    metric = {m: WeightedAP(y, v, group) for m, v in scores.items()}
    for m in metric:
        np.testing.assert_allclose(metric[m](np.ones(len(sources))),
                                   average_precision_score(y, scores[m]), atol=1e-12)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = {m: [] for m in scores}
    for b in range(BOOTSTRAPS):
        weights = rng.multinomial(len(sources), np.full(len(sources), 1 / len(sources)))
        for m in scores:
            draws[m].append(metric[m](weights))
        if (b + 1) % 200 == 0:
            print("Bootstrap", b + 1, flush=True)
    draws = {m: np.asarray(v) for m, v in draws.items()}
    for row in rows:
        m = row["method"]
        lo, hi = np.nanquantile(draws[m] - draws["PORTIA"], [.025, .975])
        row.update(delta_ap_ci95_low=lo, delta_ap_ci95_high=hi)
    result = pd.DataFrame(rows)
    result.to_csv(out / "comparison.csv", index=False)
    np.savez_compressed(out / "tf_cluster_bootstrap.npz", **draws)
    labelled = gs.copy()
    for m, v in scores.items():
        labelled[m] = v
    labelled.to_csv(out / "labelled_pair_scores.csv.gz", index=False)
    protocol = json.loads((out / "protocol.json").read_text())
    individual = []
    for split in protocol["splits"]:
        for method in ("PORTIA", "ELASTICNET"):
            p = out / "raw" / f"{split['run']}__{method}.npz"
            assert sha(p) == freeze["raw_files"][str(p.relative_to(out))]
            with np.load(p) as z:
                v = z["scores"][select]
            individual.append({"run": split["run"], "method": method, "samples": len(split["samples"]),
                               "average_precision": average_precision_score(y, v), "auroc": roc_auc_score(y, v)})
    pd.DataFrame(individual).to_csv(out / "individual_runs.csv", index=False)
    dump(out / "evaluation_audit.json", {"gold_path": str(gold), "gold_sha256": sha(gold),
        "labelled_pairs": len(gs), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
        "labelled_source_TFs": len(sources), "candidate_pairs": int(mask.sum()),
        "frozen_predictions_verified": True, "direction_preserved": True,
        "unlabelled_pairs_scored": 0, "parameters_tuned_on_labels": False,
        "bootstrap_finite_replicates": {m: int(np.isfinite(v).sum()) for m, v in draws.items()}})
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--gold", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
    else:
        assert args.out and args.gold
        evaluate(args.out.resolve(), args.gold.resolve())
