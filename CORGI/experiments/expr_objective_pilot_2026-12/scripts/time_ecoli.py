"""E. coli fold-1 inference timing (inner-training samples). No gold standard.
Full runs for fast all-pairs algorithms; per-target algorithms timed on all TFs + 200
random non-TF targets and scaled by 4,511 / (334 + 200)."""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_lib import *
X, groups, tf, tf_file = load_dataset("ecoli")
outer_train, _ = grouped_split(groups, 5, 0, seed=0)
it_rel, _ = grouped_split(groups[outer_train], 5, 0, seed=1)
inner_train = outer_train[it_rel]
BIG = "/home/claude/dream5/pilot/ecoli_timing"
FULL = ["PEARSON", "WGCNA", "PORTIA", "ANOVA"]
SUB = ["TIGRESS_LITE", "ELASTICNET", "GENIE3_ET", "GENIE3_RF"]
rng = np.random.default_rng(0)
nontf = np.setdiff1d(np.arange(X.shape[0]), tf)
sub_genes = np.sort(np.concatenate([tf, rng.choice(nontf, 200, replace=False)]))
scale = X.shape[0] / len(sub_genes)
out = dict(samples=len(inner_train), full={}, subset={}, subset_genes=int(len(sub_genes)), scale=scale)
for a in FULL:
    out["full"].update(run_algorithms(X.iloc[:, inner_train], [a], f"{BIG}/full", tf_file))
    json.dump(out, open(f"{BIG}/timing.json", "w"), indent=1)
for a in SUB:
    out["subset"].update(run_algorithms(X.iloc[sub_genes, inner_train], [a], f"{BIG}/subset", tf_file))
    json.dump(out, open(f"{BIG}/timing.json", "w"), indent=1)
est = {**out["full"], **{a: s * scale for a, s in out["subset"].items()}}
out["estimated_full_seconds"] = est; out["estimated_fold_hours_inner"] = sum(est.values()) / 3600
json.dump(out, open(f"{BIG}/timing.json", "w"), indent=1)
print(json.dumps(out, indent=1))
