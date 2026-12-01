"""
Separate evaluator: reads the frozen predictions, then the gold standard.
Only explicitly labelled directed TF->gene pairs are scored; unlisted pairs are
never treated as negatives.
"""
import os, sys, json, hashlib, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."
BIG = "/home/claude/dream5/ctx"
R = "/home/claude/graphneuralnetwork/data"
D = f"{R}/e_coli/DREAM5_network_inference_challenge/Network3"
man = json.load(open(f"{EXP}/results/run_manifest_full.json"))
gm = json.load(open(f"{EXP}/results/graphs_manifest.json"))
P = dict(np.load(f"{BIG}/full/frozen_predictions.npz"))
P = {k.replace("__", "|"): v for k, v in P.items()}
for k, v in P.items():                                  # predictions unchanged since freezing
    assert hashlib.sha256(v.tobytes()).hexdigest() == man["frozen_predictions_sha256"][k], k
c = np.load(f"{BIG}/candidates.npz"); I, J = c["I"].astype(np.int64), c["J"].astype(np.int64)
n = gm["n_genes"]; code = I * n + J
tops = np.load(f"{BIG}/topk.npz")

# ---- label-free description of the new top-1000 (computed before any label lookup) ----
target_union = np.zeros(len(I), bool)
for a in gm["algorithms"]:
    target_union[tops[a][:4511]] = True
ctx_union = {d: np.zeros(len(I), bool) for d in (2, 8, 16)}
for a in gm["algorithms"]:
    for d in (2, 8, 16):
        ctx_union[d][tops[a][:gm["edge_budget"][str(d)]]] = True
TOPN = 1000
picks, desc = {}, []
for key in [k for k in P if k.endswith("ensemble|model")] + ["raw_rank_average_agreement"]:
    v = P[key]; out = np.flatnonzero(~target_union)
    order = out[np.lexsort((out, -v[out]))][:TOPN]        # ranked before looking up labels
    picks[key] = order
    d = int(key[3:key.index("_")]) if key.startswith("ctx") else None
    desc.append(dict(prediction=key, outside_target_union=int((~target_union).sum()),
                     distinct_TFs_in_top1000=int(len(np.unique(I[order]))),
                     top1000_in_own_context_union=(int(ctx_union[d][order].sum()) if d else None),
                     top1000_in_deg16_context_union=int(ctx_union[16][order].sum())))

# ---- gold standard ----
genes = list(pd.read_csv(f"{D}/input data/net3_exp_for_geneci.csv", index_col=0, usecols=[0]).index)
pos = {g: i for i, g in enumerate(genes)}
gs = pd.read_csv(f"{D}/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv", sep="\t", header=None)
gs = gs[gs[0].isin(pos) & gs[1].isin(pos)]
gcode = gs[0].map(pos).to_numpy() * n + gs[1].map(pos).to_numpy(); y = gs[2].to_numpy().astype(int)
idx = pd.Series(np.arange(len(code)), index=code)
inside = np.isin(gcode, code)
print(f"labelled pairs {len(y)} (pos {y.sum()}); inside TF->gene candidates {inside.sum()} "
      f"(pos {y[inside].sum()}); outside pairs get score 0")
cand_pos = np.where(inside, idx.reindex(gcode).fillna(0).to_numpy().astype(int), -1)
def score(v):
    s = np.where(cand_pos >= 0, v[np.clip(cand_pos, 0, None)], 0.0)
    return average_precision_score(y, s), roc_auc_score(y, s)

rows = []
for key, v in P.items():
    aupr, auroc = score(v)
    parts = key.split("|")
    rows.append(dict(config=parts[0], seed=parts[1] if len(parts) > 1 else "-",
                     output=parts[2] if len(parts) > 2 else "raw fusion", aupr=aupr, auroc=auroc))
df = pd.DataFrame(rows)
ctrl = df[df.config == "ctx2_tgt2"].set_index(["seed", "output"])
df["d_aupr_vs_ctx2"] = [r.aupr - ctrl.loc[(r.seed, r.output)].aupr if r.config.startswith("ctx") else np.nan
                        for r in df.itertuples()]
df["d_auroc_vs_ctx2"] = [r.auroc - ctrl.loc[(r.seed, r.output)].auroc if r.config.startswith("ctx") else np.nan
                         for r in df.itertuples()]
df.to_csv(f"{EXP}/results/scores.csv", index=False)

lab = dict(zip(gcode, y))
for dsc in desc:
    order = picks[dsc["prediction"]]
    labels = [lab.get(cc) for cc in code[order]]
    labelled = [l for l in labels if l is not None]
    dsc.update(labelled_of_1000=len(labelled), labelled_positive=int(sum(labelled)),
               precision_among_labelled=(sum(labelled) / len(labelled) if labelled else np.nan))
new = pd.DataFrame(desc); new.to_csv(f"{EXP}/results/top1000_outside_targets.csv", index=False)
base_rate = y[inside & ~np.isin(gcode, code[target_union])].mean()
pd.set_option("display.width", 200)
print(df.round(4).to_string(index=False)); print(new.round(4).to_string(index=False))
print(f"base rate: positive share among labelled candidate pairs outside the target union = {base_rate:.4f}")
