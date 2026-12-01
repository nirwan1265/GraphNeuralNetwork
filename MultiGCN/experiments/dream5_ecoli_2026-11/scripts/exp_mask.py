"""
Density x objective experiment for the joint GCN (label-free throughout).

    python exp_mask.py dream4|ecoli

Densities: degree 2 / 8 / 16 -> each algorithm keeps its top (degree * n / 2)
pairs. Objectives, both with 5% of predicted links held out from every channel
(checkpoint selection) and selected links never used as negatives:
  recon : rebuild every training edge (current objective)
  mask  : each epoch hide 20% of each algorithm's edges from message passing
          and recover them (MaskGAE-style)
3 seeds averaged. E. coli: directed (regulator/target roles, TF rows,
negatives from TF -> gene); DREAM4: undirected, every gene a regulator.

Per config: model alone (agreement-weighted), full pipeline (50/50 rank blend
with the agreement-weighted rank-average), vote over the model's per-algorithm
outputs, vote over raw + model outputs. Baselines on the same algorithm set:
raw vote, agreement rank-average, best single algorithm.
"""
import os, sys, time, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
which = sys.argv[1]
sys.argv = ["x"]
exec(open("/home/claude/dream5/tools/weighting.py").read().split("rows, wtab = [], []")[0])
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from scipy import sparse
from multigcn.training.train import train_joint
import torch
torch.set_num_threads(2)

OUT = f"/home/claude/dream5/mask_{which}" + ("_ablate" if os.environ.get("ABLATE") else "") + ("_" + os.environ["TAG"] if os.environ.get("TAG") else ""); os.makedirs(OUT, exist_ok=True)
RES = f"{OUT}/results.csv"
SEEDS = (0, 1, 2)
CONFIGS = [(d, o) for d in (2, 8, 16) for o in ("recon", "mask")]
if os.environ.get("ABLATE"):        # degree 10 ~ the package default top_x=0.10 at 100 genes
    CONFIGS = [(10, "legacy"), (10, "recon-noval"), (10, "mask-noval"), (10, "mask-noval-noex"),
               (10, "recon-noval-rel"), (10, "mask-noval-rel")]


def vote(X, n):
    t = 1 - n / X.shape[1]
    return (X >= t).mean(0) + 1e-3 * X.mean(0)


def rk(v):
    return (rankdata(v) - 1) / (len(v) - 1)


if os.environ.get("CFGS"):          # e.g. "2:mask-noval-rel,8:legacy"
    CONFIGS = [(float(c.split(":")[0]), c.split(":")[1]) for c in os.environ["CFGS"].split(",")]

done = set()
if os.path.exists(RES):
    prev = pd.read_csv(RES); done = set(zip(prev.data, prev.method))

for label, mats, (I0, J0), (si, sj, Y) in datasets():
    if (which == "ecoli") != (label == "E. coli"):
        continue
    names = list(mats); n = mats[names[0]].shape[0]
    directed = label == "E. coli"
    if directed:
        I, J = I0, J0; regs = np.unique(I)
    else:
        I, J = np.triu_indices(n, 1); regs = None
    vals = {a: ranks(mats[a], I, J) for a in names}
    keep = [a for a in names if (vals[a][0] > 0).mean() >= 0.10]
    raw = np.stack([vals[a][0] for a in keep]).astype(np.float32)     # scores on candidates
    X = np.stack([vals[a][1] for a in keep])                          # ranks on candidates
    del mats, vals
    w = weights(X, keep, "spearman")
    ra = w @ X

    def score(v):
        f = np.zeros((n, n), np.float32); f[I, J] = v
        s = f[si, sj] if directed else np.maximum(f[si, sj], f[sj, si])
        return ap(Y, s), roc(Y, s)

    rows = []
    def add(method, v, **extra):
        a, r = score(v); rows.append(dict(data=label, method=method, aupr=a, auroc=r, **extra))

    if (label, "raw vote") not in done:
        add("raw vote", vote(X, n)); add("raw rank-average (agreement)", ra)
        best = max(keep, key=lambda a: score(X[keep.index(a)])[0])
        add(f"best single ({best})", X[keep.index(best)])

    for d, obj in CONFIGS:
        tag = f"deg{d} {obj}"
        if (label, f"{tag} | model alone") in done:
            continue
        k = int(round(d * n / 2)); t0 = time.time()
        adjs = {}
        for a, v in zip(keep, raw):
            kk = min(k, int(np.count_nonzero(v)))
            idx = np.argpartition(-v, kk)[:kk]
            adjs[a] = sparse.csr_matrix((np.ones(kk, np.float32), (I[idx], J[idx])), shape=(n, n))
        acc = None; vals_auc, epochs_ = [], []
        for s in SEEDS:
            mr = 0.2 if obj.startswith("mask") else 0.0
            vf = 0.0 if (obj == "legacy" or "noval" in obj) else 0.05
            ex = ("relation" if obj.endswith("-rel") else
                  False if (obj == "legacy" or obj.endswith("-noex")) else True)
            out, info = train_joint(adjs, epochs=300, seed=s, directed=directed, regulators=regs,
                                    mask_ratio=mr, val_frac=vf, exclude_positives=ex,
                                    eval_every=25, return_info=True)
            info.setdefault("best_val_auroc", float("nan")); info.setdefault("best_epoch", 300)
            V = np.stack([out[a][I, J] for a in keep]).astype(np.float32); del out
            acc = V if acc is None else acc + V
            vals_auc.append(info["best_val_auroc"]); epochs_.append(info["best_epoch"])
        M = acc / len(SEEDS)
        np.save(f"{OUT}/{label.replace(' ', '').replace('.', '')}_{d}_{obj}.npy", M.astype(np.float16))
        extra = dict(val_auroc=float(np.mean(vals_auc)), best_epoch=float(np.mean(epochs_)),
                     minutes=round((time.time() - t0) / 60, 1))
        mm = (M - M.min(1, keepdims=True)) / (M.max(1, keepdims=True) - M.min(1, keepdims=True) + 1e-12)
        model = w @ mm
        add(f"{tag} | model alone", model, **extra)
        add(f"{tag} | pipeline (50/50 with rank-average)", 0.5 * rk(model) + 0.5 * rk(ra), **extra)
        Xm = np.stack([rk(m) for m in M])
        add(f"{tag} | vote over model outputs", vote(Xm, n), **extra)
        add(f"{tag} | vote over raw + model outputs", vote(np.vstack([X, Xm]), n), **extra)
        print(f"{label} {tag}: model {rows[-4]['aupr']:.4f} pipeline {rows[-3]['aupr']:.4f} "
              f"vote(model) {rows[-2]['aupr']:.4f} vote(raw+model) {rows[-1]['aupr']:.4f} "
              f"val {extra['val_auroc']:.3f} @ep {extra['best_epoch']:.0f} ({extra['minutes']} min)", flush=True)
        pd.DataFrame(rows).to_csv(RES, mode="a", header=not os.path.exists(RES), index=False); rows = []
    if rows:
        pd.DataFrame(rows).to_csv(RES, mode="a", header=not os.path.exists(RES), index=False)
print("ALL DONE", flush=True)
