"""
No-message-passing control (copy of 03_train.py, one change: encoder_type="none").
Same degree-2 targets, negatives (neg_seed 1000+seed), seeds, hyperparameters
and fusion as the context-2 GCN. Gold standard not read.
No gold standard is read here.

    python 03_train.py            full run (300 epochs)
    VERIFY=1 python 03_train.py   5-epoch checks only
"""
import os, sys, json, time, hashlib, platform, numpy as np, warnings
from scipy import sparse
from scipy.stats import rankdata
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
import torch
from multigcn.training.train import train_joint
torch.set_num_threads(2)
EXP = os.path.dirname(os.path.abspath(__file__)) + "/.."
BIG = "/home/claude/dream5/ctx"
VERIFY = bool(os.environ.get("VERIFY"))
EPOCHS = 5 if VERIFY else 300
CONFIGS = {"nomp_tgt2": 2}
SEEDS = (0, 1, 2)
HP = dict(dim=16, num_bases=8, dropout=0.01, lr=0.01, weight_decay=1e-8, negatives=1)

gm = json.load(open(f"{EXP}/results/graphs_manifest.json"))
ALGS, K = gm["algorithms"], {int(k): v for k, v in gm["edge_budget"].items()}
c = np.load(f"{BIG}/candidates.npz"); I, J, tfs = c["I"].astype(np.int64), c["J"].astype(np.int64), c["tfs"]
tops = np.load(f"{BIG}/topk.npz")
n = gm["n_genes"]
sha = lambda codes: hashlib.sha256(np.sort(codes.astype(np.int64)).tobytes()).hexdigest()

def adj(idx):
    return sparse.csr_matrix((np.ones(len(idx), np.float32), (I[idx], J[idx])), shape=(n, n))

targets = {a: adj(tops[a][:K[2]]) for a in ALGS}
target_sha = [sha(I[tops[a][:K[2]]] * n + J[tops[a][:K[2]]]) for a in ALGS]
for a in ALGS:                                   # nesting: deg2 c deg8 c deg16
    s2, s8, s16 = (set(tops[a][:K[d]].tolist()) for d in (2, 8, 16))
    assert s2 <= s8 <= s16 and len(s8) == K[8] and len(s16) == K[16]

tag = "nomp_verify" if VERIFY else "nomp"
os.makedirs(f"{BIG}/{tag}", exist_ok=True)
manifest = dict(encoder_type="none", epochs=EPOCHS, seeds=SEEDS, hyperparameters=HP, directed=True,
                exclude_positives="relation", neg_seed="1000 + seed", configs={},
                torch=torch.__version__, python=platform.python_version(),
                inputs=json.load(open(f"{EXP}/results/inputs_manifest.json")),
                graphs_scores_sha256=gm["scores_sha256"])
for cfg, d in CONFIGS.items():
    context = {a: adj(tops[a][:K[d]]) for a in ALGS}
    runs = []
    for s in SEEDS:
        t0 = time.time()
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            out, info = train_joint(context, target_adjacencies=targets, epochs=EPOCHS, seed=s,
                                    directed=True, regulators=tfs, exclude_positives="relation",
                                    neg_seed=1000 + s, return_info=True,
                                    encoder_type="none", **HP)
        secs = time.time() - t0
        # checks on the real run
        assert info["positive_sha256"] == target_sha, "positives differ from fixed targets"
        assert info["n_context"] == [K[d]] * len(ALGS) and info["n_positive"] == [K[2]] * len(ALGS)
        tfrow = np.zeros(n, bool); tfrow[tfs] = True
        any_a = out[ALGS[0]]
        assert not any_a[~tfrow].any(), "non-TF rows scored"
        tt = np.ix_(tfs, tfs); asym = float(np.abs(any_a[tt] - any_a[tt].T).max())
        V = np.stack([out[a][I, J] for a in ALGS]).astype(np.float32); del out
        np.save(f"{BIG}/{tag}/{cfg}_seed{s}.npy", V)
        runs.append(dict(seed=s, seconds=round(secs, 1), final_loss=info["loss"][-1],
                         loss_every_50=info["loss"][49::50] if EPOCHS >= 50 else info["loss"],
                         negative_sha256=info["negative_sha256"], tf_tf_max_asymmetry=asym,
                         prediction_sha256=hashlib.sha256(V.tobytes()).hexdigest(),
                         warnings=sorted({str(w.message)[:120] for w in wl})))
        print(cfg, runs[-1]["seed"], runs[-1]["seconds"], "s loss", round(runs[-1]["final_loss"], 4),
              "neg", runs[-1]["negative_sha256"][:12], "asym", round(asym, 3), flush=True)
    manifest["configs"][cfg] = dict(context_degree=d, context_edges_per_algorithm=K[d],
                                    target_degree=2, target_edges_per_algorithm=K[2],
                                    target_sha256=target_sha, runs=runs)

# identical negatives to the matched GCN runs
gcn = json.load(open(f"{EXP}/results/run_manifest_full.json"))["configs"]["ctx2_tgt2"]["runs"]
for i, s in enumerate(SEEDS):
    assert manifest["configs"]["nomp_tgt2"]["runs"][i]["negative_sha256"] == gcn[i]["negative_sha256"], s
print("checks passed: identical targets, nested contexts, identical negatives per seed, TF rows only")

# ---- fusion (existing procedure; same weights and raw input for every config) ----
S = np.load(f"{BIG}/scores.npy")
X = np.stack([(rankdata(v) - 1) / (len(v) - 1) for v in S]).astype(np.float32)
R_ = len(ALGS); w = np.zeros(R_)
for r in range(R_):                               # agreement: Spearman vs leave-one-out mean, ^2
    cons = (X.sum(0) - X[r]) / (R_ - 1)
    a_ = X[r] - X[r].mean(); b_ = rankdata(cons); b_ = b_ - b_.mean()
    w[r] = max((a_ * b_).sum() / np.sqrt((a_ * a_).sum() * (b_ * b_).sum()), 0) ** 2
w = w / w.sum()
ra = (w @ X).astype(np.float32)
rk = lambda v: ((rankdata(v) - 1) / (len(v) - 1)).astype(np.float32)
def model_of(M):
    mm = (M - M.min(1, keepdims=True)) / (M.max(1, keepdims=True) - M.min(1, keepdims=True) + 1e-12)
    return (w @ mm).astype(np.float32)
preds = {"raw_rank_average_agreement": ra}
for cfg in CONFIGS:
    acc = None
    for s in SEEDS:
        V = np.load(f"{BIG}/{tag}/{cfg}_seed{s}.npy")
        m = model_of(V)
        preds[f"{cfg}|seed{s}|model"] = m
        preds[f"{cfg}|seed{s}|pipeline"] = 0.5 * rk(m) + 0.5 * rk(ra)
        acc = V.astype(np.float64) if acc is None else acc + V
    m = model_of((acc / len(SEEDS)).astype(np.float32))
    preds[f"{cfg}|ensemble|model"] = m
    preds[f"{cfg}|ensemble|pipeline"] = 0.5 * rk(m) + 0.5 * rk(ra)
np.savez(f"{BIG}/{tag}/frozen_predictions.npz", **{k.replace("|", "__"): v for k, v in preds.items()})
manifest["agreement_weights"] = dict(zip(ALGS, np.round(w, 5).tolist()))
manifest["frozen_predictions_sha256"] = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in preds.items()}
json.dump(manifest, open(f"{EXP}/results/run_manifest_{tag}.json", "w"), indent=1)
print("FROZEN", len(preds), "prediction vectors", flush=True)
