"""Per-epoch time and peak memory of arms A2/A2b/A3 at E. coli size (4,511 genes, 334 TFs,
543 training samples, 6 algorithm features), on random placeholder inputs. No data, no labels."""
import os, sys, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_lib import *
n, T, S, A = 4511, 334, 543, 6
rng = np.random.default_rng(0)
tf = np.sort(rng.choice(n, T, replace=False))
src_t, dst_g = np.nonzero(tf[:, None] != np.arange(n)[None, :])
F = rng.random((len(src_t), A)).astype(np.float32)
Xz = rng.standard_normal((n, S))
raw = {f"a{k}": rng.random(len(src_t)).astype(np.float32) for k in range(A)}
graph = build_graph(raw, list(raw), tf[src_t], dst_g, n, k=n)
out = {}
for arm in ["A2", "A2b", "A3"]:
    t0 = time.time()
    fit_arm(arm, Xz, np.arange(S), tf, F, src_t, dst_g, 1.0, graph, epochs=20)
    out[arm] = dict(seconds_per_epoch=(time.time() - t0) / 20, peak_mb=round(peak_mb()))
    print(arm, out[arm], flush=True)
json.dump(out, open("/home/claude/dream5/pilot/ecoli_model_timing.json", "w"), indent=1)
