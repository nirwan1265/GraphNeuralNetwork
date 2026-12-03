"""Each algorithm alone + the vote (top 1 x genes, flat) on E. coli.
keep rule 'coverage': >= 10% of candidate pairs scored; 'vote-size': >= the vote's k pairs."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore"); sys.argv = ["x"]
exec(open("/home/claude/dream5/tools/weighting.py").read().split("rows, wtab = [], []")[0])
for label, mats, (I, J), (si, sj, Y) in datasets():
    if label != "E. coli": continue
    n = mats[list(mats)[0]].shape[0]; k = n
    raw = {a: ranks(mats[a], I, J) for a in mats}
    def score(v):
        f = np.zeros((n, n), np.float32); f[I, J] = v; s = np.maximum(f[si, sj], f[sj, si]); return ap(Y, s), roc(Y, s)
    alone = pd.DataFrame([(a, int((raw[a][0] > 0).sum()), *score(raw[a][1])) for a in raw],
                         columns=["algorithm", "pairs_scored", "aupr", "auroc"]).sort_values("aupr", ascending=False)
    print(alone.round(4).to_string(index=False))
    def vote(names):
        X = np.stack([raw[a][1] for a in names]); t = 1 - k / X.shape[1]
        return score((X >= t).mean(0) + 1e-3 * X.mean(0))
    rules = {"coverage >= 10%": [a for a in raw if (raw[a][0] > 0).mean() >= 0.10],
             "scores >= vote size": [a for a in raw if (raw[a][0] > 0).sum() >= k]}
    for r, names in rules.items():
        a_, r_ = vote(names); print(f"\nvote, keep rule '{r}': {len(names)} algorithms -> AUPR {a_:.4f}  AUROC {r_:.4f}")
        print("   dropped:", sorted(set(raw) - set(names)))
    base = [a for a in rules["scores >= vote size"] if a not in ("ANOVA", "TIGRESS_LITE", "INFERELATOR")]
    print(f"\nsame rule without the new ones ({len(base)}): AUPR {vote(base)[0]:.4f}")
