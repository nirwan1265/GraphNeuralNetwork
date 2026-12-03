"""
(1) Rank-threshold voting: each algorithm's scores -> ranks in [0, 1]; a pair
    gets a vote from every algorithm that puts it above t (t = 0.8 ... 0.999,
    i.e. that algorithm's top 20% ... 0.1%). Votes flat or agreement-weighted;
    ties broken by the mean rank.
(2) Autoencoder on the stack: each pair is a vector of its ranks in every
    algorithm; a denoising autoencoder squeezes it through ONE number, which is
    the pair's consensus score. No labels.
DREAM4 nets 1-5 (undirected) and E. coli (TF -> gene). Near-empty dropped.
"""
import sys, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x"]
exec(open("/home/claude/dream5/tools/weighting.py").read().split("rows, wtab = [], []")[0])
torch.set_num_threads(2)


def autoencoder(X, seed=0, epochs=8, batch=4096):
    """X: algorithms x pairs (ranks). Returns one score per pair."""
    torch.manual_seed(seed)
    T = torch.tensor(X.T, dtype=torch.float32)
    R = T.shape[1]
    enc = torch.nn.Sequential(torch.nn.Linear(R, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    dec = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.ReLU(), torch.nn.Linear(16, R))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    drop = torch.nn.Dropout(0.2)
    for _ in range(epochs):
        perm = torch.randperm(len(T))
        for s in range(0, len(T), batch):
            b = T[perm[s:s + batch]]
            loss = ((dec(enc(drop(b))) - b) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        z = enc(T).squeeze(1).numpy()
    return z if np.corrcoef(z, X.mean(0))[0, 1] >= 0 else -z     # orient with the mean


rows = []
for label, mats, (I, J), (si, sj, Y) in datasets():
    names = list(mats); n = mats[names[0]].shape[0]
    vals = {a: ranks(mats[a], I, J) for a in names}
    keep = [a for a in names if (vals[a][0] > 0).mean() >= 0.10]
    X = np.stack([vals[a][1] for a in keep])
    w = weights(X, keep, "spearman"); flat = np.ones(len(keep)) / len(keep)
    mean_rank = w @ X

    def ev(v, name):
        f = np.zeros((n, n), np.float32); f[I, J] = v
        s = np.maximum(f[si, sj], f[sj, si])
        rows.append(dict(data=label, method=name, aupr=ap(Y, s), auroc=roc(Y, s)))

    ev(mean_rank, "rank-average, agreement (current)")
    for c in (0.25, 0.5, 1, 2, 4):
        kk = int(round(c * n))                      # each algorithm's top c x genes pairs
        t = 1 - kk / X.shape[1]
        V = (X >= t)
        ev(flat @ V + 1e-3 * mean_rank, f"vote, top {c:g} x genes, flat")
        ev(w @ V + 1e-3 * mean_rank, f"vote, top {c:g} x genes, agreement")
    print(label, "done", flush=True)

df = pd.DataFrame(rows); df.to_csv("/home/claude/dream5/vote_degree.csv", index=False)
df["set"] = np.where(df.data == "E. coli", "E. coli", "DREAM4 (mean 5)")
print(df.groupby(["method", "set"], sort=False)[["aupr", "auroc"]].mean().unstack().round(4).to_string())

p = df[df.set != "E. coli"].pivot(index="data", columns="method", values="aupr")
print("\nDREAM4 nets beating current:", {m: int((p[m] > p["rank-average, agreement (current)"]).sum()) for m in p})
