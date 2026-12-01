"""End-to-end package check on DREAM4: python run_pkg.py <label> [Config overrides as k=v]..."""
import sys, os, json, time
import pandas as pd
from multigcn import MultiGCN
S = "/tmp/claude-0/-home-claude/c1e6368b-cbc9-585a-b7e9-153c31ab21cd/scratchpad"; OUT = "/home/claude/dream5/dream4check"
R = "/home/claude/graphneuralnetwork/data"
GENECI = "ARACNE,BC3NET,C3NET,CLR,GENIE3_ET,GENIE3_RF,GRNBOOST2,INFERELATOR,KBOOST,LEAP,MEOMI,MRNET,MRNETB,NONLINEARODES,PCIT,TIGRESS".split(",")
NATIVE = {"PEARSON": "PEARSON", "WGCNA": "WGCNA", "GLASSO": "GLASSO", "ELASTICNET": "ELASTICNET",
          "PLSNET": "PLSNET", "PIDC": "PIDC_UC", "PUC": "PUC_UC"}
label = sys.argv[1]; over = {}
for kv in sys.argv[2:]:
    k, v = kv.split("="); over[k] = json.loads(v) if v[0] in "0123456789.-[" or v in ("true", "false") else v
rows = []
for net in range(1, 6):
    d = f"{S}/pkg/lists/net{net}"; os.makedirs(d, exist_ok=True)
    for a in GENECI:
        dst = f"{d}/GRN_{a}.csv"
        if not os.path.exists(dst): os.symlink(f"{R}/inferred_networks/dream4_100_0{net}_exp/lists/GRN_{a}.csv", dst)
    for a, f in NATIVE.items():
        dst = f"{d}/GRN_{a}.csv"
        if not os.path.exists(dst): os.symlink(f"{S}/native/lists/net{net}/GRN_{f}.csv", dst)
    m = MultiGCN(methods=GENECI + list(NATIVE), verbose=False, allow_slow=True, output_dir=f"{OUT}/out_{label}_net{net}", **over)
    m.load(d, expression_file=f"{R}/Database.DREAM4/EXP/dream4_100_0{net}_exp.csv")
    t0 = time.time(); m.fit_predict()
    r = m.evaluate(f"{R}/Database.DREAM4/GS/dream4_100_0{net}_gs.csv")
    rows.append(dict(label=label, net=net, n_algs=len(m.matrices), secs=round(time.time() - t0), **r))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(f"/home/claude/dream5/res_{label}.csv", index=False)
print(label, "MEAN", df[["aupr", "auroc"]].mean().round(4).to_dict())
