"""Package default (combine="acat") end to end: reproduces grid row
'C raw + R-GCN separately | ACAT' on DREAM4 1-5 and DREAM5 network 1."""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from sklearn.metrics import average_precision_score, roc_auc_score
from multigcn import MultiGCN
from multigcn.config import Config
from multigcn.evaluation.metrics import load_gold_standard
DATA = "/home/claude/graphneuralnetwork/data"; R5 = f"{DATA}/e_coli/DREAM5_network_inference_challenge"
rows = []
for net in range(1, 6):
    L = f"/home/claude/dream5/dream4/net{net}"
    algs = sorted(f[4:-4] for f in os.listdir(L) if f.startswith("GRN_"))
    m = MultiGCN(methods=algs, verbose=False, allow_slow=True, output_dir=f"/home/claude/dream5/pv_net{net}")
    m.load(L, expression_file=f"{DATA}/Database.DREAM4/EXP/dream4_100_0{net}_exp.csv")
    out = m.fit_predict(); n = len(m.genes); iu = np.triu_indices(n, 1)
    y = load_gold_standard(f"{DATA}/Database.DREAM4/GS/dream4_100_0{net}_gs.csv", m.genes)
    y = np.maximum(y, y.T)[iu] > 0
    rows.append(dict(data=f"DREAM4 net{net}", n_lists=len(algs), n_used=len(m.reconstructions),
                     dropped=",".join(m.dropped), aupr=average_precision_score(y, out[iu]), auroc=roc_auc_score(y, out[iu])))
    print(rows[-1], flush=True)

L = "/home/claude/dream5/net1/lists"; EXPR = "/home/claude/dream5/net1/net1_exp.csv"
TFF = f"{R5}/Network1/input data/net1_transcription_factors.tsv"
algs = sorted(f[4:-4] for f in os.listdir(L) if f.startswith("GRN_"))
m = MultiGCN(methods=algs, verbose=False, allow_slow=True, output_dir="/home/claude/dream5/net1",
             config=Config(directed=True, degree=2))
m.load(L, expression_file=EXPR, regulators=TFF); out = m.fit_predict()
gp = {g: i for i, g in enumerate(m.genes)}
gs = pd.read_csv(f"{R5}/Network1/gold standard/DREAM5_NetworkInference_GoldStandard_Network1.tsv", sep="\t", header=None)
gs = gs[gs[0].isin(gp) & gs[1].isin(gp)]
s = out[gs[0].map(gp).to_numpy(), gs[1].map(gp).to_numpy()]
rows.append(dict(data="DREAM5 net1", n_lists=len(algs), n_used=len(m.reconstructions), dropped=",".join(m.dropped),
                 aupr=average_precision_score(gs[2], s), auroc=roc_auc_score(gs[2], s)))
print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.dirname(os.path.abspath(__file__)) + "/../results/default_check.csv", index=False)
