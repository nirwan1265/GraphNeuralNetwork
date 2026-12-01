import os, sys, time, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/graphneuralnetwork/MultiGCN")
from multigcn import MultiGCN
from multigcn.topology.threshold import top_x_percent_edges
from multigcn.training.train import train_joint
from multigcn.fusion.combine import agreement_weights
L = "/home/claude/dream5/net3/lists"; D = "/home/claude/graphneuralnetwork/data/e_coli/DREAM5_network_inference_challenge/Network3/input data"
meth = sorted(f[4:-4] for f in os.listdir(L) if f.startswith("GRN_"))
m = MultiGCN(methods=meth, verbose=False, output_dir="/home/claude/dream5/tmp", allow_slow=True)
t = time.time(); m.load(L, expression_file=f"{D}/net3_exp_for_geneci.csv"); print("load", round(time.time()-t), flush=True)
n = len(m.genes); t = time.time()
adjs = {a: top_x_percent_edges(M, 8 / (n - 1)) for a, M in m.matrices.items()}; print("graphs", round(time.time()-t), "edges/alg", int(np.mean([a.sum()/2 for a in adjs.values()])), flush=True)
t = time.time(); r = train_joint(adjs, epochs=20, seed=0); print("20 epochs + decode", round(time.time()-t), flush=True)
t = time.time(); w = agreement_weights(m.matrices); print("agreement weights", round(time.time()-t), flush=True)
