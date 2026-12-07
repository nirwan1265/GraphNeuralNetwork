# Equal-family ACAT on the 13 DREAM datasets

Compare the existing filtered raw ACAT with a single fixed family-weighted ACAT rule. Reuse all frozen eligible algorithm outputs, score transforms, candidate pairs and evaluation rules. No inference or GCN reruns, no label-based weights, no parameter sweep. COVID and nitrogen are outside this experiment.

Each represented family gets **input weight 1**, split equally among its active algorithms. Three algorithms in a family receive **1/3 each**. ACAT divides the weighted sum by the sum of weights. With six represented families, that sum is 6, so each of those three algorithms contributes **1/18 of the total**. Those are the same weights before and after normalization. Missing/excluded members do not consume weight; absent families do not consume weight.

`families.json` fixes the taxonomy before scoring. Broad families are a pragmatic correction for unequal representation, not a claim that all methods within a family are equivalent or that different families are independent. In particular:

- NARROMI combines mutual information and recursive optimization; assign it to information methods.
- KBOOST uses kernel regression and boosting; assign it to regression, not tree ensembles.
- NONLINEARODES uses boosted regression trees in this implementation. DYNGENIE3 and the default RandomForest SWING belong with trees.
- SINCERITIES belongs with regression; GLASSO with precision methods; PIDC, PUC and TDARACNE with information methods.
- The additional frozen members require Bayesian (BNLEARN, G1DBN, NETWORKBMA, SCANBMA) and ODE (SCODE) families. Thus the number of represented families varies by dataset.

This keeps exactly the original filtered member sets: 30 per DREAM4 multifactorial network, 37–38 per DREAM4 size-10 time-series network, and 28/27/25 for DREAM5 simulated/E. coli/yeast. The 25 methods common to all datasets are the fixed rank-sum reference, not the entire ensemble.

Weights enter the existing weighted Cauchy combination. They do not change algorithm scores before ranking and do not weight an already-combined ACAT result. The inputs remain rank-derived pseudo-p-values; this does not perform null calibration or establish statistical significance.

## Reproduction on the HPC server

From `/share/maize/ntanduk/GraphNeuralNetwork/CORGI`, with the existing frozen artifacts present:

```bash
mkdir -p experiments/family_acat_2026-12/logs
sbatch --partition=compute --account=maize_cpu experiments/family_acat_2026-12/run.sbatch
```

The batch script uses the existing environment's Python directly; it does not activate conda. It runs `predict.py` on all 13 datasets, writes a global freeze seal, and only then runs `score.py` separately. Prediction verifies the frozen source/input hashes and requires bit-identical reproduction of the old filtered ACAT. Evaluation requires every unchanged individual/baseline metric to reproduce within 1e-12.

Large prediction vectors and logs remain outside Git. Protocol, per-dataset member weights, freeze hashes, evaluation metadata, CSV results and TABLES.md are retained. All biological scoring is separate from prediction. DREAM5 scores only explicitly labelled directed pairs; DREAM4 keeps the earlier undirected evaluation. AUPR is sklearn average precision, not a single threshold. TP/FP/FN use top 100/500/1,000/2,000 labelled pairs with deterministic pair-index tie-breaking.

The primary rank-sum table compares both ACAT variants and the same 25 individuals on all 13 datasets. A second table ranks each ACAT separately against those same 25 individuals. Rank sums use unrounded AUPR or AUROC; exact ties share their average rank. They are not directly comparable with rank sums from tables with different competitors. These previously examined benchmarks are development comparisons, not untouched validation sets. This experiment does not change the documented default automatically.
