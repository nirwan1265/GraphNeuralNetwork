# Expression-prediction objective: one-fold pilot (Dec 1 2026)

Spec and full write-up: the "MultiGCN: expression-prediction objective — design spec for review" doc
(sections "Pilot first" and "Pilot results"). No gold standard was read by any script here.

- `scripts/pilot_lib.py` — data, grouped splits, per-gene group-permutation null, fold-wise inference,
  the four arms (A1 per-target ElasticNet; A2/A2b/A3 shared coefficient network), held-out R², ablation importance.
- `scripts/run_pilot.py` — nested pilot on one outer fold (`dream4_net1`, `--null`).
- `scripts/time_ecoli.py`, `scripts/time_model_ecoli.py` — E. coli inference and model cost.
- `results/` — pilot JSONs, timings.

Result: on DREAM4 net 1 only A1 predicts held-out time courses (R² 0.129; null 0.010). The shared
coefficient network either overfits or shrinks every coefficient to ~0. On E. coli the two GENIE3
variants take 1.4 h and 2.5 h per inference run, so the pre-registered runtime rule drops them.
The full run is on hold pending a design revision.
