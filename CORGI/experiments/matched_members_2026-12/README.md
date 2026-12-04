# WP0: matched comparison members (December 4, 2026)

Question: do all nine fusion/GCN variants use identical algorithm members when
one reconstruction is missing?

`check.py` copied cached `dream4_ts10_1` networks and reconstructions to a
temporary directory, removed ANOVA's independent reconstruction there, and ran
all nine variants. No inference, retraining, scheduler emulation, or biological
labels were needed: this directly exercises the same cached-output interface.
The source artifacts were untouched.

| Modes | Combiners | Matched algorithms | Outcome |
|---|---|---:|---|
| none / independent / joint | ACAT / vote / rank-average | 38 in all nine | pass |

See `results.csv` and `manifests.json`. Plain member lists are identical; JSON
manifests additionally record raw and reconstructed members, available modes,
and exclusions. `--no-matched` preserves the former union behavior and records
its unequal reconstruction sets explicitly.

This matches **output members**, not the graphs used to train existing joint
artifacts. A joint model trained with an extra relation can retain its influence
after that relation's output is dropped. A causal comparison of joint versus
independent training must retrain the joint model on the frozen common set.
Do not interpret old, filtered joint artifacts as that stronger control.
