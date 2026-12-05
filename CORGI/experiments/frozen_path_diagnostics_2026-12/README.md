# Path and raw-support diagnostics on frozen GCN predictions

## Scope

No retraining, new predictions, model selection or threshold changes. Analyse
frozen three-seed GCN and raw+GCN outputs at score cutoff 0.4 / agreement 30%
for E. coli and DREAM5 simulated, using the same 28 input algorithms. E. coli
was the best observed grid setting; simulated was the subsequent fixed transfer.
Both datasets have previously been evaluated, so these are explanatory analyses.

All original input/prediction hashes are verified. The separate prepare stage
computes and freezes structural/support features for both datasets before the
external scoring stage reads any biological labels. No gold graph is used to
compute paths, connected components, shared parents, votes, bins or quartiles.

## Fixed analyses

1. Shortest **directed** path in the frozen voting input graph: two, three,
   four or more hops, or no directed path. Remove the candidate edge itself
   when it belongs to the input graph; do not change its frozen prediction.
   Input edges and proposals outside the input are reported separately.
2. For each frozen model and top 100/500/1,000/2,000 **labelled** pairs, report
   TP/FP by path class and input membership. Report edges promoted and removed
   versus matched raw ACAT, including their raw-support strata.
3. Match on exact vote count and raw-ACAT percentile band. Percentiles are
   defined over all eligible pairs, with boundaries 50, 80, 90, 95, 98, 99,
   99.5 and 99.9%. Within each stratum, define upper/lower GCN-score quartiles
   using midpoint ranks over the full candidate universe. Ties share ranks;
   constant-score strata have no high/low designation. Then score only the
   labelled subset. Repeat descriptively for raw+GCN scores.
4. Standardize high/low labelled precision to identical stratum weights:
   min(labelled high count, labelled low count). Only strata with both groups
   contribute; report their coverage and counts. Summaries cover all support
   and, separately, the strongest 1% of raw predictions, with input/non-input
   edges separate. Also report matching additionally on path class.

The remaining difference in raw percentile within a bin is reported in
matched_support.csv. This is approximate matching, not exact score matching,
causal adjustment or an independent test. No inferential p-values are claimed;
edges share genes and incomplete labels need not be representative.

No directed path does not imply no shared context. Report membership in the
same weak component and shared input parent (A<-B->C), computed on the original
input graph. These are supplementary counts, not a new GCN scoring rule.
Path length is not an attribution of a prediction to a neural layer: both
endpoint embeddings, shared parameters and normalization can affect scores.

## Execution

Job 2338614 on HPC. Full package tests and focused diagnostic tests run before
prepare and score. Large feature arrays remain in ignored artifacts/. Small
protocols, hash seals and diagnostic tables are committed. Outputs are:

- path_counts.csv: selected TP/FP and input/path classes, with labelled base rates.
- promotions_by_path.csv: gained/lost edges against raw ACAT by path class.
- promotions_by_support.csv: gained/lost edges by exact votes and raw-score bands.
- matched_support.csv: high/low score counts and precision within support strata.
- matched_support_and_path.csv: same comparison also controlling path class.
- matched_summary.csv: standardized precision differences and matching coverage.
- overall.csv: reproduction of prior frozen AUPR and label counts.

## Results

**The diagnostic does not support increasing propagation depth as the next
fix.** The GCN can rank genuine short-path edges highly on E. coli, but the
relationship between topology and true regulation changes on DREAM5 simulated.
Its errors are not concentrated in an unexplored reservoir of longer paths.

### New proposals outside the input graph

These rows are the non-input subset of each GCN-only top 1,000 **labelled**
pairs. They are not 1,000 new proposals per dataset. Paths use predicted input
edges, so a two-hop route is not proof of a true biological indirect pathway.

| Dataset | Shortest directed input path | Labelled proposals | TP | FP | Precision |
| --- | --- | ---: | ---: | ---: | ---: |
| E. coli | 2_hops | 67 | 35 | 32 | 52.24% |
| E. coli | 3_hops | 29 | 17 | 12 | 58.62% |
| E. coli | 4plus | 0 | 0 | 0 | — |
| E. coli | no_path | 755 | 4 | 751 | 0.53% |
| DREAM5 simulated | 2_hops | 280 | 24 | 256 | 8.57% |
| DREAM5 simulated | 3_hops | 26 | 2 | 24 | 7.69% |
| DREAM5 simulated | 4plus | 0 | 0 | 0 | — |
| DREAM5 simulated | no_path | 64 | 2 | 62 | 3.12% |

E. coli: all 96 labelled non-input pairs with two-/three-hop paths appear in
the GCN top 1,000; 52 are true. The model therefore is not simply missing
these short-path truths. But it also selects 755 non-input pairs with no
directed path, only four true. Of those 755, 742 cross weak components.
In its top 100, the non-input short-path subset is 43 TP / 13 FP.

DREAM5 simulated: new two-hop proposals in the top 1,000 contain 24 TP / 256
FP, and three-hop proposals contain 2 TP / 24 FP. Of the 280 two-hop proposals,
258 also have a shared input parent; these motif categories overlap. These
counts describe predicted topology, not an established causal mechanism.

Across all eligible E. coli pairs, no leave-one-edge-out shortest directed
path is four or more hops. This does not rule out longer walks with shortcuts.
On simulated data there are 56 four-or-more-hop pairs, all labelled negatives;
none enters the GCN top 1,000. There is no observed longer-path true-edge pool
in these particular sparse voting graphs.

The input graphs themselves contain only 626 and 756 edges. No-path status
is relative to those sparse inputs, not proof that two genes are biologically
unrelated. In fact many raw-ACAT true edges lack such an input path.

### Similar raw support, different GCN scores

Primary diagnostic slice: non-input pairs in the strongest 1% of raw-ACAT
predictions. Compare upper/lower GCN-score quartiles within exact vote counts
and the prespecified raw percentile bands. Rates below are standardized to
identical stratum weights; they are not simply pooled TP divided by pooled N.

| Dataset | Higher GCN precision | Lower GCN precision | Difference | Matched labelled high / low | Strata covered |
| --- | ---: | ---: | ---: | ---: | ---: |
| E. coli | 22.34% | 8.74% | +13.60 pp | 377 / 366 | 20 / 24 |
| DREAM5 simulated | 10.74% | 35.09% | -24.35 pp | 610 / 550 | 24 / 25 |

Higher GCN scores distinguish more true edges on E. coli, but prefer more
false edges on simulated data even among candidates with similar raw support.
Weighted mean raw percentiles are close: 99.521 vs 99.489 on E. coli, and
99.396 vs 99.392 on simulated data. Binning still leaves residual differences,
and these are descriptive associations rather than causal effects.

This strong-candidate result differs from pooling the whole network. Across
all raw-support levels, higher GCN scores on non-input pairs have standardized
precision 1.50% vs 1.02% (E. coli) and 1.18% vs 0.92% (simulated). Broad weak
signal therefore does not guarantee a useful ordering of the strongest raw
candidates, which matter most to the final ranked network.

Within input edges, simulated high-GCN precision is 60.85% vs 79.37% in the
matched low-GCN group (189 labelled pairs each). E. coli’s analogous sample
is much smaller: only 44 high / 33 low labelled pairs have matched support.

Additional matching on path class has **no high/low overlap** for two-/three-
hop groups in the top-1% slice: the low-GCN groups contain no such pairs.
Therefore we cannot isolate an independent GCN-score effect within those
path classes. In the no-path class, matched high/low precision remains
11.84% vs 7.44% on E. coli and 19.20% vs 27.40% on simulated data, on different
matched subsets. Do not treat these as independent confirmation.

### Actual changes relative to raw ACAT

| Dataset | Ranking | TP gained at top 1,000 | TP lost | Net TP change |
| --- | --- | ---: | ---: | ---: |
| E. coli | gcn | 5 | 130 | -125 |
| E. coli | raw_plus_gcn | 1 | 2 | -1 |
| DREAM5 simulated | gcn | 46 | 250 | -204 |
| DREAM5 simulated | raw_plus_gcn | 6 | 11 | -5 |

Most E. coli short-path truths were already captured by raw ACAT: among the
23 additional short-path pairs promoted by GCN-only at top 1,000, only one
is true. It also promotes 741 no-path pairs (4 TP / 737 FP), while dropping
764 no-path pairs containing 130 true edges. For the combined output, 16
promoted short-path pairs contain only one true edge.

Simulated GCN-only promotes 264 new two-hop pairs (23 TP / 241 FP) and 26
three-hop pairs (2 TP / 24 FP). Thus simply deleting the third layer would
not specifically address the larger two-hop false-positive group. A path
length is not a causal attribution to a neural layer; both endpoints are
encoded, and shared parameters/normalization also affect the score.

### Interpretation and next decision

Do not infer that every no-path edge is bad: raw ACAT loses many true edges
when the GCN overrides them. Nor should we remove all two-/three-hop pairs:
they include useful E. coli predictions. The topology-to-truth relationship
does not transfer consistently between these two datasets.

These results prioritize preserving strong direct algorithm evidence and
understanding when graph-based ranking is trustworthy. A two-layer control
could still be an experiment, but the diagnostics do not establish that it
will help, and they provide no rationale for blindly increasing depth.
No graph filter, threshold, architecture or prediction has been changed.

### Validation

Job 2338614 exited zero. Full suite: 137 passed, one skipped. Three focused
tests passed (directed shortest paths with edge exclusion, disconnected and
shared-parent cases, support-stratum quartiles, unsigned sorting and explicit
directional label masks). All six original AUPRs and all 24 model/budget
TP/FP totals reproduce the prior frozen evaluations. Output hashes verified.
Gold was used only in external diagnostics after structural features froze.
No training was performed.
