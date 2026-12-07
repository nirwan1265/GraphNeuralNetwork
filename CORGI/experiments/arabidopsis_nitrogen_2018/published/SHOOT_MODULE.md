### Shoot module: nitrogen assimilation, cofactor synthesis and redox metabolism

**The selected shoot module contains 12 genes and 26 of the frozen top-100 predictions.** Four edges are in the overall top 10: PGD3 → UPM1 and its reverse (ranks 6 and 7), and PGD3 → MDH and its reverse (ranks 9 and 10). The shared nitrogen-associated genes are joined by proteins involved in cofactor synthesis and redox metabolism. [Exact module edges](shoots/nitrogen_module_edges.csv).

| Additional gene in the selected shoot module | Supported functional interpretation |
| --- | --- |
| **UPM1 — AT5G40850** | Uroporphyrinogen III methyltransferase, participating in siroheme biosynthesis. Siroheme is a cofactor for nitrite and sulfite reductases. UPM1 catalyses part of this pathway, rather than producing siroheme alone. [Experimental study](https://doi.org/10.1007/s12298-016-0363-1) |
| **MDH — AT3G47520** | Plastidial **NAD-dependent** malate dehydrogenase, implicated in plastid metabolism and chloroplast development. It is distinct from the NADP-dependent enzyme AT5G58330 associated with the light-regulated malate valve. [Experimental study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6139691/) |
| **G6PD3 — AT1G24280** | Plastidic glucose-6-phosphate dehydrogenase, contributing to NADPH production earlier in the oxidative pentose phosphate pathway than PGD1/PGD3; a lactonase step separates their reactions. [Annotation](https://www.ncbi.nlm.nih.gov/gene/839044) |
| **MDAR6 — AT1G63940** | Monodehydroascorbate reductase involved in ascorbate recycling, with chloroplast and mitochondrial localization evidence. This supports a redox-related interpretation, but the network does not measure antioxidant activity. [Protein annotation](https://www.ncbi.nlm.nih.gov/protein/NP_849840.1), [localization evidence](https://suba.live/factsheet/AT1G63940.1.html) |
| **ASR3 — AT2G33550** | Trihelix transcriptional repressor with an experimentally established role in immune-gene regulation. Its presence is a candidate link to transcriptional regulation, not evidence that it controls this nitrogen module. [Li et al., 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4558661/) |
| **AT5G40470** | RNI-like superfamily protein; the biological meaning of its association with UPM1 remains unresolved. [Annotation](https://ncbi.nlm.nih.gov/geoprofiles/72645759) |
| **AT3G02910** | AIG2-like family protein; its association with UPM1 does not establish a specific stress or nitrogen-metabolism function. [Annotation](https://www.ncbi.nlm.nih.gov/gene/821189) |

The UPM1–PGD3 association is consistent with coordinated expression of cofactor-supply and reductant-supply machinery relevant to nitrite assimilation. MDH, G6PD3 and MDAR6 extend this functional context to plastid metabolism and redox processes. These are interpretations of gene functions and expression-derived associations; chlorophyll competition, metabolic flux, oxidative damage and growth–defense resource allocation were not measured by this analysis.

The source experiment followed a short nitrogen-supply response (KNO3 plus NH4NO3 versus KCl control). Consequently, these figures should not be described as demonstrating nitrogen-deficiency chlorosis or low-N photoprotection. [Varala et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6016767/).

### What roots and shoots share

**Both selected modules contain PGD3, PGD1, NIR1, RFNR2 and FD3, but their wiring is not identical.** Three gene pairs are present in both directions in both top-100 networks:

| Predicted pair (both directions) | Root ACAT ranks | Shoot ACAT ranks |
| --- | --- | --- |
| PGD3 → PGD1 / PGD1 → PGD3 | 3 / 4 | 78 / 87 |
| PGD3 → NIR1 / NIR1 → PGD3 | 8 / 9 | 26 / 27 |
| PGD3 → FD3 / FD3 → PGD3 | 21 / 22 | 52 / 91 |

RFNR2 connects directly to PGD3 and NIR1 in the root top 100; in the selected shoot module it instead connects through G6PD3 and MDAR6. The shoot prediction involving ASR3 is **RFNR2 → ASR3 (rank 83)**, not ASR3 → RFNR2. It therefore does not identify ASR3 as an upstream driver of this module.

UPM1 and ASR3 also occur elsewhere in the full root top-100 network, so the extra nodes in the selected shoot module are **not necessarily shoot-specific genes**. The shared functional theme is coordinated nitrogen-assimilation and reductant-supply biology, with different highly ranked associations in the two organs. Different DEG candidate sets and post hoc selection of these modules prevent this comparison from establishing tissue-specific regulation or relative inference accuracy.

### Why show these modules rather than every edge?

The combined main figure displays **selected modules within each organ’s frozen top 100**, retaining every edge between the listed module genes at that budget. It places the five shared genes centrally, shoot-module additions above and root-module additions below; the separate Cytoscape views remain downloadable. They were chosen after inspecting the networks and recognizing biological themes; they are illustrative examples, not an unbiased summary of the full rankings. The complete top-100 figures, editable networks and top-1,000 ranked edge tables remain linked for inspection.

| Display budget (ordered edges) | Root genes represented | Shoot genes represented |
| --- | --- | --- |
| Top 50 | 58 | 54 |
| Top 100 | 107 | 91 |
| Top 500 | 428 | 358 |

A larger display includes more predictions but does not establish more true interactions. Published studies use different rules: for example, EpiNet retained the top 10% and queried biological subnetworks, while an angiosperm GRN study examined subnetworks of increasing edge density. These are study-specific choices, not a universal 0.2 threshold. [EpiNet study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7918732/), [angiosperm GRN study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10321489/).

For CORGI, the exported ACAT scores are uncalibrated rank aggregates, not probabilities or correlations; a cutoff of 0.2 has no established biological interpretation. We retain the top-100 parent graphs for these illustrations. Top-50/top-100/top-500 comparisons can assess sensitivity to the display budget, but should not be used to choose whichever graph best matches a desired biological story.
