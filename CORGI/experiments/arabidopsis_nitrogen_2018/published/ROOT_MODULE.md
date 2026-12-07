### Root module: nitrogen assimilation and NADPH supply

**The root network contains a biologically coherent group connecting pentose-phosphate metabolism, electron transfer and nitrite reduction.** Among the seven genes below, the frozen top-100 network contains 15 directed predictions, including six of the top 10. PGD3–TKL1 occupies ranks 1–2, PGD3–PGD1 ranks 3–4, and PGD3–NIR1 ranks 8–9 (the two directions are counted separately). [Exact module edges](roots/nitrogen_module_edges.csv).

This module is included in the combined figure above, where edge colour identifies organ membership. In the separately linked Cytoscape view, orange marks overall ACAT ranks 1–10 and gray marks ranks 11–100. In both views, arrows are expression-derived predictions, not biochemical reaction arrows.

| Gene / locus | Established function relevant to this group |
| --- | --- |
| **PGD3 — AT5G41670** | 6-phosphogluconate dehydrogenase; produces NADPH in the oxidative pentose phosphate pathway. [PGD study](https://academic.oup.com/plphys/article/171/1/192/6114929) |
| **PGD1 — AT1G64190** | Another 6-phosphogluconate dehydrogenase isoform, linking the same pathway to reductant supply. [PGD study](https://academic.oup.com/plphys/article/171/1/192/6114929) |
| **TKL1 — AT3G60750** | Transketolase; rearranges sugar phosphates in the nonoxidative pentose phosphate pathway. It does not itself produce NADPH. [Annotation](https://www.uniprot.org/uniprotkb/F4JBY2/entry) |
| **RFNR2 — AT1G30510** | Root-type ferredoxin–NADP reductase, connecting NADPH and ferredoxin electron transfer. [Annotation](https://www.ncbi.nlm.nih.gov/gene/839930) |
| **FD3 — AT2G27510** | Ferredoxin 3, an electron carrier. [Annotation](https://www.ncbi.nlm.nih.gov/gene/817297) |
| **NIR1 — AT2G15620** | Ferredoxin-dependent nitrite reductase, which reduces nitrite to ammonium. [Annotation](https://www.ncbi.nlm.nih.gov/nuccore/AY142685) |
| **AT4G25835** | Annotated AAA-type ATPase / P-loop NTPase-family protein. Its connection to nitrogen assimilation in this subnetwork remains unresolved. [Annotation](https://ncbi.nlm.nih.gov/geoprofiles/55557427) |

**Biochemical context.** In nonphotosynthetic root plastids, NADPH from the oxidative pentose phosphate pathway can supply electrons through root-type ferredoxin reductase and ferredoxin to nitrite reductase. This connects carbon metabolism to the reduction of nitrite into ammonium. [Wang et al., 2000](https://pmc.ncbi.nlm.nih.gov/articles/PMC149118/).

```mermaid
flowchart LR
    PPP["Oxidative pentose phosphate pathway<br/>PGD1 / PGD3"] -->|"produces"| NADPH["NADPH"]
    NADPH -->|"root FNR: RFNR2"| FD["Reduced ferredoxin<br/>FD3"]
    FD -->|"electron donation to NIR1"| NIR["Nitrite → ammonium"]
```

*This schematic summarizes known biochemical roles; it is not an inferred regulatory path. PGD1/PGD3 act on 6-phosphogluconate, not directly on glucose-6-phosphate. TKL1 participates in associated nonoxidative sugar-phosphate rearrangements. The displayed inferred network does not contain every step of the schematic: RFNR2 → FD3 and FD3 → NIR1 are absent from its top 100 edges.*

Earlier Arabidopsis experiments reported coordinated nitrate responses involving nitrite reductase, ferredoxin/reductase and pentose-phosphate enzymes, supporting this functional interpretation. Thus, CORGI brings together genes with a plausible shared role in the root nitrogen response. This is a qualitative biological observation, not a measured improvement in regulatory-edge accuracy. [Wang et al., 2003](https://pmc.ncbi.nlm.nih.gov/articles/PMC166997/).
