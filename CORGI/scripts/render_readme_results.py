"""Build the compact public benchmark view from frozen score tables only."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parent
RAW = PACKAGE / "experiments/filtered_acat_2026-12"
GCN = PACKAGE / "experiments/filtered_gcn_acat_2026-12"
METHODS = {
    "Filtered raw ACAT": "Filtered raw ACAT (ours)",
    "Filtered per-algorithm GCN + ACAT": "Filtered GCN + ACAT (ours)",
    "GENIE3_RF": "GENIE3-RF",
    "GRNBOOST2": "GRNBoost2",
    "PORTIA": "PORTIA",
    "CLR": "CLR",
    "ARACNE": "ARACNE",
    "PEARSON": "Pearson",
}
DATASETS = {
    **{f"dream4_mf100_{i}": f"DREAM4 MF100 · {i}" for i in range(1, 6)},
    **{f"dream4_ts10_{i}": f"DREAM4 TS10 · {i}" for i in range(1, 6)},
    "dream5_net1_insilico": "DREAM5 simulated",
    "dream5_net3_ecoli": "DREAM5 E. coli",
    "dream5_net4_yeast": "DREAM5 yeast",
}


def load_verified(folder, name):
    manifest = json.loads((folder / "evaluation.json").read_text())
    path = folder / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["result_hashes"][name], path
    return pd.read_csv(path)


def application_sections(text):
    """Preserve separately generated application reports during benchmark refresh."""
    sections = []
    for name in ("COVID", "ARABIDOPSIS"):
        start = f"<!-- {name}_RESULTS_START -->"
        end = f"<!-- {name}_RESULTS_END -->"
        if start not in text:
            continue
        first = text.index(start)
        last = text.index(end, first) + len(end)
        sections.append(text[first:last])
    return "\n" + "\n\n".join(sections) + "\n\n" if sections else ""


def main():
    individuals = load_verified(RAW, "results.csv")
    individuals = individuals[individuals.kind.eq("individual") & individuals.eligible.eq(True)]
    models = load_verified(GCN, "results.csv")
    scores = pd.concat([individuals, models], ignore_index=True)
    scores = scores[scores.method.isin(METHODS) & scores.dataset.isin(DATASETS)]
    assert len(scores) == 13 * 8 and not scores.duplicated(["dataset", "method"]).any()
    assert scores[["aupr", "auroc"]].notna().all().all()
    assert ((scores[["aupr", "auroc"]] >= 0) & (scores[["aupr", "auroc"]] <= 1)).all().all()
    ranks = load_verified(GCN, "ranks.csv")
    sums = load_verified(GCN, "rank_sums.csv")
    assert ranks.groupby("dataset").size().eq(29).all() and ranks.dataset.nunique() == 13
    recalculated = ranks.groupby("dataset").aupr.rank(ascending=False, method="average")
    assert (recalculated == ranks["rank"]).all()
    totals = ranks.groupby("method")["rank"].sum()
    assert all(totals[r.method] == r.rank_sum for r in sums.itertuples())
    matched = scores.merge(ranks, on=["dataset", "method"], suffixes=("", "_rank"))
    assert len(matched) == len(scores) and (abs(matched.aupr-matched.aupr_rank) < 1e-12).all()
    view = sums[sums.method.isin(METHODS)].sort_values("rank_sum")
    assert view.iloc[0].method == "Filtered raw ACAT" and view.iloc[0].rank_sum == 59

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(10.5, 5.8), layout="constrained")
    colors = ["#087F72" if n == "Filtered raw ACAT" else
              "#3B68B0" if n == "Filtered per-algorithm GCN + ACAT" else "#A6AFBD"
              for n in view.method]
    bars = ax.barh([METHODS[n] for n in view.method], view.rank_sum, color=colors, height=.65)
    ax.invert_yaxis()
    ax.set_xlim(0, 330)
    ax.set_xlabel("Sum of AUPR ranks across 13 datasets — lower is better", labelpad=12)
    ax.set_title("Filtered raw ACAT has the lowest rank sum", loc="left", fontsize=16, weight="bold", pad=17)
    ax.xaxis.grid(True, color="#E7EAF0")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for bar, value in zip(bars, view.rank_sum):
        ax.text(value+4, bar.get_y()+bar.get_height()/2, f"{value:g}", va="center", color="#253144", weight="bold")
    fig.set_facecolor("white")
    ax.set_facecolor("white")
    figure = PACKAGE / "docs/figures/benchmark_rank_sums.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=180, facecolor="white", metadata={"Software": "CORGI saved-score report"})
    plt.close(fig)

    table = ["| Dataset | " + " | ".join(METHODS.values()) + " |",
             "|---|" + "---:|" * len(METHODS)]
    indexed = scores.set_index(["dataset", "method"])
    for dataset, label in DATASETS.items():
        best = indexed.loc[dataset, ["aupr", "auroc"]].max()
        cells = []
        for name in METHODS:
            values = []
            for metric in ("aupr", "auroc"):
                value = indexed.loc[(dataset, name), metric]
                text = f"{value:.4f}"
                values.append(f"**{text}**" if abs(value-best[metric]) < 1e-12 else text)
            cells.append(" / ".join(values))
        table.append(f"| {label} | " + " | ".join(cells) + " |")

    def overview(prefix):
        return "\n".join([
            "# CORGI", "",
            '**CORGI — Cauchy-cOmbined Relational Graph Inference** — is a framework for inferring gene regulatory networks from gene-expression data. It brings together multiple inference approaches, including correlation, mutual information, regression and tree ensembles, to produce one ranked list of candidate gene connections. The registry contains **48 methods and variants**; each analysis uses a selected subset based on the available data, runtime requirements and supported implementations.', "",
            '**Our recommended workflow is filtered raw ACAT.** Each eligible algorithm independently scores candidate gene pairs. CORGI converts those scores into within-algorithm ranks and combines the rank-derived values using **ACAT, a Cauchy-based combination**, with equal weight for each selected algorithm. The resulting network prioritizes edges using evidence from multiple methods. ACAT scores express relative support; they are not calibrated probabilities of regulation, and agreement among related algorithms is not independent biological confirmation.', "",
            'Across the **13 DREAM4 and DREAM5 datasets** below, filtered raw ACAT has the lowest overall AUPR rank sum among the methods in this comparison, although it does not win every dataset. Known regulatory edges are reserved for benchmark evaluation, not algorithm selection or combination weights. **GCN reconstruction remains an optional comparison.** We also apply filtered raw ACAT to COVID-positive longitudinal expression data and Arabidopsis nitrogen-response data, analysing roots and shoots separately.', "",
            "## Results", "",
            "**Each cell is AUPR / AUROC. Higher is better for both.** Bold marks the best shown value for each metric in that dataset, including ties, using unrounded scores. All 13 datasets are shown individually; no dataset averages.", "",
            *table, "",
            "MF100 = DREAM4 multifactorial, 100 genes; TS10 = DREAM4 time series, 10 genes. AUPR is average precision. Both CORGI variants use the same eligible algorithms on each dataset.", "",
            "## Overall ranks — lower is better", "",
            f"![AUPR rank sums across 13 datasets, lower is better: filtered raw ACAT 59, GENIE3-RF 75, GRNBoost2 87, filtered GCN + ACAT 105, Pearson 189, PORTIA 202, CLR 211, ARACNE 288.5.]({prefix}docs/figures/benchmark_rank_sums.png)", "",
            "Ranks are calculated against all **29 methods** in the published comparison on each of the same 13 datasets, then summed. The chart shows the eight methods above. **Filtered raw ACAT ranks first overall**, though it does not win every dataset.", "",
            f"**Combination choice:** retain equal-weight filtered raw ACAT. Giving algorithm families equal total weight reduced AUPR on 10 of the same 13 datasets; the eligible algorithms were identical in both versions. [Family-weighting comparison]({prefix}experiments/family_acat_2026-12/TABLES.md)", "",
            'The chart sums each method’s AUPR ranks across datasets; it does not combine edge ranks. A simple raw rank-sum/rank-average ensemble is implemented and was explored earlier, but is **not yet included in this matched, filtered 13-dataset table**.', "",
            "No known regulatory edges were used for training, algorithm selection or tuning. These are previously examined development benchmarks: DREAM4 uses undirected pairs; DREAM5 uses directed TF→target pairs and scores only explicitly labelled pairs. ACAT outputs are rank-based scores, not calibrated significance probabilities.", "",
            f"[Full benchmark results]({prefix}docs/BENCHMARK_RESULTS_2026-12.md) · [Evaluation protocol and saved results]({prefix}experiments/filtered_gcn_acat_2026-12/README.md)", "",
        ])

    root_readme = REPO / "README.md"
    root_readme.write_text(overview("CORGI/") + application_sections(root_readme.read_text()) +
        "[Installation and usage](CORGI/README.md#installation) · [Data-type filtering](CORGI/docs/DATA_TYPE_SELECTION.md)\n")
    manual = PACKAGE / "README.md"
    old = manual.read_text()
    tail = old[old.index("## Installation\n"):]
    manual.write_text(overview("") + application_sections(old) + "## Use the raw ACAT combination\n\n"
        "The API's GCN option is still enabled by default. Set `gcn=False` explicitly for raw ACAT:\n\n"
        "```python\nfrom corgi import run_algorithms, combine\n\n"
        "networks = run_algorithms(\n    \"expression.csv\", methods=\"steadystate\", output_dir=\"inference\"\n)\n"
        "edges = combine(networks, method=\"acat\", gcn=False)\n```\n\n" + tail)
    print("Verified 208 AUPR/AUROC values and all 29-method rank sums; updated both READMEs and one chart.")


if __name__ == "__main__":
    main()
