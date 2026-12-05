"""Summarize frozen WP2 scoring tables; never trains or selects configurations."""
import collections
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def write_csv(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (ROOT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def main():
    with (ROOT / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    grouped = collections.defaultdict(dict)
    for r in rows:
        grouped[(r["dataset"], r["algorithm"])][r["mode"]] = float(r["aupr"])
    pairs = []
    for (dataset, algorithm), r in sorted(grouped.items()):
        if "raw" in r:
            pairs.append(dict(dataset=dataset, algorithm=algorithm, **r,
                selected_minus_raw=r["selected"]-r["raw"],
                selected_minus_control=r["selected"]-r["control"]))
    write_csv("paired_algorithms.csv", pairs)
    with (ROOT / "acat_aupr.csv").open() as f:
        combined = list(csv.DictReader(f))
    for r in combined:
        for k in list(r):
            if k != "dataset": r[k] = float(r[k])
        r["selected_combination_minus_raw"] = r["raw_plus_selected"]-r["raw"]
        r["selected_combination_minus_control"] = r["raw_plus_selected"]-r["raw_plus_control"]
    write_csv("paired_combined.csv", combined)
    selections = []
    for d in sorted(x["dataset"] for x in combined):
        record = ROOT / "records" / d
        s = json.loads((record / "selection.json").read_text())
        assert len(s["results"]) == 48
        chosen = s["selected"]
        fits = [json.loads(f.read_text()) for f in (record / "fits").glob("*.json")]
        selections.append(dict(dataset=d, **chosen["config"],
            cross_score=chosen["cross_score"], heldout_score=chosen["heldout_score"],
            config_index=chosen["config_index"],
            grid_task_seconds=sum(r["seconds"] for r in s["results"]),
            final_fit_task_seconds=sum(r["seconds"] for r in fits)))
    write_csv("selected_configs.csv", selections)
    summary = dict(datasets=len(combined), paired_algorithm_cases=len(pairs),
        selected_combination_beats_raw=sum(r["selected_combination_minus_raw"]>0 for r in combined),
        selected_combination_beats_control=sum(r["selected_combination_minus_control"]>0 for r in combined),
        selected_algorithm_beats_raw=sum(r["selected_minus_raw"]>0 for r in pairs),
        selected_algorithm_beats_control=sum(r["selected_minus_control"]>0 for r in pairs),
        selected_features=dict(collections.Counter(r["feature_mode"] for r in selections)),
        selected_weighted=sum(r["keep_weights"] for r in selections),
        grid_task_hours=sum(r["grid_task_seconds"] for r in selections)/3600,
        final_fit_task_hours=sum(r["final_fit_task_seconds"] for r in selections)/3600)
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
