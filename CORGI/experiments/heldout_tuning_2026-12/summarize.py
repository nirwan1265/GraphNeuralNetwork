"""Collect the full 20-task label-free grid; never reads biological labels."""
import json
from pathlib import Path
import pandas as pd
from corgi.tuning.heldout import collect_results

ROOT = Path(__file__).parent
report = collect_results(sorted((ROOT / "tasks").glob("task_*.json")))
(ROOT / "selected.json").write_text(json.dumps(report, indent=2) + "\n")
pd.DataFrame([{**r["config"], **{k: r[k] for k in ("config_index", "cross_score", "heldout_score", "seconds")}}
              for r in report["results"]]).to_csv(ROOT / "results.csv", index=False)
print(report["selected"])
