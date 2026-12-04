"""WP0 acceptance on cached dream4_ts10_1; never opens benchmark labels."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("variants", ROOT / "hpc/combine_variants.py")
cv = importlib.util.module_from_spec(spec); spec.loader.exec_module(cv)

def main():
    d = "dream4_ts10_1"
    source = ROOT / "results" / d
    with tempfile.TemporaryDirectory(prefix="corgi_match_") as td:
        result = Path(td) / d
        shutil.copytree(source / "lists", result / "lists")
        shutil.copytree(source / "gcn", result / "gcn")
        shutil.copy2(source / "rgcn.npz", result / "rgcn.npz")
        victim = sorted((result / "gcn").glob("*.npz"))[0]
        removed = victim.name
        victim.unlink()  # isolated temporary copy only
        records = cv.run(ROOT / "benchmarks", Path(td), d,
                         ["acat", "vote", "rank_average"], ["none", "separate", "joint"])
        members = [tuple(x["raw_members"]) for x in records]
        assert len(records) == 9 and len(set(members)) == 1
        out = Path(__file__).parent
        pd.DataFrame([dict(dataset=d, method=x["method"], mode=x["mode"],
                           members=len(x["raw_members"]), removed=removed,
                           identical_members=True) for x in records]).to_csv(out / "results.csv", index=False)
        (out / "manifests.json").write_text(json.dumps(records, indent=2) + "\n")

if __name__ == "__main__":
    main()
