import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from corgi.steps import save_reconstructions

spec = importlib.util.spec_from_file_location("combine_variants", Path(__file__).parents[1] / "hpc/combine_variants.py")
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)


def fixture_data(tmp_path, joint=True):
    b, r = tmp_path / "bench" / "d", tmp_path / "results" / "d"
    b.mkdir(parents=True)
    (r / "lists").mkdir(parents=True)
    genes = ["g0", "g1", "g2", "g3"]
    pd.DataFrame(np.eye(4), index=genes).to_csv(b / "expression.csv")
    mats = {}
    for z, name in enumerate(["A", "B", "C"]):
        M = np.random.default_rng(z).random((4, 4)); np.fill_diagonal(M, 0)
        mats[name] = pd.DataFrame(M, index=genes, columns=genes)
        i, j = np.nonzero(M)
        pd.DataFrame([(genes[a], genes[c], M[a, c]) for a, c in zip(i, j)]).to_csv(
            r / "lists" / f"GRN_{name}.csv", header=False, index=False)
    save_reconstructions({"A": mats["A"], "B": mats["B"]}, r / "gcn" / "ab.npz")
    (r / "gcn" / "C.none").touch()
    if joint:
        save_reconstructions(mats, r / "rgcn.npz")
    return b.parent, r.parent


def test_matched_outputs_have_identical_member_sets(tmp_path):
    bench, results = fixture_data(tmp_path)
    records = cv.run(bench, results, "d", ["acat", "vote", "rank_average"], ["none", "separate", "joint"])
    files = list((results / "d/fused").glob("*.members.txt"))
    assert len(files) == 9
    assert {p.read_text() for p in files} == {"A\nB\n"}
    assert all(x["raw_members"] == ["A", "B"] for x in records)
    assert all("C" in x["dropped"] for x in records)


def test_missing_mode_and_unmatched_manifest(tmp_path):
    bench, results = fixture_data(tmp_path, joint=False)
    recs = cv.run(bench, results, "d", ["acat"], ["none", "separate", "joint"])
    assert all(x["available_modes"] == ["none", "separate"] for x in recs)
    recs = cv.run(bench, results, "d", ["acat"], ["none", "separate"], matched=False)
    assert all(x["raw_members"] == ["A", "B", "C"] for x in recs)
    assert recs[1]["reconstruction_members"] == ["A", "B"]
    manifest = json.loads((results / "d/fused/acat_gcn-separate.members.json").read_text())
    assert manifest["matched"] is False


def test_empty_intersection_fails(tmp_path):
    bench, results = fixture_data(tmp_path)
    genes = ["g0", "g1", "g2", "g3"]
    save_reconstructions({"C": pd.DataFrame(np.eye(4), index=genes, columns=genes)}, results / "d/rgcn.npz")
    with pytest.raises(ValueError, match="no common"):
        cv.run(bench, results, "d", ["acat"], ["none", "separate", "joint"])
