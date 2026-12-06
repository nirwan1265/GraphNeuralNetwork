"""Synthetic saved-output tests only; no inference or biological labels."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/saved_score_audit_2026-12/audit.py"
spec = importlib.util.spec_from_file_location("saved_audit", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_alignment_retains_omissions_and_explicit_zeros(tmp_path):
    f = tmp_path / "edges.csv"
    f.write_text("a,b,0.2\nb,a,0.8\na,c,0\n")
    v, present, info = audit.read_pairs(f, ["a", "b", "c"])
    np.testing.assert_array_equal(v, np.array([.8, 0, 0], dtype=np.float32))
    assert present.tolist() == [True, True, False]
    assert info["explicit_zero_rows"] == 1
    assert info["omitted_undirected_pairs"] == 1
    assert info["stored_zero_undirected_pairs"] == 1
    f.write_text("a,b,0.2\na,b,0.3\n")
    with pytest.raises(ValueError, match="Duplicate"):
        audit.read_pairs(f, ["a", "b", "c"])


def test_null_ties_count_against_beating_and_top_cutoff_includes_ties():
    obs = np.array([1., .5, 0.])
    null = np.tile([.9, .5, 0.], (5, 1))
    row, bins = audit.compare(obs, null, np.ones(3, bool), np.ones((5, 3), bool))
    assert row["beats_all_five"] == 1
    assert row["any_null_tie"] == 2
    assert bins[0]["count"] == 1 and bins[5]["count"] == 2
    obs = np.ones(110)
    row, _ = audit.compare(obs, np.zeros((5, 110)), np.ones(110, bool), np.ones((5, 110), bool))
    assert row["top100_including_ties_n"] == 110


def test_empty_network_is_visible_and_no_common_pairs_is_not_zero(tmp_path):
    f = tmp_path / "empty.csv"
    f.touch()
    v, mask, info = audit.read_pairs(f, ["a", "b", "c"])
    assert info["empty_file"] and info["constant_vector"]
    row, _ = audit.compare(v, np.zeros((5, 3)), mask, np.zeros((5, 3), bool))
    assert row["common_fraction_beats_all_five"] is None


def test_full_synthetic_saved_output_audit_and_hash_guard(tmp_path):
    pilot, wp2, out = tmp_path / "pilot", tmp_path / "wp2", tmp_path / "out"
    snapshot = wp2 / "artifacts" / audit.DATASET
    record = wp2 / "records" / audit.DATASET
    for path in (pilot, snapshot / "lists", snapshot / "predictions", record):
        path.mkdir(parents=True)
    genes = [f"G{i}" for i in range(1, 101)]
    expression = snapshot / "expression.csv"
    expression.write_text("gene,s1,s2\n" + "".join(f"{g},1,2\n" for g in genes))
    i, j = np.triu_indices(100, 1)
    pairfile = snapshot / "predictions/pairs.npz"
    np.savez(pairfile, genes=np.asarray(genes), source=i, target=j)
    members = (audit.PACKAGE / "experiments/filtered_acat_2026-12/records" / audit.DATASET / "filtered.members.txt").read_text().splitlines()
    retained = [a for a in members if a != "GENENET"]
    source_paths = {p for a in retained for p in audit.wrapper_note(a)[2]}
    tasks = [dict(id=k*30+n, shuffle=k, algorithm=a) for k in range(5) for n, a in enumerate(members)]
    p = dict(dataset=audit.DATASET, members=members, seeds=list(range(5)), tasks=tasks,
             source_hashes={f: audit.sha(audit.PACKAGE / f) for f in source_paths},
             expression_sha256=audit.sha(expression))
    audit.json_write(pilot / "protocol.json", p)
    inputs = {"expression.csv": audit.sha(expression)}
    frozen = {"pairs.npz": audit.sha(pairfile)}
    for name in retained:
        original = snapshot / "lists" / f"GRN_{name}.csv"
        original.write_text("G1,G2,0.7\nG2,G1,0.9\nG3,G4,0\n")
        inputs[f"lists/GRN_{name}.csv"] = audit.sha(original)
        vec, _, _ = audit.read_pairs(original, genes)
        np.save(snapshot / "predictions" / f"raw__{name}.npy", vec)
        frozen[f"raw__{name}.npy"] = audit.sha(snapshot / "predictions" / f"raw__{name}.npy")
    for t in tasks:
        if t["algorithm"] == "GENENET":
            continue  # deliberately absent: must never be read
        task = pilot / "tasks" / f"{t['id']:03d}"
        lists = task / "run/lists"
        lists.mkdir(parents=True)
        file = lists / f"GRN_{t['algorithm']}.csv"
        file.write_text("G1,G2,0.3\nG2,G1,0.5\nG3,G4,0\n")
        audit.json_write(task / "record.json", dict(t, status="ok",
            protocol_sha256=audit.sha(pilot / "protocol.json"), output={"sha256": audit.sha(file)}))
    audit.json_write(record / "inputs.json", dict(files=inputs))
    audit.json_write(record / "frozen.json", dict(files=frozen, directed=False))
    audit.audit(pilot, wp2, out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert len(manifest["members"]) == 29 and "GENENET" not in manifest["members"]
    assert manifest["original_pair_vectors_bitwise_reproduced"]
    with pytest.raises(FileExistsError):
        audit.audit(pilot, wp2, out)
    (snapshot / "lists/GRN_ANOVA.csv").write_text("G1,G2,0.1\n")
    with pytest.raises(ValueError, match="Hash mismatch"):
        audit.audit(pilot, wp2, tmp_path / "tampered")
