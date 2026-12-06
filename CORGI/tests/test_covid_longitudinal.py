"""Synthetic trajectory, cohort, orientation and frozen-output safety checks."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/covid_positive_longitudinal_2026-12/pipeline.py"
spec = importlib.util.spec_from_file_location("covid", SCRIPT)
covid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(covid)


def fixture_inputs():
    ids = ["1_D0", "1_D3A", "1_D3B", "1_D7", "2_D3", "2_D7", "3_D0", "4_D0", "1_DE", "5_D0"]
    meta = pd.DataFrame({"Public.Sample.ID": ids, "Public.ID": [1,1,1,1,2,2,3,4,1,5],
                         "Day": ["D0","D3","D3","D7","D3","D7","D0","D0","DE","D0"],
                         "COVID": [1,1,1,1,1,1,1,0,1,1]})
    qc = pd.DataFrame({"Public.Sample.ID": ids, "percent.mt": 1, "Genes.Detected": 12000,
                       "Median.Exon.CV": .1, "Exon.CV.MAD": .1, "Exonic.Rate": .5,
                       "Median.3..bias": .1})
    qc.loc[9, "Genes.Detected"] = 10000  # strict threshold, not >=
    tpm = pd.DataFrame([range(10), range(10,20)], index=["A","B"], columns=ids, dtype=float)
    return tpm, meta, qc


def test_selection_averages_before_log_and_preserves_unequal_patient_trajectories():
    expr, ts, obs, temporal, audit, summary = covid.make_inputs(*fixture_inputs())
    assert expr.shape == (2, 6)
    assert expr.loc["A", "1_D3"] == np.log2(1 + (1+2)/2)
    assert ts.time.tolist() == [0,3,7,3,7]
    assert temporal.patient.tolist() == ["1","1","1","2","2"]
    assert summary["patients"] == 3 and summary["temporal_patients"] == 2
    assert summary["within_patient_intervals"] == 3
    assert audit.loc[audit.selected, "COVID"].eq(1).all()
    assert not audit.loc[audit.selected, "Day"].eq("DE").any()
    assert "3_D0" in expr.columns and "3_D0" not in temporal.observation.tolist()


def test_metadata_mismatch_and_duplicate_ids_fail():
    tpm, meta, qc = fixture_inputs()
    with pytest.raises(ValueError, match="sets differ"):
        covid.make_inputs(tpm.iloc[:, :-1], meta, qc)
    meta.loc[1, "Public.Sample.ID"] = meta.loc[0, "Public.Sample.ID"]
    with pytest.raises(ValueError, match="Duplicate"):
        covid.make_inputs(tpm, meta, qc)


def test_directed_scores_preserved_undirected_methods_mirrored(tmp_path):
    path = tmp_path / "edges.csv"
    path.write_text("a,b,0.9\nb,a,0.2\na,c,0.5\n")
    directed, _ = covid.read_edges(path, ["a","b","c"])
    symmetric, _ = covid.read_edges(path, ["a","b","c"], True)
    assert directed.tolist() == [.9,.5,.2,0,0,0]
    assert symmetric.tolist() == [.9,.5,.9,0,.5,0]
    path.write_text("a,b,0.9\na,b,0.2\n")
    with pytest.raises(ValueError, match="Duplicate"):
        covid.read_edges(path, ["a","b","c"])


def test_fixed_members_and_safe_modes():
    selected, excluded = covid.selection()
    assert len(selected) == 21
    assert selected["DYNGENIE3"]["mode"] == "trajectory"
    assert all(s["mode"] == "pooled" for a,s in selected.items() if a != "DYNGENIE3")
    assert {"DYNUGENE", "PCIT", "GENENET", "KO_ZSCORE", "LEAP", "SWING", "SCODE", "PIDC"} <= set(excluded)


def test_dyn_wrapper_receives_actual_trajectory_file_and_no_steady_state(tmp_path, monkeypatch):
    selected, _ = covid.selection()
    monkeypatch.setattr(covid, "verify", lambda out: dict(methods=selected, seed=777))
    external = tmp_path / "external"
    external.mkdir()
    (external / "dynGENIE3.py").write_text("# fixture, never executed\n")
    monkeypatch.setenv("DYNGENIE3_PATH", str(external))
    seen = {}
    def fake_run(path, run_name):
        seen["args"] = covid.sys.argv.copy()
    monkeypatch.setattr(covid.runpy, "run_path", fake_run)
    monkeypatch.setattr(covid.sys, "argv", [])
    covid.worker(tmp_path, "DYNGENIE3")
    args = seen["args"]
    assert args[1] == "-"
    assert args[3] == str(tmp_path / "inputs/timeseries.csv")
    assert json.loads(args[4])["nthreads"] == 8


def test_partial_outputs_refused_then_frozen_directed_acat(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    pd.DataFrame({"gene_id":["a","b","c"]}).to_csv(inputs / "genes.csv", index=False)
    p = dict(members=["A","B"], methods={n:dict(symmetric=False) for n in ["A","B"]},
             inputs={"genes.csv":covid.sha(inputs / "genes.csv")}, source_hashes={})
    covid.write_json(tmp_path / "protocol.json", p)
    with pytest.raises(ValueError, match="partial ensemble"):
        covid.combine(tmp_path)
    for name in p["members"]:
        task = tmp_path / "tasks" / name
        (task / "lists").mkdir(parents=True)
        f = task / "lists" / f"GRN_{name}.csv"
        f.write_text("a,b,0.8\nb,a,0.2\na,c,0.6\n")
        covid.write_json(task / "record.json", dict(algorithm=name, status="ok",
            protocol_sha256=covid.sha(tmp_path / "protocol.json"), output=dict(sha256=covid.sha(f))))
    covid.combine(tmp_path)
    result = pd.read_csv(tmp_path / "combined/filtered_raw_acat.csv.gz")
    assert len(result) == 6 and result.iloc[0][["source","target"]].tolist() == ["a","b"]
    (tmp_path / "tasks/A/lists/GRN_A.csv").write_text("a,b,0.4\n")
    with pytest.raises(ValueError, match="output changed"):
        covid.combine(tmp_path)
