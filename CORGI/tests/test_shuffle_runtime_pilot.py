"""Pilot integrity checks; no algorithm inference or biological labels."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/shuffle_runtime_pilot_2026-12/pilot.py"
spec = importlib.util.spec_from_file_location("shuffle_pilot", SCRIPT)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def test_gene_wise_permutation_preserves_values_and_independently_breaks_alignment():
    x = pd.DataFrame(np.tile(np.arange(100), (10, 1)), index=[f"g{i}" for i in range(10)])
    y = pilot.shuffle_rows(x, pilot.SEEDS[0])
    pd.testing.assert_frame_equal(y, pilot.shuffle_rows(x, pilot.SEEDS[0]))
    assert np.array_equal(np.sort(x.values, axis=1), np.sort(y.values, axis=1))
    assert y.index.equals(x.index) and y.columns.equals(x.columns)
    assert not np.array_equal(y.iloc[0], y.iloc[1])
    assert not np.array_equal(y.values, pilot.shuffle_rows(x, pilot.SEEDS[1]).values)


def test_command_is_inference_only_and_preserves_defaults(tmp_path):
    cmd = pilot.command(tmp_path / "expression.csv", "TIGRESS", tmp_path / "output")
    assert cmd[1:4] == ["-m", "corgi.cli", "run"]
    assert "--no-fuse" in cmd and "--strict" in cmd and "--allow-slow" in cmd
    assert "--seed" not in cmd and "--gold-standard" not in cmd and "--use-cached" not in cmd


def test_output_validation_rejects_bad_scores_and_identifiers(tmp_path):
    p = tmp_path / "edges.csv"
    p.write_text("g1,g2,0.5\ng2,g1,0.1\n")
    assert pilot.validate_edges(p, ["g1", "g2"])["edges"] == 2
    p.write_text("g1,g2,nan\n")
    with pytest.raises(ValueError):
        pilot.validate_edges(p, ["g1", "g2"])
    p.write_text("g1,unknown,0.1\n")
    with pytest.raises(ValueError, match="Unknown"):
        pilot.validate_edges(p, ["g1", "g2"])


def test_timeout_and_missing_task_do_not_become_full_cost_estimates():
    records = [dict(algorithm="A", status="ok", wall_seconds=36) for _ in range(5)]
    records += [dict(algorithm="B", status="ok", wall_seconds=1),
                dict(algorithm="B", status="timeout", wall_seconds=600)]
    a, b = pilot.summarize(records, ["A", "B"])
    assert a["projected_100_task_hours"] == 1
    assert b["projected_100_task_hours"] is None
    assert b["timeout"] == 1 and b["missing_or_unfinished"] == 3


def test_prepare_freezes_exact_members_inputs_and_refuses_reuse(tmp_path, monkeypatch):
    # Avoid interrogating the machine's installed packages in a unit test.
    class Freeze:
        stdout, stderr = "test-environment\n", ""
    monkeypatch.setattr(pilot.subprocess, "run", lambda *a, **kw: Freeze())
    monkeypatch.setattr(pilot.subprocess, "check_output", lambda *a, **kw: "test-commit\n")
    monkeypatch.setattr(pilot.platform, "platform", lambda: "test-platform")
    out = tmp_path / "pilot"
    pilot.prepare(out)
    p = pilot.verify(out)
    assert p["members"] == pilot.MEMBERS.read_text().splitlines()
    assert len(p["tasks"]) == 150
    assert {t["shuffle"] for t in p["tasks"]} == set(range(5))
    assert len(set(p["shuffled_sha256"].values())) == 5
    with pytest.raises(FileExistsError):
        pilot.prepare(out)
    assert not (out / "tasks/000").exists()  # preparation never starts inference
    # A corrupted input must prevent execution, before any subprocess launches.
    (out / "inputs/shuffle_0.csv").write_text("corrupt\n")
    with pytest.raises(ValueError, match="Shuffled expression changed"):
        pilot.run(out, 0)


@pytest.mark.parametrize("timeout", [False, True])
def test_worker_records_success_or_timeout_without_running_an_algorithm(tmp_path, monkeypatch, timeout):
    import json
    import sys
    out = tmp_path / "pilot"
    (out / "tasks").mkdir(parents=True)
    (out / "inputs").mkdir()
    expr = out / "inputs/shuffle_0.csv"
    expr.write_text("gene,s1,s2\ng1,1,2\ng2,3,4\n")
    protocol = dict(tasks=[dict(id=0, shuffle=0, algorithm="PEARSON")], cpus=8,
                    timeout_seconds=.1 if timeout else 10,
                    shuffled_sha256={"0": pilot.sha(expr)})
    pilot.write_json(out / "protocol.json", protocol)
    monkeypatch.setattr(pilot, "verify", lambda _: protocol)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    def fake_command(expression, algorithm, output):
        target = output / "lists/GRN_PEARSON.csv"
        code = "import time; time.sleep(10)" if timeout else (
            f"from pathlib import Path; p=Path({str(target)!r}); "
            "p.parent.mkdir(parents=True); p.write_text('g1,g2,0.5\\n')")
        return [sys.executable, "-c", code]
    monkeypatch.setattr(pilot, "command", fake_command)
    assert pilot.run(out, 0) == (1 if timeout else 0)
    record = json.loads((out / "tasks/000/record.json").read_text())
    assert record["status"] == ("timeout" if timeout else "ok")
    assert record["wall_seconds"] > 0 and record["cpu_seconds"] >= 0
    with pytest.raises(FileExistsError):
        pilot.run(out, 0)
