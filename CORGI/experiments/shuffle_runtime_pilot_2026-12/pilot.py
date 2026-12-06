"""Five expression shuffles; runtime feasibility only. Never imports a scorer."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]
DATASET = "dream4_mf100_1"
EXPRESSION = PACKAGE / "benchmarks" / DATASET / "expression.csv"
MEMBERS = PACKAGE / "experiments/filtered_acat_2026-12/records" / DATASET / "filtered.members.txt"
SEEDS = [2026120501 + i for i in range(5)]
CPUS = 8
TIMEOUT = 600
CONCURRENCY = 4


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def shuffle_rows(frame, seed):
    """Canonical input is genes x samples: independently permute EACH ROW."""
    rng = np.random.default_rng(seed)
    values = frame.to_numpy(copy=True)
    for row in values:
        rng.shuffle(row)
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def command(expression, algorithm, output):
    # Same inference invocation/defaults as hpc/run_algorithm.sbatch, using
    # this checkout explicitly rather than an unrelated installed CLI.
    return [sys.executable, "-m", "corgi.cli", "run", str(expression),
            "-a", algorithm, "--no-fuse", "--allow-slow", "--strict",
            "-o", str(output)]


def prepare(out):
    sys.path.insert(0, str(PACKAGE))
    from corgi.registry import ALGORITHMS
    from corgi.selection import select_for_data

    members = MEMBERS.read_text().splitlines()
    if len(members) != 30 or len(set(members)) != 30:
        raise ValueError("Expected the frozen 30-member filtered multifactorial ensemble")
    kept, excluded = select_for_data(members, time_series=False)
    if excluded or set(kept) != set(members):
        raise ValueError(f"Input compatibility changed: {excluded}")
    x = pd.read_csv(EXPRESSION, index_col=0, float_precision="round_trip")
    if x.shape != (100, 100) or x.index.has_duplicates or x.columns.has_duplicates:
        raise ValueError("Expected 100 genes x 100 samples, with unique identifiers")
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError("Expression contains non-finite values")
    # Refuse reuse; no accidentally cached predictions or mixed protocols.
    out.mkdir(parents=True, exist_ok=False)
    (out / "inputs").mkdir()
    (out / "tasks").mkdir()
    sources = list((PACKAGE / "corgi").rglob("*.py"))
    sources += list((PACKAGE / "corgi").rglob("*.R"))
    sources += [ROOT / "pilot.py", ROOT / "run_array.sbatch"]
    input_hashes = {}
    for i, seed in enumerate(SEEDS):
        shuffled = shuffle_rows(x, seed)
        assert np.array_equal(np.sort(x.to_numpy(), axis=1),
                              np.sort(shuffled.to_numpy(), axis=1))
        path = out / "inputs" / f"shuffle_{i}.csv"
        shuffled.to_csv(path, float_format="%.17g")
        loaded = pd.read_csv(path, index_col=0, float_precision="round_trip")
        assert np.array_equal(loaded.to_numpy(), shuffled.to_numpy())
        input_hashes[str(i)] = sha(path)
    tasks = [dict(id=i * len(members) + j, shuffle=i, algorithm=a)
             for i in range(5) for j, a in enumerate(members)]
    write_json(out / "protocol.json", dict(
        dataset=DATASET, members=members, seeds=SEEDS, tasks=tasks,
        expression_sha256=sha(EXPRESSION), members_sha256=sha(MEMBERS),
        shuffled_sha256=input_hashes,
        source_hashes={str(p.relative_to(PACKAGE)): sha(p) for p in sources},
        registered_defaults={a: {k: v.default for k, v in ALGORITHMS[a].params.items()}
                             for a in members},
        cpus=CPUS, concurrency=CONCURRENCY, timeout_seconds=TIMEOUT,
        python=sys.version, numpy=np.__version__, pandas=pd.__version__,
        platform=platform.platform(), executable=sys.executable,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PACKAGE, text=True).strip(),
        algorithm_policy="Existing wrapper defaults and seeds; no parameter overrides. Only expression rows are shuffled.",
        purpose="Runtime pilot only: no gold, GCN, p-values, ACAT, performance evaluation, or automatic 100-shuffle run."))
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (out / "environment.txt").write_text(freeze.stdout + freeze.stderr)
    print(f"Prepared {len(tasks)} tasks; submit the array next. Output: {out}")


def verify(out):
    p = json.loads((out / "protocol.json").read_text())
    if sha(EXPRESSION) != p["expression_sha256"] or sha(MEMBERS) != p["members_sha256"]:
        raise ValueError("Original expression or member list changed after preparation")
    for name, digest in p["source_hashes"].items():
        if sha(PACKAGE / name) != digest:
            raise ValueError(f"Source changed after preparation: {name}")
    return p


def validate_edges(path, genes):
    edges = pd.read_csv(path, header=None)
    if edges.shape[1] != 3 or edges.empty:
        raise ValueError("Expected a nonempty headerless three-column edge list")
    if not set(edges[0]).union(edges[1]).issubset(set(genes)):
        raise ValueError("Unknown gene identifiers in edge list")
    if edges.iloc[:, :2].duplicated().any():
        raise ValueError("Duplicate edge pairs")
    scores = pd.to_numeric(edges[2], errors="raise").to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite edge scores")
    return dict(edges=len(edges), distinct_scores=len(np.unique(scores)),
                min_score=float(scores.min()), max_score=float(scores.max()),
                sha256=sha(path))


def run(out, task_id):
    p = verify(out)
    if int(os.environ.get("SLURM_CPUS_PER_TASK", p["cpus"])) != p["cpus"]:
        raise ValueError("CPU allocation differs from frozen protocol")
    if not 0 <= task_id < len(p["tasks"]):
        raise ValueError("Task ID out of bounds")
    t = p["tasks"][task_id]
    task = out / "tasks" / f"{task_id:03d}"
    task.mkdir(exist_ok=False)  # also prevents simultaneous duplicate tasks
    expr = out / "inputs" / f"shuffle_{t['shuffle']}.csv"
    if sha(expr) != p["shuffled_sha256"][str(t["shuffle"])]:
        raise ValueError("Shuffled expression changed")
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "LOKY_MAX_CPU_COUNT", "NUMEXPR_NUM_THREADS"):
        env[key] = str(p["cpus"])
    env["PYTHONPATH"] = str(PACKAGE) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = command(expr, t["algorithm"], task / "run")
    record = dict(t, command=cmd, protocol_sha256=sha(out / "protocol.json"),
                  hostname=platform.node(), job_id=os.environ.get("SLURM_JOB_ID"),
                  started_unix=time.time(), status="running", cpus=p["cpus"])
    write_json(task / "record.json", record)
    start = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        with (task / "algorithm.log").open("w") as log:
            proc = subprocess.Popen(cmd, cwd=PACKAGE, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = proc.wait(timeout=p["timeout_seconds"])
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                record["status"] = "timeout"
                rc = 124
        record["returncode"] = rc
        if rc == 0:
            record["output"] = validate_edges(
                task / "run/lists" / f"GRN_{t['algorithm']}.csv",
                pd.read_csv(expr, index_col=0).index)
            record["status"] = "ok"
        elif record["status"] != "timeout":
            record["status"] = "failed"
    except Exception as exc:
        record.update(status="failed", error=repr(exc))
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    record.update(wall_seconds=time.monotonic() - start, ended_unix=time.time(),
                  cpu_seconds=(after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime),
                  peak_child_rss_mb=after.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024))
    write_json(task / "record.json", record)
    print(json.dumps(record))
    return 0 if record["status"] == "ok" else 1


def summarize(records, members):
    rows = []
    for a in members:
        group = [r for r in records if r["algorithm"] == a]
        ok = [r for r in group if r["status"] == "ok"]
        complete = len(ok) == 5
        mean = float(np.mean([r["wall_seconds"] for r in ok])) if ok else None
        rows.append(dict(algorithm=a, ok=len(ok), failed=sum(r["status"] == "failed" for r in group),
                         timeout=sum(r["status"] == "timeout" for r in group),
                         missing_or_unfinished=5-sum(r["status"] in ("ok", "failed", "timeout") for r in group),
                         mean_success_seconds=mean,
                         max_success_seconds=max((r["wall_seconds"] for r in ok), default=None),
                         projected_100_task_hours=100 * mean / 3600 if complete else None))
    return rows


def report(out):
    p = verify(out)
    records = []
    for t in p["tasks"]:
        path = out / "tasks" / f"{t['id']:03d}" / "record.json"
        if path.exists():
            r = json.loads(path.read_text())
            if r["protocol_sha256"] != sha(out / "protocol.json"):
                raise ValueError("Task protocol mismatch")
            records.append(r)
    rows = summarize(records, p["members"])
    pd.DataFrame(rows).to_csv(out / "runtime_by_algorithm.csv", index=False)
    pd.DataFrame(records).drop(columns=["command", "output"], errors="ignore").to_csv(out / "runtime_tasks.csv", index=False)
    complete = all(r["ok"] == 5 for r in rows)
    measured_hours = sum(r.get("wall_seconds", 0) for r in records) / 3600
    summary = dict(complete=complete, expected_tasks=150, successful_tasks=sum(r["ok"] for r in rows),
                   recorded_task_hours=measured_hours,
                   recorded_allocated_cpu_hours=measured_hours * p["cpus"],
                   projected_100_task_hours=sum(r["projected_100_task_hours"] for r in rows) if complete else None)
    if complete:
        total = summary["projected_100_task_hours"]
        summary.update(projected_100_allocated_cpu_hours=total*p["cpus"],
                       ideal_100_wall_hours_at_four_concurrent=total/p["concurrency"])
    write_json(out / "summary.json", summary)
    lines = ["# Five-shuffle runtime pilot", "", f"Successful tasks: {summary['successful_tasks']}/150.",
             "", "| Algorithm | OK / 5 | Failed | Timeout | Missing/unfinished | Mean successful seconds | 100-shuffle task-hours |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        fmt = lambda x: "—" if x is None else f"{x:.3f}"
        lines.append(f"| {r['algorithm']} | {r['ok']} | {r['failed']} | {r['timeout']} | {r['missing_or_unfinished']} | {fmt(r['mean_success_seconds'])} | {fmt(r['projected_100_task_hours'])} |")
    lines += ["", "```json", json.dumps(summary, indent=2), "```", "",
              "Projections assume comparable runtime and fixed resources; four-way wall time is an ideal lower bound, excluding queue delay and stragglers.",
              "Incomplete methods receive no full-cost estimate; timeouts are censored, not successful fast runs.",
              "Recorded allocated CPU-hours exclude scheduler/setup overhead and tasks killed before writing final records; use sacct for actual allocations.",
              "Child RSS is a process high-water measurement, not summed job memory; use sacct MaxRSS as an additional check.",
              "No gold, GCN, calibration, or accuracy comparison was run. Five shuffles cannot support significance claims.",
              "STOP: review cost and failures before authorizing any 100-shuffle experiment."]
    (out / "RUNTIME_REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Read {out / 'RUNTIME_REPORT.md'}")
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "run", "report"])
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--task-id", type=int)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.stage == "prepare":
        prepare(out)
        return 0
    if args.stage == "run":
        if args.task_id is None:
            parser.error("run requires --task-id")
        return run(out, args.task_id)
    return report(out)


if __name__ == "__main__":
    sys.exit(main())
