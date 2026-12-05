"""Data compatibility, cached fusion and ordered LEAP input regressions."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from corgi.registry import ALGORITHMS, DataRequirement
from corgi.selection import LEAP_CACHE_VERSION, select_for_data, validate_input_paths

ROOT = Path(__file__).parents[1]


def test_profiles_keep_general_methods_and_gate_special_inputs():
    methods = ['PEARSON', 'GENIE3_RF', 'LEAP', 'DYNGENIE3', 'KO_ZSCORE']
    keep, dropped = select_for_data(methods)
    assert keep == ['PEARSON', 'GENIE3_RF']
    assert set(dropped) == {'LEAP', 'DYNGENIE3', 'KO_ZSCORE'}
    keep, dropped = select_for_data(methods, time_series=True)
    assert keep == methods[:-1] and set(dropped) == {'KO_ZSCORE'}
    assert select_for_data(methods, time_series=True, knockouts=True) == (methods, {})
    assert ALGORITHMS['LEAP'].requires is DataRequirement.TIME_SERIES


def test_explicit_incompatible_method_fails_instead_of_disappearing():
    with pytest.raises(ValueError, match='LEAP.*requires ordered'):
        select_for_data(['PEARSON', 'LEAP'], explicit=['LEAP'])
    with pytest.raises(ValueError, match='Unknown method'):
        select_for_data(['TYPO'])


def test_nonexistent_temporal_input_cannot_enable_temporal_methods(tmp_path):
    with pytest.raises(ValueError, match='input file does not exist'):
        validate_input_paths(time_series=tmp_path / 'missing.csv')


def test_legacy_leap_cache_is_not_relabelled_as_ordered(tmp_path):
    (tmp_path / 'GRN_LEAP.csv').write_text('a,b,1\n')
    keep, dropped = select_for_data(['LEAP', 'PEARSON'], time_series=True, cache_dir=tmp_path)
    assert keep == ['PEARSON'] and 'legacy' in dropped['LEAP']
    (tmp_path / 'GRN_LEAP.input_contract.txt').write_text(LEAP_CACHE_VERSION + '\n')
    assert select_for_data(['LEAP'], time_series=True, cache_dir=tmp_path) == (['LEAP'], {})
    assert select_for_data(['LEAP'], cache_dir=tmp_path)[0] == []


def cache_fixture(tmp_path):
    genes = ['g0', 'g1', 'g2', 'g3', 'g4']
    expr = pd.DataFrame(np.random.default_rng(2).normal(size=(5, 8)), index=genes)
    path = tmp_path / 'expression.csv'; expr.to_csv(path)
    lists = tmp_path / 'lists'; lists.mkdir()
    for name in ['PEARSON', 'LEAP', 'DYNGENIE3']:
        (lists / f'GRN_{name}.csv').write_text('g0,g1,0.9\ng1,g2,0.7\ng3,g4,0.2\n')
    return path, expr


def test_cli_cached_selection_filters_before_fusion(tmp_path, monkeypatch):
    from corgi import cli
    path, _ = cache_fixture(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['corgi', 'run', str(path), '-a', 'cached',
                                    '--use-cached', '--no-fuse', '-o', str(tmp_path)])
    cli.main()
    manifest = json.loads((tmp_path / 'algorithm_selection.json').read_text())
    assert manifest['fusion_members'] == ['PEARSON']
    assert set(manifest['excluded']) == {'LEAP', 'DYNGENIE3'}


def test_cli_explicit_incompatible_cached_method_fails(tmp_path, monkeypatch):
    from corgi import cli
    path, _ = cache_fixture(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['corgi', 'run', str(path), '-a', 'LEAP',
                                    '--use-cached', '--dry-run', '-o', str(tmp_path)])
    with pytest.raises(SystemExit, match='Incompatible explicitly requested'):
        cli.main()


def test_api_cached_selection_matches_cli(tmp_path, monkeypatch):
    from corgi import api, pipeline
    _, expr = cache_fixture(tmp_path)

    class DummyModel:
        def __init__(self, methods, **kw): self.methods = methods
        def load(self, *a, **kw): self.matrices = dict.fromkeys(self.methods)
        def fit_predict(self): pass
        def save_edges(self, **kw): pass
        def edges(self, *a): return pd.DataFrame()

    monkeypatch.setattr(pipeline, 'Corgi', DummyModel)
    api.infer_grn(expr, methods='cached', output_dir=tmp_path, use_cached=True, verbose=False)
    manifest = json.loads((tmp_path / 'algorithm_selection.json').read_text())
    assert manifest['fusion_members'] == ['PEARSON']
    with pytest.raises(ValueError, match='Incompatible explicitly requested'):
        api.infer_grn(expr, methods=['LEAP'], output_dir=tmp_path, use_cached=True)


def test_hpc_raw_acat_excludes_incompatible_cache(tmp_path):
    spec = importlib.util.spec_from_file_location('cv_selection', ROOT / 'hpc/combine_variants.py')
    cv = importlib.util.module_from_spec(spec); spec.loader.exec_module(cv)
    b, r = tmp_path / 'bench/d', tmp_path / 'results/d'
    b.mkdir(parents=True); r.mkdir(parents=True)
    path, expr = cache_fixture(r)
    shutil.copyfile(path, b / 'expression.csv')
    (b / 'meta.json').write_text('{"time_series": false}')
    records = cv.run(b.parent, r.parent, 'd', ['acat'], ['none'], output_subdir='filtered')
    assert records[0]['raw_members'] == ['PEARSON']
    assert set(records[0]['data_excluded']) == {'LEAP', 'DYNGENIE3'}
    assert not (r / 'fused').exists()
    from corgi.steps import combine
    expected = combine({'PEARSON': r / 'lists/GRN_PEARSON.csv'}, genes=list(expr.index), gcn=False,
                       reconstructions={})
    actual = pd.read_csv(r / 'filtered/acat_gcn-none.csv')
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_hpc_job_list_records_temporal_selection(tmp_path):
    bench = tmp_path / 'bench'
    for ds, temporal in [('steady', False), ('temporal', True)]:
        b = bench / ds; b.mkdir(parents=True)
        (b / 'expression.csv').write_text('gene,s1,s2\ng0,1,2\n')
        (b / 'meta.json').write_text(json.dumps({'time_series': temporal}))
        if temporal: (b / 'timeseries.csv').write_text('time,g0\n0,1\n1,2\n')
    out = tmp_path / 'jobs'
    subprocess.run([sys.executable, str(ROOT / 'hpc/make_jobs.py'), '--bench', str(bench),
                    '--out', str(out), '-a', 'PEARSON,LEAP'], check=True,
                   env={**os.environ, 'PYTHONPATH': str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')})
    steady = json.loads((out / 'selection/steady.json').read_text())
    temporal = json.loads((out / 'selection/temporal.json').read_text())
    assert steady['selected'] == ['PEARSON'] and 'LEAP' in steady['excluded']
    assert set(temporal['selected']) == {'PEARSON', 'LEAP'}
    assert 'temporal\tLEAP\t1' in (out / 'fast.tsv').read_text()


def test_leap_input_respects_resets_and_gene_order(tmp_path):
    exe = shutil.which('Rscript')
    if not exe: pytest.skip('Rscript not installed')
    ts = tmp_path / 'series.csv'
    pd.DataFrame({'time': [0, 1, 2, 3]*2, 'g2': range(8), 'g1': range(20, 28)}).to_csv(ts, index=False)
    helper = ROOT / 'corgi/inference/scripts/r/_leap_input.R'
    code = '''a <- commandArgs(TRUE); source(a[1]); x <- ReadLeapTrajectories(a[2], c("g1", "g2"));
stopifnot(length(x) == 2, identical(dim(x[[1]]), c(2L,4L)), x[[1]][1,1] == 20,
x[[2]][1,1] == 24);
bad <- read.csv(a[2]); bad$time[4] <- NA; write.csv(bad, a[2], row.names=FALSE);
stopifnot(inherits(try(ReadLeapTrajectories(a[2], c("g1", "g2")), silent=TRUE), "try-error"))'''
    subprocess.run([exe, '--vanilla', '-e', code, str(helper), str(ts)], check=True, capture_output=True, text=True)


def test_leap_wrapper_uses_series_not_expression_column_order(tmp_path):
    exe = shutil.which('Rscript')
    if not exe: pytest.skip('Rscript not installed')
    probe = subprocess.run([exe, '--vanilla', '-e',
        'quit(status=if(requireNamespace("LEAP",quietly=TRUE)&&requireNamespace("jsonlite",quietly=TRUE))0 else 1)'],
        capture_output=True)
    if probe.returncode: pytest.skip('LEAP/jsonlite not installed')
    rng = np.random.default_rng(42)
    genes = ['g0', 'g1', 'g2', 'g3', 'g4']
    ex = pd.DataFrame(rng.normal(size=(5, 24)), index=genes)
    temporal = ex.T.copy(); temporal.insert(0, 'time', list(range(12))*2)
    ts = tmp_path / 'ts.csv'; temporal.to_csv(ts, index=False)
    script = ROOT / 'corgi/inference/scripts/r/LEAP.R'
    for index, frame in enumerate([ex, ex.iloc[:, ::-1]]):
        expr = tmp_path / f'ex{index}.csv'; frame.to_csv(expr)
        output = tmp_path / str(index)
        result = subprocess.run([exe, '--vanilla', str(script), str(expr), str(output), '{}', str(ts)],
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert (output / 'GRN_LEAP.input_contract.txt').read_text().strip() == LEAP_CACHE_VERSION
    assert (tmp_path / '0/GRN_LEAP.csv').read_bytes() == (tmp_path / '1/GRN_LEAP.csv').read_bytes()
    assert (tmp_path / '0/GRN_LEAP.csv').stat().st_size > 0
