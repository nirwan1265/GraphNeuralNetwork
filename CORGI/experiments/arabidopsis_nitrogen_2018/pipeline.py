"""Frozen, expression-only Arabidopsis nitrogen inference; one job per tissue/method.

Reuse the validated COVID execution/fusion harness, not its cohort or preprocessing.
Only Table S1/S2 gene lists are read from the supplement. No regulatory labels.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
DATA = PACKAGE.parent / 'data/Corruzi_2018_raw_counts_DEG'
SHARED = PACKAGE / 'experiments/covid_positive_longitudinal_2026-12/pipeline.py'
spec = importlib.util.spec_from_file_location('execution_harness', SHARED)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
# The harness spawns this entry point for workers; its package path is unchanged.
base.HERE = HERE
TISSUES = {'roots': ('RootRawCounts.txt', 'Table S2', 2681),
           'shoots': ('ShootRawCounts.txt', 'Table S1', 2173)}
TIMES = [0, 5, 10, 15, 20, 30, 45, 60, 90, 120]


def read_degs(workbook, sheet_name):
    """Read only the two expression-derived DEG sheets, never network/target sheets."""
    import openpyxl
    if sheet_name not in ('Table S1', 'Table S2'):
        raise ValueError('Only expression-derived DEG sheets are allowed')
    with workbook.open('rb') as handle:
        book = openpyxl.load_workbook(handle, read_only=True, data_only=True)
        sheet = book[sheet_name]
        rows = list(sheet.values)
        book.close()
    if rows[1][0] not in ('AtID', 'Gene'):
        raise ValueError('Unexpected DEG sheet header')
    data = []
    for row in rows[2:]:
        if not any(v is not None for v in row):
            continue
        if not isinstance(row[0], str) or not re.fullmatch(r'AT[1-5CM]G\d{5}', row[0]):
            raise ValueError(f'Unexpected DEG identifier: {row[0]!r}')
        data.append(dict(gene_id=row[0], source_symbol=row[1], description=row[2],
                         study_fdr=row[3], first_response_bin=row[4]))
    result = pd.DataFrame(data)
    if result.empty or result.gene_id.duplicated().any():
        raise ValueError('Empty or duplicate DEG list')
    return result


def normalize_counts(counts):
    """Median of log ratios over genes positive in every sample, then log2(x+1).

    Size factors are exp(median(log(count)-mean(log(count)))); estimated on the
    full expressed matrix before DEG selection. No differential testing here.
    """
    x = counts.to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x < 0).any() or (x % 1 != 0).any():
        raise ValueError('Counts must be finite nonnegative integers')
    if (x.sum(axis=0) <= 0).any():
        raise ValueError('Empty library')
    eligible = (x > 0).all(axis=1)
    if not eligible.any():
        raise ValueError('No genes positive in every sample for median-ratio normalization')
    logs = np.log(x[eligible])
    factors = np.exp(np.median(logs - logs.mean(axis=1, keepdims=True), axis=0))
    if not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError('Invalid size factors')
    normalized = pd.DataFrame(x / factors, index=counts.index, columns=counts.columns)
    return normalized, pd.Series(factors, index=counts.columns, name='size_factor'), int(eligible.sum())


def make_inputs(counts, degs, tissue):
    if tissue not in TISSUES or counts.index.has_duplicates or counts.columns.has_duplicates:
        raise ValueError('Invalid tissue or duplicate expression identifiers')
    expected = [f'T0-{r}' for r in (1, 2, 3)]
    expected += [f'{c}{t}-{r}' for c in ('C', 'N') for t in TIMES[1:] for r in (1, 2, 3)]
    if set(counts.columns) != set(expected):
        raise ValueError('Unexpected sample set; review metadata before inference')
    counts = counts.loc[:, expected].copy()
    missing_columns = counts.columns[counts.isna().all()].tolist()
    permitted = ['C90-2'] if tissue == 'shoots' else []
    if missing_columns != permitted:
        raise ValueError(f'Entirely missing samples changed: {missing_columns}')
    samples = []
    for name in expected:
        m = re.fullmatch(r'(T|C|N)(\d+)-(\d)', name)
        samples.append(dict(sample=name, condition={'T':'baseline','C':'control','N':'nitrogen'}[m[1]],
                            time_minutes=int(m[2]), replicate=int(m[3]),
                            included=name not in missing_columns,
                            exclusion_reason='all counts missing in supplied file' if name in missing_columns else ''))
    audit = pd.DataFrame(samples)
    clean = counts.drop(columns=missing_columns)
    normalized, factors, reference_genes = normalize_counts(clean)
    missing_genes = set(degs.gene_id) - set(counts.index)
    if missing_genes:
        raise ValueError(f'DEGs missing from counts: {sorted(missing_genes)}')
    norm_deg = normalized.loc[degs.gene_id].copy()
    expr = np.log2(norm_deg + 1)
    expr.index.name = 'gene_id'
    excluded_genes = expr.index[expr.std(axis=1) == 0].tolist()
    expr = expr.drop(index=excluded_genes)
    norm_deg = norm_deg.loc[expr.index]
    if len(expr) < 2:
        raise ValueError('Fewer than two variable DEGs remain')
    obs = audit[audit.included].copy()
    obs['size_factor'] = obs['sample'].map(factors)
    obs['library_counts'] = obs['sample'].map(clean.sum())
    # Destructive sampling: replicate suffixes do NOT define longitudinal plants.
    # Average normalized counts by condition/time, then log transform. The common
    # baseline is reused in each of the two series, not duplicated in pooled data.
    values, temporal = [], []
    for condition in ('control', 'nitrogen'):
        for minute in TIMES:
            wanted = 'baseline' if minute == 0 else condition
            group = obs[(obs.condition == wanted) & (obs.time_minutes == minute)]
            if group.empty:
                raise ValueError('Missing entire condition/time point')
            values.append(np.log2(norm_deg[group['sample']].mean(axis=1).to_numpy() + 1))
            temporal.append(dict(condition=condition, time_minutes=minute,
                                 samples=';'.join(group['sample']), n_replicates=len(group)))
    ts = pd.DataFrame(values, columns=expr.index)
    ts.insert(0, 'time', [r['time_minutes'] for r in temporal])
    from corgi.inference.scripts.python.DYNGENIE3 import split_experiments
    chunks = split_experiments(ts, 'time')
    if [len(ts.iloc[s]) for s in chunks] != [10, 10]:
        raise ValueError('Temporal serialization crosses condition boundaries')
    summary = dict(tissue=tissue, input_genes=len(counts), source_degs=len(degs), genes=len(expr),
                   excluded_constant_degs=excluded_genes,
                   input_samples=len(counts.columns), observations=len(obs),
                   excluded_samples=missing_columns, normalization_reference_genes=reference_genes,
                   temporal_series=2, temporal_observations=20,
                   times_minutes=TIMES, shared_baseline=True)
    return expr, ts, obs, pd.DataFrame(temporal), audit, summary


def selection():
    selected, excluded = base.selection()
    from corgi.registry import ALGORITHMS
    for name in excluded:
        if ALGORITHMS[name].slow:
            excluded[name] = 'Registry slow flag: excluded from the fast first run'
        elif name in ('LEAP','NETWORKBMA','GRENITS','SCANBMA','TDARACNE'):
            excluded[name] = 'Current wrapper does not model these unequal sampling intervals in minutes; no interpolation or fictitious equal spacing'
    return selected, excluded


def prepare(out, tissue):
    provenance = json.loads((HERE / 'input_provenance.json').read_text())
    for filename, digest in provenance['files'].items():
        if base.sha(DATA / filename) != digest:
            raise ValueError(f'Source file changed: {filename}')
    filename, sheet, expected_genes = TISSUES[tissue]
    degs = read_degs(DATA / 'pnas.1721487115.sd01.xlsx', sheet)
    if len(degs) != expected_genes:
        raise ValueError('Source DEG count changed')
    counts = pd.read_csv(DATA / filename, sep='\t', index_col=0)
    expr, ts, obs, temporal, audit, summary = make_inputs(counts, degs, tissue)
    methods, excluded = selection()
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / 'inputs'; inputs.mkdir()
    gene_audit = degs.copy()
    gene_audit['included'] = gene_audit.gene_id.isin(expr.index)
    gene_audit['exclusion_reason'] = np.where(gene_audit.included, '', 'constant expression after normalization (zero counts for all excluded genes in supplied data)')
    degs = gene_audit.loc[gene_audit.included, degs.columns].copy()
    for name, frame, index in [('expression.csv', expr, True), ('timeseries.csv', ts, False),
                               ('observations.csv', obs, False), ('temporal_observations.csv', temporal, False),
                               ('sample_selection.csv', audit, False), ('genes.csv', degs, False), ('gene_selection.csv', gene_audit, False)]:
        frame.to_csv(inputs / name, index=index, float_format='%.17g')
    sources = list((PACKAGE / 'corgi').rglob('*.py')) + list((PACKAGE / 'corgi').rglob('*.R'))
    sources += [SHARED, HERE/'pipeline.py', HERE/'input_provenance.json']
    protocol = dict(tissue=tissue, members=base.MEMBERS, methods=methods, excluded=excluded,
        summary=summary, cpus=base.CPUS, seed=base.SEED, timeout_seconds=base.TIMEOUT,
        inputs={p.name:base.sha(p) for p in inputs.iterdir()},
        source_hashes={str(p.relative_to(PACKAGE)):base.sha(p) for p in sources},
        input_provenance=provenance, python=sys.version,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PACKAGE,text=True).strip(),
        gene_selection=f'Genes in supplied {sheet}, excluding constant expression; no edge labels; includes both response directions',
        normalization='Full-matrix median-of-log-ratios size factors before DEG selection; log2(normalized counts+1)',
        candidates='All ordered non-self DEG pairs; no TF restriction or known-edge priors',
        fusion='Equal-weight raw rank ACAT; uncalibrated ranking, not significance',
        temporal_expression='Mean normalized counts by condition/time then log2(x+1); two series, actual minutes, shared baseline; transformed-expression dynamics',
        no_gold=True)
    base.write_json(out/'protocol.json', protocol)
    base.write_json(out/'cohort_summary.json', summary)
    (out/'members.txt').write_text('\n'.join(base.MEMBERS)+'\n')
    freeze = subprocess.run([sys.executable,'-m','pip','freeze'], capture_output=True,text=True)
    (out/'python_environment.txt').write_text(freeze.stdout+freeze.stderr)
    print(json.dumps(summary,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare','status','ready','run','worker','combine'])
    parser.add_argument('--out', type=Path, help='One tissue artifact directory; defaults to both tissues for prepare/status')
    parser.add_argument('--tissue', choices=list(TISSUES))
    parser.add_argument('--algorithm', choices=base.MEMBERS)
    args = parser.parse_args()
    if args.command in ('prepare','status','ready'):
        tissues = [args.tissue] if args.tissue else list(TISSUES)
        if args.out and not args.tissue:
            parser.error('--out requires --tissue for prepare/status')
        for tissue in tissues:
            out = args.out.resolve() if args.out else HERE/'artifacts'/tissue
            if args.command == 'prepare':
                prepare(out, tissue)
            elif args.command == 'status':
                print(f'\n{tissue}:'); base.status(out)
            else:
                unfinished = [r['algorithm'] for r in base.records(out, base.verify(out)) if r['status'] != 'ok']
                if unfinished:
                    raise ValueError(f'{tissue}: unfinished/failed algorithms: {unfinished}')
                if (out/'combined').exists():
                    raise ValueError(f'{tissue}: combined output already exists')
                print(f'{tissue}: all {len(base.MEMBERS)} algorithms completed; ready for ACAT')
        return 0
    out = args.out.resolve() if args.out else HERE/'artifacts'/str(args.tissue)
    if not args.out and not args.tissue:
        parser.error('--out or --tissue is required')
    if args.command in ('run','worker'):
        if not args.algorithm:
            parser.error('--algorithm is required')
        return getattr(base,args.command)(out,args.algorithm)
    base.combine(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
