"""Render the frozen evaluation into full inline GitHub tables; no model changes."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]
START='<!-- filtered-acat-results:start -->'
END='<!-- filtered-acat-results:end -->'


def read(name):
    with (ROOT/name).open() as f:return list(csv.DictReader(f))


def label(d):
    for prefix,title in [('dream4_mf100_','DREAM4 multifactorial 100'),('dream4_ts10_','DREAM4 time series 10')]:
        if d.startswith(prefix):return title+' — '+d.removeprefix(prefix)
    return {'dream5_net1_insilico':'DREAM5 simulated','dream5_net3_ecoli':'DREAM5 E. coli','dream5_net4_yeast':'DREAM5 yeast'}[d]


def number(v):return f'{float(v):g}'


def replace_block(path, block, anchor):
    text=path.read_text()
    if START in text:
        begin=text.index(START);end=text.index(END,begin)+len(END)
        text=text[:begin]+block+text[end:]
    else:
        point=text.index(anchor)
        text=text[:point]+block+'\n\n'+text[point:]
    path.write_text(text)


def main():
    evaluation=json.loads((ROOT/'evaluation.json').read_text())
    for name,digest in evaluation['result_hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    comparison=read('comparison.csv');primary=read('primary_rank_sums.csv');fixed=read('fixed_reference_rank_sums.csv')
    assert len(comparison)==13 and len(primary)==28
    lines=['## Filtered raw ACAT — all 13 datasets','',
           'Raw ACAT was recomputed using the fixed data-type filter on the original frozen algorithm '
           'predictions. No algorithms or GCNs were retrained, and no gold standards were used to select '
           'members or tune ACAT. All 13 new predictions were frozen before a separate scoring stage.', '',
           'LEAP was excluded from steady-state datasets because it requires ordered data, and from '
           'time-series datasets because the frozen legacy LEAP outputs predate the corrected trajectory '
           'input contract. All other original matched members were retained.', '',
           f"AUPR increased on **{evaluation['improved']}/13** datasets, decreased on **{evaluation['decreased']}/13**, "
           f"and was unchanged on **{evaluation['unchanged']}/13**. These are previously examined development benchmarks.", '',
           '| Dataset | Members: old → filtered | Original AUPR | Filtered AUPR | Change | Best eligible individual (AUPR) | Filtered rank |',
           '|---|---:|---:|---:|---:|---|---:|']
    for r in comparison:
        lines.append(f"| {label(r['dataset'])} | {r['old_members']} → {r['filtered_members']} | {float(r['old_aupr']):.4f} | "
                     f"{float(r['filtered_aupr']):.4f} | {float(r['delta']):+.6f} | {r['best_individual']}: "
                     f"{float(r['best_individual_aupr']):.4f} | {number(r['filtered_eligible_rank'])}/{r['eligible_rank_denominator']} |")
    lines += ['', 'AUPR is average precision. The filtered rank compares filtered ACAT against the retained '
              'individual methods on that dataset, with no other ensembles in that per-dataset rank. '
              'DREAM4 uses the original undirected pairs; DREAM5 preserves TF→target direction and scores only '
              'explicitly labelled pairs. The original baseline predictions reproduced bit-for-bit, and every '
              'unchanged individual/ensemble AUPR and AUROC matched the published scores.', '',
              '### Rank sums with the original comparison set held fixed', '',
              'These sums use exactly the original 26 individual references plus the historical GCN + ACAT '
              'and **one ACAT version at a time** (28 competitors per dataset). This preserves direct '
              'comparability with the previously published raw-ACAT rank sum of 54. Legacy LEAP remains '
              'a reference here only; it is not an input to filtered ACAT.', '',
              '| ACAT version | Datasets | Competitors per dataset | Rank sum |', '|---|---:|---:|---:|']
    for r in fixed: lines.append(f"| {r['method']} | {r['datasets']} | {r['competitors']} | {number(r['rank_sum'])} |")
    lines += ['', '### Rank sums against the eligible individual algorithms', '',
              'This leaderboard includes the **25 individual algorithms with eligible frozen results on all '
              '13 datasets**, filtered raw ACAT, original raw ACAT and historical GCN + ACAT: 28 entries. '
              'All entries compete together on each dataset. It is a different comparison set from the '
              'fixed-reference table above, so its sums should not be compared directly with the old sum of 54.', '',
              '**Lower summed rank is better.** Each dataset contributes once; exact AUPR ties share their '
              'occupied ranks and tied sums share an integer position. There is no mean-rank column. '
              'The two historical ensembles retain their original inputs and serve only as references.', '',
              '| Position | Method | Datasets | Rank sum |','|---:|---|---:|---:|']
    for r in primary:lines.append(f"| {r['position']} | {r['method']} | {r['datasets']} | {number(r['rank_sum'])} |")
    lines += ['', '[Protocol, member lists, hashes, full scores and per-dataset ranks](EXPERIMENT/README.md). '
              'No GCN results or earlier benchmark scores were overwritten.', '',
              'The sections below retain the historical, unfiltered benchmark results for reference.', '']
    body='\n'.join(lines)
    dedicated='# Filtered raw ACAT results\n\n'+body.replace('EXPERIMENT','../experiments/filtered_acat_2026-12').replace(
        'The sections below retain the historical, unfiltered benchmark results for reference.',
        '[Historical benchmark tables](BENCHMARK_RESULTS_2026-12.md) are retained separately.')
    (PACKAGE/'docs/FILTERED_ACAT_RESULTS_2026-12.md').write_text(dedicated)
    targets=[(PACKAGE.parent/'README.md','CORGI/experiments/filtered_acat_2026-12','## Benchmark results'),
             (PACKAGE/'README.md','experiments/filtered_acat_2026-12','## Benchmark results'),
             (PACKAGE/'docs/BENCHMARK_RESULTS_2026-12.md','../experiments/filtered_acat_2026-12','Updated December')]
    for path,prefix,anchor in targets:
        block=START+'\n'+body.replace('EXPERIMENT',prefix)+'\n'+END
        replace_block(path,block,anchor)
        text=path.read_text()
        text=text.replace(
            'including cached inputs. The saved benchmark tables below predate that update\nand have not been recomputed.',
            'including cached inputs. Updated filtered raw-ACAT results appear first;\nthe original benchmark tables are retained separately below.')
        text=text.replace(
            'The benchmark tables above are saved results from before this correction;\nthey have not been recomputed or relabelled as filtered results.',
            'The filtered raw-ACAT tables above apply this correction; the original\nGCN and unfiltered reference tables remain unchanged.')
        path.write_text(text)
    (ROOT/'TABLES.md').write_text(body.replace('EXPERIMENT','.').replace(
        'The sections below retain the historical, unfiltered benchmark results for reference.',
        '[Historical benchmark tables](../../docs/BENCHMARK_RESULTS_2026-12.md) are retained separately.'))
    print('Rendered full 13-dataset AUPR and rank-sum tables inline in both READMEs and benchmark documentation.')


if __name__=='__main__':main()
