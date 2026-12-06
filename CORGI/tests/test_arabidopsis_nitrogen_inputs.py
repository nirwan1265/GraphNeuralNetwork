"""Scientific input checks, independent of inference and regulatory labels."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

path = Path(__file__).resolve().parents[1]/'experiments/arabidopsis_nitrogen_2018/pipeline.py'
spec = importlib.util.spec_from_file_location('arabidopsis_pipeline', path)
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def fixture_counts(tissue):
    columns = [f'T0-{r}' for r in (1,2,3)] + [f'{c}{t}-{r}' for c in ('C','N') for t in pipeline.TIMES[1:] for r in (1,2,3)]
    rng = np.random.default_rng(42)
    counts = pd.DataFrame(rng.integers(1,100,size=(5,len(columns))),index=[f'AT1G{i:05d}' for i in range(5)],columns=columns)
    if tissue == 'shoots':
        counts['C90-2'] = np.nan
    return counts, pd.DataFrame({'gene_id':counts.index[:3]})


def test_size_factors_remove_known_library_scaling():
    counts = pd.DataFrame(np.array([1,2,4,8])[:,None]*np.array([1,2,4])[None,:])
    normalized, factors, reference = pipeline.normalize_counts(counts)
    np.testing.assert_allclose(factors,[.5,1,2])
    np.testing.assert_allclose(normalized.to_numpy(),np.repeat(np.array([2,4,8,16])[:,None],3,axis=1))
    assert reference == 4


@pytest.mark.parametrize('tissue,n_samples',[('roots',57),('shoots',56)])
def test_tissue_means_keep_actual_time_and_condition_boundaries(tissue,n_samples):
    counts,degs=fixture_counts(tissue)
    expr,ts,obs,temporal,audit,summary=pipeline.make_inputs(counts,degs,tissue)
    assert expr.shape == (3,n_samples)
    assert ts.time.tolist()==pipeline.TIMES*2
    assert temporal.condition.tolist()==['control']*10+['nitrogen']*10
    np.testing.assert_allclose(ts.iloc[0,1:].astype(float),ts.iloc[10,1:].astype(float))
    clean=counts.drop(columns=['C90-2']) if tissue=='shoots' else counts
    norm,factors,_=pipeline.normalize_counts(clean)
    np.testing.assert_allclose(obs.size_factor,obs['sample'].map(factors))
    samples=['N5-1','N5-2','N5-3']
    expected=np.log2(norm.loc[degs.gene_id,samples].mean(axis=1)+1)
    np.testing.assert_allclose(ts.iloc[11,1:].astype(float),expected)
    if tissue=='shoots':
        assert temporal[(temporal.condition=='control')&(temporal.time_minutes==90)].n_replicates.item()==2
        assert summary['excluded_samples']==['C90-2']


def test_partial_missing_sample_is_not_imputed():
    counts,degs=fixture_counts('roots'); counts.iloc[0,0]=np.nan
    with pytest.raises(ValueError,match='finite'):
        pipeline.make_inputs(counts,degs,'roots')


def test_missing_deg_is_not_silently_dropped():
    counts,degs=fixture_counts('roots');degs.loc[0,'gene_id']='AT9G99999'
    with pytest.raises(ValueError,match='DEGs missing'):
        pipeline.make_inputs(counts,degs,'roots')


def test_perturbation_target_sheets_cannot_be_read():
    with pytest.raises(ValueError,match='Only expression-derived'):
        pipeline.read_degs(Path('does-not-exist.xlsx'),'Table S3')


def test_zero_count_deg_is_excluded_and_recorded():
    counts,degs=fixture_counts('roots');counts.loc[degs.gene_id.iloc[0]]=0
    expr,ts,obs,temporal,audit,summary=pipeline.make_inputs(counts,degs,'roots')
    assert len(expr)==2 and ts.shape[1]==3
    assert summary['excluded_constant_degs']==[degs.gene_id.iloc[0]]
    assert summary['source_degs']==3
