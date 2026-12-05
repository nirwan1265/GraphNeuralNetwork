import numpy as np
import pandas as pd
import pytest
from experiment import with_extra,from_cauchy,frozen_baseline
from corgi.fusion.combine import acat,_cauchy,_rank_pvalues
from score import labelled_view


def test_cached_raw_fusion_matches_full_acat_with_tied_binary_member():
    members=[np.array([1.,3.,3.,0.]),np.array([4.,0.,1.,2.])]
    total=sum(_cauchy(_rank_pvalues(v)) for v in members)
    for extra in [np.array([0.,1.,1.,0.]),np.zeros(4),np.array([.2,.7,.5,.1])]:
        np.testing.assert_allclose(with_extra(total,2,extra),acat(members+[extra]),rtol=1e-13,atol=1e-13)


def test_only_explicit_ordered_candidate_labels_are_scored():
    labels=pd.DataFrame([('A','B',1),('B','A',0),('A','A',1),('A','C',2)],columns=['source','target','label'])
    take,y=labelled_view(['A','B','C'],np.array([0,0]),np.array([1,2]),labels)
    np.testing.assert_array_equal(take,[0]);np.testing.assert_array_equal(y,[1])


def test_duplicate_labelled_pair_is_rejected():
    labels=pd.DataFrame([('A','B',1),('A','B',0)],columns=['source','target','label'])
    with pytest.raises(ValueError,match='Duplicate'):
        labelled_view(['A','B'],np.array([0]),np.array([1]),labels)


def test_frozen_baseline_preserves_original_and_rejects_material_difference(tmp_path):
    total=np.array([.1,1.,-2.,8.])
    original=from_cauchy(total/2)
    original[0]=np.nextafter(original[0],np.inf)
    path=tmp_path/'baseline.npy';np.save(path,original)
    actual,audit=frozen_baseline(total,2,path)
    np.testing.assert_array_equal(actual,original)
    assert audit['max_absolute_difference']>0
    original[0]+=.001;np.save(path,original)
    with pytest.raises(AssertionError):frozen_baseline(total,2,path)
