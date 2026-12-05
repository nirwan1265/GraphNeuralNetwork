import numpy as np
import pandas as pd
import pytest
from diagnostics import path_features,within_support_groups,labelled_view,order


def test_directed_paths_exclude_candidate_and_keep_disconnected_distinct():
    src,dst=np.nonzero(~np.eye(7,dtype=bool))
    pairs=list(zip(src,dst));edges=[(0,1),(1,2),(2,3),(3,4),(4,5),(0,2)]
    ids=np.array([pairs.index(e) for e in edges])
    d,inside,weak,parent=path_features(7,src,dst,ids)
    at=lambda a,b:pairs.index((a,b))
    assert d[at(0,2)]==2  # exclude direct shortcut, retain 0->1->2
    assert d[at(1,2)]==-1  # input edge is not its own evidence
    assert d[at(0,3)]==2 and d[at(0,4)]==3 and d[at(1,5)]==4
    assert d[at(5,0)]==-1 and weak[at(5,0)]
    assert d[at(0,6)]==-1 and not weak[at(0,6)]
    assert parent[at(1,2)] and inside[at(0,2)]


def test_support_quartiles_are_within_exact_strata_and_constant_is_neutral():
    values=np.r_[np.arange(8),np.arange(8)+100,np.ones(4)]
    votes=np.r_[np.zeros(8),np.ones(8),np.full(4,2)].astype(int)
    bins=np.zeros(20,dtype=int)
    groups=within_support_groups(values,votes,bins)
    np.testing.assert_array_equal(groups[:8],groups[8:16])
    assert (groups[:2]==-1).all() and (groups[6:8]==1).all()
    assert (groups[-4:]==0).all()


def test_ordering_and_explicit_directional_labels():
    np.testing.assert_array_equal(order(np.array([0,1,1],dtype=np.uint8),np.array([0,2,1])),[2,1,0])
    labels=pd.DataFrame([('A','B',1),('B','A',0),('A','A',1),('A','C',2)],columns=['source','target','label'])
    take,y=labelled_view(np.array(['A','B','C']),np.array([0,0]),np.array([1,2]),labels)
    np.testing.assert_array_equal(take,[0]);np.testing.assert_array_equal(y,[1])
    with pytest.raises(ValueError):labelled_view(np.array(['A','B']),np.array([0]),np.array([1]),pd.concat([labels.iloc[:1]]*2))
