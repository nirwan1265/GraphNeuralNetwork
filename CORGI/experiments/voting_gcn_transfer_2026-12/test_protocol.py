import numpy as np
import pandas as pd
import pytest
from experiment import method_edges,required_votes,CONFIG,SEEDS,reference
from score import descending_order,labelled_view


def test_exact_transferred_rule_and_model():
    assert CONFIG==reference.CONFIG and SEEDS==[0,1,2]
    assert required_votes(28)==9
    np.testing.assert_array_equal(method_edges(np.array([0.,.399,.4,1.])),[False,False,True,True])
    np.testing.assert_array_equal(method_edges(np.ones(4)),[False]*4)
    np.testing.assert_array_equal(method_edges(np.array([-1.,-.2,1.])),[False,True,True])


def test_unsigned_descending_order():
    np.testing.assert_array_equal(descending_order(np.array([0,1,1],dtype=np.uint8),np.array([0,2,1])),[2,1,0])


def test_only_explicit_directed_labels():
    labels=pd.DataFrame([('A','B',1),('B','A',0),('A','A',1),('A','C',2)],columns=['source','target','label'])
    take,y=labelled_view(['A','B','C'],np.array([0,0]),np.array([1,2]),labels)
    np.testing.assert_array_equal(take,[0]);np.testing.assert_array_equal(y,[1])
    with pytest.raises(ValueError,match='Duplicate'):
        labelled_view(['A','B'],np.array([0]),np.array([1]),pd.concat([labels.iloc[:1]]*2))
