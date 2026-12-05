import numpy as np
from experiment import selected_ids,consensus_score,THRESHOLDS


def test_exact_top_budget_with_ties_and_vote_priority():
    np.testing.assert_array_equal(selected_ids(np.array([1.,1.,1.,0.]),2),[0,1])
    counts=np.array([49,50,60,70,80,90,100],dtype=np.uint16)
    mean=np.linspace(1,0,7)
    ranking=consensus_score(counts,mean)
    np.testing.assert_array_equal(selected_ids(ranking,7),np.arange(6,-1,-1))
    for threshold in THRESHOLDS:
        selected=counts>=threshold
        assert set(selected_ids(ranking,selected.sum()))==set(np.flatnonzero(selected))


def test_votes_count_each_run_once_and_subsets_are_nested():
    vectors=[np.array([3.,2.,1.,0.])]*80+[np.array([0.,1.,2.,3.])]*20
    counts=np.zeros(4,dtype=np.uint16)
    for v in vectors:counts[selected_ids(v,2)]+=1
    np.testing.assert_array_equal(counts,[80,80,20,20])
    assert counts.sum()==100*2
    sizes=[int((counts>=t).sum()) for t in THRESHOLDS]
    assert sizes==[2,2,2,2,0]
