import numpy as np
from experiment import combine, diag


def test_equal_budgets_majority_and_tie_breaks():
    # Three member lists: {0,1}, {0,2}, {1,2}; strict majority is all three.
    values = [np.array(v,dtype=float) for v in [[9,8,1,0],[9,1,8,0],[1,9,8,0]]]
    mean, score, votes, members = combine(values,2)
    assert members.sum(axis=1).tolist()==[2,2,2]
    assert votes.tolist()==[2,2,2,0]
    assert (votes>=2).sum()==3  # Do not assume output budget equals member budget.
    assert set(diag.order(score,np.arange(4))[:3])=={0,1,2}
    assert np.allclose(mean, [7/9,2/3,5/9,0])
    _, _, tied_votes, tied_members=combine([np.ones(4)]*3,2)
    assert tied_votes.tolist()==[3,3,0,0]
    assert tied_members.sum(axis=1).tolist()==[2,2,2]


def test_vote_priority_and_monotone_rank_invariance():
    rng=np.random.default_rng(3)
    values=[rng.random(40) for _ in range(3)]
    mean,score,votes,_=combine(values,8)
    mean2,score2,votes2,_=combine([np.exp(v) for v in values],8)
    np.testing.assert_array_equal(mean,mean2)
    np.testing.assert_array_equal(score,score2)
    np.testing.assert_array_equal(votes,votes2)
    ordered_votes=votes[diag.order(score,np.arange(40))].astype(int)
    assert np.all(np.diff(ordered_votes)<=0)
