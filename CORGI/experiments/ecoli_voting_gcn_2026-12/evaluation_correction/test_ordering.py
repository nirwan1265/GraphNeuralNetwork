import numpy as np
from score_corrected import descending_order


def test_unsigned_scores_sort_highest_first_and_break_ties_by_pair_id():
    ids=np.array([5,4,3,2,1])
    for scores,expected in [(np.array([0,1,0,1,0],dtype=np.uint8),[3,1,4,2,0]),
                            (np.array([0,28,1,14,14],dtype=np.uint8),[1,4,3,2,0])]:
        np.testing.assert_array_equal(descending_order(scores,ids),expected)
        np.testing.assert_array_equal(descending_order(scores.astype(float),ids),expected)
