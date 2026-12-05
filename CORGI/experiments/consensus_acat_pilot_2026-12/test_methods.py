import numpy as np
import pytest
from methods import weighted_acat, redundancy_weights, supported_members
from corgi.fusion.combine import acat


def test_uniform_and_zero_weight_equivalence():
    members = [np.array([1, 3, 3, 0.]), np.array([4, 0, 1, 2.])]
    np.testing.assert_allclose(weighted_acat(members, [1, 1]), acat(members), atol=1e-14)
    np.testing.assert_allclose(weighted_acat(members, [1, 0]), acat(members[:1]))
    np.testing.assert_allclose(weighted_acat(members, [2, 5]), weighted_acat(members, [20, 50]))


@pytest.mark.parametrize('weights', [[0, 0], [-1, 2], [float('nan'), 1], [1]])
def test_invalid_weights_rejected(weights):
    with pytest.raises(ValueError):
        weighted_acat([np.arange(4), np.arange(4)], weights)


def test_duplicated_independent_block_keeps_same_total_weight():
    a, b = np.array([1, 2, 3, 4.]), np.array([2, 4, 1, 3.])
    w, rho = redundancy_weights([a, a, b])
    np.testing.assert_allclose(w, [.25, .25, .5], atol=1e-14)
    np.testing.assert_allclose(weighted_acat([a, a, b], w), acat([a, b]))
    keep, fallback = supported_members(rho)
    assert keep.tolist() == [True, True, False] and not fallback


def test_constants_and_no_positive_agreement_are_explicit():
    w, rho = redundancy_weights([np.ones(4), np.arange(4), -np.arange(4)])
    assert np.isfinite(w).all() and np.isfinite(rho).all()
    keep, fallback = supported_members(rho)
    assert keep.all() and fallback
