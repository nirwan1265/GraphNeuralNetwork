"""Synthetic tests of the fixed family-weighting rule; no biological labels."""
import importlib.util
from pathlib import Path
import json

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'experiments/family_acat_2026-12/predict.py'
spec = importlib.util.spec_from_file_location('family_predict', SCRIPT)
family = importlib.util.module_from_spec(spec)
spec.loader.exec_module(family)


def test_active_members_share_equal_family_totals():
    rows = family.member_weights(['a', 'b', 'c', 'd'], {'one': ['a', 'b', 'c', 'absent'], 'two': ['d'], 'empty': ['z']})
    assert [r['input_weight'] for r in rows] == [1/3, 1/3, 1/3, 1]
    assert [r['normalized_weight'] for r in rows] == [1/6, 1/6, 1/6, 1/2]
    for name in ('one', 'two'):
        assert sum(r['input_weight'] for r in rows if r['family'] == name) == 1
        assert sum(r['normalized_weight'] for r in rows if r['family'] == name) == .5


def test_weighted_acat_corrects_duplicate_family_members_and_scale():
    a = np.array([1., 4., 3., 2., 0.])
    b = np.array([0., 3., 1., 2., 4.])
    rows = family.member_weights(['a1', 'a2', 'a3', 'b'], {'one': ['a1', 'a2', 'a3'], 'two': ['b']})
    weights = np.array([r['input_weight'] for r in rows])
    expected = family.acat([a, b])
    np.testing.assert_allclose(family.methods.weighted_acat([a, a, a, b], weights), expected, atol=1e-14)
    np.testing.assert_allclose(family.methods.weighted_acat([a, a, a, b], weights/2), expected, atol=1e-14)


def test_equal_family_sizes_reproduce_equal_acat_and_unknowns_fail():
    arrays = [np.array([1., 0., 2.]), np.array([2., 1., 0.])]
    np.testing.assert_allclose(family.methods.weighted_acat(arrays, [1, 1]), family.acat(arrays), atol=1e-14)
    for members, mapping in [([], {}), (['a', 'a'], {'one': ['a']}), (['a'], {'one': ['b']}), (['a'], {'one': ['a'], 'two': ['a']})]:
        with pytest.raises(ValueError):
            family.member_weights(members, mapping)


def test_fixed_map_covers_every_filtered_dream_member():
    protocol = json.loads((family.baseline.ROOT / 'protocol.json').read_text())
    families = json.loads((family.ROOT / 'families.json').read_text())
    for entry in protocol['inputs'].values():
        rows = family.member_weights(entry['kept'], families)
        np.testing.assert_allclose(sum(r['normalized_weight'] for r in rows), 1)
        counts = {r['family'] for r in rows}
        for name in counts:
            np.testing.assert_allclose(sum(r['normalized_weight'] for r in rows if r['family'] == name), 1/len(counts))
