"""The three-step API: run_algorithms -> reconstruct -> combine."""
import numpy as np
import pandas as pd
import pytest

import corgi


def _nets(n=30, seed=0):
    rng = np.random.default_rng(seed)
    genes = [f"g{i}" for i in range(n)]
    base = rng.random((n, n))
    return genes, {f"alg{k}": base + 0.3 * rng.random((n, n)) for k in range(4)}


def test_input_formats_agree():
    genes, mats = _nets()
    a = corgi.combine(mats, genes=genes, gcn=False)
    b = corgi.combine({k: pd.DataFrame(v, index=genes, columns=genes) for k, v in mats.items()}, gcn=False)
    el = {k: pd.DataFrame([(genes[i], genes[j], v[i, j]) for i in range(30) for j in range(30) if i != j],
                          columns=["regulator", "target", "score"]) for k, v in mats.items()}
    c = corgi.combine(el, genes=genes, gcn=False)
    assert a.equals(b)
    assert a[["regulator", "target"]].equals(c[["regulator", "target"]])


def test_directed_only_regulator_rows():
    genes, mats = _nets()
    e = corgi.combine(mats, genes=genes, gcn=False, regulators=["g1", "g2"])
    assert set(e.regulator) <= {"g1", "g2"} and len(e) == 2 * 29


@pytest.mark.parametrize("method", ["acat", "rank_average", "vote"])
def test_methods_return_full_matrix(method):
    genes, mats = _nets()
    M = corgi.combine(mats, genes=genes, gcn=False, method=method, as_matrix=True)
    assert M.shape == (30, 30) and np.allclose(M.to_numpy(), M.to_numpy().T)


def test_gcn_equals_reconstruct_then_combine():
    genes, mats = _nets()
    recs = corgi.reconstruct(mats, genes=genes, epochs=20, iterations=1)
    a = corgi.combine(mats, genes=genes, epochs=20, iterations=1, as_matrix=True)
    b = corgi.combine(mats, genes=genes, reconstructions=recs, as_matrix=True)
    assert set(recs) == set(mats)
    assert np.allclose(a.to_numpy(), b.to_numpy())


def test_order_of_algorithms_does_not_matter():
    genes, mats = _nets()
    rev = dict(reversed(list(mats.items())))
    a = corgi.combine(mats, genes=genes, epochs=20, iterations=1, as_matrix=True)
    b = corgi.combine(rev, genes=genes, epochs=20, iterations=1, as_matrix=True)
    assert np.allclose(a.to_numpy(), b.to_numpy())
