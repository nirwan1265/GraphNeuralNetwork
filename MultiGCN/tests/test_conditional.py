"""PCACMI / CMI2NI ports must reproduce the authors' MATLAB."""
import numpy as np
import pytest

from multigcn.inference.native.conditional import (_cmi2_stack, _cmi_stack, cmi2ni,
                                                   pcacmi)
from tests._literal_pc_matlab import literal


def _data(n_genes, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(80, n_genes)) * rng.uniform(0.5, 4, n_genes)
    for j in range(1, n_genes):                          # chains of dependence
        X[:, j] += 0.6 * X[:, rng.integers(0, j)] / X[:, :j].std()
    return X


@pytest.mark.parametrize("n_genes,seed", [(8, 0), (12, 1), (25, 2)])
@pytest.mark.parametrize("name", ["PCACMI", "CMI2NI"])
def test_identical_to_matlab_loop(n_genes, seed, name):
    X = _data(n_genes, seed)
    f, m, inf, both = ((pcacmi, _cmi_stack, 1.0, False) if name == "PCACMI"
                       else (cmi2ni, _cmi2_stack, 1e10, True))
    iu = np.triu_indices(n_genes, 1)
    S = f(X, verbose=False)
    L = literal(X, m, inf, sym_loop=both)[iu]
    L = (L - L.min()) / (L.max() - L.min())
    assert np.allclose(S[iu], L, atol=1e-10)
    assert np.allclose(S, S.T) and np.all(np.diag(S) == 0)


def test_block_version_runs_and_regulators():
    X = _data(30, 3)
    S = pcacmi(X, verbose=False, exact_below=0, regulators=[0, 1, 2])
    assert S.shape == (30, 30) and np.isfinite(S).all() and S.max() == 1.0
