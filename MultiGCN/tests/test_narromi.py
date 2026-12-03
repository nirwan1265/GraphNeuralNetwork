"""NARROMI port: the LP is the authors' objective and is solved to optimality."""
import numpy as np
from sklearn.linear_model import QuantileRegressor

from multigcn.inference.native.narromi import lad_lasso, narromi, reoptim


def test_lp_matches_independent_solver():
    rng = np.random.default_rng(0)
    m, p = 60, 8
    X = rng.normal(size=(m, p))
    y = 1.5 * X[:, 0] - X[:, 3] + 0.3 * rng.standard_t(3, size=m)
    J = lad_lasso(y, X, 1.0)
    obj = lambda w: np.abs(y - X @ w).sum() + np.abs(w).sum()
    q = QuantileRegressor(quantile=0.5, alpha=1.0 / (2 * m), fit_intercept=False,
                          solver="highs").fit(X, y).coef_
    assert abs(obj(J) - obj(q)) < 1e-6
    assert abs(J[0] - 1.5) < 0.2 and abs(J[3] + 1) < 0.2


def test_reoptim_drops_small_and_keeps_last_value():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 6))
    y = 2 * X[:, 0] + 0.1 * rng.normal(size=80)
    Js, Jv = reoptim(y, X, 1.0, 0.05)
    assert np.all((np.abs(Js) >= 0.05) | (Js == 0))
    assert Js[0] != 0 and np.allclose(Jv[Js != 0], Js[Js != 0])


def test_scores_shape_and_regulators():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 12))
    X[:, 5] += X[:, 1]
    S = narromi(X, n_jobs=1, regulators=[1, 2])
    assert S.shape == (12, 12) and np.all(np.diag(S) == 0)
    assert np.all(S[[0, 3, 4, 5, 6, 7, 8, 9, 10, 11]] == 0)          # only regulator rows
    assert S[1, 5] == S[1].max()
