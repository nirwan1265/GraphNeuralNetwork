"""RTP-STAR port: TuxNet's edge-count rule and a working end to end run."""
import numpy as np

from multigcn.inference.native.rtpstar import _n_keep, rtpstar


def test_edge_rule_matches_run_regressiontree():
    e = (0.5, 1.5, 2.0)
    assert _n_keep(2, 1, e) == 1 and _n_keep(3, 1, e) == 5
    assert _n_keep(10, 2, e) == 5          # TF share < 25%  -> 0.5 n
    assert _n_keep(10, 3, e) == 15         # 25-50%          -> 1.5 n
    assert _n_keep(10, 6, e) == 20         # >= 50%          -> 2 n


def test_runs_and_finds_planted_edge():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 30))
    X[:, 7] = 2 * X[:, 3] + 0.1 * rng.normal(size=120)
    S = rtpstar(X, regulators=[3, 10, 20], iterations=3, n_trees=50, n_jobs=1)
    assert S.shape == (30, 30) and np.all(np.diag(S) == 0)
    assert np.all(S[[i for i in range(30) if i not in (3, 10, 20)]] == 0)
    assert S[3, 7] > 0                     # kept in at least one round (one-regulator
                                           # clusters make near-ties, as in the MATLAB)
