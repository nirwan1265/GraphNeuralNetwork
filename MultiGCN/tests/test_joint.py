"""The joint multi-relational model: output contract and cross-algorithm sharing."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from multigcn.training.train import train_joint  # noqa: E402


def _views(seed=0, n=24, keep=0.4, n_views=3):
    """Two 12-gene modules; each 'algorithm' sees a random 40% of the
    within-module pairs plus a few random cross-module pairs."""
    rng = np.random.default_rng(seed)
    module = np.repeat([0, 1], n // 2)
    same = (module[:, None] == module[None, :]) & ~np.eye(n, dtype=bool)
    views = {}
    for v in range(n_views):
        A = np.triu(same & (rng.random((n, n)) < keep), 1).astype(np.float32)
        noise = np.triu(rng.random((n, n)) < 0.02, 1)
        A = np.maximum(A, noise); views[f"alg{v}"] = A + A.T
    return same, views


def test_output_contract():
    _, views = _views()
    out = train_joint(views, epochs=20, seed=0)
    assert set(out) == set(views)
    for m in out.values():
        assert m.shape == (24, 24) and m.dtype == np.float32
        assert m.min() >= 0 and m.max() <= 1 and np.allclose(m, m.T, atol=1e-5)


def test_seeded_runs_are_reproducible():
    _, views = _views()
    a = train_joint(views, epochs=20, seed=3)
    b = train_joint(views, epochs=20, seed=3)
    assert all(np.allclose(a[k], b[k]) for k in a)


def test_recovers_pairs_no_single_algorithm_saw():
    """Within-module pairs missing from EVERY view should still outscore
    cross-module pairs - only possible by pooling structure across views."""
    same, views = _views()
    seen = np.any([v > 0 for v in views.values()], axis=0)
    out = train_joint(views, epochs=150, seed=0)
    fused = np.mean(list(out.values()), axis=0)
    iu = np.triu_indices(24, 1)
    hidden = same[iu] & ~seen[iu]
    cross = ~same[iu] & ~seen[iu]
    assert hidden.sum() > 0
    assert fused[iu][hidden].mean() > fused[iu][cross].mean() + 0.2


def test_pipeline_runs_joint_end_to_end(lists_dir, expression):
    from multigcn import MultiGCN
    m = MultiGCN(methods=["CLR", "ARACNE"], epochs=10, iterations=1, verbose=False)
    m.load(lists_dir, expression_file=expression)
    out = m.fit_predict()
    assert out.shape == (20, 20) and np.allclose(out, out.T)
    assert set(m.reconstructions) == {"CLR", "ARACNE"}
    assert m.weights is None and np.all(out >= 0)          # default: ACAT
    b = MultiGCN(methods=["CLR", "ARACNE"], epochs=10, iterations=1, verbose=False,
                 combine="blend")
    b.load(lists_dir, expression_file=expression)
    b.fit_predict()
    assert abs(sum(b.weights.values()) - 1) < 1e-9          # previous default


def test_directed_scores_only_regulator_rows():
    _, views = _views()
    regs = [0, 1, 2, 12, 13]
    directed = {k: np.triu(v) for k, v in views.items()}       # treat as row -> column
    out = train_joint(directed, epochs=20, seed=0, directed=True, regulators=regs)
    for m in out.values():
        rows = np.flatnonzero(m.sum(axis=1) > 0)
        assert set(rows) <= set(regs)
        assert np.allclose(np.diag(m), 0) and m.max() <= 1 and m.min() >= 0
        assert not np.allclose(m, m.T)                           # direction is kept


def test_pipeline_drops_near_empty_algorithms(lists_dir, expression, tmp_path):
    import pandas as pd
    from multigcn import MultiGCN
    d = lists_dir
    df = pd.read_csv(d / "GRN_CLR.csv", header=None).sort_values(2, ascending=False)
    df.head(5).to_csv(d / "GRN_PEARSON.csv", header=False, index=False)   # near-empty
    m = MultiGCN(methods=["CLR", "ARACNE", "PEARSON"], epochs=5, iterations=1, verbose=False)
    m.load(d, expression_file=expression)
    m.fit_predict()
    assert "PEARSON" in m.dropped and "PEARSON" not in m.reconstructions


def test_joint_with_node_features():
    _, views = _views()
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(24, 6)).astype(np.float32)
    for use_id in (True, False):
        out = train_joint(views, epochs=10, seed=0, node_features=feats, use_identity=use_id)
        assert all(m.shape == (24, 24) and 0 <= m.min() <= m.max() <= 1 for m in out.values())


def test_load_sequence_features(tmp_path):
    from multigcn.features.sequence import load_features
    rng = np.random.default_rng(1)
    ids = np.array([f"G{i}" for i in range(50)])
    has = np.ones(50, bool); has[:5] = False
    np.savez(tmp_path / "f.npz", ids=ids, protein=rng.normal(size=(50, 40)),
             promoter=rng.normal(size=(50, 20)), has_protein=has, has_promoter=np.ones(50, bool))
    F = load_features(tmp_path / "f.npz", [f"G{i}" for i in range(49, -1, -1)] + ["NOPE"], n_components=8)
    assert F.shape == (51, 18)
    assert (F[-1] == 0).all()                       # unknown gene: all zeros
    assert F[45:50, 8].sum() == 0 and F[:45, 8].all()   # G4..G0 lack protein


def test_masked_training_with_validation_checkpoint():
    _, views = _views()
    out, info = train_joint(views, epochs=60, seed=0, mask_ratio=0.2, val_frac=0.1,
                            exclude_positives=True, eval_every=20, return_info=True)
    assert set(out) == set(views)
    assert [e for e, _ in info["val_auroc"]] == [20, 40, 60]
    assert info["best_epoch"] in (20, 40, 60) and 0 <= info["best_val_auroc"] <= 1


def test_masked_directed_keeps_regulator_rows_only():
    _, views = _views()
    regs = [0, 1, 2, 12, 13]
    directed = {k: np.triu(v) for k, v in views.items()}
    out = train_joint(directed, epochs=20, seed=0, directed=True, regulators=regs,
                      mask_ratio=0.2, val_frac=0.1, exclude_positives=True)
    for m in out.values():
        assert set(np.flatnonzero(m.sum(1) > 0)) <= set(regs)


def test_masking_recovers_pairs_better_than_chance():
    """Hidden-across-all-channels validation links should be recovered."""
    _, views = _views(keep=0.6, n_views=4)
    _, info = train_joint(views, epochs=150, seed=0, mask_ratio=0.2, val_frac=0.15,
                          exclude_positives=True, eval_every=50, return_info=True)
    assert info["best_val_auroc"] > 0.7


def test_relation_negative_exclusion_runs_and_rejects_bad_value():
    import pytest
    _, views = _views()
    out = train_joint(views, epochs=20, seed=0, mask_ratio=0.2, exclude_positives="relation")
    assert set(out) == set(views)
    with pytest.raises(ValueError):
        train_joint(views, epochs=1, seed=0, exclude_positives="everything")


def test_context_targets_split_uses_only_targets_as_positives():
    import hashlib
    _, views = _views()
    names = list(views)
    n = views[names[0]].shape[0]
    tgt = {}
    for k, v in views.items():                 # targets: a subset of each context graph
        t = np.triu(v, 1).copy(); i, j = np.nonzero(t); t[i[::2], j[::2]] = 0
        tgt[k] = t + t.T
    _, info = train_joint(views, epochs=5, seed=0, target_adjacencies=tgt, neg_seed=7,
                          exclude_positives="relation", return_info=True)
    for r, k in enumerate(names):
        i, j = np.nonzero(np.triu(tgt[k], 1))
        assert info["positive_sha256"][r] == hashlib.sha256(np.sort(i * n + j).astype(np.int64).tobytes()).hexdigest()
        assert info["n_positive"][r] < info["n_context"][r]


def test_neg_seed_gives_identical_negatives_across_contexts():
    _, views = _views()
    tgt = {k: v.copy() for k, v in views.items()}
    denser = {k: np.maximum(v, np.eye(v.shape[0], k=1) + np.eye(v.shape[0], k=-1)) for k, v in views.items()}
    _, a = train_joint(views, epochs=5, seed=0, target_adjacencies=tgt, neg_seed=3,
                       exclude_positives="relation", return_info=True)
    _, b = train_joint(denser, epochs=5, seed=0, target_adjacencies=tgt, neg_seed=3,
                       exclude_positives="relation", return_info=True)
    assert a["negative_sha256"] == b["negative_sha256"]
    assert a["n_context"] != b["n_context"]


def test_context_equals_targets_matches_default_training():
    _, views = _views()
    a = train_joint(views, epochs=20, seed=0)
    b = train_joint(views, epochs=20, seed=0, target_adjacencies=views)
    for k in a:
        assert np.array_equal(a[k], b[k])


def test_no_message_passing_control_runs_with_same_contract():
    _, views = _views()
    regs = [0, 1, 2, 12, 13]
    directed = {k: np.triu(v) for k, v in views.items()}
    out = train_joint(directed, epochs=20, seed=0, directed=True, regulators=regs,
                      encoder_type="none", neg_seed=1, exclude_positives="relation")
    for m in out.values():
        assert set(np.flatnonzero(m.sum(1) > 0)) <= set(regs)
