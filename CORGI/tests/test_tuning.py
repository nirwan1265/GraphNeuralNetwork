import numpy as np
import pytest
import torch

from corgi.tuning import heldout as h


def setup():
    rng = np.random.default_rng(32)
    return {k: rng.random((20, 20)).astype(np.float32) for k in ("a", "b", "c")}, [str(i) for i in range(20)]


def test_validation_edges_never_reach_training(monkeypatch):
    mats, genes = setup()
    configs = [{"top_x": .05, "epochs": 1}, {"top_x": .2, "epochs": 1}]
    p = h.prepare(mats, genes, configs)
    assert any("positive" in t for t in p["panels"])
    for panel in p["panels"]:
        if "positive" not in panel:
            continue
        for cfg in configs:
            ids = np.setdiff1d(h.top_ids(panel["values"], 20, cfg), panel["positive"])
            held = h.edge_tensor(panel["positive"], p, mirror=True)
            def train(ei, n, **kw):
                code = lambda x: set((x[0]*n+x[1]).tolist())
                assert not code(ei) & code(held)
                assert not code(kw["positive_edge_index"]) & code(held)
                assert not code(kw["negative_pool"]) & code(held)
                return np.eye(n, dtype=np.float32)
            monkeypatch.setattr(h, "train_gae", train)
            h.fit_graph(p, panel["values"], ids, cfg, 0, panel["pool"])


def test_cross_input_does_not_use_held_out_algorithm():
    mats, genes = setup()
    p = h.prepare(mats, genes, [{"top_x": .1}])
    changed = dict(mats); changed["a"] = mats["a"] ** 4
    q = h.prepare(changed, genes, [{"top_x": .1}])
    # Permute its rank order too: the consensus over b/c must still be unchanged.
    changed["a"] = mats["a"][::-1].copy()
    q = h.prepare(changed, genes, [{"top_x": .1}])
    a = next(x for x in p["panels"] if x["algorithm"] == "a" and x["kind"] == "cross" and "values" in x)
    b = next(x for x in q["panels"] if x["algorithm"] == "a" and x["kind"] == "cross" and "values" in x)
    np.testing.assert_allclose(a["values"], b["values"])


def test_scores_are_reproducible_and_choose_simpler():
    mats, genes = setup()
    cfg = [{"top_x": .1, "epochs": 2}]
    torch.set_num_threads(1)
    a = h.tune(mats, genes, cfg, masks=1)
    b = h.tune(mats, genes, cfg, masks=1)
    assert a["selected"] == b["selected"]
    result = h.choose([dict(config={"hidden": 8, "epochs": 10}, cross_score=.201),
                       dict(config={"hidden": 16, "epochs": 20}, cross_score=.205)], 20)
    assert result["config"]["hidden"] == 8


def test_direction_and_five_negatives():
    mats, genes = setup()
    p = h.prepare(mats, genes, [{"degree": 2}], regulators=genes[:4], target_degree=2)
    assert set(p["src"]) <= set(range(4))
    for panel in p["panels"]:
        if "positive" in panel:
            assert len(panel["negative"]) == 5*len(panel["positive"])
            assert not np.intersect1d(panel["pool"], panel["negative"]).size


def test_invalid_grid_fails_before_training():
    with pytest.raises(ValueError):
        h.expand_grid({"unknown_setting": [1]})


def test_package_scoring_cannot_open_a_label_file(tmp_path):
    from corgi.evaluation.metrics import load_gold_standard
    with pytest.raises(RuntimeError, match="moved"):
        load_gold_standard(tmp_path / "does-not-exist", ["a", "b"])


def test_selected_scores_saved_as_metadata(tmp_path):
    import json
    mats, genes = setup()
    dest = tmp_path / "recs.npz"
    report = h.tune(mats, genes, [{"top_x": .1, "epochs": 1}], masks=1, save=dest)
    meta = json.loads(str(np.load(dest, allow_pickle=False)["meta"]))
    assert meta["tuning"] == report["selected"]


def test_array_collection_rejects_expression_changes(tmp_path):
    import json
    mats, genes = setup()
    grid = [{"epochs": 1, "feature_mode": "expression"},
            {"epochs": 1, "feature_mode": "identity"}]
    expression = np.random.default_rng(5).normal(size=(20, 10))
    paths = []
    for index in range(2):
        path = tmp_path / f"task_{index}.json"
        h.tune(mats, genes, grid, expression=expression, masks=1,
               config_index=index, output=path)
        paths.append(path)
    assert h.collect_results(paths)["selected"]
    changed = json.loads(paths[1].read_text())
    changed["expression_sha256"] = "different"
    paths[1].write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="expression_sha256"):
        h.collect_results(paths)


def test_masked_single_edge_graph_has_constant_diagnostic(monkeypatch):
    src, dst = np.triu_indices(5, 1)
    values = np.arange(10, 0, -1, dtype=float)
    p = dict(n=5, src=src, dst=dst, directed=False, seed=0, panels=[
        dict(algorithm="a", kind="heldout", mask=0, values=values,
             positive=np.array([0]), negative=np.arange(1, 6), pool=np.arange(6, 10)),
        dict(algorithm="b", kind="cross", mask=0, values=values,
             positive=np.array([1]), negative=np.arange(2, 7), pool=np.arange(7, 10))])
    calls = []
    def fit(prepared, values, ids, *args):
        calls.append(ids.copy())
        return np.zeros((5, 5))
    monkeypatch.setattr(h, "fit_graph", fit)
    result = h.score_config(p, {"top_x": .02})
    assert len(calls) == 1 and calls[0].tolist() == [0]
    assert result["heldout_score"] == pytest.approx(1/6)
    assert result["panels"][0]["constant_fallback"] is True
    assert result["panels"][0]["training_count"] == 0
