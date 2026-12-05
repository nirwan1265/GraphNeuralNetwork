import numpy as np
import pytest
import torch

from corgi.features.expression import expression_features
from corgi.topology.threshold import propagation_edges, top_x_percent_edges, normalized_laplacian_edge_index
from corgi.training.train import train_gae, train_joint


def test_pca_caps_components_and_handles_constants():
    X = np.random.default_rng(3).normal(size=(12, 8)); X[0] = 4
    F = expression_features(X)
    assert F.shape == (12, 7) and np.isfinite(F).all()
    assert (F[0] == 0).all()
    np.testing.assert_allclose(F, expression_features(X * 7 + 3), atol=1e-5)


def test_weighted_normalization_against_manual_matrix():
    A = np.array([[0, 2, 0], [2, 0, 1], [0, 1, 0]], dtype=np.float32)
    B = A + np.eye(3)
    for norm in ("symmetric", "random-walk"):
        ei, ew = propagation_edges(A, norm)
        expected = B / (np.sqrt(B.sum(1)[:, None] * B.sum(0)[None, :])
                        if norm == "symmetric" else B.sum(0)[None, :])
        np.testing.assert_allclose(ew.numpy(), expected[ei[0], ei[1]], rtol=1e-6)
    _, lw = normalized_laplacian_edge_index(A, return_weights=True)
    assert (lw < 0).any()  # actual Laplacian weights are available, not fed to GCNConv normalization


def test_retained_weights_are_ranks():
    A = np.arange(25).reshape(5, 5).astype(float)
    W = top_x_percent_edges(A, .5, keep_weights=True)
    assert 0 < W[W > 0].min() <= W.max() <= 1
    np.testing.assert_array_equal(W, top_x_percent_edges(A*10, .5, keep_weights=True))


def test_expression_inputs_and_weights_change_both_models():
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    A = top_x_percent_edges(rng.random((16, 16)), .3, keep_weights=True)
    features = expression_features(rng.normal(size=(16, 10)), 4)
    ei, ew = propagation_edges(A)
    pred = train_gae(ei, 16, x=torch.tensor(features), edge_weight=ew,
                     pre_normalized=True, epochs=3, seed=0)
    other = train_gae(ei, 16, x=torch.tensor(features), edge_weight=torch.ones_like(ew),
                      pre_normalized=True, epochs=3, seed=0)
    assert np.isfinite(pred).all() and not np.allclose(pred, other)
    for use_id in (True, False):
        a = train_joint({"a": A}, node_features=features, use_identity=use_id,
                        keep_weights=True, epochs=3, seed=0)
        b = train_joint({"a": (A > 0).astype(float)}, node_features=features, use_identity=use_id,
                        keep_weights=True, epochs=3, seed=0)
        assert np.isfinite(a["a"]).all() and not np.allclose(a["a"], b["a"])


@pytest.mark.parametrize("model", ["separate", "joint"])
@pytest.mark.parametrize("mode", ["expression", "expression+identity"])
def test_pipeline_feature_plumbing(lists_dir, expression, model, mode):
    from corgi import Corgi
    m = Corgi(methods=["CLR", "ARACNE"], model=model, feature_mode=mode, keep_weights=True,
              normalization="random-walk", epochs=2, iterations=1, verbose=False)
    m.load(lists_dir, expression_file=expression)
    out = m.fit_predict()
    assert out.shape == (20, 20) and np.isfinite(out).all()


def test_weighted_relational_aggregation_matches_manual():
    from corgi.models.relational import WeightedRGCNConv
    conv = WeightedRGCNConv(2, 1, 1, normalization="random-walk", root_weight=False, bias=False)
    with torch.no_grad():
        conv.weight.fill_(1)
    X = torch.tensor([[1., 0.], [0., 3.], [0., 0.]])
    ei = torch.tensor([[0, 1], [2, 2]])
    out = conv(X, ei, torch.tensor([0, 0]), torch.tensor([1., 3.]))
    assert out[2, 0].item() == pytest.approx(2.5)


def test_pipeline_directed_inputs_are_not_symmetrized(tmp_path, monkeypatch):
    from corgi import Corgi
    from corgi.training import train
    original = train.train_joint
    captured = {}
    def capture(adjs, **kwargs):
        captured.update(adjs)
        return original(adjs, **kwargs)
    monkeypatch.setattr(train, "train_joint", capture)
    A = np.zeros((5, 5), dtype=np.float32); A[0, 1] = .9; A[1, 0] = .1
    m = Corgi(methods=["PEARSON"], directed=True, degree=1, epochs=2, iterations=1,
              min_coverage=0, keep_weights=True, verbose=False, output_dir=str(tmp_path))
    m.genes = list("abcde"); m.matrices = {"test": A}
    m.fit_predict()
    assert captured["test"][0, 1] > captured["test"][1, 0]
    assert not np.allclose(m.reconstructions["test"]["joint"][0],
                           m.reconstructions["test"]["joint"][0].T)


@pytest.mark.parametrize("mode", ["identity", "expression+identity"])
def test_sparse_identity_is_same_model_as_dense_input(mode):
    # Compare representations at identical weights. Separate Adam trajectories
    # amplify tiny gradient differences in the redundant pre-BatchNorm bias;
    # matching trained predictions is not a storage-equivalence invariant.
    import copy
    from torch_geometric.nn import GAE
    from corgi.features.expression import node_tensor, node_input
    from corgi.models.encoders import GCNEncoder
    from corgi.models.decoders import build_decoder
    from corgi.training.train import set_seed
    torch.set_num_threads(1)
    X = np.random.default_rng(7).normal(size=(16, 10))
    features = node_tensor(X, mode, n_components=4)
    assert features.is_sparse
    expected = (np.eye(16, dtype=np.float32) if mode == "identity"
                else node_input(X, mode, 4))
    np.testing.assert_array_equal(features.to_dense().numpy(), expected)
    A = top_x_percent_edges(np.random.default_rng(9).random((16, 16)), .3)
    ei, ew = propagation_edges(A)
    negatives = torch.tensor(np.array(np.where((A == 0) & ~np.eye(16, dtype=bool))))
    set_seed(4)
    initial = GAE(GCNEncoder(features.shape[1], 16, 16, .01, pre_normalized=True),
                  build_decoder("bilinear", 16))
    for training in (False, True):
        outputs = []
        for x in (features, torch.from_numpy(expected)):
            model = copy.deepcopy(initial)
            model.train(training)
            set_seed(100)
            z = model.encode(x, ei, ew)
            prediction = model.decoder.forward_all(z)
            loss = model.recon_loss(z, ei, negatives)
            loss.backward()
            outputs.append((z.detach(), prediction.detach(),
                            {n: p.grad.clone() for n, p in model.named_parameters()}))
        for i in (0, 1):
            torch.testing.assert_close(outputs[0][i], outputs[1][i], atol=1e-6, rtol=1e-5)
        for name in outputs[0][2]:
            torch.testing.assert_close(outputs[0][2][name], outputs[1][2][name],
                                       atol=1e-6, rtol=1e-5)


def test_sparse_training_repeats_with_fixed_seed():
    from corgi.features.expression import node_tensor
    torch.set_num_threads(1)
    X = np.random.default_rng(7).normal(size=(16, 10))
    features = node_tensor(X, "expression+identity", n_components=4)
    A = top_x_percent_edges(np.random.default_rng(9).random((16, 16)), .3)
    ei, ew = propagation_edges(A)
    common = dict(edge_weight=ew, pre_normalized=True, epochs=3, seed=4, device="cpu")
    first = train_gae(ei, 16, x=features, **common)
    second = train_gae(ei, 16, x=features, **common)
    np.testing.assert_array_equal(first, second)
