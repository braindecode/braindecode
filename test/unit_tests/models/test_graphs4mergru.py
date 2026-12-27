"""Dynamic graph and message-passing contracts for the GRU variant."""

import pytest
import torch

from braindecode import models


def _model(**kwargs):
    opts = dict(
        n_outputs=2, n_chans=4, n_times=24, hidden_size=8, n_graphs=3, n_layers=2
    )
    return models.GraphS4merGRU(**{**opts, **kwargs}).eval()


def test_graphs4mergru_graph_and_sample_isolation():
    torch.manual_seed(2026)
    model = _model(threshold=0.0)
    x = torch.randn(2, 4, 24)
    out = model(x, return_graph=True)
    torch.testing.assert_close(out["logits"], model(x))
    torch.testing.assert_close(out["logits"][:1], model(x[:1]))
    a = out["adjacency"]
    assert a.shape == (2, 3, 4, 4)
    torch.testing.assert_close(a, a.transpose(-1, -2))
    assert not torch.allclose(a[:, 0], a[:, 1])
    perm = [1, 2, 0, 3]
    shuffled = model(x[:, perm], return_graph=True)
    torch.testing.assert_close(shuffled["adjacency"], a[:, :, perm][:, :, :, perm])
    torch.testing.assert_close(shuffled["logits"], out["logits"])


def test_graphs4mergru_knn_and_attention_mixture():
    torch.manual_seed(4)
    model = _model(threshold=0.0, residual_weight=0.6)
    x = torch.randn(1, 4, 24)
    with torch.no_grad():
        model.query.weight.zero_()
    out = model(x, return_graph=True)
    # Each cosine neighborhood contains the node itself and one neighbor.
    h = model.gru(x.reshape(4, 24, 1))[0].reshape(4, 3, 8, 8).mean(2).transpose(0, 1)
    cos = torch.nn.functional.cosine_similarity(h.unsqueeze(1), h.unsqueeze(2), dim=-1)
    keep = cos.argsort(dim=-1, descending=True).argsort(dim=-1) < 2
    nearest = cos.clamp_min(0) * keep
    expected = 0.3 * (nearest + nearest.transpose(1, 2)) + 0.4 / 4
    torch.testing.assert_close(out["adjacency"][0], expected)
    torch.testing.assert_close(
        out["attention"], torch.full_like(out["attention"], 0.25)
    )


def test_graphs4mergru_pruning_and_regularization():
    model = _model(threshold=0.25, residual_weight=0.0)
    with torch.no_grad():
        model.query.weight.zero_()
        for parameter in model.gru.parameters():
            parameter.zero_()
        model.edge.weight.fill_(1)
        model.edge.bias.fill_(2)
    x = torch.zeros(1, 4, 24, requires_grad=True)
    messages = []
    with model.update.register_forward_pre_hook(
        lambda _, args: messages.append(args[0])
    ):
        out = model(x, return_graph=True)
    # Uniform 0.25 scores are pruned. GINE still receives a unit self-loop.
    torch.testing.assert_close(messages[0], torch.full_like(messages[0], 3.0))
    assert out["adjacency"].count_nonzero() == 0
    assert out["sparse"].item() == 0
    assert all(t.isfinite().all() for t in out.values())
    out["logits"].sum().backward()
    assert torch.isfinite(x.grad).all()


def test_graphs4mergru_edge_updates_and_losses():
    torch.manual_seed(32)
    model = _model(threshold=0.0)
    x = torch.randn(2, 4, 24, requires_grad=True)
    out = model(x, return_graph=True)
    a = out["adjacency"]
    torch.testing.assert_close(out["degree"], -a.sum(-1).log().mean())
    torch.testing.assert_close(out["sparse"], a.square().mean())
    assert out["feature_smoothing"] > 0
    loss = (
        out["logits"].sum() + out["feature_smoothing"] + out["degree"] + out["sparse"]
    )
    loss.backward()
    assert model.edge.weight.grad.abs().max() > 0
    assert model.query.weight.grad.abs().max() > 0
    assert x.grad.abs().max() > 0


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_times", 25),
        ("n_times", 0),
        ("n_outputs", 0),
        ("n_chans", 0),
        ("n_graphs", 0),
        ("n_neighbors", 0),
        ("n_neighbors", 5),
        ("n_layers", 0),
        ("hidden_size", 0),
        ("activation", None),
        ("threshold", -1.0),
        ("threshold", 1.0),
        ("residual_weight", 1.1),
        ("drop_prob", -0.1),
        ("norm_eps", 0.0),
    ],
)
def test_graphs4mergru_invalid(name, value):
    error = (
        f"{name} must be a positive integer"
        if value == 0 and isinstance(value, int)
        else name
    )
    with pytest.raises(ValueError, match=error):
        _model(**{name: value})
