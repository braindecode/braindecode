"""GCB-Net's feature ordering and multiscale classifier."""

import pytest
import torch

from braindecode import models


def test_gcbnet_graph_learns_after_negative_bias(monkeypatch):
    """A single negative bias draw must not shut off all graph gradients."""
    monkeypatch.setattr(
        torch.nn.init,
        "trunc_normal_",
        lambda tensor, **kw: torch.nn.init.constant_(tensor, -1),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        model = models.GCBNet(n_chans=8, n_times=2, n_outputs=2, n_filters=4).eval()
        model(torch.randn(2, 8, 2)).sum().backward()
        assert model.adjacency.grad.abs().max() > 0


@pytest.mark.parametrize("n_chans", [31, 62])
def test_gcbnet_scales(n_chans):
    # With self-loops alone, L=I/2 and T2(L)=-I/2 at eps=1.
    m = models.GCBNet(
        n_chans=n_chans,
        n_times=1,
        n_outputs=1,
        n_filters=4,
        kernel_size=1,
        degree_eps=1.0,
    ).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.adjacency.copy_(torch.eye(n_chans))
        m.graph_conv.projection.weight[0].copy_(torch.tensor([1.0, 2.0, 2.0]))
        m.residual.weight[0].fill_(2.0)
        m.conv1.weight[0, 0].fill_(2)
        m.conv2.weight[0, 0].fill_(3)
        m.final_layer.weight.fill_(1.0)
    x = torch.arange(1.0, n_chans + 1).view(1, n_chans, 1)
    # Per-electrode feature 3x, pairwise maxima 6x and final 18x.
    expected = 3 * x.sum() + 24 * x[:, 1::2].sum()
    torch.testing.assert_close(m(x).squeeze(), expected)


@pytest.mark.parametrize(
    "key,value",
    [
        ("n_chans", 1),
        ("n_times", 0),
        ("n_outputs", 0),
        ("n_filters", 3),
        ("n_filters", 0),
        ("kernel_size", 2),
        ("kernel_size", 0),
        ("drop_prob", 1.1),
        ("degree_eps", 0.0),
        ("adj_bias_std", 0.0),
        ("activation", torch.nn.ReLU()),
    ],
)
def test_gcbnet_invalid(key, value):
    kw = dict(n_chans=32, n_times=5, n_outputs=3)
    kw[key] = value
    with pytest.raises(ValueError, match=key):
        models.GCBNet(**kw)


def test_gcbnet_missing_band():
    model = models.GCBNet(n_chans=32, n_times=5, n_outputs=3)
    with pytest.raises(ValueError, match="n_times=5"):
        model(torch.ones(1, 32, 4))


def test_gcbnet_broad_order():
    """Two feature groups pass through each enhancement before classification."""
    model = models.GCBNet(
        n_chans=3, n_times=1, n_outputs=1, n_filters=4, broad_shape=(2, 1, 2)
    ).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.broad.features[0].bias.fill_(0.25)
        model.broad.features[1].bias.fill_(-0.5)
        model.broad.enhancements[0].weight.fill_(2)
        model.broad.enhancements[1].weight.fill_(-1)
        model.final_layer.weight.copy_(torch.arange(1.0, 7.0).view(1, 6))
    # Linear groups, then tanh(2 * group), then tanh(-group).
    expected = torch.tensor(
        [0.25, -0.5, 0.46211716, -0.76159416, -0.24491866, 0.46211716]
    )
    logits = model(torch.ones(1, 3, 1))
    torch.testing.assert_close(logits.squeeze(), expected @ torch.arange(1.0, 7.0))


def test_gcbnet_broad_config():
    model = models.GCBNet(
        n_chans=7, n_times=2, n_outputs=3, n_filters=4, broad_shape=(2, 3, 4)
    ).eval()
    restored = models.GCBNet.from_config(model.get_config()).eval()
    restored.load_state_dict(model.state_dict())
    x = torch.randn(2, 7, 2)
    torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)
    model.reset_head(5)
    assert model(x).shape == (2, 5)


@pytest.mark.parametrize(
    "shape", [(1, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0), (True, 1, 1), 1]
)
def test_gcbnet_broad_invalid_shape(shape):
    with pytest.raises(ValueError, match="broad_shape"):
        models.GCBNet(n_chans=32, n_times=5, n_outputs=3, broad_shape=shape)


def test_gcbnet_broad_headless_reset():
    model = models.GCBNet(
        n_chans=7, n_times=2, n_outputs=None, n_filters=4, broad_shape=(2, 3, 4)
    )
    model.reset_parameters()
    assert model(torch.randn(2, 7, 2), return_features=True)["embedding"].shape == (
        2,
        30,
    )
