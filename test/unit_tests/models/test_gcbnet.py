"""GCB-Net's feature ordering and multiscale classifier."""

import pytest
import torch

from braindecode import models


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
