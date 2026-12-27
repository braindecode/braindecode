"""Behavior specific to the STAnet auditory spatial attention decoder."""

import math

import pytest
import torch
from torch import nn

from braindecode.models import STAnet


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 3),
        ("n_spatial_filters", 0),
        ("spatial_hidden_size", 0),
        ("n_filters", 0),
        ("kernel_length", 0),
        ("pool_length", 0),
        ("attention_size", 0),
        ("activation", None),
        ("activation", nn.ELU()),
        ("drop_prob", -0.1),
        ("drop_prob", 1),
        ("batch_norm_eps", 0),
        ("batch_norm_momentum", -0.1),
        ("batch_norm_momentum", 1.1),
    ],
)
def test_stanet_invalid_configuration(name, value):
    kwargs = dict(n_chans=2, n_times=4, n_outputs=3)
    kwargs[name] = value
    with pytest.raises(ValueError, match=name):
        STAnet(**kwargs)


def test_stanet_minimum_window():
    model = STAnet(n_chans=2, n_times=4, n_outputs=3)
    assert model(torch.ones(1, 2, 4)).shape == (1, 3)


def test_stanet_time_normalization():
    """Normalize across three keys using the original six-sample scale."""
    model = (
        STAnet(
            n_chans=1,
            n_times=6,
            n_outputs=1,
            n_spatial_filters=2,
            spatial_hidden_size=1,
            n_filters=1,
            kernel_length=1,
            pool_length=2,
            attention_size=1,
            activation=nn.Identity,
            drop_prob=0,
            batch_norm_eps=3,
        )
        .double()
        .eval()
    )
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1)
        model.spatial_filters.weight[1].zero_()
        model.query[1].weight.neg_()
        model.final_layer.weight[0, 1].neg_()
    # Each pair normalizes to -1, 0 or 1. Spatial
    # gains are 3, 3 and 4. The temporal kernel adds a unit bias.
    h = [math.tanh(a) for a in (-2, 1, 5)]
    scores = [[math.exp((k + 1) * (1 - q) / math.sqrt(6)) for q in h] for k in h]
    sums = [sum(col) for col in zip(*scores)]
    expected = 1 + sum(
        (a - b + c) * math.tanh(v + 1) / s
        for (a, b, c), v, s in zip(zip(*scores), h, sums)
    )
    x = torch.tensor([[[-4.0, -4.0, -2.0, -2.0, 0.0, 0.0]]], dtype=torch.float64)
    torch.testing.assert_close(model(x).item(), expected, rtol=0, atol=1e-10)


def test_stanet_minimum_window_before_snapping():
    """A near miss still needs a complete pooling window."""
    model = STAnet(n_chans=2, n_times=6, n_outputs=2, pool_length=6)
    with pytest.raises(ValueError, match="at least 6"):
        model(torch.ones(1, 2, 5))
