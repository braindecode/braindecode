"""Window length and multiscale fusion in EEGWaveNet."""

import pytest
import torch
from torch import nn

from braindecode import models


@pytest.mark.parametrize(
    "kwargs,minimum",
    [
        ({}, 448),
        (dict(n_convs=3), 640),
        (dict(n_scales=2, downsample=3, kernel_size=2), 81),
    ],
)
def test_eegwavenet_shortest_window(kwargs, minimum):
    with pytest.raises(ValueError, match=f"at least {minimum}"):
        models.EEGWaveNet(n_chans=2, n_outputs=3, n_times=minimum - 1, **kwargs)
    model = models.EEGWaveNet(n_chans=2, n_outputs=3, n_times=minimum, **kwargs)
    # One value remains at the coarsest scale, even for a singleton batch.
    assert model(torch.randn(1, 2, minimum)).shape == (1, 3)


@torch.no_grad()
def test_eegwavenet_scale_order_and_means():
    """Sum adjacent pairs and let the head expose the two pooled scales."""
    model = models.EEGWaveNet(
        n_chans=1,
        n_outputs=2,
        n_scales=2,
        n_filters=1,
        kernel_size=1,
        hidden_dim=2,
        feature_dim=2,
    ).eval()
    for layer in model.modules():
        if isinstance(layer, nn.Conv1d):
            layer.weight.fill_(1)
            layer.bias.zero_()
        elif isinstance(layer, nn.BatchNorm1d):
            layer.running_var.fill_(1 - layer.eps)
        elif isinstance(layer, nn.Linear):
            nn.init.eye_(layer.weight)
            layer.bias.zero_()

    x = torch.arange(1, 13).reshape(1, 1, 12) / 100
    # Sums of four samples are .10, .26 and .42. The next scale keeps
    # only the first eight samples because the last group is incomplete.
    torch.testing.assert_close(model(x), torch.tensor([[0.26, 0.36]]).sigmoid())


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_scales", 0),
        ("n_convs", 0),
        ("downsample", 1),
        ("kernel_size", 0),
        ("n_filters", 0),
        ("hidden_dim", 0),
        ("feature_dim", 0),
        ("n_chans", 0),
        ("n_outputs", 0),
        ("activation", None),
        ("drop_prob", -0.1),
        ("drop_prob", 1.0),
    ],
)
def test_eegwavenet_invalid_parameter(name, value):
    with pytest.raises(ValueError, match=name):
        models.EEGWaveNet(**{"n_chans": 2, "n_outputs": 3, name: value})
