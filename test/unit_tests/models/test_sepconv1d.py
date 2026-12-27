"""Paper geometry, numerical behavior and construction checks for SepConv1D."""

import math

import pytest
import torch

from braindecode import models


@pytest.mark.parametrize(
    "channels, samples, expected",
    [(6, 206, 225), (64, 156, 1361), (64, 240, 1405), (8, 206, 265)],
)
def test_sepconv1d_paper_parameter_counts(channels, samples, expected):
    """Table 4 counts include the single output neuron's bias."""
    model = models.SepConv1D(n_outputs=1, n_chans=channels, n_times=samples)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected


def test_sepconv1d_time_major_logit():
    """Asymmetric filters expose a channel swap or a filter-major flatten."""
    model = models.SepConv1D(
        n_outputs=1,
        n_chans=2,
        n_times=3,
        kernel_size=3,
        stride=2,
        padding=1,
        n_filters=2,
    )
    with torch.no_grad():
        model.depthwise.weight.copy_(torch.tensor([[[1, 2, 0]], [[0, 1, -1]]]))
        model.pointwise.weight.copy_(torch.tensor([[[0.1], [0.2]], [[0.2], [-0.1]]]))
        model.pointwise.bias.copy_(torch.tensor([0.1, -0.1]))
        model.final_layer.weight.copy_(torch.tensor([[1, 2, -1, 3]]))
        model.final_layer.bias.fill_(0.25)
    x = torch.tensor([[[1.0, 2, 3], [4, 5, 6]]])
    # The two depthwise vectors (2, -1) and (8, 6) become (0.1, 0.4) and (2.1, 0.9).
    a, b, c, d = map(math.tanh, [0.1, 0.4, 2.1, 0.9])
    torch.testing.assert_close(model(x), torch.tensor([[a + 2 * b - c + 3 * d + 0.25]]))


@pytest.mark.parametrize(
    "name, value",
    [
        ("n_chans", 0),
        ("n_times", 32.5),
        ("n_outputs", 0),
        ("n_filters", 0),
        ("n_filters", True),
        ("kernel_size", 0),
        ("stride", 0),
        ("padding", -1),
        ("drop_prob", None),
        ("drop_prob", -0.1),
        ("drop_prob", 1.0),
        ("activation", None),
        ("n_times", 7),
    ],
)
def test_sepconv1d_rejects_invalid_geometry_or_layer(name, value):
    kwargs = dict(n_chans=2, n_outputs=1, n_times=8)
    kwargs[name] = value
    with pytest.raises(ValueError, match=name):
        models.SepConv1D(**kwargs)


def test_sepconv1d_rejects_padding_only():
    """The first kernel stops at the epoch boundary and the next starts after it."""
    args = dict(n_chans=2, n_outputs=1, n_times=64, padding=8, kernel_size=8)
    with pytest.raises(ValueError, match="stride"):
        models.SepConv1D(stride=72, **args)
