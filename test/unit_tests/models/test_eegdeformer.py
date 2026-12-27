"""Offline checks for EEG-Deformer on short EEG windows."""

import math

import pytest
import torch

from braindecode import models


@pytest.mark.parametrize(
    "heads, expected",
    [(1, [-2.233094511100, -1.858094511100]), (2, [-2.204398182885, -1.829398182885])],
)
def test_eegdeformer_reference_logits(heads, expected):
    """Detect branch swaps, reversed summaries and projection of a matching single head."""
    # EEG-FM-Compass 08526700, Model_Deformer.py, CPU float64. The eight-value
    # pattern restarts at each split of the reference's packed QKV.
    model = (
        models.EEGDeformer(
            n_chans=2,
            n_times=19,
            n_outputs=2,
            kernel_size=3,
            n_filters=2,
            depth=2,
            n_heads=heads,
            head_dim=2,
            mlp_dim=4,
        )
        .double()
        .eval()
    )
    with torch.no_grad():
        for weight in model.parameters():
            values = torch.arange(weight.numel()).reshape(weight.shape)
            weight.copy_(((values * 3 + 2) % 8 - 3.5) / 8)
    x = torch.linspace(-1, 1, 38, dtype=torch.float64).reshape(1, 2, 19)
    torch.testing.assert_close(model(x), x.new_tensor([expected]), atol=1e-9, rtol=0)


def test_eegdeformer_silent_filter():
    """An exactly silent filter contributes the specified log power floor."""
    model = models.EEGDeformer(
        n_chans=1,
        n_times=9,
        n_outputs=2,
        n_filters=2,
        depth=1,
        pool_size=3,
        log_eps=1e-4,
    ).eval()
    with torch.no_grad():
        for weight in model.parameters():
            weight.zero_()
    x = torch.zeros(1, 1, 9, requires_grad=True)
    features = model(x, return_features=True)["features"]
    floor = math.log(1e-4)
    torch.testing.assert_close(features, x.new_tensor([[0.0, 0.0, floor, floor]]))
    features.sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("activation", None),
        ("activation_mlp", torch.nn.ELU()),
        ("n_filters", 0),
        ("kernel_size", 0),
        ("kernel_size", 2),
        ("depth", 0),
        ("pool_size", 1),
        ("n_heads", 0),
        ("head_dim", 0),
        ("mlp_dim", 0),
        ("max_norm", 0),
        ("norm_eps", 0),
        ("log_eps", 0),
        ("drop_prob", -0.1),
        ("drop_prob", 1.0),
        ("drop_prob", 1.1),
        ("n_times", 31),
    ],
)
def test_eegdeformer_rejects_invalid_configuration(name, value):
    """Reject invalid geometry and numerical bounds before computing activations."""
    params = dict(n_chans=2, n_times=32, n_outputs=2)
    params[name] = value
    with pytest.raises(ValueError, match=name):
        models.EEGDeformer(**params)


def test_eegdeformer_minimum_window_before_snapping():
    """One sample below the pool limit must be rejected before length snapping."""
    model = models.EEGDeformer(n_chans=2, n_times=32, n_outputs=2)
    with pytest.raises(ValueError, match="at least 32"):
        model(torch.ones(1, 2, 31))
