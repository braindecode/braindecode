"""Signal, segmentation and context checks for SingLEM."""

import pytest
import torch
from torch import nn

from braindecode import models


def _model(**kwargs):
    options = dict(
        n_outputs=2,
        n_chans=2,
        n_times=512,
        sfreq=128,
        d_model=16,
        n_filters=4,
        local_depth=1,
        depth=1,
        projection_dims=(8, 4),
        rep_dim=3,
    )
    return models.SingLEM(**{**options, **kwargs}).eval()


def test_singlem_microvolts_overlap_and_readout():
    model = _model()
    x = torch.arange(1024, dtype=torch.float32).reshape(1, 2, 512)
    captured = []
    with model.cnn.register_forward_pre_hook(lambda _, args: captured.append(args[0])):
        features = model(x, return_features=True)["features"]
    expected = torch.stack(
        [x[:, :, i : i + 128] for i in (0, 96, 192, 288, 384)], dim=2
    )
    torch.testing.assert_close(captured[0], expected.reshape(10, 1, 128) / 100)
    assert features.shape == (1, 2, 5, 3)
    torch.testing.assert_close(model(x), model.final_layer(features.flatten(1)))


def test_singlem_context_and_lead_isolation():
    torch.manual_seed(2026)
    m = _model()
    x = torch.randn(1, 2, 512, requires_grad=True)
    features = m(x, return_features=True)["features"]
    features[0, 0, 0, 0].backward()
    assert x.grad[0, 0, -96:].abs().max() > 0
    assert x.grad[0, 1].abs().max() == 0
    torch.testing.assert_close(
        m(x[:, :1], return_features=True)["features"], features[:, :1]
    )


def test_singlem_complete_tokens_only():
    m = _model()
    x = torch.randn(1, 1, 1664)
    a = m(x[..., :1568], return_features=True)["features"]
    b = m(x[..., :1663], return_features=True)["features"]
    assert a.shape == (1, 1, 16, 3)
    torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="max_tokens"):
        m(x, return_features=True)


def test_singlem_non_default_and_sampling_warning():
    with pytest.warns(UserWarning, match="128 Hz"):
        m = _model(
            n_times=65,
            sfreq=64,
            token_size=32,
            stride=16,
            kernel_sizes=(5, 7),
            context_size=3,
            max_tokens=3,
            activation=nn.ReLU,
        )
    assert m(torch.ones(1, 2, 65), return_features=True)["features"].shape == (
        1,
        2,
        3,
        3,
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 127),
        ("n_times", 1664),
        ("token_size", 0),
        ("stride", 0),
        ("stride", 129),
        ("max_tokens", 0),
        ("n_filters", 0),
        ("kernel_sizes", (3,)),
        ("kernel_sizes", (0, 3)),
        ("kernel_sizes", (3, 2)),
        ("context_size", 2),
        ("context_size", 0),
        ("local_depth", 0),
        ("depth", 0),
        ("local_heads", 0),
        ("local_heads", 3),
        ("num_heads", 0),
        ("num_heads", 3),
        ("d_model", 0),
        ("projection_dims", (0, 4)),
        ("projection_dims", ()),
        ("rep_dim", 0),
        ("expansion", 0),
        ("norm_eps", 0.0),
        ("drop_prob", -0.1),
        ("drop_prob", 1.0),
        ("drop_prob", 1.1),
        ("input_scale", float("nan")),
        ("input_scale", 0.0),
        ("activation", nn.ELU()),
    ],
)
def test_singlem_invalid(name, value):
    # A later shape guard can mention the same parameter.
    error = (
        f"{name} must be a positive integer"
        if isinstance(value, int) and value == 0
        else name
    )
    if name == "kernel_sizes" and value == (0, 3):
        error = "kernel_sizes must contain two positive integers"
    with pytest.raises(ValueError, match=error):
        _model(**{name: value})


@pytest.mark.parametrize("width", ["n_filters", "d_model"])
def test_singlem_rejects_constant_layer_norm(width):
    """Normalizing a single feature erases all input variation."""
    with pytest.raises(ValueError, match=f"{width} must be at least 2"):
        _model(local_heads=1, num_heads=1, **{width: 1})
