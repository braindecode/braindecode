"""Regression tests for the channel-fused dense network."""

import pytest
import torch

from braindecode.models import CDCN


def _model(**kwargs):
    args = dict(
        n_chans=10, n_times=5, n_outputs=3, growth_rate=3, block_layers=(1, 2, 1)
    )
    return CDCN(**(args | kwargs))


def test_cdcn_reference_logits():
    """LibEER dddff977, both functional dropout sites disabled for inference."""
    model = _model().double().eval()
    with torch.no_grad():
        for w in model.parameters():
            t = torch.arange(w.numel(), dtype=w.dtype).reshape(w.shape)
            w.copy_(
                ((t * 7 + 1) % 13 - 4) / 17
                if w.ndim > 1
                else ((t * 3 + 4) % 11 + 3) / 15
            )
    x = torch.linspace(-1, 1, 100, dtype=torch.double).reshape(2, 10, 5)
    expected = x.new_tensor(
        [
            [7.4081756957700255, 12.667438269991017, 4.578202787571886],
            [7.669319392699629, 13.179870128166524, 4.755323384348781],
        ]
    )
    torch.testing.assert_close(model(x), expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("dense,head", [(0.5, 0.0), (0.0, 0.5)])
def test_cdcn_dropout_modes(dense, head):
    model = _model(dense_drop_prob=dense, drop_prob=head)
    x = torch.randn(8, 10, 5)
    assert not torch.equal(model(x), model(x))
    model.eval()
    torch.testing.assert_close(model(x), model(x), rtol=0, atol=0)


def test_cdcn_singleton():
    model = _model(n_chans=5)
    x = torch.ones(1, 5, 5)
    with pytest.raises(ValueError, match="batch size"):
        model(x)
    model(x.expand(2, -1, -1))
    model.eval()(x)
    _model(n_chans=6)(torch.ones(1, 6, 5))


@pytest.mark.parametrize("features", [4, 6])
def test_cdcn_rejects_feature_mismatch(features):
    with pytest.raises(ValueError, match="n_times=5"):
        _model()(torch.ones(2, 10, features))


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_outputs", 0),
        ("n_times", 0),
        ("n_chans", 1),
        ("growth_rate", 0),
        ("growth_rate", True),
        ("pool_size", 0),
        ("pool_size", 11),
        ("kernel_size", 0),
        ("kernel_size", 2),
        ("block_layers", (1, 1)),
        ("block_layers", (1, 0, 1)),
        ("dense_drop_prob", -0.1),
        ("drop_prob", 1.0),
        ("activation", None),
    ],
)
def test_cdcn_invalid_config(name, value):
    message = (
        "kernel_size=0 must be a positive integer"
        if (name, value) == ("kernel_size", 0)
        else name
    )
    with pytest.raises(ValueError, match=message):
        _model(**{name: value})
