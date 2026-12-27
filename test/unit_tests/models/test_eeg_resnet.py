"""SenuaLab interictal discharge classifiers."""

import pytest
import torch
from torch import nn

from braindecode.models import EEGResNetAttention, EEGResNetTransformer


@pytest.mark.parametrize(
    "cls,expected",
    [
        (EEGResNetAttention, [0.31866285, 0.3427406]),
        (EEGResNetTransformer, [0.15573081, 2.035034]),
    ],
)
@torch.no_grad()
def test_eegresnet_reference(cls, expected):
    """SenuaLab 150006a with fixed weights, including four positions for five tokens."""
    model = cls(n_outputs=2, n_chans=3, n_times=73).eval()
    for p in model.parameters():
        if p.ndim > 1:
            seq = torch.arange(p.numel()).reshape_as(p)
            p.copy_(torch.sin(seq.square() % 127 * 0.67) * 0.03)
    x = torch.sin(torch.arange(3 * 73).reshape(1, 3, 73) * 0.28)
    torch.testing.assert_close(model(x), torch.tensor([expected]), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("cls", [EEGResNetAttention, EEGResNetTransformer])
@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("n_chans", 0, "positive integers"),
        ("n_outputs", 0, "positive integers"),
        ("widths", (), "positive integers"),
        ("depths", (0, 2, 2, 2), "positive integers"),
        ("strides", (1, 2, 2, 0), "positive integers"),
        ("depths", (2,), "equal length"),
        ("kernel_sizes", (), "positive integers"),
        ("kernel_sizes", (1, 3, 5), "divide"),
        ("kernel_sizes", (2,), "odd"),
        ("pool_size", 0, "positive integers"),
        ("kernel_length", 0, "positive integers"),
        ("kernel_length", 2, "odd"),
        ("reduction", 0, "positive integers"),
        ("reduction", 65, "exceed"),
        ("num_heads", 0, "positive integers"),
        ("num_heads", 3, "divide"),
        ("drop_prob", 1.0, "must be in"),
        ("init_std", 0.0, "positive"),
        ("activation", nn.ReLU(), "class"),
    ],
)
def test_eegresnet_invalid(cls, key, value, reason):
    with pytest.raises(ValueError, match=rf"{key}.*{reason}"):
        cls(**{"n_outputs": 2, "n_chans": 3, "n_times": 73, key: value})


@pytest.mark.parametrize("key", ["num_layers", "dim_feedforward"])
def test_eegresnet_transformer_invalid(key):
    with pytest.raises(ValueError, match=rf"{key}.*positive integers"):
        EEGResNetTransformer(n_outputs=2, n_chans=3, n_times=73, **{key: 0})


@pytest.mark.parametrize("cls", [EEGResNetAttention, EEGResNetTransformer])
def test_eegresnet_short_window(cls):
    with pytest.raises(ValueError, match="at least 2 time samples"):
        cls(n_outputs=2, n_chans=3, n_times=1)


def test_eegresnet_transformer_scalar_norm():
    with pytest.raises(ValueError, match="widths"):
        EEGResNetTransformer(
            n_outputs=2,
            n_chans=3,
            n_times=73,
            widths=(1,),
            depths=(1,),
            strides=(1,),
            kernel_sizes=(3,),
            num_heads=1,
            reduction=1,
        )


@pytest.mark.parametrize("cls", [EEGResNetAttention, EEGResNetTransformer])
def test_eegresnet_short_singleton(cls):
    model = cls(n_outputs=2, n_chans=3, n_times=2)
    x = torch.randn(1, 3, 2, requires_grad=True)
    model(x).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert model.backbone[-1].main[1].num_batches_tracked == 0
    model = cls(n_outputs=2, n_chans=3, n_times=18)
    model(torch.randn(1, 3, 18))
    assert model.backbone[-1].main[1].num_batches_tracked == 1


def test_eegresnet_minimum_transformer_width():
    torch.manual_seed(9)
    model = EEGResNetTransformer(
        n_outputs=1,
        n_chans=3,
        n_times=73,
        widths=(2,),
        depths=(1,),
        strides=(1,),
        kernel_sizes=(3,),
        num_heads=1,
        reduction=1,
    ).eval()
    x = torch.randn(4, 3, 73, requires_grad=True)
    model(x).sum().backward()
    assert x.grad.abs().max() > 0
