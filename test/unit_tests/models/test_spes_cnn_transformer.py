"""Behaviour of the SPES response set classifier."""

import pytest
import torch
from torch import nn

from braindecode.models import SPESCNNTransformer


def test_spes_response_order():
    """The same set of responses in any order gives the same electrode logit."""
    torch.manual_seed(5)
    model = SPESCNNTransformer(
        n_outputs=1, noise_std=0.1, max_channel_dropout=0.5
    ).eval()
    x = torch.randn(2, 4, 65)
    mask = torch.tensor([[True, False, True, True], [False, True, True, False]])
    x[~mask] = torch.nan
    order = [3, 2, 0, 1]
    torch.testing.assert_close(
        model(x, ch_mask=mask), model(x[:, order], ch_mask=mask[:, order])
    )


@pytest.mark.parametrize("padded", [False, True])
def test_spes_response_dropout(padded):
    """Training drops responses but retains a real one for each electrode."""
    torch.manual_seed(0)
    model = SPESCNNTransformer(
        n_outputs=1,
        drop_prob=0.0,
        max_channel_dropout=0.95,
        widths=(4, 4),
        strides=(2, 1),
        kernel_sizes=(3,),
    )
    x = torch.randn(16, 4, 17, requires_grad=True)
    mask = torch.ones(16, 4, dtype=torch.bool)
    if padded:
        mask[:, 0] = False
        mask[:8, 2:] = False
    model(x, ch_mask=mask if padded else None).sum().backward()
    active = x.grad.abs().sum(-1) > 0
    assert active.any(1).all()
    assert active.sum() < mask.sum()
    if padded:
        assert not active[~mask].any()


def test_spes_noise():
    """Training augmentation breaks ties between identical input waveforms."""
    torch.manual_seed(0)
    model = SPESCNNTransformer(n_outputs=1, drop_prob=0.0, noise_std=0.1)
    logits = model(torch.zeros(2, 1, 64))
    assert not torch.allclose(logits[0], logits[1])


@pytest.mark.parametrize(
    "name,value,reason",
    [
        ("n_outputs", 0, "positive integers"),
        ("widths", (), "positive integers"),
        ("widths", (8, 0, 4, 4), "positive integers"),
        ("strides", (2,), "match in length"),
        ("strides", (4, 2, 2, 0), "positive integers"),
        ("kernel_sizes", (), "positive integers"),
        ("kernel_sizes", (0,), "positive integers"),
        ("kernel_sizes", (2,), "odd"),
        ("embedding_dim", 0, "positive integers"),
        ("embedding_dim", 1, "at least 2"),
        ("num_layers", 0, "positive integers"),
        ("num_heads", 0, "positive integers"),
        ("num_heads", 3, "divide"),
        ("dim_feedforward", 0, "positive integers"),
        ("activation", nn.ELU(), "class"),
        ("drop_prob", 1.0, "in "),
        ("cls_std", 0.0, "positive"),
        ("noise_std", -0.1, "nonnegative"),
        ("max_channel_dropout", 1.0, "in "),
    ],
)
def test_spes_invalid_config(name, value, reason):
    with pytest.raises(ValueError, match=rf"{name}.*{reason}"):
        SPESCNNTransformer(**{"n_outputs": 1, name: value})


@torch.no_grad()
def test_spes_pyhealth_logits():
    """Logits from PyHealth e8b572a at deterministic weights, independent of initialization."""
    model = SPESCNNTransformer(n_outputs=1).eval()
    for p in model.parameters():
        seq = torch.arange(p.numel()).reshape_as(p)
        p.copy_(torch.sin(seq.square() % 127 * 0.67) * (0.25 if p.ndim > 1 else 1.0))
    x = torch.sin(torch.arange(2 * 3 * 97).reshape(2, 3, 97) * 0.28) * 3
    valid = torch.tensor([[True, True, False], [False, True, False]])
    expected = torch.tensor([[1.5375124], [1.5381285]])
    torch.testing.assert_close(model(x, ch_mask=valid), expected)


def test_spes_short_singleton():
    model = SPESCNNTransformer(n_outputs=1)
    x = torch.randn(1, 3, 17, requires_grad=True)
    model(x, ch_mask=torch.tensor([[False, True, False]])).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert model.branches[0][-1].main[1].num_batches_tracked == 0
    model(torch.randn(1, 1, 33))
    assert model.branches[0][-1].main[1].num_batches_tracked == 1


def test_spes_zero_samples():
    with pytest.raises(ValueError, match="at least 1 time"):
        SPESCNNTransformer(n_outputs=1, n_times=0)


def test_spes_minimum_embedding_dim():
    torch.manual_seed(5)
    model = SPESCNNTransformer(
        n_outputs=1, n_chans=3, n_times=73, embedding_dim=2, num_heads=1
    ).eval()
    x = torch.randn(4, 3, 73, requires_grad=True)
    model(x).sum().backward()
    assert x.grad.abs().max() > 0
