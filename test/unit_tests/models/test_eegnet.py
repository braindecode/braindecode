# License: BSD (3-clause)
import copy
from functools import partial

import pytest
import torch
from torch import nn

from braindecode.models import EEGNet, eegnet


def _model(kernel_length=64, n_chans=16, **kwargs):
    torch.manual_seed(0)
    return EEGNet(
        n_chans=n_chans,
        n_outputs=2,
        n_times=200,
        kernel_length=kernel_length,
        drop_prob=0.0,
        final_layer_with_constraint=True,
        **kwargs,
    ).double()


def _spy_spatial_first(calls, original, *args):
    calls.append(args)
    return original(*args)


def _count_fast_steps(monkeypatch):
    """Record the calls of the fast path, which still runs."""
    calls = []
    monkeypatch.setattr(
        eegnet,
        "_spatial_first",
        partial(_spy_spatial_first, calls, eegnet._spatial_first),
    )
    return calls


@pytest.mark.parametrize("kernel_length", [64, 65, 300])
def test_large_training_step_is_the_layers_in_order(monkeypatch, kernel_length):
    calls = _count_fast_steps(monkeypatch)
    a = _model(kernel_length)
    nn.init.normal_(a.bnorm_temporal.weight)
    nn.init.normal_(a.bnorm_temporal.bias)
    b = copy.deepcopy(a)
    x = 3.0 + torch.randn(41, 16, 200, dtype=torch.float64)
    for _ in range(2):
        a.zero_grad()
        b.zero_grad()
        out, ref = a(x), nn.Sequential.forward(b, x)
        torch.testing.assert_close(out, ref)
        out.square().sum().backward()
        ref.square().sum().backward()
        for (name, pa), pb in zip(a.named_parameters(), b.parameters()):
            torch.testing.assert_close(pa.grad, pb.grad, msg=name)
        for (name, ba), bb in zip(a.named_buffers(), b.buffers()):
            torch.testing.assert_close(ba, bb, msg=name)
    assert len(calls) == 2


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.eval(),
        lambda m: m.bnorm_temporal.eval(),
        lambda m: m.conv_temporal.register_forward_hook(lambda *args: None),
        lambda m: m.bnorm_temporal.register_full_backward_hook(lambda *args: None),
        lambda m: nn.utils.weight_norm(m.conv_temporal),
        lambda m: setattr(m, "conv_temporal", nn.Sequential(m.conv_temporal)),
        lambda m: setattr(m, "conv_spatial", nn.Sequential(m.conv_spatial)),
        lambda m: setattr(m, "bnorm_temporal", nn.GroupNorm(8, 8).double()),
    ],
    ids=[
        "eval",
        "frozen-norm",
        "forward-hook",
        "backward-hook",
        "weight-norm-pre-hook",
        "wrapped-temporal",
        "wrapped-spatial",
        "other-norm",
    ],
)
def test_replaced_or_hooked_layers_run_as_they_are(monkeypatch, change):
    calls = _count_fast_steps(monkeypatch)
    model = _model()
    x = torch.randn(41, 16, 200, dtype=torch.float64)
    model(x)
    assert len(calls) == 1
    change(model)
    model(x)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "batch, n_chans", [(40, 16), (60, 15)], ids=["small-input", "few-channels"]
)
def test_layers_run_as_they_are_when_faster(monkeypatch, batch, n_chans):
    calls = _count_fast_steps(monkeypatch)
    _model(n_chans=n_chans)(torch.randn(batch, n_chans, 200, dtype=torch.float64))
    assert not calls


def test_large_training_step_without_affine_batch_norm():
    model = _model(batch_norm_affine=False)
    x = torch.randn(41, 16, 200, dtype=torch.float64)
    ref = nn.Sequential.forward(copy.deepcopy(model), x)
    torch.testing.assert_close(model(x), ref, rtol=0, atol=0)
