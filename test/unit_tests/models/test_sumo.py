"""Regression tests for SUMO sample alignment and postprocessing."""

import pytest
import torch
from torch import nn

from braindecode.models import SUMO


def test_sumo_reference():
    """dslaborg/sumo 1f1a61c1 dense scores and input derivative for a 19-sample window."""
    model = SUMO(n_chans=1, n_outputs=2, n_filters=2).double().eval()
    with torch.no_grad():
        # Signed input and asymmetric kernels expose the extra pad on the right.
        for i, p in enumerate(model.parameters()):
            if p.ndim > 1:
                a = torch.arange(p.numel(), dtype=p.dtype).view_as(p)
                p.copy_((1 + torch.sin(0.7 * a + i)) / p[0].numel())
            else:
                p.fill_(1.0 if i % 4 == 2 else 0.1)
        model.final_layer[0].bias[0] = -10
    x = (
        torch.sin(torch.arange(19, dtype=torch.float64) * 1.3)
        .view(1, 1, -1)
        .requires_grad_()
    )
    raw = model(x, smooth=False)
    expected = x.new_tensor(
        [
            0.71350220552,
            0.71845345984,
            0.72041121169,
            0.72216222159,
            0.72300550001,
            0.72462613910,
            0.72559514710,
            0.72636082508,
            0.72574953298,
            0.72501744734,
            0.72384165453,
            0.72268552779,
            0.72071364328,
            0.71844060708,
            0.71444241011,
            0.70974143081,
            0.70304095431,
            0.69593962830,
            0.68709671680,
        ]
    )
    torch.testing.assert_close(
        raw,
        torch.stack([torch.zeros_like(expected), expected])[None],
        atol=1e-9,
        rtol=0,
    )
    raw.sum().backward()
    torch.testing.assert_close(
        x.grad[0, 0, ::6],
        x.new_tensor([0.10444469980, 0.26620044432, 0.28203326665, 0.17772782520]),
        atol=1e-9,
        rtol=0,
    )


@pytest.mark.parametrize("training", [False, True])
def test_sumo_smoothing(training):
    """One impulse contributes at t-21 through t+20, including zero-padded edges."""
    model = SUMO(n_chans=1, n_outputs=2, n_filters=2).train(training)
    impulse = torch.zeros(2, 2, 64)
    impulse[:, 0, 32] = 42
    impulse[:, 1, 0] = 42
    model.final_layer.register_forward_hook(lambda *_: impulse)
    x = torch.randn(2, 1, 64)
    expected = torch.zeros_like(impulse)
    expected[:, 0, 11:53] = 1
    expected[:, 1, :21] = 1
    torch.testing.assert_close(model(x), impulse if training else expected)
    torch.testing.assert_close(
        model(x, smooth=training), expected if training else impulse
    )


@pytest.mark.parametrize("length", [6, 7, 16, 17, 63])
def test_sumo_sample_alignment(length):
    """A single trial must train even with one sample at the bottleneck."""
    model = SUMO(n_chans=1, n_outputs=3, n_filters=2, moving_avg_size=3)
    x = torch.randn(1, 1, length)
    assert model(x).shape == (1, 3, length)


@pytest.mark.parametrize(
    "key,value",
    [
        ("n_chans", 2),
        ("n_outputs", 0),
        ("n_times", 5),
        ("sfreq", 128),
        ("n_filters", 0),
        ("pools", ()),
        ("pools", (0, 3)),
        ("pools", (2, 1.5)),
        ("kernel_size", 0),
        ("dilation", 0),
        ("moving_avg_size", 0),
        ("drop_prob", 1.1),
        ("activation", nn.ReLU()),
    ],
)
def test_sumo_validates_settings(key, value):
    with pytest.raises(ValueError, match=key):
        SUMO(**(dict(n_chans=1, n_outputs=2) | {key: value}))


def test_sumo_pool_schedule():
    """Pooling by nine needs four input samples to reflect at most three per side."""
    model = SUMO(
        n_chans=1, n_outputs=2, n_filters=2, pools=(3, 3), moving_avg_size=1
    ).eval()
    with pytest.raises(ValueError, match="at least 4"):
        model(torch.zeros(1, 1, 3))
    x = torch.randn(2, 1, 4)
    ramp = torch.arange(16, dtype=x.dtype).view(2, 2, 4)
    model.final_layer.register_forward_hook(lambda *_: ramp)
    torch.testing.assert_close(model(x), ramp)
