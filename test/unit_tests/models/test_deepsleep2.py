"""Sample-level arousal logits and window alignment in DeepSleep 2.0."""

import pytest
import torch

from braindecode.models import DeepSleep2


@pytest.mark.parametrize(
    "linear,logits,gradients",
    [
        (
            True,
            [
                0.135793438789,
                0.134441260377,
                0.137489146621,
                0.137499257327,
                0.141491883132,
                0.148569985945,
            ],
            [
                0.002340160186,
                -0.008332444983,
                -0.031649149489,
                -0.031579217498,
                -0.031603633684,
                -0.020570947391,
            ],
        ),
        (
            False,
            [
                0.136907740560,
                0.142138205038,
                0.136140000402,
                0.136134444698,
                0.140271424885,
                0.150760112193,
            ],
            [
                0.002544771178,
                -0.008412638230,
                -0.031605522701,
                -0.031659722087,
                -0.031552566194,
                -0.020472011455,
            ],
        ),
    ],
)
def test_deepsleep2_reference(linear, logits, gradients):
    """Fonod's architecture_v1.py at df3aabe5, with fixed signed filters."""
    model = (
        DeepSleep2(n_chans=1, n_outputs=1, n_times=16384, linear=linear).double().eval()
    )
    with torch.no_grad():
        for p in model.parameters():
            i = torch.arange(p.numel(), dtype=p.dtype).reshape_as(p)
            if p.ndim == 1:
                p.copy_(0.2 + 0.09 * (i % 5))
            else:
                p.copy_(((i * 13) % 29 - 13.8) / (8 * p[0].numel() ** 0.5))
    x = (
        torch.sin(torch.arange(16384, dtype=torch.float64) / 13)
        .reshape(1, 1, -1)
        .requires_grad_()
    )
    y = model(x)
    steps = [0, 1, 1000, 8192, 15000, 16383]
    torch.testing.assert_close(y[0, 0, steps], x.new_tensor(logits), atol=1e-9, rtol=0)
    (grad,) = torch.autograd.grad(y[0, 0, steps].sum(), x)
    torch.testing.assert_close(
        grad[0, 0, steps], x.new_tensor(gradients), atol=1e-9, rtol=0
    )


def test_deepsleep2_single_window():
    """Keep individual sample targets aligned even with a one-step bottleneck."""
    model = DeepSleep2(
        n_chans=2, n_outputs=3, n_times=8, n_filters=(2, 4), pool_sizes=(2, 4)
    )
    assert model(torch.randn(1, 2, 8)).shape == (1, 3, 8)
    out = model(torch.randn(1, 2, 8), return_features=True)
    torch.testing.assert_close(out["embedding"], out["features"].mean(-1))
    with pytest.raises(ValueError, match="n_times=8"):
        model(torch.randn(1, 2, 9))


@pytest.mark.parametrize(
    "key,value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 0),
        ("n_times", 16385),
        ("n_filters", ()),
        ("n_filters", (1, 2, 3, 0)),
        ("pool_sizes", (2,)),
        ("pool_sizes", (2, 4, 8, 0)),
        ("pool_sizes", (2, 4, 8, 1)),
        ("kernel_size", 2),
        ("kernel_size", 0),
        ("linear", "yes"),
        ("norm_eps", 0),
        ("drop_prob", -0.1),
        ("drop_prob", 1),
        ("activation", torch.nn.ReLU()),
    ],
)
def test_deepsleep2_invalid(key, value):
    params = dict(n_chans=1, n_times=16384, n_outputs=1)
    with pytest.raises(ValueError, match=key):
        DeepSleep2(**{**params, key: value})
