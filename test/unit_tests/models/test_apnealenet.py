"""ApneaLeNet classifies the centre minute of an ECG feature window."""

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import ApneaLeNet


def test_apnealenet_reference():
    """Wang et al., LeNet.py at 4428b965, fixed weights, before softmax."""
    model = ApneaLeNet(n_chans=2, n_outputs=2, n_times=900).double().eval()
    with torch.no_grad():
        for i, param in enumerate(model.parameters()):
            t = torch.arange(1, param.numel() + 1, dtype=param.dtype)
            param.copy_(0.1 * torch.sin(t * (0.31 + 0.227 * i)).reshape_as(param))
    x = torch.cos(0.019 * torch.arange(3600, dtype=torch.float64))
    x = x.reshape(2, 2, 900).requires_grad_()
    logits = model(x)
    expected = x.new_tensor(
        [[0.101680077121, -0.067883621175], [0.105623028376, -0.071372913108]]
    )
    torch.testing.assert_close(logits, expected, rtol=1e-9, atol=1e-11)
    (gradient,) = torch.autograd.grad(logits[0, 0] - logits[1, 1], x)
    assert gradient.norm().item() == pytest.approx(0.030604010677, rel=1e-9)


def test_apnealenet_numpy_dimensions():
    """Accept counts derived from NumPy labels and signal shapes."""
    model = ApneaLeNet(n_chans=np.int64(2), n_outputs=np.int64(2), n_times=np.int64(57))
    assert model(torch.randn(1, 2, 57)).shape == (1, 2)


def test_apnealenet_custom_window():
    """Two maxima survive a single convolution, with no rectification or dropout."""
    model = ApneaLeNet(
        n_chans=1,
        n_outputs=1,
        n_times=8,
        n_filters=(1,),
        kernel_sizes=(2,),
        strides=(2,),
        pool_sizes=(2,),
        hidden_size=1,
        drop_prob=0.0,
        activation=nn.Identity,
    )
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1.0 if param.ndim > 1 else 0.0)
    # Maxima of the strided pair sums (-3, -7, -11, -15) are -3 and -11.
    x = -torch.arange(1, 9, dtype=torch.float32).reshape(1, 1, 8)
    torch.testing.assert_close(model(x), torch.tensor([[-14.0]]))
    with pytest.raises(ValueError, match="n_times=8"):
        model(x[:, :, :-1])


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 56),
        ("n_times", 57.0),
        ("strides", (True, 2)),
        ("n_filters", ()),
        ("n_filters", (0, 64)),
        ("kernel_sizes", (5,)),
        ("kernel_sizes", (5, 0)),
        ("strides", (0, 2)),
        ("pool_sizes", (3, 0)),
        ("pool_sizes", 3),
        ("hidden_size", 0),
        ("drop_prob", -0.1),
        ("drop_prob", 1.0),
        ("activation", nn.ReLU()),
    ],
)
def test_apnealenet_invalid(name, value):
    kwargs = dict(n_chans=2, n_outputs=2, n_times=57)
    kwargs[name] = value
    with pytest.raises(ValueError, match=name):
        ApneaLeNet(**kwargs)
