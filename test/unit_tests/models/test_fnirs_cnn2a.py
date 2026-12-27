"""CNN2-a pooling and chromophore layout."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from braindecode.models import FNIRSCNN2a


@pytest.mark.parametrize("kernel_size,n_times", [(3, 257), (4, 15)])
def test_fnirs_cnn2a_chromophore_layout(kernel_size, n_times):
    """Match the full-height filters of fNIRSAtlas, including even kernels."""
    model = FNIRSCNN2a(
        n_chans=6,
        n_times=n_times,
        n_outputs=3,
        kernel_size=kernel_size,
        n_filters=4,
        hidden_sizes=(7, 5),
        activation=nn.ELU,
        drop_prob=0.25,
    ).eval()
    x = torch.randn(2, 2, 3, n_times)
    y = x
    for i, (conv, _, _, drop) in enumerate(model.blocks):
        assert drop.p == 0.25
        weight = conv.weight.reshape(4, 2 if i == 0 else 4, -1, kernel_size)
        y = F.conv2d(y, weight, conv.bias, padding=(0, 1))
        y = F.max_pool2d(F.elu(y), (1, 2))
    expected = F.elu(model.dense[0](y.flatten(1)))
    expected = F.elu(model.dense[2](expected))
    features = model(x.flatten(1, 2), return_features=True)["features"]
    assert features.shape == (2, 5)
    torch.testing.assert_close(features, expected)
    torch.testing.assert_close(model(x.flatten(1, 2)), model.final_layer(expected))


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 7),
        ("n_filters", 0),
        ("kernel_size", 0),
        ("pool_size", 0),
        ("hidden_sizes", ()),
        ("hidden_sizes", (0, 1)),
        ("hidden_sizes", (1, 0)),
        ("drop_prob", 1),
        ("activation", nn.ReLU()),
    ],
)
def test_fnirs_cnn2a_invalid_config(name, value):
    kwargs = dict(n_chans=2, n_times=8, n_outputs=2)
    kwargs[name] = value
    with pytest.raises(ValueError, match=name):
        FNIRSCNN2a(**kwargs)
