"""Tests for the Tsinalis sleep stager."""

import pytest
import torch

from braindecode.models import TsinalisCNN


def test_tsinalis_receptive_field():
    # Route the last sample of each convolution to a single hidden unit.
    # Increasing inputs make both max pools pick their rightmost sample.
    model = TsinalisCNN(
        n_chans=1, n_outputs=1, n_times=640, sfreq=100, n_filters=(1, 1), fc_size=1
    ).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.conv1[0].weight[..., -1] = 1
        model.conv2[0].weight[..., -1] = 1
        model.classifier[1].weight[0] = torch.tensor([1, 2, 4])
        model.classifier[4].weight.fill_(2)
        model.final_layer.weight.fill_(-1)

    ramp = torch.arange(1.0, 641.0)
    x = torch.stack([ramp, -ramp]).unsqueeze(1)
    # The receptive field is 599 samples and the effective stride is 20.
    expected = -2 * (599 + 2 * 619 + 4 * 639)
    torch.testing.assert_close(model(x), torch.tensor([[expected], [0.0]]))


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_filters", (True, 1)),
        ("pool_strides", (True, 2)),
        ("kernel_seconds", float("inf")),
        ("kernel_seconds", float("nan")),
        ("kernel_size", True),
        ("n_filters", (1,)),
        ("pool_sizes", (0, 10)),
        ("pool_strides", (10, 0)),
        ("kernel_seconds", 0.001),
        ("kernel_size", 0),
        ("fc_size", 0),
        ("drop_prob", -0.1),
        ("activation", None),
        ("n_times", 598),
    ],
)
def test_tsinalis_invalid_config(name, value):
    kwargs = dict(n_chans=1, n_outputs=5, n_times=599, sfreq=100)
    with pytest.raises(ValueError, match=name):
        TsinalisCNN(**{**kwargs, name: value})
