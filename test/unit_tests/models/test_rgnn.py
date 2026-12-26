"""Behavior of RGNN's montage initialization and signed graph filter."""

import numpy as np
import pytest
import torch
from torch import nn

import braindecode.models as models

CHANNELS = [
    {"ch_name": "Fp1", "loc": np.array([0.01, 0.02, 0.03])},
    {"ch_name": "FP2", "loc": np.array([0.02, 0.05, 0.03])},
    {"ch_name": "Cz", "loc": np.array([0.01, 0.02, 0.08])},
]


def _model(chs=CHANNELS[:2], **kwargs):
    model = models.RGNN(
        chs_info=chs, n_times=1, n_outputs=1, n_filters=1, **kwargs
    ).eval()
    with torch.no_grad():
        for layer in (model.projection, model.final_layer):
            layer.weight.fill_(1)
            layer.bias.zero_()
    return model


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, 5 / 3),
        ({"n_steps": 1}, 2.0),
        ({"global_pairs": ()}, 3.0),
        ({"activation": nn.Identity}, 1 / 3),
        ({"drop_prob": 1.0}, 0.0),
    ],
)
def test_rgnn_signed_sum(kwargs, expected):
    # Squared distance 10 cm² gives -1/2 and normalized rows (2, -1)/3
    # and (-1, 2)/3. Two hops send (3, 0) to (5/3, -4/3) before ReLU.
    model = _model(**kwargs)
    if "drop_prob" in kwargs:
        model.train()
    torch.testing.assert_close(
        model(torch.tensor([[[3.0], [0.0]]])), torch.tensor([[expected]])
    )


def test_rgnn_order_and_reset():
    # Fp1-Cz and FP2-Cz have squared distances 25 and 35 cm².
    model = _model(CHANNELS, global_pairs=(("CZ", "fp1"),), distance_scale=7.0)
    expected = torch.tensor([1.0, 0.7, 1.0, -0.72, 0.2, 1.0])
    torch.testing.assert_close(model.edge_weight, expected)
    with torch.no_grad():
        model.edge_weight.zero_()
    model.reset_parameters()
    torch.testing.assert_close(model.edge_weight, expected)


def test_rgnn_isolated_node():
    model = _model(CHANNELS, n_steps=1)
    with torch.no_grad():
        model.edge_weight.copy_(torch.tensor([1.0, -2.0, 2.0, 0.0, 0.0, 0.0]))
    # Absolute degrees (3, 4, 0) give the normalized edge -1/sqrt(3).
    y = model(torch.tensor([[[0.0], [-(3**0.5)], [100.0]]]))
    torch.testing.assert_close(y, torch.ones_like(y))
    y.sum().backward()
    assert model.edge_weight.grad.isfinite().all()
    assert model.edge_weight.grad[1] != 0


@pytest.mark.parametrize(
    "key,bad",
    [
        ("activation", nn.ReLU()),
        ("n_steps", 0.5),
        ("n_times", 0),
        ("n_outputs", 0),
        ("global_pairs", ((0, 1),)),
        ("chs_info", [CHANNELS[0], dict(CHANNELS[1], ch_name=None)]),
        ("n_steps", 0),
        ("n_filters", 0),
        ("distance_scale", 0.0),
        ("distance_scale", float("nan")),
        ("drop_prob", -0.1),
        ("drop_prob", 1.1),
        ("chs_info", CHANNELS[:1]),
        ("chs_info", [CHANNELS[0], dict(CHANNELS[1], ch_name="FP1")]),
        ("chs_info", [CHANNELS[0], {"ch_name": "Cz"}]),
        ("chs_info", [CHANNELS[0], dict(CHANNELS[1], loc=[0, 0, float("nan")])]),
        ("global_pairs", (("Fp1", "Fp1"),)),
        ("global_pairs", (("Fp1", "Cz"),)),
        ("global_pairs", (("Fp1", "FP2"), ("FP2", "Fp1"))),
        ("global_pairs", (("Fp1",),)),
    ],
)
def test_rgnn_invalid(key, bad):
    kwargs = dict(n_outputs=2, n_times=5, chs_info=CHANNELS[:2])
    kwargs[key] = bad
    with pytest.raises(ValueError, match=key):
        models.RGNN(**kwargs)


def test_rgnn_refuses_missing_band():
    model = models.RGNN(chs_info=CHANNELS, n_times=5, n_outputs=2)
    with pytest.raises(ValueError, match="n_times=5"):
        model(torch.zeros(1, 3, 4))
