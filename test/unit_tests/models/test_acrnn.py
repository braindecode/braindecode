"""Behavior of LibEER's single-window ACRNN."""

import pytest
import torch
from torch import nn

from braindecode.models import ACRNN


@pytest.mark.parametrize(
    "name, value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 118),
        ("attention_size", 0),
        ("n_filters", 0),
        ("kernel_length", 0),
        ("pool_length", 0),
        ("pool_stride", 0),
        ("hidden_size", 0),
        ("drop_prob", -0.1),
        ("drop_prob", 1),
        ("activation", None),
        ("activation", nn.Identity()),
        ("activation", lambda: nn.Identity()),
        ("activation", str),
    ],
)
def test_acrnn_invalid_configuration(name, value):
    kwargs = dict(n_chans=2, n_times=119, n_outputs=3)
    kwargs[name] = value
    pattern = (
        r"needs at least 119 time samples and got n_times=118"
        if name == "n_times"
        else rf"invalid {name}="
    )
    with pytest.raises(ValueError, match=pattern):
        ACRNN(**kwargs)


def test_acrnn_minimum_window():
    model = ACRNN(n_chans=2, n_times=119, n_outputs=3)
    assert model(torch.ones(1, 2, 119)).shape == (1, 3)


def test_acrnn_single_step():
    """Two unequal electrode scores, two pooled positions and two hidden units."""
    model = ACRNN(
        n_chans=2,
        n_times=6,
        n_outputs=1,
        attention_size=1,
        n_filters=1,
        kernel_length=2,
        pool_length=2,
        pool_stride=2,
        hidden_size=2,
        drop_prob=0.0,
        activation=nn.Identity,
    ).double()
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.25)
        model.channel_attention[2].weight[1].neg_()
        model.attention[1].weight[1].neg_()
        model.final_layer.weight[0, 1].neg_()
        model.gates[1].projection.weight[1::2].neg_()
    x = torch.tensor(
        [[[1.0, 3.0, 2.0, -4.0, -2.0, 1.0], [2.0, -3.0, -4.0, -2.0, -1.0, 2.0]]],
        dtype=torch.float64,
    )
    # Pooled values (0.63150642, -0.74479487) give the second layer states
    # (0.20766392, 0.14131212), with attention weight 0.52618989 on the first.
    torch.testing.assert_close(model(x).item(), 0.2605788864682795, atol=1e-10, rtol=0)
    restored = ACRNN.from_config(model.get_config()).double()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)
