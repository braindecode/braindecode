# Authors: heitiane-wcz
# License: BSD (3-clause)

import pytest
import torch

from braindecode.models import ResBiLSTM


def test_resbilstm_forward_shape():
    """A forward pass returns logits of shape (batch, n_outputs)."""
    torch.manual_seed(0)
    model = ResBiLSTM(n_chans=4, n_outputs=5, n_times=256).double()
    model.eval()
    x = torch.randn(2, 4, 256, dtype=torch.float64)
    out = model(x)
    assert out.shape == (2, 5)


def test_resbilstm_m5_defaults():
    """The defaults reproduce the paper M5 configuration."""
    model = ResBiLSTM(n_chans=1, n_outputs=5, n_times=512)
    assert model.block_filters == (128, 128, 256)
    assert model.block_strides == (2, 1, 2)
    assert model.n_rnn_cells == 64
    assert model.n_fc == 128
    assert model.lstm.input_size == 256
    assert model.lstm.hidden_size == 64
    assert model.final_layer[-1].out_features == 5


def test_resbilstm_accepts_multichannel_input():
    """The first residual block generalizes from one to n_chans channels."""
    model = ResBiLSTM(n_chans=22, n_outputs=2, n_times=1000).double()
    model.eval()
    out = model(torch.randn(3, 22, 1000, dtype=torch.float64))
    assert out.shape == (3, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"block_filters": (128, 128), "block_strides": (2, 1, 2)},
        {"block_filters": (0, 128, 256)},
        {"block_strides": (2, 0, 2)},
        {"kernel_size": 4},
        {"n_rnn_cells": 0},
        {"n_fc": 0},
        {"drop_prob": 1.0},
        {"final_drop_prob": -0.1},
    ],
)
def test_resbilstm_rejects_invalid_hyperparameters(kwargs):
    """Invalid configuration is rejected at construction."""
    with pytest.raises(ValueError):
        ResBiLSTM(n_chans=1, n_outputs=2, n_times=512, **kwargs)
