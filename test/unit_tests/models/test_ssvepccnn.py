"""Complex-spectrum SSVEP discrimination and frequency-edge conventions."""

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from braindecode.models import SSVEPCCNN


def test_ssvepccnn_reference():
    """Check DG4BCI's inclusive upper bin, scaling, spatial mixer and head."""
    model = SSVEPCCNN(n_chans=8, n_times=256, sfreq=256, n_outputs=12).double().eval()
    assert sum(p.numel() for p in model.parameters()) == 43308
    x = torch.randn(3, 8, 256, dtype=torch.float64, requires_grad=True)
    z = np.fft.fft(x.detach().numpy(), n=874)[..., 10:120] / 128
    spectrum = torch.from_numpy(np.concatenate((z.real, z.imag), axis=-1))
    # DG4BCI uses 2-D kernels spanning every channel, then ten spectral bins.
    # Nontrivial normalization statistics distinguish ReLU before and after BN.
    expected = spectrum.unsqueeze(1)
    for layer, kernel in (
        (model.spatial, (16, 1, 8, 1)),
        (model.spectral, (16, 16, 1, 10)),
    ):
        conv, norm = layer[:2]
        norm.running_mean.fill_(-0.1)
        norm.running_var.fill_(0.5)
        expected = F.conv2d(expected, conv.weight.view(kernel), conv.bias)
        expected = F.relu((expected + 0.1) / np.sqrt(0.5 + 1e-5))
    logits = model(x)
    torch.testing.assert_close(
        logits,
        F.linear(expected.flatten(1), model.final_layer.weight, model.final_layer.bias),
    )
    torch.testing.assert_close(
        model(x, return_features=True)["features"], expected.flatten(1)
    )
    logits[0].square().sum().backward()
    assert x.grad[0].abs().sum() > 0
    assert torch.count_nonzero(x.grad[1:]) == 0
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )


def test_ssvepccnn_short_band():
    model = SSVEPCCNN(
        n_chans=3,
        n_times=128,
        sfreq=128,
        n_outputs=2,
        start_freq=7.8,
        end_freq=9.1,
        resolution=1,
        kernel_size=4,
        channel_multiplier=3,
        activation=nn.ELU,
        norm_eps=1e-4,
        drop_prob=0.1,
    )
    assert model.final_layer.in_features == 9
    assert model.spectral[1].eps == model.spatial[1].eps == 1e-4
    assert isinstance(model.spatial[2], nn.ELU) and isinstance(
        model.spectral[2], nn.ELU
    )
    assert model.spatial[3].p == model.spectral[3].p == 0.1
    # Exactly one output coordinate and one trial require frozen batch statistics.
    assert model(torch.randn(1, 3, 128)).shape == (1, 2)
    assert model.spectral[1].training


@pytest.mark.parametrize(
    "key,value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 0),
        ("n_times", 438),
        ("sfreq", float("inf")),
        ("sfreq", 60),
        ("start_freq", -1),
        ("end_freq", 2),
        ("start_freq", 34.99),
        ("resolution", 0),
        ("resolution", float("nan")),
        ("kernel_size", 221),
        ("kernel_size", 0),
        ("channel_multiplier", 0),
        ("norm_eps", 0),
        ("activation", None),
        ("drop_prob", 1.1),
    ],
)
def test_ssvepccnn_bounds(key, value):
    message = "start_freq < end_freq" if key == "end_freq" else key
    with pytest.raises(ValueError, match=message):
        SSVEPCCNN(
            **{"n_chans": 3, "n_outputs": 2, "n_times": 128, "sfreq": 128, key: value}
        )


def test_ssvepccnn_odd_nyquist():
    """An odd FFT ends just below Nyquist. Retain the last positive bin."""
    model = SSVEPCCNN(
        n_chans=2, n_outputs=2, n_times=128, sfreq=250, end_freq=125
    ).eval()
    x = torch.randn(2, 2, 128)
    z = np.fft.rfft(x.numpy(), n=853)[..., 10:]
    seen = []
    with model.spatial.register_forward_pre_hook(lambda _, args: seen.append(args[0])):
        model(x)
    expected = np.concatenate([z.real, z.imag], axis=-1) / 64
    np.testing.assert_allclose(seen[0].numpy(), expected, atol=1e-6)
