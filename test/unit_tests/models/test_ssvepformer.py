"""Spectral conventions and class-dependent head of SSVEPformer."""

import numpy as np
import pytest
import torch

from braindecode import models


def test_ssvepformer_spectrum():
    """Expose an off-by-one bin, reversed quadrature or padded-length scaling."""
    model = models.SSVEPformer(n_chans=2, n_outputs=3, n_times=250, sfreq=250).eval()
    time = np.arange(250) / 250
    x = np.stack([np.cos(2 * np.pi * 8 * time), np.sin(2 * np.pi * 12 * time)])[None]
    # DG4BCI selects bins 40 through 319 of a 1250-point transform.
    z = np.fft.fft(x, n=1250)[..., 40:320] / 125
    expected = np.concatenate([z.real, z.imag], axis=-1)
    seen = []
    with model.channel_mixer.register_forward_pre_hook(
        lambda _, args: seen.append(args[0])
    ):
        model(torch.from_numpy(x).float())
    np.testing.assert_allclose(seen[0].numpy(), expected, atol=2e-6)


def test_ssvepformer_rounded_edges_and_head_reset():
    """The rounded endpoints differ by three bins, the rounded width by two."""
    model = models.SSVEPformer(
        n_chans=2,
        n_outputs=2,
        n_times=64,
        sfreq=128,
        resolution=1.0,
        start_freq=8.4,
        end_freq=10.6,
        channel_multiplier=3,
        head_multiplier=4,
        depth=1,
        kernel_size=3,
    ).eval()
    x = torch.randn(1, 2, 64)
    encoded = model(x, return_features=True)["features"]
    assert encoded.shape == (1, 6, 6)
    model.reset_head(3)
    assert model.final_layer[-1].in_features == 12
    torch.testing.assert_close(model(x, return_features=True)["features"], encoded)
    restored = type(model).from_config(model.get_config()).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(x), model(x))


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_outputs", 0),
        ("n_chans", 0),
        ("sfreq", float("inf")),
        ("n_times", 32.5),
        ("activation", None),
        ("depth", 0),
        ("kernel_size", 0),
        ("kernel_size", 2),
        ("channel_multiplier", 0),
        ("head_multiplier", 0),
        ("start_freq", -1.0),
        ("end_freq", 8.0),
        ("end_freq", 65.0),
        ("end_freq", 8.01),
        ("resolution", 0.0),
        ("resolution", 3.0),
        ("drop_prob", -0.1),
        ("final_drop_prob", 1.1),
        ("norm_eps", 0.0),
        ("init_std", 0.0),
    ],
)
def test_ssvepformer_invalid(name, value):
    with pytest.raises(ValueError, match=name):
        models.SSVEPformer(
            **{"n_chans": 2, "n_outputs": 2, "n_times": 64, "sfreq": 128, name: value}
        )


def test_ssvepformer_normalized_width():
    """One hidden value has zero variance for every input."""
    args = dict(n_chans=2, n_times=32, sfreq=128, head_multiplier=1)
    with pytest.raises(ValueError, match="head_multiplier"):
        models.SSVEPformer(n_outputs=1, **args)
    model = models.SSVEPformer(n_outputs=2, **args).eval()
    x = torch.randn(2, 2, 32)
    expected = model(x)
    with pytest.raises(ValueError, match="head_multiplier"):
        model.reset_head(1)
    assert model.n_outputs == 2
    torch.testing.assert_close(model(x), expected)
    headless = models.SSVEPformer(n_outputs=None, **args).eval()
    headless.reset_head(torch.tensor(3))
    assert headless(x).shape == (2, 3)
    model.reset_head(torch.tensor(3))
    assert model(x).shape == (2, 3)
