"""Check the sleep models' common 100 Hz spectral representation."""

import numpy as np
import pytest
import torch
from scipy.signal import spectrogram

from braindecode.modules._sleep_spectrum import _SleepSpectrum
from test.unit_tests.models._onnx import check_onnx, requires_onnx_export


@pytest.mark.parametrize("n_fft", [200, 256])
def test_sleep_spectrum_matches_scipy(n_fft):
    # Separate epochs before sliding the window, including for noncontiguous input.
    raw = np.random.default_rng(9).normal(size=(2, 6000, 3)).transpose(0, 2, 1)
    epochs = raw.reshape(2, 3, 2, 3000)
    _, _, psd = spectrogram(
        epochs, fs=100, window="hamming", nperseg=200, noverlap=100, nfft=n_fft
    )
    expected = 10 * np.log10(psd + np.finfo(np.float32).eps)
    x = torch.from_numpy(raw).requires_grad_()
    y = _SleepSpectrum(n_fft=n_fft)(x)
    torch.testing.assert_close(
        y, torch.from_numpy(expected.transpose(0, 2, 1, 4, 3)), atol=1e-9, rtol=0
    )
    y[:, 0, 1].sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[:, 1, :3000].abs().sum() > 0
    assert torch.count_nonzero(x.grad[..., 3000:]) == 0
    assert torch.count_nonzero(x.grad[:, (0, 2)]) == 0


@pytest.mark.parametrize("n_fft", [198, 201, 256.0])
def test_sleep_invalid_fft(n_fft):
    with pytest.raises(ValueError, match="n_fft"):
        _SleepSpectrum(n_fft=n_fft)


@pytest.mark.parametrize("n_times", [0, 2999, 3001])
def test_sleep_incomplete_epoch(n_times):
    with pytest.raises(ValueError, match="3000"):
        _SleepSpectrum(n_fft=256)(torch.zeros(2, 1, n_times))


def test_sleep_silence():
    x = torch.zeros(1, 1, 3000, requires_grad=True)
    y = _SleepSpectrum(n_fft=256)(x)
    torch.testing.assert_close(
        y, torch.full_like(y, 10 * np.log10(np.finfo(np.float32).eps))
    )
    y.sum().backward()
    assert torch.count_nonzero(x.grad) == 0


@requires_onnx_export
def test_sleep_spectrum_onnx():
    """An exported HammingWindow operator can change the taper coefficients."""

    x = torch.randn(1, 1, 3000)
    check_onnx(_SleepSpectrum(n_fft=256), x)


def test_sleep_meta_reload():
    """The one-sided density scale must survive empty materialization."""
    model = _SleepSpectrum(n_fft=256)
    with torch.device("meta"):
        blank = _SleepSpectrum(n_fft=256)
    blank.to_empty(device="cpu")
    blank.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(1, 1, 3000)
    torch.testing.assert_close(blank(x), model(x), atol=0, rtol=0)
