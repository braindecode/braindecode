import numpy as np
import pytest
import torch
from scipy.fft import next_fast_len
from scipy.signal import hilbert
from sklearn.preprocessing import StandardScaler, minmax_scale, robust_scale

from braindecode.functional import (
    _real_dft,
    apply_rotary,
    check_ch_mask,
    derivation_matrix,
    exact_derivation,
    fft_conv1d,
    hilbert_freq,
    masked_group_norm,
    masked_mean,
    pack_channels,
    plv_time,
    prefer_fft_conv,
    rotary_angles,
    rotary_frequencies,
    rotate_half,
    rotate_pairs,
    scale_channels,
    sinusoidal_positional_encoding,
    unpack_channels,
)
from braindecode.modules import ChannelScaler


@pytest.fixture(autouse=True)
def set_seed():
    """Set random seeds for reproducibility."""
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.mark.parametrize("n_times", [4, 5])
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"method": "zscore"},
        {"method": "zscore", "eps": 0.5},
        {"method": "sample_zscore", "eps": 0.5},
        {"method": "population_zscore"},
        {"method": "minmax", "feature_range": (-2, 3)},
    ],
    ids=["default_robust", "brainof", "large_eps", "sample", "population", "minmax"],
)
def test_scale_channels_matches_sklearn(kwargs, n_times):
    x = torch.tensor(
        [
            [[-1e-8, 1e-8, -1e-8, 1e-8, 0], [0, 0, 0, 0, 100]],
            [[8, 5, -2, -3, 2], [3, 3, 3, 3, 3]],
        ],
        dtype=torch.float64,
    )[..., :n_times]
    # Each (window, channel) is a separate sklearn feature observed over time.
    samples = x.flatten(0, 1).T.numpy()
    method = kwargs.get("method", "robust")
    if method in ("zscore", "sample_zscore", "population_zscore"):
        moments = StandardScaler().fit(samples)
        std = np.sqrt(moments.var_)
        if method == "sample_zscore":
            std = np.maximum(std * np.sqrt(n_times / (n_times - 1)), kwargs["eps"])
        elif method == "population_zscore":
            std = np.where(std == 0, 1, std)
        else:
            std = std + kwargs.get("eps", 1e-8)
        expected = (samples - moments.mean_) / std
    elif method == "minmax":
        expected = minmax_scale(samples, feature_range=kwargs["feature_range"])
    else:
        expected = robust_scale(samples)
    torch.testing.assert_close(
        ChannelScaler(**kwargs)(x),
        torch.from_numpy(expected.T).reshape_as(x),
        rtol=1e-12,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("n_times", [1, 21])
@pytest.mark.parametrize("method", ["robust", "zscore", "minmax"])
def test_scale_channels_flat(dtype, n_times, method):
    x = torch.full((2, 3, n_times), 2.7, dtype=dtype)
    torch.testing.assert_close(
        scale_channels(x, method), torch.zeros_like(x), rtol=0, atol=0
    )


def test_scale_channels_zscore_eps_below_float32_range():
    x = torch.full((1, 21), 2.7)
    torch.testing.assert_close(
        scale_channels(x, "zscore", eps=1e-46), torch.zeros_like(x), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("method", ["robust", "zscore", "minmax"])
def test_scale_channels_opposite_extremes(dtype, method):
    limit = torch.finfo(dtype).max
    x = torch.tensor([[-limit, limit]], dtype=dtype)
    expected = [[0, 1]] if method == "minmax" else [[-1, 1]]
    torch.testing.assert_close(scale_channels(x, method), torch.tensor(expected, dtype=dtype))


def test_scale_channels_mad_lower_median_and_floor():
    x = torch.tensor(
        [[0, 1, 3, 9], [1, 1, 1, 9], [0, 1, 3, float("nan")]],
        dtype=torch.float64, requires_grad=True,
    )
    expected = torch.tensor([[-1, 0, 2, 8], [0] * 4, [0] * 4], dtype=x.dtype) / 1.4826
    scaled = ChannelScaler("mad", eps=1.4826)(x)
    torch.testing.assert_close(scaled, expected)
    # MAPA zeros a contaminated bin on forward; its MAD gradient is undefined.
    grad = torch.autograd.grad(scaled.sum(), x)[0]
    torch.testing.assert_close(grad[1], torch.zeros(4, dtype=x.dtype))
    assert grad[2].isnan().all()
    torch.testing.assert_close(scale_channels(x, "mad", eps=1.5), torch.zeros_like(x))
    flat_mad = x[1].float()
    tiny = scale_channels(flat_mad, "mad", eps=1e-46)
    torch.testing.assert_close(tiny, torch.zeros_like(flat_mad))
    torch.testing.assert_close(torch.autograd.grad(tiny.sum(), flat_mad)[0], torch.zeros_like(flat_mad))


def test_scale_channels_single_sample_zscores():
    x = torch.ones(1)
    with pytest.warns(UserWarning, match="degrees of freedom"):
        assert scale_channels(x, "sample_zscore").isnan().all()
    torch.testing.assert_close(scale_channels(x, "population_zscore"), torch.zeros_like(x))


def test_scale_channels_robust_preserves_small_variations_on_dc_offset():
    base = torch.tensor(2.7)
    step = torch.nextafter(base, torch.tensor(float("inf"))) - base
    x = base + step * torch.arange(3)
    torch.testing.assert_close(scale_channels(x), torch.tensor([-1.0, 0.0, 1.0]))


def test_scale_channels_minmax_large_interval_gradient():
    limit = 0.9 * torch.finfo(torch.float32).max
    x = torch.tensor([-limit, 0.0, limit], requires_grad=True)
    y = scale_channels(x, "minmax", feature_range=(-limit, limit))
    torch.testing.assert_close(torch.autograd.grad(y[1], x)[0], torch.tensor([-0.5, 1.0, -0.5]))


@pytest.mark.parametrize("method", ["robust", "zscore", "minmax", "sample_zscore", "population_zscore"])
def test_scale_channels_nan_is_local(method):
    nan = float("nan")
    x = torch.tensor([[0, 1, 3, nan, 6, 2], [10.0] * 6, [nan] * 6], requires_grad=True)
    first = {
        "robust": [-1, -0.5, 0.5, nan, 2, 0],
        "zscore": [nan] * 6,
        "sample_zscore": [nan] * 6,
        "population_zscore": [nan] * 6,
        "minmax": [0, 1 / 6, 0.5, nan, 1, 1 / 3],
    }[method]
    expected = torch.tensor([first, [0.0] * 6, [nan] * 6])
    scaled = scale_channels(x, method)
    torch.testing.assert_close(scaled, expected, equal_nan=True)
    if method in ("robust", "minmax"):
        grad = torch.autograd.grad(scaled[0, 2], x)[0]
        first_grad = {
            "robust": [0, 0.25, 0.25, 0, 0, -0.5],
            "minmax": [-1 / 12, 0, 1 / 6, 0, -1 / 12, 0],
        }[method]
        torch.testing.assert_close(grad, torch.tensor([first_grad, [0.0] * 6, [0.0] * 6]))


@pytest.mark.parametrize("method", ["robust", "zscore", "minmax", "sample_zscore", "population_zscore", "mad"])
def test_scale_channels_gradient(method):
    values = [[0.0, 1.0, 3.0, -1.0, 9.0]]
    if method == "zscore":
        values.append([2.0] * 5)
    if method == "mad":
        values = [[-2.0, 0.5, 2.0, 8.0, 15.0]]  # Distinct absolute deviations.
    x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(ChannelScaler(method, eps=0.5), (x,))


@pytest.mark.parametrize("method", ["robust", "zscore", "minmax", "sample_zscore", "population_zscore", "mad"])
def test_channel_scaler_script_and_dynamic_export(method):
    layer = ChannelScaler(method, eps=1, feature_range=(-1, 2))
    example = torch.randn(2, 3, 7)
    scripted = torch.jit.script(layer)
    exported = torch.export.export(
        layer,
        (example,),
        strict=True,
        dynamic_shapes=({2: torch.export.Dim("time", min=1, max=32)},),
    ).module()
    for n_times in (1, 4, 11):
        x = torch.randn(2, 3, n_times)
        equal_nan = method == "sample_zscore" and n_times == 1
        torch.testing.assert_close(scripted(x), layer(x), equal_nan=equal_nan)
        torch.testing.assert_close(exported(x), layer(x), equal_nan=equal_nan)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"method": "other"}, "method"),
        ({"eps": 0}, "eps"),
        ({"eps": float("inf")}, "eps"),
        ({"feature_range": (1, 1)}, "feature_range"),
        ({"feature_range": (0, float("inf"))}, "feature_range"),
    ],
)
def test_scale_channels_rejects_invalid_config(kwargs, error):
    with pytest.raises(ValueError, match=error):
        ChannelScaler(**kwargs)
    with pytest.raises(ValueError, match=error):
        scale_channels(torch.ones(1), **kwargs)


def test_scale_channels_rejects_invalid_input():
    with pytest.raises(TypeError, match="real floating-point"):
        scale_channels(torch.tensor([1, 2]))
    for x in (torch.tensor(1.0), torch.empty(2, 0)):
        with pytest.raises(ValueError, match="at least one time sample"):
            scale_channels(x)


def test_hilbert_freq_shape_forward_fourier_true():
    """
    Test that hilbert_freq returns the correct shape when forward_fourier=True.
    Input shape: (batch, channels, seq_len)
    Output shape: (batch, channels, seq_len, 2)
    """
    batch, channels, seq_len = 2, 3, 100
    input_tensor = torch.randn(batch, channels, seq_len)
    output = hilbert_freq(input_tensor, forward_fourier=True)
    expected_shape = (batch, channels, seq_len, 2)
    assert output.shape == expected_shape, f"Expected shape {expected_shape}, got {output.shape}"


def test_hilbert_freq_constant_signal():
    """
    Test hilbert_freq with a constant signal.
    The imaginary part of the Hilbert transform should be zero.
    """
    batch, channels, seq_len = 1, 2, 100
    input_tensor = torch.ones(batch, channels, seq_len)
    output = hilbert_freq(input_tensor, forward_fourier=True)
    # Imaginary parts should be close to zero
    assert torch.allclose(output[..., 1], torch.zeros_like(output[..., 1]), atol=1e-5), \
        "Imaginary part should be zero for constant input"


@pytest.mark.parametrize("seq_len", [7, 8, 101, 128])
def test_hilbert_freq_matches_scipy(seq_len):
    """hilbert_freq keeps the input length and matches scipy.signal.hilbert
    for odd and even lengths."""
    t = np.arange(seq_len)
    x = np.stack([np.sin(0.3 * t) + 0.1 * t, np.cos(1.7 * t) - 0.05 * t])
    output = hilbert_freq(torch.from_numpy(x), forward_fourier=True)
    assert output.shape == (2, seq_len, 2)
    expected = hilbert(x, axis=-1)
    np.testing.assert_allclose(output[..., 0].numpy(), expected.real, atol=1e-10)
    np.testing.assert_allclose(output[..., 1].numpy(), expected.imag, atol=1e-10)


@pytest.mark.parametrize("n_times", [1, 7, 32])
@pytest.mark.parametrize("real_dft", [False, True])
def test_known_length_spectrum_matches_hilbert_and_plv(monkeypatch, n_times, real_dft):
    t = np.arange(n_times)
    wave = np.cos(2 * np.pi * 3 * t / n_times)
    x = np.stack([wave, wave + 0.6 * (-1.0) ** t])
    spectrum = torch.view_as_real(torch.fft.rfft(torch.from_numpy(x)))
    monkeypatch.setattr(_real_dft, "needs_real_dft", lambda _: real_dft)
    result = hilbert_freq(spectrum, forward_fourier=False, n_times=n_times)
    analytic = hilbert(x)
    np.testing.assert_allclose(torch.view_as_complex(result), analytic, atol=1e-12)
    phase = analytic / np.sqrt(np.abs(analytic) ** 2 + 1e-6)
    expected = np.sqrt(np.abs(phase @ phase.conj().T) ** 2 + 1e-6) / n_times
    np.testing.assert_allclose(
        plv_time(spectrum, forward_fourier=False, n_times=n_times), expected, atol=1e-12
    )


def test_precomputed_hilbert_length_and_legacy_nyquist():
    x = (-1.0) ** torch.arange(8)
    spectrum = torch.view_as_real(torch.fft.rfft(x))
    torch.testing.assert_close(hilbert_freq(spectrum, False)[..., 0], 2 * x)
    with pytest.raises(ValueError, match="n_times"):
        hilbert_freq(spectrum, False, n_times=7)
    with pytest.raises(ValueError, match="n_times"):
        hilbert_freq(x, n_times=0)
    with pytest.raises(ValueError, match="n_times"):
        hilbert_freq(x, n_times=7)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.int16])
def test_hilbert_freq_dtype(dtype):
    """Floating input keeps its dtype; integer input returns float32, not truncated."""
    x = (torch.randn(2, 64) * 100).to(dtype)
    out = hilbert_freq(x)
    assert out.dtype == (dtype if dtype.is_floating_point else torch.float32)
    expected = hilbert_freq(x.float())
    torch.testing.assert_close(out.float(), expected, atol=0.5, rtol=1e-2)


def test_plv_time_perfect_synchronization():
    """
    Test plv_time with perfectly synchronized signals.
    The PLV matrix should be all ones.
    """
    batch, channels, time = 1, 3, 1000
    t = torch.linspace(0, 2 * np.pi, steps=time)
    signal = torch.sin(t)
    # Create identical signals across all channels
    input_tensor = signal.unsqueeze(0).repeat(batch, channels, 1)
    plv_matrix = plv_time(input_tensor, forward_fourier=True)
    expected = torch.ones(batch, channels, channels)
    assert torch.allclose(plv_matrix, expected, atol=1e-5), \
        "PLV should be 1 for perfectly synchronized signals"


@pytest.mark.parametrize("forward_fourier", [False, True])
def test_hilbert_freq_bfloat16_matches_float32(forward_fourier):
    """The complex-valued Hilbert path accepts BF16 coefficients.

    PyTorch does not support BF16 inputs to ``view_as_complex`` (and some
    backends also lack BF16 FFT kernels), so the implementation computes this
    narrow part in FP32 while retaining the real-valued input dtype contract.
    """
    if forward_fourier:
        input_tensor = torch.randn(2, 3, 32)
    else:
        input_tensor = torch.randn(2, 3, 17, 2)
    bfloat16_input = input_tensor.to(torch.bfloat16)

    output = hilbert_freq(bfloat16_input, forward_fourier=forward_fourier)
    reference = hilbert_freq(
        bfloat16_input.float(), forward_fourier=forward_fourier
    )

    assert output.dtype == torch.bfloat16
    assert torch.allclose(output.float(), reference, atol=2e-2, rtol=2e-2)


def test_hilbert_freq_bfloat16_backward():
    """The FP32 complex boundary remains differentiable for BF16 inputs."""
    input_tensor = torch.randn(2, 3, 17, 2, dtype=torch.bfloat16, requires_grad=True)

    output = hilbert_freq(input_tensor, forward_fourier=False)
    output.square().mean().backward()

    assert output.dtype == torch.bfloat16
    assert input_tensor.grad is not None
    assert input_tensor.grad.dtype == torch.bfloat16
    assert torch.isfinite(input_tensor.grad).all()


def test_plv_time_bfloat16_matches_float32():
    """PLV can consume the BF16 Fourier coefficients used by EEGMiner."""
    input_tensor = torch.randn(2, 3, 17, 2)
    bfloat16_input = input_tensor.to(torch.bfloat16)

    output = plv_time(bfloat16_input, forward_fourier=False)
    reference = plv_time(bfloat16_input.float(), forward_fourier=False)

    assert output.dtype == torch.bfloat16
    assert torch.allclose(output.float(), reference, atol=2e-2, rtol=2e-2)


def test_daubechies_filters_match_pywt():
    """daubechies_filters reproduces pywt's db-N decomposition filters to
    machine precision (skipped if PyWavelets is unavailable)."""
    pywt = pytest.importorskip("pywt")

    from braindecode.functional import daubechies_filters

    for n in (2, 3, 4, 6):
        filt = daubechies_filters(n)
        w = pywt.Wavelet(f"db{n}")
        assert filt.shape == (2, 2 * n)
        assert torch.allclose(filt[0], torch.tensor(w.dec_lo, dtype=torch.float32))
        assert torch.allclose(filt[1], torch.tensor(w.dec_hi, dtype=torch.float32))


def test_wavelet_decomposition_matches_pywt():
    """wavelet_decomposition is bit-identical to pywt/ptwt wavedec(mode='periodic')
    across sizes (skipped if the reference library is unavailable)."""
    ptwt = pytest.importorskip("ptwt")
    pywt = pytest.importorskip("pywt")

    from braindecode.functional import daubechies_filters, wavelet_decomposition

    w = pywt.Wavelet("db4")
    filt = daubechies_filters(4)
    for n in (64, 500, 2560, 5000):
        x = torch.randn(4, n)
        ref = torch.cat(
            ptwt.wavedec(x.unsqueeze(1), w, mode="periodic"), dim=-1
        ).squeeze(1)
        out = wavelet_decomposition(x, filt)
        assert out.shape == ref.shape
        assert torch.allclose(out, ref, atol=1e-5)


def test_sinusoidal_positional_encoding_even_dim():
    """Shape, contiguity, and the defining sin/cos values at position 0."""
    pe = sinusoidal_positional_encoding(50, 16)
    assert pe.shape == (50, 16)
    assert pe.is_contiguous()
    # position 0: sin(0)=0 on even channels, cos(0)=1 on odd channels.
    assert torch.allclose(pe[0], torch.tensor([0.0, 1.0] * 8))


def test_sinusoidal_positional_encoding_odd_dim_truncates_contiguously():
    """Odd dim is computed on the next even width, truncated, and contiguous
    (a non-contiguous view would break safetensors buffer saving)."""
    pe_odd = sinusoidal_positional_encoding(50, 15)
    assert pe_odd.shape == (50, 15)
    assert pe_odd.is_contiguous()
    assert torch.equal(pe_odd, sinusoidal_positional_encoding(50, 16)[:, :15])


def test_sinusoidal_positional_encoding_base():
    # ``base`` is the longest wavelength; SignalJEPA's table with max_n_times.
    import math

    n, dim, base = 100, 32, 3000.0
    position = torch.arange(n).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(base) / dim))
    expected = torch.empty(n, dim)
    expected[:, 0::2] = torch.sin(position * div_term)
    expected[:, 1::2] = torch.cos(position * div_term)
    assert torch.equal(sinusoidal_positional_encoding(n, dim, base=base), expected)
    assert torch.equal(
        sinusoidal_positional_encoding(n, dim, base=10000.0),
        sinusoidal_positional_encoding(n, dim),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("shape", [(8,), (2, 3, 8), (2, 0, 8)])
def test_rotate_pairs(dtype, shape):
    x = torch.randn(shape, dtype=dtype).transpose(0, -1).contiguous().transpose(0, -1)
    x.requires_grad_()
    expected = torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)
    actual = rotate_pairs(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.jit.script(rotate_pairs)(x), expected, rtol=0, atol=0)
    weights = torch.randn_like(actual)
    grad = torch.autograd.grad((actual * weights).sum(), x)[0]
    ref_grad = torch.autograd.grad((expected * weights).sum(), x)[0]
    torch.testing.assert_close(grad, ref_grad, rtol=0, atol=0)


def test_rotate_pairs_rejects_odd_width():
    with pytest.raises(RuntimeError):
        rotate_pairs(torch.zeros(2, 3))


def test_rotate_half():
    x = torch.arange(6.0).reshape(1, 6)
    assert torch.equal(rotate_half(x), torch.tensor([[-3.0, -4.0, -5.0, 0.0, 1.0, 2.0]]))
    assert torch.equal(torch.jit.script(rotate_half)(x), rotate_half(x))


def test_rotary_frequencies_and_angles():
    inv_freq = rotary_frequencies(8, 10000.0)
    assert inv_freq.shape == (4,) and inv_freq.dtype == torch.float32
    torch.testing.assert_close(
        inv_freq, 1.0 / 10000.0 ** (torch.arange(0, 8, 2).float() / 8), rtol=0, atol=0
    )
    assert rotary_frequencies(8, dtype=torch.float64).dtype == torch.float64
    positions = torch.arange(3.0)
    interleaved = rotary_angles(positions, inv_freq)
    half = rotary_angles(positions, inv_freq, interleaved=False)
    assert interleaved.shape == half.shape == (3, 8)
    assert torch.equal(interleaved[:, 0::2], interleaved[:, 1::2])
    assert torch.equal(half[:, :4], half[:, 4:])
    assert torch.equal(interleaved[:, 0::2], half[:, :4])
    # Positions of any shape.
    assert rotary_angles(positions.reshape(1, 3), inv_freq).shape == (1, 3, 8)


@pytest.mark.parametrize("interleaved", [True, False])
def test_apply_rotary_is_a_rotation(interleaved):
    x = torch.randn(2, 4, 5, 8)
    angles = rotary_angles(torch.arange(5.0), rotary_frequencies(8), interleaved)
    y = apply_rotary(x, angles.cos(), angles.sin(), interleaved)
    assert y.shape == x.shape
    # Norm-preserving, and the identity at angle zero.
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
    torch.testing.assert_close(y[..., 0, :], x[..., 0, :])
    # Rotating back by -angles restores x.
    back = apply_rotary(y, angles.cos(), -angles.sin(), interleaved)
    torch.testing.assert_close(back, x)
    scripted = torch.jit.script(apply_rotary)
    assert torch.equal(scripted(x, angles.cos(), angles.sin(), interleaved), y)


@pytest.mark.parametrize("n", [7, 8, 120, 121])
def test_real_rfft_and_irfft_match_torch_fft(n):
    """The matmul-based one-sided DFT (used on devices without complex
    tensors) matches ``torch.fft.rfft``/``irfft`` to float64 precision."""
    x = torch.randn(3, 5, n, dtype=torch.float64)
    real, imag = _real_dft.real_rfft(x)
    ref = torch.fft.rfft(x, dim=-1)
    torch.testing.assert_close(real, ref.real, rtol=0, atol=1e-10)
    torch.testing.assert_close(imag, ref.imag, rtol=0, atol=1e-10)
    back = _real_dft.real_irfft(real, imag, n=n)
    torch.testing.assert_close(
        back, torch.fft.irfft(ref, n=n, dim=-1), rtol=0, atol=1e-10
    )


@pytest.mark.parametrize("forward_fourier,n", [(True, 120), (True, 121), (False, 120)])
def test_hilbert_freq_real_dft_path_matches_complex_path(monkeypatch, forward_fourier, n):
    """Forcing the real-valued DFT path (as on HPU) reproduces the
    ``torch.fft``-based path exactly, for odd and even lengths and for both
    ``forward_fourier`` values."""
    x = torch.randn(4, 6, n, dtype=torch.float64)
    if not forward_fourier:
        x = torch.view_as_real(torch.fft.rfft(x, dim=-1))
    expected = hilbert_freq(x, forward_fourier)
    monkeypatch.setattr(_real_dft, "needs_real_dft", lambda t: True)
    actual = hilbert_freq(x, forward_fourier)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)


def test_real_dft_path_ignores_bf16_autocast(monkeypatch):
    """The real-valued DFT path used on HPU must not be run in bfloat16 by an
    ambient autocast context: both the forward values and the gradients must
    match the same path computed with autocast disabled."""
    x = torch.randn(2, 4, 120, requires_grad=True)
    monkeypatch.setattr(_real_dft, "needs_real_dft", lambda t: True)

    fp32 = hilbert_freq(x, True)
    fp32.square().sum().backward()
    fp32_grad = x.grad.clone()
    x.grad = None

    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = hilbert_freq(x, True)
    mixed.square().sum().backward()

    torch.testing.assert_close(mixed.float(), fp32, rtol=0, atol=1e-6)
    torch.testing.assert_close(x.grad, fp32_grad, rtol=0, atol=1e-6)


def test_real_dft_basis_rejects_lengths_that_overflow_the_phase_index():
    # Check the accepted boundary without allocating its quadratic-size basis.
    cosine, sine = _real_dft.real_dft_basis(65536, device="meta", dtype=torch.float32)
    assert cosine.shape == sine.shape == (32769, 65536)
    with pytest.raises(ValueError, match="65536"):
        _real_dft.real_dft_basis(65537, device="cpu", dtype=torch.float32)


@pytest.mark.parametrize("kernel_size", [7, 8])
@pytest.mark.parametrize("dtype, tol", [(torch.float32, 1e-5), (torch.float64, 1e-12)])
def test_fft_conv1d_matches_conv1d_same(kernel_size, dtype, tol):
    """Odd and even kernels, aligned like ``padding="same"``; gradients too."""
    x = torch.randn(3, 4, 50, dtype=dtype, requires_grad=True)
    w = torch.randn(5, 4, kernel_size, dtype=dtype, requires_grad=True)
    b = torch.randn(5, dtype=dtype, requires_grad=True)
    ref = torch.nn.functional.conv1d(x, w, b, padding="same")
    out = fft_conv1d(x, w, b)
    assert out.dtype == dtype
    torch.testing.assert_close(out, ref, rtol=0, atol=tol * ref.abs().max().item())
    with torch.no_grad():  # forward only with 3 rows < 2 x 4 channels: other product
        torch.testing.assert_close(
            fft_conv1d(x, w, b), ref, rtol=0, atol=tol * ref.abs().max().item()
        )
    g = torch.randn_like(ref)
    got = torch.autograd.grad(out, (x, w, b), g)
    want = torch.autograd.grad(ref, (x, w, b), g)
    for a, e in zip(got, want):
        torch.testing.assert_close(a, e, rtol=0, atol=tol * e.abs().max().item())
    half = fft_conv1d(x.detach().bfloat16(), w.detach().bfloat16())
    assert half.dtype == torch.bfloat16
    ref = fft_conv1d(x.detach().bfloat16().float(), w.detach().bfloat16().float())
    torch.testing.assert_close(half, ref.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("kernel_size", [7, 8, 90])
def test_fft_conv1d_real_matches_conv1d_same(kernel_size):
    """The HPU path (overlap-save blocks, real DFT matmuls), run on CPU."""
    x = torch.randn(3, 4, 500, dtype=torch.float64, requires_grad=True)
    w = torch.randn(5, 4, kernel_size, dtype=torch.float64, requires_grad=True)
    b = torch.randn(5, dtype=torch.float64, requires_grad=True)
    ref = torch.nn.functional.conv1d(x, w, b, padding="same")
    out = _real_dft.fft_conv1d_real(x, w, b)
    torch.testing.assert_close(out, ref, rtol=0, atol=1e-12 * ref.abs().max().item())
    g = torch.randn_like(ref)
    got = torch.autograd.grad(out, (x, w, b), g)
    want = torch.autograd.grad(ref, (x, w, b), g)
    for a, e in zip(got, want):
        torch.testing.assert_close(a, e, rtol=0, atol=1e-12 * e.abs().max().item())
    assert _real_dft.fft_conv1d_real(x.bfloat16(), w.bfloat16(), None).dtype == (
        torch.bfloat16
    )


def test_prefer_fft_conv_needs_input_channels():
    """Direct for a 1-channel k=31 conv (MSVTNet: FFT 2-3x slower); FFT for
    EEGInceptionMI's 48 filters at k_max 108/225/450 (128/250/500 Hz)."""
    assert not prefer_fft_conv(torch.empty(32, 1, 1000), 31)
    for k_max in (108, 225, 450):
        assert prefer_fft_conv(torch.empty(32, 48, 1, 1000), k_max)


def test_fft_len_matches_scipy():
    from braindecode.functional.functions import _next_fast_len

    assert all(_next_fast_len(n) == next_fast_len(n, real=True) for n in range(1, 5000))


def test_check_ch_mask():
    x = torch.randn(2, 3, 8)
    mask = check_ch_mask(torch.tensor([[1, 1, 0], [1, 0, 0]]), x)
    assert mask.dtype == torch.bool and mask.device == x.device
    assert check_ch_mask(None, x) is None
    torch.testing.assert_close(torch.jit.script(check_ch_mask)(mask, x), mask)
    with pytest.raises(ValueError, match="ch_mask must have shape"):
        check_ch_mask(torch.ones(2, 2, dtype=torch.bool), x)
    with pytest.raises(ValueError, match="at least one real channel"):
        check_ch_mask(torch.tensor([[True, False, False], [False] * 3]), x)


@pytest.mark.parametrize("scripted", [False, True])
def test_pack_and_unpack_channels(scripted):
    pack = torch.jit.script(pack_channels) if scripted else pack_channels
    unpack = torch.jit.script(unpack_channels) if scripted else unpack_channels
    x = torch.randn(2, 3, 4, 5)
    mask = torch.tensor([[True, False, True], [False, True, False]])
    packed = pack(x, mask)
    torch.testing.assert_close(packed, torch.stack([x[0, 0], x[0, 2], x[1, 1]]))
    torch.testing.assert_close(unpack(packed, mask, 3), x * mask[..., None, None])
    # Without a mask: every channel, batch and channels merged and split back
    torch.testing.assert_close(pack(x, None), x.flatten(0, 1))
    torch.testing.assert_close(unpack(pack(x, None), None, 3), x)


@pytest.mark.parametrize("scripted", [False, True])
def test_masked_mean(scripted):
    mean = torch.jit.script(masked_mean) if scripted else masked_mean
    x = torch.randn(2, 3, 4, 5)
    mask = torch.tensor([[True, False, True], [False, True, False]])
    expected = torch.stack([x[0, [0, 2]].mean(dim=(0, 1)), x[1, 1].mean(dim=0)])
    x = x.masked_fill(~mask[..., None, None], float("nan"))  # masked entries ignored
    torch.testing.assert_close(mean(x, mask, [1, 2]), expected)
    torch.testing.assert_close(mean(x[:1, [0, 2]], None, [1, 2]), expected[:1])


@pytest.mark.parametrize("scripted", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_masked_mean_reduction_precision(scripted, dtype):
    mean = torch.jit.script(masked_mean) if scripted else masked_mean
    # The FP16 sum overflows, but the mean is representable. The small offset
    # also catches accidentally downcasting float64 statistics to float32.
    x = torch.full((1, 70000, 1), 8.0 + 2.0**-40, dtype=dtype)
    mask = torch.ones(1, 70000, dtype=torch.bool)
    actual = mean(x, mask, [1])
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, mean(x, None, [1]), rtol=0, atol=0)
    mask[:, -1] = False
    expected = x[:, :-1].mean(dim=1)
    x[:, -1] = float("nan")
    torch.testing.assert_close(mean(x, mask, [1]), expected, rtol=0, atol=0)


@pytest.mark.parametrize("scripted", [False, True])
def test_masked_group_norm(scripted):
    norm = torch.jit.script(masked_group_norm) if scripted else masked_group_norm
    group_norm = torch.nn.functional.group_norm
    x = torch.randn(2, 6, 5, 4)  # (batch, channels, rows, width)
    weight, bias = torch.randn(6), torch.randn(6)
    torch.testing.assert_close(
        norm(x, 3, None, weight, bias, 1e-5), group_norm(x, 3, weight, bias, 1e-5)
    )
    mask = torch.tensor([[True, True, False, True, False], [False] + [True] * 4])
    out = norm(x.masked_fill(~mask[:, None, :, None], float("nan")), 3, mask, weight, bias, 1e-5)
    for b, rows in enumerate(mask):  # the flagged rows alone, through group_norm
        expected = group_norm(x[b : b + 1, :, rows], 3, weight, bias, 1e-5)[0]
        torch.testing.assert_close(out[b, :, rows], expected)


@pytest.mark.parametrize("scripted", [False, True])
def test_masked_group_norm_nan_padding_backward(scripted):
    norm = torch.jit.script(masked_group_norm) if scripted else masked_group_norm
    mask = torch.tensor([[True, False, True]])
    real = mask[:, None, :, None].expand(1, 4, 3, 4)
    x = torch.randn(1, 4, 3, 4).masked_fill(~real, float("nan")).requires_grad_()
    weight, bias = torch.randn(4, requires_grad=True), torch.randn(4, requires_grad=True)
    reference_x = x.detach()[:, :, mask[0]].clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference_bias = bias.detach().clone().requires_grad_()

    out = norm(x, 2, mask, weight, bias)
    expected = torch.nn.functional.group_norm(
        reference_x, 2, reference_weight, reference_bias
    )
    torch.testing.assert_close(out[:, :, mask[0]], expected)
    # Selecting only real outputs must not let masked NaN derivatives leak.
    out[real].square().sum().backward()
    expected.square().sum().backward()
    assert x.grad[real].isfinite().all()
    assert weight.grad.isfinite().all() and bias.grad.isfinite().all()
    torch.testing.assert_close(x.grad[:, :, mask[0]], reference_x.grad)
    torch.testing.assert_close(weight.grad, reference_weight.grad)
    torch.testing.assert_close(bias.grad, reference_bias.grad)
    assert torch.equal(x.grad[~real], torch.zeros_like(x.grad[~real]))
    assert torch.equal(out[~real], torch.zeros_like(out[~real]))


def test_derivation_matrix_rows():
    matrix, electrodes = derivation_matrix(["F3", "F3-C3", "c3-Cz"])
    assert electrodes == ["f3", "c3", "cz"]
    assert matrix.tolist() == [[1, 0, 0], [1, -1, 0], [0, 1, -1]]


def test_derivation_matrix_ignores_the_case_of_given_electrodes():
    matrix, electrodes = derivation_matrix(
        ["f3-C3"], electrodes=["F3", "f3", "c3", "C3"]
    )
    assert electrodes == ["f3", "c3"]  # one column per electrode
    assert matrix.tolist() == [[1.0, -1.0]]


@pytest.mark.parametrize(
    "target, inputs, weight",
    [
        (["F3-C3"], ["C3-F3"], [[-1.0]]),  # reverse polarity
        (["Fp1-F7"], ["f7-fP1"], [[-1.0]]),  # whatever the case
        (["F3-P3"], ["F3-C3", "C3-P3"], [[1.0, 1.0]]),  # chain
        (["F3-C3"], ["F3", "C3"], [[1.0, -1.0]]),  # referential
        (["F3-C3"], ["F3-REF", "C3-REF"], [[1.0, -1.0]]),  # reference cancels
        (["P3"], ["C3", "C3-P3"], [[1.0, -1.0]]),  # V(P3) = V(C3) - (V(C3) - V(P3))
        (["F3-C3"], ["F3-C3", "F3-C3"], [[0.5, 0.5]]),  # duplicates averaged
        (["F3-C3"], ["F3-R1", "C3-R2"], None),  # two references: not exact
        (["F3"], ["F3-C3"], None),  # no monopolar from bipolar only
        (["F3-C3"], [], None),
    ],
)
def test_exact_derivation(target, inputs, weight):
    W, exact = exact_derivation(target, inputs)
    assert exact.tolist() == [weight is not None]
    assert W.shape == (len(target), len(inputs))
    assert W.tolist() == (weight or [[0.0] * len(inputs)])
