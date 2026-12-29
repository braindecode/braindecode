# Authors: Robin Schirrmeister <robintibor@gmail.com>
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#
# License: BSD (3-clause)

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import _real_dft


def _is_onnx_export(x: torch.Tensor) -> bool:
    """Restrict PyTorch's process-wide ONNX flag to tensors under capture."""
    if torch.jit.is_scripting():
        return False
    return torch.onnx.is_in_onnx_export() and (
        torch.compiler.is_dynamo_compiling()
        or isinstance(x, torch._subclasses.FakeTensor)
    )


def _lower_median(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Keep the reduced dimension even when ONNX lacks a median operator."""
    if _is_onnx_export(x):
        return x.sort(dim).values.narrow(dim, (x.size(dim) - 1) // 2, 1)
    return x.median(dim=dim, keepdim=True).values


def square(x: torch.Tensor) -> torch.Tensor:
    """Square each element of ``x``."""
    return x * x


def safe_log(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Prevents :math:`log(0)` by using :math:`log(max(x, eps))`."""
    return torch.log(torch.clamp(x, min=eps))


def identity(x: torch.Tensor) -> torch.Tensor:
    """Return ``x`` unchanged."""
    return x


def spectral_input(x: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Prepare ``x`` for an FFT, STFT or eigendecomposition.

    PyTorch has no complex bfloat16 dtype: CPU and MPS FFTs reject
    bfloat16/float16, and Intel Gaudi (HPU) has no complex tensors at all.
    This returns ``x`` in at least float32, moved to the CPU when it lives on
    an HPU; float32/float64 CPU/CUDA inputs are returned as they are. Cast a
    real result back with ``.to(x)`` (the input's dtype and device)::

        spectrum = torch.fft.rfft(spectral_input(x), dim=-1).abs().to(x)

    ``dtype=torch.float64`` asks for float64 instead, for recursions that need
    it; MPS has none, so an MPS input is moved to the CPU.

    Parameters
    ----------
    x : torch.Tensor
        Real input of the spectral operation.
    dtype : torch.dtype, default=torch.float32
        Lowest precision of the result.

    Returns
    -------
    torch.Tensor
        ``x`` in ``promote_types(x.dtype, dtype)``, on the CPU when its device
        cannot hold it.
    """
    if x.device.type == "mps" and dtype == torch.float64:
        x = x.cpu()
    if x.device.type == "hpu":
        x = x.cpu()
    return x.to(torch.promote_types(x.dtype, dtype))


@torch.jit.unused
def _matmul_no_autocast(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=a.device.type, enabled=False):
        return torch.matmul(a, b)


def _spectral_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` in the input dtype: autocast would cast the real views of a
    complex spectrum to bfloat16, which ``view_as_complex`` rejects."""
    if torch.jit.is_scripting():
        return torch.matmul(a, b)
    return _matmul_no_autocast(a, b)


def fft_conv1d(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``F.conv1d(x, weight, bias, padding="same")`` computed with FFTs.

    Equal to the direct convolution up to float rounding: the FFT is long
    enough for a linear (not circular) convolution. Its cost barely grows with
    the kernel size, so it is faster than the direct one for long kernels
    (see :func:`prefer_fft_conv`). float16/bfloat16 inputs are computed in
    float32 (:func:`spectral_input`) and cast back. On Intel Gaudi (HPU, no
    complex dtype) the DFTs are real matmuls over overlapping blocks.

    Parameters
    ----------
    x : torch.Tensor
        Input of shape ``(batch, in_channels, n_times)``.
    weight : torch.Tensor
        Kernels of shape ``(out_channels, in_channels, kernel_size)``.
    bias : torch.Tensor | None
        Bias of shape ``(out_channels,)``.

    Returns
    -------
    torch.Tensor
        Output of shape ``(batch, out_channels, n_times)``, dtype and device of
        ``x``. For an even ``kernel_size`` it is aligned like torch's
        ``padding="same"`` (the extra zero padded on the right).
    """
    if _real_dft.needs_real_dft(x):
        return _real_dft.fft_conv1d_real(x, weight, bias)
    n_times, kernel_size = x.shape[-1], weight.shape[-1]
    # >= n_times + kernel_size - 1 (no circular wrap-around), even and
    # 5-smooth: the fast cases of a real FFT
    n_fft = 2 * _next_fast_len((n_times + kernel_size) // 2)
    xs = spectral_input(x)
    # conv1d is a cross-correlation: a convolution with the flipped kernel
    x_f = torch.fft.rfft(xs, n=n_fft)  # (batch, in, freq)
    w_f = torch.fft.rfft(weight.to(xs).flip(-1), n=n_fft).permute(2, 1, 0)
    # Per frequency (batch, in) @ (in, out) in complex numbers, as one real
    # matmul (a complex one is slower on CPU).
    needs_grad = torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)
    if needs_grad or x.shape[0] >= 2 * x.shape[1]:
        # [Re x, Im x] @ [[Re w, Im w], [-Im w, Re w]] (rows of i * w): the
        # output columns are the (Re, Im) pairs of the result, read as complex
        # without a copy (and without a costly backward).
        w_mat = torch.view_as_real(torch.stack([w_f, w_f * 1j], 1)).flatten(1, 2)
        y_f = _spectral_matmul(
            torch.view_as_real(x_f).permute(2, 0, 3, 1).flatten(2), w_mat.flatten(2)
        )
        y_f = torch.view_as_complex(y_f.unflatten(-1, [-1, 2]))
    else:
        # Forward only with fewer rows than twice the input channels: the
        # doubled weight costs more than combining [Re x; Im x] @ [Re w, Im w].
        x_f = x_f.permute(2, 0, 1)
        p = _spectral_matmul(
            torch.cat([x_f.real, x_f.imag], 1), torch.view_as_real(w_f).flatten(2)
        )
        p = p.unflatten(1, [2, x.shape[0]]).unflatten(3, [-1, 2])
        y_f = torch.complex(
            p[:, 0, :, :, 0] - p[:, 1, :, :, 1], p[:, 0, :, :, 1] + p[:, 1, :, :, 0]
        )
    y = torch.fft.irfft(y_f.permute(1, 2, 0), n=n_fft)
    # "same" output t is sample t + kernel_size // 2 of the full convolution
    y = y[..., kernel_size // 2 : kernel_size // 2 + n_times]
    if bias is not None:
        y = y + bias.to(y).unsqueeze(-1)
    return y.to(x)


def prefer_fft_conv(x: torch.Tensor, kernel_size: int) -> bool:
    """Whether :func:`fft_conv1d` is expected to beat a direct convolution.

    Rule measured for :class:`~braindecode.models.EEGInceptionMI` (48 to 240
    channels, 128-500 Hz, 2 CPU threads, oneDNN on and off): on CPU the FFT
    wins for float16/bfloat16 inputs (no fast half-precision CPU convolution)
    and from ``batch_size * kernel_size >= 600`` if also
    ``in_channels * kernel_size >= 120``: with one or two input channels a
    float32 direct convolution stays cheaper up to k = 85 / 31 (13 long
    temporal convolutions of the model zoo, 22 channels x batch 32). On Intel
    Gaudi (HPU) a direct convolution costs about ``batch_size * n_times *
    kernel_size`` and the FFT about a fixed few milliseconds in eager mode: the
    FFT wins from 8 input channels and ``batch_size * n_times * kernel_size >=
    8e6``. GPUs keep the direct convolution.

    Parameters
    ----------
    x : torch.Tensor
        Input of the convolution, ``(batch, in_channels, n_times)``.
    kernel_size : int
        Kernel length in samples.
    """
    if x.device.type == "hpu":
        return x.shape[1] >= 8 and x.shape[0] * x.shape[-1] * kernel_size >= 8e6
    return x.device.type == "cpu" and (
        x.element_size() == 2
        or (x.shape[0] * kernel_size >= 600 and x.shape[1] * kernel_size >= 120)
    )


def _next_fast_len(n: int) -> int:
    """Smallest ``2^a 3^b 5^c >= n`` (scipy's ``next_fast_len(n, real=True)``)."""
    n -= 1
    m = 0
    while m != 1:
        n += 1
        m = n
        for p in [2, 3, 5]:
            while m % p == 0:
                m = m // p
    return n


def drop_path(
    x: torch.Tensor,
    drop_prob: float = 0.0,
    training: bool = False,
    scale_by_keep: bool = True,
) -> torch.Tensor:
    """Drop paths (Stochastic Depth) per sample.

    Notes: This implementation is taken from timm library.

    All credit goes to Ross Wightman.

    Parameters
    ----------
    x : torch.Tensor
        input tensor
    drop_prob : float, optional
        probability of dropping a path, by default 0.0
    training : bool, optional
        whether the model is in training mode, by default False
    scale_by_keep : bool, optional
        whether to scale output by (1/keep_prob) during training, by default True

    Returns
    -------
    torch.Tensor
        output tensor

    Notes from Ross Wightman:
    (when applied in main path of residual blocks)
    This is the same as the DropConnect impl I created for EfficientNet,
    etc. networks, however,
    the original name is misleading as 'Drop Connect' is a different form
    of dropout in a separate paper...
    See discussion : https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956
    ... I've opted for changing the layer and argument names to 'drop path'
    rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.
    """
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (
        x.ndim - 1
    )  # work with diff dim tensors, not just 2D ConvNets
    probabilities = torch.full(shape, keep_prob, dtype=torch.float32, device=x.device)
    random_tensor = torch.bernoulli(probabilities).to(dtype=x.dtype)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor = random_tensor / keep_prob
    return x * random_tensor


def _get_gaussian_kernel1d(kernel_size: int, sigma: float) -> torch.Tensor:
    """
    Generates a 1-dimensional Gaussian kernel based on the specified kernel.

    size and standard deviation (sigma).
    This kernel is useful for Gaussian smoothing or filtering operations in
    image processing. The function calculates a range limit to ensure the kernel
    effectively covers the Gaussian distribution. It generates a tensor of
    specified size and type, filled with values distributed according to a
    Gaussian curve, normalized using a softmax function
    to ensure all weights sum to 1.

    Parameters
    ----------
    kernel_size : int
    sigma : float

    Returns
    -------
    kernel1d : torch.Tensor

    Notes
    -----
    Code copied and modified from TorchVision:
    https://github.com/pytorch/vision/blob/main/torchvision/transforms/_functional_tensor.py#L725-L732
    All rights reserved.

    LICENSE in https://github.com/pytorch/vision/blob/main/LICENSE
    """
    ksize_half = (kernel_size - 1) * 0.5
    x = torch.linspace(-ksize_half, ksize_half, steps=kernel_size)
    pdf = torch.exp(-0.5 * (x / sigma).pow(2))
    kernel1d = pdf / pdf.sum()
    return kernel1d


def hilbert_freq(
    x: torch.Tensor, forward_fourier: bool = True, n_times: Optional[int] = None
) -> torch.Tensor:
    r"""
    Compute the Hilbert transform using PyTorch, separating the real and
    imaginary parts.

    The analytic signal :math:`x_a(t)` of a real-valued signal :math:`x(t)`
    is defined as:

    .. math::

        x_a(t) = x(t) + i y(t) = \mathcal{F}^{-1} \{ U(f) \mathcal{F}\{x(t)\} \}

    where:
    - :math:`\mathcal{F}` is the Fourier transform,
    - :math:`U(f)` is the unit step function,
    - :math:`y(t)` is the Hilbert transform of :math:`x(t)`.


    Parameters
    ----------
    x : torch.Tensor
        Time-domain signal of shape ``(..., n_times)``, or its one-sided RFFT
        as real and imaginary pairs of shape ``(..., n_times // 2 + 1, 2)``.
    forward_fourier : bool, default=True
        Compute the RFFT of a time-domain signal. Set to False to supply its
        spectrum directly.
    n_times : int | None, optional
        Original number of time samples. Supply it with a precomputed spectrum
        to distinguish odd from even lengths and preserve the Nyquist term of
        an even-length signal. Omitting it for a spectrum retains the historical
        even output length and doubled final bin used by EEGMiner.

    Returns
    -------
    torch.Tensor
        Analytic signal of shape ``(..., n_times, 2)``, where the last dimension
        holds its real and imaginary parts. For a spectrum given without
        ``n_times``, the length is ``2 * (n_freqs - 1)``.

    Examples
    --------
    >>> import torch
    >>> x = torch.randn(10, 100)
    >>> hilbert_freq(x).shape
    torch.Size([10, 100, 2])

    See Also
    --------
    scipy.signal.hilbert : Analytic signal of a real waveform.
    """
    if n_times is not None and n_times < 1:
        raise ValueError(f"n_times must be positive, got {n_times}.")
    if forward_fourier:
        seq_len = x.shape[-1]
        if n_times is not None and n_times != seq_len:
            raise ValueError(
                f"n_times={n_times} differs from the signal length {seq_len}."
            )
    else:
        if x.ndim < 2 or x.shape[-1] != 2:
            raise ValueError(
                "Expected a one-sided spectrum with real and imaginary pairs."
            )
        n_freqs = x.shape[-2]
        seq_len = 2 * (n_freqs - 1) if n_times is None else n_times
        if n_times is not None and n_freqs != n_times // 2 + 1:
            raise ValueError(
                f"Spectrum with {n_freqs} bins does not match n_times={n_times}."
            )
    keep_nyquist = seq_len % 2 == 0 and (forward_fourier or n_times is not None)
    if _real_dft.needs_real_dft(x):
        return _real_dft.hilbert_freq_real(
            x, forward_fourier, seq_len, keep_nyquist
        ).to(x.dtype)

    input_dtype = x.dtype
    cast_back = x.is_floating_point()
    # ``view_as_complex`` does not accept bfloat16 real/imaginary pairs.  The
    # HPU path can produce bfloat16 Fourier coefficients under autocast, so do
    # the complex-valued part in float32 and restore the real-valued contract
    # at the boundary.  Promoting before the FFT also covers backends that do
    # not implement bfloat16 FFT kernels.
    x = spectral_input(x)

    if forward_fourier:
        x = torch.fft.rfft(x, norm=None, dim=-1)
        x = torch.view_as_real(x)
    x = x * 2.0
    x[..., 0, :] = x[..., 0, :] / 2.0  # Don't multiply the DC-term by 2
    if keep_nyquist:
        # Nor the Nyquist term, which only exists for even lengths
        x[..., -1, :] = x[..., -1, :] / 2.0
    x = F.pad(
        x, [0, 0, 0, seq_len - x.shape[-2]]
    )  # Fill Fourier coefficients to retain shape
    x = torch.view_as_complex(x)
    x = torch.fft.ifft(x, norm=None, dim=-1)  # returns complex signal
    x = torch.view_as_real(x)

    # Integer input stays float (casting back would truncate the analytic signal).
    return x.to(input_dtype) if cast_back else x


def plv_time(
    x: torch.Tensor,
    forward_fourier: bool = True,
    epsilon: float = 1e-6,
    n_times: Optional[int] = None,
) -> torch.Tensor:
    """Compute the Phase Locking Value (PLV) metric in the time domain.

    The Phase Locking Value (PLV) is a measure of the synchronization between
    different channels by evaluating the consistency of phase differences
    over time. It ranges from 0 (no synchronization) to 1 (perfect
    synchronization) [Lachaux1999]_.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor containing the signal data.

        - If `forward_fourier` is `True`, the shape should be `(..., channels, time)`.
        - If `forward_fourier` is `False`, the shape should be `(..., channels, freqs, 2)`,
          where the last dimension represents the real and imaginary parts.

    forward_fourier : bool, optional
        Specifies the format of the input tensor `x`.

        - If `True`, `x` is assumed to be in the time domain.
        - If `False`, `x` is assumed to be in the Fourier domain with separate real and
          imaginary components.

        Default is `True`.
    epsilon : float, default 1e-6
        Small numerical value to ensure positivity constraint on the complex part
    n_times : int | None, optional
        Original signal length. With a precomputed spectrum, supply it to
        compute the same analytic signal as the time-domain input. See
        :func:`hilbert_freq` for the historical default.

    Returns
    -------
    plv : torch.Tensor
        The Phase Locking Value matrix with shape `(..., channels, channels)`. Each
        element `[i, j]` represents the PLV between channel `i` and channel `j`.

    References
    ----------
    .. [Lachaux1999] Lachaux, J. P., Rodriguez, E., Martinerie, J., & Varela, F. J. (1999).
        Measuring phase synchrony in brain signals. Human brain mapping,
        8(4), 194-208.
    """
    # Compute the analytic signal using the Hilbert transform.
    # x_a has separate real and imaginary parts.
    analytic_signal = hilbert_freq(x, forward_fourier, n_times)
    # Calculate the amplitude (magnitude) of the analytic signal.
    # Adding a small epsilon (1e-6) to avoid division by zero.
    amplitude = torch.sqrt(
        analytic_signal[..., 0] ** 2 + analytic_signal[..., 1] ** 2 + 1e-6
    )
    # Normalize the analytic signal to obtain unit vectors (phasors).
    unit_phasor = analytic_signal / amplitude.unsqueeze(-1)
    # The real/imaginary slices are strided (step 2): matmul copied each of
    # them for every product, per batch matrix. Copy them once.
    real = unit_phasor[..., 0].contiguous()
    imag = unit_phasor[..., 1].contiguous()
    real_t = real.transpose(-2, -1).contiguous()
    imag_t = imag.transpose(-2, -1).contiguous()

    # Compute the real part of the outer product between phasors of
    # different channels.
    real_real = torch.matmul(real, real_t)

    # Compute the imaginary part of the outer product between phasors of
    # different channels.
    imag_imag = torch.matmul(imag, imag_t)

    # Compute the cross-terms for the real and imaginary parts.
    real_imag = torch.matmul(real, imag_t)
    imag_real = torch.matmul(imag, real_t)

    # Combine the real and imaginary parts to form the complex correlation.
    correlation_real = real_real + imag_imag
    correlation_imag = real_imag - imag_real

    # Determine the number of time points (or frequency bins if in Fourier domain).
    time = amplitude.shape[-1]

    # Calculate the PLV by averaging the magnitude of the complex correlation over time.
    # epsilon is small numerical value to ensure positivity constraint on the complex part
    plv_matrix = (
        1 / time * torch.sqrt(correlation_real**2 + correlation_imag**2 + epsilon)
    )

    return plv_matrix


# -----------------------------------------------------------------------------
# DANCE functional helpers
#
# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: MIT
#
# Ported from the DANCE event-detection model (facebookresearch/dance, MIT).
# -----------------------------------------------------------------------------


def iou_1d(
    s1: torch.Tensor,
    e1: torch.Tensor,
    s2: torch.Tensor,
    e2: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """ELEMENTWISE 1-D temporal IoU. All four inputs share the same shape S
    (e.g. ``(B, Q)``); returns IoU of shape S. Used by ``DanceLoss`` on the
    matched ``(B, Q)`` spans. For (Q,)x(T,) pairwise IoU use ``pairwise_iou_1d``.
    """
    inter = (torch.minimum(e1, e2) - torch.maximum(s1, s2)).clamp(min=0)
    union = (e1 - s1) + (e2 - s2) - inter
    return inter / (union + eps)


def pairwise_iou_1d(
    s1: torch.Tensor,
    e1: torch.Tensor,
    s2: torch.Tensor,
    e2: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """PAIRWISE 1-D temporal IoU. ``s1,e1`` shape ``(Q,)``, ``s2,e2`` shape
    ``(T,)``; returns ``(Q, T)`` (broadcast ``[:, None]`` x ``[None, :]``).
    Transcribed from ``dance/matcher.py:33-39`` (``_pairwise_iou``). Used by
    ``HungarianMatcher`` to build the ``(Q, n_targets)`` cost matrix.
    """
    inter_start = torch.maximum(s1[:, None], s2[None, :])
    inter_end = torch.minimum(e1[:, None], e2[None, :])
    inter = (inter_end - inter_start).clamp(min=0)
    union = (e1 - s1)[:, None] + (e2 - s2)[None, :] - inter
    return inter / (union + eps)


def daubechies_filters(n_vanishing: int) -> torch.Tensor:
    r"""Daubechies ``db<n_vanishing>`` wavelet decomposition filters.

    Computes the orthogonal decomposition (analysis) low-pass and high-pass
    filters by spectral factorisation of the Daubechies half-band (Bezout)
    polynomial, so no external wavelet library (PyWavelets, ptwt) is required.
    For ``n_vanishing=4`` the result equals ``pywt.Wavelet("db4").dec_lo`` /
    ``.dec_hi`` to machine precision (bit-identical once cast to ``float32``).

    Parameters
    ----------
    n_vanishing : int
        Number of vanishing moments (the ``N`` in ``dbN``). The filters have
        ``2 * n_vanishing`` taps.

    Returns
    -------
    torch.Tensor
        Shape ``(2, 2 * n_vanishing)`` whose rows are the low-pass and high-pass
        decomposition filters ``[dec_lo, dec_hi]``.

    Notes
    -----
    Half-band polynomial :math:`P(y) = \sum_{k=0}^{N-1} \binom{N-1+k}{k} y^k`
    with :math:`y = (1 - \cos\omega)/2`. Its roots are mapped to the
    minimum-phase (:math:`|z| < 1`) roots of :math:`z^2 - 2(1-2y)z + 1`; the
    analysis low-pass is :math:`H(z) = (1+z)^N` times that spectral factor
    (normalised so it sums to :math:`\sqrt 2`), and the high-pass is the
    quadrature mirror :math:`g_k = (-1)^{k+1} h_{L-1-k}`.
    """
    n = n_vanishing
    poly = np.array([math.comb(n - 1 + k, k) for k in range(n)], dtype=float)
    z_inside = []
    for y in np.roots(poly[::-1]):
        b = -2.0 * (1.0 - 2.0 * y)
        disc = np.sqrt(b * b - 4.0 + 0j)
        r1, r2 = (-b + disc) / 2.0, (-b - disc) / 2.0
        z_inside.append(r1 if abs(r1) < 1.0 else r2)
    low = np.poly([-1.0] * n + z_inside).real
    low *= math.sqrt(2.0) / low.sum()
    dec_lo = low[::-1]  # pywt stores the time-reversed decomposition low-pass
    length = len(dec_lo)
    dec_hi = np.array(
        [(-1.0) ** (k + 1) * dec_lo[length - 1 - k] for k in range(length)]
    )
    return torch.tensor(np.stack([dec_lo, dec_hi]), dtype=torch.float32)


def dwt_max_level(n_times: int, filter_len: int) -> int:
    """Maximum number of discrete wavelet decomposition levels.

    Matches ``pywt.dwt_max_level`` = ``floor(log2(n_times / (filter_len - 1)))``.

    Parameters
    ----------
    n_times : int
        Length of the signal.
    filter_len : int
        Number of wavelet filter taps.

    Returns
    -------
    int
        Maximum decomposition level (``0`` if the signal is shorter than the
        filter).
    """
    if n_times < filter_len:
        return 0
    # floor(log2(n_times / (filter_len - 1))) in integers (TorchScript has no
    # math.log2): the largest level with (filter_len - 1) * 2**level <= n_times.
    ratio = n_times // (filter_len - 1)
    level = 0
    while ratio >= 2:
        ratio = ratio // 2
        level += 1
    return level


def wavelet_decomposition(
    x: torch.Tensor, filters: torch.Tensor, n_levels: int | None = None
) -> torch.Tensor:
    r"""Multilevel discrete wavelet decomposition with periodic boundary.

    A cascade of strided convolutions with circular padding, bit-identical to
    ``pywt`` / ``ptwt`` ``wavedec(mode="periodic")``. The approximation and
    detail coefficients of every level are concatenated along the last axis as
    ``[cA_n, cD_n, cD_{n-1}, ..., cD_1]``.

    Parameters
    ----------
    x : torch.Tensor
        Input signal of shape ``(..., n_times)``.
    filters : torch.Tensor
        Decomposition filters of shape ``(2, filter_len)`` =
        ``[low-pass, high-pass]`` (e.g. from :func:`daubechies_filters`).
    n_levels : int, optional
        Number of decomposition levels. Defaults to the maximum
        (:func:`dwt_max_level`).

    Returns
    -------
    torch.Tensor
        Concatenated coefficients of shape ``(..., dwt_len)``.
    """
    filter_len = filters.shape[-1]
    if n_levels is None:
        n_levels = dwt_max_level(x.shape[-1], filter_len)
    leading = x.shape[:-1]
    approx = x.reshape(-1, x.shape[-1])
    # Flip the taps so conv1d (cross-correlation) realises the wavelet convolution.
    weight = filters.flip(-1).unsqueeze(1).to(device=approx.device, dtype=approx.dtype)
    details = []
    for _ in range(n_levels):
        pad = (2 * filter_len - 3) // 2
        padded = F.pad(
            approx.unsqueeze(1), (pad, pad + approx.shape[-1] % 2), mode="circular"
        )
        approx, detail = F.conv1d(padded, weight, stride=2).unbind(dim=1)
        details.append(detail)
    details.reverse()  # [cD_n, ..., cD_1]
    out = torch.cat([approx] + details, dim=-1)
    return out.reshape(list(leading) + [-1])


def sinusoidal_positional_encoding(
    n_positions: int,
    dim: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    base: float = 10000.0,
) -> torch.Tensor:
    r"""Fixed sine/cosine positional-encoding table of shape ``(n_positions, dim)``.

    The standard encoding of Vaswani et al. (2017): for position :math:`p` and
    channel :math:`i`, :math:`pe[p, 2i] = \sin(p / 10000^{2i/d})` and
    :math:`pe[p, 2i+1] = \cos(p / 10000^{2i/d})`. PyTorch ships no sinusoidal
    encoding (``nn.Embedding`` is a *learned* lookup), so braindecode models that
    need one share this primitive instead of re-deriving it. An odd ``dim`` is
    computed on the next even width and truncated, reproducing the per-model
    wrappers (e.g. :class:`~braindecode.models.medformer` odd-``d_model``).

    Parameters
    ----------
    n_positions : int
        Number of positions (sequence length) to encode.
    dim : int
        Embedding dimension of each position.
    device : torch.device or None
        Device of the table (default: CPU), for tables built inside ``forward``.
    dtype : torch.dtype
        Floating dtype the table is computed in.
    base : float, default=10000.0
        Longest wavelength, the ``10000`` of Vaswani et al.; SignalJEPA uses the
        largest number of time samples it encodes.

    Returns
    -------
    torch.Tensor
        ``(n_positions, dim)`` float table; callers add their own batch axis,
        dropout, or offset.
    """
    dim_even = dim + (dim % 2)
    position = torch.arange(n_positions, device=device).unsqueeze(1).to(dtype)
    div_term = torch.exp(
        torch.arange(0, dim_even, 2, device=device).to(dtype)
        * (-math.log(base) / dim_even)
    )
    pe = torch.zeros(n_positions, dim_even, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    # ``.contiguous()`` so an odd-``dim`` truncation owns tight storage -- a
    # non-contiguous view over the padded width breaks safetensors buffer saving.
    return pe[:, :dim].contiguous()


def rotate_pairs(x: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent feature pairs from ``(a, b)`` to ``(-b, a)``.

    Parameters
    ----------
    x : torch.Tensor
        Tensor of shape ``(..., features)`` with an even final dimension.

    Returns
    -------
    torch.Tensor
        Same shape, device and dtype as ``x``. Frequencies, positional indexing
        and mixed-precision policy are left to the caller.
    """
    pairs = x.unflatten(-1, (-1, 2))
    return torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the two feature halves from ``(a, b)`` to ``(-b, a)``.

    The half-split layout of GPT-NeoX / LLaMA rotary embeddings; see
    :func:`rotate_pairs` for the interleaved layout.

    Parameters
    ----------
    x : torch.Tensor
        Tensor of shape ``(..., features)`` with an even final dimension.

    Returns
    -------
    torch.Tensor
        Same shape, device and dtype as ``x``.
    """
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def rotary_frequencies(
    head_dim: int,
    base: float = 10000.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Inverse frequencies of a rotary embedding, ``1 / base ** (2 i / head_dim)``.

    Parameters
    ----------
    head_dim : int
        Even feature dimension that is rotated.
    base : float, default=10000.0
        Base period (``theta``).
    device : torch.device, optional
    dtype : torch.dtype, default=torch.float32
        Precision of the table; the angles inherit it.

    Returns
    -------
    torch.Tensor
        Shape ``(head_dim // 2,)``.
    """
    exponent = torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim
    return 1.0 / (base**exponent)


def rotary_angles(
    positions: torch.Tensor, inv_freq: torch.Tensor, interleaved: bool = True
) -> torch.Tensor:
    """Rotation angles of each position, laid out to match the feature layout.

    Parameters
    ----------
    positions : torch.Tensor
        Shape ``(...,)``; same dtype as ``inv_freq`` for exact angles.
    inv_freq : torch.Tensor
        Shape ``(head_dim // 2,)``, from :func:`rotary_frequencies`.
    interleaved : bool, default=True
        ``True`` repeats each angle for its adjacent pair (:func:`rotate_pairs`);
        ``False`` concatenates the angles twice (:func:`rotate_half`).

    Returns
    -------
    torch.Tensor
        Shape ``(..., head_dim)``; pass ``.cos()`` and ``.sin()`` to
        :func:`apply_rotary`.
    """
    angles = positions.unsqueeze(-1) * inv_freq
    if interleaved:
        return angles.repeat_interleave(2, dim=-1)
    return torch.cat((angles, angles), dim=-1)


def apply_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool = True
) -> torch.Tensor:
    """Rotate ``x`` by the angles whose cosine and sine are given.

    ``x * cos + rotate(x) * sin``, where ``rotate`` is :func:`rotate_pairs`
    (``interleaved=True``) or :func:`rotate_half`. ``cos`` and ``sin`` must
    broadcast to ``x``; casting is left to the caller.

    Parameters
    ----------
    x : torch.Tensor
        Shape ``(..., head_dim)``.
    cos, sin : torch.Tensor
        From :func:`rotary_angles`.
    interleaved : bool, default=True
        Feature layout, as in :func:`rotary_angles`.

    Returns
    -------
    torch.Tensor
        Same shape as ``x``.
    """
    rotated = rotate_pairs(x) if interleaved else rotate_half(x)
    return x * cos + rotated * sin
