"""Per-window normalization of time series."""

import torch

from .functions import _is_onnx_export


def zscore(
    x: torch.Tensor,
    dim: int = -1,
    eps: float = 0.0,
    min_std: float = 0.0,
    correction: int = 0,
) -> torch.Tensor:
    r"""Standardize ``x`` along ``dim`` with its own mean and standard deviation.

    .. math::

        z = \frac{x - \mu}{\max(\sigma + \epsilon,\ \sigma_{\min})}

    On a window that is not flat, the defaults match
    :func:`sklearn.preprocessing.scale`, and a zero denominator becomes one.
    ``eps`` reproduces ``(x - mean) / (std + eps)`` (BrainOF) and ``min_std``
    a floor on the standard deviation (AXON, Pratibha2).

    Parameters
    ----------
    x : torch.Tensor
        Real floating-point signal, typically ``(batch, channels, time)``.
        Half-precision inputs are standardized in float32.
    dim : int or tuple of int, default=-1
        Axes of the statistics. ``-1`` standardizes each channel over time;
        ``(-2, -1)`` standardizes each window across channels, which suits
        self-supervised pretraining better [1]_. A tuple works in eager mode
        and :func:`torch.export`, not in TorchScript.
    eps : float, default=0.0
        Offset added to the standard deviation, in the input's units.
    min_std : float, default=0.0
        Floor on the standard deviation after the offset.
    correction : int, default=0
        Degrees of freedom subtracted from the sample count: 0 for the
        population and 1 for the sample standard deviation.

    Returns
    -------
    torch.Tensor
        Standardized signal with the input shape, dtype and device. A NaN
        propagates across its window. The mean of a flat window can round
        away from its value, so subtract a sample along ``dim`` first, as
        :class:`~braindecode.modules.ChannelScaler` does, when flat windows
        must map exactly to zero.

    References
    ----------
    .. [1] Truong, D. and Delorme, A. (2025). Data normalization strategies
       for EEG deep learning. IEEE/EMBS Conference on Neural Engineering.
       https://doi.org/10.1109/ner61569.2025.11589116
    """
    if not x.is_floating_point():
        raise TypeError("x must be a real floating-point tensor.")
    if not (0 <= eps < float("inf") and 0 <= min_std < float("inf")):
        raise ValueError(
            f"eps and min_std must be finite and >= 0, got {eps}, {min_std}."
        )
    if correction < 0:
        raise ValueError(f"correction must be >= 0, got {correction}.")
    dtype = x.dtype
    x = x.to(torch.promote_types(dtype, torch.float32))
    # The mean comes first: autograd sums the gradients of x in graph order.
    mean = x.mean(dim=dim, keepdim=True)
    std = x.std(dim=dim, keepdim=True, correction=correction)
    denom = (std + eps).clamp_min(min_std)
    return ((x - mean) / denom.masked_fill(denom == 0, 1.0)).to(dtype)


def robust_scale(x: torch.Tensor, dim: int = -1, eps: float = 0.0) -> torch.Tensor:
    """Center ``x`` on its median and divide by its interquartile range along ``dim``.

    The window version of :func:`sklearn.preprocessing.robust_scale` with
    linearly interpolated quartiles. NaNs are ignored by the statistics and
    keep their positions. :func:`torch.quantile` cannot be exported with a
    dynamic time axis, so the quartiles are interpolated from integer ranks.

    Parameters
    ----------
    x : torch.Tensor
        Real floating-point signal, typically ``(batch, channels, time)``.
        Half-precision inputs are scaled in float32.
    dim : int, default=-1
        Axis of the statistics.
    eps : float, default=0.0
        An interquartile range at or below ``eps`` leaves the centered values
        in their original units.

    Returns
    -------
    torch.Tensor
        Scaled signal with the input shape, dtype and device.
    """
    if not x.is_floating_point():
        raise TypeError("x must be a real floating-point tensor.")
    if not 0 <= eps < float("inf"):
        raise ValueError(f"eps must be finite and >= 0, got {eps}.")
    if x.ndim == 0 or x.size(dim) == 0:
        raise ValueError("x must have at least one sample along dim.")
    dtype = x.dtype
    x = x.to(torch.promote_types(dtype, torch.float32)).movedim(dim, -1)
    missing = x.isnan()
    n_valid = (~missing).sum(dim=-1, keepdim=True)
    ordered = x.sort(dim=-1).values
    last = (n_valid - 1).clamp_min(0)
    # Interpolating relative to an observed central sample preserves small
    # differences on a large DC offset. Halve first if the range overflows.
    span = ordered.gather(-1, last) - ordered[..., :1]
    factor = torch.where(span.isinf(), 0.5, 1.0)
    origin = ordered.gather(-1, last // 2).masked_fill(n_valid == 0, 0.0) * factor
    ordered = ordered * factor - origin
    # Integer ranks keep linear quartiles exportable with a dynamic time axis.
    ranks = torch.arange(1, 4, device=x.device) * last
    left = ordered.gather(-1, ranks // 4)
    right = ordered.gather(-1, (ranks + 3) // 4)
    weight = (ranks % 4).to(x.dtype) / 4
    quartiles = torch.lerp(left, right, weight).masked_fill(n_valid == 0, 0.0)
    q1, median, q3 = quartiles.split(1, dim=-1)
    iqr = q3 - q1
    centered = (x * factor - origin - median).masked_fill(missing, 0.0)
    scaled = centered / torch.where(iqr <= eps * factor, factor, iqr)
    return scaled.masked_fill(missing, float("nan")).movedim(-1, dim).to(dtype)


def _lower_median(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Keep the reduced dimension even when ONNX lacks a median operator."""
    if not torch.jit.is_scripting():
        if _is_onnx_export(x):
            index = (x.size(dim) - 1) // 2
            return x.sort(dim=dim).values.narrow(dim, index, 1)
    return x.median(dim=dim, keepdim=True).values
