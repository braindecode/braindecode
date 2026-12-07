"""Per-channel scaling of time series."""

import math

import torch


def _check_scale_params(
    method: str, eps: float, feature_range: tuple[float, float]
) -> None:
    methods = (
        "robust",
        "minmax",
        "zscore",
        "sample_zscore",
        "population_zscore",
        "mad",
    )
    if method not in methods:
        raise ValueError(f"method must be one of {methods}, got {method}.")
    if not (math.isfinite(eps) and eps > 0):
        raise ValueError(f"eps must be positive and finite, got {eps}.")
    low, high = feature_range
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError(
            f"feature_range must have finite, increasing endpoints, got {feature_range}."
        )


def _replace_zero_scale(scale: torch.Tensor) -> torch.Tensor:
    return scale.masked_fill(scale == 0, 1.0)


def _zscore(
    x: torch.Tensor, method: str, eps: float = 1e-8, dim: int = -1
) -> torch.Tensor:
    unit: torch.Tensor | None = None
    if method == "zscore":
        # BrainOF adds eps in signal units. Center on a sample to keep flat
        # windows exactly zero and rescale before the variance can overflow.
        lo, hi = torch.aminmax(x.detach(), dim=dim, keepdim=True)
        unit = torch.where(
            (hi - lo).square().isinf(), torch.maximum(hi.abs(), lo.abs()), 1.0
        )
        x = x / unit
        x = x - x.narrow(dim, 0, 1)
    mean = x.mean(dim=dim, keepdim=True)
    std = x.std(dim=dim, keepdim=True, correction=int(method == "sample_zscore"))
    if unit is not None:
        denom = _replace_zero_scale(std + eps / unit)
    elif method == "sample_zscore":
        denom = std.clamp_min(eps)
    else:
        denom = _replace_zero_scale(std)
    return (x - mean) / denom


def _robust_scale(x: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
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
    return centered / torch.where(iqr == 0, factor, iqr)


def _mad_scale(x: torch.Tensor, eps: float) -> torch.Tensor:
    median = x.median(dim=-1, keepdim=True).values
    sigma = 1.4826 * (x - median).abs().median(dim=-1, keepdim=True).values
    denom = _replace_zero_scale(sigma.clamp_min(eps))
    z = (x - median) / denom
    return torch.where((sigma >= eps) & (sigma > 0), z, torch.zeros_like(z))


def _minmax_scale(
    x: torch.Tensor, missing: torch.Tensor, feature_range: tuple[float, float]
) -> torch.Tensor:
    lower = x.masked_fill(missing, float("inf")).amin(dim=-1, keepdim=True)
    upper = x.masked_fill(missing, -float("inf")).amax(dim=-1, keepdim=True)
    empty = lower > upper
    lower = lower.masked_fill(empty, 0.0)
    upper = upper.masked_fill(empty, 0.0)
    factor = torch.where((upper - lower).isinf(), 0.5, 1.0)
    upper, lower, x = upper * factor, lower * factor, x * factor
    spread = upper - lower
    safe_spread = _replace_zero_scale(spread)
    # Separate endpoint weights avoid forming high - low in backward.
    from_low = (x - lower).masked_fill(missing, 0.0) / safe_spread
    from_high = (upper - x).masked_fill(missing, 0.0) / safe_spread
    low, high = feature_range
    return from_high.masked_fill(spread == 0, 1.0) * low + from_low * high


def scale_channels(
    x: torch.Tensor,
    method: str = "robust",
    eps: float = 1e-8,
    feature_range: tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    """Scale each channel within its own window along the last axis.

    Parameters
    ----------
    x : torch.Tensor
        Real floating-point signal with at least one time sample, typically
        shaped ``(batch, channels, time)``. Robust and min–max scaling ignore
        NaNs when computing statistics and preserve their positions. All
        z-scores propagate a NaN across the window. MAD gives zeros for such a window.
    method : str, default="robust"
        - ``"robust"`` subtracts the median and divides by the interquartile
          range (75th minus 25th percentile, linearly interpolated). If the
          quartiles coincide, the centered values retain their original units.
        - ``"zscore"`` subtracts the mean and divides by the population
          standard deviation plus ``eps``, as in BrainOF. ``"sample_zscore"``
          uses the sample standard deviation floored at ``eps`` (AXON and Pratibha2).
          A single sample gives NaN.
          ``"population_zscore"`` uses the population standard deviation and
          replaces an exactly zero denominator with one (BrainBERT).
        - ``"mad"`` subtracts the median and divides by 1.4826 times the median
          absolute deviation (MAPA). Both medians take the lower middle sample for
          even lengths. A scale below ``eps`` produces zeros.
        - ``"minmax"`` maps the observed minimum and maximum to ``feature_range``.
          A constant channel maps to the lower endpoint.
    eps : float, default=1e-8
        Positive finite offset for ``"zscore"`` or floor for ``"sample_zscore"`` and ``"mad"``.
    feature_range : tuple of float, default=(0., 1.)
        Finite, increasing output endpoints for ``"minmax"``.

    Returns
    -------
    torch.Tensor
        Scaled signal with the input shape, dtype and device. Half-precision
        inputs are scaled in float32.
    """
    _check_scale_params(method, eps, feature_range)
    if not x.is_floating_point():
        raise TypeError("x must be a real floating-point tensor.")
    if x.ndim == 0 or x.size(-1) == 0:
        raise ValueError("x must have at least one time sample on its last axis.")
    dtype = x.dtype
    x = x.to(torch.promote_types(dtype, torch.float32))

    if method in ("zscore", "sample_zscore", "population_zscore"):
        return _zscore(x, method, eps).to(dtype)
    if method == "mad":
        return _mad_scale(x, eps).to(dtype)

    missing = x.isnan()
    if method == "robust":
        scaled = _robust_scale(x, missing)
    else:
        scaled = _minmax_scale(x, missing, feature_range)
    return scaled.masked_fill(missing, float("nan")).to(dtype)
