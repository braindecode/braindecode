from __future__ import annotations

import math
from functools import partial
from typing import Callable, Optional

import torch
from torch import nn

from braindecode.functional import robust_scale, zscore

_SCALERS = (robust_scale, zscore)


class ChannelScaler(nn.Module):
    """Normalize each window with a function of :mod:`braindecode.functional`.

    Like SPDlearn's ``CovLayer``, the layer takes the function itself and
    calls it on every input. Before ``zscore``, it subtracts the first sample
    along ``dim`` in at least float32, which leaves the z-score unchanged and
    maps a flat window exactly to zero.

    Parameters
    ----------
    method : callable, default=robust_scale
        :func:`~braindecode.functional.robust_scale` (median and
        interquartile range) or :func:`~braindecode.functional.zscore`.
    dim : int, default=-1
        Axis of the statistics.
    eps : float, default=0.0
        Passed to ``method``: the offset of the standard deviation for
        ``zscore``, or the interquartile range below which ``robust_scale``
        leaves the centered values unscaled.

    Examples
    --------
    >>> from braindecode.functional import zscore
    >>> from braindecode.modules import ChannelScaler
    >>> x = torch.tensor([[0., 1., 2., 3., 100.]])
    >>> ChannelScaler()(x)
    tensor([[-1.0000, -0.5000,  0.0000,  0.5000, 49.0000]])
    >>> ChannelScaler(zscore, eps=1e-8)(x).shape
    torch.Size([1, 5])

    For fitted, online and alignment methods, see :ref:`channel_scaling_preprocessing`.
    """

    def __init__(
        self, method: Callable = robust_scale, *, dim: int = -1, eps: float = 0.0
    ) -> None:
        super().__init__()
        if method not in _SCALERS:
            raise ValueError(
                f"method must be one of {[f.__name__ for f in _SCALERS]}, got {method}."
            )
        if not isinstance(dim, int):
            raise ValueError(f"dim must be an int, got {dim!r}.")
        if not (math.isfinite(eps) and eps >= 0):
            raise ValueError(f"eps must be non-negative and finite, got {eps}.")
        self.method = method
        self.dim = dim
        self.eps = float(eps)
        # A bool, as TorchScript cannot compare functions in forward.
        self.center_first = method is zscore

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point():
            raise TypeError("x must be a real floating-point tensor.")
        if x.ndim == 0 or x.size(self.dim) == 0:
            raise ValueError("x must have at least one sample along dim.")
        if self.center_first:
            dtype = x.dtype
            x = x.to(torch.promote_types(dtype, torch.float32))
            x = x - x.narrow(self.dim, 0, 1)
            return self.method(x, self.dim, self.eps).to(dtype)
        return self.method(x, self.dim, self.eps)


class StatLayer(nn.Module):
    """
    Generic layer to compute a statistical function along a specified dimension.
    Parameters
    ----------
    stat_fn : Callable
        A function like torch.mean, torch.std, etc.
    dim : int
        Dimension along which to apply the function.
    keepdim : bool, default=True
        Whether to keep the reduced dimension.
    clamp_range : tuple(float, float), optional
        Used only for functions requiring clamping (e.g., log variance).
    apply_log : bool, default=False
        Whether to apply log after computation (used for LogVarLayer).

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import StatLayer
    >>> module = StatLayer(stat_fn=torch.mean, dim=-1, keepdim=True)
    >>> inputs = torch.randn(2, 3, 10)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 3, 1])
    """

    def __init__(
        self,
        stat_fn: Callable[..., torch.Tensor],
        dim: int,
        keepdim: bool = True,
        clamp_range: Optional[tuple[float, float]] = None,
        apply_log: bool = False,
    ) -> None:
        super().__init__()
        self.stat_fn = stat_fn
        self.dim = dim
        self.keepdim = keepdim
        self.clamp_range = clamp_range
        self.apply_log = apply_log

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stat_fn(x, dim=self.dim, keepdim=self.keepdim)
        if self.clamp_range is None and not self.apply_log:
            return out
        dtype = out.dtype
        # Clamp and log in at least float32: the bounds overflow float16.
        out = out.to(torch.promote_types(dtype, torch.float32))
        if self.clamp_range is not None:
            out = torch.clamp(out, min=self.clamp_range[0], max=self.clamp_range[1])
        if self.apply_log:
            out = torch.log(out)
        return out.to(dtype)


# make things more simple
def _max_fn(x: torch.Tensor, dim: int, keepdim: bool) -> torch.Tensor:
    return x.max(dim=dim, keepdim=keepdim)[0]


def _power_fn(x: torch.Tensor, dim: int, keepdim: bool) -> torch.Tensor:
    # compute mean of squared values along `dim`
    return torch.mean(x**2, dim=dim, keepdim=keepdim)


MeanLayer = partial(StatLayer, torch.mean)
MaxLayer = partial(StatLayer, _max_fn)
VarLayer = partial(StatLayer, torch.var)
StdLayer = partial(StatLayer, torch.std)
LogVarLayer = partial(
    StatLayer,
    torch.var,
    clamp_range=(1e-6, 1e6),
    apply_log=True,
)

LogPowerLayer = partial(
    StatLayer,
    _power_fn,
    clamp_range=(1e-4, 1e4),
    apply_log=True,
)

STAT_LAYERS = {
    "VarLayer": VarLayer,
    "StdLayer": StdLayer,
    "LogVarLayer": LogVarLayer,
    "MeanLayer": MeanLayer,
    "MaxLayer": MaxLayer,
}
