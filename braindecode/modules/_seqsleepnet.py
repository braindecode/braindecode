# Authors: Braindecode contributors
# License: MIT
# PhysioEx (Copyright 2023 Guido Gagliardi, https://github.com/guidogagl/physioex).
"""Spectral filters and frame attention for the SeqSleepNet family."""

import torch
from torch import nn


def _sleep_filterbank(n_fft: int, n_filters: int) -> torch.Tensor:
    """Return fixed linear triangular supports shaped (frequency bins, filters)."""
    # One interior bin per peak keeps adjacent knots distinct.
    if n_filters >= n_fft // 2:
        raise ValueError(
            f"n_filters={n_filters} must be less than n_fft // 2 ({n_fft // 2})."
        )
    n_bins = n_fft // 2 + 1
    # Quantize equally spaced knots in [0, 50] Hz to FFT bins.
    knots = torch.floor((n_fft + 1) * torch.linspace(0, 50, n_filters + 2) / 100)
    bins = torch.arange(n_bins)[:, None]
    left, center, right = knots[:-2], knots[1:-1], knots[2:]
    rising = (bins - left) / (center - left)
    falling = (right - bins) / (right - center)
    return torch.minimum(rising, falling).clamp_min(0)


def _frame_attention(
    width: int, attention_size: int, activation: type[nn.Module]
) -> nn.Sequential:
    """Produce a scalar weight per frame, normalized over each epoch."""
    return nn.Sequential(
        nn.Linear(width, attention_size),
        activation(),
        nn.Linear(attention_size, 1, bias=False),
        nn.Softmax(dim=1),
    )


def _init_frame_parameters(
    filter_weights: torch.Tensor, attention: nn.Sequential, std: float
) -> None:
    """Initialize spectral gains and the two linear frame-scoring maps."""
    nn.init.normal_(filter_weights)
    for layer in attention:
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, std=std)
            if layer.bias is not None:
                nn.init.normal_(layer.bias, std=std)
