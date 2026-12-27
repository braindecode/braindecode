# License: MIT (see NOTICE.txt)
# Adapted from SenuaLab EEG-IED-Detection, copyright 2026 SenuaLab.
"""Residual networks for classifying interictal discharge windows."""

from __future__ import annotations

import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from braindecode.functional import init_weights_
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import _disable_batch_norm_training_if_batch_size_one
from braindecode.modules import SqueezeAndExcitation, TimmAttention


class EEGResNetAttention(EEGModuleMixin, nn.Module, license="mit"):
    """EEGResNetAttention from SenuaLab (2026) [eegresnetattention2026]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2.0

    Classify four-second scalp EEG windows for the presence of an interictal
    epileptiform discharge (IED). This is a window classifier. It supplies
    neither discharge times nor a seizure diagnosis. The SenuaLab benchmark
    uses vEpiSet [vepiset2025]_ and two logits, non-IED then IED.

    .. rubric:: Architecture Overview

    For B windows, C electrodes and T samples with default downsampling,
    L = ceil(floor(T / 2) / 8)::

        EEG window                       (B, C, T)
        Four branches and max pooling    (B, 64, T // 2)
        Gated convolutional stages       (B, 512, L)
        Temporal context                 (B, L, 512)
        Mean and classifier              (B, n_outputs)

    .. rubric:: Macro Components

    - ``EEGResNetAttention.backbone``. **Operations.** Concatenate parallel
      convolutions, max pool, then apply residual convolutions with
      squeeze-and-excitation. **Role.** Detect multiscale transients and
      reweight feature maps from the entire window.
    - ``EEGResNetAttention.temporal_attn``. **Operations.** Apply self-attention
      to normalized tokens and add the result to the original tokens.
      **Role.** Combine evidence from distant time points.
    - ``EEGResNetAttention.final_layer``. **Operations.** Linearly project
      pooled features after dropout. **Role.** Return one logit per output.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal. Supply the configured window length on every call.
      Each token advances 16 input samples by default.
    - Spatial. Each stem filter spans all channels. Preserve the montage
      and channel order used for training.
    - Spectral. Learned temporal kernels operate on waveforms directly.

    .. rubric:: Additional Mechanisms

    When a single training window reduces to one token, the backbone
    uses running batch statistics.

    The SenuaLab pipeline filters from 1 to 45 Hz, applies a common average
    reference, resamples to 250 Hz and standardizes across all channels and
    samples of each window before clipping to [-8, 8]. The 1000 samples
    yield 63 temporal tokens. Supply preprocessed windows with electrodes
    ordered Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4,
    T5, T6, Fz, Cz, Pz.

    Parameters
    ----------
    kernel_sizes : tuple of int, default=(3, 5, 7, 11)
        Odd kernel sizes of the parallel branches in samples.
    widths : tuple of int, default=(64, 128, 256, 512)
        Stage widths. The first is shared evenly across branches.
    depths : tuple of int, default=(2, 2, 2, 2)
        Number of residual units per stage.
    strides : tuple of int, default=(1, 2, 2, 2)
        Stride of the first convolution in each stage.
    pool_size : int, default=2
        Stem max-pooling width and stride.
    kernel_length : int, default=3
        Odd kernel size for each residual convolution.
    reduction : int, default=16
        Divisor for the squeeze-and-excitation bottleneck.
    num_heads : int, default=8
        Attention heads. Must divide the last width.
    drop_prob : float, default=0.5
        Classifier dropout.
    init_std : float, default=0.01
        Standard deviation of normally initialized linear weights.
    activation : type of nn.Module, default=nn.ReLU
        Activation in the stem and residual convolutions.

    References
    ----------
    .. [eegresnetattention2026] SenuaLab. EEG IED Detection 1.0.0.
       `EEGResNetAttention <https://github.com/SenuaLab/EEG-IED-Detection/blob/150006a40d5fe44a7bbc67ab56b098521ce65ebd/eeg_ied_detector/model.py#L217>`__.
    .. [vepiset2025] Lin, N. et al. (2025). An EEG dataset for interictal
       epileptiform discharge with spatial distribution information.
       Scientific Data 12, 229. https://doi.org/10.1038/s41597-025-04523-8
    """

    _time_axis = "fixed"  # Classify the declared window as one example.
    _channel_axis = "fixed"

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        kernel_sizes: tuple[int, ...] = (3, 5, 7, 11),
        widths: tuple[int, ...] = (64, 128, 256, 512),
        depths: tuple[int, ...] = (2, 2, 2, 2),
        strides: tuple[int, ...] = (1, 2, 2, 2),
        pool_size: int = 2,
        kernel_length: int = 3,
        reduction: int = 16,
        num_heads: int = 8,
        drop_prob: float = 0.5,
        init_std: float = 0.01,
        activation: type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq
        self.backbone = _backbone(
            self.n_chans,
            self.n_outputs,
            kernel_sizes,
            widths,
            depths,
            strides,
            pool_size,
            kernel_length,
            reduction,
            num_heads,
            drop_prob,
            init_std,
            activation,
        )
        self._min_n_times = pool_size
        self._check_declared_n_times()
        self.init_std = init_std
        dim = widths[-1]
        self.temporal_attn = TimmAttention(dim, num_heads, exact=True)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(dim, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        _initialize(self, partial(nn.init.normal_, std=self.init_std))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (batch, channels, samples) to (batch, outputs) window logits."""
        # Extract temporal tokens with the shared CNN (B, L, D).
        x = self.backbone(x).transpose(1, 2)
        # Add the normalized attention update (B, L, D).
        x = x + self.temporal_attn(self.norm(x))
        # Average all temporal tokens (B, D).
        x = x.mean(1)
        # Classify the window (B, n_outputs).
        return self.final_layer(self.dropout(x))


class EEGResNetTransformer(EEGModuleMixin, nn.Module, license="mit"):
    """EEGResNetTransformer from SenuaLab (2026) [eegresnettransformer2026]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2.0

    This experimental variant adds learned positions and a stack of
    Transformer layers to the backbone of :class:`EEGResNetAttention`.
    The subject-held-out benchmark includes the attention model but
    gives no separate results for this variant.
    The reference constructor uses 2000 samples for four seconds at 500 Hz.

    .. rubric:: Architecture Overview

    For B windows, C electrodes and T samples with default downsampling,
    L = ceil(floor(T / 2) / 8)::

        EEG window                       (B, C, T)
        Four branches and max pooling    (B, 64, T // 2)
        Gated convolutional stages       (B, 512, L)
        Temporal context                 (B, L, 512)
        Mean and classifier              (B, n_outputs)

    .. rubric:: Macro Components

    - ``EEGResNetTransformer.backbone``. **Operations.** Concatenate parallel
      convolutions, max pool, then apply residual convolutions with
      squeeze-and-excitation. **Role.** Detect multiscale transients and
      reweight feature maps from the entire window.
    - ``EEGResNetTransformer.transformer``. **Operations.** Add learned
      positions and apply pre-norm attention and GELU feed-forward layers.
      **Role.** Relate transients to their location within the window.
    - ``EEGResNetTransformer.final_layer``. **Operations.** Linearly project
      pooled features after dropout. **Role.** Return one logit per output.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal. Supply the configured window length on every call.
      Each token advances 16 input samples by default.
    - Spatial. Each stem filter spans all channels. Preserve the montage
      and channel order used for training.
    - Spectral. Learned temporal kernels operate on waveforms directly.

    .. rubric:: Additional Mechanisms

    When a single training window reduces to one token, the backbone
    uses running batch statistics.

    The learned table has one row per full downsampling interval in the
    declared window, with a minimum of one. Linear interpolation with
    unaligned corners matches the actual token count, including when the
    strided convolutions round up. Layer normalization follows time averaging.

    Parameters
    ----------
    kernel_sizes : tuple of int, default=(3, 5, 7, 11)
        Odd kernel sizes of the parallel branches in samples.
    widths : tuple of int, default=(64, 128, 256, 512)
        Stage widths. The first is shared evenly across branches. The last
        must be at least two for layer normalization.
    depths : tuple of int, default=(2, 2, 2, 2)
        Number of residual units per stage.
    strides : tuple of int, default=(1, 2, 2, 2)
        Stride of the first convolution in each stage.
    pool_size : int, default=2
        Stem max-pooling width and stride.
    kernel_length : int, default=3
        Odd kernel size for each residual convolution.
    reduction : int, default=16
        Divisor for the squeeze-and-excitation bottleneck.
    num_heads : int, default=8
        Attention heads. Must divide the last width.
    num_layers : int, default=4
        Transformer depth.
    dim_feedforward : int, default=1024
        Transformer feed-forward width.
    drop_prob : float, default=0.2
        Encoder and classifier dropout.
    init_std : float, default=0.02
        Truncated normal scale for linear layers and learned positions.
    activation : type of nn.Module, default=nn.ReLU
        Activation in the stem and residual convolutions.

    References
    ----------
    .. [eegresnettransformer2026] SenuaLab. EEG IED Detection 1.0.0.
       `EEGResNetTransformer <https://github.com/SenuaLab/EEG-IED-Detection/blob/150006a40d5fe44a7bbc67ab56b098521ce65ebd/eeg_ied_detector/model.py#L449>`__.
    """

    _time_axis = "fixed"  # Classify the declared window as one example.
    _channel_axis = "fixed"

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        kernel_sizes: tuple[int, ...] = (3, 5, 7, 11),
        widths: tuple[int, ...] = (64, 128, 256, 512),
        depths: tuple[int, ...] = (2, 2, 2, 2),
        strides: tuple[int, ...] = (1, 2, 2, 2),
        pool_size: int = 2,
        kernel_length: int = 3,
        reduction: int = 16,
        num_heads: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        drop_prob: float = 0.2,
        init_std: float = 0.02,
        activation: type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq
        _positive_sizes(num_layers=(num_layers,), dim_feedforward=(dim_feedforward,))
        self.backbone = _backbone(
            self.n_chans,
            self.n_outputs,
            kernel_sizes,
            widths,
            depths,
            strides,
            pool_size,
            kernel_length,
            reduction,
            num_heads,
            drop_prob,
            init_std,
            activation,
        )
        self._min_n_times = pool_size
        self._check_declared_n_times()
        self.init_std = init_std
        dim = widths[-1]
        if dim == 1:
            raise ValueError("widths must end in at least 2 for LayerNorm.")
        layer = nn.TransformerEncoderLayer(
            dim,
            num_heads,
            dim_feedforward,
            drop_prob,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers, enable_nested_tensor=False
        )
        # The reference learns positions for full intervals, then interpolates.
        positions = max(1, self.n_times // (pool_size * math.prod(strides)))
        self.pos_embed = nn.Parameter(torch.empty(1, positions, dim))
        self.pre_head_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(dim, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        _initialize(self, partial(nn.init.trunc_normal_, std=self.init_std))
        nn.init.trunc_normal_(self.pos_embed, std=self.init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (batch, channels, samples) to (batch, outputs) window logits."""
        # Extract temporal tokens with the shared CNN (B, L, D).
        x = self.backbone(x).transpose(1, 2)
        # Resize learned positions along time (1, L, D).
        pos = F.interpolate(
            self.pos_embed.transpose(1, 2),
            size=x.size(1),
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)
        # Mix information across positions (B, L, D).
        x = self.transformer(x + pos)
        # Normalize the time average (B, D).
        x = self.pre_head_norm(x.mean(1))
        # Classify the window (B, n_outputs).
        return self.final_layer(self.dropout(x))


def _positive_sizes(**groups):
    for name, sizes in groups.items():
        if not sizes or any(type(v) is not int or v < 1 for v in sizes):
            raise ValueError(f"{name} requires positive integers, got {sizes}.")


def _initialize(model, linear):
    # SqueezeAndExcitation represents the source linear weights as 1x1 filters.
    rules = {
        nn.Conv1d: partial(
            nn.init.kaiming_normal_, mode="fan_out", nonlinearity="relu"
        ),
        (nn.Linear, nn.Conv2d): linear,
    }
    model.apply(partial(init_weights_, weights=rules, norms=(nn.BatchNorm1d,)))


def _backbone(
    n_chans,
    n_outputs,
    kernel_sizes,
    widths,
    depths,
    strides,
    pool_size,
    kernel_length,
    reduction,
    num_heads,
    drop_prob,
    init_std,
    activation,
):
    """Build the shared multiscale stem and gated temporal stages."""
    _positive_sizes(
        n_chans=(n_chans,),
        n_outputs=(n_outputs,),
        kernel_sizes=kernel_sizes,
        widths=widths,
        depths=depths,
        strides=strides,
        pool_size=(pool_size,),
        kernel_length=(kernel_length,),
        reduction=(reduction,),
        num_heads=(num_heads,),
    )
    if not len(widths) == len(depths) == len(strides):
        raise ValueError(
            f"widths, depths and strides must have equal length, got {widths}, {depths}, {strides}."
        )
    if widths[0] % len(kernel_sizes):
        raise ValueError(
            f"kernel_sizes count must divide first width {widths[0]}, got {kernel_sizes}."
        )
    if kernel_length % 2 == 0 or any(k % 2 == 0 for k in kernel_sizes):
        raise ValueError(
            f"kernel_sizes and kernel_length must be odd, got {kernel_sizes} and {kernel_length}."
        )
    if reduction > min(widths):
        raise ValueError(
            f"reduction={reduction} must not exceed the smallest width {min(widths)}."
        )
    if widths[-1] % num_heads:
        raise ValueError(
            f"num_heads={num_heads} must divide the last width {widths[-1]}."
        )
    if not 0 <= drop_prob < 1:
        raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")
    if not math.isfinite(init_std) or init_std <= 0:
        raise ValueError(f"init_std must be finite and positive, got {init_std}.")
    if not isinstance(activation, type) or not issubclass(activation, nn.Module):
        raise ValueError(f"activation must be an nn.Module class, got {activation!r}.")
    # Each branch contributes an equal share of the first stage width.
    prev = widths[0]
    layers = [
        _MultiScaleStem(n_chans, prev // len(kernel_sizes), kernel_sizes, activation),
        nn.MaxPool1d(pool_size),
    ]
    for width, depth, stride in zip(widths, depths, strides):
        for i in range(depth):
            layers.append(
                _GatedConv(
                    prev,
                    width,
                    kernel_length,
                    stride if i == 0 else 1,
                    reduction,
                    activation,
                )
            )
            prev = width
    return _Backbone(layers, pool_size * (math.prod(strides) + 1))


class _Backbone(nn.Sequential):
    """Use running statistics when a single window yields a single token."""

    def __init__(self, layers, two_tokens):
        super().__init__(*layers)
        self.two_tokens = two_tokens

    @_disable_batch_norm_training_if_batch_size_one
    def _single_window(self, x: torch.Tensor) -> torch.Tensor:
        return self._features(x)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self:
            x = layer(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.size(0) == 1 and x.size(-1) < self.two_tokens:
            return self._single_window(x)
        return self._features(x)


class _MultiScaleStem(nn.ModuleList):
    """Join independent temporal kernels from (B, C, T) to (B, width, T)."""

    def __init__(self, n_chans, channels, kernels, activation):
        # Symmetric padding preserves T for each odd kernel.
        super().__init__(
            nn.Sequential(
                nn.Conv1d(n_chans, channels, k, padding=k // 2, bias=False),
                nn.BatchNorm1d(channels),
                activation(),
            )
            for k in kernels
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stack parallel features along the filter axis (B, width, T).
        return torch.cat([branch(x) for branch in self], dim=1)


class _GatedConv(nn.Module):
    """Gate two convolutions and project the shortcut when resolution changes.

    Unlike an identity residual, maps (B, C, T) to (B, D, ceil(T / stride)).
    """

    def __init__(self, c, d, k, stride, reduction, activation):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(c, d, k, stride, k // 2, bias=False),
            nn.BatchNorm1d(d),
            activation(),
            nn.Conv1d(d, d, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(d),
        )
        self.shortcut = (
            nn.Identity()
            if stride == 1 and c == d
            else nn.Sequential(
                nn.Conv1d(c, d, 1, stride, bias=False), nn.BatchNorm1d(d)
            )
        )
        self.se = SqueezeAndExcitation(d, reduction)
        self.activation = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gate feature maps using the shared 2D module on a singleton axis (B, D, L).
        y = self.se(self.main(x).unsqueeze(2)).squeeze(2)
        # Combine with the stride-matched shortcut (B, D, L).
        return self.activation(y + self.shortcut(x))
