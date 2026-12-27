# Authors: Robert Fonod (original implementation), Braindecode contributors
# License: MIT, Copyright (c) 2022-2026 Robert Fonod. See NOTICE.txt.
# Adapted from https://github.com/rfonod/deepsleep2 at df3aabe5.
"""DeepSleep 2.0 for sample-level sleep arousal detection."""

from __future__ import annotations

import math
from functools import partial
from numbers import Integral, Real

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import _disable_batch_norm_training_if_batch_size_one


class DeepSleep2(EEGModuleMixin, nn.Module, license="mit"):
    r"""DeepSleep 2.0 from Fonod (2022) [deepsleep2]_.

    :bdg-success:`Convolution`

    .. versionadded:: 2.2.0

    DeepSleep 2.0 detects non-apnea sleep arousals in polysomnography (PSG).
    It returns a logit at every input sample. The reference [deepsleep2code]_
    calls this network ``DeepSleepNet``. In Braindecode,
    :class:`~braindecode.models.DeepSleepNet` is a separate sleep stager.

    .. rubric:: Architecture Overview

    A one-dimensional U-Net uses skip connections to restore the time
    resolution after four pooling stages. For a batch B of T samples
    with the default linear decoder, the shapes are::

        Input             (B, n_chans, T)
        Encoder skips     (B, 15, T), (B, 30, T/4), (B, 60, T/32), (B, 120, T/512)
        Bottleneck        (B, 120, T/16384)
        Decoder           (B, 60, T/512), (B, 30, T/32), (B, 15, T/4), (B, 15, T)
        Logits            (B, n_outputs, T)

    .. rubric:: Macro Components

    ``DeepSleep2.encoders``, ``DeepSleep2.pools`` and ``DeepSleep2.bottleneck``
        **Operations.** Each resolution uses two bias-free convolutions,
        each followed by batch normalization and ReLU. Max pooling separates
        resolutions. **Role.** Capture context over progressively longer
        intervals while retaining features before each pooling operation.
    ``DeepSleep2.upsamplers`` and ``DeepSleep2.decoders``
        **Operations.** Upsample, concatenate the matching encoder features
        first, then apply two more convolution blocks. **Role.** Combine
        coarse context with the timing of short events.
    ``DeepSleep2.final_layer``
        **Operations.** A pointwise convolution after optional dropout.
        **Role.** Score each sample. Apply sigmoid for binary probabilities
        (``comp_score=True`` in the reference).

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Both earlier and later samples contribute to predictions.
      The pooling factors multiply to 16,384 by default. Supply a positive
      multiple of this length so all skip connections align.
    - **Spatial.** The first convolution mixes the input channels. Preserve
      their order and referencing across recordings.
    - **Spectral.** The temporal filters operate on the waveforms directly.

    .. rubric:: Additional Mechanisms

    The PhysioNet 2018 protocol uses 13 channels at 200 Hz in the order
    F3-M2, F4-M1, C3-M2, C4-M1, O1-M2, O2-M1, E1-M2, chin EMG, abdominal
    effort, chest effort, airflow, oxygen saturation and ECG. The reference
    centers each recording in a zero-padded window of :math:`2^{23}` samples
    and optionally standardizes channels. Prepare the signals externally,
    use ``n_outputs=1``, and exclude padding and unscored samples (label -1)
    from loss and evaluation. A shorter window changes the available context.

    Batch normalization uses running statistics for single-window batches,
    including the shortest window with one bottleneck sample.

    .. rubric:: Pretrained Weights

    The authors distribute checkpoints with [deepsleep2code]_. This class
    provides the architecture with random initialization.

    Parameters
    ----------
    n_filters : tuple of int, default=(15, 30, 60, 120)
        Feature widths of the encoder skip connections, from fine to coarse.
    pool_sizes : tuple of int, default=(4, 8, 16, 32)
        Positive even pooling widths and strides, one per encoder stage.
    kernel_size : int, default=7
        Positive odd convolution width at each resolution.
    linear : bool, default=True
        Linear interpolation with aligned endpoints. If False, double the
        bottleneck width and learn the upsampling by transposed convolutions.
    activation : type[nn.Module], default=nn.ReLU
        Activation after batch normalization.
    norm_eps : float, default=1e-5
        Positive epsilon for batch normalization.
    drop_prob : float, default=0.0
        Probability of dropout before the output projection.

    References
    ----------
    .. [deepsleep2] Fonod, R. (2022). DeepSleep 2.0: Automated Sleep Arousal
       Segmentation via Deep Learning. AI, 3(1), 164–179.
       https://doi.org/10.3390/ai3010010
    .. [deepsleep2code] Fonod, R. DeepSleep 2.0, MIT license.
       https://github.com/rfonod/deepsleep2/blob/df3aabe50593f44c76529b947d3434765491f299/architectures/architecture_v1.py
    """

    _time_axis = "fixed"  # A declared window must align all four pooling levels.
    _channel_axis = "fixed"  # First convolution mixes the montage.
    _feature_axis = 1  # Pool the decoder features over samples.

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_filters: tuple[int, ...] = (15, 30, 60, 120),
        pool_sizes: tuple[int, ...] = (4, 8, 16, 32),
        kernel_size: int = 7,
        linear: bool = True,
        activation: type[nn.Module] = nn.ReLU,
        norm_eps: float = 1e-5,
        drop_prob: float = 0.0,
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

        for name, sizes in (
            ("n_filters", n_filters),
            ("pool_sizes", pool_sizes),
            ("n_chans", (self.n_chans,)),
            ("n_times", (self.n_times,)),
            ("n_outputs", (self.n_outputs,)),
            ("kernel_size", (kernel_size,)),
        ):
            if (
                not isinstance(sizes, (tuple, list))
                or not sizes
                or any(
                    isinstance(v, bool) or not isinstance(v, Integral) or v <= 0
                    for v in sizes
                )
            ):
                raise ValueError(f"{name} needs positive integers, got {sizes}.")
        if len(n_filters) != len(pool_sizes):
            raise ValueError(
                f"n_filters={n_filters} and pool_sizes={pool_sizes} must have equal lengths."
            )
        if any(size % 2 for size in pool_sizes):
            raise ValueError(f"pool_sizes={pool_sizes} must all be even.")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size={kernel_size} must be odd.")
        if not isinstance(linear, bool):
            raise ValueError(f"linear={linear!r} must be a boolean.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"activation={activation!r} must be an nn.Module class.")
        if not isinstance(norm_eps, Real) or not 0 < norm_eps < math.inf:
            raise ValueError(f"norm_eps={norm_eps} must be finite and positive.")
        if not isinstance(drop_prob, Real) or not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob={drop_prob} must be in [0, 1).")

        # A partial pooling window would lose labels and misalign the skips.
        self.on_non_divisible = "error"
        stride = math.prod(pool_sizes)
        if self.n_times % stride:
            raise ValueError(
                f"n_times={self.n_times} must be divisible by {stride}, the product of pool_sizes."
            )

        pair = partial(
            _double_conv,
            kernel_size=kernel_size,
            activation=activation,
            norm_eps=norm_eps,
        )
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        width = self.n_chans
        for filters, pool in zip(n_filters, pool_sizes):
            self.encoders.append(pair(width, filters, filters))
            self.pools.append(nn.MaxPool1d(pool))
            width = filters

        # Transposed convolutions halve the bottleneck width before the first skip.
        bottleneck = width if linear else 2 * width
        self.bottleneck = pair(width, bottleneck, bottleneck)
        self.upsamplers = nn.ModuleList()
        self.decoders = nn.ModuleList()
        width = bottleneck
        for i in reversed(range(len(n_filters))):
            skip = n_filters[i]
            factor = pool_sizes[i]
            if linear:
                self.upsamplers.append(
                    nn.Upsample(
                        scale_factor=float(factor), mode="linear", align_corners=True
                    )
                )
                output = n_filters[max(i - 1, 0)]
            else:
                self.upsamplers.append(
                    nn.ConvTranspose1d(width, skip, factor, stride=factor)
                )
                output = skip
            self.decoders.append(pair(2 * skip, skip, output))
            width = output
        self.dropout = nn.Dropout(float(drop_prob))
        self.final_layer = nn.Conv1d(width, self.n_outputs, kernel_size=1)
        self._init_parameters()

    def _init_parameters(self) -> None:
        # The reference uses ReLU gain for all Conv1d weights, including the head.
        for layer in self.modules():
            if isinstance(layer, nn.Conv1d):
                nn.init.xavier_uniform_(
                    layer.weight, gain=nn.init.calculate_gain("relu")
                )

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for encode, pool in zip(self.encoders, self.pools):
            # Keep the features at the current resolution (B, filters, time).
            skip = encode(x)
            skips.append(skip)
            # Reduce the temporal resolution (B, filters, time // pool_size).
            x = pool(skip)
        # Encode the coarsest context (B, bottleneck width, T // total stride).
        x = self.bottleneck(x)
        for upsample, decode in zip(self.upsamplers, self.decoders):
            # Restore the resolution of the next skip (B, filters, time).
            x = upsample(x)
            # Join encoder and decoder features (B, 2 * filters, time).
            x = torch.cat((skips.pop(), x), dim=1)
            # Fuse features at this scale (B, output width, time).
            x = decode(x)
        # Return one logit per class and sample (B, n_outputs, T).
        return self.final_layer(self.dropout(x))


def _double_conv(
    in_channels: int,
    middle: int,
    out_channels: int,
    *,
    kernel_size: int,
    activation: type[nn.Module],
    norm_eps: float,
) -> nn.Sequential:
    """Two convolution, normalization and activation steps, preserving time."""
    layers: list[nn.Module] = []
    for width in (middle, out_channels):
        layers.extend(
            [
                nn.Conv1d(
                    in_channels,
                    width,
                    kernel_size,
                    padding=kernel_size // 2,
                    bias=False,
                ),
                nn.BatchNorm1d(width, eps=norm_eps),
                activation(),
            ]
        )
        in_channels = width
    return nn.Sequential(*layers)
