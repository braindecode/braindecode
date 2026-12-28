# Authors: Lars Kaulen, Justus T. C. Schwabedal and Stephan Bialonski
# License: MIT
# Adapted from https://github.com/dslaborg/sumo/tree/1f1a61c1f576245cb82be39e7548fba4fda79db5/sumo/model
"""Single-channel sleep spindle segmentation with a slim U-Net."""

from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import _disable_batch_norm_training_if_batch_size_one


class SUMO(EEGModuleMixin, nn.Module, license="mit"):
    r"""SUMO from Kaulen et al. (2022) [sumo]_.

    :bdg-success:`Convolution`

    .. versionadded:: 2.2.0

    The Slim U-Net trained on MODA assigns a score to each EEG sample for
    sleep spindle detection. Supply one EEG channel. For the reference
    pipeline, bandpass filter at 0.3–30 Hz, resample to 100 Hz and z-score
    before calling the model. Use two outputs for background and spindle.

    .. rubric:: Architecture Overview

    With the default pools, reflection extends T samples to the next
    multiple L of 16, placing an odd extra sample on the right::

        EEG                  (batch, 1, T)
        Padded stem          (batch, 16, L)
        Encoder              (batch, 32, L / 4) -> (batch, 64, L / 16)
        Decoder              (batch, 32, L / 4) -> (batch, 16, L)
        Crop                 (batch, 16, T)
        Scores and smoothing (batch, n_outputs, T)

    .. rubric:: Macro Components

    - **SUMO.stem** and **SUMO.encoders**. Two dilated convolutions per
      resolution extract features. Each max pool doubles the subsequent
      channel width to encode longer patterns.
    - **SUMO.decoders**. Nearest-neighbor upsampling and a convolution
      restore each finer resolution. Two convolutions combine the matching
      skip features with the upsampled maps to recover event boundaries.
    - **SUMO.final_layer**. A pointwise convolution and the reference
      activation score individual samples after cropping the reflection.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time**. Each sample can use context on both sides. Predictions near
      the edges depend on the chosen segment boundaries.
    - **Space**. The input is a single EEG derivation.
    - **Frequency**. Temporal filters operate on the waveform directly.

    .. rubric:: Additional Mechanisms

    The reference [sumocode]_ uses ``dense_logits`` for training losses
    and averages the activated scores for prediction. By default training
    returns the former and evaluation the latter. Pass ``smooth=False``
    for unsmoothed validation scores. The default average spans samples
    :math:`t-20` through :math:`t+21` with zero padding. No thresholding or
    event matching is performed. Single-trial batches use running batch
    normalization statistics to support one-sample bottlenecks.

    .. rubric:: Long recordings

    Independent windows restart pooling and smooth against zeros at each
    cut. For the default model at 100 Hz, use 20 s chunks with 4 s of
    context on each side where available. Both lengths are multiples of
    the pooling factor. Given a trained ``model`` and preprocessed input
    ``x`` of shape ``(batch, 1, time)``, reflect the ends once, retain each
    chunk's center and smooth after removing the padding. Repeat
    separately for each uninterrupted recording.

    .. code-block:: python

        import torch

        model.eval()
        step, context = 2000, 400
        n = x.size(-1)
        extra = -n % model.factor
        left = extra // 2
        padded = torch.nn.functional.pad(x, (left, extra - left), mode="reflect")
        chunks = []
        with torch.inference_mode():
            for start in range(0, padded.size(-1), step):
                lo = max(0, start - context)
                window = padded[..., lo : start + step + context]
                dense = model(window, smooth=False)
                offset = start - lo
                chunks.append(dense[..., offset : offset + step])
            scores = model.smoothing(torch.cat(chunks, dim=-1)[..., left : left + n])

    .. rubric:: Pretrained Weights

    This class initializes random parameters. The authors' trained
    ``output/final.ckpt`` is available with their
    `prediction script <https://github.com/dslaborg/sumo/tree/1f1a61c1f576245cb82be39e7548fba4fda79db5#readme>`_.
    Braindecode does not load that checkpoint directly.

    Parameters
    ----------
    n_filters : int, default=16
        Initial width (``channel_size`` in the reference).
    pools : tuple of int, default=(4, 4)
        Pool widths and strides. The tuple length sets the reference
        ``depth``. The input must be long enough for reflection, at least
        six samples for the default schedule.
    kernel_size : int, default=5
        Kernel width of each convolution in a pair. Upsampling convolutions
        use the matching pool widths.
    dilation : int, default=2
        Kernel spacing in the stem and encoder. Decoder kernels are contiguous.
    moving_avg_size : int, default=42
        Width in samples of the prediction average. One leaves scores unchanged.
    activation : type of nn.Module, default=nn.ReLU
        Activation after each convolution, including the output layer.
    drop_prob : float, default=0.0
        Optional dropout on bottleneck features before decoding.

    References
    ----------
    .. [sumo] Kaulen, L., Schwabedal, J. T. C., Schneider, J., Ritter, P.
       and Bialonski, S. (2022). Advanced sleep spindle identification
       with neural networks. Scientific Reports 12, 7686.
       https://doi.org/10.1038/s41598-022-11210-y
    .. [sumocode] Kaulen, L., Schwabedal, J. T. C. and Bialonski, S.
       SUMO reference implementation (MIT).
       https://github.com/dslaborg/sumo/tree/1f1a61c1f576245cb82be39e7548fba4fda79db5
    """

    _time_axis = "dense"
    _channel_axis = "fixed"
    _feature_axis = 1

    def __init__(
        self,
        # Braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model parameters
        n_filters: int = 16,
        pools: tuple[int, ...] = (4, 4),
        kernel_size: int = 5,
        dilation: int = 2,
        moving_avg_size: int = 42,
        activation: type[nn.Module] = nn.ReLU,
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

        if self.n_chans != 1:
            raise ValueError(f"SUMO requires n_chans=1, got {self.n_chans}.")
        rate = self._signal_param("sfreq")
        if rate is not None and rate != 100:
            raise ValueError(f"sfreq={rate} must be 100 Hz.")
        for name, value in (
            ("n_outputs", self.n_outputs),
            ("n_filters", n_filters),
            ("kernel_size", kernel_size),
            ("dilation", dilation),
            ("moving_avg_size", moving_avg_size),
        ):
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value}.")
        if not pools or any(
            not isinstance(p, Integral) or isinstance(p, bool) or p < 1 for p in pools
        ):
            raise ValueError(f"pools must contain positive integers, got {pools}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"activation must be a module class, got {activation}.")
        if not isinstance(drop_prob, Real) or not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")

        self.pools = tuple(pools)
        self.factor = int(math.prod(pools))
        # Reflection needs ceil((factor - T) / 2) < T, i.e. 3T >= factor + 2.
        self._min_n_times = (self.factor + 4) // 3
        self._check_declared_n_times()

        def conv(in_ch: int, out_ch: int, k: int, d: int) -> nn.Sequential:
            # Total padding d * (k - 1) preserves samples, extra cell on the right.
            total = d * (k - 1)
            return nn.Sequential(
                nn.ConstantPad1d((total // 2, total - total // 2), 0.0),
                nn.Conv1d(in_ch, out_ch, k, dilation=d),
                activation(),
                nn.BatchNorm1d(out_ch),
            )

        def pair(in_ch: int, out_ch: int, d: int) -> nn.Sequential:
            return nn.Sequential(
                conv(in_ch, out_ch, kernel_size, d),
                conv(out_ch, out_ch, kernel_size, d),
            )

        self.stem = pair(self.n_chans, n_filters, dilation)
        self.encoders = nn.ModuleList()
        width = n_filters
        for _ in pools:
            self.encoders.append(pair(width, 2 * width, dilation))
            width *= 2
        self.dropout = nn.Dropout(drop_prob)
        self.decoders = nn.ModuleList()
        for pool in reversed(pools):
            # Each upsampling convolution halves width. The skip restores it.
            up = nn.Sequential(
                nn.Upsample(scale_factor=float(pool), mode="nearest"),
                conv(width, width // 2, pool, 1),
            )
            self.decoders.append(nn.ModuleList([up, pair(width, width // 2, 1)]))
            width //= 2
        self.final_layer = nn.Sequential(
            nn.Conv1d(width, self.n_outputs, 1), activation()
        )
        span = moving_avg_size - 1
        self.smoothing = nn.Sequential(
            nn.ConstantPad1d((span // 2, span - span // 2), 0.0),
            nn.AvgPool1d(moving_avg_size, stride=1),
        )

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor, smooth: bool | None = None) -> torch.Tensor:
        """Map (batch, 1, time) to (batch, outputs, time).

        Set ``smooth`` to override the default of unsmoothed training scores
        and moving-average predictions in evaluation mode.
        """
        length = x.size(-1)
        # Round up to whole pooling windows, keeping length symbolic for export.
        padded = ((length + self.factor - 1) // self.factor) * self.factor
        left = (padded - length) // 2
        # Mirror positions around 0 and length - 1 without repeating the ends (L,).
        positions = (torch.arange(padded, device=x.device) - left).abs()
        indices = torch.minimum(positions, 2 * (length - 1) - positions)
        x = x.index_select(-1, indices)  # Extend the signal (B, 1, L).
        x = self.stem(x)  # Extract full-resolution features (B, F, L).
        skips = []
        for i, encoder in enumerate(self.encoders):
            skips.append(x)  # Keep the finer resolution (B, C, T).
            # MaxPool1d specializes time on export. Reduce non-overlapping
            # windows with the same first-maximum tie rule (B, C, T / pool).
            x = x.unflatten(-1, (-1, self.pools[i])).max(dim=-1).values
            x = encoder(x)  # Widen the pooled features (B, 2C, T / pool).
        x = self.dropout(x)  # Regularize the bottleneck (B, C_max, L / factor).
        for decoder in self.decoders:
            x = decoder[0](x)  # Restore the next resolution (B, C, T).
            x = torch.cat((skips.pop(), x), dim=1)  # Join skip features (B, 2C, T).
            x = decoder[1](x)  # Fuse both paths (B, C, T).
        # Gather the original interval even when no reflection was needed (B, F, length).
        x = x.index_select(-1, torch.arange(length, device=x.device) + left)
        scores = self.final_layer(x)  # Score every sample (B, outputs, length).
        if smooth is None:
            smooth = not self.training
        if smooth:
            scores = self.smoothing(scores)  # Average over time (B, outputs, length).
        return scores
