# Authors: Alexander Neergaard Zahid et al. (original implementation)
# License: MIT, copyright (c) 2024, Alexander Neergaard Zahid
# Adapted from https://github.com/neergaard/msed (MIT).
"""Multi-modal sleep event detection from polysomnography."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin


class MSED(EEGModuleMixin, nn.Module, license="mit"):
    r"""MSED from Zahid et al. (2023) [msed2023]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent` :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2

    Split-stream detector for arousals, leg movements and sleep-disordered
    breathing, adapted from the authors' ``SplitStreamNet`` [msedcode]_.
    The reference uses ``n_chans=10, n_outputs=4, n_times=15360, sfreq=128``.
    Class zero is background. Breathing events share a single label.

    .. rubric:: Architecture Overview

    For a 120 s window and the default network::

        (batch, 10, 15360) -> split channels into groups of 5, 2 and 3
        -> three encoders, each (batch, 512, 120)
        -> concatenate and transpose (batch, 120, 1536)
        -> bidirectional GRU (batch, 120, 256)
        -> additive attention (batch, 4, 256)
        -> logits (batch, 104, 4), offsets (batch, 104, 2)

    .. rubric:: Macro Components

    ``MSED.streams``
        **Operations.** Channel projection, then strided temporal convolutions
        with batch normalization and activation. **Role.** Learn separate
        representations for the three signal groups.
    ``MSED.recurrent``
        **Operations.** A bidirectional GRU on concatenated features.
        **Role.** Combine evidence before and after each time step.
    ``MSED.final_layer``
        **Operations.** Linear, tanh, linear and temporal softmax give one
        weighted average per class. Two full-width projections read all
        averages. **Role.** Classify and localize each candidate interval.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Seven stride-two stages give one step per second at 128 Hz.
    - **Spatial.** Each projection mixes channels within one group.
    - **Spectral.** The temporal convolutions learn filters on prefiltered data.
    - **Modalities.** Supply C3, C4, EOGL, EOGR, Chin together, followed by
      LegL, LegR, then NasalP, Thor, Abdo. The reference filters EEG/EOG
      at 0.3–35 Hz and belts at 0.1–15 Hz, high-passes EMG at 10 Hz and nasal
      pressure at 0.03 Hz, and standardizes each channel over the recording.

    .. rubric:: Additional Mechanisms

    An anchor of duration ``d`` seconds has spacing ``s = d / factor_overlap``.
    For a window of length ``T`` seconds its normalized center and width are
    ``((i + 0.5) * s / T, d / T)`` for ``0 <= i < floor(T / s)``.
    The defaults give 80, 16 and 8 anchors respectively. Use
    ``model.decode(*model(x))`` for within-window suppression.
    This model omits recording-level stitching and preprocessing.

    .. rubric:: Pretrained Weights

    The authors provide a split-stream checkpoint [msedcode]_. This port
    initializes randomly and uses different parameter names and shapes.

    `License <https://github.com/neergaard/msed/blob/9b6eedc59affb737a4ac49df888b2ae64ad7a209/LICENSE>`_

    Parameters
    ----------
    encoder_widths : sequence of int, default=(8, 16, 32, 64, 128, 256, 512)
        Filters per temporal stage. The reference doubles ``filter_base=4``
        at each of ``k_max=7`` stages.
    kernel_size : int, default=3
        Odd temporal kernel length in samples.
    stride : int, default=2
        Temporal stride of each stage.
    recurrent_n_hidden : int, default=128
        GRU hidden width per direction.
    attention_n_hidden : int, default=128
        Hidden width of the additive attention.
    default_event_sizes : sequence of float, default=(3, 15, 30)
        Candidate durations in seconds, in anchor order.
    factor_overlap : float, default=2
        Duration divided by anchor spacing.
    activation : type[nn.Module], default=nn.ReLU
        Activation after channel mixing and each temporal stage.
    drop_prob : float, default=0.0
        Dropout after the GRU, disabled in the reference.
    norm_eps : float, default=1e-5
        Epsilon for batch normalization.

    References
    ----------
    .. [msed2023] Zahid, A. N., Jennum, P., Mignot, E., & Sørensen, H. B. D.
       (2023). MSED: A Multi-Modal Sleep Event Detection Model for Clinical
       Sleep Analysis. IEEE Transactions on Biomedical Engineering, 70(9),
       2508–2518. https://doi.org/10.1109/TBME.2023.3252368
    .. [msedcode] Zahid, A. N. MSED source, preprocessing and configuration.
       https://github.com/neergaard/msed/tree/9b6eedc59affb737a4ac49df888b2ae64ad7a209
    """

    _time_axis = "fixed"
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
        encoder_widths: Sequence[int] = (8, 16, 32, 64, 128, 256, 512),
        kernel_size: int = 3,
        stride: int = 2,
        recurrent_n_hidden: int = 128,
        attention_n_hidden: int = 128,
        default_event_sizes: Sequence[float] = (3, 15, 30),
        factor_overlap: float = 2,
        activation: type[nn.Module] = nn.ReLU,
        drop_prob: float = 0.0,
        norm_eps: float = 1e-5,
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

        self.group_sizes = (5, 2, 3)  # EEG/EOG/chin, legs, respiratory signals
        if not isinstance(self.n_chans, Integral) or self.n_chans != sum(
            self.group_sizes
        ):
            raise ValueError(
                f"n_chans must be 10 for the three PSG groups, got {self.n_chans}."
            )
        if self._n_outputs is not None and (
            not isinstance(self.n_outputs, Integral) or self.n_outputs < 2
        ):
            raise ValueError(
                f"n_outputs must include background and at least one event, got {self.n_outputs}."
            )
        if not encoder_widths or any(
            not isinstance(w, Integral) or isinstance(w, bool) or w < 1
            for w in encoder_widths
        ):
            raise ValueError(
                f"encoder_widths must contain positive integers, got {encoder_widths}."
            )
        for name, width in (
            ("n_times", self.n_times),
            ("kernel_size", kernel_size),
            ("stride", stride),
            ("recurrent_n_hidden", recurrent_n_hidden),
            ("attention_n_hidden", attention_n_hidden),
        ):
            if not isinstance(width, Integral) or isinstance(width, bool) or width < 1:
                raise ValueError(f"{name} must be a positive integer, got {width}.")
        if kernel_size % 2 == 0:
            raise ValueError(
                f"kernel_size must be positive and odd, got {kernel_size}."
            )
        for name, value in (
            ("sfreq", self.sfreq),
            ("factor_overlap", factor_overlap),
            ("norm_eps", norm_eps),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation}."
            )
        if not 0 <= drop_prob <= 1:
            raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}.")
        if not default_event_sizes or any(
            not math.isfinite(d) or d <= 0 for d in default_event_sizes
        ):
            raise ValueError(
                f"default_event_sizes must contain positive finite durations, got {default_event_sizes}."
            )

        anchors = []
        for duration in default_event_sizes:
            width = duration * self.sfreq
            spacing = width / factor_overlap
            count = int(self.n_times / spacing)
            if count < 1:
                raise ValueError(
                    f"n_times must be at least {math.ceil(spacing)} for a {duration} s anchor, got {self.n_times}."
                )
            anchors.extend(
                ((i + 0.5) * spacing / self.n_times, width / self.n_times)
                for i in range(count)
            )
        self.register_buffer("anchors", torch.tensor(anchors))

        self.streams = nn.ModuleList()
        for channels in self.group_sizes:
            # A pointwise convolution mixes all channels at each sample.
            layers = [nn.Conv1d(channels, channels, 1, bias=False), activation()]
            for width in encoder_widths:
                layers.extend(
                    [
                        nn.Conv1d(
                            channels,
                            width,
                            kernel_size,
                            stride=stride,
                            padding=kernel_size // 2,
                            bias=False,
                        ),
                        nn.BatchNorm1d(width, eps=norm_eps),
                        activation(),
                    ]
                )
                channels = width
            self.streams.append(nn.Sequential(*layers))
        self.recurrent = nn.GRU(
            len(self.streams) * int(encoder_widths[-1]),
            int(recurrent_n_hidden),
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(drop_prob)
        self.attention_n_hidden = attention_n_hidden
        self.final_layer = _EventHead(
            2 * recurrent_n_hidden, attention_n_hidden, len(anchors), self.n_outputs
        )

    def reset_head(self, n_outputs: int) -> None:
        """Rebuild class attention and both predictions for a new class count."""
        if n_outputs < 2:
            raise ValueError(
                f"n_outputs must include background and at least one event, got {n_outputs}."
            )
        self._set_n_outputs(n_outputs)
        self.final_layer = _EventHead(
            2 * self.recurrent.hidden_size,
            self.attention_n_hidden,
            len(self.anchors),
            n_outputs,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict from a batch of ten-channel windows.

        Returns class logits of shape ``(batch, anchors, n_outputs)`` with
        background first, then offsets of shape ``(batch, anchors, 2)``
        (center shift in anchor widths, log width ratio). The reference
        returns the two tensors in reverse order.
        """
        # Separate input groups: three (batch, group channels, samples) tensors.
        groups = x.split(self.group_sizes, dim=1)
        # Encode each group independently: (batch, filters, steps) per stream.
        encoded = [stream(groups[i]) for i, stream in enumerate(self.streams)]
        # Fuse the streams for the GRU: (batch, steps, 3 * filters).
        sequence = torch.cat(encoded, dim=1).transpose(1, 2)
        # Integrate both directions: (batch, steps, 2 * hidden).
        context, _ = self.recurrent(sequence)
        # Regularize the context: (batch, steps, 2 * hidden).
        context = self.dropout(context)
        # Predict classes and boundaries: (batch, anchors, n_outputs) and (..., 2).
        return self.final_layer(context)

    @torch.no_grad()
    def decode(
        self,
        logits: torch.Tensor,
        offsets: torch.Tensor,
        *,
        threshold: float | Sequence[float] = 0.7,
        max_iou: float = 0.5,
    ) -> list[list[tuple[float, float, int]]]:
        """Decode the two forward outputs into events for each batch item.

        Keep foreground softmax scores strictly above ``threshold``. Pass a
        scalar for all classes or one value per foreground class. The authors'
        inference script uses ``(0.64, 0.66, 0.90)`` for the released model.
        Within each class, suppress lower scores when intersection over union exceeds
        ``max_iou``. Each result is a list of ``(start, end, event_id)``
        tuples in class order, then descending score. Boundaries are fractions
        of the window and may extend beyond it. Foreground offsets must
        decode to finite, positive widths. Event IDs exclude background
        (0 arousal, 1 leg movement, 2 breathing event in the reference).
        """
        thresholds = (
            threshold
            if isinstance(threshold, Sequence)
            else [threshold] * (self.n_outputs - 1)
        )
        if len(thresholds) != self.n_outputs - 1 or any(
            not 0 <= t <= 1 for t in thresholds
        ):
            raise ValueError(
                f"threshold must be one value in [0, 1] or {self.n_outputs - 1} such values, got {threshold}."
            )
        if not 0 <= max_iou <= 1:
            raise ValueError(f"max_iou must be in [0, 1], got {max_iou}.")
        if logits.ndim != 3 or logits.shape[1:] != (len(self.anchors), self.n_outputs):
            raise ValueError(
                f"logits must have shape (batch, {len(self.anchors)}, {self.n_outputs}), got {logits.shape}."
            )
        if offsets.shape != (*logits.shape[:2], 2):
            raise ValueError(
                f"offsets must have shape {(*logits.shape[:2], 2)}, got {offsets.shape}."
            )
        # Exponentiate log widths in at least float32 to avoid half-precision overflow.
        offsets = offsets.to(torch.promote_types(offsets.dtype, torch.float32))
        centers = self.anchors[:, 0] + offsets[..., 0] * self.anchors[:, 1]
        half_widths = self.anchors[:, 1] * offsets[..., 1].exp() / 2
        starts, ends = (centers - half_widths).cpu(), (centers + half_widths).cpu()
        scores = logits.softmax(-1)[..., 1:].cpu()
        results = []
        for start, end, probabilities in zip(starts, ends, scores):
            events = []
            lengths = end - start
            for label, score in enumerate(probabilities.T):
                selected = torch.where(score > thresholds[label])[0]
                widths = lengths[selected]
                if not (torch.isfinite(widths) & (widths > 0)).all():
                    raise ValueError(
                        "offsets must decode to finite, positive event widths."
                    )
                order = selected[score[selected].argsort(descending=True)]
                while order.numel():
                    i, order = order[0], order[1:]
                    events.append((float(start[i]), float(end[i]), label))
                    overlap = torch.minimum(end[i], end[order]) - torch.maximum(
                        start[i], start[order]
                    )
                    intersection = overlap.clamp_min(0)
                    union = lengths[i] + lengths[order] - intersection
                    order = order[intersection / union <= max_iou]
            results.append(events)
        return results


class _EventHead(nn.Module):
    """Pool (batch, steps, features) per class and jointly predict anchor logits and shifts."""

    def __init__(self, features: int, hidden: int, anchors: int, classes: int) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(features, hidden, bias=False),
            nn.Tanh(),
            nn.Linear(hidden, classes, bias=False),
            nn.Softmax(dim=1),
        )
        # Both reference convolutions cover the entire class-by-feature matrix.
        self.classification = nn.Linear(classes * features, anchors * classes)
        self.localization = nn.Linear(classes * features, anchors * 2)
        self.n_anchors = anchors

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Normalize over steps separately for each class: (batch, steps, classes).
        weights = self.attention(x)
        # Pool the temporal context: (batch, classes, features).
        pooled = weights.transpose(1, 2) @ x
        # Join all class summaries: (batch, classes * features).
        pooled = pooled.flatten(1)
        # Classify each anchor: (batch, anchors, classes).
        logits = self.classification(pooled).reshape(x.shape[0], self.n_anchors, -1)
        # Localize each anchor: (batch, anchors, 2).
        offsets = self.localization(pooled).reshape(x.shape[0], self.n_anchors, 2)
        return logits, offsets
