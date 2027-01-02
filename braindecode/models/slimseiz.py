# Authors: EEG-Arena Authors (OrangeP0P/EEG-Arena)
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: MIT
"""SlimSeiz lightweight gated dilated convolutional network for EEG decoding."""

from __future__ import annotations

from typing import Annotated

import torch
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    check_n_chans,
)


class SlimSeiz(EEGModuleMixin, nn.Module):
    r"""SlimSeiz from Lu et al. (2025) [lu2025slimseiz]_ and EEG-Arena [chen2026eegarena]_.

    :bdg-success:`Convolution`

    :Application: Epilepsy
    :Modality: EEG
    :Task: Classification
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs

    .. figure:: ../_static/model/slimseiz_arch.png
       :align: center
       :alt: SlimSeiz Architecture
       :width: 640px

    .. versionadded:: 2.2

    Lightweight gated dilated 1-D convolutional EEG decoder inspired by
    **SlimSeiz** (*Efficient Channel-Adaptive Seizure Prediction Using a
    Mamba-Enhanced Network*, Lu et al., IEEE ISCAS 2025 [lu2025slimseiz]_),
    adapted from the dependency-free MIT-licensed PyTorch implementation in
    **EEG-Arena** (Chen et al., 2026 [chen2026eegarena]_). Unlike the original
    two-stage framework, this class implements the dependency-free gated
    dilated convolutional backbone and MLP readout without external Mamba/SSM
    kernels or Stage-1 channel selection.

    .. rubric:: Architecture Overview

    ``SlimSeiz`` encodes raw multi-channel EEG with a spatial-temporal stem, a
    stack of exponentially dilated gated depthwise-separable residual units
    with 1-D squeeze-and-excitation channel gating, a pointwise projection,
    concatenated global temporal mean and max pooling, and a one-hidden-layer
    MLP readout. Let :math:`B` denote batch size, :math:`C = \text{n\_chans}`,
    :math:`T = \text{n\_times}`, :math:`D = \text{embed\_dim}`, and
    :math:`H = \text{head\_hidden\_dim}`::

        x: (B, C, T)
          -> stem (Conv1d(k=7, pad=3) -> BatchNorm1d -> GELU)      : (B, D, T)
          -> blocks (depth gated dilated residual units, d=2^i)    : (B, D, T)
          -> proj (pointwise 1x1 Conv1d)                           : (B, D, T)
          -> dual temporal pool (concat [mean_t, max_t])           : (B, 2*D)
          -> head_mlp (Linear(2*D, H) -> ELU -> Dropout)           : (B, H)
          -> final_layer (Linear(H, n_outputs))                    : (B, n_outputs)

    .. rubric:: Macro Components

    - ``SlimSeiz.stem`` **(Temporal-Spatial Stem)**

      - *Operations:* Bias-free 1-D convolution across all ``n_chans`` sensors
        with odd kernel ``stem_kernel_size`` and symmetric padding
        ``stem_kernel_size // 2``, followed by :class:`torch.nn.BatchNorm1d`
        and ``activation``.
      - *Role:* Jointly mixes electrode signals and extracts local temporal
        features while preserving the input sequence length :math:`T`.

    - ``SlimSeiz.blocks`` **(Gated Dilated Temporal Stack)**

      - *Operations:* Stacks ``depth`` residual units with exponentially
        growing dilations :math:`d_i = \text{dilation\_base}^{i}` for
        :math:`i \in \{0, \dots, \text{depth} - 1\}`. Each unit applies a
        dilated depthwise convolution expanding channels from :math:`D` to
        :math:`2D` with symmetric padding ``(kernel_size // 2) * d_i``, splits
        channels into value :math:`v` and gate :math:`g` for WaveNet-style
        gating :math:`\tanh(v) \odot \sigma(g)`, projects with a pointwise
        :math:`1 \times 1` convolution, applies batch normalization and
        dropout, recalibrates channels via a 1-D squeeze-and-excitation gate
        with bottleneck width
        :math:`\max(\text{min\_squeeze\_channels}, \lfloor D / \text{se\_reduction} \rfloor)`,
        and adds the residual input.
      - *Role:* Expands the temporal receptive field exponentially to capture
        both brief spikes and longer oscillatory seizure dynamics with low
        parameter count.

    - ``SlimSeiz.proj`` **(Pointwise Projection and Dual Temporal Pooling)**

      - *Operations:* Applies a :math:`1 \times 1` convolution keeping width
        :math:`D`, then concatenates global temporal average pooling and global
        temporal max pooling along the feature axis to form a :math:`2D`
        trial descriptor.
      - *Role:* Summarizes both sustained background energy (mean) and
        transient high-amplitude events (max) regardless of window length.

    - ``SlimSeiz.head_mlp`` and ``SlimSeiz.final_layer`` **(MLP Readout)**

      - *Operations:* Maps the :math:`2D` pooled backbone features through
        ``Linear(2 * D, H) -> head_activation -> Dropout(drop_prob)`` followed
        by ``final_layer`` (:class:`torch.nn.Linear` from :math:`H` to
        ``n_outputs``).
      - *Role:* Projects pooled temporal descriptors to class logits while
        exposing ``final_layer`` for :meth:`reset_head` and feature extraction.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Multi-scale exponentially dilated depthwise convolutions
      preserve sample resolution :math:`T` before global mean and max pooling.
    - **Spatial:** ``stem`` mixes all ``n_chans`` electrodes in the first layer
      and each residual unit reweights latent feature channels via 1-D
      squeeze-and-excitation gating.
    - **Spectral:** Increasing temporal dilations
      :math:`1, 2, 4, \dots` act as implicit multi-band temporal filters across
      frequencies without an explicit STFT or filterbank front-end.

    .. rubric:: Additional Mechanisms

    - **Variable window length:** Symmetric odd-kernel padding and global
      mean/max temporal pooling allow inference on any window length
      :math:`T \ge 1` (``_time_axis = "free"``).
    - **Input expectations:** No internal z-scoring, channel masking, or
      adaptive channel selection is performed inside the model; preprocess raw
      EEG externally (e.g., 0.1--75 Hz bandpass and z-score normalization at
      200 Hz as in EEG-Arena [chen2026eegarena]_).

    Parameters
    ----------
    embed_dim : int, default=96
        Latent feature width of the convolutional backbone (``hidden_dim`` in
        the EEG-Arena reference).
    depth : int, default=4
        Number of stacked gated dilated temporal residual units (``depth`` in
        the EEG-Arena reference).
    stem_kernel_size : int, default=7
        Odd temporal kernel length of the stem convolution.
    kernel_size : int, default=5
        Odd depthwise temporal kernel length inside each gated dilated unit.
    dilation_base : int, default=2
        Exponential base for unit dilations (unit ``i`` uses dilation
        ``dilation_base ** i``).
    se_reduction : int, default=4
        Channel reduction divisor for the 1-D squeeze-and-excitation gate
        inside each residual unit.
    min_squeeze_channels : int, default=4
        Lower bound on the bottleneck width of the 1-D squeeze-and-excitation
        gate (``max(min_squeeze_channels, embed_dim // se_reduction)``).
    head_hidden_dim : int or None, default=None
        Hidden width of ``head_mlp`` before ``final_layer``. When ``None``,
        defaults to ``embed_dim`` as in the EEG-Arena reference.
    drop_prob : float, default=0.2
        Dropout probability in every residual unit and in ``head_mlp``
        (``dropout`` in the EEG-Arena reference).
    norm_eps : float, default=1e-5
        Numerical epsilon passed to every :class:`torch.nn.BatchNorm1d` layer.
    activation : type[nn.Module], default=nn.GELU
        Activation class used in ``stem`` and in each unit's 1-D
        squeeze-and-excitation bottleneck.
    head_activation : type[nn.Module], default=nn.ELU
        Activation class used in ``head_mlp`` (matching ``MLPClassifierHead``
        in the EEG-Arena reference).

    References
    ----------
    .. [lu2025slimseiz] Lu, G., Peng, J., Huang, B., Gao, C., Stefanov, T.,
       Hao, Y., & Chen, Q. (2025). SlimSeiz: Efficient Channel-Adaptive
       Seizure Prediction Using a Mamba-Enhanced Network. In *IEEE
       International Symposium on Circuits and Systems (ISCAS)*, 2025
       (arXiv:2410.09998). https://doi.org/10.1109/ISCAS56072.2025.11043364
    .. [chen2026eegarena] Chen, Z., Peng, S., Qin, C., Liu, R., Yang, R.,
       Tan, K. C., & Wu, J. (2026). Benchmarking EEG Foundation Models at
       Scale: Lessons from 20,000 Evaluations. *arXiv preprint
       arXiv:2609.32743*. https://doi.org/10.48550/arXiv.2609.32743
    """

    _time_axis = "free"
    _channel_axis = "fixed"

    def __init__(
        self,
        # braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # model-specific parameters
        embed_dim: PositiveInt = 96,
        depth: PositiveInt = 4,
        stem_kernel_size: OddInt = 7,
        kernel_size: OddInt = 5,
        dilation_base: PositiveInt = 2,
        se_reduction: PositiveInt = 4,
        min_squeeze_channels: PositiveInt = 4,
        head_hidden_dim: PositiveInt | None = None,
        drop_prob: Probability = 0.2,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        activation: type[nn.Module] = nn.GELU,
        head_activation: type[nn.Module] = nn.ELU,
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

        for name, act_cls in (
            ("activation", activation),
            ("head_activation", head_activation),
        ):
            if not isinstance(act_cls, type) or not issubclass(act_cls, nn.Module):
                raise ValueError(
                    f"{name} must be an nn.Module subclass, got {act_cls!r}."
                )

        self.embed_dim = int(embed_dim)
        self.depth = int(depth)
        self.stem_kernel_size = int(stem_kernel_size)
        self.kernel_size = int(kernel_size)
        self.dilation_base = int(dilation_base)
        self.se_reduction = int(se_reduction)
        self.min_squeeze_channels = int(min_squeeze_channels)
        self.head_hidden_dim = int(
            self.embed_dim if head_hidden_dim is None else head_hidden_dim
        )
        self.drop_prob = float(drop_prob)
        self.norm_eps = float(norm_eps)
        self.activation = activation
        self.head_activation = head_activation

        # Spatial-temporal stem: (B, C, T) -> (B, D, T)
        self.stem = nn.Sequential(
            nn.Conv1d(
                self.n_chans,
                self.embed_dim,
                kernel_size=self.stem_kernel_size,
                padding=self.stem_kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm1d(self.embed_dim, eps=self.norm_eps),
            self.activation(),
        )
        # Exponentially dilated gated temporal stack: (B, D, T) -> (B, D, T)
        self.blocks = nn.Sequential(
            *[
                _GatedDilatedConvUnit(
                    embed_dim=self.embed_dim,
                    kernel_size=self.kernel_size,
                    dilation=self.dilation_base**idx,
                    se_reduction=self.se_reduction,
                    min_squeeze_channels=self.min_squeeze_channels,
                    drop_prob=self.drop_prob,
                    norm_eps=self.norm_eps,
                    activation=self.activation,
                )
                for idx in range(self.depth)
            ]
        )
        # Pointwise channel mixing before temporal pooling: (B, D, T) -> (B, D, T)
        self.proj = nn.Conv1d(self.embed_dim, self.embed_dim, kernel_size=1)
        # Hidden MLP readout layer matching EEG-Arena's MLPClassifierHead: (B, 2*D) -> (B, H)
        self.head_mlp = nn.Sequential(
            nn.Linear(2 * self.embed_dim, self.head_hidden_dim),
            self.head_activation(),
            nn.Dropout(self.drop_prob),
        )
        # Linear classification head: (B, H) -> (B, n_outputs)
        self.final_layer = nn.Linear(self.head_hidden_dim, self.n_outputs)
        self._min_n_times = 1

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Decode raw multi-channel EEG windows with ``SlimSeiz``.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": head_feats,
            "backbone_features": pooled, "cls_token": None}``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits of shape ``(batch, n_outputs)``, or the feature dictionary
            when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"SlimSeiz expects 3-D input (batch, n_chans, n_times), got {x.shape}."
            )
        check_n_chans(x, self.n_chans, "SlimSeiz")
        # Spatial-temporal stem projection: (batch, D, T)
        h = self.stem(x)
        # Gated dilated temporal residual units: (batch, D, T)
        h = self.blocks(h)
        # Pointwise channel mixing: (batch, D, T)
        h = self.proj(h)
        # Concatenate global temporal mean and max statistics: (batch, 2 * D)
        pooled = torch.cat((h.mean(dim=-1), h.amax(dim=-1)), dim=1)
        # Hidden MLP readout representation: (batch, H)
        head_feats = self.head_mlp(pooled)
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": head_feats,
                "backbone_features": pooled,
                "cls_token": None,
            }
            return out
        # Linear classification logits: (batch, n_outputs)
        return self.final_layer(head_feats)


class _GatedDilatedConvUnit(nn.Module):
    """Gated dilated depthwise-separable temporal unit with SE channel gating.

    Steps: dilated depthwise ``Conv1d(D, 2*D, k, groups=D)`` -> channel split
    into value and gate -> ``tanh(value) * sigmoid(gate)`` -> pointwise
    ``Conv1d(D, D, 1)`` -> ``BatchNorm1d`` -> ``Dropout`` -> 1-D
    squeeze-and-excitation ``channel_gate`` -> residual addition.
    Input and output shapes: ``(batch, embed_dim, n_times)``.
    """

    def __init__(
        self,
        embed_dim: int,
        kernel_size: int,
        dilation: int,
        se_reduction: int,
        min_squeeze_channels: int,
        drop_prob: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            embed_dim,
            embed_dim * 2,
            kernel_size=kernel_size,
            padding=(kernel_size // 2) * dilation,
            dilation=dilation,
            groups=embed_dim,
        )
        self.pointwise = nn.Conv1d(embed_dim, embed_dim, kernel_size=1)
        self.norm = nn.BatchNorm1d(embed_dim, eps=norm_eps)
        self.dropout = nn.Dropout(drop_prob)
        squeeze = max(min_squeeze_channels, embed_dim // se_reduction)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(embed_dim, squeeze, kernel_size=1),
            activation(),
            nn.Conv1d(squeeze, embed_dim, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Preserve skip connection: (batch, D, T)
        residual = x
        # Dilated depthwise conv split into value and gate halves: 2 x (batch, D, T)
        value, gate = self.depthwise(x).chunk(2, dim=1)
        # WaveNet-style gated tanh-sigmoid activation: (batch, D, T)
        h = torch.tanh(value) * torch.sigmoid(gate)
        # Pointwise channel mixing, batch norm, and dropout: (batch, D, T)
        h = self.dropout(self.norm(self.pointwise(h)))
        # 1-D squeeze-and-excitation channel recalibration: (batch, D, T)
        h = h * self.channel_gate(h)
        # Residual addition: (batch, D, T)
        return residual + h
