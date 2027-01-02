# Authors: Yang Li, Wenming Zheng, Yuan Zong, Zhen Cui, Tong Zhang, Xiaoyan Zhou (original paper)
#          Braindecode developers (adapted from XJTU-EEG/LibEER and OrangeP0P/eeg-arena)
#
# License: MIT

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

import mne
import numpy as np
import torch
from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import check_n_chans
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    extract_channel_locations_from_chs_info,
)
from braindecode.util import resolve_montage_name


class BiDANN(EEGModuleMixin, nn.Module, license="mit"):
    r"""BiDANN from Li et al. (2018/2021) [li2018bidann]_.

    :bdg-secondary:`Recurrent`

    :Application: Emotion Recognition
    :Modality: EEG
    :Task: RNN
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs

    .. versionadded:: 2.2

    Bi-Hemisphere Domain Adversarial Neural Network (BiDANN) is an EEG emotion
    recognition architecture motivated by cerebral hemispheric asymmetry
    [li2018bidann]_. Left- and right-hemisphere channels are encoded by two
    separate stacked LSTM sequence extractors and a temporal projection layer
    before concatenation and classification. This class adapts the downstream
    ``BiDANNFeatureExtractor`` and ``BiDANNClassifer`` stack from the
    MIT-licensed ``XJTU-EEG/LibEER`` benchmark [libeer]_ together with raw-EEG
    hemisphere partitioning and temporal segment summary statistics from
    ``OrangeP0P/eeg-arena`` [eegarena]_. The unsupervised target-domain
    gradient-reversal discriminators (``LocalDiscriminator`` and
    ``GlobalDiscriminator``) are training-time domain-adaptation heads that
    require paired unlabeled target batches and are not part of single-input
    supervised ``forward``; ``return_features=True`` exposes the left, right,
    and concatenated hemisphere representations so callers can attach custom
    domain discriminators.

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/bidann_arch.png
        :align: center
        :alt: BiDANN architecture
        :width: 100%

    Given raw 3-D EEG :math:`x \in \mathbb{R}^{B \times C \times T}`, channels
    are partitioned into left (:math:`C_L`) and right (:math:`C_R`) hemisphere
    subsets, split into :math:`S` equal temporal segments of length
    :math:`L = \lfloor T / S \rfloor`, summarized by 5 per-segment statistics
    per channel, encoded independently by two :math:`N_{\mathrm{LSTM}}`-layer
    LSTMs of width :math:`H` with temporal projection :math:`S \to P`, and
    fused for classification::

        x (B, C, T)
          -> left / right channel index selection -> x_L (B, C_L, T), x_R (B, C_R, T)
          -> S temporal segments of length L = T // S, 5 stats/segment
             -> seq_L (B, S, 5 * C_L), seq_R (B, S, 5 * C_R)
          -> independent LSTMs + Linear(S -> P) + BatchNorm1d + activation + flatten
             -> left_feat (B, P * H), right_feat (B, P * H)
          -> hemisphere concatenation -> features (B, 2 * P * H)   [return_features]
          -> classifier MLP: (2 * h for h in classifier_hidden_dims) -> (B, 2 * h_last)
          -> final_layer -> logits (B, n_outputs)

    .. rubric:: Macro Components

    - ``BiDANN.left_extractor`` and ``BiDANN.right_extractor`` **Hemispheric sequence extractors**

      *Operations.* Each hemisphere tensor :math:`x_h \in \mathbb{R}^{B \times C_h \times T}`
      is cropped to :math:`S \cdot L` samples (:math:`L = \lfloor T / S \rfloor`),
      reshaped to :math:`(B, C_h, S, L)`, and summarized over the segment sample
      axis by five statistics per channel and segment:

      .. math::

          \mu = \frac{1}{L}\sum_{t=1}^{L} x_{h,t}, \quad
          \sigma = \sqrt{\max\!\left(\frac{1}{L}\sum_{t=1}^{L} x_{h,t}^2 - \mu^2,\, \varepsilon_{\mathrm{stat}}\right)}, \quad
          \mathrm{RMS} = \sqrt{\max\!\left(\frac{1}{L}\sum_{t=1}^{L} x_{h,t}^2,\, \varepsilon_{\mathrm{stat}}\right)},

      together with :math:`\max_t x_{h,t}` and :math:`\min_t x_{h,t}`. Flattening
      the :math:`(C_h, 5)` dimensions per segment yields a sequence
      :math:`(B, S, 5 C_h)` fed to an ``n_lstm_layers``-layer :class:`torch.nn.LSTM`
      of width ``hidden_dim`` (:math:`H`). As in ``LibEER``'s
      ``BiDANNFeatureExtractor``, the LSTM sequence :math:`(B, S, H)` is
      transposed to :math:`(B, H, S)`, projected across time by
      :math:`\mathrm{Linear}(S, P)` (``projected_steps`` :math:`P`), normalized
      with :class:`torch.nn.BatchNorm1d`, passed through ``activation``,
      transposed back to :math:`(B, P, H)`, and flattened to :math:`(B, P H)`.

      *Role.* Models intra-hemisphere temporal dynamics without sharing weights
      between left and right cortices, preserving hemispheric asymmetry.

    - ``BiDANN.classifier`` **Bi-hemisphere fusion MLP**

      *Operations.* Concatenates ``[left_feat, right_feat]`` into
      :math:`(B, 2 P H)` and applies ``Linear -> activation -> BatchNorm1d``
      blocks of width :math:`2 h` for each :math:`h` in
      ``classifier_hidden_dims`` (default ``(256, 64)`` -> widths ``512`` and
      ``128``, matching ``LibEER``'s ``BiDANNClassifer``).

      *Role.* Combines asymmetric left- and right-hemisphere representations into
      a joint discriminative embedding.

    - ``BiDANN.final_layer`` **Classification head**

      *Operations.* Single :class:`torch.nn.Linear` mapping the last classifier
      width (or :math:`2 P H` when ``classifier_hidden_dims=()``) to
      ``n_outputs``. *Role.* Produces per-window class logits without an internal
      softmax.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** divides windows of any length :math:`T \ge S` into
      :math:`S = \text{n\_segments}` non-overlapping segments of length
      :math:`\lfloor T / S \rfloor` (cropping :math:`T \bmod S` trailing
      samples), models step-to-step dynamics with a stacked LSTM, and reweights
      the :math:`S` steps into :math:`P` projected temporal slots.
    - **Spatial:** assigns electrodes to left (:math:`x \le \text{midline\_tol}`)
      and right (:math:`x \ge -\text{midline\_tol}`) groups from 3-D head
      coordinates in ``chs_info`` (falling back to case-insensitive MNE
      ``standard_1005`` montage lookup by channel name, and deterministically to
      even/odd channel indices — or ``(0,) / (0,)`` when ``n_chans == 1`` — when
      coordinates are unavailable or all electrodes fall on one side). Midline
      electrodes with :math:`|x| \le \text{midline\_tol}` enter both streams.
    - **Spectral / Amplitude:** replaces the offline 5-band (:math:`\delta,
      \theta, \alpha, \beta, \gamma`) differential-entropy preprocessing of the
      SEED benchmark with 5 online per-segment amplitude and energy statistics
      (:math:`\mu, \sigma, \mathrm{RMS}, \max, \min`), matching ``eeg-arena``'s
      raw-EEG adaptation while keeping the exact :math:`5 C_h` feature width per
      hemisphere expected by ``LibEER``.

    .. rubric:: Additional Mechanisms

    - **Domain-adversarial feature hooks:** ``model(x, return_features=True)``
      returns ``{"features": concat_hemispheres, "embedding":
      concat_hemispheres, "left_features": left_feat, "right_features":
      right_feat, "cls_token": None}``, matching the inputs to the left/right
      local discriminators :math:`(B, P H)` and global discriminator
      :math:`(B, 2 P H)` in [li2018bidann]_.
    - **Initialization:** Kaiming normal weights and zero biases on all LSTM
      and Linear layers via :meth:`_init_parameters` (invoked at construction
      and by :meth:`reset_parameters`), matching ``LibEER``.
    - **Input requirements:** 3-D tensor ``(batch, n_chans, n_times)`` with
      ``n_times >= n_segments`` (default ``9``; e.g., 9-s windows at 200 Hz give
      nine 1-s segments on SEED).

    Parameters
    ----------
    n_segments : int, default=9
        Number of equal temporal segments :math:`S` per window
        (``sample_length`` in ``LibEER``, ``segments`` in ``eeg-arena``). Also
        sets the minimum input length ``n_times >= n_segments``.
    hidden_dim : int, default=128
        LSTM hidden size :math:`H` per hemisphere (``hidden_size`` in
        ``LibEER`` and ``eeg-arena``).
    n_lstm_layers : int, default=2
        Number of stacked LSTM layers per hemisphere (``num_layers=2`` in
        ``LibEER``).
    projected_steps : int, default=8
        Output temporal dimension :math:`P` of each hemisphere's linear
        time-projection layer ``Linear(n_segments, projected_steps)``
        (``output_size`` in ``LibEER``, ``projected_steps`` in ``eeg-arena``).
    classifier_hidden_dims : tuple of int, default=(256, 64)
        Base per-hemisphere hidden widths of the fusion classifier; each stage
        has width ``2 * h`` after concatenating the two hemispheres
        (``(hidden_size1, hideen_size2)`` in ``LibEER``). Pass ``()`` for a
        direct linear readout from ``2 * projected_steps * hidden_dim``.
    left_channels : tuple of int or None, default=None
        Explicit 0-based channel indices routed to ``left_extractor``. Must be
        paired with ``right_channels`` when provided; when ``None``, indices
        are inferred from ``chs_info`` coordinates or names.
    right_channels : tuple of int or None, default=None
        Explicit 0-based channel indices routed to ``right_extractor``. Must be
        paired with ``left_channels`` when provided.
    midline_tol : float, default=1e-4
        Coordinate tolerance in metres along the left-right (:math:`x`) head
        axis: channels with :math:`x \le \text{midline\_tol}` join the left
        hemisphere and channels with :math:`x \ge -\text{midline\_tol}` join
        the right hemisphere.
    stat_eps : float, default=1e-6
        Numerical floor inside the square root for per-segment standard
        deviation and RMS statistics.
    batch_norm_eps : float, default=1e-5
        ``eps`` argument for every :class:`torch.nn.BatchNorm1d` layer in the
        hemisphere extractors and classifier.
    drop_prob : float, default=0.3
        Inter-layer dropout probability of the hemispheric LSTMs when
        ``n_lstm_layers > 1`` (``dropout`` in ``LibEER`` and ``eeg-arena``).
    activation : type[nn.Module], default=nn.ReLU
        Activation class applied after batch normalization in each hemisphere
        extractor and after each linear layer in ``classifier``.

    References
    ----------
    .. [li2018bidann] Li, Y., Zheng, W., Zong, Y., Cui, Z., Zhang, T., &
       Zhou, X. (2018/2021). A Bi-Hemisphere Domain Adversarial Neural Network
       Model for EEG Emotion Recognition. IEEE Transactions on Affective
       Computing, 12(2), 494-504. https://doi.org/10.1109/TAFFC.2018.2885474
    .. [libeer] Liu, H., et al. LibEER: A Benchmark and Library for EEG
       Emotion Recognition (``LibEER/models/BiDANN.py``, MIT License).
       https://github.com/XJTU-EEG/LibEER
    .. [eegarena] OrangeP0P. eeg-arena raw-EEG baseline zoo
       (``BiDANNBackbone``, MIT License).
       https://github.com/OrangeP0P/eeg-arena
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
        n_segments: PositiveInt = 9,
        hidden_dim: PositiveInt = 128,
        n_lstm_layers: PositiveInt = 2,
        projected_steps: PositiveInt = 8,
        classifier_hidden_dims: tuple[PositiveInt, ...] = (256, 64),
        left_channels: tuple[NonNegativeInt, ...] | None = None,
        right_channels: tuple[NonNegativeInt, ...] | None = None,
        midline_tol: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 1e-4,
        stat_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        batch_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        drop_prob: Probability = 0.3,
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

        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )

        self.n_segments = n_segments
        self.hidden_dim = hidden_dim
        self.n_lstm_layers = n_lstm_layers
        self.projected_steps = projected_steps
        self.classifier_hidden_dims = tuple(classifier_hidden_dims)
        self.left_channels = tuple(left_channels) if left_channels is not None else None
        self.right_channels = (
            tuple(right_channels) if right_channels is not None else None
        )
        self.midline_tol = midline_tol
        self.stat_eps = stat_eps
        self.batch_norm_eps = batch_norm_eps
        self.drop_prob = drop_prob
        self.activation = activation

        self._min_n_times = n_segments

        left_idx, right_idx = _resolve_hemisphere_indices(
            n_chans=self.n_chans,
            chs_info=self._signal_param("chs_info"),
            left_channels=self.left_channels,
            right_channels=self.right_channels,
            midline_tol=midline_tol,
        )
        self.register_buffer(
            "left_indices", torch.tensor(left_idx, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "right_indices", torch.tensor(right_idx, dtype=torch.long), persistent=False
        )

        # Independent left- and right-hemisphere sequence extractors (LibEER BiDANNFeatureExtractor)
        self.left_extractor = _HemisphereExtractor(
            n_hemi_chans=len(left_idx),
            n_segments=n_segments,
            hidden_dim=hidden_dim,
            n_lstm_layers=n_lstm_layers,
            projected_steps=projected_steps,
            drop_prob=drop_prob,
            stat_eps=stat_eps,
            batch_norm_eps=batch_norm_eps,
            activation=activation,
        )
        self.right_extractor = _HemisphereExtractor(
            n_hemi_chans=len(right_idx),
            n_segments=n_segments,
            hidden_dim=hidden_dim,
            n_lstm_layers=n_lstm_layers,
            projected_steps=projected_steps,
            drop_prob=drop_prob,
            stat_eps=stat_eps,
            batch_norm_eps=batch_norm_eps,
            activation=activation,
        )

        # Hemispheric fusion MLP (LibEER BiDANNClassifer: each hidden stage has width 2 * h)
        in_dim = 2 * projected_steps * hidden_dim
        layers: list[nn.Module] = []
        for h in self.classifier_hidden_dims:
            out_dim = 2 * h
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(activation())
            layers.append(nn.BatchNorm1d(out_dim, eps=batch_norm_eps))
            in_dim = out_dim
        self.classifier = nn.Sequential(*layers)
        self.final_layer = nn.Linear(in_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Initialize LSTM and Linear weights with Kaiming normal and zero biases (LibEER)."""
        for extractor in (self.left_extractor, self.right_extractor):
            for name, param in extractor.lstm.named_parameters():
                if "weight_ih" in name or "weight_hh" in name:
                    nn.init.kaiming_normal_(param)
                elif "bias" in name:
                    nn.init.zeros_(param)
            nn.init.kaiming_normal_(extractor.temporal_proj.weight)
            nn.init.zeros_(extractor.temporal_proj.bias)
        for module in (*self.classifier.modules(), self.final_layer):
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Classify raw EEG ``x`` or return hemispheric and concatenated features.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return a dictionary containing ``"features"`` and
            ``"embedding"`` of shape ``(batch, 2 * projected_steps * hidden_dim)``,
            ``"left_features"`` and ``"right_features"`` of shape
            ``(batch, projected_steps * hidden_dim)``, and ``"cls_token": None``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Class logits ``(batch, n_outputs)``, or the feature dictionary when
            ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"BiDANN expects a 3-D input (batch, n_chans, n_times), got {x.ndim}-D."
            )
        # Validate input channel count even under TorchScript
        check_n_chans(x, self.n_chans, "BiDANN")

        # Partition channels into left and right hemisphere subsets: (B, C_L, T), (B, C_R, T)
        x_left = x.index_select(1, self.left_indices)
        x_right = x.index_select(1, self.right_indices)

        # Encode each hemisphere via segment statistics + LSTM + temporal projection: (B, P * H)
        left_feat = self.left_extractor(x_left)
        right_feat = self.right_extractor(x_right)

        # Concatenate hemispheric representations for global fusion: (B, 2 * P * H)
        hemi_features = torch.cat((left_feat, right_feat), dim=1)
        if return_features:
            return {
                "features": hemi_features,
                "embedding": hemi_features,
                "left_features": left_feat,
                "right_features": right_feat,
                "cls_token": None,
            }

        # Apply classifier MLP stack: (B, 2 * h_last) or (B, 2 * P * H)
        hidden = self.classifier(hemi_features)
        # Project to output logits: (B, n_outputs)
        return self.final_layer(hidden)


class _HemisphereExtractor(nn.Module):
    """Hemispheric segment-statistics and LSTM temporal-projection extractor.

    Adapts ``BiDANNFeatureExtractor`` from ``LibEER`` together with raw-EEG
    temporal segment summary statistics; no shared ``braindecode.modules`` block
    combines 5-statistic segment pooling with an LSTM and transposed step
    projection.

    Steps:
        1. Crop ``x`` to ``n_segments * (T // n_segments)`` and reshape into
           ``n_segments`` equal segments -> ``(batch, n_hemi_chans, n_segments, seg_len)``.
        2. Compute 5 per-segment summary statistics ``(mean, std, rms, max, min)``
           and flatten channel-statistic pairs -> ``(batch, n_segments, n_hemi_chans * 5)``.
        3. Run stacked ``nn.LSTM`` -> ``(batch, n_segments, hidden_dim)``.
        4. Transpose to ``(batch, hidden_dim, n_segments)``, project steps with
           ``Linear(n_segments, projected_steps)``, normalize with ``BatchNorm1d``,
           apply ``activation``, transpose to ``(batch, projected_steps, hidden_dim)``,
           and flatten -> ``(batch, projected_steps * hidden_dim)``.

    Input shape: ``(batch, n_hemi_chans, n_times)``.
    Output shape: ``(batch, projected_steps * hidden_dim)``.
    """

    def __init__(
        self,
        n_hemi_chans: int,
        n_segments: int,
        hidden_dim: int,
        n_lstm_layers: int,
        projected_steps: int,
        drop_prob: float,
        stat_eps: float,
        batch_norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.n_segments = n_segments
        self.hidden_dim = hidden_dim
        self.projected_steps = projected_steps
        self.stat_eps = stat_eps
        lstm_dropout = drop_prob if n_lstm_layers > 1 else 0.0
        # 5 summary statistics per channel in each temporal segment
        self.lstm = nn.LSTM(
            input_size=n_hemi_chans * 5,
            hidden_size=hidden_dim,
            num_layers=n_lstm_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.temporal_proj = nn.Linear(n_segments, projected_steps)
        self.batch_norm = nn.BatchNorm1d(hidden_dim, eps=batch_norm_eps)
        self.activation = activation()

    def forward_sequence(self, seq: torch.Tensor) -> torch.Tensor:
        """Encode pre-extracted segment features ``(batch, n_segments, n_hemi_chans * 5)``."""
        # Run hemispheric stacked LSTM over temporal segments: (B, S, H)
        out, _ = self.lstm(seq)
        # Move temporal segments to the last axis for linear step projection: (B, H, S)
        out = out.transpose(1, 2)
        # Project S temporal segments into P steps: (B, H, P)
        out = self.temporal_proj(out)
        # Normalize across hidden channels and apply nonlinearity: (B, H, P)
        out = self.batch_norm(out)
        out = self.activation(out)
        # Restore step-major order as in LibEER before flattening: (B, P, H)
        out = out.transpose(1, 2)
        # Flatten projected temporal steps and hidden features: (B, P * H)
        return out.reshape(out.size(0), self.projected_steps * self.hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract segment statistics from raw hemisphere EEG and run ``forward_sequence``."""
        # Equal segment length with trailing remainder cropped: L = T // S
        seg_len = x.size(-1) // self.n_segments
        # Crop to an exact multiple of n_segments: (B, C_hemi, S * L)
        cropped = x.narrow(-1, 0, self.n_segments * seg_len)
        # Split into non-overlapping temporal segments: (B, C_hemi, S, L)
        segments = cropped.reshape(x.size(0), x.size(1), self.n_segments, seg_len)

        # Compute 5 per-segment time-domain energy/amplitude statistics: each (B, C_hemi, S)
        mean = segments.mean(dim=-1)
        mean_sq = segments.square().mean(dim=-1)
        std = torch.sqrt(torch.clamp(mean_sq - mean.square(), min=self.stat_eps))
        rms = torch.sqrt(torch.clamp(mean_sq, min=self.stat_eps))
        maxv = segments.amax(dim=-1)
        minv = segments.amin(dim=-1)

        # Stack the 5 statistics per channel and segment: (B, C_hemi, S, 5)
        feats = torch.stack((mean, std, rms, maxv, minv), dim=-1)
        # Reorder to segment-major sequence and flatten (C_hemi, 5): (B, S, C_hemi * 5)
        seq = feats.permute(0, 2, 1, 3).flatten(2)
        # Encode the segment feature sequence: (B, P * H)
        return self.forward_sequence(seq)


@lru_cache(maxsize=1)
def _standard_1005_positions() -> dict[str, np.ndarray]:
    """Case-insensitive ``standard_1005`` channel-name -> head-frame 3-D coordinates."""
    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    montage.apply_trans(mne.channels.compute_native_head_t(montage))
    return {
        name.lower(): np.asarray(pos, dtype=np.float64)
        for name, pos in montage.get_positions()["ch_pos"].items()
    }


def _resolve_hemisphere_indices(
    n_chans: int,
    chs_info: list[dict] | None,
    left_channels: tuple[int, ...] | None,
    right_channels: tuple[int, ...] | None,
    midline_tol: float,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate explicit hemisphere channel tuples or infer them from ``chs_info``."""
    if (left_channels is None) != (right_channels is None):
        raise ValueError(
            "left_channels and right_channels must both be provided or both be None."
        )
    if left_channels is not None and right_channels is not None:
        if len(left_channels) == 0 or len(right_channels) == 0:
            raise ValueError(
                "left_channels and right_channels must each contain at least one channel index."
            )
        for side_name, indices in (
            ("left_channels", left_channels),
            ("right_channels", right_channels),
        ):
            out_of_range = [idx for idx in indices if idx < 0 or idx >= n_chans]
            if out_of_range:
                raise ValueError(
                    f"{side_name} indices must be in [0, {n_chans - 1}], got {indices}."
                )
            if len(set(indices)) != len(indices):
                raise ValueError(
                    f"{side_name} must not contain duplicate channel indices, got {indices}."
                )
        return tuple(int(i) for i in left_channels), tuple(
            int(i) for i in right_channels
        )

    extracted = extract_channel_locations_from_chs_info(
        chs_info, num_channels=n_chans, fill_missing=True
    )
    if (
        extracted is not None
        and isinstance(chs_info, (list, tuple))
        and len(chs_info) >= n_chans
    ):
        positions = np.full((n_chans, 3), np.nan, dtype=np.float64)
        given = np.isfinite(extracted).all(axis=1) & (
            np.abs(extracted).max(axis=1) >= 1e-8
        )
        for idx in np.flatnonzero(given):
            positions[int(idx)] = np.asarray(
                chs_info[int(idx)]["loc"][:3], dtype=np.float64
            )
        if (~given).any():
            std_map = _standard_1005_positions()
            for idx in np.flatnonzero(~given):
                ch = chs_info[int(idx)]
                ch_name = ch.get("ch_name") if isinstance(ch, dict) else None
                if isinstance(ch_name, str) and ch_name.lower() in std_map:
                    positions[int(idx)] = std_map[ch_name.lower()]
        if np.isfinite(positions).all() and (
            np.abs(positions).max(axis=1).min() >= 1e-8
        ):
            left = tuple(
                i for i in range(n_chans) if float(positions[i, 0]) <= midline_tol
            )
            right = tuple(
                i for i in range(n_chans) if float(positions[i, 0]) >= -midline_tol
            )
            if left and right:
                return left, right

    if n_chans == 1:
        return (0,), (0,)
    return tuple(range(0, n_chans, 2)), tuple(range(1, n_chans, 2))
