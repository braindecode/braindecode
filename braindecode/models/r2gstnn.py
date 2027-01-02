# Authors: Yang Li, Wenming Zheng, Lei Wang, Yuan Zong, Zhen Cui (original paper)
#          Braindecode developers (adapted from XJTU-EEG/LibEER)
#
# License: MIT

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

import mne
import numpy as np
import torch
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import check_n_chans
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    extract_channel_locations_from_chs_info,
)
from braindecode.util import resolve_montage_name


class R2GSTNN(EEGModuleMixin, nn.Module, license="mit"):
    r"""R2G-STNN from Li et al. (2019/2022) [li2019r2gstnn]_.

    :bdg-secondary:`Recurrent` :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    :Application: Emotion Recognition
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs

    .. versionadded:: 2.2

    Regional-to-Global Spatial-Temporal Neural Network (R2G-STNN) models
    hierarchical EEG emotion dynamics across three levels [li2019r2gstnn]_:
    intra-region electrode dependencies via per-region bidirectional LSTMs,
    inter-region importance weighting and global cortical integration via
    additive region weighting plus a cross-region BiLSTM, and temporal
    evolution across :math:`S` time segments via paired regional and global
    temporal BiLSTMs. This class ports ``RegionFeatureLearner``,
    ``RegionAttention``, ``GlobalFeatureLearner``, ``TemporalFeatureLearner``,
    and the classifier head from the MIT-licensed ``XJTU-EEG/LibEER`` repository
    [libeerr2g]_ and pairs them with differentiable raw-EEG segment summary
    statistics so ``R2GSTNN`` operates directly on ``(batch, n_chans, n_times)``
    windows. The paired target-domain ``Discriminator`` (gradient reversal) is
    a two-batch unsupervised domain-adaptation head not part of single-input
    supervised ``forward``; ``return_features=True`` exposes the joint
    global-regional temporal representation that feeds both heads in
    [li2019r2gstnn]_.

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/r2gstnn_arch.png
        :align: center
        :alt: R2GSTNN architecture
        :width: 100%

    Given raw 3-D EEG :math:`x \in \mathbb{R}^{B \times C \times T}`, the window
    is split into :math:`S = \text{n\_segments}` equal temporal segments of
    length :math:`L = \lfloor T / S \rfloor`, summarized into 5 per-segment
    amplitude/energy statistics per electrode, partitioned into :math:`K`
    anatomical brain regions, encoded hierarchically from regions to the whole
    cortex, and aggregated across time before MLP classification::

        x (B, C, T)
          -> S temporal segments of length L = T // S, 5 stats/segment
             -> segment_features (B, S, C, 5)
          -> regional_learner: K per-region BiLSTMs (last electrode step)
             -> regional_feat (B * S, K, 2 * H_reg)
          -> regional_attention: additive region reweighting W = softmax(tanh(R P + b) Q)
             -> weighted_regions (B * S, K, 2 * H_reg)
          -> global_learner: cross-region BiLSTM + Linear(K -> k) + activation
             -> global_feat (B * S, H_glob, k)
          -> temporal_learner: regional BiLSTM + global BiLSTM across S segments + concat + drop
             -> embedding (B, H_glob_t + K * H_reg_t)   [return_features]
          -> classifier: MLP (Linear -> activation -> BatchNorm1d) x len(classifier_hidden_dims)
          -> final_layer -> logits (B, n_outputs)

    .. rubric:: Macro Components

    - ``R2GSTNN.regional_learner`` **Intra-region spatial BiLSTM bank**

      *Operations.* Reshapes segment features to :math:`(B S, C, 5)`. For each
      anatomical region :math:`r \in \{1, \dots, K\}` with channel index tuple
      :math:`\mathcal{I}_r`, selects :math:`(B S, |\mathcal{I}_r|, 5)`, runs a
      dedicated bidirectional :class:`torch.nn.LSTM` of per-direction width
      ``regional_hidden_dim`` (:math:`H_{\mathrm{reg}} = 100`), and retains the
      terminal spatial step :math:`[:, -1, :] \in \mathbb{R}^{B S \times 2 H_{\mathrm{reg}}}`.
      Stacking all :math:`K` regions gives
      :math:`R \in \mathbb{R}^{B S \times K \times 2 H_{\mathrm{reg}}}`.

      *Role.* Summarizes local neural activity within each functional cortical
      area using region-specific recurrent weights.

    - ``R2GSTNN.regional_attention`` **Additive inter-region weighting**

      *Operations.* Computes a region-to-region weight matrix
      :math:`W \in \mathbb{R}^{B S \times K \times K}` and reweights the
      regional states (``RegionAttention`` in ``LibEER``):

      .. math::

          W = \mathrm{softmax}_{\mathrm{row}}\!\left(\tanh(R P + b)\, Q\right),
          \qquad \tilde{R} = (R^{\top} W)^{\top},

      with :math:`P \in \mathbb{R}^{2 H_{\mathrm{reg}} \times K}`,
      :math:`b \in \mathbb{R}^{K}`, and :math:`Q \in \mathbb{R}^{K \times K}`.

      *Role.* Dynamically highlights emotion-salient brain regions and mixes
      complementary regional responses before global integration.

    - ``R2GSTNN.global_learner`` **Global spatial BiLSTM and slot compressor**

      *Operations.* Runs a bidirectional LSTM of total output width
      ``global_hidden_dim`` (:math:`H_{\mathrm{glob}} = 150`, per-direction
      :math:`H_{\mathrm{glob}} / 2`) across the :math:`K` weighted regions
      :math:`\tilde{R}`, transposes to :math:`(B S, H_{\mathrm{glob}}, K)`, and
      projects the :math:`K` regions into ``global_k`` (:math:`k = 3`) slots
      with ``Linear(K, k) -> activation``.

      *Role.* Captures whole-brain cross-region spatial dependencies in a
      compact :math:`(H_{\mathrm{glob}} \times k)` global state per time
      segment.

    - ``R2GSTNN.temporal_learner`` **Hierarchical regional & global temporal BiLSTMs**

      *Operations.* Unfolds the :math:`S` time segments for both streams:
      (1) per-region sequences :math:`(B K, S, 2 H_{\mathrm{reg}})` pass through
      a shared regional temporal BiLSTM of total width ``regional_temporal_dim``
      (:math:`H_{\mathrm{reg}, t} = 200`), taking the last step and flattening
      across regions to :math:`(B, K H_{\mathrm{reg}, t})`; (2) flattened
      global states :math:`(B, S, H_{\mathrm{glob}} k)` pass through a global
      temporal BiLSTM of total width ``global_temporal_dim``
      (:math:`H_{\mathrm{glob}, t} = 250`), taking the last step
      :math:`(B, H_{\mathrm{glob}, t})`. Concatenating ``[global_temporal,
      regional_temporal]`` and applying ``Dropout(drop_prob)`` produces the
      joint feature vector :math:`(B, H_{\mathrm{glob}, t} + K H_{\mathrm{reg}, t})`.

      *Role.* Integrates both local regional trajectories and whole-brain
      temporal dynamics over the :math:`S` window segments.

    - ``R2GSTNN.classifier`` and ``R2GSTNN.final_layer`` **Classification MLP and head**

      *Operations.* Applies ``Linear -> activation -> BatchNorm1d`` stages of
      widths ``classifier_hidden_dims`` (default ``(512, 128)``) followed by
      ``final_layer = Linear(last_dim, n_outputs)``.

      *Role.* Maps the hierarchical spatio-temporal embedding to class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** splits any window of length :math:`T \ge S` into
      :math:`S = \text{n\_segments}` equal segments (:math:`L = \lfloor T / S
      \rfloor`, cropping :math:`T \bmod S` trailing samples) and models
      inter-segment dynamics with bidirectional LSTMs at both regional and
      global levels.
    - **Spatial:** on 62-channel montages (`n_chans == 62`), defaults to the
      16-region SEED anatomical partition from [li2019r2gstnn]_ / ``LibEER``;
      on other channel counts, groups channels into up to ``max_regions``
      scalp regions using 3-D coordinates from ``chs_info`` (with MNE
      ``standard_1005`` name lookup and deterministic contiguous-index fallback
      when coordinates are absent). Custom partitions can be supplied via
      ``region_groups``.
    - **Spectral / Amplitude:** computes 5 online per-segment statistics per
      electrode (:math:`\mu, \sigma, \mathrm{RMS}, \max, \min`) matching the
      5-feature segment width of SEED's 5-band differential entropy inputs;
      callers with pre-extracted ``(batch, n_segments, n_chans, 5)`` band
      features can also invoke :meth:`forward_segment_features` directly.

    .. rubric:: Additional Mechanisms

    - **Feature dictionary:** ``model(x, return_features=True)`` returns
      ``{"features": joint_temporal, "embedding": joint_temporal,
      "regional_features": regional_temporal, "global_features":
      global_temporal, "cls_token": None}``, matching the tensor fed to both
      the classifier head and ``Discriminator`` in ``LibEER``.
    - **Initialization:** reproduces ``LibEER``'s orthogonal recurrent
      ``weight_hh``, Xavier/Kaiming ``weight_ih`` and linear weights, positive
      forget-gate biases (``1.0`` on regional/global/regional-temporal LSTMs
      and ``1.5`` on the global-temporal LSTM), and ``0.5`` BatchNorm scale
      weights via :meth:`_init_parameters`.

    Parameters
    ----------
    n_segments : int, default=9
        Number of equal temporal segments :math:`S` per window (``t=9`` in
        ``LibEER``). Sets the minimum input length ``n_times >= n_segments``.
    regional_hidden_dim : int, default=100
        Per-direction hidden size :math:`H_{\mathrm{reg}}` of each regional
        spatial BiLSTM (``regional_size=100`` in ``LibEER``, total output width
        ``2 * regional_hidden_dim``).
    global_hidden_dim : int, default=150
        Total bidirectional output width :math:`H_{\mathrm{glob}}` of the
        cross-region global BiLSTM (``global_size=150`` in ``LibEER``; must be
        even).
    global_k : int, default=3
        Number of compressed global spatial slots :math:`k` produced by
        ``Linear(n_regions, global_k)`` (``k=3`` in ``LibEER``).
    regional_temporal_dim : int, default=200
        Total bidirectional output width :math:`H_{\mathrm{reg}, t}` of the
        regional temporal BiLSTM (``regional_temporal_size=200`` in ``LibEER``;
        must be even).
    global_temporal_dim : int, default=250
        Total bidirectional output width :math:`H_{\mathrm{glob}, t}` of the
        global temporal BiLSTM (``global_temporal_size=250`` in ``LibEER``;
        must be even).
    classifier_hidden_dims : tuple of int, default=(512, 128)
        Hidden widths of the ``Linear -> activation -> BatchNorm1d`` classifier
        stages (``(hidden_size1, hidden_size2)`` in ``LibEER``). Pass ``()``
        for a direct linear projection to ``n_outputs``.
    region_groups : tuple of tuple of int or None, default=None
        Explicit anatomical region partition where each inner tuple lists
        0-based channel indices in ``[0, n_chans - 1]`` (``region_index`` in
        ``LibEER``). When ``None``, uses the 16-region SEED grouping for
        ``n_chans == 62`` or partitions ``chs_info`` into up to
        ``max_regions`` regions.
    max_regions : int, default=16
        Maximum number of automatically inferred regions when
        ``region_groups=None`` and ``n_chans != 62`` (``regions=16`` in
        ``LibEER``).
    stat_eps : float, default=1e-6
        Numerical floor inside the square root for per-segment standard
        deviation and RMS statistics.
    batch_norm_eps : float, default=1e-5
        ``eps`` argument of each :class:`torch.nn.BatchNorm1d` layer in
        ``classifier``.
    drop_prob : float, default=0.5
        Dropout probability applied to the concatenated global-regional
        temporal embedding (``dropout=0.5`` in ``LibEER``).
    activation : type[nn.Module], default=nn.ReLU
        Activation class used in ``global_learner`` and ``classifier``.

    References
    ----------
    .. [li2019r2gstnn] Li, Y., Zheng, W., Wang, L., Zong, Y., & Cui, Z.
       (2019/2022). From Regional to Global Brain: A Novel Hierarchical
       Spatial-Temporal Neural Network Model for EEG Emotion Recognition. IEEE
       Transactions on Affective Computing, 13(2), 568-578.
       https://doi.org/10.1109/TAFFC.2019.2922912
    .. [libeerr2g] Liu, H., et al. LibEER: A Benchmark and Library for EEG
       Emotion Recognition (``LibEER/models/R2GSTNN.py``, MIT License).
       https://github.com/XJTU-EEG/LibEER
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
        regional_hidden_dim: PositiveInt = 100,
        global_hidden_dim: PositiveInt = 150,
        global_k: PositiveInt = 3,
        regional_temporal_dim: PositiveInt = 200,
        global_temporal_dim: PositiveInt = 250,
        classifier_hidden_dims: tuple[PositiveInt, ...] = (512, 128),
        region_groups: tuple[tuple[NonNegativeInt, ...], ...] | None = None,
        max_regions: PositiveInt = 16,
        stat_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        batch_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        drop_prob: Probability = 0.5,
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
        for dim_name, dim_val in (
            ("global_hidden_dim", global_hidden_dim),
            ("regional_temporal_dim", regional_temporal_dim),
            ("global_temporal_dim", global_temporal_dim),
        ):
            if dim_val % 2 != 0:
                raise ValueError(
                    f"{dim_name} must be even for a bidirectional LSTM, got {dim_val}."
                )

        normalized_groups = (
            tuple(tuple(int(i) for i in grp) for grp in region_groups)
            if region_groups is not None
            else None
        )
        resolved_groups = _resolve_region_groups(
            n_chans=self.n_chans,
            chs_info=self._signal_param("chs_info"),
            region_groups=normalized_groups,
            max_regions=max_regions,
        )

        self.n_segments = n_segments
        self.regional_hidden_dim = regional_hidden_dim
        self.global_hidden_dim = global_hidden_dim
        self.global_k = global_k
        self.regional_temporal_dim = regional_temporal_dim
        self.global_temporal_dim = global_temporal_dim
        self.classifier_hidden_dims = tuple(classifier_hidden_dims)
        self.region_groups = normalized_groups
        self.resolved_region_groups = resolved_groups
        self.n_regions = len(resolved_groups)
        self.max_regions = max_regions
        self.stat_eps = stat_eps
        self.batch_norm_eps = batch_norm_eps
        self.drop_prob = drop_prob
        self.activation = activation

        self._min_n_times = n_segments

        # 5 per-segment summary statistics (mean, std, rms, max, min), matching 5 DE bands
        n_segment_stats = 5
        self.regional_learner = _RegionFeatureLearner(
            input_dim=n_segment_stats,
            regional_hidden_dim=regional_hidden_dim,
            region_groups=resolved_groups,
        )
        self.regional_attention = _RegionWeighting(
            regional_hidden_dim=regional_hidden_dim,
            n_regions=self.n_regions,
        )
        self.global_learner = _GlobalFeatureLearner(
            regional_hidden_dim=regional_hidden_dim,
            global_hidden_dim=global_hidden_dim,
            n_regions=self.n_regions,
            global_k=global_k,
            activation=activation,
        )
        self.temporal_learner = _TemporalFeatureLearner(
            global_k=global_k,
            n_segments=n_segments,
            n_regions=self.n_regions,
            regional_hidden_dim=regional_hidden_dim,
            global_hidden_dim=global_hidden_dim,
            regional_temporal_dim=regional_temporal_dim,
            global_temporal_dim=global_temporal_dim,
            drop_prob=drop_prob,
        )

        in_dim = global_temporal_dim + self.n_regions * regional_temporal_dim
        layers: list[nn.Module] = []
        for hidden_dim in self.classifier_hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(activation())
            layers.append(nn.BatchNorm1d(hidden_dim, eps=batch_norm_eps))
            in_dim = hidden_dim
        self.classifier = nn.Sequential(*layers)
        self.final_layer = nn.Linear(in_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Initialize recurrent, attention, and classifier parameters as in ``LibEER``."""
        # Regional spatial BiLSTMs
        for unit in self.regional_learner.extractors:
            _init_lstm(unit.lstm, ih_gain=1.0, forget_bias=1.0)

        # Additive region weighting parameters
        nn.init.xavier_normal_(
            self.regional_attention.proj_p,
            gain=nn.init.calculate_gain("tanh"),
        )
        nn.init.orthogonal_(self.regional_attention.proj_q, gain=1.414)
        nn.init.zeros_(self.regional_attention.bias)

        # Global spatial BiLSTM and region-to-slot projection
        _init_lstm(
            self.global_learner.bilstm,
            ih_gain=nn.init.calculate_gain("relu"),
            forget_bias=1.0,
        )
        nn.init.kaiming_normal_(
            self.global_learner.region_proj.weight,
            mode="fan_in",
            nonlinearity="relu",
        )
        nn.init.constant_(self.global_learner.region_proj.bias, 0.1)

        # Regional and global temporal BiLSTMs
        tanh_gain = nn.init.calculate_gain("tanh")
        _init_lstm(
            self.temporal_learner.regional_bilstm,
            ih_gain=tanh_gain,
            forget_bias=1.0,
        )
        _init_lstm(
            self.temporal_learner.global_bilstm,
            ih_gain=0.5 * tanh_gain,
            forget_bias=1.5,
        )

        # Classifier linear + BatchNorm stages and final head
        linear_idx = 0
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_in", nonlinearity="relu"
                )
                bias_val = 0.1 if linear_idx == 0 else 0.05
                nn.init.constant_(module.bias, bias_val)
                linear_idx += 1
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 0.5)
                nn.init.constant_(module.bias, 0.0)
        nn.init.xavier_normal_(
            self.final_layer.weight,
            gain=nn.init.calculate_gain("linear", 0.1),
        )
        nn.init.zeros_(self.final_layer.bias)

    def _extract_segment_features(self, x: torch.Tensor) -> torch.Tensor:
        """Summarize ``(B, C, T)`` into ``(B, n_segments, C, 5)`` segment statistics."""
        seg_len = x.size(-1) // self.n_segments
        # Crop trailing remainder so n_segments tiles the window: (B, C, S * L)
        cropped = x.narrow(-1, 0, self.n_segments * seg_len)
        # Split into non-overlapping temporal segments: (B, C, S, L)
        segments = cropped.reshape(x.size(0), x.size(1), self.n_segments, seg_len)

        # Compute 5 per-segment statistics (mean, std, rms, max, min): each (B, C, S)
        mean = segments.mean(dim=-1)
        mean_sq = segments.square().mean(dim=-1)
        std = torch.sqrt(torch.clamp(mean_sq - mean.square(), min=self.stat_eps))
        rms = torch.sqrt(torch.clamp(mean_sq, min=self.stat_eps))
        maxv = segments.amax(dim=-1)
        minv = segments.amin(dim=-1)

        # Stack statistics and permute to LibEER layout: (B, S, C, 5)
        return torch.stack((mean, std, rms, maxv, minv), dim=-1).permute(0, 2, 1, 3)

    def forward_segment_features(
        self, segment_features: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Run the hierarchical R2G-STNN stack on ``(batch, n_segments, n_chans, 5)``."""
        if segment_features.ndim != 4:
            raise ValueError(
                "segment_features must have shape (batch, n_segments, n_chans, 5), "
                f"got {segment_features.shape}."
            )
        if (
            segment_features.size(1) != self.n_segments
            or segment_features.size(2) != self.n_chans
            or segment_features.size(3) != 5
        ):
            raise ValueError(
                f"Expected segment_features shape (batch, {self.n_segments}, "
                f"{self.n_chans}, 5), got {segment_features.shape}."
            )
        # Intra-region spatial BiLSTMs across electrodes: (B * S, K, 2 * H_reg)
        regional_feat = self.regional_learner(segment_features)
        # Additive region-importance reweighting: (B * S, K, 2 * H_reg)
        weighted_regions = self.regional_attention(regional_feat)
        # Cross-region global BiLSTM + slot compression: (B * S, H_glob, k)
        global_feat = self.global_learner(weighted_regions)
        # Regional and global temporal BiLSTMs across S segments
        joint_temporal, regional_temporal, global_temporal = self.temporal_learner(
            regional_feat, global_feat
        )
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": joint_temporal,
                "embedding": joint_temporal,
                "regional_features": regional_temporal,
                "global_features": global_temporal,
                "cls_token": None,
            }
            return out
        # Classifier MLP and linear output head: (B, n_outputs)
        hidden = self.classifier(joint_temporal)
        return self.final_layer(hidden)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Classify raw EEG ``x`` or return hierarchical spatio-temporal features.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": joint, "embedding": joint,
            "regional_features": regional_temporal, "global_features":
            global_temporal, "cls_token": None}``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Class logits ``(batch, n_outputs)``, or the feature dictionary when
            ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"R2GSTNN expects a 3-D input (batch, n_chans, n_times), got {x.shape}."
            )
        check_n_chans(x, self.n_chans, "R2GSTNN")
        if x.size(-1) < self.n_segments:
            raise ValueError(
                f"R2GSTNN requires n_times >= n_segments ({self.n_segments}), "
                f"got {x.size(-1)}."
            )

        # Summarize raw EEG into S temporal segments x 5 statistics: (B, S, C, 5)
        segment_features = self._extract_segment_features(x)
        # Run regional -> global -> temporal hierarchy: (B, n_outputs) or dict
        return self.forward_segment_features(
            segment_features, return_features=return_features
        )


class _SingleRegionExtractor(nn.Module):
    """Per-region channel selector and spatial BiLSTM terminal-state encoder.

    Steps:
        1. Select region channels ``channel_indices`` -> ``(B * S, C_r, 5)``.
        2. Run bidirectional ``nn.LSTM`` -> ``(B * S, C_r, 2 * H_reg)``.
        3. Take final spatial step ``[:, -1:, :]`` -> ``(B * S, 1, 2 * H_reg)``.

    Input shape: ``(batch * n_segments, n_chans, 5)``.
    Output shape: ``(batch * n_segments, 1, 2 * regional_hidden_dim)``.
    """

    def __init__(
        self,
        input_dim: int,
        regional_hidden_dim: int,
        channel_group: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.register_buffer(
            "channel_indices",
            torch.tensor(channel_group, dtype=torch.long),
            persistent=False,
        )
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=regional_hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, flat_features: torch.Tensor) -> torch.Tensor:
        # Select electrodes belonging to this anatomical region: (B * S, C_r, 5)
        region_x = flat_features.index_select(1, self.channel_indices)
        # Encode spatial sequence across the region's electrodes: (B * S, C_r, 2 * H_reg)
        hidden, _ = self.lstm(region_x)
        # Keep terminal step as regional summary vector: (B * S, 1, 2 * H_reg)
        return hidden[:, -1:, :]


class _RegionFeatureLearner(nn.Module):
    """Bank of ``n_regions`` independent spatial BiLSTMs (``RegionFeatureLearner``).

    Steps:
        1. Flatten batch and segment axes -> ``(B * S, C, 5)``.
        2. Encode each region via its ``_SingleRegionExtractor`` -> ``K`` tensors
           of shape ``(B * S, 1, 2 * H_reg)``.
        3. Concatenate along the region axis -> ``(B * S, K, 2 * H_reg)``.

    Input shape: ``(batch, n_segments, n_chans, 5)``.
    Output shape: ``(batch * n_segments, n_regions, 2 * regional_hidden_dim)``.
    """

    def __init__(
        self,
        input_dim: int,
        regional_hidden_dim: int,
        region_groups: tuple[tuple[int, ...], ...],
    ) -> None:
        super().__init__()
        self.extractors = nn.ModuleList(
            [
                _SingleRegionExtractor(
                    input_dim=input_dim,
                    regional_hidden_dim=regional_hidden_dim,
                    channel_group=group,
                )
                for group in region_groups
            ]
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Fold batch and temporal segment dimensions: (B * S, C, 5)
        flat = features.reshape(-1, features.size(2), features.size(3))
        regional_list: list[torch.Tensor] = []
        for extractor in self.extractors:
            regional_list.append(extractor(flat))
        # Concatenate per-region embeddings: (B * S, K, 2 * H_reg)
        return torch.cat(regional_list, dim=1)


class _RegionWeighting(nn.Module):
    """Additive region-to-region importance weighting (``RegionAttention`` in ``LibEER``).

    Steps:
        1. Compute ``W = softmax(tanh(R @ P + bias) @ Q, dim=1)`` -> ``(B * S, K, K)``.
        2. Reweight regions ``(R^T @ W)^T`` -> ``(B * S, K, 2 * H_reg)``.

    Input shape: ``(batch * n_segments, n_regions, 2 * regional_hidden_dim)``.
    Output shape: ``(batch * n_segments, n_regions, 2 * regional_hidden_dim)``.
    """

    def __init__(self, regional_hidden_dim: int, n_regions: int) -> None:
        super().__init__()
        self.proj_p = nn.Parameter(torch.empty(2 * regional_hidden_dim, n_regions))
        self.bias = nn.Parameter(torch.empty(n_regions))
        self.proj_q = nn.Parameter(torch.empty(n_regions, n_regions))

    def forward(self, regional_feat: torch.Tensor) -> torch.Tensor:
        # Compute additive region affinity matrix normalized over source regions: (B * S, K, K)
        scores = torch.matmul(
            torch.tanh(torch.matmul(regional_feat, self.proj_p) + self.bias),
            self.proj_q,
        )
        weights = torch.softmax(scores, dim=1)
        # Mix regional features according to learned region affinities: (B * S, K, 2 * H_reg)
        return torch.matmul(regional_feat.transpose(1, 2), weights).transpose(1, 2)


class _GlobalFeatureLearner(nn.Module):
    """Cross-region global BiLSTM and slot projection (``GlobalFeatureLearner``).

    Steps:
        1. Run bidirectional ``nn.LSTM`` across the ``K`` weighted regions -> ``(B * S, K, H_glob)``.
        2. Transpose to ``(B * S, H_glob, K)`` and project ``K -> global_k`` with
           ``Linear + activation`` -> ``(B * S, H_glob, global_k)``.

    Input shape: ``(batch * n_segments, n_regions, 2 * regional_hidden_dim)``.
    Output shape: ``(batch * n_segments, global_hidden_dim, global_k)``.
    """

    def __init__(
        self,
        regional_hidden_dim: int,
        global_hidden_dim: int,
        n_regions: int,
        global_k: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=2 * regional_hidden_dim,
            hidden_size=global_hidden_dim // 2,
            batch_first=True,
            bidirectional=True,
        )
        self.region_proj = nn.Linear(n_regions, global_k)
        self.act = activation()

    def forward(self, weighted_regions: torch.Tensor) -> torch.Tensor:
        # Contextualize across all K anatomical regions: (B * S, K, H_glob)
        hidden, _ = self.bilstm(weighted_regions)
        # Compress K region slots into global_k global representations: (B * S, H_glob, k)
        return self.act(self.region_proj(hidden.transpose(1, 2)))


class _TemporalFeatureLearner(nn.Module):
    """Paired regional and global temporal BiLSTMs across ``n_segments`` (``TemporalFeatureLearner``).

    Steps:
        1. Unfold regional stream to ``(B * K, S, 2 * H_reg)``, run
           ``regional_bilstm``, take ``[:, -1, :]``, and reshape -> ``(B, K * H_reg_t)``.
        2. Unfold global stream to ``(B, S, H_glob * k)``, run ``global_bilstm``,
           and take ``[:, -1, :]`` -> ``(B, H_glob_t)``.
        3. Concatenate ``[global_temporal, regional_temporal]`` and apply
           ``dropout`` -> ``(B, H_glob_t + K * H_reg_t)``.

    Input shapes:
        ``regional_feat``: ``(batch * n_segments, n_regions, 2 * regional_hidden_dim)``,
        ``global_feat``: ``(batch * n_segments, global_hidden_dim, global_k)``.
    Output shapes:
        tuple ``(joint, regional_temporal, global_temporal)``.
    """

    def __init__(
        self,
        global_k: int,
        n_segments: int,
        n_regions: int,
        regional_hidden_dim: int,
        global_hidden_dim: int,
        regional_temporal_dim: int,
        global_temporal_dim: int,
        drop_prob: float,
    ) -> None:
        super().__init__()
        self.global_k = global_k
        self.n_segments = n_segments
        self.n_regions = n_regions
        self.regional_hidden_dim = regional_hidden_dim
        self.global_hidden_dim = global_hidden_dim
        self.regional_temporal_dim = regional_temporal_dim
        self.global_temporal_dim = global_temporal_dim

        self.dropout = nn.Dropout(drop_prob)
        self.regional_bilstm = nn.LSTM(
            input_size=2 * regional_hidden_dim,
            hidden_size=regional_temporal_dim // 2,
            batch_first=True,
            bidirectional=True,
        )
        self.global_bilstm = nn.LSTM(
            input_size=global_hidden_dim * global_k,
            hidden_size=global_temporal_dim // 2,
            batch_first=True,
            bidirectional=True,
        )

    def forward(
        self, regional_feat: torch.Tensor, global_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Unfold S time steps per region: (B * K, S, 2 * H_reg)
        reg_seq = (
            regional_feat.reshape(
                -1, self.n_segments, self.n_regions, 2 * self.regional_hidden_dim
            )
            .transpose(1, 2)
            .reshape(-1, self.n_segments, 2 * self.regional_hidden_dim)
        )
        # Regional temporal BiLSTM terminal state flattened across K regions: (B, K * H_reg_t)
        reg_out, _ = self.regional_bilstm(reg_seq)
        regional_temporal = reg_out[:, -1, :].reshape(
            -1, self.n_regions * self.regional_temporal_dim
        )

        # Unfold S time steps of global cortical state: (B, S, H_glob * k)
        glob_seq = global_feat.reshape(
            -1, self.n_segments, self.global_hidden_dim * self.global_k
        )
        # Global temporal BiLSTM terminal state: (B, H_glob_t)
        glob_out, _ = self.global_bilstm(glob_seq)
        global_temporal = glob_out[:, -1, :].reshape(-1, self.global_temporal_dim)

        # Concatenate global and regional temporal features with dropout: (B, H_glob_t + K * H_reg_t)
        joint = self.dropout(torch.cat((global_temporal, regional_temporal), dim=1))
        return joint, regional_temporal, global_temporal


def _init_lstm(lstm: nn.LSTM, ih_gain: float, forget_bias: float) -> None:
    """Initialize an ``nn.LSTM`` with orthogonal ``weight_hh`` and custom forget-gate bias."""
    for name, param in lstm.named_parameters():
        if "weight_hh" in name:
            nn.init.orthogonal_(param)
        elif "weight_ih" in name:
            nn.init.xavier_normal_(param, gain=ih_gain)
        elif "bias" in name:
            nn.init.zeros_(param)
            quarter = param.size(0) // 4
            param[quarter : 2 * quarter].fill_(forget_bias)


# Canonical 16-region anatomical partition of the 62-channel SEED 10-20 montage
# from Li et al. (2019/2022) and XJTU-EEG/LibEER (SEED_REGION_INDEX).
_SEED_62_REGION_GROUPS: tuple[tuple[int, ...], ...] = (
    (3, 0, 1, 2, 4),
    (7, 8, 9, 10, 11),
    (5, 6),
    (13, 12),
    (14, 15, 23, 24, 32, 33),
    (22, 21, 31, 30, 40, 39),
    (16, 17, 18, 19, 20),
    (25, 26, 27, 28, 29),
    (34, 35, 36, 37, 38),
    (41, 42),
    (49, 48),
    (43, 44, 45, 46, 47),
    (50, 51, 57),
    (56, 55, 61),
    (52, 53, 54),
    (58, 59, 60),
)


@lru_cache(maxsize=1)
def _standard_1005_positions() -> dict[str, np.ndarray]:
    """Case-insensitive ``standard_1005`` channel-name -> head-frame 3-D coordinates."""
    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    montage.apply_trans(mne.channels.compute_native_head_t(montage))
    return {
        name.lower(): np.asarray(pos, dtype=np.float64)
        for name, pos in montage.get_positions()["ch_pos"].items()
    }


def _resolve_region_groups(
    n_chans: int,
    chs_info: list[dict] | None,
    region_groups: tuple[tuple[int, ...], ...] | None,
    max_regions: int,
) -> tuple[tuple[int, ...], ...]:
    """Validate explicit ``region_groups`` or partition channels into cortical regions."""
    if region_groups is not None:
        if len(region_groups) == 0:
            raise ValueError("region_groups must contain at least one region.")
        for r_idx, group in enumerate(region_groups):
            if len(group) == 0:
                raise ValueError(
                    f"region_groups[{r_idx}] must contain at least one channel index."
                )
            bad = [idx for idx in group if idx < 0 or idx >= n_chans]
            if bad:
                raise ValueError(
                    f"region_groups[{r_idx}] indices must be in [0, {n_chans - 1}], "
                    f"got {group}."
                )
        return region_groups

    if n_chans == 62 and max_regions == 16:
        return _SEED_62_REGION_GROUPS

    target_regions = min(max_regions, n_chans)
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
            # Sort anterior-to-posterior (-y) then left-to-right (x) into spatial regions
            order = np.lexsort((positions[:, 0], -positions[:, 1]))
            splits = np.array_split(order, target_regions)
            return tuple(tuple(int(i) for i in chunk) for chunk in splits if len(chunk))

    splits = np.array_split(np.arange(n_chans), target_regions)
    return tuple(tuple(int(i) for i in chunk) for chunk in splits if len(chunk))
