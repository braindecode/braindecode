# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: Apache-2.0
#
# Adapted from the Apache-2.0-licensed official AT-DGNN implementation
# (https://github.com/xmh1011/AT-DGNN/blob/9136727e6a1d7370cf0cd8fbf057a7662efd17fc/models/networks.py)
# and Xiao et al. (IEEE BIBM 2024, doi:10.1109/BIBM62325.2024.10821806).

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import torch
from pydantic import PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    _fixture_montage_chs,
    check_divisible,
    resolve_channel_indices,
)
from braindecode.modules import SafeLog, Square


class ATDGNN(EEGModuleMixin, nn.Module, license="apache-2.0"):
    r"""ATDGNN from Xiao et al. (2024) [xiao2024]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-light:`Graph Neural Network`

    :Application: Emotion Recognition
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs, n_times, sfreq

    .. versionadded:: 2.2

    Attention-Based Temporal Learner with Dynamic Graph Neural Network
    (``ATDGNN``) decodes affective states from multi-channel EEG by combining
    multi-scale temporal log-power convolutions, sliding-window multi-head
    self-attention with 1D temporal convolution, local brain-region filtering,
    and stacked dynamic graph convolutions [xiao2024]_. This implementation
    adapts the Apache-2.0-licensed official reference
    (``xmh1011/AT-DGNN``, ``models/networks.py`` at commit ``9136727e6a``),
    generalizing the hardcoded 32-channel widths to arbitrary ``n_chans``.

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/atdgnn_arch.png
        :align: center
        :alt: ATDGNN architecture
        :width: 800px

        Structure of ATDGNN: multi-scale temporal log-power branches, strided
        1D feature integration, sliding-window multi-head self-attention with
        temporal convolution and cross-window fusion, per-region local graph
        filtering, and stacked dynamic similarity graph convolutions.

    Parallel temporal kernels sized as fractions of ``sfreq`` extract
    multi-scale band-power features per electrode; a strided 1D integrator
    compresses the concatenated feature map into a temporal sequence of width
    ``embed_dim``; a sliding-window processor applies multi-head self-attention
    and 1D temporal convolution to overlapping windows before fusing them back
    into per-channel sequences; a local graph filter aggregates electrodes
    within functional brain regions; and stacked dynamic graph convolution
    layers model inter-regional functional connectivity from layerwise feature
    similarity. With batch size :math:`B`, :math:`C` channels, :math:`T` time
    samples, :math:`F_t` temporal filters, branch pooled lengths :math:`L_k`,
    concatenated length :math:`L = \sum_k L_k`, integrated length
    :math:`L_{\text{int}} = \lfloor (F_t L - K_{\text{int}}) / S_{\text{int}} \rfloor + 1`,
    embedding width :math:`D_e`, :math:`N_w = \lfloor (L_{\text{int}} - W) / S_w \rfloor + 1`
    sliding windows of length :math:`W`, node feature width
    :math:`D = N_w W`, :math:`R` brain regions, and output graph width
    :math:`H_{\text{out}}`::

        x (B, C, T)
          -> unsqueeze(1)                                  -> (B, 1, C, T)
          -> K parallel temporal Conv2d + log-power pool   -> K x (B, F_t, C, L_k)
          -> concat along time                             -> (B, F_t, C, L)
          -> FeatureIntegrator (reshape + strided Conv1d)  -> (B, D_e, L_int)
          -> SlidingWindowProcessor (MHA + 1D TCN + fuse)  -> (B, C, D)
          -> local graph filter & regional mean pool       -> (B, R, D)
          -> BN -> Stacked Dynamic GCN (L_g layers) -> BN  -> (B, R, H_out)
          -> flatten -> Dropout -> Linear                  -> (B, n_outputs)

    .. rubric:: Macro Components

    ``ATDGNN.temporal_blocks`` **Multi-scale temporal log-power stem**
        *Operations.* For each ratio :math:`r_k` in ``window_ratios``, a 2D
        convolution with kernel :math:`(1, \max(1, \lfloor r_k f_s \rfloor))`
        projects ``(B, 1, C, T)`` to :math:`F_t` maps, followed by squaring
        (:class:`~braindecode.modules.Square`), temporal average pooling
        ``(1, pool_size)`` with stride ``(1, pool_stride)``, and clamped
        logarithm (:class:`~braindecode.modules.SafeLog` with floor
        ``power_eps``):

        .. math::

            \mathbf{Z}_{\text{temp}}^k
            = \log\!\Big(\max\big(\operatorname{AvgPool}(\operatorname{Conv2D}(\mathbf{X}, K_k)^2),\ \varepsilon\big)\Big).

        *Role.* Extracts multi-scale short-window log-power envelopes directly
        from raw EEG without hand-crafted spectral features.

    ``ATDGNN.feature_integrator`` **Strided feature integrator**
        *Operations.* Reshapes the concatenated multi-scale tensor
        ``(B, F_t, C, L)`` to ``(B, C, F_t * L)`` and applies a 1D convolution
        with kernel ``integrator_kernel_size`` and stride ``integrator_stride``
        projecting ``C -> embed_dim``, producing ``(B, D_e, L_int)``.

        *Role.* Compresses the multi-scale filter-bank maps into a compact
        sequence of ``embed_dim``-dimensional temporal tokens for windowed
        attention.

    ``ATDGNN.sliding_window_processor`` **Sliding-window attention and TCN processor**
        *Operations.* Slides windows of length :math:`W` (``window_size``) with
        step :math:`S_w` (``window_stride``) across ``(B, D_e, L_int)``. Each
        window passes through window-level :class:`torch.nn.LayerNorm` over
        ``(W, D_e)``, :class:`torch.nn.MultiheadAttention` with ``num_heads``
        heads, residual :class:`torch.nn.LayerNorm` over ``D_e``, and a 1D
        temporal convolution block (``Conv1d -> BatchNorm1d -> activation``,
        mapping ``D_e -> C``). The :math:`N_w` window outputs are stacked,
        reordered to ``(B, C, N_w * W)``, and fused by a same-padded 1D
        convolution ``C -> C``.

        *Role.* Captures fine-grained local temporal dependencies inside each
        window via self-attention and temporal convolution, then fuses all
        windows into per-electrode temporal representations.

    ``ATDGNN.local_graph`` **Local graph-filtering and regional aggregation**
        *Operations.* Applies a per-electrode affine gate
        :math:`\mathbf{Z}_{\text{filt}} = \Phi(\mathbf{W}_{\text{local}} \circ \mathbf{Z} - \mathbf{b}_{\text{local}})`
        and averages the filtered electrode vectors within each functional
        region :math:`r \in \{1, \dots, R\}` to ``(B, R, D)``.

        *Role.* Aggregates co-active electrodes inside each neuroanatomical
        region into a regional graph node representation.

    ``ATDGNN.bn_in``, ``ATDGNN.dynamic_gcn``, and ``ATDGNN.bn_out`` **Stacked dynamic graph neural network**
        *Operations.* Normalizes regional nodes with
        :class:`torch.nn.BatchNorm1d`, then applies ``n_graph_layers`` dynamic
        graph convolution layers. At each layer :math:`\ell`, an
        instance-specific adjacency matrix is built from inner-product feature
        similarity with self-loops:

        .. math::

            \mathbf{A}^{(\ell)} = \mathbf{H}^{(\ell)} {\mathbf{H}^{(\ell)}}^\top + \mathbf{I},
            \qquad
            \tilde{\mathbf{A}}^{(\ell)} = {\mathbf{D}^{(\ell)}}^{-1/2} \mathbf{A}^{(\ell)} {\mathbf{D}^{(\ell)}}^{-1/2},
            \qquad
            \mathbf{H}^{(\ell+1)} = \Phi\!\big(\tilde{\mathbf{A}}^{(\ell)} (\mathbf{H}^{(\ell)} \mathbf{W}^{(\ell)} + \mathbf{b}^{(\ell)})\big).

        A final :class:`torch.nn.BatchNorm1d` normalizes the ``(B, R, H_out)``
        node embeddings.

        *Role.* Learns multi-hop, trial-specific inter-regional interactions
        whose graph topology adapts at every layer.

    ``ATDGNN.dropout`` and ``ATDGNN.final_layer`` **Classification head**
        *Operations.* Flattens ``(B, R, H_out)`` to ``(B, R * H_out)``, applies
        :class:`torch.nn.Dropout` with probability ``drop_prob``, and projects
        to ``(B, n_outputs)`` via :class:`torch.nn.Linear`.

        *Role.* Maps the regional dynamic graph embedding to class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** multi-scale 1D kernels spanning ``window_ratios * sfreq``
      samples (by default 0.5 s, 0.25 s, and 0.125 s), strided 1D integration,
      and overlapping sliding-window self-attention with 1D temporal
      convolutions.
    - **Spatial:** two-stage neuroanatomical hierarchy: per-electrode local
      gating and regional mean pooling followed by stacked dynamic
      similarity-based graph convolutions across brain regions.
    - **Spectral:** squaring, temporal average pooling, and logarithmic
      compression extract multi-scale log-power envelopes analogous to
      filter-bank band-power features.

    .. rubric:: Additional Mechanisms

    - **Automatic and custom brain-region definitions:** when
      ``region_groups=None``, channels are grouped into the 11 general 10-20
      functional regions (``Fp``, ``AF``, ``F``, ``FC``, ``C``, ``CP``, ``P``,
      ``PO``, ``O``, ``T-l``, ``T-r``) from standard 10-05 channel names or 3D
      scalp coordinates in ``chs_info``. When ``chs_info`` is absent or
      carries neither standard names nor 3D coordinates, channels are
      partitioned into ``min(n_chans, default_n_regions)`` contiguous non-empty
      groups so any ``n_chans >= 1`` runs out of the box. Pass explicit
      ``region_groups`` to use the reference's frontal or hemispheric
      parcellations.
    - **Reference equivalence and numerical stability:** unused dead layers
      inherited from LGGNet in the reference constructor (``bn_t``, ``bn_s``,
      ``OneXOneConv``, ``global_adj``, none called in ``forward``) are omitted
      so every parameter receives gradients. Pooled power is clamped below by
      ``power_eps`` (``1e-12``) before ``log`` so silent inputs stay finite,
      and degree normalization replaces non-positive row sums functionally
      without inplace masking; when pooled power exceeds ``power_eps`` and row
      sums are positive, outputs and gradients match the reference
      implementation to float64 precision. No input standardization or output
      softmax is applied inside the model.
    - **Input requirements:** fixed ``n_chans`` and ``n_times``. ``n_times``
      must be at least
      :math:`\max_k \max(1, \lfloor r_k f_s \rfloor) + \text{pool\_size} - 1`,
      yield ``n_temp_filters * sum(L_k) >= integrator_kernel_size``, and leave
      at least ``window_size`` integrated steps.

    Parameters
    ----------
    region_groups : tuple of tuple of int or None, default=None
        Explicit grouping of channel indices ``0 <= idx < n_chans`` into
        non-empty local brain regions (``idx_graph`` in the reference after
        channel reordering). When ``None``, regions are inferred from
        ``chs_info`` or partitioned into ``min(n_chans, default_n_regions)``
        contiguous groups.
    default_n_regions : int, default=4
        Maximum number of contiguous fallback regions when ``region_groups`` is
        ``None`` and ``chs_info`` has neither standard 10-05 names nor 3D
        coordinates.
    n_temp_filters : int, default=64
        Number of temporal filters per multi-scale branch (``num_T`` in the
        reference).
    window_ratios : tuple of float, default=(0.5, 0.25, 0.125)
        Temporal kernel lengths as fractions of ``sfreq`` (``window`` in the
        reference).
    pool_size : int, default=16
        Temporal average-pooling window length in the log-power layer
        (``pool`` in the reference).
    pool_stride : int, default=4
        Temporal average-pooling stride in the log-power layer
        (``int(pool_step_rate * pool)`` in the reference).
    power_eps : float, default=1e-12
        Lower clamp applied to average-pooled squared activations before
        :func:`torch.log` to keep silent inputs finite.
    integrator_kernel_size : int, default=64
        Kernel size of the strided 1D convolution in ``FeatureIntegrator``
        (``kernel_size`` in the reference).
    integrator_stride : int, default=64
        Stride of the strided 1D convolution in ``FeatureIntegrator``
        (``stride`` in the reference).
    embed_dim : int, default=32
        Feature width output by ``FeatureIntegrator`` and used in sliding-window
        multi-head self-attention (``model_dim`` in the reference, where
        ``round(num_T / 2) = 32``). Must be divisible by ``num_heads``.
    num_heads : int, default=8
        Number of attention heads in ``SlidingWindowProcessor`` (``num_heads``
        in the reference).
    window_size : int, default=100
        Length of each sliding window in ``SlidingWindowProcessor``
        (``window_size`` in the reference: ``100`` at 200 Hz on MEEG, ``64`` at
        128 Hz on DEAP).
    window_stride : int, default=20
        Step size between consecutive sliding windows in
        ``SlidingWindowProcessor`` (``stride`` in the reference: ``20`` at
        200 Hz on MEEG, ``16`` at 128 Hz on DEAP).
    tcn_kernel_size : int, default=3
        Odd kernel size of the 1D temporal convolution inside each sliding
        window (``kernel_size`` of ``TemporalConvBlock`` in the reference).
    fusion_kernel_size : int, default=3
        Odd kernel size of the cross-window 1D fusion convolution in
        ``SlidingWindowProcessor`` (``fusion_conv`` in the reference).
    graph_hidden_dim : int or None, default=None
        Hidden feature width of the stacked dynamic GCN layers
        (``hidden_features`` in the reference). When ``None``, defaults to
        ``n_times`` as in the reference (``input_size[2]``).
    graph_out_dim : int, default=32
        Output feature width per brain region of the final dynamic GCN layer
        (``out_graph`` in the reference).
    n_graph_layers : int, default=3
        Number of stacked dynamic graph convolution layers (``num_layers`` in
        the reference).
    drop_prob : float, default=0.5
        Dropout probability before ``final_layer`` (``dropout_rate`` in the
        reference).
    activation : type[nn.Module], default=nn.ReLU
        Activation class applied in the temporal convolution block, local graph
        filter, and stacked dynamic GCN layers.

    References
    ----------
    .. [xiao2024] Xiao, M., Zhu, Z., Xie, K., & Jiang, B. (2024).
        MEEG and AT-DGNN: Improving EEG emotion recognition with music
        introducing and graph-based learning. In 2024 IEEE International
        Conference on Bioinformatics and Biomedicine (BIBM), pp. 4201-4208.
        IEEE Computer Society.
        https://doi.org/10.1109/BIBM62325.2024.10821806
    """

    _time_axis = "fixed"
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
        region_groups: tuple[tuple[int, ...], ...] | None = None,
        default_n_regions: PositiveInt = 4,
        n_temp_filters: PositiveInt = 64,
        window_ratios: tuple[PositiveFloat, ...] = (0.5, 0.25, 0.125),
        pool_size: PositiveInt = 16,
        pool_stride: PositiveInt = 4,
        power_eps: PositiveFloat = 1e-12,
        integrator_kernel_size: PositiveInt = 64,
        integrator_stride: PositiveInt = 64,
        embed_dim: PositiveInt = 32,
        num_heads: PositiveInt = 8,
        window_size: PositiveInt = 100,
        window_stride: PositiveInt = 20,
        tcn_kernel_size: OddInt = 3,
        fusion_kernel_size: OddInt = 3,
        graph_hidden_dim: PositiveInt | None = None,
        graph_out_dim: PositiveInt = 32,
        n_graph_layers: PositiveInt = 3,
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

        check_divisible(embed_dim=embed_dim, num_heads=num_heads)
        if len(window_ratios) == 0:
            raise ValueError("window_ratios must contain at least one positive ratio.")

        kernel_lengths: list[int] = []
        total_pool_len = 0
        for ratio in window_ratios:
            kernel_len = max(1, int(ratio * self.sfreq))
            conv_len = self.n_times - kernel_len + 1
            if conv_len < pool_size:
                raise ValueError(
                    f"n_times={self.n_times} is too short for temporal kernel length "
                    f"{kernel_len} (ratio={ratio}, sfreq={self.sfreq}) and "
                    f"pool_size={pool_size}: need at least "
                    f"{kernel_len + pool_size - 1} samples."
                )
            kernel_lengths.append(kernel_len)
            total_pool_len += (conv_len - pool_size) // pool_stride + 1

        flat_len = n_temp_filters * total_pool_len
        if flat_len < integrator_kernel_size:
            raise ValueError(
                f"Flattened temporal feature length {flat_len} is shorter than "
                f"integrator_kernel_size={integrator_kernel_size} for "
                f"n_times={self.n_times}."
            )
        integrated_len = (flat_len - integrator_kernel_size) // integrator_stride + 1
        if integrated_len < window_size:
            raise ValueError(
                f"Integrated sequence length {integrated_len} is shorter than "
                f"window_size={window_size} for n_times={self.n_times}."
            )
        n_windows = (integrated_len - window_size) // window_stride + 1
        resolved_graph_hidden_dim = (
            self.n_times if graph_hidden_dim is None else graph_hidden_dim
        )

        self.window_ratios = tuple(float(r) for r in window_ratios)
        self.default_n_regions = default_n_regions
        self.n_temp_filters = n_temp_filters
        self.pool_size = pool_size
        self.pool_stride = pool_stride
        self.power_eps = float(power_eps)
        self.integrator_kernel_size = integrator_kernel_size
        self.integrator_stride = integrator_stride
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.window_stride = window_stride
        self.tcn_kernel_size = tcn_kernel_size
        self.fusion_kernel_size = fusion_kernel_size
        self.graph_hidden_dim = resolved_graph_hidden_dim
        self.graph_out_dim = graph_out_dim
        self.n_graph_layers = n_graph_layers
        self.drop_prob = float(drop_prob)
        self.activation = activation
        self.integrated_len = integrated_len
        self.n_windows = n_windows
        self.feature_dim = n_windows * window_size

        self.resolved_region_groups = _resolve_region_groups(
            region_groups=region_groups,
            n_chans=self.n_chans,
            chs_info=self._signal_param("chs_info"),
            default_n_regions=default_n_regions,
        )
        n_regions = len(self.resolved_region_groups)

        # Multi-scale 1D temporal learner + log-power pooling
        self.temporal_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        1,
                        n_temp_filters,
                        kernel_size=(1, kernel_len),
                        stride=(1, 1),
                    ),
                    Square(),
                    nn.AvgPool2d(
                        kernel_size=(1, pool_size),
                        stride=(1, pool_stride),
                    ),
                    SafeLog(epsilon=self.power_eps),
                )
                for kernel_len in kernel_lengths
            ]
        )

        # Strided 1D feature integrator
        self.feature_integrator = _FeatureIntegrator(
            in_channels=self.n_chans,
            out_channels=embed_dim,
            kernel_size=integrator_kernel_size,
            stride=integrator_stride,
        )

        # Sliding-window multi-head attention + temporal conv + fusion
        self.sliding_window_processor = _SlidingWindowProcessor(
            embed_dim=embed_dim,
            num_heads=num_heads,
            window_size=window_size,
            window_stride=window_stride,
            n_chans=self.n_chans,
            tcn_kernel_size=tcn_kernel_size,
            fusion_kernel_size=fusion_kernel_size,
            activation=activation,
        )

        # Per-electrode local filtering and regional aggregation
        self.local_graph = _LocalGraphFilter(
            n_chans=self.n_chans,
            feature_dim=self.feature_dim,
            region_groups=self.resolved_region_groups,
            activation=activation,
        )

        # Stacked dynamic graph convolutions with pre/post regional BatchNorm
        self.bn_in = nn.BatchNorm1d(n_regions)
        self.dynamic_gcn = _StackedDynamicGraphConv(
            in_features=self.feature_dim,
            hidden_features=resolved_graph_hidden_dim,
            out_features=graph_out_dim,
            n_layers=n_graph_layers,
            activation=activation,
        )
        self.bn_out = nn.BatchNorm1d(n_regions)

        # Classification head
        self.dropout = nn.Dropout(p=self.drop_prob)
        self.final_layer = nn.Linear(n_regions * graph_out_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Initialize local filter and dynamic GCN weights as in the reference."""
        nn.init.xavier_uniform_(self.local_graph.local_filter_weight)
        nn.init.zeros_(self.local_graph.local_filter_bias)
        # Reference initializes ReLU-activated dynamic GCN weights with ReLU gain (sqrt(2)).
        gain = nn.init.calculate_gain("relu")
        for layer in self.dynamic_gcn.layers:
            nn.init.xavier_uniform_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of ATDGNN.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch_size, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Output logits of shape ``(batch_size, n_outputs)``.
        """
        # Add singleton input-feature channel for 2D temporal kernels: (B, 1, C, T).
        x = x.unsqueeze(1)
        # Multi-scale temporal convolutions and log-power pooling: (B, F_t, C, L).
        x = torch.cat([branch(x) for branch in self.temporal_blocks], dim=-1)
        # Strided 1D integration across flattened filter-time maps: (B, D_e, L_int).
        x = self.feature_integrator(x)
        # Sliding-window multi-head self-attention, 1D TCN, and fusion: (B, C, D).
        x = self.sliding_window_processor(x)
        # Per-electrode local filtering and regional mean aggregation: (B, R, D).
        x = self.local_graph(x)
        # Pre-GCN regional batch normalization: (B, R, D).
        x = self.bn_in(x)
        # Stacked dynamic similarity graph convolutions: (B, R, H_out).
        x = self.dynamic_gcn(x)
        # Post-GCN regional batch normalization: (B, R, H_out).
        x = self.bn_out(x)
        # Flatten regional embeddings, apply dropout, and project to logits: (B, n_outputs).
        x = self.dropout(x.flatten(start_dim=1))
        return self.final_layer(x)


class _FeatureIntegrator(nn.Module):
    """Strided 1D convolution integrating multi-scale temporal features.

    Reshapes ``(batch, n_temp_filters, n_chans, length)`` to
    ``(batch, n_chans, n_temp_filters * length)`` and applies a strided 1D
    convolution to produce ``(batch, out_channels, integrated_len)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Collapse filter and time axes while keeping channel axis as Conv1d input: (B, C, F_t * L).
        batch_size, feature_dim, n_chans, length = x.shape
        x = x.reshape(batch_size, n_chans, feature_dim * length)
        # Strided 1D projection to embedding width: (B, D_e, L_int).
        return self.conv(x)


class _SlidingWindowProcessor(nn.Module):
    """Sliding-window multi-head self-attention, 1D TCN, and cross-window fusion.

    Slices overlapping windows of length ``window_size`` with step
    ``window_stride`` from ``(batch, embed_dim, integrated_len)``, applies
    window-level LayerNorm, ``nn.MultiheadAttention``, residual feature
    LayerNorm, and a 1D Conv-BN-Activation projection to ``n_chans``, then
    stacks, permutes, reshapes, and fuses all windows into
    ``(batch, n_chans, n_windows * window_size)``.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        window_size: int,
        window_stride: int,
        n_chans: int,
        tcn_kernel_size: int,
        fusion_kernel_size: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.window_stride = window_stride
        self.n_chans = n_chans
        self.layer_norm1 = nn.LayerNorm((window_size, embed_dim))
        self.multi_head_attention = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, batch_first=True
        )
        self.layer_norm2 = nn.LayerNorm(embed_dim)
        self.tcn = nn.Sequential(
            nn.Conv1d(
                embed_dim,
                n_chans,
                kernel_size=tcn_kernel_size,
                stride=1,
                padding=tcn_kernel_size // 2,
            ),
            nn.BatchNorm1d(n_chans),
            activation(),
        )
        self.fusion_conv = nn.Conv1d(
            n_chans,
            n_chans,
            kernel_size=fusion_kernel_size,
            stride=1,
            padding=fusion_kernel_size // 2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        length = x.shape[2]
        window_outputs: list[torch.Tensor] = []

        for window_start in range(0, length - self.window_size + 1, self.window_stride):
            # Extract sliding window and transpose to sequence-first: (B, W, D_e).
            window = x[:, :, window_start : window_start + self.window_size].permute(
                0, 2, 1
            )
            # Normalize over window time and feature axes: (B, W, D_e).
            window = self.layer_norm1(window)
            # Multi-head self-attention across time steps within the window: (B, W, D_e).
            attn_output, _ = self.multi_head_attention(window, window, window)
            # Residual connection and feature-axis LayerNorm: (B, W, D_e).
            attn_output = self.layer_norm2(attn_output + window)
            # Temporal 1D Conv-BN-Activation mapping D_e -> C: (B, C, W).
            tcn_output = self.tcn(attn_output.permute(0, 2, 1))
            window_outputs.append(tcn_output)

        # Stack per-window tensors along window axis: (B, C, N_w, W).
        stacked = torch.stack(window_outputs, dim=2)
        # Reorder and reshape to per-channel feature sequence: (B, C, N_w * W).
        stacked = stacked.permute(0, 3, 1, 2).reshape(batch_size, self.n_chans, -1)
        # Fuse cross-window features with same-padded 1D conv: (B, C, N_w * W).
        return self.fusion_conv(stacked)


class _RegionMeanPool(nn.Module):
    """Mean-pool a fixed subset of electrode indices into one regional node.

    Takes ``(batch, n_chans, feature_dim)`` and returns ``(batch, feature_dim)``
    by selecting the region's channel indices with :meth:`torch.Tensor.index_select`
    and averaging along the channel axis.
    """

    def __init__(self, group: tuple[int, ...]) -> None:
        super().__init__()
        self.register_buffer(
            "indices", torch.tensor(group, dtype=torch.long), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Select electrodes in this local region (B, P_r, D) and average to (B, D).
        return x.index_select(1, self.indices).mean(dim=1)


class _LocalGraphFilter(nn.Module):
    """Per-electrode local graph filtering and regional mean aggregation.

    Applies an electrode-specific elementwise gate ``act(x * w - b)`` on
    ``(batch, n_chans, feature_dim)`` and mean-pools each channel group in
    ``region_groups`` to ``(batch, n_regions, feature_dim)``. Unlike
    :class:`~braindecode.modules.ChebyshevGraphConv`, this layer coarsens
    ragged channel subsets into region nodes rather than convolving on a fixed
    adjacency matrix.
    """

    def __init__(
        self,
        n_chans: int,
        feature_dim: int,
        region_groups: tuple[tuple[int, ...], ...],
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.local_filter_weight = nn.Parameter(torch.empty(n_chans, feature_dim))
        self.local_filter_bias = nn.Parameter(torch.empty(1, n_chans, 1))
        self.activation = activation()
        self.region_pools = nn.ModuleList(
            [_RegionMeanPool(group) for group in region_groups]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Elementwise per-electrode filtering with subtracted bias: (B, C, D).
        x = self.activation(x * self.local_filter_weight - self.local_filter_bias)
        # Mean-aggregate filtered electrode attributes per brain region: (B, R, D).
        return torch.stack([pool(x) for pool in self.region_pools], dim=1)


class _DynamicGraphConv(nn.Module):
    """Single dynamic similarity-based graph convolution layer.

    Computes a sample-specific normalized adjacency
    ``D^{-1/2} (X X^T + I) D^{-1/2}`` directly from ``(batch, n_regions, in_features)``,
    applies a linear feature transform ``X W + b``, and propagates node
    features through ``act(A_norm (X W + b))`` to
    ``(batch, n_regions, out_features)``. Unlike
    :class:`~braindecode.modules.ChebyshevGraphConv`, the adjacency matrix is
    recomputed dynamically per sample and per layer from node feature similarity.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.empty(1, 1, out_features))
        self.activation = activation()

    def normalize_adjacency(self, x: torch.Tensor) -> torch.Tensor:
        """Return symmetrically normalized dynamic adjacency ``(batch, R, R)``."""
        # Sample-specific regional dot-product similarity with self-loops: (B, R, R).
        similarity = torch.bmm(x, x.transpose(1, 2))
        eye = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
        adj = similarity + eye
        # Symmetric degree normalization D^{-1/2} A D^{-1/2} without inplace ops: (B, R, R).
        rowsum = adj.sum(dim=-1)
        safe_rowsum = torch.where(rowsum > 0, rowsum, torch.ones_like(rowsum))
        d_inv_sqrt = safe_rowsum.pow(-0.5)
        return d_inv_sqrt.unsqueeze(-1) * adj * d_inv_sqrt.unsqueeze(-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dynamic normalized adjacency from current node features: (B, R, R).
        adj = self.normalize_adjacency(x)
        # Linear feature projection with additive bias: (B, R, F_out).
        support = torch.matmul(x, self.weight) + self.bias
        # Graph propagation and non-linearity: (B, R, F_out).
        return self.activation(torch.bmm(adj, support))


class _StackedDynamicGraphConv(nn.Module):
    """Stack of dynamic similarity-based graph convolution layers.

    Applies ``n_layers`` sequential :class:`_DynamicGraphConv` layers mapping
    ``(batch, n_regions, in_features)`` through ``hidden_features`` to
    ``(batch, n_regions, out_features)``, recomputing the dynamic adjacency
    from intermediate node representations at each layer.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        n_layers: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        if n_layers == 1:
            dims = [(in_features, out_features)]
        else:
            dims = (
                [(in_features, hidden_features)]
                + [(hidden_features, hidden_features)] * (n_layers - 2)
                + [(hidden_features, out_features)]
            )
        self.layers = nn.ModuleList(
            [
                _DynamicGraphConv(
                    in_features=d_in,
                    out_features=d_out,
                    activation=activation,
                )
                for d_in, d_out in dims
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Propagate through stacked dynamic GCN layers: (B, R, F_in) -> (B, R, F_out).
        for layer in self.layers:
            x = layer(x)
        return x


# Canonical general 10-20 functional region order used by LGGNet/AT-DGNN
# (gen parcellation): frontopolar, anterior-frontal, frontal, fronto-central,
# central, centro-parietal, parietal, parieto-occipital, occipital,
# left temporal, and right temporal.
_GENERAL_REGION_ORDER: tuple[str, ...] = (
    "Fp",
    "AF",
    "F",
    "FC",
    "C",
    "CP",
    "P",
    "PO",
    "O",
    "T-l",
    "T-r",
)

# Legacy 10-20 temporal/parietal electrode aliases mapped to modern 10-10 names.
_LEGACY_ALIASES: dict[str, str] = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}

# 10-05 prefixes belonging to the lateral temporal functional groups.
_TEMPORAL_PREFIXES: tuple[str, ...] = ("FFT", "FTT", "TTP", "TPP", "FT", "TP", "T")

# 10-05 non-temporal prefixes mapped to the nine midline-spanning regions.
_ORDERED_PREFIXES: tuple[tuple[str, str], ...] = (
    ("AFP", "AF"),
    ("FP", "Fp"),
    ("AFF", "AF"),
    ("AF", "AF"),
    ("FFC", "FC"),
    ("FCC", "FC"),
    ("FC", "FC"),
    ("CCP", "CP"),
    ("CPP", "CP"),
    ("CP", "CP"),
    ("PPO", "PO"),
    ("POO", "PO"),
    ("PO", "PO"),
    ("OI", "O"),
    ("F", "F"),
    ("C", "C"),
    ("P", "P"),
    ("O", "O"),
    ("I", "O"),
)


def _classify_1020_region(ch_name: str) -> str | None:
    """Map a 10-20/10-05 electrode name to its functional region, or ``None``."""
    clean = re.sub(r"^eeg\s+|-(ref|le|ar)$", "", ch_name.strip(), flags=re.I)
    clean = _LEGACY_ALIASES.get(clean.upper(), clean)
    upper = clean.upper()
    if upper in ("M1", "A1"):
        return "T-l"
    if upper in ("M2", "A2"):
        return "T-r"
    match = re.match(r"^([A-Za-z]+)(\d+|[zZ])([hH]?)$", clean)
    if match is None:
        return None
    prefix, site, _ = match.groups()
    up_prefix = prefix.upper()
    if up_prefix.startswith(_TEMPORAL_PREFIXES):
        if site.lower() == "z":
            return "C"
        return "T-l" if int(site) % 2 == 1 else "T-r"
    for candidate, region in _ORDERED_PREFIXES:
        if up_prefix == candidate:
            return region
    return None


def _groups_from_labels(labels: Sequence[str]) -> tuple[tuple[int, ...], ...]:
    """Pack channel indices by ``_GENERAL_REGION_ORDER``, keeping non-empty regions."""
    buckets: dict[str, list[int]] = {region: [] for region in _GENERAL_REGION_ORDER}
    for idx, label in enumerate(labels):
        buckets[label].append(idx)
    return tuple(
        tuple(buckets[region]) for region in _GENERAL_REGION_ORDER if buckets[region]
    )


def _contiguous_partition(
    n_chans: int, max_regions: int
) -> tuple[tuple[int, ...], ...]:
    """Split ``range(n_chans)`` into ``min(n_chans, max_regions)`` contiguous groups."""
    n_groups = min(n_chans, max_regions)
    base, rem = divmod(n_chans, n_groups)
    groups: list[tuple[int, ...]] = []
    start = 0
    for idx in range(n_groups):
        stop = start + base + (1 if idx < rem else 0)
        groups.append(tuple(range(start, stop)))
        start = stop
    return tuple(groups)


def _resolve_region_groups(
    *,
    region_groups: Sequence[Sequence[int]] | None,
    n_chans: int,
    chs_info: list[dict] | None,
    default_n_regions: int,
) -> tuple[tuple[int, ...], ...]:
    """Validate explicit ``region_groups`` or infer neuroanatomical regions."""
    if region_groups is not None:
        if not isinstance(region_groups, Sequence) or isinstance(
            region_groups, (str, bytes)
        ):
            raise ValueError(
                "region_groups must be a non-empty sequence of index tuples, "
                f"got {region_groups!r}."
            )
        if len(region_groups) == 0:
            raise ValueError("region_groups must contain at least one region.")
        validated: list[tuple[int, ...]] = []
        for group in region_groups:
            if (
                not isinstance(group, Sequence)
                or isinstance(group, (str, bytes))
                or len(group) == 0
            ):
                raise ValueError(
                    "Each region in region_groups must be a non-empty sequence of "
                    f"channel indices, got {group!r}."
                )
            parsed: list[int] = []
            for idx in group:
                if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
                    raise ValueError(
                        f"region_groups indices must be integers, got {idx!r}."
                    )
                idx_int = int(idx)
                if not (0 <= idx_int < n_chans):
                    raise ValueError(
                        f"region_groups index {idx_int} is out of bounds for "
                        f"n_chans={n_chans}."
                    )
                parsed.append(idx_int)
            validated.append(tuple(parsed))
        return tuple(validated)

    if chs_info is not None and len(chs_info) >= n_chans:
        subset = chs_info[:n_chans]
        direct = [
            _classify_1020_region(str(ch.get("ch_name", "")))
            if isinstance(ch, dict)
            else None
            for ch in subset
        ]
        if all(region is not None for region in direct):
            return _groups_from_labels([r for r in direct if r is not None])

        if all(isinstance(ch, dict) for ch in subset):
            std_names = [name for name, _ in _fixture_montage_chs()]
            resolved = resolve_channel_indices(
                subset, std_names, montage="standard_1005"
            )
            if resolved is not None:
                mapped = [_classify_1020_region(std_names[i]) for i in resolved]
                if all(region is not None for region in mapped):
                    return _groups_from_labels([r for r in mapped if r is not None])

    return _contiguous_partition(n_chans, default_n_regions)
