# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: MIT
#
# Adapted from the MIT-licensed TorchEEG implementation
# (https://github.com/torcheeg/torcheeg/tree/4fbe88bd348e4502538f3dac29d108cde6ccb54b/torcheeg/models/gnn/lggnet.py)
# and Ding et al. (IEEE TNNLS 2023, doi:10.1109/TNNLS.2023.3236635).

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import torch
from pydantic import PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    _fixture_montage_chs,
    resolve_channel_indices,
)
from braindecode.modules import SafeLog, Square


class LGGNet(EEGModuleMixin, nn.Module, license="mit"):
    r"""LGGNet from Ding et al. (2023) [ding2023]_.

    :bdg-success:`Convolution` :bdg-light:`Graph Neural Network`

    :Application: Emotion Recognition, Attention, Fatigue
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 128 Hz
    :Inputs: n_chans, n_outputs, n_times, sfreq

    .. versionadded:: 2.2

    Local-Global-Graph Network (``LGGNet``) decodes cognitive and affective
    states (attention, mental fatigue, emotion, and preference) from raw
    multi-channel EEG by combining multi-scale 1D temporal log-power
    convolutions with hierarchical local and global neuroanatomical graph
    filtering [ding2023]_. This implementation follows Eqs. 1-14 of Ding et al.
    (2023) [ding2023]_ and adapts the MIT-licensed TorchEEG implementation
    (``torcheeg/models/gnn/lggnet.py`` at commit ``4fbe88bd34``, restoring the
    paper's :math:`1 \times 1` kernel-level attentive fusion block from Eq. 4
    in ``forward``).

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/lggnet_arch.png
        :align: center
        :alt: LGGNet architecture
        :width: 800px

        Structure of LGGNet: (A) temporal learning block (multi-scale 1D
        temporal convolutions, log-power pooling, and kernel-level :math:`1 \times 1`
        attentive fusion) and (B) graph learning block (local per-region
        filtering/aggregation and dynamic similarity-masked global GCN).
        Reproduced from Fig. 1 of [ding2023]_ (CC BY 4.0).

    Parallel temporal kernels sized as fractions of ``sfreq`` extract
    multi-scale band-power features per electrode, a :math:`1 \times 1`
    convolutional fusion stage mixes the filter bank, a local graph filter
    aggregates electrodes within functional brain areas into region nodes, and
    a dynamic similarity-masked global GCN models inter-regional interactions.
    With batch size :math:`B`, :math:`C` channels, :math:`T` time samples,
    :math:`F_t` temporal filters, scale pooled lengths :math:`L_k`, fused length
    :math:`L_{\text{fuse}} = \lfloor \sum_k L_k / P_{\text{fuse}} \rfloor`,
    node attribute width :math:`D = F_t L_{\text{fuse}}`, :math:`R` brain
    regions, and GCN width :math:`H`::

        x (B, C, T)
          -> unsqueeze(1)                                  -> (B, 1, C, T)
          -> K parallel temporal Conv2d + log-power pool   -> K x (B, F_t, C, L_k)
          -> concat along time                             -> (B, F_t, C, sum(L_k))
          -> BN -> 1x1 Conv2d -> act -> AvgPool -> BN      -> (B, F_t, C, L_fuse)
          -> permute & flatten per electrode               -> (B, C, D)
          -> local graph filter & regional mean pool       -> (B, R, D)
          -> dynamic global GCN + BN                       -> (B, R, H)
          -> flatten -> Dropout -> Linear                  -> (B, n_outputs)

    .. rubric:: Macro Components

    ``LGGNet.temporal_blocks`` **Multi-scale temporal log-power stem**
        *Operations.* For each ratio :math:`r_k` in ``window_ratios``, a 2D
        convolution with kernel :math:`(1, \max(1, \lfloor r_k f_s \rfloor))`
        projects ``(B, 1, C, T)`` to :math:`F_t` feature maps, followed by
        elementwise squaring (:class:`~braindecode.modules.Square`), temporal
        average pooling ``(1, pool_size)`` with stride ``(1, pool_stride)``, and
        clamped natural logarithm (:class:`~braindecode.modules.SafeLog` with
        floor ``power_eps``), implementing Eqs. 1-3:

        .. math::

            \mathbf{Z}_{\text{temporal}}^k
            = \log\!\Big(\max\big(\operatorname{AvgPool}(\operatorname{Conv1D}(\mathbf{X}, S_T^k)^2),\ \varepsilon\big)\Big).

        *Role.* Learns multi-scale short-window band-power envelopes directly
        from raw EEG without hand-crafted spectral features.

    ``LGGNet.temporal_fusion`` **Kernel-level attentive fusion**
        *Operations.* Concatenated scale maps ``(B, F_t, C, sum(L_k))`` pass
        through :class:`torch.nn.BatchNorm2d`, a :math:`1 \times 1`
        :class:`torch.nn.Conv2d` (``F_t -> F_t``), ``activation`` (default
        :class:`torch.nn.LeakyReLU`), :class:`torch.nn.AvgPool2d` of kernel and
        stride ``(1, fuse_pool_size)``, and a second
        :class:`torch.nn.BatchNorm2d` (Eq. 4), before reshaping per channel to
        ``(B, C, D)`` (Eq. 5).

        *Role.* Mixes complementary temporal scales across filter channels and
        halves the temporal resolution before forming electrode node attributes.

    ``LGGNet.local_graph`` **Local graph-filtering and regional aggregation**
        *Operations.* Applies a per-electrode affine gate
        :math:`\mathbf{Z}_{\text{filtered}} = \Phi_{\text{local}}(\mathbf{W}_{\text{local}} \circ \mathbf{Z}_{\text{fuse}} - \mathbf{b}_{\text{local}})`
        (Eq. 8) and averages the filtered node vectors within each functional
        region :math:`r \in \{1, \dots, R\}`:
        :math:`\mathbf{h}_{\text{local}}^r = \frac{1}{P_r}\sum_{p \in \mathcal{G}_r} \mathbf{z}_r^p`
        (Eq. 9), yielding ``(B, R, D)``.

        *Role.* Summarizes co-active electrodes within each neuroanatomical
        area into a single regional representation.

    ``LGGNet.global_graph`` **Dynamic similarity-masked global GCN**
        *Operations.* Computes instance-specific regional dot-product
        similarity :math:`\mathbf{S} = \mathbf{Z}_{\text{local}} \mathbf{Z}_{\text{local}}^\top`
        (Eq. 10), masks it with a symmetrized learnable matrix plus self-loops
        :math:`\mathbf{A} = \operatorname{ReLU}(\mathbf{S} \circ (\mathbf{M} + \mathbf{M}^\top)) + \mathbf{I}`
        (Eqs. 11-12), normalizes degrees via
        :math:`\tilde{\mathbf{A}} = \tilde{\mathbf{D}}^{-1/2} \mathbf{A} \tilde{\mathbf{D}}^{-1/2}`,
        and applies batch-normalized graph propagation
        :math:`\operatorname{BN}\!\big(\Phi_{\text{local}}(\tilde{\mathbf{A}}(\operatorname{BN}(\mathbf{Z}_{\text{local}})\mathbf{W}_{\text{global}} - \mathbf{b}_{\text{global}}))\big)`
        (Eq. 13) to ``(B, R, H)``.

        *Role.* Captures trial-specific functional connectivity among brain
        regions while emphasizing task-relevant inter-regional edges.

    ``LGGNet.dropout`` and ``LGGNet.final_layer`` **Classification head**
        *Operations.* Flattens ``(B, R, H)`` to ``(B, R * H)``, applies
        :class:`torch.nn.Dropout` with rate ``drop_prob``, and projects to
        ``(B, n_outputs)`` via :class:`torch.nn.Linear` (Eq. 14 without softmax).

        *Role.* Maps the global regional graph embedding to class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** multi-scale 1D kernels spanning ``window_ratios * sfreq``
      samples (by default 0.5 s, 0.25 s, and 0.125 s), pooled over sliding
      windows and fused by :math:`1 \times 1` convolution.
    - **Spatial:** two-level hierarchy: fully connected intra-regional pooling
      within neuroanatomical functional areas followed by learned,
      instance-adaptive global graph convolution across regions.
    - **Spectral:** squaring, temporal average pooling, and logarithmic
      compression extract multi-band log-power envelopes analogous to
      filter-bank log-variance features.

    .. rubric:: Additional Mechanisms

    - **Automatic and custom brain-region definitions:** when
      ``region_groups=None``, channels are grouped into the 11 general 10-20
      functional areas of ``LGGNet-G`` (``Fp``, ``AF``, ``F``, ``FC``, ``C``,
      ``CP``, ``P``, ``PO``, ``O``, ``T-l``, ``T-r``; Fig. 2a of [ding2023]_)
      from standard 10-05 channel names or 3D scalp coordinates in
      ``chs_info``. When ``chs_info`` is absent or carries neither standard
      names nor 3D coordinates, ``[0, ..., n_chans - 1]`` is partitioned into
      ``min(n_chans, default_n_regions)`` contiguous non-empty groups so any
      ``n_chans >= 1`` runs out of the box. Pass ``region_groups`` explicitly
      for frontal (``LGGNet-F``) or symmetric hemisphere (``LGGNet-H``)
      parcellations.
    - **Numerical stability and reference equivalence:** pooled power is
      clamped below by ``power_eps`` (`1e-12`) before ``log`` so silent or zero
      recordings yield finite activations and gradients; when pooled power
      exceeds ``power_eps``, forward and backward outputs match the unclamped
      paper equations to float64 precision. Degree normalization replaces zero
      row-sums functionally without inplace masking. No input standardization
      or output softmax is applied inside the model.
    - **Input requirements:** fixed ``n_chans`` and ``n_times``; ``n_times``
      must be at least :math:`\max_k \max(1, \lfloor r_k f_s \rfloor) + \text{pool\_size} - 1`
      and yield at least ``fuse_pool_size`` concatenated pooled steps.

    Parameters
    ----------
    region_groups : tuple of tuple of int or None, default=None
        Explicit grouping of channel indices ``0 <= idx < n_chans`` into
        non-empty local brain regions (``region_list`` in the reference). When
        ``None``, regions are inferred from ``chs_info`` (10-20 functional
        areas via names or 3D coordinates) or partitioned into
        ``min(n_chans, default_n_regions)`` contiguous groups.
    default_n_regions : int, default=4
        Maximum number of contiguous fallback regions when ``region_groups`` is
        ``None`` and ``chs_info`` has neither standard 10-05 names nor 3D
        coordinates.
    n_temp_filters : int, default=64
        Number of temporal filters :math:`t` per multi-scale branch and in the
        :math:`1 \times 1` attentive fusion layer (``num_T`` in the reference).
    window_ratios : tuple of float, default=(0.5, 0.25, 0.125)
        Temporal kernel lengths as fractions of ``sfreq`` (``inception_window``
        in the reference, :math:`\alpha^k` in Eq. 1).
    pool_size : int, default=16
        Temporal average-pooling window length in the log-power layer
        (``pool_kernel_size`` in the reference; 16 on DEAP, 128 on the paper's
        attention and fatigue datasets).
    pool_stride : int, default=4
        Temporal average-pooling stride in the log-power layer (``pool_stride``
        in the reference; 4 on DEAP, 32 on attention and fatigue).
    fuse_pool_size : int, default=2
        Kernel size and stride of the temporal average pooling after the
        :math:`1 \times 1` fusion convolution (Eq. 4).
    power_eps : float, default=1e-12
        Lower clamp applied to average-pooled squared activations before
        :func:`torch.log` to avoid ``-inf`` and ``NaN`` gradients on silent
        inputs.
    graph_hidden_dim : int, default=32
        Output feature width :math:`h` per region of the global graph
        convolution layer (``hid_channels`` in the reference).
    drop_prob : float, default=0.5
        Dropout probability before ``final_layer`` (``dropout`` in the
        reference).
    activation : type[nn.Module], default=nn.LeakyReLU
        Activation class applied after the :math:`1 \times 1` fusion
        convolution (:math:`\Phi_{\text{L-ReLU}}` in Eq. 4).
    local_activation : type[nn.Module], default=nn.ReLU
        Activation class applied in the local and global graph-filtering layers
        (:math:`\Phi_{\text{ReLU}}` in Eqs. 8 and 13).

    References
    ----------
    .. [ding2023] Ding, Y., Robinson, N., Tong, C., Zeng, Q., & Guan, C. (2023).
        LGGNet: Learning from local-global-graph representations for
        brain-computer interface. IEEE Transactions on Neural Networks and
        Learning Systems, 35(7), 9773-9786.
        https://doi.org/10.1109/TNNLS.2023.3236635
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
        fuse_pool_size: PositiveInt = 2,
        power_eps: PositiveFloat = 1e-12,
        graph_hidden_dim: PositiveInt = 32,
        drop_prob: Probability = 0.5,
        activation: type[nn.Module] = nn.LeakyReLU,
        local_activation: type[nn.Module] = nn.ReLU,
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

        fused_len = total_pool_len // fuse_pool_size
        if fused_len < 1:
            raise ValueError(
                f"Concatenated pooled length {total_pool_len} is shorter than "
                f"fuse_pool_size={fuse_pool_size} for n_times={self.n_times}."
            )

        self.window_ratios = tuple(float(r) for r in window_ratios)
        self.default_n_regions = default_n_regions
        self.n_temp_filters = n_temp_filters
        self.pool_size = pool_size
        self.pool_stride = pool_stride
        self.fuse_pool_size = fuse_pool_size
        self.power_eps = float(power_eps)
        self.graph_hidden_dim = graph_hidden_dim
        self.drop_prob = float(drop_prob)
        self.activation = activation
        self.local_activation = local_activation
        self.feature_dim = n_temp_filters * fused_len
        self._min_n_times = max(k + pool_size - 1 for k in kernel_lengths)

        self.resolved_region_groups = _resolve_region_groups(
            region_groups=region_groups,
            n_chans=self.n_chans,
            chs_info=self._signal_param("chs_info"),
            default_n_regions=default_n_regions,
        )
        n_regions = len(self.resolved_region_groups)

        # Multi-scale 1D temporal learner + log-power pooling (Eqs. 1-3)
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

        # Kernel-level 1x1 attentive fusion (Eq. 4)
        self.temporal_fusion = nn.Sequential(
            nn.BatchNorm2d(n_temp_filters),
            nn.Conv2d(
                n_temp_filters, n_temp_filters, kernel_size=(1, 1), stride=(1, 1)
            ),
            activation(),
            nn.AvgPool2d(
                kernel_size=(1, fuse_pool_size),
                stride=(1, fuse_pool_size),
            ),
            nn.BatchNorm2d(n_temp_filters),
        )

        # Local and global graph-filtering blocks (Eqs. 8-13)
        self.local_graph = _LocalGraphFilter(
            n_chans=self.n_chans,
            feature_dim=self.feature_dim,
            region_groups=self.resolved_region_groups,
            activation=local_activation,
        )
        self.global_graph = _GlobalGraphConv(
            n_regions=n_regions,
            in_features=self.feature_dim,
            out_features=graph_hidden_dim,
            activation=local_activation,
        )

        # Classification head (Eq. 14)
        self.dropout = nn.Dropout(p=self.drop_prob)
        self.final_layer = nn.Linear(n_regions * graph_hidden_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Initialize local and global graph parameters as in the reference."""
        nn.init.xavier_uniform_(self.local_graph.local_filter_weight)
        nn.init.zeros_(self.local_graph.local_filter_bias)
        nn.init.xavier_uniform_(self.global_graph.global_adj)
        # Reference initializes the ReLU-activated GCN weight with ReLU gain (sqrt(2)).
        nn.init.xavier_uniform_(
            self.global_graph.gcn_weight,
            gain=nn.init.calculate_gain("relu"),
        )
        nn.init.zeros_(self.global_graph.gcn_bias)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of LGGNet.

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
        # Multi-scale temporal convolutions and log-power pooling: (B, F_t, C, sum(L_k)).
        x = torch.cat([branch(x) for branch in self.temporal_blocks], dim=-1)
        # Kernel-level 1x1 attentive fusion and temporal pooling: (B, F_t, C, L_fuse).
        x = self.temporal_fusion(x)
        # Group fused time-frequency features per electrode node: (B, C, D).
        x = x.permute(0, 2, 1, 3).flatten(start_dim=2)
        # Per-electrode local filtering and regional mean aggregation: (B, R, D).
        x = self.local_graph(x)
        # Dynamic similarity-masked global graph convolution: (B, R, H).
        x = self.global_graph(x)
        # Flatten regional embeddings, apply dropout, and project to logits: (B, n_outputs).
        x = self.dropout(x.flatten(start_dim=1))
        return self.final_layer(x)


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
    ``(batch, n_chans, feature_dim)`` (Eq. 8) and mean-pools each channel group
    in ``region_groups`` to ``(batch, n_regions, feature_dim)`` (Eq. 9). Unlike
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
        # Elementwise per-electrode filtering with subtracted bias (Eq. 8): (B, C, D).
        x = self.activation(x * self.local_filter_weight - self.local_filter_bias)
        # Mean-aggregate filtered electrode attributes per brain region (Eq. 9): (B, R, D).
        return torch.stack([pool(x) for pool in self.region_pools], dim=1)


class _GlobalGraphConv(nn.Module):
    """Instance-similarity global graph convolution across brain regions.

    Builds a dynamic region similarity matrix ``S = Z @ Z.T`` from
    ``(batch, n_regions, in_features)``, masks it with a symmetric learnable
    matrix plus identity self-loops, normalizes degrees via
    ``D^{-1/2} A D^{-1/2}``, and applies batch-normalized graph propagation to
    ``(batch, n_regions, out_features)`` (Eqs. 10-13). Unlike
    :class:`~braindecode.modules.ChebyshevGraphConv`, the adjacency is
    instance-adaptive and uses a subtracted projection bias.
    """

    def __init__(
        self,
        n_regions: int,
        in_features: int,
        out_features: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.n_regions = n_regions
        self.global_adj = nn.Parameter(torch.empty(n_regions, n_regions))
        self.bn_in = nn.BatchNorm1d(n_regions)
        self.gcn_weight = nn.Parameter(torch.empty(in_features, out_features))
        self.gcn_bias = nn.Parameter(torch.empty(1, 1, out_features))
        self.activation = activation()
        self.bn_out = nn.BatchNorm1d(n_regions)

    def compute_adjacency(self, z: torch.Tensor) -> torch.Tensor:
        """Return normalized dynamic global adjacency ``(batch, R, R)``."""
        # Instance-specific regional dot-product similarity (Eq. 10): (B, R, R).
        similarity = torch.bmm(z, z.transpose(1, 2))
        # Symmetric learnable attentive mask + non-negative ReLU + self-loops (Eqs. 11-12): (B, R, R).
        sym_mask = self.global_adj + self.global_adj.transpose(0, 1)
        eye = torch.eye(self.n_regions, dtype=z.dtype, device=z.device)
        adj = torch.relu(similarity * sym_mask) + eye
        # Symmetric degree normalization D^{-1/2} A D^{-1/2} without inplace mutation: (B, R, R).
        rowsum = adj.sum(dim=-1)
        safe_rowsum = torch.where(rowsum > 0, rowsum, torch.ones_like(rowsum))
        d_inv_sqrt = safe_rowsum.pow(-0.5)
        return d_inv_sqrt.unsqueeze(-1) * adj * d_inv_sqrt.unsqueeze(-2)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Dynamic normalized global adjacency from regional embeddings: (B, R, R).
        adj = self.compute_adjacency(z)
        # Input batch normalization across regional nodes: (B, R, D).
        z_norm = self.bn_in(z)
        # Linear feature projection with subtracted bias (Eq. 13): (B, R, H).
        support = torch.matmul(z_norm, self.gcn_weight) - self.gcn_bias
        # Global graph propagation and non-linearity: (B, R, H).
        out = self.activation(torch.bmm(adj, support))
        # Output batch normalization across regional nodes: (B, R, H).
        return self.bn_out(out)


# Canonical general 10-20 functional region order from Ding et al. (2023),
# Fig. 2(a) and Fig. 6(a)/(c) (LGGNet-G): frontopolar, anterior-frontal,
# frontal, fronto-central, central, centro-parietal, parietal,
# parieto-occipital, occipital, left temporal, and right temporal.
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

# 10-05 non-temporal prefixes mapped to the nine midline-spanning LGGNet-G areas.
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
    """Map a 10-20/10-05 electrode name to its LGGNet-G region, or ``None``."""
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
                f"region_groups must be a non-empty sequence of index tuples, got {region_groups!r}."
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
