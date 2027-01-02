# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""DBPNet dual-branch temporal-attention and 3-D frequency-residual AAD network."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache, partial
from typing import Annotated

import mne
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import check_n_chans
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    Sizes,
    _disable_batch_norm_training_if_batch_size_one,
    check_bounds,
    check_divisible,
    check_same_length,
    extract_channel_locations_from_chs_info,
)
from braindecode.modules import PreNormBlock, TimmMlp
from braindecode.util import resolve_montage_name


class DBPNet(EEGModuleMixin, nn.Module):
    r"""DBPNet from Cai et al (2024) [cai2024dbpnet]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-primary:`Filterbank` :bdg-dark-line:`Channel`

    :Application: Auditory Attention Detection
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 128 Hz
    :Inputs: n_chans, n_outputs

    .. figure:: ../_static/model/dbpnet_arch.png
       :align: center
       :alt: DBPNet Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of the **Dual-Branch Parallel Network**
    (*DBPNet*) introduced by Cai et al. (IJCAI 2024) [cai2024dbpnet]_ for EEG
    auditory attention detection (AAD), fusing a temporal self-attention branch
    (*TABNet*) with a 3-D multi-band scalp-topomap residual branch (*FRBNet*).

    .. rubric:: Architecture Overview

    ``DBPNet`` processes a raw multi-channel EEG window through two parallel
    temporal and spectral-topographic streams before linear fusion::

        (batch, n_chans, n_times)
          ├──> spatial_filter (1x1 Conv1d: n_chans -> n_spatial_filters)
          │      └──> temporal_branch (TABNet: sqrt(D) + sinusoidal PE
          │             -> n_layers PreNorm length-scaled self-attention blocks
          │             -> LayerNorm -> Conv1d + act + time-mean
          │             -> Linear + Sigmoid + Dropout -> Linear + act)
          │             -> (batch, branch_out_dim)
          │
          └──> _compute_frequency_topomaps (5-band quadrature log2 power
                 + azimuthal-equidistant 2-D scalp IDW grid + z-score)
                 -> (batch, 1, n_bands, grid_size, grid_size)
                 └──> frequency_branch (FRBNet: 3-D spatial stem + tanh + 2-D MaxPool
                        -> 3-D spatial bottleneck stages + 3x3x3 cross-band Conv3d
                        -> 1x1x1 Conv3d + BN + act -> 3-D global mean + act)
                        -> (batch, branch_out_dim)
          │
          └──> concat -> (batch, 2 * branch_out_dim) -> final_layer -> (batch, n_outputs)

    .. rubric:: Macro Components

    - ``DBPNet.spatial_filter`` **(Temporal Spatial Filter)**

      - *Operations:* Bias-free :class:`torch.nn.Conv1d` with kernel size ``1``
        mapping ``n_chans`` electrodes to ``n_spatial_filters`` spatial
        components (``32`` on 64-channel KUL/DTU in [cai2024dbpnet]_).
      - *Role:* End-to-end differentiable spatial projection replacing the
        offline ``mne.decoding.CSP`` preprocessing step of the reference
        script while keeping :meth:`forward_branches` exact on precomputed
        ``(seq_x, fre_x)`` tensors.

    - ``DBPNet.temporal_branch`` **(Temporal Attention Branch — TABNet)**

      - *Operations:* Scales spatial features by :math:`\sqrt{D}`
        (:math:`D = \text{n\_spatial\_filters}`), adds Vaswani sinusoidal
        positional encodings over time, runs ``n_layers`` pre-norm blocks
        (:class:`~braindecode.modules.PreNormBlock` +
        :class:`~braindecode.modules.TimmMlp`) with length-normalized attention
        scale :math:`(d_h \cdot T)^{-1/2}`, applies final
        :class:`torch.nn.LayerNorm`, a 1-D temporal convolution of kernel
        ``temporal_kernel_size`` followed by global temporal mean pooling, and
        a two-layer gated MLP (``Linear -> Sigmoid -> Dropout(drop_prob) ->
        Linear -> activation``).
      - *Role:* Captures long-range temporal dependencies across the decision
        window and compresses them into a ``branch_out_dim`` vector.

    - ``DBPNet.frequency_branch`` **(Frequency Residual Branch — FRBNet)**

      - *Operations:* Applies a :math:`1 \times 7 \times 7` strided 3-D stem
        convolution + :class:`torch.nn.BatchNorm3d` + :func:`torch.tanh` and
        per-band :math:`3 \times 3` spatial max pooling, followed by
        ``len(res_channels)`` 3-D spatial bottleneck stages
        (``(1, 1, 1) -> (1, 3, 3) -> (1, 1, 1)`` with residual dropout
        ``res_drop_prob``) interleaved with :math:`3 \times 3 \times 3`
        cross-band 3-D convolutions, a :math:`1 \times 1 \times 1` projection
        to ``branch_out_dim``, and global 3-D mean pooling over
        ``(n_bands, H', W')``.
      - *Role:* Extracts joint spatial-spectral cortical patterns across the
        canonical ``delta``/``theta``/``alpha``/``beta``/``gamma`` topomaps.

    - ``DBPNet.final_layer`` **(Fusion Classifier)**

      - *Operations:* :class:`torch.nn.Linear` mapping the concatenated
        ``2 * branch_out_dim`` vector (``8`` by default) to ``n_outputs``.
      - *Role:* Produces unnormalized class logits or regression targets.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Continuous-time sinusoidal positional encoding +
      length-normalized self-attention (:math:`(d_h \cdot T)^{-1/2}`) followed
      by local ``temporal_kernel_size`` 1-D filtering and window-wide mean
      pooling.
    - **Spatial:** ``spatial_filter`` learns linear channel combinations for
      the temporal stream, while ``topomap_proj`` maps 3-D sensor coordinates
      from ``chs_info`` (or MNE ``standard_1005`` lookup) via azimuthal
      equidistant projection
      :math:`(\rho \cos\varphi, \rho \sin\varphi)` with
      :math:`\rho = \frac{\pi}{2} - \text{elev}` onto a ``grid_size x grid_size``
      2-D scalp image via inverse-distance weighting.
    - **Spectral:** Hann-windowed quadrature cosine/sine FIR bandpass filters
      estimate per-channel :math:`\log_2` band power across ``freq_bands``
      (default ``[1, 3]``, ``[4, 7]``, ``[8, 13]``, ``[14, 30]``, ``[31, 50]``
      Hz), standardized across spatial pixels per band.

    .. rubric:: Additional Mechanisms

    - **Equivalence with the reference implementation:** :meth:`forward_branches`
      accepts precomputed ``(seq_x, fre_x)`` branch inputs directly and matches
      the reference ``DBPNet(in_channels)`` forward pass in float64, with two
      intentional cleanups documented here:
      (1) the reference's ``TransformerEncoder`` passed a time-first
      ``(T, B, D)`` tensor into a batch-first ``(1, max_len, D)`` positional
      encoding table (indexing ``:B`` instead of ``:T``); ``DBPNet`` applies
      sinusoidal positional encoding along the temporal axis ``T`` so
      predictions are batch-independent and valid for any batch size and window
      length; (2) ``FRBNet``'s unused ``self.linear`` attribute is omitted so
      every parameter participates in gradient computation, and global 3-D
      average pooling is written as ``.mean(dim=(2, 3, 4))`` (bitwise identical
      to ``AdaptiveAvgPool3d((1, 1, 1))`` without ``avg_pool3d``'s ``bfloat16``
      accelerator gap).

    Parameters
    ----------
    n_spatial_filters : int, default=32
        Number of spatial filter channels feeding ``temporal_branch``
        (``args.csp_comp=32`` and ``TABNet(in_channels=32)`` in
        [cai2024dbpnet]_). Must be divisible by ``n_heads``.
    n_heads : int, default=1
        Number of attention heads in ``temporal_branch`` (``num_heads=1`` in
        the reference ``TABNet``).
    n_layers : int, default=1
        Number of pre-norm self-attention blocks in ``temporal_branch``
        (``layers=1`` in the reference ``TABNet``).
    mlp_ratio : float, default=1.0
        Hidden-width multiplier of the transformer feed-forward sub-layer in
        ``temporal_branch`` (``fc1: D -> D``, i.e. ``1.0``, in the reference).
    temporal_conv_channels : int, default=64
        Output channels of the 1-D temporal convolution after self-attention
        (``64`` in ``TABNet.conv``).
    temporal_kernel_size : int, default=7
        Kernel size of the unpadded 1-D temporal convolution in
        ``temporal_branch`` (``7`` in ``TABNet.conv``); sets the minimum input
        length ``_min_n_times``.
    temporal_hidden_dim : int, default=16
        Hidden width between the sigmoid gate and ``branch_out_dim`` in
        ``temporal_branch`` (``16`` in ``TABNet.linear1``).
    branch_out_dim : int, default=4
        Output feature dimension of each parallel branch before concatenation
        (``4`` in both ``TABNet`` and ``FRBNet``, yielding ``8`` fused features).
    grid_size : int, default=32
        Height and width of the 2-D azimuthal scalp topomap
        (``args.image_size=32`` in [cai2024dbpnet]_).
    freq_bands : tuple of tuple of (float, float), default=((1.0, 3.0), (4.0, 7.0), (8.0, 13.0), (14.0, 30.0), (31.0, 50.0))
        Low and high cutoff frequencies in Hz for each spectral topomap band
        (``delta``, ``theta``, ``alpha``, ``beta``, ``gamma`` in
        [cai2024dbpnet]_).
    filter_kernel_size : int, default=65
        Odd tap length of the Hann-windowed quadrature bandpass FIR filters.
    default_sfreq : float, default=128.0
        Fallback sampling rate in Hz used to design ``band_filters`` when
        ``sfreq`` is ``None`` (``args.fs=128`` on KUL/DTU in [cai2024dbpnet]_).
    idw_power : float, default=2.0
        Inverse-distance exponent used to interpolate projected electrode
        coordinates onto the ``grid_size x grid_size`` scalp grid.
    idw_eps : float, default=1e-3
        Distance smoothing constant for ``topomap_proj``.
    pos_base : float, default=10000.0
        Wavelength base of the sinusoidal temporal positional encoding.
    stem_channels : int, default=32
        Output channels of the initial 3-D spatial stem convolution in
        ``frequency_branch`` (``32`` in ``FRBNet.conv1``).
    stem_kernel_size : int, default=7
        Odd spatial kernel size of ``FRBNet.conv1`` (``(1, 7, 7)`` with stride
        ``(1, 2, 2)``).
    stem_pool_kernel_size : int, default=3
        Odd spatial kernel size of ``FRBNet.pool1`` (``3`` with stride ``2``).
    res_channels : sequence of int, default=(64, 128, 256)
        Output channel widths of the 3-D residual bottleneck stages in
        ``frequency_branch``.
    res_strides : sequence of int, default=(1, 2, 2)
        Spatial ``(H, W)`` strides of each stage in ``res_channels``.
    attn_drop_prob : float, default=0.0
        Dropout probability inside the self-attention and feed-forward blocks of
        ``temporal_branch`` (``0.0`` in ``TABNet.cm_attn``).
    res_drop_prob : float, default=0.3
        Dropout probability at the output of each 3-D bottleneck stage in
        ``frequency_branch`` (``0.3`` in ``FRBNet``'s ``ResBlock``).
    drop_prob : float, default=0.8
        Dropout probability after the sigmoid gate in ``temporal_branch``
        (``0.8`` in ``TABNet``).
    norm_eps : float, default=1e-5
        Numerical ``eps`` for :class:`torch.nn.LayerNorm` and
        :class:`torch.nn.BatchNorm3d`.
    stat_eps : float, default=1e-6
        Numerical floor for :math:`\log_2` band-power and topomap z-scoring.
    init_std : float, default=0.01
        Standard deviation of the normal weight initializer on linear layers
        (``0.01`` in ``DBPNet._initialize_weights``).
    activation : type[nn.Module], default=nn.ReLU
        Activation class used across both branches.

    References
    ----------
    .. [cai2024dbpnet] Cai, S., Zhang, R., & Li, H. (2024). DBPNet:
       Dual-Branch Parallel Network with Temporal-Frequency Fusion for
       Auditory Attention Detection. Proceedings of the Thirty-Third
       International Joint Conference on Artificial Intelligence (IJCAI-24),
       3098-3106. https://doi.org/10.24963/ijcai.2024/345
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
        n_spatial_filters: PositiveInt = 32,
        n_heads: PositiveInt = 1,
        n_layers: PositiveInt = 1,
        mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1.0,
        temporal_conv_channels: PositiveInt = 64,
        temporal_kernel_size: PositiveInt = 7,
        temporal_hidden_dim: PositiveInt = 16,
        branch_out_dim: PositiveInt = 4,
        grid_size: PositiveInt = 32,
        freq_bands: tuple[tuple[PositiveFloat, PositiveFloat], ...] = (
            (1.0, 3.0),
            (4.0, 7.0),
            (8.0, 13.0),
            (14.0, 30.0),
            (31.0, 50.0),
        ),
        filter_kernel_size: OddInt = 65,
        default_sfreq: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 128.0,
        idw_power: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 2.0,
        idw_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-3,
        pos_base: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 10000.0,
        stem_channels: PositiveInt = 32,
        stem_kernel_size: OddInt = 7,
        stem_pool_kernel_size: OddInt = 3,
        res_channels: Sizes = (64, 128, 256),
        res_strides: Sizes = (1, 2, 2),
        attn_drop_prob: Probability = 0.0,
        res_drop_prob: Probability = 0.3,
        drop_prob: Probability = 0.8,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        stat_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        init_std: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.01,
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
        check_divisible(n_spatial_filters=n_spatial_filters, n_heads=n_heads)
        check_same_length(res_channels=res_channels, res_strides=res_strides)
        if len(freq_bands) == 0:
            raise ValueError(
                "freq_bands must contain at least one (f_low, f_high) band."
            )
        for idx, band in enumerate(freq_bands):
            if len(band) != 2 or band[0] >= band[1]:
                raise ValueError(
                    f"freq_bands[{idx}] must satisfy f_low < f_high, got {band!r}."
                )

        # Closed-form spatial resolution check through FRBNet's 2-D subsampling:
        # every strided stage (stem stride 2, pool stride 2, and res_strides > 1)
        # must receive at least ``stride`` spatial pixels per axis.
        if grid_size < 2:
            raise ValueError(f"grid_size must be >= 2, got {grid_size}.")
        spatial_hw = (
            grid_size + 2 * (stem_kernel_size // 2) - stem_kernel_size
        ) // 2 + 1
        if spatial_hw < 2:
            raise ValueError(
                f"grid_size={grid_size} collapses below 2x2 before stem pooling."
            )
        spatial_hw = (
            spatial_hw + 2 * (stem_pool_kernel_size // 2) - stem_pool_kernel_size
        ) // 2 + 1
        for stride in res_strides:
            if spatial_hw < stride:
                raise ValueError(
                    f"grid_size={grid_size} collapses below {stride}x{stride} under "
                    f"res_strides={tuple(res_strides)}; increase grid_size."
                )
            spatial_hw = (spatial_hw + 2 - 3) // stride + 1

        self.n_spatial_filters = int(n_spatial_filters)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.mlp_ratio = float(mlp_ratio)
        self.temporal_conv_channels = int(temporal_conv_channels)
        self.temporal_kernel_size = int(temporal_kernel_size)
        self.temporal_hidden_dim = int(temporal_hidden_dim)
        self.branch_out_dim = int(branch_out_dim)
        self.grid_size = int(grid_size)
        self.freq_bands = tuple((float(lo), float(hi)) for lo, hi in freq_bands)
        self.n_bands = len(self.freq_bands)
        self.filter_kernel_size = int(filter_kernel_size)
        self.default_sfreq = float(default_sfreq)
        self.idw_power = float(idw_power)
        self.idw_eps = float(idw_eps)
        self.pos_base = float(pos_base)
        self.stem_channels = int(stem_channels)
        self.stem_kernel_size = int(stem_kernel_size)
        self.stem_pool_kernel_size = int(stem_pool_kernel_size)
        self.res_channels = tuple(int(c) for c in res_channels)
        self.res_strides = tuple(int(s) for s in res_strides)
        self.attn_drop_prob = float(attn_drop_prob)
        self.res_drop_prob = float(res_drop_prob)
        self.drop_prob = float(drop_prob)
        self.norm_eps = float(norm_eps)
        self.stat_eps = float(stat_eps)
        self.init_std = float(init_std)
        self.activation = activation

        # Unpadded Conv1d in temporal_branch needs at least temporal_kernel_size steps.
        self._min_n_times = self.temporal_kernel_size
        if self._signal_param("n_times") is not None:
            check_bounds(
                temporal_kernel_size=self.temporal_kernel_size,
                n_times=self.n_times,
            )

        raw_sfreq = self._signal_param("sfreq")
        eff_sfreq = float(raw_sfreq) if raw_sfreq is not None else self.default_sfreq
        self.register_buffer(
            "band_filters",
            _build_quadrature_band_filters(
                freq_bands=self.freq_bands,
                sfreq=eff_sfreq,
                kernel_size=self.filter_kernel_size,
            ),
            persistent=False,
        )
        self.register_buffer(
            "topomap_proj",
            _build_azimuthal_idw_projection(
                n_chans=self.n_chans,
                chs_info=self._signal_param("chs_info"),
                grid_size=self.grid_size,
                power=self.idw_power,
                eps=self.idw_eps,
            ),
            persistent=False,
        )

        # Differentiable linear spatial filter replacing offline CSP
        self.spatial_filter = nn.Conv1d(
            self.n_chans, self.n_spatial_filters, kernel_size=1, bias=False
        )
        self.temporal_branch = _TemporalBranch(
            in_channels=self.n_spatial_filters,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            mlp_ratio=self.mlp_ratio,
            conv_channels=self.temporal_conv_channels,
            kernel_size=self.temporal_kernel_size,
            hidden_dim=self.temporal_hidden_dim,
            out_dim=self.branch_out_dim,
            pos_base=self.pos_base,
            attn_drop_prob=self.attn_drop_prob,
            head_drop_prob=self.drop_prob,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )
        self.frequency_branch = _FrequencyBranch(
            stem_channels=self.stem_channels,
            stem_kernel_size=self.stem_kernel_size,
            stem_pool_kernel_size=self.stem_pool_kernel_size,
            res_channels=self.res_channels,
            res_strides=self.res_strides,
            out_dim=self.branch_out_dim,
            res_drop_prob=self.res_drop_prob,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )
        self.final_layer = nn.Linear(2 * self.branch_out_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Apply DBPNet's Kaiming Conv3d, normal Linear, and Xavier QKV init."""
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                module.reset_parameters()
            elif isinstance(module, (nn.BatchNorm3d, nn.LayerNorm)):
                module.reset_parameters()
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=self.init_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for block in self.temporal_branch.blocks:
            block.attn.reset_parameters()

    def _compute_frequency_topomaps(self, x: torch.Tensor) -> torch.Tensor:
        """Convert raw ``(B, C, T)`` EEG into ``(B, 1, n_bands, H, W)`` topomaps."""
        batch_size, n_chans, n_times = x.shape
        # Quadrature bandpass filtering across all electrodes: (B * C, 2 * n_bands, T)
        filters = self.band_filters.to(dtype=x.dtype, device=x.device)
        pad = self.filter_kernel_size // 2
        band_resp = F.conv1d(
            x.reshape(batch_size * n_chans, 1, n_times),
            filters,
            padding=pad,
        )
        # Sum cosine/sine quadrature energy and average over time: (B, C, n_bands)
        band_power = (
            band_resp.reshape(batch_size, n_chans, self.n_bands, 2, -1)
            .square()
            .sum(dim=3)
            .mean(dim=-1)
        )
        # Per-band log2 power matching DBPNet's FFT band-energy log2 scaling: (B, C, n_bands)
        log2_power = torch.log2(band_power + self.stat_eps)
        # Interpolate electrodes onto azimuthal 2-D scalp grid: (B, H * W, n_bands)
        proj = self.topomap_proj.to(dtype=x.dtype, device=x.device)
        grid_maps = torch.matmul(proj, log2_power)
        # Standardize each band's spatial map to zero mean and unit variance: (B, H * W, n_bands)
        mean = grid_maps.mean(dim=1, keepdim=True)
        std = torch.sqrt(
            (grid_maps - mean).square().mean(dim=1, keepdim=True) + self.stat_eps
        )
        norm_maps = (grid_maps - mean) / std
        # Reshape to 5-D (batch, 1, n_bands, grid_size, grid_size) for FRBNet
        return norm_maps.permute(0, 2, 1).reshape(
            batch_size, 1, self.n_bands, self.grid_size, self.grid_size
        )

    def forward_branches(
        self,
        seq_x: torch.Tensor,
        fre_x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Run ``TABNet`` and ``FRBNet`` directly on precomputed branch tensors.

        Parameters
        ----------
        seq_x : torch.Tensor
            Temporal-branch input of shape ``(batch, n_spatial_filters, n_times)``
            or ``(batch, 1, n_spatial_filters, n_times)`` (the reference layout).
        fre_x : torch.Tensor
            Frequency-branch input of shape
            ``(batch, 1, n_bands, grid_size, grid_size)``.
        return_features : bool, default=False
            If ``True``, return the dictionary of fused and per-branch features.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits ``(batch, n_outputs)`` or feature dictionary.
        """
        if seq_x.ndim == 4 and seq_x.size(1) == 1:
            seq_x = seq_x.squeeze(1)
        if seq_x.ndim != 3 or seq_x.size(1) != self.n_spatial_filters:
            raise ValueError(
                f"Expected seq_x shape (batch, {self.n_spatial_filters}, n_times), "
                f"got {seq_x.shape}."
            )
        if seq_x.size(-1) < self.temporal_kernel_size:
            raise ValueError(
                f"seq_x needs at least {self.temporal_kernel_size} time steps, "
                f"got {seq_x.size(-1)}."
            )
        if (
            fre_x.ndim != 5
            or fre_x.size(1) != 1
            or fre_x.size(2) != self.n_bands
            or fre_x.size(3) != self.grid_size
            or fre_x.size(4) != self.grid_size
        ):
            raise ValueError(
                f"Expected fre_x shape (batch, 1, {self.n_bands}, "
                f"{self.grid_size}, {self.grid_size}), got {fre_x.shape}."
            )
        # Temporal Attention Branch (TABNet): (batch, branch_out_dim)
        tem_feat = self.temporal_branch(seq_x)
        # Frequency Residual Branch (FRBNet): (batch, branch_out_dim)
        fre_feat = self.frequency_branch(fre_x)
        # Concatenate dual-branch features: (batch, 2 * branch_out_dim)
        fused = torch.cat((tem_feat, fre_feat), dim=1)
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": fused,
                "temporal_features": tem_feat,
                "frequency_features": fre_feat,
                "cls_token": None,
            }
            return out
        # Linear classification head: (batch, n_outputs)
        return self.final_layer(fused)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Classify raw multi-channel EEG windows with ``DBPNet``.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": fused, "temporal_features": tem,
            "frequency_features": fre, "cls_token": None}``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Output logits of shape ``(batch, n_outputs)``, or the feature dict
            when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"DBPNet expects 3-D input (batch, n_chans, n_times), got {x.shape}."
            )
        check_n_chans(x, self.n_chans, "DBPNet")
        # Spatial projection for the temporal branch: (batch, n_spatial_filters, n_times)
        seq_x = self.spatial_filter(x)
        # 5-band azimuthal 2-D scalp log2-power topomaps: (batch, 1, n_bands, H, W)
        fre_x = self._compute_frequency_topomaps(x)
        # Temporal Attention Branch (TABNet): (batch, branch_out_dim)
        tem_feat = self.temporal_branch(seq_x)
        # Frequency Residual Branch (FRBNet): (batch, branch_out_dim)
        fre_feat = self.frequency_branch(fre_x)
        # Concatenate dual-branch features: (batch, 2 * branch_out_dim)
        fused = torch.cat((tem_feat, fre_feat), dim=1)
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": fused,
                "temporal_features": tem_feat,
                "frequency_features": fre_feat,
                "cls_token": None,
            }
            return out
        # Linear classification head: (batch, n_outputs)
        return self.final_layer(fused)


class _LengthScaledSelfMixer(nn.Module):
    """Multi-head temporal self-mixing scaled by ``(head_dim * seq_len) ** -0.5``.

    Shared ``TimmAttention`` uses fixed ``head_dim ** -0.5`` without DBPNet's
    additional ``seq_len ** -0.5`` normalization over unpatched time steps.

    Steps: fused QKV projection -> split into ``n_heads`` -> dot-product scores
    scaled by ``head_dim ** -0.5`` and ``seq_len ** -0.5`` -> softmax + dropout
    -> weighted value sum -> output linear projection + dropout.
    Input and output shapes: ``(batch, n_times, dim)``.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        attn_drop: float,
        proj_drop: float,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.head_scale = self.head_dim**-0.5
        self.in_proj = nn.Linear(dim, 3 * dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.out_proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Xavier-uniform initialization matching ``model_module.MultiheadAttention``."""
        nn.init.xavier_uniform_(self.in_proj.weight)
        nn.init.zeros_(self.in_proj.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape
        # Fused QKV projection reshaped per head: 3 x (batch, n_heads, seq_len, head_dim)
        q, k, v = self.in_proj(x).chunk(3, dim=-1)
        q = q.reshape(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        # Scale queries by head_dim^-0.5 and logits by seq_len^-0.5: (batch, n_heads, T, T)
        scores = ((q * self.head_scale) @ k.transpose(-2, -1)) * (seq_len**-0.5)
        weights = self.attn_drop(torch.softmax(scores, dim=-1))
        # Aggregate values and project back to dim: (batch, seq_len, dim)
        mixed = (weights @ v).transpose(1, 2).reshape(batch_size, seq_len, dim)
        return self.proj_drop(self.out_proj(mixed))


class _TemporalBranch(nn.Module):
    """Temporal Attention Branch (``TABNet``) of ``DBPNet``.

    Steps: transpose ``(B, D, T)`` to ``(B, T, D)`` and scale by ``sqrt(D)`` ->
    add sinusoidal positional encoding over ``T`` -> ``n_layers`` pre-norm
    blocks -> final ``LayerNorm`` -> transpose to ``(B, D, T)`` -> 1-D conv +
    activation + mean over time -> ``Linear -> Sigmoid -> Dropout -> Linear ->
    activation``.
    Input shape: ``(batch, in_channels, n_times)``.
    Output shape: ``(batch, out_dim)``.
    """

    def __init__(
        self,
        in_channels: int,
        n_heads: int,
        n_layers: int,
        mlp_ratio: float,
        conv_channels: int,
        kernel_size: int,
        hidden_dim: int,
        out_dim: int,
        pos_base: float,
        attn_drop_prob: float,
        head_drop_prob: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.dim = in_channels
        self.embed_scale = math.sqrt(in_channels)
        dim_even = in_channels + (in_channels % 2)
        inv_freq = torch.exp(
            torch.arange(0, dim_even, 2, dtype=torch.float32)
            * (-math.log(pos_base) / dim_even)
        ).view(1, 1, -1)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.embed_drop = nn.Dropout(attn_drop_prob)

        mlp_hidden = max(1, int(round(in_channels * mlp_ratio)))
        norm_layer = partial(nn.LayerNorm, eps=norm_eps)
        self.blocks = nn.ModuleList(
            [
                PreNormBlock(
                    dim=in_channels,
                    attn=_LengthScaledSelfMixer(
                        dim=in_channels,
                        n_heads=n_heads,
                        attn_drop=attn_drop_prob,
                        proj_drop=attn_drop_prob,
                    ),
                    mlp=TimmMlp(
                        in_features=in_channels,
                        hidden_features=mlp_hidden,
                        act_layer=activation,
                        drop=attn_drop_prob,
                    ),
                    norm_layer=norm_layer,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(in_channels, eps=norm_eps)
        self.temporal_conv = nn.Conv1d(in_channels, conv_channels, kernel_size)
        self.conv_act = activation()
        self.linear1 = nn.Linear(conv_channels, hidden_dim)
        self.head_drop = nn.Dropout(head_drop_prob)
        self.linear2 = nn.Linear(hidden_dim, out_dim)
        self.out_act = activation()

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        # Scale embedded channels in time-sequence layout: (batch, n_times, dim)
        tokens = eeg.transpose(1, 2) * self.embed_scale
        # Dynamic Vaswani sinusoidal positional encoding over time: (1, n_times, dim)
        positions = torch.arange(
            tokens.size(1), device=tokens.device, dtype=tokens.dtype
        ).view(1, -1, 1)
        angles = positions * self.inv_freq.to(dtype=tokens.dtype)
        pe = torch.stack((torch.sin(angles), torch.cos(angles)), dim=-1).flatten(2)[
            ..., : self.dim
        ]
        tokens = self.embed_drop(tokens + pe)
        # Pre-norm temporal self-attention layers + final LayerNorm: (batch, n_times, dim)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        # Local 1-D temporal convolution and window-wide mean pool: (batch, conv_channels)
        conv_out = self.conv_act(self.temporal_conv(tokens.transpose(1, 2))).mean(
            dim=-1
        )
        # Sigmoid-gated projection with dropout to branch output: (batch, out_dim)
        gated = self.head_drop(torch.sigmoid(self.linear1(conv_out)))
        return self.out_act(self.linear2(gated))


class _SpatialConv3dBN(nn.Module):
    """Per-band 2-D spatial convolution in 3-D layout ``(1, k, k)`` + ``BatchNorm3d``.

    Steps: ``Conv3d(in_ch, out_ch, (1, k, k), stride=(1, s, s), padding=(0, p, p), bias=False)``
    followed by ``BatchNorm3d(out_ch)``.
    Input shape: ``(batch, in_channels, n_bands, H, W)``.
    Output shape: ``(batch, out_channels, n_bands, H', W')``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
        norm_eps: float,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=(1, kernel_size, kernel_size),
            stride=(1, stride, stride),
            padding=(0, padding, padding),
            bias=False,
        )
        self.bn = nn.BatchNorm3d(out_channels, eps=norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Spatial 3-D convolution and batch normalization: (batch, out_ch, F, H', W')
        return self.bn(self.conv(x))


class _BottleneckStage3d(nn.Module):
    """3-D spatial bottleneck stage (``ResBlock`` of ``FRBNet``).

    ``braindecode.modules`` provides 1-D SEANet and transformer residuals, not
    per-band 3-D ``(1, 1, 1) -> (1, 3, 3) -> (1, 1, 1)`` spatial bottlenecks.

    Steps: ``1x1x1`` conv+BN+act -> strided ``1x3x3`` conv+BN+act -> ``1x1x1``
    conv+BN -> add ``1x1x1`` shortcut when channels or stride change ->
    activation -> dropout.
    Input shape: ``(batch, in_channels, n_bands, H, W)``.
    Output shape: ``(batch, out_channels, n_bands, H', W')``.
    """

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        stride: int,
        drop_prob: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.conv1 = _SpatialConv3dBN(
            in_channels, mid_channels, 1, 1, 0, norm_eps=norm_eps
        )
        self.conv2 = _SpatialConv3dBN(
            mid_channels, mid_channels, 3, stride, 1, norm_eps=norm_eps
        )
        self.conv3 = _SpatialConv3dBN(
            mid_channels, out_channels, 1, 1, 0, norm_eps=norm_eps
        )
        self.act = activation()
        self.downsample: nn.Module | None
        if in_channels != out_channels or stride != 1:
            self.downsample = _SpatialConv3dBN(
                in_channels, out_channels, 1, stride, 0, norm_eps=norm_eps
            )
        else:
            self.downsample = None
        self.drop = nn.Dropout(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        # 1x1x1 reduction + activation: (batch, mid_ch, F, H, W)
        out = self.act(self.conv1(x))
        # Strided 1x3x3 spatial filtering + activation: (batch, mid_ch, F, H', W')
        out = self.act(self.conv2(out))
        # 1x1x1 expansion: (batch, out_ch, F, H', W')
        out = self.conv3(out)
        if self.downsample is not None:
            identity = self.downsample(identity)
        # Residual addition, post-activation, and dropout: (batch, out_ch, F, H', W')
        return self.drop(self.act(out + identity))


class _FrequencyBranch(nn.Module):
    """Frequency Residual Branch (``FRBNet``) of ``DBPNet``.

    Steps: ``1x7x7`` spatial stem + ``tanh`` + per-band 2-D ``MaxPool2d`` ->
    ``_BottleneckStage3d`` stages interleaved with ``3x3x3`` cross-band
    ``Conv3d + BatchNorm3d + activation`` -> ``1x1x1`` head ``Conv3d +
    BatchNorm3d + activation`` -> global 3-D mean over ``(F, H', W')`` +
    activation.
    Input shape: ``(batch, 1, n_bands, grid_size, grid_size)``.
    Output shape: ``(batch, out_dim)``.
    """

    def __init__(
        self,
        stem_channels: int,
        stem_kernel_size: int,
        stem_pool_kernel_size: int,
        res_channels: Sequence[int],
        res_strides: Sequence[int],
        out_dim: int,
        res_drop_prob: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.stem_channels = stem_channels
        self.stem = _SpatialConv3dBN(
            1,
            stem_channels,
            kernel_size=stem_kernel_size,
            stride=2,
            padding=stem_kernel_size // 2,
            norm_eps=norm_eps,
        )
        self.stem_pool = nn.MaxPool2d(
            kernel_size=stem_pool_kernel_size,
            stride=2,
            padding=stem_pool_kernel_size // 2,
        )

        stages: list[nn.Module] = []
        in_ch = stem_channels
        n_stages = len(res_channels)
        for idx, (out_ch, stride) in enumerate(zip(res_channels, res_strides)):
            stages.append(
                _BottleneckStage3d(
                    in_channels=in_ch,
                    mid_channels=in_ch,
                    out_channels=out_ch,
                    stride=stride,
                    drop_prob=res_drop_prob,
                    norm_eps=norm_eps,
                    activation=activation,
                )
            )
            if idx < n_stages - 1:
                stages.append(
                    nn.Sequential(
                        nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
                        nn.BatchNorm3d(out_ch, eps=norm_eps),
                        activation(),
                    )
                )
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)
        self.head = nn.Sequential(
            nn.Conv3d(in_ch, out_dim, kernel_size=1),
            nn.BatchNorm3d(out_dim, eps=norm_eps),
            activation(),
        )
        self.out_act = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Spatial stem + tanh nonlinearity: (batch, stem_ch, F, H // 2, W // 2)
        x = torch.tanh(self.stem(x))
        batch_size, channels, n_bands, height, width = x.shape
        # Per-band 2-D spatial max pooling: (batch, stem_ch, F, H // 4, W // 4)
        pooled = self.stem_pool(
            x.reshape(batch_size, channels * n_bands, height, width)
        )
        x = pooled.reshape(
            batch_size, channels, n_bands, pooled.size(-2), pooled.size(-1)
        )
        # 3-D spatial bottleneck and cross-band stages: (batch, res_ch[-1], F, H', W')
        x = self.stages(x)
        # 1x1x1 channel compression and global 3-D mean pooling: (batch, out_dim)
        x = self.head(x).mean(dim=(2, 3, 4))
        return self.out_act(x)


def _build_quadrature_band_filters(
    freq_bands: tuple[tuple[float, float], ...],
    sfreq: float,
    kernel_size: int,
) -> torch.Tensor:
    """Build ``(2 * n_bands, 1, kernel_size)`` Hann-windowed cosine/sine FIR filters."""
    nyquist = max(0.5 * sfreq, 1.0)
    t = (
        torch.arange(kernel_size, dtype=torch.float64) - (kernel_size - 1) / 2.0
    ) / max(sfreq, 1.0)
    window = torch.hann_window(kernel_size, periodic=False, dtype=torch.float64)
    kernels: list[torch.Tensor] = []
    for f_low, f_high in freq_bands:
        lo = min(f_low, 0.90 * nyquist)
        hi = min(max(f_high, lo + 0.05 * nyquist), 0.98 * nyquist)
        center = 0.5 * (lo + hi)
        half_bw = max(0.5 * (hi - lo), 0.25)
        envelope = window * torch.sinc(2.0 * half_bw * t)
        cos_k = envelope * torch.cos(2.0 * math.pi * center * t)
        sin_k = envelope * torch.sin(2.0 * math.pi * center * t)
        norm = torch.sqrt(cos_k.square().sum() + sin_k.square().sum()).clamp_min(1e-8)
        kernels.append(cos_k / norm)
        kernels.append(sin_k / norm)
    return torch.stack(kernels, dim=0).unsqueeze(1).to(dtype=torch.float32)


@lru_cache(maxsize=1)
def _standard_1005_positions() -> dict[str, np.ndarray]:
    """Case-insensitive MNE ``standard_1005`` channel-name -> head 3-D coordinates."""
    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    montage.apply_trans(mne.channels.compute_native_head_t(montage))
    return {
        name.lower(): np.asarray(pos, dtype=np.float64)
        for name, pos in montage.get_positions()["ch_pos"].items()
    }


def _azimuthal_equidistant_2d(pos3: np.ndarray) -> np.ndarray:
    """Azimuthal equidistant projection matching ``DBPNet/function.py::azim_proj``."""
    x, y, z = pos3[:, 0], pos3[:, 1], pos3[:, 2]
    elev = np.arctan2(z, np.hypot(x, y))
    az = np.arctan2(y, x)
    rho = 0.5 * math.pi - elev
    return np.stack((rho * np.cos(az), rho * np.sin(az)), axis=-1)


def _build_azimuthal_idw_projection(
    n_chans: int,
    chs_info: list[dict] | None,
    grid_size: int,
    power: float,
    eps: float,
) -> torch.Tensor:
    """Build row-normalized ``(grid_size**2, n_chans)`` azimuthal scalp IDW weights."""
    xy: np.ndarray | None = None
    extracted = extract_channel_locations_from_chs_info(
        chs_info, num_channels=n_chans, fill_missing=True
    )
    if (
        extracted is not None
        and isinstance(chs_info, (list, tuple))
        and len(chs_info) >= n_chans
    ):
        pos3 = np.full((n_chans, 3), np.nan, dtype=np.float64)
        given = np.isfinite(extracted).all(axis=1) & (
            np.abs(extracted).max(axis=1) >= 1e-8
        )
        for idx in np.flatnonzero(given):
            pos3[int(idx)] = np.asarray(chs_info[int(idx)]["loc"][:3], dtype=np.float64)
        if (~given).any():
            std_map = _standard_1005_positions()
            for idx in np.flatnonzero(~given):
                ch = chs_info[int(idx)]
                ch_name = ch.get("ch_name") if isinstance(ch, dict) else None
                if isinstance(ch_name, str) and ch_name.lower() in std_map:
                    pos3[int(idx)] = std_map[ch_name.lower()]
        if np.isfinite(pos3).all() and (np.abs(pos3).max(axis=1).min() >= 1e-8):
            xy = _azimuthal_equidistant_2d(pos3)

    if xy is None:
        if n_chans == 1:
            xy = np.zeros((1, 2), dtype=np.float64)
        else:
            idx = np.arange(n_chans, dtype=np.float64) + 0.5
            r = np.sqrt(idx / n_chans)
            theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
            xy = np.stack((r * np.cos(theta), r * np.sin(theta)), axis=-1)
    else:
        span = np.ptp(xy, axis=0)
        center = 0.5 * (xy.max(axis=0) + xy.min(axis=0))
        scale = max(float(span.max()) * 0.5, 1e-6)
        xy = (xy - center) / scale

    gx = np.linspace(-1.0, 1.0, grid_size, dtype=np.float64)
    gy = np.linspace(-1.0, 1.0, grid_size, dtype=np.float64)
    mesh_x, mesh_y = np.meshgrid(gx, gy, indexing="ij")
    grid_pts = np.stack((mesh_x.ravel(), mesh_y.ravel()), axis=-1)

    dists = np.linalg.norm(grid_pts[:, None, :] - xy[None, :, :], axis=-1)
    weights = 1.0 / np.power(dists + eps, power)
    weights /= weights.sum(axis=-1, keepdims=True)
    return torch.tensor(weights, dtype=torch.float32)
