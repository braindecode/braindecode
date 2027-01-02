# Authors: Ziyu Jia, Youfang Lin, Xiyang Cai, Haobin Chen, Haijun Gou, Jing Wang (original paper)
#          TorchEEG contributors and Braindecode developers
#
# License: MIT

from __future__ import annotations

import math
from functools import lru_cache
from typing import Annotated

import mne
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import check_n_chans
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    extract_channel_locations_from_chs_info,
)
from braindecode.util import resolve_montage_name


class SSTEmotionNet(EEGModuleMixin, nn.Module, license="mit"):
    r"""SST-EmotionNet from Jia et al. (2020) [jia2020sstemotionnet]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    :Application: Emotion Recognition
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 128 Hz
    :Inputs: n_chans, n_outputs
    :Example: ``SSTEmotionNet(n_chans=22, n_outputs=4, n_times=256, sfreq=128.0)``

    .. versionadded:: 2.2

    Spatial-Spectral-Temporal based Attention 3-D Dense Network
    (SST-EmotionNet) decodes EEG emotion states by fusing two parallel 3-D
    attention-guided DenseNet streams over a 2-D scalp topographic grid
    [jia2020sstemotionnet]_: a spatial-spectral stream operating over canonical
    frequency-band differential-entropy (DE) maps and a spatial-temporal stream
    operating over resampled time-slice topomaps. This class adapts the
    MIT-licensed ``SSTEmotionNet`` architecture from ``torcheeg``
    [torcheegsst]_ with exact closed-form feature dimensions and an integrated
    differentiable raw-EEG ``(batch, n_chans, n_times)`` topographic
    band-entropy and temporal interpolation front-end (plus :meth:`forward_grid`
    for pre-computed 4-D ``(batch, F_spec + F_temp, H, W)`` grids).

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/sstemotionnet_arch.png
        :align: center
        :alt: SSTEmotionNet architecture
        :width: 100%

    Given raw 3-D EEG :math:`x \in \mathbb{R}^{B \times C \times T}`,
    ``SSTEmotionNet`` extracts :math:`F_s` log-band-power (Gaussian DE) channel
    vectors via a quadrature windowed-sinc bandpass bank and :math:`F_t`
    temporally interpolated frames, projects both onto an :math:`H \times W`
    2-D scalp sensor grid via inverse-distance spatial interpolation from
    ``chs_info``, encodes each 3-D volume with an attention-gated 3-D DenseNet,
    and fuses the two stream embeddings through a classification head::

        x (B, C, T)
          ├─> quadrature bandpass DE + channel z-score -> (B, C, F_s)
          │     -> 2-D scalp IDW projection -> spectral_grid (B, H, W, F_s)
          │     -> spatial_spectral: 3-D Attention DenseNet -> f_spec (B, C_spec)
          └─> linear temporal resampling + min-max norm -> (B, C, F_t)
                -> 2-D scalp IDW projection -> temporal_grid (B, H, W, F_t)
                -> spatial_temporal: subsampled 3-D Attention DenseNet -> f_temp (B, C_temp)
          -> concat [f_spec, f_temp] -> (B, C_spec + C_temp)
          -> fusion_proj: Linear -> task_drop -> features (B, hidden_dim)   [return_features]
          -> final_layer: Linear(hidden_dim, n_outputs) -> logits (B, n_outputs)

    .. rubric:: Macro Components

    - ``SSTEmotionNet.spatial_proj`` and ``SSTEmotionNet.band_filters`` **Raw-to-3D-grid front-end**

      *Operations.* Builds a non-negative row-normalized inverse-distance
      spatial interpolation matrix :math:`M \in \mathbb{R}^{(H W) \times C}`
      mapping electrode :math:`(x, y)` coordinates onto an :math:`H \times W`
      grid. Spectral features are computed by convolving each channel with
      paired cosine/sine windowed-sinc bandpass kernels across ``freq_bands``
      (:math:`F_s = 5` bands by default), averaging quadrature envelope power
      over time, taking :math:`\tfrac{1}{2}\log(\text{power} + \varepsilon)`
      with channel z-scoring, and projecting via :math:`M` to
      :math:`(B, H, W, F_s)`. Temporal features resample :math:`T \to F_t`
      (``n_temporal_frames=25``) via linear interpolation, apply per-window
      min-max normalization, and project via :math:`M` to
      :math:`(B, H, W, F_t)`.

      *Role.* Bridges Braindecode's ``(batch, n_chans, n_times)`` input contract
      to the 3-D spatial-spectral and spatial-temporal volumes expected by
      [jia2020sstemotionnet]_ without offline preprocessing or non-portable FFT
      dtypes.

    - ``SSTEmotionNet.spatial_spectral`` **Spatial-spectral 3-D Attention DenseNet**

      *Operations.* Unsubsampled initial :math:`(3 \times 3 \times 1)`
      ``Conv3d`` into ``2 * spectral_growth_rate`` channels followed by
      ``n_dense_blocks`` stages of ``_SpatialTemporalGate3D`` (3-D spatial and
      spectral sigmoid gating), ``_DenseStage3D`` (factorized :math:`1 \times 1
      \times 1` bottleneck, :math:`3 \times 3 \times 1` spatial, :math:`1 \times
      1 \times 1`, and :math:`1 \times 1 \times 3` spectral convolutions), and
      compressed ``_TransitionStage3D`` (:math:`\text{reduction} = 0.5`,
      :math:`2 \times 2 \times 2` average pooling), ending with
      ``BatchNorm3d -> activation -> AvgPool3d``.

      *Role.* Learns multi-scale topographic interactions across frequency
      bands.

    - ``SSTEmotionNet.spatial_temporal`` **Spatial-temporal 3-D Attention DenseNet**

      *Operations.* Subsampled initial stem — :math:`(5 \times 5 \times 3)`
      ``Conv3d`` with stride :math:`(2, 2, 1)`, ``BatchNorm3d``, ``activation``,
      and :math:`(2 \times 2 \times 2)` ``MaxPool3d`` — followed by
      ``n_dense_blocks`` attention-gated 3-D dense blocks (without transition
      channel compression, ``temporal_reduction=0.0``) and global 3-D average
      pooling.

      *Role.* Captures fine-grained topographic dynamics across time slices
      while halving spatial resolution early to control 3-D compute cost.

    - ``SSTEmotionNet.fusion_proj``, ``SSTEmotionNet.task_drop``, and ``SSTEmotionNet.final_layer`` **Stream fusion head**

      *Operations.* Concatenates ``[f_spec, f_temp]``, projects to
      ``hidden_dim`` (default ``50``, matching ``layers[0]`` in ``torcheeg``),
      applies ``Dropout(drop_prob)``, and maps to ``(batch, n_outputs)`` via
      ``final_layer``.

      *Role.* Combines complementary spectral-topographic and
      temporal-topographic representations into emotion class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** supports any window length ``n_times >= 2`` (`_time_axis =
      "free"`), linearly resampling waveforms to ``n_temporal_frames`` slices
      and convolving along depth with :math:`(1 \times 1 \times 3)` 3-D kernels
      plus temporal sigmoid attention.
    - **Spatial:** maps 3-D ``chs_info`` sensor coordinates (with MNE
      ``standard_1005`` name lookup and deterministic perimeter/grid placement
      when coordinates are absent) onto ``grid_size`` (:math:`H, W \ge 16`).
    - **Spectral:** extracts ``len(freq_bands)`` canonical band-entropy maps
      (default :math:`\delta, \theta, \alpha, \beta, \gamma` over 1–50 Hz,
      clamped smoothly below Nyquist when ``sfreq`` is low).

    .. rubric:: Additional Mechanisms

    - **Direct 4-D grid entry point:** :meth:`forward_grid` accepts pre-built
      ``(batch, len(freq_bands) + n_temporal_frames, H, W)`` tensors directly
      and reproduces ``torcheeg.models.SSTEmotionNet`` bit-for-bit in
      ``float64``.
    - **Feature dictionary:** ``model(x, return_features=True)`` returns
      ``{"features": fused_hidden, "embedding": fused_hidden,
      "spectral_features": f_spec, "temporal_features": f_temp, "cls_token":
      None}``.

    Parameters
    ----------
    grid_size : tuple of (int, int), default=(16, 16)
        Height and width :math:`(H, W)` of the 2-D scalp grid (each must be
        ``>= 16`` so 3-D pooling transitions remain valid).
    freq_bands : tuple of tuple of (float, float), default=((1.0, 4.0), (4.0, 8.0), (8.0, 14.0), (14.0, 31.0), (31.0, 50.0))
        Low and high cutoff frequencies in Hz for each spectral DE map; its
        length sets ``spectral_in_channels`` (:math:`F_s = 5`).
    n_temporal_frames : int, default=25
        Number of resampled temporal 2-D maps stacked in the spatial-temporal
        stream (``temporal_in_channels=25`` in ``torcheeg``).
    filter_kernel_size : int, default=65
        Odd tap length of the quadrature windowed-sinc bandpass filters used to
        estimate per-band log power from raw EEG.
    default_sfreq : float, default=128.0
        Fallback sampling rate in Hz used to design ``band_filters`` when
        ``sfreq=None``.
    idw_power : float, default=2.0
        Inverse-distance exponent :math:`p` in the sensor-to-grid spatial
        interpolation weights :math:`w_{g, c} \propto (\|u_g - u_c\| +
        \varepsilon_{\mathrm{idw}})^{-p}`.
    idw_eps : float, default=1e-3
        Distance smoothing floor in normalized grid coordinates for
        ``spatial_proj``.
    spectral_depth : int, default=16
        Depth parameter of the spatial-spectral 3-D DenseNet; must satisfy
        ``(spectral_depth - 4) % 3 == 0`` (``spectral_depth=16`` in
        ``torcheeg``).
    temporal_depth : int, default=22
        Depth parameter of the spatial-temporal 3-D DenseNet; must satisfy
        ``(temporal_depth - 4) % 3 == 0`` (``temporal_depth=22`` in
        ``torcheeg``).
    spectral_growth_rate : int, default=12
        Channel growth rate per layer in ``spatial_spectral``.
    temporal_growth_rate : int, default=24
        Channel growth rate per layer in ``spatial_temporal``.
    n_dense_blocks : int, default=3
        Number of attention-guided 3-D dense blocks per stream
        (``num_dense_block=3`` in ``torcheeg``).
    spectral_reduction : float, default=0.5
        Transition compression fraction in ``(0, 1)`` for ``spatial_spectral``
        (``reduction=0.5`` in ``torcheeg``).
    temporal_reduction : float, default=0.0
        Transition compression fraction in ``[0, 1)`` for ``spatial_temporal``
        (``0.0`` = no compression, matching ``torcheeg``).
    bottleneck : bool, default=True
        Include :math:`1 \times 1 \times 1` bottleneck projections of width
        ``4 * growth_rate`` inside each 3-D dense layer.
    hidden_dim : int, default=50
        Width of the stream-fusion linear projection before ``final_layer``
        (``hid_channels=50`` in ``torcheeg``).
    dense_drop_prob : float, default=0.0
        Dropout probability at the end of each 3-D dense layer
        (``densenet_dropout`` in ``torcheeg``).
    drop_prob : float, default=0.0
        Dropout probability after ``fusion_proj`` (``task_dropout`` in
        ``torcheeg``).
    batch_norm_eps : float, default=1.1e-5
        ``eps`` argument of all :class:`torch.nn.BatchNorm3d` layers
        (``1.1e-5`` in ``torcheeg``).
    stat_eps : float, default=1e-6
        Numerical floor for log-power, z-score, and min-max normalization in
        the raw-EEG front-end.
    activation : type[nn.Module], default=nn.ReLU
        Activation class used throughout both 3-D DenseNet streams.

    References
    ----------
    .. [jia2020sstemotionnet] Jia, Z., Lin, Y., Cai, X., Chen, H., Gou, H., &
       Wang, J. (2020). SST-EmotionNet: Spatial-Spectral-Temporal based
       Attention 3D Dense Network for EEG Emotion Recognition. Proceedings of
       the 28th ACM International Conference on Multimedia (ACM MM 2020),
       2909-2917. https://doi.org/10.1145/3394171.3413724
    .. [torcheegsst] Zhang, Z., et al. TorchEEG ``SSTEmotionNet``
       implementation (``torcheeg/models/cnn/sst_emotion_net.py``, MIT License).
       https://github.com/torcheeg/torcheeg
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
        grid_size: tuple[PositiveInt, PositiveInt] = (16, 16),
        freq_bands: tuple[tuple[PositiveFloat, PositiveFloat], ...] = (
            (1.0, 4.0),
            (4.0, 8.0),
            (8.0, 14.0),
            (14.0, 31.0),
            (31.0, 50.0),
        ),
        n_temporal_frames: PositiveInt = 25,
        filter_kernel_size: PositiveInt = 65,
        default_sfreq: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 128.0,
        idw_power: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 2.0,
        idw_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-3,
        spectral_depth: PositiveInt = 16,
        temporal_depth: PositiveInt = 22,
        spectral_growth_rate: PositiveInt = 12,
        temporal_growth_rate: PositiveInt = 24,
        n_dense_blocks: PositiveInt = 3,
        spectral_reduction: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.5,
        temporal_reduction: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.0,
        bottleneck: bool = True,
        hidden_dim: PositiveInt = 50,
        dense_drop_prob: Probability = 0.0,
        drop_prob: Probability = 0.0,
        batch_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1.1e-5,
        stat_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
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
        if len(grid_size) != 2 or grid_size[0] < 16 or grid_size[1] < 16:
            raise ValueError(
                f"grid_size (height, width) must both be >= 16, got {grid_size!r}."
            )
        if len(freq_bands) == 0:
            raise ValueError(
                "freq_bands must contain at least one (f_low, f_high) band."
            )
        for b_idx, band in enumerate(freq_bands):
            if len(band) != 2 or band[0] >= band[1]:
                raise ValueError(
                    f"freq_bands[{b_idx}] must satisfy f_low < f_high, got {band!r}."
                )
        if filter_kernel_size % 2 == 0:
            raise ValueError(
                f"filter_kernel_size must be odd, got {filter_kernel_size}."
            )

        self.grid_size = (int(grid_size[0]), int(grid_size[1]))
        self.freq_bands = tuple((float(lo), float(hi)) for lo, hi in freq_bands)
        self.n_spectral_bands = len(self.freq_bands)
        self.n_temporal_frames = n_temporal_frames
        self.filter_kernel_size = filter_kernel_size
        self.default_sfreq = default_sfreq
        self.idw_power = idw_power
        self.idw_eps = idw_eps
        self.spectral_depth = spectral_depth
        self.temporal_depth = temporal_depth
        self.spectral_growth_rate = spectral_growth_rate
        self.temporal_growth_rate = temporal_growth_rate
        self.n_dense_blocks = n_dense_blocks
        self.spectral_reduction = spectral_reduction
        self.temporal_reduction = temporal_reduction
        self.bottleneck = bottleneck
        self.hidden_dim = hidden_dim
        self.dense_drop_prob = dense_drop_prob
        self.drop_prob = drop_prob
        self.batch_norm_eps = batch_norm_eps
        self.stat_eps = stat_eps
        self.activation = activation

        self._min_n_times = 2

        raw_sfreq = self._signal_param("sfreq")
        eff_sfreq = float(raw_sfreq) if raw_sfreq is not None else default_sfreq

        band_kernels = _build_quadrature_band_filters(
            freq_bands=self.freq_bands,
            sfreq=eff_sfreq,
            kernel_size=filter_kernel_size,
        )
        self.register_buffer("band_filters", band_kernels, persistent=False)

        spatial_matrix = _build_idw_grid_projection(
            n_chans=self.n_chans,
            chs_info=self._signal_param("chs_info"),
            grid_size=self.grid_size,
            power=idw_power,
            eps=idw_eps,
        )
        self.register_buffer("spatial_proj", spatial_matrix, persistent=False)

        # Parallel 3-D Attention DenseNet streams (closed-form feature widths)
        self.spatial_spectral = _GatedDenseStream3D(
            grid_size=self.grid_size,
            in_depth=self.n_spectral_bands,
            depth=spectral_depth,
            n_dense_blocks=n_dense_blocks,
            growth_rate=spectral_growth_rate,
            bottleneck=bottleneck,
            reduction=spectral_reduction,
            drop_prob=dense_drop_prob,
            subsample_initial_block=False,
            batch_norm_eps=batch_norm_eps,
            activation=activation,
        )
        self.spatial_temporal = _GatedDenseStream3D(
            grid_size=self.grid_size,
            in_depth=n_temporal_frames,
            depth=temporal_depth,
            n_dense_blocks=n_dense_blocks,
            growth_rate=temporal_growth_rate,
            bottleneck=bottleneck,
            reduction=temporal_reduction,
            drop_prob=dense_drop_prob,
            subsample_initial_block=True,
            batch_norm_eps=batch_norm_eps,
            activation=activation,
        )

        combined_dim = (
            self.spatial_spectral.out_features + self.spatial_temporal.out_features
        )
        self.fusion_proj = nn.Linear(combined_dim, hidden_dim)
        self.task_drop = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(hidden_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset all trainable submodule parameters."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()

    def _raw_to_grid(self, x: torch.Tensor) -> torch.Tensor:
        """Project raw ``(B, C, T)`` EEG into ``(B, F_s + F_t, H, W)`` 3-D grid maps."""
        batch_size, n_chans, n_times = x.shape
        grid_h, grid_w = self.grid_size

        # 1. Quadrature bandpass filtering for F_s canonical bands: (B * C, 2 * F_s, T)
        filters = self.band_filters.to(dtype=x.dtype, device=x.device)
        pad = self.filter_kernel_size // 2
        band_resp = F.conv1d(
            x.reshape(batch_size * n_chans, 1, n_times),
            filters,
            padding=pad,
        )
        # Sum cosine/sine quadrature energy and average over time: (B, C, F_s)
        band_power = (
            band_resp.reshape(batch_size, n_chans, self.n_spectral_bands, 2, -1)
            .square()
            .sum(dim=3)
            .mean(dim=-1)
        )
        # Gaussian differential entropy proxy + channel-wise z-score: (B, C, F_s)
        spec_de = 0.5 * torch.log(band_power + self.stat_eps)
        spec_mean = spec_de.mean(dim=1, keepdim=True)
        spec_std = torch.sqrt(
            (spec_de - spec_mean).square().mean(dim=1, keepdim=True) + self.stat_eps
        )
        spec_norm = (spec_de - spec_mean) / spec_std

        # 2. Temporal resampling to F_t frames + per-window min-max scaling: (B, C, F_t)
        temp_frames = F.interpolate(
            x,
            size=self.n_temporal_frames,
            mode="linear",
            align_corners=False,
        )
        t_min = temp_frames.amin(dim=1, keepdim=True)
        t_max = temp_frames.amax(dim=1, keepdim=True)
        temp_norm = (temp_frames - t_min) / (t_max - t_min + self.stat_eps)

        # Concatenate spectral and temporal channel features: (B, C, F_s + F_t)
        ch_feats = torch.cat((spec_norm, temp_norm), dim=-1)
        # Interpolate C electrodes onto (H * W) scalp grid: (B, F_s + F_t, H, W)
        proj = self.spatial_proj.to(dtype=x.dtype, device=x.device)
        grid_flat = torch.matmul(proj, ch_feats)
        return grid_flat.permute(0, 2, 1).reshape(
            batch_size,
            self.n_spectral_bands + self.n_temporal_frames,
            grid_h,
            grid_w,
        )

    def forward_grid(
        self, grid_x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Run both 3-D Attention DenseNet streams on a ``(B, F_s + F_t, H, W)`` grid."""
        expected_c = self.n_spectral_bands + self.n_temporal_frames
        if grid_x.ndim != 4:
            raise ValueError(
                "grid_x must have 4-D shape (batch, F_spec + F_temp, H, W), "
                f"got {grid_x.shape}."
            )
        if (
            grid_x.size(1) != expected_c
            or grid_x.size(2) != self.grid_size[0]
            or grid_x.size(3) != self.grid_size[1]
        ):
            raise ValueError(
                f"Expected grid_x shape (batch, {expected_c}, {self.grid_size[0]}, "
                f"{self.grid_size[1]}), got {grid_x.shape}."
            )

        # Split spectral and temporal maps and permute to (B, H, W, F): TorchEEG layout
        spec_vol = grid_x[:, : self.n_spectral_bands].permute(0, 2, 3, 1)
        temp_vol = grid_x[:, self.n_spectral_bands :].permute(0, 2, 3, 1)

        # Encode spatial-spectral and spatial-temporal 3-D streams: (B, C_spec), (B, C_temp)
        spec_feat = self.spatial_spectral(spec_vol)
        temp_feat = self.spatial_temporal(temp_vol)

        # Fuse streams into hidden task embedding: (B, hidden_dim)
        fused = self.task_drop(
            self.fusion_proj(torch.cat((spec_feat, temp_feat), dim=1))
        )
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": fused,
                "embedding": fused,
                "spectral_features": spec_feat,
                "temporal_features": temp_feat,
                "cls_token": None,
            }
            return out
        # Project to output logits: (B, n_outputs)
        return self.final_layer(fused)

    def _forward_impl(
        self, x: torch.Tensor, return_features: bool
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Convert raw ``(B, C, T)`` EEG to 3-D grid volumes and run ``forward_grid``."""
        if x.size(-1) < 2:
            raise ValueError(f"SSTEmotionNet requires n_times >= 2, got {x.size(-1)}.")
        grid_x = self._raw_to_grid(x)
        return self.forward_grid(grid_x, return_features=return_features)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Classify raw EEG ``x`` or return fused spatial-spectral-temporal features.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": fused, "embedding": fused,
            "spectral_features": f_spec, "temporal_features": f_temp,
            "cls_token": None}``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Class logits ``(batch, n_outputs)``, or the feature dictionary when
            ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                "SSTEmotionNet expects a 3-D input (batch, n_chans, n_times), "
                f"got {x.shape}."
            )
        check_n_chans(x, self.n_chans, "SSTEmotionNet")
        return self._forward_impl(x, return_features)


class _SpatialTemporalGate3D(nn.Module):
    """3-D spatial and spectral/temporal multiplicative sigmoid gate (``Attention``).

    Steps:
        1. Average ``x`` over feature channels -> ``(B, 1, H, W, D)``.
        2. Pool over depth ``D``, apply ``spatial_dense`` + ``sigmoid``, and
           multiply ``x`` -> ``(B, C_f, H, W, D)``.
        3. Pool the channel-mean map over ``(H, W)``, apply ``temporal_dense`` +
           ``sigmoid``, and multiply again -> ``(B, C_f, H, W, D)``.

    Input shape: ``(batch, n_filters, height, width, depth)``.
    Output shape: ``(batch, n_filters, height, width, depth)``.
    """

    def __init__(self, grid_size: tuple[int, int], in_depth: int) -> None:
        super().__init__()
        n_spatial = grid_size[0] * grid_size[1]
        self.spatial_dense = nn.Linear(n_spatial, n_spatial)
        self.temporal_dense = nn.Linear(in_depth, in_depth)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        # Channel-averaged 3-D map shared by spatial and depth gates: (B, 1, H, W, D)
        mean_map = x.mean(dim=1, keepdim=True)
        batch_size, _, height, width, depth = mean_map.shape
        n_spatial = height * width

        # Spatial attention mask across (H, W) via depth mean (avoids avg_pool3d bf16 gap)
        spatial = mean_map.mean(dim=-1).reshape(batch_size, n_spatial)
        spatial = torch.sigmoid(self.spatial_dense(spatial)).reshape(
            batch_size, 1, height, width, 1
        )
        out = out * spatial

        # Spectral/temporal attention mask across D via spatial mean: (B, 1, 1, 1, D)
        temporal = mean_map.mean(dim=(2, 3)).reshape(batch_size, depth)
        temporal = torch.sigmoid(self.temporal_dense(temporal)).reshape(
            batch_size, 1, 1, 1, depth
        )
        return out * temporal


class _SeparableLayer3D(nn.Module):
    """Factorized spatial (3x3x1) and depth (1x1x3) 3-D dense layer (``ConvBlock``).

    Steps:
        1. ``BatchNorm3d -> activation`` (+ optional ``1x1x1`` bottleneck to
           ``4 * growth_rate`` with ``BatchNorm3d -> activation``).
        2. ``Conv3d((3, 3, 1), padding=(1, 1, 0)) -> Conv3d((1, 1, 1)) ->
           Conv3d((1, 1, 3), padding=(0, 0, 1))`` (+ optional ``Dropout``).

    Input shape: ``(batch, in_channels, height, width, depth)``.
    Output shape: ``(batch, growth_rate, height, width, depth)``.
    """

    def __init__(
        self,
        in_channels: int,
        growth_rate: int,
        bottleneck: bool,
        drop_prob: float,
        batch_norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.BatchNorm3d(in_channels, eps=batch_norm_eps),
            activation(),
        ]
        mid_channels = in_channels
        if bottleneck:
            mid_channels = growth_rate * 4
            layers.extend(
                [
                    nn.Conv3d(
                        in_channels,
                        mid_channels,
                        kernel_size=(1, 1, 1),
                        padding=0,
                        bias=False,
                    ),
                    nn.BatchNorm3d(mid_channels, eps=batch_norm_eps),
                    activation(),
                ]
            )
        layers.extend(
            [
                nn.Conv3d(
                    mid_channels,
                    growth_rate,
                    kernel_size=(3, 3, 1),
                    padding=(1, 1, 0),
                    bias=False,
                ),
                nn.Conv3d(
                    growth_rate,
                    growth_rate,
                    kernel_size=(1, 1, 1),
                    padding=0,
                    bias=False,
                ),
                nn.Conv3d(
                    growth_rate,
                    growth_rate,
                    kernel_size=(1, 1, 3),
                    padding=(0, 0, 1),
                    bias=False,
                ),
            ]
        )
        if drop_prob > 0.0:
            layers.append(nn.Dropout(drop_prob))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Factorized 3-D spatial + depth convolution chain: (B, growth_rate, H, W, D)
        for layer in self.layers:
            x = layer(x)
        return x


class _DenseStage3D(nn.Module):
    """3-D dense concatenation stage of ``n_layers`` ``_SeparableLayer3D`` units.

    Steps:
        1. Iteratively compute ``cb = layer(x)`` and concatenate ``[x, cb]``
           along ``dim=1`` -> ``(B, in_channels + n_layers * growth_rate, H, W, D)``.

    Input shape: ``(batch, in_channels, height, width, depth)``.
    Output shape: ``(batch, in_channels + n_layers * growth_rate, height, width, depth)``.
    """

    def __init__(
        self,
        n_layers: int,
        in_channels: int,
        growth_rate: int,
        bottleneck: bool,
        drop_prob: float,
        batch_norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        units: list[nn.Module] = []
        ch = in_channels
        for _ in range(n_layers):
            units.append(
                _SeparableLayer3D(
                    in_channels=ch,
                    growth_rate=growth_rate,
                    bottleneck=bottleneck,
                    drop_prob=drop_prob,
                    batch_norm_eps=batch_norm_eps,
                    activation=activation,
                )
            )
            ch += growth_rate
        self.layers = nn.ModuleList(units)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Concatenate each 3-D dense unit's features along the channel dimension
        for layer in self.layers:
            x = torch.cat((x, layer(x)), dim=1)
        return x


class _TransitionStage3D(nn.Module):
    """3-D DenseNet transition: ``BatchNorm3d -> activation -> 1x1x1 Conv3d -> 2x2x2 mean pool``.

    Steps:
        1. Compress channels from ``in_channels`` to ``out_channels``.
        2. Halve ``(H, W, D)`` via non-overlapping ``2 x 2 x 2`` block mean.

    Input shape: ``(batch, in_channels, height, width, depth)``.
    Output shape: ``(batch, out_channels, height // 2, width // 2, depth // 2)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        batch_norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.BatchNorm3d(in_channels, eps=batch_norm_eps),
                activation(),
                nn.Conv3d(
                    in_channels,
                    out_channels,
                    kernel_size=(1, 1, 1),
                    padding=0,
                    bias=False,
                ),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel compression followed by device/dtype-portable 2x2x2 block mean
        for layer in self.layers:
            x = layer(x)
        b_sz, ch, h_in, w_in, d_in = x.shape
        h2, w2, d2 = h_in // 2, w_in // 2, d_in // 2
        cropped = x[:, :, : 2 * h2, : 2 * w2, : 2 * d2]
        return cropped.reshape(b_sz, ch, h2, 2, w2, 2, d2, 2).mean(dim=(3, 5, 7))


class _GatedDenseStream3D(nn.Module):
    """Attention-guided 3-D DenseNet stream with closed-form geometry (``DenseNet3D``).

    Steps:
        1. Add singleton channel axis ``(B, 1, H, W, D)`` and apply ``stem``.
        2. Run ``n_dense_blocks`` attention + dense (+ transition) stages.
        3. Apply ``BatchNorm3d -> activation -> global AvgPool3d`` and flatten -> ``(B, C_out)``.

    Input shape: ``(batch, height, width, in_depth)``.
    Output shape: ``(batch, out_features)``.
    """

    def __init__(
        self,
        grid_size: tuple[int, int],
        in_depth: int,
        depth: int,
        n_dense_blocks: int,
        growth_rate: int,
        bottleneck: bool,
        reduction: float,
        drop_prob: float,
        subsample_initial_block: bool,
        batch_norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        if (depth - 4) % 3 != 0:
            raise ValueError(f"depth ({depth}) must satisfy (depth - 4) % 3 == 0.")
        count = (depth - 4) // 3
        if bottleneck:
            count = count // 2
        if count < 1:
            raise ValueError(
                f"depth ({depth}) is too small to form >= 1 layer per dense block "
                f"(bottleneck={bottleneck})."
            )

        n_filters = 2 * growth_rate
        compression = 1.0 - reduction

        # Closed-form post-stem 3-D dimensions (rule C3: no dummy forward)
        if subsample_initial_block:
            self.stem = nn.Sequential(
                nn.Conv3d(
                    1,
                    n_filters,
                    kernel_size=(5, 5, 3),
                    stride=(2, 2, 1),
                    padding=(2, 2, 1),
                    bias=False,
                ),
                nn.BatchNorm3d(n_filters, eps=batch_norm_eps),
                activation(),
                nn.MaxPool3d(
                    kernel_size=(2, 2, 2),
                    stride=(2, 2, 2),
                    padding=(0, 0, 1),
                ),
            )
            cur_h = ((grid_size[0] - 1) // 2 + 1) // 2
            cur_w = ((grid_size[1] - 1) // 2 + 1) // 2
            cur_d = in_depth // 2 + 1
        else:
            self.stem = nn.Sequential(
                nn.Conv3d(
                    1,
                    n_filters,
                    kernel_size=(3, 3, 1),
                    stride=(1, 1, 1),
                    padding=(1, 1, 0),
                    bias=False,
                )
            )
            cur_h, cur_w, cur_d = grid_size[0], grid_size[1], in_depth

        stages: list[nn.Module] = []
        for _ in range(n_dense_blocks - 1):
            if cur_h < 2 or cur_w < 2 or cur_d < 2:
                raise ValueError(
                    f"3-D volume ({cur_h}, {cur_w}, {cur_d}) is too small for "
                    f"{n_dense_blocks} dense blocks with 2x2x2 pooling transitions."
                )
            stages.append(_SpatialTemporalGate3D((cur_h, cur_w), cur_d))
            stages.append(
                _DenseStage3D(
                    n_layers=count,
                    in_channels=n_filters,
                    growth_rate=growth_rate,
                    bottleneck=bottleneck,
                    drop_prob=drop_prob,
                    batch_norm_eps=batch_norm_eps,
                    activation=activation,
                )
            )
            n_filters = n_filters + growth_rate * count
            compressed = int(n_filters * compression)
            stages.append(
                _TransitionStage3D(
                    in_channels=n_filters,
                    out_channels=compressed,
                    batch_norm_eps=batch_norm_eps,
                    activation=activation,
                )
            )
            n_filters = compressed
            cur_h //= 2
            cur_w //= 2
            cur_d //= 2

        if cur_h < 1 or cur_w < 1 or cur_d < 1:
            raise ValueError(
                f"Final 3-D volume ({cur_h}, {cur_w}, {cur_d}) must be positive."
            )
        stages.append(_SpatialTemporalGate3D((cur_h, cur_w), cur_d))
        stages.append(
            _DenseStage3D(
                n_layers=count,
                in_channels=n_filters,
                growth_rate=growth_rate,
                bottleneck=bottleneck,
                drop_prob=drop_prob,
                batch_norm_eps=batch_norm_eps,
                activation=activation,
            )
        )
        n_filters = n_filters + growth_rate * count
        self.stages = nn.ModuleList(stages)

        self.tail = nn.Sequential(
            nn.BatchNorm3d(n_filters, eps=batch_norm_eps),
            activation(),
        )
        self.out_features = n_filters

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stem 3-D convolution (+ optional subsampling): (B, C_0, H', W', D')
        x = self.stem(x.unsqueeze(1))
        # Alternating 3-D spatial-depth gates, dense blocks, and transitions
        for stage in self.stages:
            x = stage(x)
        # Global 3-D average pooling over (H, W, D): (B, out_features)
        return self.tail(x).mean(dim=(2, 3, 4))


def _build_quadrature_band_filters(
    freq_bands: tuple[tuple[float, float], ...],
    sfreq: float,
    kernel_size: int,
) -> torch.Tensor:
    """Create ``(2 * n_bands, 1, kernel_size)`` Hann-windowed cosine/sine bandpass kernels."""
    nyquist = max(0.5 * sfreq, 1.0)
    t = (
        torch.arange(kernel_size, dtype=torch.float64) - (kernel_size - 1) / 2.0
    ) / max(sfreq, 1.0)
    window = torch.hann_window(kernel_size, periodic=False, dtype=torch.float64)
    kernels: list[torch.Tensor] = []
    for f_low, f_high in freq_bands:
        # Clamp band edges smoothly below Nyquist so low-sfreq fixtures stay valid
        lo = min(f_low, 0.90 * nyquist)
        hi = min(max(f_high, lo + 0.05 * nyquist), 0.98 * nyquist)
        center = 0.5 * (lo + hi)
        half_bw = max(0.5 * (hi - lo), 0.25)
        # Baseband sinc envelope modulated by quadrature carrier (cos, sin)
        envelope = window * torch.sinc(2.0 * half_bw * t)
        cos_k = envelope * torch.cos(2.0 * math.pi * center * t)
        sin_k = envelope * torch.sin(2.0 * math.pi * center * t)
        norm = torch.sqrt(cos_k.square().sum() + sin_k.square().sum()).clamp_min(1e-8)
        kernels.append(cos_k / norm)
        kernels.append(sin_k / norm)
    return torch.stack(kernels, dim=0).unsqueeze(1).to(dtype=torch.float32)


@lru_cache(maxsize=1)
def _standard_1005_positions() -> dict[str, np.ndarray]:
    """Case-insensitive ``standard_1005`` channel-name -> head-frame 3-D coordinates."""
    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    montage.apply_trans(mne.channels.compute_native_head_t(montage))
    return {
        name.lower(): np.asarray(pos, dtype=np.float64)
        for name, pos in montage.get_positions()["ch_pos"].items()
    }


def _build_idw_grid_projection(
    n_chans: int,
    chs_info: list[dict] | None,
    grid_size: tuple[int, int],
    power: float,
    eps: float,
) -> torch.Tensor:
    """Build row-normalized ``(H * W, n_chans)`` inverse-distance scalp grid weights."""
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
            xy = pos3[:, :2]

    if xy is None:
        # Deterministic sunflower disk layout in [-1, 1]^2 when coordinates are absent
        if n_chans == 1:
            xy = np.zeros((1, 2), dtype=np.float64)
        else:
            idx = np.arange(n_chans, dtype=np.float64) + 0.5
            r = np.sqrt(idx / n_chans)
            theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
            xy = np.stack((r * np.cos(theta), r * np.sin(theta)), axis=-1)
    else:
        # Normalize (x, y) coordinates into [-1, 1]^2 preserving aspect when non-degenerate
        span = np.ptp(xy, axis=0)
        center = 0.5 * (xy.max(axis=0) + xy.min(axis=0))
        scale = max(float(span.max()) * 0.5, 1e-6)
        xy = (xy - center) / scale

    gy = np.linspace(1.0, -1.0, grid_size[0], dtype=np.float64)
    gx = np.linspace(-1.0, 1.0, grid_size[1], dtype=np.float64)
    mesh_x, mesh_y = np.meshgrid(gx, gy)
    grid_pts = np.stack((mesh_x.ravel(), mesh_y.ravel()), axis=-1)  # (H * W, 2)

    dists = np.linalg.norm(grid_pts[:, None, :] - xy[None, :, :], axis=-1)
    weights = 1.0 / np.power(dists + eps, power)
    weights /= weights.sum(axis=-1, keepdims=True)
    return torch.tensor(weights, dtype=torch.float32)
