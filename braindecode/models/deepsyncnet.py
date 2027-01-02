# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""DeepSyncNet synchronized 3-D multimodal EEG-fNIRS fusion network."""

from __future__ import annotations

from typing import Annotated

import torch
import torch.nn.functional as F
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    check_bounds,
    check_divisible,
    check_n_chans,
)


class DeepSyncNet(EEGModuleMixin, nn.Module):
    r"""DeepSyncNet from Li (2025) [li2025deepsyncnet]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    :Application: Motor Imagery, Mental Arithmetic
    :Modality: EEG, fNIRS
    :Task: Prediction
    :Sampling rate: 10, 120 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``DeepSyncNet(n_chans=66, n_outputs=2, n_times=360, sfreq=120.0)``

    .. figure:: ../_static/model/deepsyncnet_arch.png
       :align: center
       :alt: DeepSyncNet Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of **DeepSyncNet** (*Deep Synchronized
    Fusion Network*), the 3-D convolutional early-and-deep EEG + fNIRS fusion
    architecture introduced by Li (*Biomedical Signal Processing and Control*,
    2025) [li2025deepsyncnet]_.

    .. rubric:: Architecture Overview

    ``DeepSyncNet`` maps synchronized EEG and fNIRS streams onto a shared
    ``grid_size x grid_size`` scalp grid (or consumes pre-gridded 4-D/5-D
    topographic volumes via :meth:`forward_modalities`), extracts multi-scale
    spatiotemporal features with four-branch 3-D Receptive Field Blocks
    (``RFB``), performs early cross-rate Attentional / Gated Fusion
    (``GatedFusion``) across the ``fnirs_stride : 1`` sampling-rate ratio,
    progressively injects hemodynamic context into both the fused and EEG
    trunks via two stages of Feature Aggregation Modules (``FAM``) interleaved
    with 3-D ``CBR`` blocks, refines the fused and EEG volumes with
    Spatiotemporal Attention (``STA``), pools each branch to a fixed temporal
    grid, and fuses the learned ``alpha``-weighted fused and ``(1 - alpha)``-
    weighted EEG representations through ``final_layer``::

        (batch, n_chans, n_times)
          ├──> EEG (n_eeg, D_e)   ──> eeg_grid_proj   ──> (B, 1, D_e, H, W) ──> rfb_eeg   (B, C/2, D_e, H, W)
          └──> fNIRS (n_fnirs, D_f) -> fnirs_grid_proj -> (B, 1, D_f, H, W) ──> rfb_fnirs (B, C/2, D_f, H, W)
          -> gated_fusion(x_fnirs, x_eeg) -> fused (B, C/2, D_f, H, W)
          -> cbr_fnirs_1, cbr_eeg_1; cat([fused, x_fnirs], dim=1) -> (B, C, D_f, H, W); cbr_fnirs_2
          -> Stage 1: fam_fused_1(x_fnirs, fused) & fam_eeg_1(x_fnirs, x_eeg)
                      -> cbr_fused_1, cbr_eeg_2, cbr_fnirs_3 (C -> 2C), cbr_fnirs_4 (2C -> C)
          -> Stage 2: fam_fused_2(x_fnirs, fused) & fam_eeg_2(x_fnirs, x_eeg)
                      -> cbr_fused_2, cbr_eeg_3
          -> STA refinement: sta_fused(fused), sta_eeg(x_eeg)
          -> Branch readout: fc_pool_fused -> fc_fused -> h_fused (B, d_fused)
                             fc_pool_eeg   -> fc_eeg   -> h_eeg   (B, d_eeg)
          -> cat([alpha * h_fused, (1 - alpha) * h_eeg]) -> final_layer -> (batch, n_outputs)

    .. rubric:: Macro Components

    - ``DeepSyncNet.eeg_grid_proj`` and ``DeepSyncNet.fnirs_grid_proj``
      **(Channel-to-Topography Linear Projectors)**

      - *Operations:* Per-time-step :class:`torch.nn.Linear` projections from
        ``n_eeg_chans`` and ``n_fnirs_chans`` onto ``grid_size * grid_size``
        spatial grid sites, reshaped to 5-D volumes ``(B, 1, D, H, W)``.
      - *Role:* Bridges Braindecode's standard 3-D ``(batch, n_chans, n_times)``
        layout to DeepSyncNet's 5-D ``16 x 16`` topographic input volumes;
        bypassed automatically when 4-D or 5-D pre-gridded volumes are passed
        to :meth:`forward_modalities`.

    - ``DeepSyncNet.rfb_fnirs`` and ``DeepSyncNet.rfb_eeg``
      **(3-D Multi-Branch Receptive Field Blocks — RFB)**

      - *Operations:* One ``1x1x1 -> 3x3x3`` base branch plus ``len(rfb_dilations)``
        asymmetric dilated branches (``1x1x1 -> (1, d, d) -> (d, 1, 1) ->
        3x3x3`` with dilation ``(d, d, 1)`` for ``d in (3, 5, 7)``),
        concatenated along the temporal depth axis, compressed by a strided
        ``(1 + len(rfb_dilations), 1, 1)`` 3-D convolution, and summed with a
        ``1x1x1`` residual shortcut before activation.
      - *Role:* Captures multi-scale spatiotemporal context across fast EEG and
        slow hemodynamic fNIRS trajectories while preserving temporal length.

    - ``DeepSyncNet.gated_fusion``
      **(Cross-Rate Attentional / Gated Fusion — AF)**

      - *Operations:* Concatenates ``x_fnirs`` (depth ``D_f``) and ``x_eeg``
        (depth ``r * D_f``, ``r = fnirs_stride``) along depth, scores two
        sigmoid gates via ``(k, 1, 1)`` convolutions and ``(r + 1, 1, 1)``
        max-pooling, downsamples ``x_eeg`` by a strided ``(r, 1, 1)``
        convolution, applies residual gating ``g * x + x`` to both modalities,
        and merges them with a strided ``(2, 1, 1)`` 3-D convolution.
      - *Role:* Synchronizes high-rate EEG (120 Hz) and low-rate fNIRS (10 Hz)
        features early in the network without discarding modality specificity.

    - ``DeepSyncNet.fam_fused_1``, ``DeepSyncNet.fam_fused_2``,
      ``DeepSyncNet.fam_eeg_1``, ``DeepSyncNet.fam_eeg_2``, and
      ``DeepSyncNet.cbr_*``
      **(Feature Aggregation Modules — FAM — and 3-D CBR Stages)**

      - *Operations:* Each ``FAM`` pools the fNIRS guide volume over time
        (``amax(dim=2)``), passes it through a two-layer bottleneck MLP
        (``embed_dim -> embed_dim // fam_reduction -> embed_dim``) with
        ``activation``, modulates ``x_fnirs`` element-wise, concatenates the
        modulated guide with the target volume along temporal depth, and mixes
        channels via a ``1x1x1`` CBR block. Interleaved ``cbr_*`` stages apply
        ``Conv3d(k, k, k) + BatchNorm3d + activation``.
      - *Role:* Progressively aligns and injects slow hemodynamic cues into
        both the fused stream (``D_f -> 2 D_f -> 3 D_f``) and the EEG stream
        (``D_e -> D_e + D_f -> D_e + 2 D_f``).

    - ``DeepSyncNet.sta_fused`` and ``DeepSyncNet.sta_eeg``
      **(Spatiotemporal Attention — STA)**

      - *Operations:* Computes spatial-average temporal weights through a
        linear layer followed by two sigmoid activations (matching the
        reference ``STA`` module), multiplies them with the sum of parallel
        multi-scale 3-D convolutions (kernels ``sta_kernel_sizes=(1, 3, 5)``),
        and adds the residual input.
      - *Role:* Emphasizes task-relevant time intervals and multi-scale
        spatiotemporal patterns prior to branch readout.

    - ``DeepSyncNet.fc_pool_fused``, ``DeepSyncNet.fc_pool_eeg``,
      ``DeepSyncNet.fc_fused``, ``DeepSyncNet.fc_eeg``,
      ``DeepSyncNet.alpha``, and ``DeepSyncNet.final_layer``
      **(Adaptive Dual-Branch Readout)**

      - *Operations:* A strided ``Conv3d`` (spatial stride
        ``head_spatial_stride``) and ONNX-safe adaptive temporal average
        pooling map the fused and EEG volumes to fixed lengths
        ``fused_pool_depth`` and ``eeg_pool_depth``, followed by dropout and
        three-layer MLPs with :class:`torch.nn.BatchNorm1d`. Learnable scalar
        ``alpha`` weights ``[alpha * h_fused, (1 - alpha) * h_eeg]`` before a
        single :class:`torch.nn.Linear` ``final_layer``.
      - *Role:* Mathematically equivalent to the reference's
        ``alpha * y_fused + (1 - alpha) * y_eeg`` logit blend while exposing a
        single ``final_layer`` compatible with :meth:`reset_head`.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Dual-rate EEG (``D_e = 360`` at 120 Hz) and fNIRS
      (``D_f = 30`` at 10 Hz) windows are synchronized through ``fnirs_stride``
      temporal decimation, strided ``(fnirs_stride, 1, 1)`` fusion
      convolutions, and depth-axis concatenation in ``FAM``.
    - **Spatial:** Operates over 2-D ``grid_size x grid_size`` scalp
      topographies (``16 x 16`` in the paper) using asymmetric 3-D convolutions
      and spatial attention pooling across all blocks.
    - **Spectral:** Implicitly modeled across fast electrophysiological and
      slow hemodynamic time scales by the multi-dilation ``RFB`` branches and
      multi-kernel ``STA`` convolutions.

    .. rubric:: Additional Mechanisms

    - **Single-tensor and dual-tensor entry points:** :meth:`forward` accepts
      Braindecode's ``(batch, n_chans, n_times)`` input, splitting EEG and
      fNIRS channels via ``n_fnirs_chans``, ``chs_info`` labels, or a 30:36
      ratio fallback (mirroring channel 0 when ``n_chans == 1``).
      :meth:`forward_modalities` accepts either dual-rate 3-D sensor tensors
      or pre-gridded 4-D/5-D ``(eeg, fnirs)`` topographic volumes directly and
      matches the reference ``MultiModalModel`` in float64 to machine precision.
    - **ONNX-safe pooling and active-path cleanup:** Replaces PyTorch's
      ``AdaptiveAvgPool3d`` (not lowered by ONNX for non-divisible temporal
      sizes) with an exact matrix-product temporal average pool matching
      ``AdaptiveAvgPool3d`` to ``~1e-16`` in float64 forward and backward. The
      reference's unused auxiliary ``y_fnirs`` head (discarded by
      ``Multimodal_train.py``) is omitted so every parameter participates in
      training and receives gradients.

    Parameters
    ----------
    n_fnirs_chans : int or None, default=None
        Number of trailing fNIRS channels in ``(batch, n_chans, n_times)`` when
        ``chs_info`` does not label fNIRS/HbO/HbR channels. When ``None`` and
        ``chs_info`` has no fNIRS labels, defaults to
        ``max(1, (n_chans * 36) // 66)`` for ``n_chans >= 2`` (yielding 30 EEG
        and 36 fNIRS channels on a 66-channel montage) or mirrors channel 0 for
        ``n_chans == 1``.
    fnirs_stride : int, default=12
        Temporal rate ratio ``D_eeg / D_fnirs`` (``120 Hz / 10 Hz = 12`` in
        [li2025deepsyncnet]_). Used to average-pool fNIRS along time in
        :meth:`forward` and configure ``GatedFusion``.
    grid_size : int, default=16
        Height and width of the square 2-D topographic grid (``16 x 16`` in
        [li2025deepsyncnet]_). Must be at least ``head_conv_kernel_size``.
    embed_dim : int, default=128
        Main 3-D trunk channel width (``128`` in ``MultiModalModel``). Must be
        even: initial ``RFB``, ``GatedFusion``, and head-pool layers use
        ``embed_dim // 2`` channels and ``cbr_fnirs_3`` expands to
        ``2 * embed_dim``.
    rfb_dilations : tuple of int, default=(3, 5, 7)
        Odd kernel sizes and ``(d, d, 1)`` dilation rates of the dilated
        branches inside ``RFB`` (branches 2–4 alongside the ``3x3x3`` base
        branch).
    cbr_kernel_size : int, default=3
        Odd cubic kernel size of the 3-D ``CBR`` convolutional blocks.
    gated_fusion_kernel_size : int, default=3
        Odd temporal kernel size of the gate convolutions inside
        ``GatedFusion``.
    fam_reduction : int, default=4
        Channel reduction divisor of the ``FAM`` bottleneck MLP
        (``embed_dim // 4 = 32`` when ``embed_dim=128``).
    sta_kernel_sizes : tuple of int, default=(1, 3, 5)
        Odd cubic kernel sizes of the parallel multi-scale 3-D convolutions in
        ``STA``.
    head_conv_kernel_size : int, default=3
        Odd cubic kernel size of the pre-pooling ``Conv3d`` in
        ``fc_pool_eeg`` and ``fc_pool_fused``.
    head_spatial_stride : int, default=2
        Spatial stride ``(1, s, s)`` of the pre-pooling ``Conv3d`` in
        ``fc_pool_eeg`` and ``fc_pool_fused``.
    eeg_pool_depth : int, default=480
        Target temporal depth of ``fc_pool_eeg``'s adaptive pooling
        (``480`` in ``MultiModalModel``).
    fused_pool_depth : int, default=180
        Target temporal depth of ``fc_pool_fused``'s adaptive pooling
        (``180`` in ``MultiModalModel``).
    eeg_head_dims : tuple of (int, int, int), default=(3840, 480, 60)
        Three hidden linear widths of ``fc_eeg`` before ``final_layer``.
    fused_head_dims : tuple of (int, int, int), default=(1440, 180, 45)
        Three hidden linear widths of ``fc_fused`` before ``final_layer``.
    alpha_init : float, default=0.5
        Initial value of the learnable scalar fusion weight ``alpha``
        (``0.5`` in ``MultiModalModel``).
    drop_prob : float, default=0.5
        Dropout probability applied before ``fc_eeg`` and ``fc_fused``.
    norm_eps : float, default=1e-5
        Numerical epsilon for :class:`torch.nn.BatchNorm3d` and
        :class:`torch.nn.BatchNorm1d`.
    activation : type[nn.Module], default=nn.ReLU
        Activation class used across all convolutional, FAM, and MLP blocks.

    References
    ----------
    .. [li2025deepsyncnet] Li, H. (2025). DeepSyncNet: Deep synchronized
       fusion network for EEG-fNIRS multimodal brain-computer interfaces.
       Biomedical Signal Processing and Control, 113, 109100.
       https://doi.org/10.1016/j.bspc.2025.109100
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
        n_fnirs_chans: PositiveInt | None = None,
        fnirs_stride: PositiveInt = 12,
        grid_size: Annotated[int, Field(ge=3)] = 16,
        embed_dim: PositiveInt = 128,
        rfb_dilations: tuple[OddInt, ...] = (3, 5, 7),
        cbr_kernel_size: OddInt = 3,
        gated_fusion_kernel_size: OddInt = 3,
        fam_reduction: PositiveInt = 4,
        sta_kernel_sizes: tuple[OddInt, ...] = (1, 3, 5),
        head_conv_kernel_size: OddInt = 3,
        head_spatial_stride: PositiveInt = 2,
        eeg_pool_depth: PositiveInt = 480,
        fused_pool_depth: PositiveInt = 180,
        eeg_head_dims: tuple[PositiveInt, PositiveInt, PositiveInt] = (3840, 480, 60),
        fused_head_dims: tuple[PositiveInt, PositiveInt, PositiveInt] = (1440, 180, 45),
        alpha_init: Probability = 0.5,
        drop_prob: Probability = 0.5,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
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
        check_divisible(embed_dim=embed_dim, base_factor=2)
        if n_fnirs_chans is not None:
            check_bounds(n_fnirs_chans=n_fnirs_chans, n_chans=self.n_chans, strict=True)
        if len(rfb_dilations) < 1:
            raise ValueError(
                f"rfb_dilations must be non-empty, got {tuple(rfb_dilations)}."
            )
        if len(sta_kernel_sizes) < 1:
            raise ValueError(
                f"sta_kernel_sizes must be non-empty, got {tuple(sta_kernel_sizes)}."
            )
        if len(eeg_head_dims) != 3:
            raise ValueError(
                f"eeg_head_dims must have length 3, got {tuple(eeg_head_dims)}."
            )
        if len(fused_head_dims) != 3:
            raise ValueError(
                f"fused_head_dims must have length 3, got {tuple(fused_head_dims)}."
            )
        if int(grid_size) < int(head_conv_kernel_size):
            raise ValueError(
                f"grid_size ({grid_size}) must be >= head_conv_kernel_size "
                f"({head_conv_kernel_size})."
            )
        if self.n_times < int(fnirs_stride):
            raise ValueError(
                f"n_times ({self.n_times}) must be >= fnirs_stride ({fnirs_stride})."
            )

        eeg_idx, fnirs_idx = _resolve_eeg_fnirs_indices(
            n_chans=self.n_chans,
            chs_info=self._signal_param("chs_info"),
            n_fnirs_chans=n_fnirs_chans,
        )
        self.n_eeg_chans = len(eeg_idx)
        self.n_fnirs_chans = len(fnirs_idx)
        self.fnirs_stride = int(fnirs_stride)
        self.n_fnirs_times = self.n_times // self.fnirs_stride
        self.n_eeg_times = self.n_fnirs_times * self.fnirs_stride
        self.grid_size = int(grid_size)
        self.embed_dim = int(embed_dim)
        self.rfb_dilations = tuple(int(d) for d in rfb_dilations)
        self.cbr_kernel_size = int(cbr_kernel_size)
        self.gated_fusion_kernel_size = int(gated_fusion_kernel_size)
        self.fam_reduction = int(fam_reduction)
        self.sta_kernel_sizes = tuple(int(k) for k in sta_kernel_sizes)
        self.head_conv_kernel_size = int(head_conv_kernel_size)
        self.head_spatial_stride = int(head_spatial_stride)
        self.eeg_pool_depth = int(eeg_pool_depth)
        self.fused_pool_depth = int(fused_pool_depth)
        self.eeg_head_dims = (
            int(eeg_head_dims[0]),
            int(eeg_head_dims[1]),
            int(eeg_head_dims[2]),
        )
        self.fused_head_dims = (
            int(fused_head_dims[0]),
            int(fused_head_dims[1]),
            int(fused_head_dims[2]),
        )
        self.alpha_init = float(alpha_init)
        self.drop_prob = float(drop_prob)
        self.norm_eps = float(norm_eps)
        self.activation = activation

        # Closed-form temporal validation for the 3-D head pooling convolutions
        if 3 * self.n_fnirs_times < self.head_conv_kernel_size:
            raise ValueError(
                f"Fused depth before head pooling (3 * {self.n_fnirs_times}) must be "
                f">= head_conv_kernel_size ({self.head_conv_kernel_size}); increase "
                "n_times or decrease fnirs_stride."
            )

        self.register_buffer(
            "eeg_indices", torch.tensor(eeg_idx, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "fnirs_indices", torch.tensor(fnirs_idx, dtype=torch.long), persistent=False
        )

        base_channels = self.embed_dim // 2
        trunk_channels = self.embed_dim
        expanded_channels = 2 * self.embed_dim
        fam_hidden_dim = max(1, trunk_channels // self.fam_reduction)
        cbr_k = (self.cbr_kernel_size, self.cbr_kernel_size, self.cbr_kernel_size)
        cbr_p = (
            self.cbr_kernel_size // 2,
            self.cbr_kernel_size // 2,
            self.cbr_kernel_size // 2,
        )
        unit_stride = (1, 1, 1)

        # Channel-to-grid topographic projectors for 3-D (B, C, T) Braindecode inputs
        n_grid_sites = self.grid_size * self.grid_size
        self.eeg_grid_proj = nn.Linear(self.n_eeg_chans, n_grid_sites)
        self.fnirs_grid_proj = nn.Linear(self.n_fnirs_chans, n_grid_sites)

        # Multi-branch 3-D Receptive Field Blocks (RFB)
        self.rfb_fnirs = _RFB3d(
            in_channels=1,
            out_channels=base_channels,
            dilations=self.rfb_dilations,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )
        self.rfb_eeg = _RFB3d(
            in_channels=1,
            out_channels=base_channels,
            dilations=self.rfb_dilations,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )

        # Early cross-rate Attentional / Gated Fusion (AF)
        self.gated_fusion = _GatedFusion3d(
            in_channels=base_channels,
            temporal_ratio=self.fnirs_stride,
            kernel_size=self.gated_fusion_kernel_size,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )

        # 3-D CBR feature stages across fNIRS, fused, and EEG streams
        self.cbr_fnirs_1 = _CBR3d(
            base_channels,
            base_channels,
            cbr_k,
            unit_stride,
            cbr_p,
            self.norm_eps,
            self.activation,
        )
        self.cbr_eeg_1 = _CBR3d(
            base_channels,
            trunk_channels,
            cbr_k,
            unit_stride,
            cbr_p,
            self.norm_eps,
            self.activation,
        )
        self.cbr_fnirs_2 = _CBR3d(
            base_channels,
            trunk_channels,
            cbr_k,
            unit_stride,
            cbr_p,
            self.norm_eps,
            self.activation,
        )
        self.cbr_fused_1 = _CBR3d(
            trunk_channels,
            trunk_channels,
            cbr_k,
            unit_stride,
            cbr_p,
            self.norm_eps,
            self.activation,
        )
        self.cbr_eeg_2 = _CBR3d(
            trunk_channels,
            trunk_channels,
            cbr_k,
            unit_stride,
            cbr_p,
            self.norm_eps,
            self.activation,
        )
        self.cbr_fnirs_3 = _CBR3d(
            trunk_channels,
            expanded_channels,
            cbr_k,
            unit_stride,
            cbr_p,
            self.norm_eps,
            self.activation,
        )
        self.cbr_fnirs_4 = _CBR3d(
            expanded_channels,
            trunk_channels,
            cbr_k,
            unit_stride,
            cbr_p,
            self.norm_eps,
            self.activation,
        )
        self.cbr_fused_2 = _CBR3d(
            trunk_channels,
            trunk_channels,
            cbr_k,
            unit_stride,
            cbr_p,
            self.norm_eps,
            self.activation,
        )
        self.cbr_eeg_3 = _CBR3d(
            trunk_channels,
            trunk_channels,
            cbr_k,
            unit_stride,
            cbr_p,
            self.norm_eps,
            self.activation,
        )

        # Two-stage Feature Aggregation Modules (FAM)
        self.fam_fused_1 = _FAM3d(
            trunk_channels, fam_hidden_dim, self.norm_eps, self.activation
        )
        self.fam_eeg_1 = _FAM3d(
            trunk_channels, fam_hidden_dim, self.norm_eps, self.activation
        )
        self.fam_fused_2 = _FAM3d(
            trunk_channels, fam_hidden_dim, self.norm_eps, self.activation
        )
        self.fam_eeg_2 = _FAM3d(
            trunk_channels, fam_hidden_dim, self.norm_eps, self.activation
        )

        # Spatiotemporal Attention (STA) on EEG and fused streams
        self.sta_eeg = _STA3d(
            trunk_channels,
            trunk_channels,
            self.sta_kernel_sizes,
            self.norm_eps,
            self.activation,
        )
        self.sta_fused = _STA3d(
            trunk_channels,
            trunk_channels,
            self.sta_kernel_sizes,
            self.norm_eps,
            self.activation,
        )

        # Branch spatial-temporal pooling + MLP projection heads
        head_k = (
            self.head_conv_kernel_size,
            self.head_conv_kernel_size,
            self.head_conv_kernel_size,
        )
        head_s = (1, self.head_spatial_stride, self.head_spatial_stride)
        zero_pad = (0, 0, 0)
        self.fc_pool_eeg = nn.Sequential(
            _CBR3d(
                trunk_channels,
                base_channels,
                head_k,
                head_s,
                zero_pad,
                self.norm_eps,
                self.activation,
            ),
            _AdaptiveTemporalPool3d(self.eeg_pool_depth),
        )
        self.fc_pool_fused = nn.Sequential(
            _CBR3d(
                trunk_channels,
                base_channels,
                head_k,
                head_s,
                zero_pad,
                self.norm_eps,
                self.activation,
            ),
            _AdaptiveTemporalPool3d(self.fused_pool_depth),
        )

        self.fc_eeg = nn.Sequential(
            nn.Dropout(p=self.drop_prob),
            nn.Linear(base_channels * self.eeg_pool_depth, self.eeg_head_dims[0]),
            nn.Linear(self.eeg_head_dims[0], self.eeg_head_dims[1]),
            nn.BatchNorm1d(self.eeg_head_dims[1], eps=self.norm_eps),
            self.activation(),
            nn.Linear(self.eeg_head_dims[1], self.eeg_head_dims[2]),
        )
        self.fc_fused = nn.Sequential(
            nn.Dropout(p=self.drop_prob),
            nn.Linear(base_channels * self.fused_pool_depth, self.fused_head_dims[0]),
            nn.Linear(self.fused_head_dims[0], self.fused_head_dims[1]),
            nn.BatchNorm1d(self.fused_head_dims[1], eps=self.norm_eps),
            self.activation(),
            nn.Linear(self.fused_head_dims[1], self.fused_head_dims[2]),
        )

        # Learnable fusion scalar alpha and unified classification readout
        self.alpha = nn.Parameter(torch.empty(()))
        self.final_layer = nn.Linear(
            self.fused_head_dims[2] + self.eeg_head_dims[2],
            self.n_outputs,
        )

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset submodule weights and initialize scalar ``alpha`` to ``alpha_init``."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        self.alpha.fill_(self.alpha_init)

    def _project_sensors_to_volumes(
        self, eeg: torch.Tensor, fnirs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project 3-D ``(B, C, T)`` EEG and fNIRS tensors onto 5-D scalp grids."""
        bsz = eeg.size(0)
        # Project per-time-step channels onto (H, W) grid: (B, 1, D_mod, H, W)
        eeg_vol = self.eeg_grid_proj(eeg.transpose(1, 2)).reshape(
            bsz, 1, eeg.size(2), self.grid_size, self.grid_size
        )
        fnirs_vol = self.fnirs_grid_proj(fnirs.transpose(1, 2)).reshape(
            bsz, 1, fnirs.size(2), self.grid_size, self.grid_size
        )
        return fnirs_vol, eeg_vol

    def _split_and_downsample(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split ``(B, C, T)`` into EEG ``(B, C_eeg, D_e)`` and decimated fNIRS."""
        n_fnirs_t = x.size(2) // self.fnirs_stride
        n_keep = n_fnirs_t * self.fnirs_stride
        # Route EEG and fNIRS channels and trim trailing partial stride samples
        eeg = x.index_select(1, self.eeg_indices)[:, :, :n_keep]
        fnirs_raw = x.index_select(1, self.fnirs_indices)[:, :, :n_keep]
        # Downsample fNIRS to its native rate: (B, C_fnirs, D_f)
        if self.fnirs_stride > 1:
            fnirs = F.avg_pool1d(
                fnirs_raw, kernel_size=self.fnirs_stride, stride=self.fnirs_stride
            )
        else:
            fnirs = fnirs_raw
        return eeg, fnirs

    def _encode_volumes(
        self, fnirs_vol: torch.Tensor, eeg_vol: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode 5-D ``(B, 1, D, H, W)`` fNIRS and EEG topographic volumes."""
        # Multi-scale receptive field extraction: (B, C/2, D_mod, H, W)
        x_fnirs = self.rfb_fnirs(fnirs_vol)
        x_eeg = self.rfb_eeg(eeg_vol)

        # Early cross-rate attentional fusion: (B, C/2, D_f, H, W)
        fused = self.gated_fusion(x_fnirs, x_eeg)

        # First CBR stage and channel concatenation: fused -> (B, C, D_f, H, W)
        x_fnirs = self.cbr_fnirs_1(x_fnirs)
        x_eeg = self.cbr_eeg_1(x_eeg)
        fused = torch.cat((fused, x_fnirs), dim=1)
        x_fnirs = self.cbr_fnirs_2(x_fnirs)

        # Stage 1 FAM + CBR refinement: fused D=2*D_f, eeg D=D_e+D_f
        fused = self.fam_fused_1(x_fnirs, fused)
        x_eeg = self.fam_eeg_1(x_fnirs, x_eeg)
        fused = self.cbr_fused_1(fused)
        x_eeg = self.cbr_eeg_2(x_eeg)
        x_fnirs = self.cbr_fnirs_4(self.cbr_fnirs_3(x_fnirs))

        # Stage 2 FAM + CBR refinement: fused D=3*D_f, eeg D=D_e+2*D_f
        fused = self.fam_fused_2(x_fnirs, fused)
        x_eeg = self.fam_eeg_2(x_fnirs, x_eeg)
        fused = self.cbr_fused_2(fused)
        x_eeg = self.cbr_eeg_3(x_eeg)

        # Spatiotemporal attention refinement on EEG and fused streams
        x_eeg = self.sta_eeg(x_eeg)
        fused = self.sta_fused(fused)

        # Branch spatial-temporal pooling and MLP projection
        # fused_h: (B, fused_head_dims[2]), eeg_h: (B, eeg_head_dims[2])
        fused_pooled = self.fc_pool_fused(fused)
        fused_h = self.fc_fused(fused_pooled.reshape(fused_pooled.size(0), -1))
        eeg_pooled = self.fc_pool_eeg(x_eeg)
        eeg_h = self.fc_eeg(eeg_pooled.reshape(eeg_pooled.size(0), -1))

        # Learnable alpha-weighted concatenation equivalent to alpha*y_fused + (1-alpha)*y_eeg
        fused_feat = torch.cat(
            (self.alpha * fused_h, (1.0 - self.alpha) * eeg_h), dim=-1
        )
        return fused_feat, eeg_h, fused_h

    @_disable_batch_norm_training_if_batch_size_one
    def forward_modalities(
        self,
        eeg: torch.Tensor,
        fnirs: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Run ``DeepSyncNet`` on separate ``eeg`` and ``fnirs`` tensors.

        Accepts either dual-rate 3-D sensor tensors
        ``eeg (B, n_eeg_chans, D_e)`` and ``fnirs (B, n_fnirs_chans, D_f)``, or
        pre-gridded 4-D ``(B, D, H, W)`` / 5-D ``(B, 1, D, H, W)`` topographic
        volumes matching the reference ``MultiModalModel``.

        Parameters
        ----------
        eeg : torch.Tensor
            EEG sensor array ``(B, n_eeg_chans, D_e)`` or topographic volume
            ``(B, D_e, H, W)`` / ``(B, 1, D_e, H, W)``.
        fnirs : torch.Tensor
            fNIRS sensor array ``(B, n_fnirs_chans, D_f)`` or topographic
            volume ``(B, D_f, H, W)`` / ``(B, 1, D_f, H, W)``.
        return_features : bool, default=False
            When ``True``, return a dictionary with ``"features"``,
            ``"embedding"``, ``"eeg_features"``, ``"fused_features"``, and
            ``"cls_token"``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Class logits ``(batch, n_outputs)`` or the feature dictionary.
        """
        if eeg.size(0) != fnirs.size(0):
            raise ValueError(
                "eeg and fnirs must share the same batch size, got "
                f"{eeg.size(0)} and {fnirs.size(0)}."
            )
        if eeg.ndim == 3 and fnirs.ndim == 3:
            if eeg.size(1) != self.n_eeg_chans:
                raise ValueError(
                    f"Expected eeg with {self.n_eeg_chans} channels, got {eeg.size(1)}."
                )
            if fnirs.size(1) != self.n_fnirs_chans:
                raise ValueError(
                    f"Expected fnirs with {self.n_fnirs_chans} channels, "
                    f"got {fnirs.size(1)}."
                )
            if eeg.size(2) != self.fnirs_stride * fnirs.size(2):
                raise ValueError(
                    f"Expected eeg time length fnirs_stride * fnirs_times "
                    f"({self.fnirs_stride * fnirs.size(2)}), got {eeg.size(2)}."
                )
            fnirs_vol, eeg_vol = self._project_sensors_to_volumes(eeg, fnirs)
        elif eeg.ndim in (4, 5) and fnirs.ndim in (4, 5):
            eeg_vol = eeg.unsqueeze(1) if eeg.ndim == 4 else eeg
            fnirs_vol = fnirs.unsqueeze(1) if fnirs.ndim == 4 else fnirs
            if eeg_vol.size(1) != 1 or fnirs_vol.size(1) != 1:
                raise ValueError(
                    "5-D topographic volumes must have 1 channel (dim=1), got "
                    f"eeg={eeg_vol.size(1)}, fnirs={fnirs_vol.size(1)}."
                )
            if eeg_vol.size(3) != fnirs_vol.size(3) or eeg_vol.size(
                4
            ) != fnirs_vol.size(4):
                raise ValueError(
                    "eeg and fnirs volumes must share spatial (H, W) dimensions."
                )
            if eeg_vol.size(2) != self.fnirs_stride * fnirs_vol.size(2):
                raise ValueError(
                    f"Expected eeg depth fnirs_stride * fnirs_depth "
                    f"({self.fnirs_stride * fnirs_vol.size(2)}), got {eeg_vol.size(2)}."
                )
        else:
            raise ValueError(
                "eeg and fnirs must both be 3-D sensor tensors or 4-D/5-D "
                f"topographic volumes, got ndim={eeg.ndim} and {fnirs.ndim}."
            )
        if 3 * fnirs_vol.size(2) < self.head_conv_kernel_size:
            raise ValueError(
                "fNIRS depth is too short for head_conv_kernel_size "
                f"({self.head_conv_kernel_size})."
            )
        if (
            fnirs_vol.size(3) < self.head_conv_kernel_size
            or fnirs_vol.size(4) < self.head_conv_kernel_size
        ):
            raise ValueError(
                "Spatial grid height and width must be >= head_conv_kernel_size "
                f"({self.head_conv_kernel_size})."
            )

        fused_feat, eeg_h, fused_h = self._encode_volumes(fnirs_vol, eeg_vol)
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": fused_feat,
                "embedding": fused_feat,
                "eeg_features": eeg_h,
                "fused_features": fused_h,
                "cls_token": None,
            }
            return out
        return self.final_layer(fused_feat)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Decode synchronized EEG + fNIRS windows with ``DeepSyncNet``.

        Parameters
        ----------
        x : torch.Tensor
            Synchronized multimodal input of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features", "embedding", "eeg_features",
            "fused_features", "cls_token"}``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Class logits ``(batch, n_outputs)``, or the feature dictionary when
            ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError("DeepSyncNet expects 3-D input (batch, n_chans, n_times).")
        check_n_chans(x, self.n_chans, "DeepSyncNet")
        # Split EEG and fNIRS channels and decimate fNIRS by fnirs_stride
        eeg, fnirs = self._split_and_downsample(x)
        # Project 1-D sensor channels onto 2-D topographic grids: (B, 1, D, H, W)
        fnirs_vol, eeg_vol = self._project_sensors_to_volumes(eeg, fnirs)
        # Run synchronized 3-D RFB + GatedFusion + FAM + STA + readout
        fused_feat, eeg_h, fused_h = self._encode_volumes(fnirs_vol, eeg_vol)
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": fused_feat,
                "embedding": fused_feat,
                "eeg_features": eeg_h,
                "fused_features": fused_h,
                "cls_token": None,
            }
            return out
        # Unified alpha-weighted classification head: (batch, n_outputs)
        return self.final_layer(fused_feat)


class _CBR3d(nn.Module):
    """3-D convolution, batch normalization, and activation unit (``CBR``).

    Steps: ``Conv3d`` -> ``BatchNorm3d`` -> ``activation``.
    Input shape: ``(batch, in_channels, depth, height, width)``.
    Output shape: ``(batch, out_channels, depth_out, height_out, width_out)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int, int],
        stride: tuple[int, int, int],
        padding: tuple[int, int, int],
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.bn = nn.BatchNorm3d(out_channels, eps=norm_eps)
        self.act = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 3-D conv + BN + activation: (B, C_in, D, H, W) -> (B, C_out, D', H', W')
        return self.act(self.bn(self.conv(x)))


class _RFB3d(nn.Module):
    """Multi-branch 3-D Receptive Field unit (``RFB``).

    Steps: parallel base branch (``1x1x1 -> 3x3x3``) and asymmetric dilated
    branches (``1x1x1 -> (1, d, d) -> (d, 1, 1) -> 3x3x3`` with dilation
    ``(d, d, 1)``) -> depth-axis concatenation -> strided ``(n_branches, 1, 1)``
    compression -> ``1x1x1`` residual sum -> activation.
    Input shape: ``(batch, in_channels, depth, height, width)``.
    Output shape: ``(batch, out_channels, depth, height, width)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilations: tuple[int, ...],
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        unit = (1, 1, 1)
        zero = (0, 0, 0)
        self.branch_base = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm3d(out_channels, eps=norm_eps),
            activation(),
            nn.Conv3d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                dilation=1,
            ),
            nn.BatchNorm3d(out_channels, eps=norm_eps),
            activation(),
        )
        branches: list[nn.Module] = []
        for d in dilations:
            pad = d // 2
            branches.append(
                nn.Sequential(
                    nn.Conv3d(
                        in_channels, out_channels, kernel_size=1, stride=1, padding=0
                    ),
                    nn.BatchNorm3d(out_channels, eps=norm_eps),
                    activation(),
                    nn.Conv3d(
                        out_channels,
                        out_channels,
                        kernel_size=(1, d, d),
                        stride=unit,
                        padding=(0, pad, pad),
                    ),
                    nn.BatchNorm3d(out_channels, eps=norm_eps),
                    activation(),
                    nn.Conv3d(
                        out_channels,
                        out_channels,
                        kernel_size=(d, 1, 1),
                        stride=unit,
                        padding=(pad, 0, 0),
                    ),
                    nn.BatchNorm3d(out_channels, eps=norm_eps),
                    activation(),
                    nn.Conv3d(
                        out_channels,
                        out_channels,
                        kernel_size=3,
                        stride=1,
                        padding=(d, d, 1),
                        dilation=(d, d, 1),
                    ),
                    nn.BatchNorm3d(out_channels, eps=norm_eps),
                    activation(),
                )
            )
        self.dilated_branches = nn.ModuleList(branches)
        n_branches = 1 + len(dilations)
        self.conv_cat = _CBR3d(
            out_channels,
            out_channels,
            (n_branches, 1, 1),
            (n_branches, 1, 1),
            zero,
            norm_eps,
            activation,
        )
        self.conv_residual = _CBR3d(
            in_channels, out_channels, unit, unit, zero, norm_eps, activation
        )
        self.out_act = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Evaluate base and dilated receptive field branches: each (B, C_out, D, H, W)
        outputs: list[torch.Tensor] = [self.branch_base(x)]
        for branch in self.dilated_branches:
            outputs.append(branch(x))
        # Concatenate along depth and compress back to D: (B, C_out, D, H, W)
        merged = self.conv_cat(torch.cat(outputs, dim=2))
        # Add 1x1x1 residual projection and activate: (B, C_out, D, H, W)
        return self.out_act(merged + self.conv_residual(x))


class _GatedFusion3d(nn.Module):
    """Cross-rate early attentional fusion unit (``GatedFusion`` / AF).

    Steps: depth-concatenate ``x_fnirs`` (depth ``D_f``) and ``x_eeg``
    (depth ``r * D_f``) -> two parallel ``(k, 1, 1)`` CBR + ``(r + 1, 1, 1)``
    max-pool + sigmoid gates -> strided ``(r, 1, 1)`` EEG temporal alignment ->
    residual gating ``g * x + x`` on both streams -> depth-concatenation +
    strided ``(2, 1, 1)`` merge convolution.
    Input shapes: ``x_fnirs (B, C, D_f, H, W)``, ``x_eeg (B, C, r * D_f, H, W)``.
    Output shape: ``(B, C, D_f, H, W)``.
    """

    def __init__(
        self,
        in_channels: int,
        temporal_ratio: int,
        kernel_size: int,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        pool_k = temporal_ratio + 1
        unit = (1, 1, 1)
        zero = (0, 0, 0)
        self.conv_gate_fnirs = _CBR3d(
            in_channels,
            in_channels,
            (kernel_size, 1, 1),
            unit,
            (pad, 0, 0),
            norm_eps,
            activation,
        )
        self.pool_gate_fnirs = nn.MaxPool3d(
            kernel_size=(pool_k, 1, 1), stride=(pool_k, 1, 1)
        )
        self.conv_gate_eeg = _CBR3d(
            in_channels,
            in_channels,
            (kernel_size, 1, 1),
            unit,
            (pad, 0, 0),
            norm_eps,
            activation,
        )
        self.pool_gate_eeg = nn.MaxPool3d(
            kernel_size=(pool_k, 1, 1), stride=(pool_k, 1, 1)
        )
        self.conv_eeg_downsample = _CBR3d(
            in_channels,
            in_channels,
            (temporal_ratio, 1, 1),
            (temporal_ratio, 1, 1),
            zero,
            norm_eps,
            activation,
        )
        self.conv_merge = _CBR3d(
            in_channels,
            in_channels,
            (2, 1, 1),
            (2, 1, 1),
            zero,
            norm_eps,
            activation,
        )

    def forward(self, x_fnirs: torch.Tensor, x_eeg: torch.Tensor) -> torch.Tensor:
        # Depth-concat cross-rate features: (B, C, (r + 1) * D_f, H, W)
        cat = torch.cat((x_fnirs, x_eeg), dim=2)
        # Compute modality gates aligned to D_f: each (B, C, D_f, H, W)
        gate_fnirs = torch.sigmoid(self.pool_gate_fnirs(self.conv_gate_fnirs(cat)))
        gate_eeg = torch.sigmoid(self.pool_gate_eeg(self.conv_gate_eeg(cat)))
        # Downsample EEG depth r * D_f -> D_f and apply residual gating
        eeg_ds = self.conv_eeg_downsample(x_eeg)
        mod_fnirs = gate_fnirs * x_fnirs + x_fnirs
        mod_eeg = gate_eeg * eeg_ds + eeg_ds
        # Depth-concat and merge: (B, C, 2 * D_f, H, W) -> (B, C, D_f, H, W)
        return self.conv_merge(torch.cat((mod_fnirs, mod_eeg), dim=2))


class _FAM3d(nn.Module):
    """Feature Aggregation Module (``FAM``) injecting fNIRS guidance into a stream.

    Steps: temporal max-pooling ``amax(dim=2)`` on ``x_guide`` -> two-layer
    bottleneck linear excitation (``C -> hidden_dim -> C``) -> broadcast
    element-wise modulation of ``x_guide`` -> depth-axis concatenation with
    ``x_target`` -> ``1x1x1`` CBR mixing.
    Input shapes: ``x_guide (B, C, D_g, H, W)``, ``x_target (B, C, D_t, H, W)``.
    Output shape: ``(B, C, D_g + D_t, H, W)``.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_channels, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, in_channels)
        self.act = activation()
        self.conv = _CBR3d(
            in_channels,
            in_channels,
            (1, 1, 1),
            (1, 1, 1),
            (0, 0, 0),
            norm_eps,
            activation,
        )

    def forward(self, x_guide: torch.Tensor, x_target: torch.Tensor) -> torch.Tensor:
        bsz, chans, _, height, width = x_guide.shape
        # Temporal max-pool over depth: (B, C, H, W)
        pooled = x_guide.amax(dim=2)
        # Flatten in row-major (B*H*W, C) order matching Multimodal.py::FAM
        flat = pooled.reshape(bsz * height * width, chans)
        weights = self.act(self.fc2(self.act(self.fc1(flat))))
        weights = weights.reshape(bsz, chans, 1, height, width)
        # Modulate guide and append along depth before 1x1x1 CBR: (B, C, D_g + D_t, H, W)
        modulated = x_guide * weights
        return self.conv(torch.cat((modulated, x_target), dim=2))


class _STA3d(nn.Module):
    """Spatiotemporal gating and multi-scale 3-D convolution unit (``STA``).

    Steps: spatial average pooling ``mean(dim=(-2, -1))`` -> linear projection
    and double sigmoid temporal gate (matching ``Multimodal.py::STA``) ->
    element-wise product with summed multi-scale 3-D CBR branches -> residual
    addition.
    Input shape: ``(batch, in_channels, depth, height, width)``.
    Output shape: ``(batch, out_channels, depth, height, width)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: tuple[int, ...],
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_channels, 1), nn.Sigmoid())
        unit = (1, 1, 1)
        self.multi_scale = nn.ModuleList(
            [
                _CBR3d(
                    in_channels,
                    out_channels,
                    (k, k, k),
                    unit,
                    (k // 2, k // 2, k // 2),
                    norm_eps,
                    activation,
                )
                for k in kernel_sizes
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, chans, depth, _, _ = x.shape
        # Spatial average pool: (B, C, D) -> row-major (B*D, C)
        sap = x.mean(dim=(-2, -1)).reshape(bsz * depth, chans)
        # Double sigmoid matches Multimodal.py::STA: (B, 1, D, 1, 1)
        gate = torch.sigmoid(self.fc(sap)).reshape(bsz, 1, depth, 1, 1)
        # Sum multi-scale 3-D branches without slicing ModuleList: (B, C_out, D, H, W)
        branches: list[torch.Tensor] = []
        for branch in self.multi_scale:
            branches.append(branch(x))
        multi = torch.stack(branches, dim=0).sum(dim=0)
        # Gated residual output: (B, C_out, D, H, W)
        return gate * multi + x


class _AdaptiveTemporalPool3d(nn.Module):
    """ONNX-safe spatial-global and adaptive temporal average pooling.

    Matches :class:`torch.nn.AdaptiveAvgPool3d` with ``(out_depth, 1, 1)`` to
    machine precision in float64 forward and backward while lowering cleanly to
    standard ONNX matrix multiplication for arbitrary ``in_depth -> out_depth``.

    Steps: spatial mean over ``(H, W)`` -> exact PyTorch adaptive-bin weight
    matrix multiplication along temporal depth.
    Input shape: ``(batch, channels, in_depth, height, width)``.
    Output shape: ``(batch, channels, out_depth)``.
    """

    def __init__(self, out_depth: int) -> None:
        super().__init__()
        self.out_depth = out_depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Global spatial average: (B, C, D_in, H, W) -> (B, C, D_in)
        h = x.mean(dim=(-2, -1))
        in_d = h.size(-1)
        out_d = self.out_depth
        # Exact AdaptiveAvgPool1d bin boundaries [start_i, end_i) for i in 0..out_d-1
        idx_out = torch.arange(out_d, device=x.device, dtype=torch.long)
        starts = (idx_out * in_d) // out_d
        ends = ((idx_out + 1) * in_d + out_d - 1) // out_d
        idx_in = torch.arange(in_d, device=x.device, dtype=torch.long).unsqueeze(1)
        mask = (idx_in >= starts.unsqueeze(0)) & (idx_in < ends.unsqueeze(0))
        weights = mask.to(dtype=h.dtype)
        weights = weights / weights.sum(dim=0, keepdim=True)
        # Adaptive temporal average via matrix multiply: (B, C, out_depth)
        return torch.matmul(h, weights)


def _resolve_eeg_fnirs_indices(
    n_chans: int,
    chs_info: list[dict] | None,
    n_fnirs_chans: int | None,
) -> tuple[list[int], list[int]]:
    """Split ``0..n_chans-1`` into ``(eeg_indices, fnirs_indices)``."""
    if n_fnirs_chans is not None:
        n_eeg = n_chans - int(n_fnirs_chans)
        return list(range(n_eeg)), list(range(n_eeg, n_chans))

    if isinstance(chs_info, (list, tuple)) and len(chs_info) >= n_chans:
        fnirs_idx: list[int] = []
        eeg_idx: list[int] = []
        for idx, ch in enumerate(chs_info[:n_chans]):
            kind = str(ch.get("kind", "")).lower() if isinstance(ch, dict) else ""
            name = str(ch.get("ch_name", "")).lower() if isinstance(ch, dict) else ""
            if (
                "fnirs" in kind
                or kind in {"hbo", "hbr"}
                or "hbo" in name
                or "hbr" in name
                or "nirs" in name
            ):
                fnirs_idx.append(idx)
            else:
                eeg_idx.append(idx)
        if eeg_idx and fnirs_idx:
            return eeg_idx, fnirs_idx

    if n_chans == 1:
        return [0], [0]

    # Match the paper's 30 EEG + 36 fNIRS split ratio (36 / 66) for n_chans >= 2
    n_fnirs = min(n_chans - 1, max(1, (n_chans * 36) // 66))
    n_eeg = n_chans - n_fnirs
    return list(range(n_eeg)), list(range(n_eeg, n_chans))
