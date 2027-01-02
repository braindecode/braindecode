# Authors: Lu Li, Cunhang Fan, Hongyu Zhang, et al. (original MHANet architecture)
#          TorchEEG contributors (MIT reference implementation)
#          Braindecode contributors (Braindecode adaptation)
#
# License: MIT
# Adapted from https://github.com/torcheeg/torcheeg (MIT, commit 4fbe88bd34).
"""MHANet: Multi-scale Hybrid Attention Network for Auditory Attention Detection."""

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
    Sizes,
    _disable_batch_norm_training_if_batch_size_one,
    check_divisible,
    check_same_length,
)


class MHANet(EEGModuleMixin, nn.Module, license="mit"):
    r"""MHANet from Li et al. (2025) [mhanet2025]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    :Application: Auditory Attention
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 128 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``MHANet(n_chans=64, n_outputs=4, n_times=128, sfreq=128.0)``

    .. figure:: ../_static/model/mhanet_arch.png
        :align: center
        :alt: MHANet architecture
        :width: 100%

    .. versionadded:: 2.2

    MHANet (Multi-scale Hybrid Attention Network) is a compact spatiotemporal
    attention architecture designed for EEG auditory attention detection (AAD)
    on short decision windows (0.1 s to 2 s) [mhanet2025]_. It combines
    transposed multi-head channel self-attention, multi-scale temporal value
    gating (MTA), multi-scale dilated 2D global gating (MGA), and a two-layer
    spatiotemporal convolution readout (STC). This implementation is adapted
    from the MIT-licensed TorchEEG port [torcheeg_mhanet]_ (commit
    ``4fbe88bd34``) of the authors' reference code [mhanet_code]_ (commit
    ``6c297525f1``).

    .. rubric:: Architecture Overview

    Given batch size ``B``, ``C`` EEG channels (``n_chans``, divisible by
    ``H = n_heads``), ``T`` time samples (``n_times >= k_st``), STC temporal
    kernel ``k_st`` (``st_kernel_size``), ``T' = T - k_st + 1``, and ``F`` STC
    filters (``st_channels``), the network processes a window in four stages:

    .. code-block:: text

        x (B, C, T)
          -> unsqueeze(2)                                       -> (B, C, 1, T)
          -> channel_attention (transposed MHA + MTA on V)      -> (B, C, 1, T)
          -> permute to 2D spatiotemporal map                   -> (B, 1, C, T)
          -> multiscale_global_attention (dilated 2D MGA)       -> (B, 1, C, T)
          -> spatiotemporal_convolution (temporal + spatial)    -> (B, F, 1, 1)
          -> flatten + dropout -> final_layer                   -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``MHANet.channel_attention`` **Transposed channel attention with MTA**

      *Operations.* Applies a pointwise ``Conv2d(C, 3C, 1)`` and depthwise
      ``Conv2d(3C, 3C, dwconv_kernel_size, groups=3C)`` to form ``Q, K, V`` of
      shape ``(B, C, 1, T)``. ``V`` is refined into ``V'`` by the **Multi-scale
      Temporal Attention (MTA)** submodule, which collapses all ``C`` channels
      with ``Conv2d(1, 1, (C, 1))``, expands to :math:`S_t` temporal branches
      (``S_t = len(temporal_kernels)``) via ``Conv1d(1, S_t, 1)``, weights each
      branch :math:`u_i` by a scalar gate :math:`\alpha_i = \mathrm{Pool}(
      \sigma(\mathrm{LN}_T(\mathrm{Conv1d}_{k_i}(u_i))))`, sums
      :math:`\sum_{i=1}^{S_t} \alpha_i u_i`, and projects back to ``C`` channels
      with ``Conv2d(1, C, 1)``. ``Q, K, V'`` are reshaped into ``H`` heads of
      :math:`C_h = C / H` channels ``(B, H, C_h, T)``, ``Q`` and ``K`` are
      :math:`L_2`-normalized along the time axis, and channel covariance
      attention is applied with learnable per-head temperature
      :math:`\tau \in \mathbb{R}^{H \times 1 \times 1}` before a ``1x1`` output
      projection:

      .. math::

          A = \operatorname{softmax}\!\left(
              \tau \cdot \frac{Q}{\|Q\|_2}
              \left(\frac{K}{\|K\|_2}\right)^\top
          \right) \in \mathbb{R}^{B \times H \times C_h \times C_h},
          \qquad Y = W_{\mathrm{out}}(A V').

      *Role.* Captures inter-electrode spatial covariance across multiple
      head subspaces without :math:`O(T^2)` temporal attention matrices, while
      MTA emphasizes informative temporal scales inside ``V``.

    - ``MHANet.multiscale_global_attention`` **Multi-scale Global Attention (MGA)**

      *Operations.* Permutes the representation to ``X`` of shape
      ``(B, 1, C, T)``, normalizes with ``BatchNorm2d(1)``, expands to
      :math:`S_g` channels (``S_g = len(global_kernels)``) via ``Conv2d(1, S_g, 1)``
      to form ``U = [U_1; ...; U_{S_g}]``, applies dilated 2D same-padded
      convolutions with multiplicative self-gating on each split, gates ``U``,
      projects ``S_g -> 1`` via ``Conv2d(S_g, 1, 1)``, and adds the shortcut:

      .. math::

          X_{\mathrm{MGA}} = X + W_{\mathrm{down}}\!\left(
              U \odot \operatorname{Concat}_{j=1}^{S_g}\!\left(
                  \mathrm{DilatedConv2d}_{k_j, d_j}(U_j) \odot U_j
              \right)
          \right).

      *Role.* Expands the joint spatial-temporal receptive field across short-
      and long-range neighborhoods while preserving local detail via the
      residual shortcut.

    - ``MHANet.spatiotemporal_convolution`` **Spatiotemporal Convolution (STC)**

      *Operations.* Sequential 2D temporal filtering
      ``Conv2d(1, F, (1, k_st)) -> BatchNorm2d(F) -> activation``, full-montage
      spatial filtering ``Conv2d(F, F, (C, 1)) -> BatchNorm2d(F) -> activation``,
      and ``AdaptiveAvgPool2d(1)`` yielding ``(B, F, 1, 1)``.

      *Role.* Aggregates the refined 2D EEG map into ``F`` compact window-level
      spatiotemporal descriptors (~0.02 M parameters at ``C=64, T=128``).

    - ``MHANet.dropout`` and ``MHANet.final_layer`` **Classification readout**

      *Operations.* Flattens ``(B, F, 1, 1)`` to ``(B, F)``, applies
      ``Dropout(drop_prob)``, and maps to ``(B, n_outputs)`` with
      ``Linear(F, n_outputs)``.

      *Role.* Produces unnormalized class logits or regression predictions.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Multi-scale 1D convolutions (default kernels ``(2, 4, 6)``)
      with ``LayerNorm(n_times)`` inside MTA, dilated 2D convolutions (default
      kernels ``(3, 5, 7)`` at dilations ``(1, 2, 3)``) inside MGA, and a local
      ``(1, st_kernel_size)`` temporal filter before global average pooling.
    - **Spatial:** Transposed :math:`C_h \times C_h` cosine self-attention over
      electrode subspaces, full-montage ``(n_chans, 1)`` spatial projections in
      MTA and STC, and 2D spatial-temporal dilated neighborhoods in MGA.
    - **Spectral:** Not explicitly transformed; multi-rate temporal and dilated
      kernels act as learned multi-band time-domain filters.

    .. rubric:: Additional Mechanisms

    - **Input requirements:** ``n_chans`` must be divisible by ``n_heads``, and
      ``n_times`` is fixed at construction (due to ``LayerNorm(n_times)`` in
      each MTL branch) with ``n_times >= st_kernel_size``. In [mhanet_code]_,
      64-channel KUL (128 Hz) and DTU (64 Hz) recordings are projected with
      64-component Common Spatial Patterns (CSP) before windowing; TorchEEG
      [torcheeg_mhanet]_ applies min-max normalization along time. Neither
      preprocessing step is built into this module.
    - **Equivalence with references:** In [mhanet_code]_, ``MHANet`` expects 4D
      input ``(B, 1, C, T)``, hard-codes ``dim=64``, ``num_classes=2``, and
      ``batch_size=32`` in ``out.view(32, 1, 1, -1)``, and defines an unused
      ``self.gap`` attribute. TorchEEG [torcheeg_mhanet]_ generalizes those
      shapes to arbitrary batch sizes, channel counts, and class counts on 3D
      input ``(B, C, T)``. With default hyperparameters (``drop_prob=0.0``),
      this class matches TorchEEG's ``MHANet`` (and the authors' ``MHANet`` at
      ``B=32, C=64, n_outputs=2``) up to floating-point precision while using
      explicit asymmetric zero-padding for even-kernel ``"same"`` convolutions
      so execution emits no PyTorch padding warnings.

    Parameters
    ----------
    n_heads : int, default=16
        Number of attention heads in ``channel_attention`` (``num_heads`` in
        TorchEEG and the authors' code). Must divide ``n_chans``.
    bias : bool, default=False
        Whether to include learnable bias terms in the QKV, depthwise QKV, and
        output ``Conv2d`` projections of ``channel_attention`` (``bias`` in
        TorchEEG and the authors' code).
    dwconv_kernel_size : int, default=3
        Odd spatial-temporal kernel size of the depthwise ``Conv2d`` applied to
        concatenated QKV maps in ``channel_attention``.
    temporal_kernels : Sequence[int], default=(2, 4, 6)
        1D convolution kernel sizes of the parallel Multi-scale Temporal Layer
        (MTL) branches inside MTA.
    global_kernels : Sequence[int], default=(3, 5, 7)
        2D square kernel sizes of the parallel dilated convolutions inside MGA.
        Must have the same length as ``global_dilations``.
    global_dilations : Sequence[int], default=(1, 2, 3)
        Dilation factors paired with ``global_kernels`` inside MGA
        (``dilation_rate=3`` on the third branch in the reference).
    st_channels : int, default=5
        Number of output feature maps ``F`` in the temporal and spatial
        convolutions of ``spatiotemporal_convolution``.
    st_kernel_size : int, default=2
        Temporal kernel width ``k_st`` of the first convolution in
        ``spatiotemporal_convolution``. Requires ``n_times >= st_kernel_size``.
    drop_prob : float, default=0.0
        Dropout probability applied to the pooled ``st_channels`` features
        before ``final_layer``. Set to ``0.0`` in the reference implementation.
    activation : type[nn.Module], default=nn.ELU
        Activation class instantiated in every MTL branch and in both stages of
        ``spatiotemporal_convolution``.
    layer_norm_eps : float, default=1e-5
        Numerical stability epsilon for ``nn.LayerNorm(n_times)`` in each MTL
        branch.
    batch_norm_eps : float, default=1e-5
        Numerical stability epsilon for all ``nn.BatchNorm2d`` layers in MGA
        and ``spatiotemporal_convolution``.

    References
    ----------
    .. [mhanet2025] Li, L., Fan, C., Zhang, H., Zhang, J., Yang, X., Zhou, J.,
       & Lv, Z. (2025). MHANet: Multi-scale Hybrid Attention Network for
       Auditory Attention Detection. In Proceedings of the Thirty-Fourth
       International Joint Conference on Artificial Intelligence (IJCAI-25),
       pp. 4181-4189. https://doi.org/10.24963/ijcai.2025/465
    .. [mhanet_code] Li, L. et al. MHANet official PyTorch repository.
       https://github.com/fchest/MHANet
    .. [torcheeg_mhanet] TorchEEG contributors. MHANet implementation in
       TorchEEG (MIT License).
       https://github.com/torcheeg/torcheeg/blob/4fbe88bd348e4502538f3dac29d108cde6ccb54b/torcheeg/models/transformer/mhanet.py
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
        n_heads: PositiveInt = 16,
        bias: bool = False,
        dwconv_kernel_size: OddInt = 3,
        temporal_kernels: Sizes = (2, 4, 6),
        global_kernels: Sizes = (3, 5, 7),
        global_dilations: Sizes = (1, 2, 3),
        st_channels: PositiveInt = 5,
        st_kernel_size: PositiveInt = 2,
        drop_prob: Probability = 0.0,
        activation: type[nn.Module] = nn.ELU,
        layer_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        batch_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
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

        check_divisible(n_chans=self.n_chans, n_heads=n_heads)
        check_same_length(
            global_kernels=global_kernels,
            global_dilations=global_dilations,
        )
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )

        window_samples = self.n_times
        self._min_n_times = st_kernel_size

        self.channel_attention = _TransposedChannelStage(
            n_chans=self.n_chans,
            n_times=window_samples,
            n_heads=n_heads,
            bias=bias,
            dwconv_kernel_size=dwconv_kernel_size,
            temporal_kernels=tuple(temporal_kernels),
            activation=activation,
            layer_norm_eps=layer_norm_eps,
        )
        self.multiscale_global_attention = _MultiscaleGlobalStage(
            global_kernels=tuple(global_kernels),
            global_dilations=tuple(global_dilations),
            batch_norm_eps=batch_norm_eps,
        )
        self.spatiotemporal_convolution = _SpatiotemporalConvolution(
            n_chans=self.n_chans,
            st_channels=st_channels,
            st_kernel_size=st_kernel_size,
            activation=activation,
            batch_norm_eps=batch_norm_eps,
        )
        self.dropout = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(st_channels, self.n_outputs)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decode a batch of EEG windows into output logits.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Output logits of shape ``(batch, n_outputs)``.
        """
        # Add singleton spatial-height axis for 2D channel convolutions: (batch, n_chans, 1, n_times).
        x = x.unsqueeze(2)
        # Apply transposed multi-head channel attention with MTA value gating: (batch, n_chans, 1, n_times).
        x = self.channel_attention(x)
        # Permute channels into spatial height of a 1-channel 2D EEG map: (batch, 1, n_chans, n_times).
        x = x.permute(0, 2, 1, 3)
        # Apply multi-scale dilated 2D global gating with residual shortcut: (batch, 1, n_chans, n_times).
        x = self.multiscale_global_attention(x)
        # Extract pooled spatiotemporal convolution descriptors: (batch, st_channels, 1, 1).
        x = self.spatiotemporal_convolution(x)
        # Flatten pooled descriptors and apply dropout: (batch, st_channels).
        x = self.dropout(x.flatten(1))
        # Map pooled window features to output logits: (batch, n_outputs).
        return self.final_layer(x)


class _MultiscaleTemporalScale(nn.Module):
    """Single temporal-scale gating branch (``MultiscaleTemporalLayer`` in TorchEEG).

    Steps:
    1. Asymmetric zero-padding matching ``Conv1d(..., padding="same")`` and
       ``Conv1d(1, 1, kernel_size)``: ``(batch, 1, n_times) -> (batch, 1, n_times)``.
    2. ``LayerNorm(n_times)`` and activation: ``-> (batch, 1, n_times)``.
    3. ``AdaptiveAvgPool1d(1)`` scalar temporal gate: ``-> (batch, 1, 1)``.
    """

    def __init__(
        self,
        n_times: int,
        kernel_size: int,
        activation: type[nn.Module],
        layer_norm_eps: float,
    ) -> None:
        super().__init__()
        # PyTorch "same" padding places floor((k - 1) / 2) on the left and the remainder on the right.
        pad_left = (kernel_size - 1) // 2
        pad_right = (kernel_size - 1) - pad_left
        self._pad = (pad_left, pad_right)
        self.multiscale_conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=0,
        )
        self.act = activation()
        self.norm = nn.LayerNorm(n_times, eps=layer_norm_eps)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pad asymmetrically so even and odd kernels preserve n_times without warnings: (batch, 1, n_times + k - 1).
        x = F.pad(x, self._pad)
        # Convolve along time back to original window length: (batch, 1, n_times).
        x = self.multiscale_conv(x)
        # Normalize across the window time axis: (batch, 1, n_times).
        x = self.norm(x)
        # Apply point-wise nonlinearity: (batch, 1, n_times).
        x = self.act(x)
        # Pool across time into a scalar branch weight: (batch, 1, 1).
        return self.pool(x)


class _MultiscaleTemporalStage(nn.Module):
    """Multi-scale Temporal Attention (``MultiscaleTemporalAttention`` in TorchEEG).

    Private because ``braindecode.modules`` provides no spatial-collapse +
    multi-kernel ``LayerNorm(n_times)`` temporal gating module.

    Steps:
    1. Permute ``(batch, n_chans, 1, n_times)`` to ``(batch, 1, n_chans, n_times)``
       and collapse channels via ``Conv2d(1, 1, (n_chans, 1))``:
       ``-> (batch, 1, 1, n_times)``.
    2. Squeeze spatial height and expand ``1 -> S_t`` temporal channels via
       ``Conv1d(1, S_t, 1)``: ``-> (batch, S_t, n_times)``.
    3. Split into ``S_t`` branches, gate each branch by its
       :class:`_MultiscaleTemporalScale` scalar weight, and sum:
       ``-> (batch, 1, n_times)``.
    4. Expand height and project ``1 -> n_chans`` via ``Conv2d(1, n_chans, 1)``:
       ``-> (batch, n_chans, 1, n_times)``.
    """

    def __init__(
        self,
        n_chans: int,
        n_times: int,
        temporal_kernels: tuple[int, ...],
        activation: type[nn.Module],
        layer_norm_eps: float,
    ) -> None:
        super().__init__()
        self.n_scales = len(temporal_kernels)
        self.spatio_conv = nn.Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=(n_chans, 1),
        )
        self.up_channel_conv = nn.Conv1d(
            in_channels=1,
            out_channels=self.n_scales,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.project_out = nn.Conv2d(
            in_channels=1,
            out_channels=n_chans,
            kernel_size=1,
            stride=1,
        )
        self.temporal_layers = nn.ModuleList(
            [
                _MultiscaleTemporalScale(
                    n_times=n_times,
                    kernel_size=k,
                    activation=activation,
                    layer_norm_eps=layer_norm_eps,
                )
                for k in temporal_kernels
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Swap channel and singleton height axes for spatial collapse: (batch, 1, n_chans, n_times).
        x = x.permute(0, 2, 1, 3)
        # Mix all n_chans electrodes into one temporal trace: (batch, 1, 1, n_times).
        x = self.spatio_conv(x)
        # Drop singleton electrode axis and expand to S_t scale channels: (batch, S_t, n_times).
        x = self.up_channel_conv(x.squeeze(2))
        # Split into S_t single-channel temporal branches: list of (batch, 1, n_times).
        branches = x.chunk(self.n_scales, dim=1)
        gated: list[torch.Tensor] = []
        for i, layer in enumerate(self.temporal_layers):
            branch = branches[i]
            # Multiply branch waveform by its pooled temporal gate: (batch, 1, n_times).
            gated.append(layer(branch) * branch)
        # Accumulate gated multi-scale waveforms left-to-right: (batch, 1, n_times).
        out = gated[0]
        for term in gated[1:]:
            out = out + term
        # Restore singleton spatial height and project back to n_chans: (batch, n_chans, 1, n_times).
        return self.project_out(out.unsqueeze(2))


class _TransposedChannelStage(nn.Module):
    """Transposed multi-head channel attention with MTA value refinement.

    Corresponds to ``ChannelAttention`` in TorchEEG; private because shared
    :class:`~braindecode.modules.MultiHeadAttention` and
    :class:`~braindecode.modules.TimmAttention` attend across sequence tokens
    rather than :math:`L_2`-normalized channel-subspace covariance with ``3x3``
    depthwise QKV convolutions and MTA value gating.

    Input shape: ``(batch, n_chans, 1, n_times)``.
    Output shape: ``(batch, n_chans, 1, n_times)``.
    """

    def __init__(
        self,
        n_chans: int,
        n_times: int,
        n_heads: int,
        bias: bool,
        dwconv_kernel_size: int,
        temporal_kernels: tuple[int, ...],
        activation: type[nn.Module],
        layer_norm_eps: float,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.temperature = nn.Parameter(torch.ones(n_heads, 1, 1))
        self.qkv = nn.Conv2d(n_chans, n_chans * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            n_chans * 3,
            n_chans * 3,
            kernel_size=dwconv_kernel_size,
            stride=1,
            padding=dwconv_kernel_size // 2,
            groups=n_chans * 3,
            bias=bias,
        )
        self.project_out = nn.Conv2d(n_chans, n_chans, kernel_size=1, bias=bias)
        self.multiscale_temporal_attention = _MultiscaleTemporalStage(
            n_chans=n_chans,
            n_times=n_times,
            temporal_kernels=temporal_kernels,
            activation=activation,
            layer_norm_eps=layer_norm_eps,
        )

    def reset_parameters(self) -> None:
        """Reset learnable per-head temperature scalars to ``1.0``."""
        nn.init.ones_(self.temperature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        head_chans = c // self.n_heads

        # Compute pointwise QKV and local depthwise 2D context: (batch, 3 * n_chans, 1, n_times).
        qkv = self.qkv_dwconv(self.qkv(x))
        # Split into query, key, and value tensors: each (batch, n_chans, 1, n_times).
        q, k, v = qkv.chunk(3, dim=1)
        # Refine value tensor across multiple temporal scales: (batch, n_chans, 1, n_times).
        v = self.multiscale_temporal_attention(v)

        # Group channels into n_heads subspaces: each (batch, n_heads, head_chans, n_times).
        q = q.reshape(b, self.n_heads, head_chans, h * w)
        k = k.reshape(b, self.n_heads, head_chans, h * w)
        v = v.reshape(b, self.n_heads, head_chans, h * w)

        # L2-normalize queries and keys along the temporal dimension: (batch, n_heads, head_chans, n_times).
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # Scaled cosine similarity across channels within each head: (batch, n_heads, head_chans, head_chans).
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        # Normalize channel attention weights per query row: (batch, n_heads, head_chans, head_chans).
        attn = attn.softmax(dim=-1)

        # Weight MTA-refined values and restore 4D channel layout: (batch, n_chans, 1, n_times).
        out = (attn @ v).reshape(b, c, h, w)
        # Mix heads via 1x1 output convolution: (batch, n_chans, 1, n_times).
        return self.project_out(out)


class _MultiscaleGlobalStage(nn.Module):
    """Multi-scale Global Attention with dilated 2D convolutions (MGA).

    Corresponds to ``MultiscaleGlobalAttention`` in TorchEEG; private because
    ``braindecode.modules`` has no multi-branch dilated 2D multiplicative
    self-gating residual module.

    Steps:
    1. ``BatchNorm2d(1)`` and ``Conv2d(1, S_g, 1)``:
       ``(batch, 1, n_chans, n_times) -> (batch, S_g, n_chans, n_times)``.
    2. Split into ``S_g`` branches, apply dilated same-padded ``Conv2d(1, 1, k_j, dilation=d_j)``
       and self-gate ``conv_j(y_j) * y_j``, then concatenate:
       ``-> (batch, S_g, n_chans, n_times)``.
    3. Element-wise multiply with the expanded map, project ``S_g -> 1`` via
       ``Conv2d(S_g, 1, 1)``, and add the input shortcut:
       ``-> (batch, 1, n_chans, n_times)``.
    """

    def __init__(
        self,
        global_kernels: tuple[int, ...],
        global_dilations: tuple[int, ...],
        batch_norm_eps: float,
    ) -> None:
        super().__init__()
        self.n_scales = len(global_kernels)
        # Preserve reference module construction order (down_channel, norm, convs, up_channel).
        self.down_channel = nn.Conv2d(self.n_scales, 1, kernel_size=1)
        self.norm = nn.BatchNorm2d(1, eps=batch_norm_eps)
        self.convs = nn.ModuleList()
        self._pads: list[tuple[int, int, int, int]] = []
        for k, d in zip(global_kernels, global_dilations):
            eff = d * (k - 1)
            pad_l = eff // 2
            pad_r = eff - pad_l
            if pad_l == pad_r:
                self.convs.append(
                    nn.Conv2d(1, 1, kernel_size=k, padding=pad_l, dilation=d)
                )
                self._pads.append((0, 0, 0, 0))
            else:
                self.convs.append(nn.Conv2d(1, 1, kernel_size=k, padding=0, dilation=d))
                self._pads.append((pad_l, pad_r, pad_l, pad_r))
        self.up_channel = nn.Conv2d(1, self.n_scales, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep unnormalized input for the residual shortcut: (batch, 1, n_chans, n_times).
        shortcut = x
        # Batch-normalize and expand to S_g channels: (batch, S_g, n_chans, n_times).
        expanded = self.up_channel(self.norm(x))
        # Split into S_g single-channel maps: list of (batch, 1, n_chans, n_times).
        branches = torch.chunk(expanded, self.n_scales, dim=1)

        attn_branches: list[torch.Tensor] = []
        for i, conv in enumerate(self.convs):
            yi = branches[i]
            pad = self._pads[i]
            yi_in = F.pad(yi, pad) if pad != (0, 0, 0, 0) else yi
            # Dilated 2D context multiplicatively gates its own branch: (batch, 1, n_chans, n_times).
            attn_branches.append(conv(yi_in) * yi)

        # Concatenate multi-scale gated maps across channels: (batch, S_g, n_chans, n_times).
        attn = torch.cat(attn_branches, dim=1)
        # Modulate expanded representation, project back to 1 channel, and add shortcut: (batch, 1, n_chans, n_times).
        return self.down_channel(expanded * attn) + shortcut


class _SpatiotemporalConvolution(nn.Module):
    """Two-stage spatiotemporal 2D convolution and global average pooling (STC).

    Steps:
    1. Temporal ``Conv2d(1, st_channels, (1, st_kernel_size))``,
       ``BatchNorm2d(st_channels)``, and activation:
       ``(batch, 1, n_chans, n_times) -> (batch, st_channels, n_chans, n_times - st_kernel_size + 1)``.
    2. Spatial ``Conv2d(st_channels, st_channels, (n_chans, 1))``,
       ``BatchNorm2d(st_channels)``, and activation:
       ``-> (batch, st_channels, 1, n_times - st_kernel_size + 1)``.
    3. ``AdaptiveAvgPool2d(1)``: ``-> (batch, st_channels, 1, 1)``.
    """

    def __init__(
        self,
        n_chans: int,
        st_channels: int,
        st_kernel_size: int,
        activation: type[nn.Module],
        batch_norm_eps: float,
    ) -> None:
        super().__init__()
        self.temporal_convolution = nn.Sequential(
            nn.Conv2d(1, st_channels, kernel_size=(1, st_kernel_size), stride=1),
            nn.BatchNorm2d(st_channels, eps=batch_norm_eps),
            activation(),
        )
        self.spatio_convolution = nn.Sequential(
            nn.Conv2d(st_channels, st_channels, kernel_size=(n_chans, 1), stride=1),
            nn.BatchNorm2d(st_channels, eps=batch_norm_eps),
            activation(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Local temporal filtering across adjacent samples: (batch, st_channels, n_chans, n_times - k_st + 1).
        x = self.temporal_convolution(x)
        # Full-montage spatial filtering across all n_chans electrodes: (batch, st_channels, 1, n_times - k_st + 1).
        x = self.spatio_convolution(x)
        # Global average pooling over remaining time steps: (batch, st_channels, 1, 1).
        return self.pool(x)
