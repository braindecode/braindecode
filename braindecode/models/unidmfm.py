# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Uni-DMFM universal dynamic multi-scale foundation model for EEG."""

from __future__ import annotations

from typing import Annotated, Literal

import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import (
    check_n_chans,
    pad_or_crop_to_patches,
    patch_count,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    check_bounds,
    check_divisible,
    check_same_length,
)
from braindecode.modules import DropPath


class UniDMFM(EEGModuleMixin, nn.Module):
    r"""UniDMFM from Chen et al (2026) [chen2026unidmfm]_.

    :bdg-danger:`Foundation Model` :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    :Application: General
    :Modality: EEG
    :Task: Prediction, Embedding
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``UniDMFM(n_chans=22, n_outputs=4, n_times=400, sfreq=200.0)``

    .. figure:: ../_static/model/unidmfm_arch.png
       :align: center
       :alt: UniDMFM Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of **Uni-DMFM** (*Universal Dynamic
    Multi-Scale Foundation Model for EEG Representation Learning*) from
    Chen et al. (*Pattern Recognition*, 2026) [chen2026unidmfm]_. The backbone
    was designed for TUEG-scale EEG pretraining at 200 Hz with 1-second
    (200-sample) patches and adapts to downstream EEG classification and
    regression tasks through a linear readout head.

    .. rubric:: Architecture Overview

    ``UniDMFM`` splits each EEG channel into non-overlapping temporal patches,
    encodes every patch through parallel short-, medium-, and long-kernel
    temporal convolutions pooled to a common length, adds factorized channel
    and patch positional embeddings, contextualizes tokens across ``n_layers``
    dynamic factorized temporal-and-spatial attention stages, and projects the
    resulting spatio-temporal grid to ``n_outputs``. With :math:`B` the batch
    size, :math:`C` = ``n_chans``, :math:`P` patches of length :math:`Q` =
    ``patch_size``, and :math:`D` = ``embed_dim``::

        x (B, C, n_times)
          -> pad/crop to P * Q and reshape          -> (B, C, P, Q)
          -> patch_tokenizer:
               3 parallel Conv2d(1, F, (1, k_i), stride=(1, s_i)) + GroupNorm + act
               -> AdaptiveAvgPool1d(scale_pool_bins) -> concat -> Linear -> (B, C, P, D)
               -> + channel_pos_emb[:, :C] + patch_pos_emb[:, :, :P]
          -> stages[0..n_layers-1]:
               1. Temporal MHA: Q = LayerNorm(h), K = h, V = h over P tokens + DropPath
               2. Grouped spatial MHA (channel groups of size group_size):
                    (Q_s, K_s, V_s) = Linear(h_g) -> shared temporal_attn -> Linear
                    -> concat groups -> Post-LayerNorm(h + DropPath(h_s))
               3. Pre-LayerNorm FFN + DropPath      -> (B, C, P, D)   [return_features]
          -> flatten (B, C * P * D) or mean (B, D)
          -> final_layer                            -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``UniDMFM.patch_tokenizer`` **(Multi-Scale Temporal Patch Tokenizer)**

      - *Operations:* Applies parallel 2-D temporal convolutions
        ``Conv2d(1, scale_channels, (1, k_i), stride=(1, s_i), padding=(0, k_i // 2))``
        with :class:`torch.nn.GroupNorm` and ``activation`` across the
        ``scale_kernels`` / ``scale_strides`` branches (default kernels
        ``(15, 49, 101)`` with strides ``(5, 25, 50)``), pools each branch to
        ``scale_pool_bins`` bins via :class:`torch.nn.AdaptiveAvgPool1d`,
        concatenates all scales, projects to ``embed_dim``, and adds learned
        ``channel_pos_emb[:, :C]`` and ``patch_pos_emb[:, :, :P]``.
      - *Role:* Extracts multi-resolution local waveform features from each
        patch while preserving factorized electrode and patch identities.

    - ``UniDMFM.stages`` **(Dynamic Factorized Attention Stages)**

      - *Operations:* Each :class:`_FactorizedStage` runs three residual
        sub-layers with linearly spaced :class:`~braindecode.modules.DropPath`:
        (1) temporal multi-head attention across the ``P`` patches of each
        channel using an asymmetric query pre-norm
        :math:`\mathrm{MHA}(\mathrm{LN}_t(h), h, h)`;
        (2) dynamic grouped spatial attention partitioning the ``C`` channels
        into contiguous groups of at most ``group_size`` electrodes, projecting
        each group with ``spatial_proj`` into ``(Q_s, K_s, V_s)``, **reusing
        the stage's** ``temporal_attn`` **weights**, projecting back with
        ``spatial_out``, and applying a post-norm residual
        :math:`\mathrm{LN}_s(h + \mathrm{DropPath}(h_s))`; and
        (3) a pre-norm feed-forward network
        ``Linear(D, hidden) -> activation -> Dropout(drop_prob) -> Linear(hidden, D)``.
      - *Role:* Captures long-range temporal dynamics per channel and local
        cross-channel dependencies without quadratic all-to-all channel-time
        attention or duplicate spatial attention parameters.

    - ``UniDMFM.final_layer`` **(Downstream Linear Head)**

      - *Operations:* Flattens all ``C * P`` token embeddings to
        ``(B, C * P * D)`` when ``pooling="flatten"`` (matching the downstream
        linear classifier in [chen2026unidmfm]_) or averages over channels and
        patches to ``(B, D)`` when ``pooling="mean"``, followed by a single
        :class:`torch.nn.Linear` to ``n_outputs``.
      - *Role:* Maps spatio-temporal encoder representations to task logits or
        regression targets.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Multi-scale strided convolutions inside each ``patch_size``
      window capture fine-to-coarse waveform patterns, followed by per-channel
      multi-head self-attention across all ``P`` temporal patches with learned
      ``patch_pos_emb``.
    - **Spatial:** Channels are indexed by learned ``channel_pos_emb`` (up to
      ``max_channels`` slots) and mixed within contiguous channel groups of
      size ``group_size`` using the stage's shared attention projections.
    - **Spectral:** Parallel short, medium, and long temporal kernels
      (default 15, 49, and 101 samples — 75 ms, 245 ms, and 505 ms at 200 Hz)
      act as a learned multi-band time-domain filterbank inside each patch.

    .. rubric:: Additional Mechanisms

    - **Stochastic depth:** Drop-path rates increase linearly from ``0`` at
      stage ``0`` to ``drop_path_rate`` at stage ``n_layers - 1``.
    - **Non-divisible windows:** Controlled by ``on_non_divisible``
      (``"pad"``, ``"crop"``, or ``"error"``) via
      :func:`~braindecode.functional.pad_or_crop_to_patches`.
    - **Scope:** This class implements the downstream encoder and linear head
      only; the pretraining time/STFT reconstruction and contrastive heads are
      not included, and ``ch_mask`` is not accepted.

    Parameters
    ----------
    patch_size : int, default=200
        Samples per non-overlapping temporal patch (1.0 s at 200 Hz in
        [chen2026unidmfm]_).
    embed_dim : int, default=384
        Token embedding width (``d_model=384`` in the reference). Must be
        divisible by ``n_heads``.
    n_heads : int, default=12
        Number of attention heads shared by temporal and grouped spatial
        attention in each stage (``nhead=12`` in the reference).
    n_layers : int, default=12
        Number of dynamic factorized attention stages (``num_layers=12`` in
        the reference).
    group_size : int, default=4
        Maximum number of contiguous channels per spatial attention group
        (``group_size=4`` in the reference).
    mlp_ratio : float, default=4.0
        Hidden-width multiplier for each stage's feed-forward network
        (``d_model * 4`` in the reference).
    scale_kernels : tuple of int, default=(15, 49, 101)
        Odd temporal convolution kernel sizes for the parallel multi-scale
        patch-embedding branches.
    scale_strides : tuple of int, default=(5, 25, 50)
        Temporal convolution strides matching ``scale_kernels`` in length.
    scale_channels : int, default=16
        Number of output feature maps per multi-scale convolution branch
        (``out_channels=16`` in the reference). Must be divisible by
        ``scale_norm_groups``.
    scale_norm_groups : int, default=4
        Number of :class:`torch.nn.GroupNorm` groups in each multi-scale
        branch.
    scale_pool_bins : int, default=20
        Output length of :class:`torch.nn.AdaptiveAvgPool1d` applied to each
        multi-scale branch before concatenation and linear projection.
    max_channels : int, default=256
        Number of learned channel positional embedding slots
        (``max_channels=256`` in the reference). Must be ``>= n_chans``.
    max_patches : int, default=100
        Number of learned temporal patch positional embedding slots
        (``max_patches=100`` in the reference). Must be ``>= n_patches``.
    drop_prob : float, default=0.1
        Dropout probability inside each stage's feed-forward network.
    drop_path_rate : float, default=0.1
        Maximum stochastic-depth rate at the deepest stage (linearly spaced
        from ``0.0`` to ``drop_path_rate`` across ``n_layers``).
    norm_eps : float, default=1e-5
        Numerical epsilon for :class:`torch.nn.GroupNorm` and
        :class:`torch.nn.LayerNorm`.
    init_std : float, default=1.0
        Standard deviation of the normal initialization for
        ``channel_pos_emb`` and ``patch_pos_emb``.
    pooling : {"flatten", "mean"}, default="flatten"
        Token aggregation before ``final_layer``: ``"flatten"`` concatenates
        all ``(C, P, D)`` tokens as in the reference fine-tuning head, while
        ``"mean"`` averages across channels and patches.
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How to handle ``n_times`` not divisible by ``patch_size``.
    activation : type[nn.Module], default=nn.GELU
        Activation class used in the multi-scale patch branches and stage
        feed-forward networks.
    channel_strategy : str, default="native"
        How another montage reaches the encoder; see
        :class:`~braindecode.models.base.EEGModuleMixin`.
    channel_strategy_kwargs : dict or None, default=None
        Options forwarded to ``channel_strategy``.

    References
    ----------
    .. [chen2026unidmfm] Chen, W., Li, Y., Tan, J., Xue, X., & Zhao, Z.
       (2026). Uni-DMFM: A universal dynamic multi-scale foundation model for
       EEG representation learning. Pattern Recognition, 180, 114221.
       https://doi.org/10.1016/j.patcog.2026.114221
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
        patch_size: PositiveInt = 200,
        embed_dim: PositiveInt = 384,
        n_heads: PositiveInt = 12,
        n_layers: PositiveInt = 12,
        group_size: PositiveInt = 4,
        mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 4.0,
        scale_kernels: tuple[OddInt, ...] = (15, 49, 101),
        scale_strides: tuple[PositiveInt, ...] = (5, 25, 50),
        scale_channels: PositiveInt = 16,
        scale_norm_groups: PositiveInt = 4,
        scale_pool_bins: PositiveInt = 20,
        max_channels: PositiveInt = 256,
        max_patches: PositiveInt = 100,
        drop_prob: Probability = 0.1,
        drop_path_rate: Probability = 0.1,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        init_std: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 1.0,
        pooling: Literal["flatten", "mean"] = "flatten",
        on_non_divisible: Literal["pad", "crop", "error"] = "pad",
        activation: type[nn.Module] = nn.GELU,
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
    ) -> None:
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
            channel_strategy=channel_strategy,
            channel_strategy_kwargs=channel_strategy_kwargs,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq

        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )
        if len(scale_kernels) == 0:
            raise ValueError("scale_kernels must contain at least one kernel size.")
        check_same_length(scale_kernels=scale_kernels, scale_strides=scale_strides)
        check_divisible(
            scale_channels=scale_channels, scale_norm_groups=scale_norm_groups
        )
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)

        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.group_size = int(group_size)
        self.mlp_ratio = float(mlp_ratio)
        self.scale_kernels = tuple(int(k) for k in scale_kernels)
        self.scale_strides = tuple(int(s) for s in scale_strides)
        self.scale_channels = int(scale_channels)
        self.scale_norm_groups = int(scale_norm_groups)
        self.scale_pool_bins = int(scale_pool_bins)
        self.max_channels = int(max_channels)
        self.max_patches = int(max_patches)
        self.drop_prob = float(drop_prob)
        self.drop_path_rate = float(drop_path_rate)
        self.norm_eps = float(norm_eps)
        self.init_std = float(init_std)
        self.pooling = pooling
        self.on_non_divisible = on_non_divisible
        self.activation = activation

        # Closed-form patch count and positional-slot bounds checks
        self.n_patches = patch_count(
            self.n_times, self.patch_size, self.on_non_divisible
        )
        check_bounds(n_chans=self.n_chans, max_channels=self.max_channels)
        check_bounds(n_patches=self.n_patches, max_patches=self.max_patches)

        self.patch_tokenizer = _MultiScaleStem(
            embed_dim=self.embed_dim,
            scale_kernels=self.scale_kernels,
            scale_strides=self.scale_strides,
            scale_channels=self.scale_channels,
            scale_norm_groups=self.scale_norm_groups,
            scale_pool_bins=self.scale_pool_bins,
            max_channels=self.max_channels,
            max_patches=self.max_patches,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )

        # Pure-Python linear stochastic-depth schedule (meta-device safe)
        drop_path_rates = (
            [0.0]
            if self.n_layers == 1
            else [
                self.drop_path_rate * idx / (self.n_layers - 1)
                for idx in range(self.n_layers)
            ]
        )
        self.stages = nn.ModuleList(
            [
                _FactorizedStage(
                    embed_dim=self.embed_dim,
                    n_heads=self.n_heads,
                    group_size=self.group_size,
                    mlp_ratio=self.mlp_ratio,
                    drop_prob=self.drop_prob,
                    drop_path_prob=dpr,
                    norm_eps=self.norm_eps,
                    activation=self.activation,
                )
                for dpr in drop_path_rates
            ]
        )

        head_in_dim = (
            self.embed_dim
            if self.pooling == "mean"
            else self.n_chans * self.n_patches * self.embed_dim
        )
        self.final_layer = nn.Linear(head_in_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset submodule parameters and draw positional embeddings."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        nn.init.normal_(
            self.patch_tokenizer.channel_pos_emb, mean=0.0, std=self.init_std
        )
        nn.init.normal_(self.patch_tokenizer.patch_pos_emb, mean=0.0, std=self.init_std)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Encode EEG windows with ``UniDMFM`` and project to task outputs.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": tokens, "cls_token": None}``
            with ``tokens`` of shape ``(batch, n_chans, n_patches, embed_dim)``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits ``(batch, n_outputs)``, or the feature dictionary when
            ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"UniDMFM expects 3-D input (batch, n_chans, n_times), "
                f"got ndim={x.ndim}."
            )
        check_n_chans(x, self.n_chans, "UniDMFM")
        # Pad or crop time axis to an integer multiple of patch_size: (B, C, P * Q)
        x = pad_or_crop_to_patches(x, self.patch_size, self.on_non_divisible)
        batch_size, n_chans, total_times = x.shape
        n_patches = total_times // self.patch_size
        if n_patches > self.max_patches:
            raise ValueError(
                f"UniDMFM received {n_patches} patches, exceeding "
                f"max_patches ({self.max_patches})."
            )

        # Cut each channel into non-overlapping patches: (B, C, P, patch_size)
        patches = x.reshape(batch_size, n_chans, n_patches, self.patch_size)
        # Multi-scale temporal CNN tokenization + positional embeddings: (B, C, P, D)
        tokens = self.patch_tokenizer(patches)
        # Dynamic factorized temporal + grouped spatial attention stages: (B, C, P, D)
        for stage in self.stages:
            tokens = stage(tokens)

        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": tokens,
                "cls_token": None,
            }
            return out

        # Aggregate spatio-temporal tokens and project to outputs: (B, n_outputs)
        if self.pooling == "mean":
            pooled = tokens.mean(dim=(1, 2))
        else:
            pooled = tokens.flatten(1)
        return self.final_layer(pooled)


class _MultiScaleStem(nn.Module):
    """Multi-scale 2-D temporal convolutional patch tokenizer with factorized positions.

    Steps: reshape ``(B, C, P, Q)`` to ``(B, 1, C * P, Q)`` -> run parallel
    ``Conv2d(1, F, (1, k_i), stride=(1, s_i), padding=(0, k_i // 2)) + GroupNorm +
    activation`` branches -> ``AdaptiveAvgPool1d(scale_pool_bins)`` per branch ->
    concatenate across scales -> ``Linear(n_scales * F * bins, D)`` -> reshape to
    ``(B, C, P, D)`` -> add ``channel_pos_emb[:, :C]`` and ``patch_pos_emb[:, :, :P]``.
    Input shape: ``(batch, n_chans, n_patches, patch_size)``.
    Output shape: ``(batch, n_chans, n_patches, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        scale_kernels: tuple[int, ...],
        scale_strides: tuple[int, ...],
        scale_channels: int,
        scale_norm_groups: int,
        scale_pool_bins: int,
        max_channels: int,
        max_patches: int,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.scale_channels = scale_channels
        self.branch_flat_dim = scale_channels * scale_pool_bins
        self.scale_branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        1,
                        scale_channels,
                        kernel_size=(1, kernel),
                        stride=(1, stride),
                        padding=(0, kernel // 2),
                    ),
                    nn.GroupNorm(scale_norm_groups, scale_channels, eps=norm_eps),
                    activation(),
                )
                for kernel, stride in zip(scale_kernels, scale_strides)
            ]
        )
        self.pool = nn.AdaptiveAvgPool1d(scale_pool_bins)
        self.proj_in = nn.Linear(
            len(scale_kernels) * self.branch_flat_dim,
            embed_dim,
        )
        self.channel_pos_emb = nn.Parameter(torch.empty(1, max_channels, 1, embed_dim))
        self.patch_pos_emb = nn.Parameter(torch.empty(1, 1, max_patches, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_chans, n_patches, patch_size = x.shape
        n_tokens = batch_size * n_chans * n_patches
        # Merge channel and patch axes as Conv2d height: (B, 1, C * P, patch_size)
        x4d = x.reshape(batch_size, n_chans * n_patches, patch_size).unsqueeze(1)
        # Extract and pool each temporal scale branch: n_scales x (B * C * P, F * bins)
        pooled: list[torch.Tensor] = []
        for branch in self.scale_branches:
            feat = branch(x4d)
            feat = feat.permute(0, 2, 1, 3).reshape(
                n_tokens, self.scale_channels, feat.shape[3]
            )
            pooled.append(self.pool(feat).reshape(n_tokens, self.branch_flat_dim))
        # Concatenate scales, project to embed_dim, and add factorized positions: (B, C, P, D)
        tokens = self.proj_in(torch.cat(pooled, dim=1)).reshape(
            batch_size, n_chans, n_patches, self.embed_dim
        )
        channel_pos = self.channel_pos_emb[:, :n_chans, :, :]
        patch_pos = self.patch_pos_emb[:, :, :n_patches, :]
        return tokens + channel_pos + patch_pos


class _FactorizedStage(nn.Module):
    """Dynamic factorized temporal and grouped spatial attention stage.

    Steps: (1) per-channel temporal attention with query pre-norm
    ``MHA(LayerNorm(h), h, h)`` + DropPath residual; (2) contiguous channel
    grouping of size ``group_size`` with ``spatial_proj`` -> shared
    ``temporal_attn(q, k, v)`` -> ``spatial_out`` -> post-norm residual
    ``LayerNorm(h + DropPath(h_s))``; (3) pre-norm FFN + DropPath residual.
    Input shape: ``(batch, n_chans, n_patches, embed_dim)``.
    Output shape: ``(batch, n_chans, n_patches, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        group_size: int,
        mlp_ratio: float,
        drop_prob: float,
        drop_path_prob: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.group_size = group_size
        self.temporal_attn = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.norm_temporal = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.spatial_proj = nn.Linear(embed_dim, embed_dim * 3)
        self.spatial_out = nn.Linear(embed_dim, embed_dim)
        self.norm_spatial = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.norm_ffn = nn.LayerNorm(embed_dim, eps=norm_eps)
        ffn_hidden = max(1, int(round(embed_dim * mlp_ratio)))
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_hidden),
            activation(),
            nn.Dropout(drop_prob),
            nn.Linear(ffn_hidden, embed_dim),
        )
        self.drop_path = (
            DropPath(drop_path_prob) if drop_path_prob > 0.0 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_chans, n_patches, dim = x.shape
        # Per-channel temporal attention (query pre-norm, un-normalized K/V): (B * C, P, D)
        temporal_in = x.reshape(batch_size * n_chans, n_patches, dim)
        temporal_attn_out, _ = self.temporal_attn(
            self.norm_temporal(temporal_in),
            temporal_in,
            temporal_in,
        )
        spatial_in = (temporal_in + self.drop_path(temporal_attn_out)).reshape(
            batch_size, n_chans, n_patches, dim
        )

        # Grouped spatial attention reusing temporal_attn across channel groups: (B, C, P, D)
        spatial_groups: list[torch.Tensor] = []
        num_groups = (n_chans + self.group_size - 1) // self.group_size
        for group_idx in range(num_groups):
            start = group_idx * self.group_size
            end = min(start + self.group_size, n_chans)
            group_chans = end - start
            group_feat = (
                spatial_in[:, start:end, :, :]
                .permute(0, 2, 1, 3)
                .reshape(batch_size * n_patches, group_chans, dim)
            )
            q, k, v = self.spatial_proj(group_feat).chunk(3, dim=-1)
            group_attn, _ = self.temporal_attn(q, k, v)
            group_out = (
                self.spatial_out(group_attn)
                .reshape(batch_size, n_patches, group_chans, dim)
                .permute(0, 2, 1, 3)
            )
            spatial_groups.append(group_out)
        spatial_mixed = torch.cat(spatial_groups, dim=1)
        # Post-norm spatial residual: (B, C, P, D)
        spatial_out = self.norm_spatial(spatial_in + self.drop_path(spatial_mixed))
        # Pre-norm feed-forward residual: (B, C, P, D)
        return spatial_out + self.drop_path(self.ffn(self.norm_ffn(spatial_out)))
