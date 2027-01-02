# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""DBConformer dual-branch temporal-spatial convolutional transformer for EEG."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Annotated

import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    Sizes,
    _disable_batch_norm_training_if_batch_size_one,
    check_bounds,
    check_divisible,
    check_n_chans,
    check_same_length,
)
from braindecode.modules import LearnedPositionalEncoding, PreNormBlock, TimmMlp


class DBConformer(EEGModuleMixin, nn.Module):
    r"""DBConformer from Wang et al (2026) [wang2026dbconformer]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-warning:`Interpretability`

    :Application: Motor Imagery, Epilepsy
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 250 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``DBConformer(n_chans=22, n_outputs=4, n_times=250, sfreq=250.0)``

    .. figure:: ../_static/model/dbconformer_arch.png
       :align: center
       :alt: DBConformer Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of **DBConformer** (*Dual-Branch
    Convolutional Transformer for EEG Decoding*) from Wang et al.
    (*IEEE Journal of Biomedical and Health Informatics*, 2026)
    [wang2026dbconformer]_.

    .. rubric:: Architecture Overview

    ``DBConformer`` processes raw multi-channel EEG through two parallel
    convolutional-transformer branches — a temporal **T-Conformer** over patch
    tokens and a spatial **S-Conformer** over electrode tokens — followed by
    lightweight channel-attention pooling and a classifier head::

        (batch, n_chans, n_times)
          ├──> temporal_stem (1x1 spatial Conv1d+BN -> radix multi-scale depthwise
          │      temporal Conv1d+BN summed + GELU -> AvgPool1d(patch_size) + Dropout)
          │      -> (batch, n_patches, embed_dim) + temporal_pos_emb
          │      -> temporal_blocks (temporal_depth PreNorm Transformer blocks)
          │      -> mean over patches -> x_t: (batch, embed_dim)
          │
          └──> spatial_stem (per-channel Conv1d + ELU + time-mean -> Linear)
                 -> (batch, n_chans, embed_dim) + spatial_pos_emb
                 -> spatial_blocks (spatial_depth PreNorm Transformer blocks)
                 -> channel_attn_pool (Linear -> Tanh -> Linear -> Softmax sum)
                 -> x_s: (batch, embed_dim)
          │
          └──> concat [x_t, x_s] -> head_mlp -> final_layer -> (batch, n_outputs)

    .. rubric:: Macro Components

    - ``DBConformer.temporal_stem`` and ``DBConformer.temporal_blocks``
      **(Temporal Conformer — T-Conformer)**

      - *Operations:* Projects ``n_chans`` electrodes to ``embed_dim * radix``
        channels with a :math:`1 \times 1` convolution +
        :class:`torch.nn.BatchNorm1d`, applies ``radix`` dyadic depthwise 1-D
        temporal convolutions (odd kernels ``k_r = max(3, (temporal_kernel_size
        // 2**r) | 1)``), sums their batch-normalized responses through
        ``stem_activation``, downsamples along time by non-overlapping
        :class:`torch.nn.AvgPool1d` of width ``patch_size``, adds
        :class:`~braindecode.modules.LearnedPositionalEncoding`, and runs
        ``temporal_depth`` :class:`~braindecode.modules.PreNormBlock` stages
        before averaging across patches.
      - *Role:* Models multi-scale oscillatory dynamics and long-range temporal
        dependencies across the trial window.

    - ``DBConformer.spatial_stem``, ``DBConformer.spatial_blocks``, and
      ``DBConformer.channel_attn_pool`` **(Spatial Conformer — S-Conformer)**

      - *Operations:* Compresses each electrode's waveform independently with a
        strided 1-D convolution, ``head_activation``, global temporal mean
        pooling, and a linear projection to ``embed_dim``; adds learned channel
        positional encodings; applies ``spatial_depth`` pre-norm self-attention
        blocks treating the ``n_chans`` electrodes as tokens; and aggregates
        electrode tokens with a two-layer ``Tanh`` attention pool (or uniform
        mean when ``use_channel_attention=False``).
      - *Role:* Captures inter-electrode coupling and assigns interpretable
        data-driven importance weights to each EEG sensor.

    - ``DBConformer.head_mlp`` and ``DBConformer.final_layer``
      **(Classification Readout)**

      - *Operations:* Stacks ``len(head_hidden_dims)`` ``Linear ->
        head_activation -> Dropout`` stages on the ``2 * embed_dim`` fused
        representation before ``final_layer`` (:class:`torch.nn.Linear` to
        ``n_outputs``).
      - *Role:* Maps joint spatio-temporal features to class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Non-overlapping ``patch_size`` average-pooled tokens with
      learned temporal positional embeddings and ``temporal_depth`` global
      self-attention layers.
    - **Spatial:** Both a linear spatial filter in ``temporal_stem`` and explicit
      electrode-as-token self-attention in ``spatial_blocks`` refined by
      softmax channel-attention pooling.
    - **Spectral:** Multi-scale dyadic depthwise temporal filters of lengths
      ``temporal_kernel_size, temporal_kernel_size // 2, ...`` summed prior to
      ``GELU`` activation.

    .. rubric:: Additional Mechanisms

    - **Attention scaling:** Following [wang2026dbconformer]_, self-attention
      scores in both branches are scaled by :math:`\text{embed\_dim}^{-1/2}`.
    - **Dataset-agnostic patching:** Non-overlapping ``AvgPool1d(patch_size,
      stride=patch_size)`` naturally ignores any trailing remainder sample
      (such as 1001-sample trials at ``patch_size=125``) without dataset-name
      conditionals.

    Parameters
    ----------
    embed_dim : int, default=40
        Token embedding width of both T-Conformer and S-Conformer branches
        (``emb_size=40`` in [wang2026dbconformer]_). Must be divisible by
        ``n_heads``.
    n_heads : int, default=8
        Number of attention heads in both transformer encoders; must divide
        ``embed_dim``.
    temporal_depth : int, default=4
        Number of pre-norm transformer blocks in T-Conformer.
    spatial_depth : int, default=4
        Number of pre-norm transformer blocks in S-Conformer.
    mlp_ratio : float, default=4.0
        Expansion factor of the transformer FFN hidden layer
        (``forward_expansion=4``).
    radix : int, default=2
        Number of dyadic depthwise temporal filter branches in
        ``temporal_stem``.
    temporal_kernel_size : int, default=63
        Odd kernel size of the widest depthwise temporal filter in
        ``temporal_stem`` (``63`` in [wang2026dbconformer]_).
    patch_size : int, default=125
        Temporal pooling kernel and stride producing ``n_times // patch_size``
        temporal tokens (``125`` in [wang2026dbconformer]_).
    spatial_conv_channels : int, default=32
        Hidden channel count of the per-electrode 1-D convolution in
        ``spatial_stem``.
    spatial_kernel_size : int, default=25
        Odd kernel size of the per-electrode 1-D convolution in
        ``spatial_stem`` (``25`` in [wang2026dbconformer]_).
    spatial_stride : int, default=5
        Stride of the per-electrode 1-D convolution in ``spatial_stem``.
    use_pos_emb : bool, default=True
        Add learned temporal and spatial positional embeddings before each
        transformer stack.
    use_channel_attention : bool, default=True
        Aggregate spatial electrode tokens via learned ``Tanh`` softmax
        attention weights rather than uniform mean pooling.
    head_hidden_dims : sequence of int, default=(64, 32)
        Hidden layer widths of the MLP readout before ``final_layer``.
    head_drop_probs : sequence of float, default=(0.5, 0.3)
        Dropout probabilities after each hidden layer in ``head_mlp``; must
        match ``len(head_hidden_dims)``.
    drop_prob : float, default=0.5
        Dropout probability in ``temporal_stem`` and the transformer attention
        and FFN sub-layers.
    norm_eps : float, default=1e-5
        Numerical epsilon for :class:`torch.nn.LayerNorm` and
        :class:`torch.nn.BatchNorm1d`.
    init_std : float, default=0.01
        Truncated-normal standard deviation for ``temporal_stem`` weights.
    stem_activation : type[nn.Module], default=nn.GELU
        Activation class in ``temporal_stem`` and transformer FFNs.
    activation : type[nn.Module], default=nn.ELU
        Activation class in ``spatial_stem`` and ``head_mlp``.

    References
    ----------
    .. [wang2026dbconformer] Wang, Z., Wang, H., Jia, T., He, X., Li, S., &
       Wu, D. (2026). DBConformer: Dual-Branch Convolutional Transformer for
       EEG Decoding. IEEE Journal of Biomedical and Health Informatics,
       30(5), 4134-4147. https://doi.org/10.1109/JBHI.2025.3622725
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
        embed_dim: PositiveInt = 40,
        n_heads: PositiveInt = 8,
        temporal_depth: PositiveInt = 4,
        spatial_depth: PositiveInt = 4,
        mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 4.0,
        radix: PositiveInt = 2,
        temporal_kernel_size: OddInt = 63,
        patch_size: PositiveInt = 125,
        spatial_conv_channels: PositiveInt = 32,
        spatial_kernel_size: OddInt = 25,
        spatial_stride: PositiveInt = 5,
        use_pos_emb: bool = True,
        use_channel_attention: bool = True,
        head_hidden_dims: Sizes = (64, 32),
        head_drop_probs: Sequence[Probability] = (0.5, 0.3),
        drop_prob: Probability = 0.5,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        init_std: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.01,
        stem_activation: type[nn.Module] = nn.GELU,
        activation: type[nn.Module] = nn.ELU,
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
            ("stem_activation", stem_activation),
        ):
            if not isinstance(act_cls, type) or not issubclass(act_cls, nn.Module):
                raise ValueError(
                    f"{name} must be an nn.Module subclass, got {act_cls!r}."
                )
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        check_bounds(patch_size=patch_size, n_times=self.n_times)
        check_same_length(
            head_hidden_dims=head_hidden_dims,
            head_drop_probs=head_drop_probs,
        )

        self.embed_dim = int(embed_dim)
        self.n_heads = int(n_heads)
        self.temporal_depth = int(temporal_depth)
        self.spatial_depth = int(spatial_depth)
        self.mlp_ratio = float(mlp_ratio)
        self.radix = int(radix)
        self.temporal_kernel_size = int(temporal_kernel_size)
        self.patch_size = int(patch_size)
        self.n_patches = self.n_times // self.patch_size
        self.spatial_conv_channels = int(spatial_conv_channels)
        self.spatial_kernel_size = int(spatial_kernel_size)
        self.spatial_stride = int(spatial_stride)
        self.use_pos_emb = bool(use_pos_emb)
        self.use_channel_attention = bool(use_channel_attention)
        self.head_hidden_dims = tuple(int(d) for d in head_hidden_dims)
        self.head_drop_probs = tuple(float(p) for p in head_drop_probs)
        self.drop_prob = float(drop_prob)
        self.norm_eps = float(norm_eps)
        self.init_std = float(init_std)
        self.stem_activation = stem_activation
        self.activation = activation

        self.temporal_stem = _MultiScaleTemporalStem(
            in_channels=self.n_chans,
            embed_dim=self.embed_dim,
            radix=self.radix,
            kernel_size=self.temporal_kernel_size,
            patch_size=self.patch_size,
            drop_prob=self.drop_prob,
            norm_eps=self.norm_eps,
            activation=self.stem_activation,
        )
        self.spatial_stem = _PerChannelSpatialStem(
            hidden_channels=self.spatial_conv_channels,
            embed_dim=self.embed_dim,
            kernel_size=self.spatial_kernel_size,
            stride=self.spatial_stride,
            activation=self.activation,
        )

        if self.use_pos_emb:
            self.temporal_pos_emb: nn.Module = LearnedPositionalEncoding(
                self.n_patches, self.embed_dim, drop_prob=0.0
            )
            self.spatial_pos_emb: nn.Module = LearnedPositionalEncoding(
                self.n_chans, self.embed_dim, drop_prob=0.0
            )
        else:
            self.temporal_pos_emb = nn.Identity()
            self.spatial_pos_emb = nn.Identity()

        mlp_hidden = max(1, int(round(self.embed_dim * self.mlp_ratio)))
        norm_layer = partial(nn.LayerNorm, eps=self.norm_eps)
        self.temporal_blocks = nn.ModuleList(
            [
                PreNormBlock(
                    dim=self.embed_dim,
                    attn=_EmbedScaledSelfMixer(
                        dim=self.embed_dim,
                        n_heads=self.n_heads,
                        drop_prob=self.drop_prob,
                    ),
                    mlp=TimmMlp(
                        in_features=self.embed_dim,
                        hidden_features=mlp_hidden,
                        act_layer=self.stem_activation,
                        drop=self.drop_prob,
                    ),
                    norm_layer=norm_layer,
                )
                for _ in range(self.temporal_depth)
            ]
        )
        self.spatial_blocks = nn.ModuleList(
            [
                PreNormBlock(
                    dim=self.embed_dim,
                    attn=_EmbedScaledSelfMixer(
                        dim=self.embed_dim,
                        n_heads=self.n_heads,
                        drop_prob=self.drop_prob,
                    ),
                    mlp=TimmMlp(
                        in_features=self.embed_dim,
                        hidden_features=mlp_hidden,
                        act_layer=self.stem_activation,
                        drop=self.drop_prob,
                    ),
                    norm_layer=norm_layer,
                )
                for _ in range(self.spatial_depth)
            ]
        )

        if self.use_channel_attention:
            self.channel_attn_pool: nn.Module | None = nn.Sequential(
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.Tanh(),
                nn.Linear(self.embed_dim, 1),
            )
        else:
            self.channel_attn_pool = None

        head_layers: list[nn.Module] = []
        in_features = 2 * self.embed_dim
        for h_dim, h_drop in zip(self.head_hidden_dims, self.head_drop_probs):
            head_layers.extend(
                [
                    nn.Linear(in_features, h_dim),
                    self.activation(),
                    nn.Dropout(h_drop),
                ]
            )
            in_features = h_dim
        self.head_mlp = nn.Sequential(*head_layers)
        self.final_layer = nn.Linear(in_features, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset all layers and apply DBConformer's truncated-normal stem init."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        for module in self.temporal_stem.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.trunc_normal_(module.weight, std=self.init_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _pool_spatial_tokens(self, x_spatial: torch.Tensor) -> torch.Tensor:
        """Aggregate ``(B, C, D)`` spatial tokens via channel attention or mean."""
        if self.channel_attn_pool is not None:
            scores = self.channel_attn_pool(x_spatial)
            weights = torch.softmax(scores, dim=1)
            return (weights * x_spatial).sum(dim=1)
        return x_spatial.mean(dim=1)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Decode raw multi-channel EEG windows with ``DBConformer``.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": head_feats, "branch_features":
            fused, "temporal_features": x_t, "spatial_features": x_s,
            "cls_token": None}``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits ``(batch, n_outputs)``, or the feature dictionary when
            ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"DBConformer expects 3-D input (batch, n_chans, n_times), got {x.shape}."
            )
        check_n_chans(x, self.n_chans, "DBConformer")
        # T-Conformer temporal patch tokenization + learned positions: (batch, P, D)
        t_tokens = self.temporal_pos_emb(self.temporal_stem(x))
        for block in self.temporal_blocks:
            t_tokens = block(t_tokens)
        # Global mean pool over temporal patches: (batch, D)
        x_temporal = t_tokens.mean(dim=1)

        # S-Conformer electrode tokenization + learned positions: (batch, C, D)
        s_tokens = self.spatial_pos_emb(self.spatial_stem(x))
        for block in self.spatial_blocks:
            s_tokens = block(s_tokens)
        # Channel-attention or mean aggregation across electrodes: (batch, D)
        x_spatial = self._pool_spatial_tokens(s_tokens)

        # Concatenate dual-branch representations and run head MLP: (batch, H_last)
        branch_fused = torch.cat((x_temporal, x_spatial), dim=-1)
        head_feats = self.head_mlp(branch_fused)
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": head_feats,
                "branch_features": branch_fused,
                "temporal_features": x_temporal,
                "spatial_features": x_spatial,
                "cls_token": None,
            }
            return out
        # Linear classification head: (batch, n_outputs)
        return self.final_layer(head_feats)


class _MultiScaleTemporalStem(nn.Module):
    """Multi-scale spatial-temporal patch stem of T-Conformer.

    Steps: ``1x1`` spatial ``Conv1d(C, D * radix)`` + BN -> split into ``radix``
    chunks -> dyadic depthwise temporal ``Conv1d`` + BN summed -> activation ->
    ``AvgPool1d(patch_size)`` -> dropout -> transpose to ``(B, P, D)``.
    Input shape: ``(batch, n_chans, n_times)``.
    Output shape: ``(batch, n_patches, embed_dim)``.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        radix: int,
        kernel_size: int,
        patch_size: int,
        drop_prob: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.radix = radix
        self.spatial_conv = nn.Sequential(
            nn.Conv1d(in_channels, embed_dim * radix, kernel_size=1, bias=False),
            nn.BatchNorm1d(embed_dim * radix, eps=norm_eps),
        )
        branches: list[nn.Module] = []
        for idx in range(radix):
            # Keep every dyadic kernel odd so padding = k // 2 preserves exact length T
            k = max(3, (kernel_size // (2**idx)) | 1)
            branches.append(
                nn.Sequential(
                    nn.Conv1d(
                        embed_dim,
                        embed_dim,
                        kernel_size=k,
                        padding=k // 2,
                        groups=embed_dim,
                        bias=False,
                    ),
                    nn.BatchNorm1d(embed_dim, eps=norm_eps),
                )
            )
        self.temporal_branches = nn.ModuleList(branches)
        self.act = activation()
        self.pool = nn.AvgPool1d(kernel_size=patch_size, stride=patch_size)
        self.drop = nn.Dropout(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Spatial projection into radix * embed_dim channels: (batch, D * radix, T)
        chunks = self.spatial_conv(x).split(self.embed_dim, dim=1)
        # Sum multi-scale depthwise temporal responses: (batch, D, T)
        summed = torch.zeros_like(chunks[0])
        for idx, branch in enumerate(self.temporal_branches):
            summed = summed + branch(chunks[idx])
        # Non-linear activation, patch average pooling, and dropout: (batch, P, D)
        pooled = self.drop(self.pool(self.act(summed)))
        return pooled.transpose(1, 2)


class _PerChannelSpatialStem(nn.Module):
    """Per-electrode temporal compression stem of S-Conformer.

    Steps: fold ``(B, C, T)`` into ``(B * C, 1, T)`` -> strided ``Conv1d`` +
    activation + mean over time -> ``Linear(hidden, embed_dim)`` -> unfold to
    ``(B, C, embed_dim)``.
    Input shape: ``(batch, n_chans, n_times)``.
    Output shape: ``(batch, n_chans, embed_dim)``.
    """

    def __init__(
        self,
        hidden_channels: int,
        embed_dim: int,
        kernel_size: int,
        stride: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.conv = nn.Conv1d(
            1,
            hidden_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
        )
        self.act = activation()
        self.proj = nn.Linear(hidden_channels, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_chans, n_times = x.shape
        # Per-channel temporal conv + global temporal mean: (batch * C, hidden)
        feat = self.act(self.conv(x.reshape(batch_size * n_chans, 1, n_times))).mean(
            dim=-1
        )
        # Linear embedding per electrode: (batch, n_chans, embed_dim)
        return self.proj(feat).reshape(batch_size, n_chans, self.embed_dim)


class _EmbedScaledSelfMixer(nn.Module):
    """Multi-head self-mixing scaled by ``embed_dim ** -0.5`` with output dropout.

    Shared ``TimmAttention`` scales by ``head_dim ** -0.5``, whereas
    ``DBConformer`` scales attention logits by ``embed_dim ** -0.5``.

    Steps: Q, K, V projections -> split heads -> dot-product scaled by
    ``embed_dim ** -0.5`` -> softmax + dropout -> value sum -> output linear +
    dropout.
    Input and output shapes: ``(batch, n_tokens, dim)``.
    """

    def __init__(self, dim: int, n_heads: int, drop_prob: float) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = dim**-0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attn_drop = nn.Dropout(drop_prob)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        # Fused QKV split across heads: 3 x (batch, n_heads, seq_len, head_dim)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        # Attention scores scaled by embed_dim^-0.5: (batch, n_heads, seq_len, seq_len)
        scores = (q @ k.transpose(-2, -1)) * self.scale
        probs = self.attn_drop(torch.softmax(scores, dim=-1))
        # Recombine heads and project with residual dropout: (batch, seq_len, dim)
        mixed = (probs @ v).transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.proj_drop(self.proj(mixed))
