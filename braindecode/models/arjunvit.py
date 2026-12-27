# Copyright (c) 2022-present, TorchEEG Team
# License: MIT (see NOTICE.txt)
# Adapted from torcheeg/torcheeg, torcheeg/models/transformer/arjun_vit.py.
"""Emotion classification from temporal patches spanning the EEG montage."""

from __future__ import annotations

import math

import torch
from einops.layers.torch import Rearrange
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.modules import (
    FeedForwardBlock,
    MultiHeadAttention,
    PreNormTransformerBlock,
)


class ArjunViT(EEGModuleMixin, nn.Module, license="mit"):
    r"""ArjunViT from Arjun et al. (2021) [arjun2021vit]_.

    :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2.0

    The TorchEEG raw EEG variant [arjuntorcheeg]_ classifies a fixed window.
    It learns one token per time interval across the entire montage.

    .. rubric:: Architecture Overview

    For C electrodes, T samples, P samples per patch and D embedding features::

        EEG                                    (batch, C, T)
        split time and flatten each interval   (batch, T/P, C*P)
        project, prepend CLS, add positions    (batch, 1+T/P, D)
        pre-norm transformer                   (batch, 1+T/P, D)
        pool and normalize                     (batch, D)
        linear classifier                      (batch, n_outputs)

    .. rubric:: Macro Components

    - ``ArjunViT.patch_projection``. **Operations.** A linear map of the
      concatenated electrode traces. **Role.** Mix channels and samples
      within each patch.
    - ``ArjunViT.encoder``. **Operations.** Pre-normalized attention and
      feed-forward layers with residual connections. **Role.** Exchange
      information across intervals and the class token.
    - ``ArjunViT.norm`` and ``ArjunViT.final_layer``. **Operations.** Layer
      normalization and a linear projection. **Role.** Return class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal. Consecutive patches have learned positions. A 128-sample
      window at 128 Hz yields four quarter-second patches by default.
    - Spatial. Use the same electrode order and amplitude scaling for
      training and prediction. Each electrode has distinct weights.
    - Spectral. The input is a time series. Apply any normalization or
      filtering before calling the model.

    .. rubric:: Additional Mechanisms

    The single-head configuration with head width D omits the attention
    output projection and its dropout, as in TorchEEG.

    Parameters
    ----------
    patch_size : int, default=32
        Samples per interval (``t_patch_size``), a divisor of ``n_times``.
    embed_dim : int, default=32
        Token width (``hid_channels``), at least two for layer normalization.
    depth : int, default=3
        Number of pre-normalized blocks.
    n_heads : int, default=4
        Heads per layer (``heads``).
    head_dim : int, default=64
        Width per head (``head_channels`` in the TorchEEG constructor).
    mlp_dim : int, default=64
        Feed-forward hidden width (``mlp_channels``).
    pool : str, default="cls"
        Select the class token or use "mean" over all tokens including CLS
        (``pool_func``).
    embed_drop_prob : float, default=0.0
        Dropout probability in [0, 1) after adding positions (``embed_dropout``).
    drop_prob : float, default=0.0
        Attention and feed-forward dropout probability in [0, 1) (``dropout``).
    activation : type of nn.Module, default=nn.GELU
        Feed-forward activation.
    norm_eps : float, default=1e-5
        Layer normalization epsilon.

    References
    ----------
    .. [arjun2021vit] Arjun, A., Rajpoot, A. S., & Panicker, M. R. (2021).
       Introducing Attention Mechanism for EEG Signals: Emotion Recognition
       with Vision Transformers. https://doi.org/10.1109/EMBC46164.2021.9629837
    .. [arjuntorcheeg] TorchEEG, ArjunViT.
       https://github.com/torcheeg/torcheeg/blob/4fbe88bd348e4502538f3dac29d108cde6ccb54b/torcheeg/models/transformer/arjun_vit.py
    """

    _time_axis = "fixed"  # fixed: pos_embedding
    _channel_axis = "fixed"  # fixed: patch_projection.weight

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        patch_size: int = 32,
        embed_dim: int = 32,
        depth: int = 3,
        n_heads: int = 4,
        head_dim: int = 64,
        mlp_dim: int = 64,
        pool: str = "cls",
        embed_drop_prob: float = 0.0,
        drop_prob: float = 0.0,
        activation: type[nn.Module] = nn.GELU,
        norm_eps: float = 1e-5,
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
        for name, size in (
            ("n_chans", self.n_chans),
            ("n_times", self.n_times),
            ("n_outputs", self.n_outputs),
            ("patch_size", patch_size),
            ("embed_dim", embed_dim),
            ("depth", depth),
            ("n_heads", n_heads),
            ("head_dim", head_dim),
            ("mlp_dim", mlp_dim),
        ):
            if not isinstance(size, int) or isinstance(size, bool) or size < 1:
                raise ValueError(f"{name} must be a positive integer, got {size}.")
        if embed_dim == 1:
            raise ValueError(
                "embed_dim=1 leaves no variation after layer normalization. Use at least 2."
            )
        if self.n_times % patch_size:
            raise ValueError(
                f"n_times={self.n_times} must be divisible by patch_size={patch_size}."
            )
        if pool not in ("cls", "mean"):
            raise ValueError(f"pool must be 'cls' or 'mean', got {pool!r}.")
        for name, value in (
            ("embed_drop_prob", embed_drop_prob),
            ("drop_prob", drop_prob),
        ):
            if not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1), got {value}.")
        if not math.isfinite(norm_eps) or norm_eps <= 0:
            raise ValueError(f"norm_eps must be finite and positive, got {norm_eps}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )

        self.pool = pool
        self.patches = Rearrange("b c (n p) -> b n (c p)", p=patch_size)
        self.patch_projection = nn.Linear(self.n_chans * patch_size, embed_dim)
        # One position per complete patch and one for the class token.
        self.pos_embedding = nn.Parameter(
            torch.empty(1, 1 + self.n_times // patch_size, embed_dim)
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.embed_dropout = nn.Dropout(embed_drop_prob)
        self.encoder = nn.Sequential()
        for _ in range(depth):
            attention = MultiHeadAttention(
                embed_dim, n_heads, head_dim=head_dim, dropout=drop_prob, qkv_bias=False
            )
            if n_heads == 1 and head_dim == embed_dim:
                attention.projection = nn.Identity()
            else:
                attention.projection = nn.Sequential(
                    attention.projection, nn.Dropout(drop_prob)
                )
            mlp = FeedForwardBlock(
                embed_dim,
                1,
                drop_prob,
                activation,
                hidden_features=mlp_dim,
                output_drop_p=drop_prob,
            )
            self.encoder.append(
                PreNormTransformerBlock(embed_dim, attention, mlp, 0.0, eps=norm_eps)
            )
        self.norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Reset the learned positions and class token to standard normal draws."""
        nn.init.normal_(self.pos_embedding)
        nn.init.normal_(self.cls_token)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Project each montage interval to (batch, patches, D).
        x = self.patch_projection(self.patches(x))
        # Prepend the class token for (batch, 1 + patches, D).
        x = torch.cat((self.cls_token.expand(x.size(0), -1, -1), x), dim=1)
        # Add a learned position and apply embedding dropout, same shape.
        x = self.embed_dropout(x + self.pos_embedding)
        # Contextualize the tokens, preserving (batch, 1 + patches, D).
        x = self.encoder(x)
        # Pool with the class token included in both cases, (batch, D).
        x = x.mean(dim=1) if self.pool == "mean" else x[:, 0]
        # Normalize pooled features and project to (batch, n_outputs).
        return self.final_layer(self.norm(x))
