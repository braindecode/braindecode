# Copyright (c) 2026 Dingkun_Liu
# Authors: Yi Ding et al. (EEG-Deformer)
# License: MIT (see NOTICE.txt)
# Adapted from Dingkun0817/EEG-FM-Benchmark, models/DL/Deformer/Model_Deformer.py.
"""Dense convolutional transformer for fixed-length EEG windows."""

from __future__ import annotations

import math

import torch
from torch import nn

from braindecode.functional import safe_log
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import (
    Conv2dWithConstraint,
    FeedForwardBlock,
    MultiHeadAttention,
)


class EEGDeformer(EEGModuleMixin, nn.Module, license="mit"):
    r"""EEG-Deformer from Ding et al. (2025) [ding2025deformer]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2.0

    This adaptation of EEG-FM-Compass [deformercompass]_ classifies one EEG
    window. Use a fixed channel order, sampling rate and amplitude scale.
    Preprocessing, including rereferencing and filtering, is external.

    .. rubric:: Architecture Overview

    Each of ``depth`` stages combines two paths. The coarse path attends across
    learned filters. The fine path convolves the signal before pooling and
    contributes a log-power feature per filter directly to the classifier.
    For F filters and pooling factor P, stage i ends at length
    :math:`L_i = \lfloor T / P^{i+1}\rfloor` with the stem at i = 0::

        (batch, channels, T) -> encoder -> (batch, F, L_0)
        -> stages -> (batch, F, L_depth) and depth summaries (batch, F)
        -> concatenate -> (batch, F * (L_depth + depth))
        -> final_layer -> (batch, n_outputs)

    .. rubric:: Macro Components

    ``EEGDeformer.encoder``
        **Operations.** Temporal filtering, convolution over all electrodes,
        batch normalization, activation and max pooling. **Role.** Produce
        one token per filter, with a learned positional offset.

    ``EEGDeformer.stages``
        **Operations.** Add attention to the pooled input. Normalize that
        sum and apply a feed-forward network. In parallel, convolve the
        unpooled input, normalize, activate and pool it. Add both results.
        **Role.** Retain local features while exchanging information between
        filters at progressively shorter temporal resolutions.

    ``EEGDeformer.final_layer``
        **Operations.** Linearly combine the flattened last stage and the
        summaries in stage order. **Role.** Return one logit per output.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** odd kernels preserve length before each pooling step.
      Pooling drops trailing incomplete groups.
    - **Spatial:** the second convolution spans the ordered electrodes.
    - **Spectral:** each fine path contributes
      :math:`\log(\max(\epsilon, \operatorname{mean}_t x_t^2))`
      for each learned filter. There are no fixed frequency bands.

    .. rubric:: Additional Mechanisms

    The stem uses Braindecode's differentiable max-norm parametrization and
    Xavier initialization. The reference clips the underlying weights during
    each forward pass. A power floor keeps silent filters finite. Attention
    uses separate bias-free query, key and value projections and applies
    dropout after the output projection. A single head matching the pooled
    width omits that projection and its dropout.

    Parameters
    ----------
    n_filters : int, default=64
        Learned spatial filters (``num_kernel``).
    kernel_size : int, default=11
        Odd temporal kernel width in samples (``temporal_kernel``).
    depth : int, default=4
        Number of paired coarse and fine stages.
    pool_size : int, default=2
        Pooling width and stride. Each window needs at least
        ``pool_size ** (depth + 1)`` samples.
    n_heads : int, default=16
        Attention heads per stage (``heads``).
    head_dim : int, default=16
        Query, key and value width per head (``dim_head``).
    mlp_dim : int, default=16
        Hidden width of each feed-forward network.
    drop_prob : float, default=0.5
        Dropout probability (``dropout``) in the benchmark loader.
    activation : type[nn.Module], default=nn.ELU
        Convolutional activation.
    activation_mlp : type[nn.Module], default=nn.GELU
        Feed-forward activation.
    max_norm : float, default=2.0
        Maximum norm of each stem filter.
    norm_eps : float, default=1e-5
        Epsilon for batch and layer normalization.
    log_eps : float, default=1e-6
        Lower bound on mean square before taking the logarithm.

    References
    ----------
    .. [ding2025deformer] Ding, Y. et al. EEG-Deformer: A Dense Convolutional
       Transformer for Brain-Computer Interfaces. IEEE Journal of Biomedical
       and Health Informatics (2025). https://doi.org/10.1109/JBHI.2024.3504604
    .. [deformercompass] EEG-FM-Compass, Deformer model and loader.
       https://github.com/Dingkun0817/EEG-FM-Benchmark/tree/08526700c97c62d77ded15974a715ee22b6b75a1/models/DL/Deformer
    """

    _time_axis = "fixed"  # fixed: pos_embedding
    _channel_axis = "fixed"  # fixed: encoder.1.parametrizations.weight.original

    def __init__(
        self,
        # Braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model-specific parameters
        n_filters: int = 64,
        kernel_size: int = 11,
        depth: int = 4,
        pool_size: int = 2,
        n_heads: int = 16,
        head_dim: int = 16,
        mlp_dim: int = 16,
        drop_prob: float = 0.5,
        activation: type[nn.Module] = nn.ELU,
        activation_mlp: type[nn.Module] = nn.GELU,
        max_norm: float = 2.0,
        norm_eps: float = 1e-5,
        log_eps: float = 1e-6,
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
            ("n_outputs", self.n_outputs),
            ("n_filters", n_filters),
            ("kernel_size", kernel_size),
            ("depth", depth),
            ("n_heads", n_heads),
            ("head_dim", head_dim),
            ("mlp_dim", mlp_dim),
            ("pool_size", pool_size),
        ):
            minimum = 2 if name == "pool_size" else 1
            if not isinstance(size, int) or size < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}, got {size}.")
        for name, act in (
            ("activation", activation),
            ("activation_mlp", activation_mlp),
        ):
            if not isinstance(act, type) or not issubclass(act, nn.Module):
                raise ValueError(f"{name} must be an nn.Module class, got {act!r}.")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}.")
        for name, value in (
            ("max_norm", max_norm),
            ("norm_eps", norm_eps),
            ("log_eps", log_eps),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}.")
        if not 0 <= drop_prob <= 1:
            raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}.")
        # The stem and each stage pool once.
        self._min_n_times = pool_size ** (depth + 1)
        self._check_declared_n_times()

        self.log_eps = log_eps
        padding = kernel_size // 2  # Preserve length up to pooling.
        self.encoder = nn.Sequential(
            Conv2dWithConstraint(
                1, n_filters, (1, kernel_size), padding=(0, padding), max_norm=max_norm
            ),
            Conv2dWithConstraint(
                n_filters, n_filters, (self.n_chans, 1), max_norm=max_norm
            ),
            nn.BatchNorm2d(n_filters, eps=norm_eps),
            activation(),
            nn.MaxPool2d((1, pool_size)),
        )
        width = self.n_times // pool_size
        self.pos_embedding = nn.Parameter(torch.empty(1, n_filters, width))
        self.pool = nn.MaxPool1d(pool_size)
        self.stages = nn.ModuleList()
        for _ in range(depth):
            width //= pool_size
            attention = MultiHeadAttention(
                width, n_heads, head_dim=head_dim, qkv_bias=False
            )
            if n_heads == 1 and head_dim == width:
                attention.projection = nn.Identity()
            else:
                attention.projection = nn.Sequential(
                    attention.projection, nn.Dropout(drop_prob)
                )
            ff = nn.Sequential(
                nn.LayerNorm(width, eps=norm_eps),
                FeedForwardBlock(
                    width,
                    expansion=1,
                    drop_p=drop_prob,
                    hidden_features=mlp_dim,
                    activation=activation_mlp,
                    output_drop_p=drop_prob,
                ),
            )
            fine = nn.Sequential(
                nn.Dropout(drop_prob),
                nn.Conv1d(n_filters, n_filters, kernel_size, padding=padding),
                nn.BatchNorm1d(n_filters, eps=norm_eps),
                activation(),
                nn.MaxPool1d(pool_size),
            )
            self.stages.append(nn.ModuleList([attention, ff, fine]))
        self.final_layer = nn.Linear(n_filters * (width + depth), self.n_outputs)

        self._init_parameters()

    def _init_parameters(self) -> None:
        """Restore the standard normal positional offsets after a model reset."""
        nn.init.normal_(self.pos_embedding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Filter time and electrodes, then pool to (batch, filters, L_0).
        x = self.encoder(x.unsqueeze(1)).squeeze(2)
        # Offset each filter and time position, preserving (batch, filters, L_0).
        x = x + self.pos_embedding
        summaries = []
        for stage in self.stages:  # attention, feed-forward, fine convolution
            # Coarsen each token to (batch, filters, L_i).
            coarse = self.pool(x)
            # Exchange information across filters at (batch, filters, L_i).
            coarse = coarse + stage[0](coarse)
            # Convolve before pooling to the same (batch, filters, L_i).
            local = stage[2](x)
            # Save log power before fusion, one value per (batch, filter).
            summaries.append(safe_log(local.square().mean(dim=-1), self.log_eps))
            # Combine temporal and filter information at (batch, filters, L_i).
            x = stage[1](coarse) + local
        # Preserve stage order after the last map, (batch, filters * (L_depth + depth)).
        features = torch.cat([x.flatten(1)] + summaries, dim=1)
        # Read out the logits, (batch, n_outputs).
        return self.final_layer(features)
