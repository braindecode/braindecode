# Copyright (c) 2024 xjtu-eeg
# License: MIT (see NOTICE.txt)
# Adapted from XJTU-EEG/LibEER, LibEER/models/HSLT.py and data_utils/constants/deap.py.
"""Hierarchical spatial learning on named DEAP electrode features."""

from __future__ import annotations

import math

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import resolve_channel_indices
from braindecode.modules import (
    FeedForwardBlock,
    MultiHeadAttention,
    PreNormTransformerBlock,
)


class HSLT(EEGModuleMixin, nn.Module, license="mit"):
    r"""HSLT from Wang et al. (2022) [wang2022hslt]_.

    :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    .. versionadded:: 2.2.0

    This implementation of LibEER's DEAP classifier [libeerhslt]_ expects
    one feature vector per electrode. Pass all 32 DEAP electrode names in
    ``chs_info``, in the same order as the input rows. Matching ignores case.
    Each of nine transformers sees a different scalp region. A final
    transformer combines the regions to predict emotion.

    .. rubric:: Architecture Overview

    For F input features, N electrodes in one region, E electrode dimensions,
    K projected tokens and D region dimensions::

        features                               (batch, 32, F)
        group using electrode names            (batch, N, F) per region
        project, prepend CLS, add positions    (batch, N+1, E)
        local transformer                      (batch, N+1, E)
        project tokens, stack and flatten      (batch, 9, K*E)
        embed regions and prepend CLS          (batch, 10, D)
        region transformer                     (batch, 10, D)
        linear classifier on global CLS        (batch, n_outputs)

    .. rubric:: Macro Components

    - ``HSLT.regions``. **Operations.** Independently embed and contextualize
      each electrode group, then project the token axis when N+1 differs
      from K. **Role.** Retain a common number of local tokens for scalp
      regions of unequal sizes.
    - ``HSLT.region_encoder``. **Operations.** Embed flattened local tokens
      and attend over regions and a new class token. **Role.** Integrate
      evidence across the scalp.
    - ``HSLT.final_layer``. **Operations.** Project the global class token.
      **Role.** Return the scores before LibEER's sigmoid or softmax.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal. Each example describes one window. Here ``n_times`` is the
      number of features per channel.
    - Spatial. The groups follow LibEER's ``HSLT_DEAP_Regions``, in order::

          FP1 AF3 AF4 FP2 | F7 F3 FZ F4 F8 | FC5 T7 CP5
          FC1 C3 CZ C4 FC2 | FC6 T8 CP6 | P7 P3 PO3
          CP1 PZ CP2 | P8 P4 PO4 | O1 OZ O2

    - Spectral. Compute band features before calling the model. LibEER
      defaults to five features. Keep units, normalization and band order
      fixed across training and evaluation.

    .. rubric:: Additional Mechanisms

    Name-based grouping applies the permutation of LibEER's ``transfer``
    before its contiguous region slices. Each pre-norm block applies ReLU
    on both sides of attention and GELU after both feed-forward projections
    by default. Only the region encoder drops projected inputs.

    Parameters
    ----------
    electrode_dim : int, default=8
        Width of electrode tokens (``De``).
    region_dim : int, default=16
        Width of region tokens (``Dr``). At least two features are needed
        for layer normalization to retain input information.
    electrode_depth : int, default=2
        Number of local blocks per region (``Le``).
    region_depth : int, default=2
        Number of global blocks (``Lr``).
    region_tokens : int, default=4
        Tokens retained per region, including its class token before projection.
    attention_dim : int, default=64
        Internal attention width (``msa_dimensions``).
    n_heads : int, default=16
        Number of heads, a divisor of ``attention_dim``.
    mlp_expansion : int, default=4
        Ratio of feed-forward hidden width to token width.
    region_drop_prob : float, default=0.1
        Dropout on embedded regional inputs (``regions_dropout``).
    drop_prob : float, default=0.4
        Attention and feed-forward dropout.
    activation : type of nn.Module, default=nn.GELU
        Activation after each feed-forward projection.
    norm_eps : float, default=1e-6
        Layer normalization epsilon.

    References
    ----------
    .. [wang2022hslt] Wang, Z. et al. (2022). Transformers for EEG-Based
       Emotion Recognition: A Hierarchical Spatial Information Learning Model.
       IEEE Sensors Journal. https://doi.org/10.1109/JSEN.2022.3144317
    .. [libeerhslt] LibEER, HSLT.
       https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/HSLT.py
    """

    _time_axis = "fixed"  # fixed: regions.0.projection.weight
    _channel_axis = "fixed"  # fixed: DEAP region membership

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        electrode_dim: int = 8,
        region_dim: int = 16,
        electrode_depth: int = 2,
        region_depth: int = 2,
        region_tokens: int = 4,
        attention_dim: int = 64,
        n_heads: int = 16,
        mlp_expansion: int = 4,
        region_drop_prob: float = 0.1,
        drop_prob: float = 0.4,
        activation: type[nn.Module] = nn.GELU,
        norm_eps: float = 1e-6,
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
        names = [name for region in _DEAP_REGIONS for name in region]
        slots = resolve_channel_indices(self.chs_info, names)
        if slots is None or sorted(slots) != list(range(len(names))):
            raise ValueError(
                f"chs_info must contain each of the {len(names)} DEAP electrodes exactly once, got {[ch.get('ch_name') for ch in self.chs_info]}."
            )
        for name, size in (
            ("n_times", self.n_times),
            ("n_outputs", self.n_outputs),
            ("electrode_dim", electrode_dim),
            ("electrode_depth", electrode_depth),
            ("region_depth", region_depth),
            ("region_tokens", region_tokens),
            ("attention_dim", attention_dim),
            ("n_heads", n_heads),
            ("mlp_expansion", mlp_expansion),
        ):
            if not isinstance(size, int) or size < 1:
                raise ValueError(f"{name} must be a positive integer, got {size}.")
        if not isinstance(region_dim, int) or region_dim < 2:
            raise ValueError(f"region_dim must be an integer >= 2, got {region_dim}.")
        if attention_dim % n_heads:
            raise ValueError(
                f"attention_dim={attention_dim} must be divisible by n_heads={n_heads}."
            )
        for name, value in (
            ("region_drop_prob", region_drop_prob),
            ("drop_prob", drop_prob),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {value}.")
        if not math.isfinite(norm_eps) or norm_eps <= 0:
            raise ValueError(f"norm_eps must be finite and positive, got {norm_eps}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )

        # Padding or cropping would change the set of electrode features.
        self.on_non_divisible = "error"
        # Channel order belongs to this input montage, independent of learned weights.
        self.channel_order = [slots.index(i) for i in range(len(slots))]
        self.region_sizes = [len(group) for group in _DEAP_REGIONS]
        common = dict(
            attention_dim=attention_dim,
            n_heads=n_heads,
            expansion=mlp_expansion,
            drop_prob=drop_prob,
            activation=activation,
            norm_eps=norm_eps,
        )
        self.regions = nn.ModuleList(
            _SpatialScale(
                size,
                self.n_times,
                electrode_dim,
                electrode_depth,
                region_tokens,
                0.0,
                **common,
            )
            for size in self.region_sizes
        )
        self.region_encoder = _SpatialScale(
            len(self.regions),
            region_tokens * electrode_dim,
            region_dim,
            region_depth,
            len(self.regions) + 1,
            region_drop_prob,
            **common,
        )
        self.final_layer = nn.Linear(region_dim, self.n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gather named electrodes in regional order, (batch, 32, F).
        x = x[:, self.channel_order]
        # Split into groups of shape (batch, N, F).
        groups = x.split(self.region_sizes, dim=1)
        local = []
        for i, region in enumerate(self.regions):
            # Encode one region and flatten its tokens to (batch, K*E).
            local.append(region(groups[i]).flatten(1))
        # Stack the regional features as (batch, 9, K*E).
        x = torch.stack(local, dim=1)
        # Learn cross-region context, (batch, 10, D) including CLS.
        x = self.region_encoder(x)
        # Read global CLS and return (batch, n_outputs).
        return self.final_layer(x[:, 0])


# LibEER data_utils/constants/deap.py, HSLT_DEAP_Regions in transfer order.
_DEAP_REGIONS = (
    ("FP1", "AF3", "AF4", "FP2"),
    ("F7", "F3", "FZ", "F4", "F8"),
    ("FC5", "T7", "CP5"),
    ("FC1", "C3", "CZ", "C4", "FC2"),
    ("FC6", "T8", "CP6"),
    ("P7", "P3", "PO3"),
    ("CP1", "PZ", "CP2"),
    ("P8", "P4", "PO4"),
    ("O1", "OZ", "O2"),
)


class _SpatialScale(nn.Module):
    """Embed a group, attend with CLS and align token counts, (B,N,F) to (B,K,D)."""

    def __init__(
        self,
        size: int,
        features: int,
        dim: int,
        depth: int,
        tokens: int,
        input_dropout: float,
        *,
        attention_dim: int,
        n_heads: int,
        expansion: int,
        drop_prob: float,
        activation: type[nn.Module],
        norm_eps: float,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(features, dim)
        self.dropout = nn.Dropout(input_dropout)
        self.cls_token = nn.Embedding(1, dim)
        self.positions = nn.Embedding(size + 1, dim)
        self.encoder = nn.Sequential()
        for _ in range(depth):
            attention = nn.Sequential(
                nn.Linear(dim, attention_dim),
                nn.ReLU(),
                MultiHeadAttention(attention_dim, n_heads, dropout=drop_prob),
                nn.Linear(attention_dim, dim),
                nn.ReLU(),
            )
            mlp = nn.Sequential(
                FeedForwardBlock(dim, expansion, drop_prob, activation),
                activation(),
                nn.Dropout(drop_prob),
            )
            self.encoder.append(
                PreNormTransformerBlock(dim, attention, mlp, 0.0, eps=norm_eps)
            )
        # The extra token is CLS. Only unequal token counts need alignment.
        self.align = (
            nn.Identity() if size + 1 == tokens else nn.Linear(size + 1, tokens)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Embed the group, (batch, N, D).
        x = self.dropout(self.projection(x))
        # Add the group summary token at the first position, (batch, N+1, D).
        x = torch.cat((self.cls_token.weight.expand(x.size(0), -1, -1), x), dim=1)
        # Add group-specific positions and contextualize, (batch, N+1, D).
        x = self.encoder(x + self.positions.weight)
        # Align the token axis for each feature separately, (batch, K, D).
        return self.align(x.transpose(1, 2)).transpose(1, 2)
