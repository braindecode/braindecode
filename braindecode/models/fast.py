# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""FAST functional-areas spatio-temporal transformer for covert speech EEG."""

from __future__ import annotations

import re
from functools import partial
from typing import Annotated

import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    check_bounds,
    check_divisible,
    check_n_chans,
)
from braindecode.modules import PreNormBlock, TimmAttention, TimmMlp


class FAST(EEGModuleMixin, nn.Module):
    r"""FAST from Jiang et al (2026) [jiang2026fast]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    :Application: Speech Decoding
    :Modality: EEG, iEEG
    :Task: Prediction
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``FAST(n_chans=22, n_outputs=4, n_times=300, sfreq=200.0)``

    .. figure:: ../_static/model/fast_arch.png
       :align: center
       :alt: FAST Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of **FAST** (*Functional Areas
    Spatio-Temporal Transformer*) for covert/imagined speech EEG decoding from
    Jiang et al. (*IEEE Journal of Biomedical and Health Informatics*, 2026)
    [jiang2026fast]_.

    .. rubric:: Architecture Overview

    ``FAST`` partitions electrodes into neuroanatomical functional cortical
    zones, extracts overlapping sliding temporal windows, encodes each zone and
    time window with a dedicated 4-layer spatio-temporal CNN, concatenates the
    zone embeddings into multi-region window tokens, and models inter-window
    dynamics with a ``[CLS]``-pooled pre-norm Transformer::

        (batch, n_chans, n_times)
          -> unfold sliding windows (window_size, window_stride) -> (batch, n_chans, N_win, W)
          -> partition electrodes into Z functional cortical zones (chs_info or n_zones)
          -> zone_encoders[0..Z-1]: 4-layer 2-D spatio-temporal CNN + GELU + time-mean
               -> Z x (batch, N_win, cnn_dim)
          -> concat across zones -> zone_proj (Linear + activation) -> (batch, N_win, embed_dim)
          -> prepend cls_token + pos_embed -> n_layers PreNorm Transformer blocks
          -> cls_token readout -> head_drop -> final_layer -> (batch, n_outputs)

    .. rubric:: Macro Components

    - ``FAST.zone_encoders`` **(Functional-Area Spatio-Temporal CNN Encoders)**

      - *Operations:* One :class:`_ZoneConvStem` per active cortical zone
        ``z`` (up to the 8 speech-network zones ``Pre-frontal``, ``Frontal``,
        ``Pre-central``, ``Central``, ``Post-central``, ``Temporal``,
        ``Parietal``, ``Occipital`` when ``chs_info`` provides 10-20/10-05
        labels, or ``min(n_zones, n_chans)`` contiguous channel groups
        otherwise). Each stem applies an unpadded temporal ``(1, k)``
        convolution, a spatial ``(C_z, 1)`` depth-collapsing convolution across
        that zone's electrodes, two ``"same"``-padded ``(1, k)`` temporal
        convolutions, ``activation``, and global temporal mean pooling over the
        sliding window.
      - *Role:* Learns region-specific local articulatory/auditory EEG motifs
        within each functional brain area before cross-region mixing.

    - ``FAST.zone_proj`` **(Cross-Zone Token Projector)**

      - *Operations:* :class:`torch.nn.Linear` from ``n_active_zones * cnn_dim``
        to ``embed_dim`` followed by ``activation``.
      - *Role:* Fuses all cortical zones at each sliding time step into one
        ``embed_dim`` spatio-temporal token.

    - ``FAST.blocks`` **(Window-Sequence Pre-Norm Transformer)**

      - *Operations:* Prepends ``cls_token``, adds learned ``pos_embed`` over
        the ``1 + n_windows`` sequence, and applies ``n_layers`` shared
        :class:`~braindecode.modules.PreNormBlock` stages built from
        :class:`~braindecode.modules.TimmAttention` and
        :class:`~braindecode.modules.TimmMlp`.
      - *Role:* Captures long-range phrase- and word-level temporal dynamics
        across consecutive sliding windows.

    - ``FAST.head_drop`` and ``FAST.final_layer`` **(CLS Classifier)**

      - *Operations:* Dropout on the final ``[CLS]`` token followed by
        :class:`torch.nn.Linear` to ``n_outputs``.
      - *Role:* Covert-speech class prediction.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Hierarchical two-scale design — short ``temporal_kernel_size``
      convolutions inside ``window_size`` sliding windows (default 1 s window
      with 0.5 s ``window_stride`` at 200 Hz) followed by global self-attention
      across ``n_windows`` tokens.
    - **Spatial:** Anatomically grounded functional-zone grouping maps 10-20 /
      10-05 channel names (e.g., ``AF*``/``Fp*``, ``F*``, ``FC*``, ``C*``,
      ``CP*``, ``T*``/``FT*``/``TP*``, ``P*``/``PO*``, ``O*``) to dedicated
      spatial filters ``(C_z, 1)`` before cross-zone projection.
    - **Spectral:** Stacked unpadded and ``"same"``-padded temporal convolutions
      within each zone stem act as learned region-specific filterbanks.

    .. rubric:: Additional Mechanisms

    - **Reuse of shared Braindecode primitives:** Transformer stages are built
      directly from :class:`~braindecode.modules.PreNormBlock`,
      :class:`~braindecode.modules.TimmAttention`, and
      :class:`~braindecode.modules.TimmMlp` with zero private transformer or
      attention copies.

    Parameters
    ----------
    cnn_dim : int, default=32
        Output feature width of each functional-zone CNN stem (``dim_cnn=32``
        in [jiang2026fast]_).
    embed_dim : int, default=96
        Transformer token width after cross-zone projection (``dim_token=96``
        in [jiang2026fast]_). Must be divisible by ``n_heads``.
    n_heads : int, default=8
        Number of self-attention heads in ``blocks`` (``num_heads=8`` in
        [jiang2026fast]_).
    n_layers : int, default=4
        Number of pre-norm transformer layers (``num_layers=4`` in
        [jiang2026fast]_).
    mlp_ratio : float, default=2.0
        Transformer FFN hidden-width multiplier relative to ``embed_dim``
        (``dim_token * 2`` in [jiang2026fast]_).
    window_size : int, default=200
        Sliding-window length in samples (1.0 s at 200 Hz = ``200``); must be
        ``<= n_times`` and ``>= temporal_kernel_size``.
    window_stride : int, default=100
        Sliding-window step in samples (0.5 s at 200 Hz = ``100``).
    temporal_kernel_size : int, default=5
        Odd temporal convolution kernel size inside each zone stem (``5`` in
        ``Conv4Layers``).
    n_zones : int, default=8
        Target number of contiguous channel groups used when ``chs_info`` does
        not supply recognizable 10-20 / 10-05 cortical labels (clamped to
        ``min(n_zones, n_chans)``).
    qkv_bias : bool, default=True
        Enable QKV bias in :class:`~braindecode.modules.TimmAttention`.
    attn_drop_prob : float, default=0.1
        Dropout probability inside the attention and FFN sub-layers.
    drop_prob : float, default=0.1
        Dropout probability applied to the ``[CLS]`` token before
        ``final_layer`` (``dropout=0.1`` in [jiang2026fast]_).
    norm_eps : float, default=1e-5
        Numerical epsilon for :class:`torch.nn.LayerNorm`.
    init_std : float, default=0.02
        Normal initialization standard deviation for ``cls_token`` and
        ``pos_embed``.
    activation : type[nn.Module], default=nn.GELU
        Activation class used in ``zone_encoders``, ``zone_proj``, and
        transformer FFNs.

    References
    ----------
    .. [jiang2026fast] Jiang, M., Zhang, W., Ding, Y., Teo, K. A. C.,
       Fong, L., Zhang, S., Guo, Z., Liu, C., Bhuvanakantham, R.,
       Sim, W. K. J., et al. (2026). Decoding Covert Speech from EEG by
       Functional Areas Spatio-Temporal Transformer. IEEE Journal of
       Biomedical and Health Informatics.
       https://doi.org/10.1109/JBHI.2026.3653025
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
        cnn_dim: PositiveInt = 32,
        embed_dim: PositiveInt = 96,
        n_heads: PositiveInt = 8,
        n_layers: PositiveInt = 4,
        mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 2.0,
        window_size: PositiveInt = 200,
        window_stride: PositiveInt = 100,
        temporal_kernel_size: PositiveInt = 5,
        n_zones: PositiveInt = 8,
        qkv_bias: bool = True,
        attn_drop_prob: Probability = 0.1,
        drop_prob: Probability = 0.1,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        init_std: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.02,
        activation: type[nn.Module] = nn.GELU,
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
        if temporal_kernel_size % 2 == 0:
            raise ValueError(
                f"temporal_kernel_size must be odd, got {temporal_kernel_size}."
            )
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        check_bounds(window_size=window_size, n_times=self.n_times)
        check_bounds(
            temporal_kernel_size=temporal_kernel_size,
            window_size=window_size,
        )

        self.cnn_dim = int(cnn_dim)
        self.embed_dim = int(embed_dim)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.mlp_ratio = float(mlp_ratio)
        self.window_size = int(window_size)
        self.window_stride = int(window_stride)
        self.temporal_kernel_size = int(temporal_kernel_size)
        self.n_zones = int(n_zones)
        self.qkv_bias = bool(qkv_bias)
        self.attn_drop_prob = float(attn_drop_prob)
        self.drop_prob = float(drop_prob)
        self.norm_eps = float(norm_eps)
        self.init_std = float(init_std)
        self.activation = activation

        # Closed-form sliding-window token count
        self.n_windows = (self.n_times - self.window_size) // self.window_stride + 1

        zone_groups = _partition_functional_zones(
            n_chans=self.n_chans,
            chs_info=self._signal_param("chs_info"),
            fallback_zones=self.n_zones,
        )
        self.n_active_zones = len(zone_groups)
        self.zone_encoders = nn.ModuleList(
            [
                _ZoneConvStem(
                    channel_indices=grp,
                    cnn_dim=self.cnn_dim,
                    temporal_kernel_size=self.temporal_kernel_size,
                    activation=self.activation,
                )
                for grp in zone_groups
            ]
        )

        self.zone_proj = nn.Sequential(
            nn.Linear(self.n_active_zones * self.cnn_dim, self.embed_dim),
            self.activation(),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, 1 + self.n_windows, self.embed_dim)
        )

        mlp_hidden = max(1, int(round(self.embed_dim * self.mlp_ratio)))
        norm_layer = partial(nn.LayerNorm, eps=self.norm_eps)
        self.blocks = nn.ModuleList(
            [
                PreNormBlock(
                    dim=self.embed_dim,
                    attn=TimmAttention(
                        dim=self.embed_dim,
                        num_heads=self.n_heads,
                        qkv_bias=self.qkv_bias,
                        attn_drop=self.attn_drop_prob,
                        proj_drop=self.attn_drop_prob,
                    ),
                    mlp=TimmMlp(
                        in_features=self.embed_dim,
                        hidden_features=mlp_hidden,
                        act_layer=self.activation,
                        drop=self.attn_drop_prob,
                    ),
                    norm_layer=norm_layer,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.head_drop = nn.Dropout(self.drop_prob)
        self.final_layer = nn.Linear(self.embed_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset submodule parameters and draw ``cls_token``/``pos_embed``."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        nn.init.normal_(self.cls_token, mean=0.0, std=self.init_std)
        nn.init.normal_(self.pos_embed, mean=0.0, std=self.init_std)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Decode covert-speech EEG windows with ``FAST``.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": cls_out, "cls_token": cls_out}``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits ``(batch, n_outputs)``, or the ``[CLS]`` feature dictionary
            when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"FAST expects 3-D input (batch, n_chans, n_times), got {x.shape}."
            )
        check_n_chans(x, self.n_chans, "FAST")
        batch_size, n_chans, _ = x.shape
        # Extract sliding temporal windows: (batch * n_windows, n_chans, window_size)
        windows = x.unfold(-1, self.window_size, self.window_stride)
        n_win = windows.size(2)
        flat_win = windows.permute(0, 2, 1, 3).reshape(
            batch_size * n_win, n_chans, self.window_size
        )

        # Encode each functional cortical zone independently: Z x (batch * n_win, cnn_dim)
        zone_feats = [encoder(flat_win) for encoder in self.zone_encoders]
        # Fuse zones per time step into embed_dim tokens: (batch, n_win, embed_dim)
        tokens = self.zone_proj(torch.cat(zone_feats, dim=-1)).reshape(
            batch_size, n_win, self.embed_dim
        )

        # Prepend [CLS] token and add learned window positional embeddings: (batch, 1 + n_win, D)
        cls_tok = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat((cls_tok, tokens), dim=1) + self.pos_embed

        # Contextualize across sliding windows with pre-norm Transformer stages
        for block in self.blocks:
            tokens = block(tokens)
        cls_out = tokens[:, 0]
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": cls_out,
                "cls_token": cls_out,
            }
            return out
        # Dropout and linear classification head: (batch, n_outputs)
        return self.final_layer(self.head_drop(cls_out))


class _ZoneConvStem(nn.Module):
    """Four-layer 2-D spatio-temporal CNN stem for one functional cortical zone.

    Steps: select zone channels ``(N, C_z, W)`` -> ``Conv2d(1, F, (1, k))`` ->
    ``Conv2d(F, F, (C_z, 1), bias=False)`` -> two ``"same"``-padded
    ``Conv2d(F, F, (1, k), bias=False)`` -> activation -> mean over remaining
    time steps ``W - k + 1``.
    Input shape: ``(batch * n_windows, n_chans, window_size)``.
    Output shape: ``(batch * n_windows, cnn_dim)``.
    """

    def __init__(
        self,
        channel_indices: list[int],
        cnn_dim: int,
        temporal_kernel_size: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        n_zone_chans = len(channel_indices)
        pad = temporal_kernel_size // 2
        self.register_buffer(
            "ch_idx", torch.tensor(channel_indices, dtype=torch.long), persistent=False
        )
        self.cnn1 = nn.Conv2d(
            1, cnn_dim, kernel_size=(1, temporal_kernel_size), bias=True
        )
        self.cnn2 = nn.Conv2d(
            cnn_dim, cnn_dim, kernel_size=(n_zone_chans, 1), bias=False
        )
        self.cnn3 = nn.Conv2d(
            cnn_dim,
            cnn_dim,
            kernel_size=(1, temporal_kernel_size),
            padding=(0, pad),
            bias=False,
        )
        self.cnn4 = nn.Conv2d(
            cnn_dim,
            cnn_dim,
            kernel_size=(1, temporal_kernel_size),
            padding=(0, pad),
            bias=False,
        )
        self.act = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Select zone channels as 4-D tensor: (N, 1, C_z, window_size)
        zone_x = x.index_select(1, self.ch_idx).unsqueeze(1)
        # Temporal + spatial + two temporal convolutions: (N, cnn_dim, 1, W')
        h = self.cnn4(self.cnn3(self.cnn2(self.cnn1(zone_x))))
        # Non-linearity and global mean over window steps: (N, cnn_dim)
        return self.act(h).squeeze(2).mean(dim=-1)


# Canonical 8 neuroanatomical functional cortical zones of FAST on 10-20 / 10-05
# EEG montages (Jiang et al., IEEE JBHI 2026, BCI Competition 2020 Track #3).
_FAST_CANONICAL_ZONES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Pre-frontal", ("AF7", "FP1", "FPZ", "FP2", "AF8", "AF3", "AF4", "AFZ")),
    ("Frontal", ("F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "F9", "F10")),
    ("Pre-central", ("FC1", "FC2", "FC3", "FC4", "FC5", "FC6", "FCZ")),
    ("Central", ("C1", "C2", "C3", "CZ", "C4", "C5", "C6")),
    ("Post-central", ("CP1", "CP2", "CP3", "CPZ", "CP4", "CP5", "CP6")),
    (
        "Temporal",
        (
            "T7",
            "T8",
            "T3",
            "T4",
            "T5",
            "T6",
            "FT7",
            "FT8",
            "TP7",
            "TP8",
            "TP9",
            "TP10",
            "FT9",
            "FT10",
        ),
    ),
    (
        "Parietal",
        (
            "P1",
            "P2",
            "P3",
            "P4",
            "PZ",
            "P5",
            "P6",
            "P7",
            "P8",
            "P9",
            "P10",
            "PO3",
            "PO4",
            "PO7",
            "PO8",
            "POZ",
        ),
    ),
    ("Occipital", ("O1", "O2", "OZ", "POZ", "I1", "I2", "IZ")),
)


def _match_zone_index(label: str) -> int | None:
    """Map an upper-cased 10-20 / 10-05 channel label to one of the 8 FAST zones."""
    norm = re.sub(r"^EEG[\s:_-]*", "", label.strip().upper())
    norm = re.split(r"[-/]", norm, maxsplit=1)[0]
    norm = re.sub(r"[^A-Z0-9]", "", norm)
    if not norm:
        return None
    # Note: in BCI2020 Track 3, POz sits in Occipital while PO3/4/7/8 sit in Parietal
    if norm == "POZ":
        return 7
    for z_idx, (_, members) in enumerate(_FAST_CANONICAL_ZONES):
        if norm in members:
            return z_idx
    for prefix, z_idx in (
        ("FP", 0),
        ("AF", 0),
        ("FC", 2),
        ("FT", 5),
        ("TP", 5),
        ("CP", 4),
        ("PO", 6),
        ("F", 1),
        ("C", 3),
        ("T", 5),
        ("P", 6),
        ("O", 7),
    ):
        if norm.startswith(prefix) and len(norm) <= 4:
            return z_idx
    return None


def _partition_functional_zones(
    n_chans: int,
    chs_info: list[dict] | None,
    fallback_zones: int,
) -> list[list[int]]:
    """Partition ``0..n_chans-1`` into non-empty functional cortical zones."""
    if isinstance(chs_info, (list, tuple)) and len(chs_info) >= n_chans:
        buckets: list[list[int]] = [[] for _ in range(len(_FAST_CANONICAL_ZONES))]
        unmatched: list[int] = []
        for idx, ch in enumerate(chs_info[:n_chans]):
            name = ch.get("ch_name", "") if isinstance(ch, dict) else ""
            z_idx = _match_zone_index(str(name)) if name else None
            if z_idx is not None:
                buckets[z_idx].append(idx)
            else:
                unmatched.append(idx)
        active = [b for b in buckets if b]
        if active:
            if unmatched:
                active.append(unmatched)
            return active

    n_groups = min(max(1, fallback_zones), n_chans)
    groups: list[list[int]] = [[] for _ in range(n_groups)]
    for idx in range(n_chans):
        groups[(idx * n_groups) // n_chans].append(idx)
    return [g for g in groups if g]
