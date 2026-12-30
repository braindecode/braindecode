# Authors: Matin Fallahi
#          Patricia Arias-Cabarcos
#          Thorsten Strufe
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: MIT
# Adapted from https://github.com/kit-ps/NeuroShield-FM (commit a179a0ef, MIT).
# Copyright (c) 2026 Karlsruhe Institute of Technology (KIT), Matin Fallahi,
# Patricia Arias-Cabarcos, and Thorsten Strufe
"""NeuroShieldFM: dual-stage temporal and geometry-aware channel EEG foundation model."""

from __future__ import annotations

import math
from typing import Annotated, Dict, Literal, Optional, Union

import torch
import torch.nn.functional as F
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import (
    check_ch_mask,
    pack_channels,
    unpack_channels,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    check_divisible,
    chs_info_positions,
    warn_if_sfreq_differs,
)
from braindecode.modules import (
    FeedForwardBlock,
    MultiHeadAttention,
    PatchTokenizer,
    PreNormTransformerBlock,
)


class NeuroShieldFM(EEGModuleMixin, nn.Module, license="mit"):
    r"""NeuroShieldFM from Fallahi et al. (2026) [neuroshieldfm]_.

    :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model` :bdg-dark-line:`Channel`

    .. figure:: ../_static/model/neuroshield_fm_arch.png
        :align: center
        :alt: NeuroShieldFM dual-stage transformer architecture
        :width: 1000px

        NeuroShieldFM dual-stage temporal and geometry-aware channel
        transformer, reproduced from ``kit-ps/NeuroShield-FM`` (MIT License).

    .. versionadded:: 2.2

    A device-agnostic EEG foundation model originally developed for brainwave
    authentication across heterogeneous headsets, electrode counts, missing
    channels, and window lengths. Adapted from ``BrainWaveTokEmbEncoder`` in
    the official MIT-licensed repository (``kit-ps/NeuroShield-FM``, commit
    ``a179a0ef``).

    .. rubric:: Architecture Overview

    NeuroShieldFM factorizes spatio-temporal EEG encoding into two sequential
    transformer stages: a per-channel temporal transformer with bidirectional
    ALiBi relative-distance biases [alibi]_, followed by a geometry-aware
    channel transformer conditioned on 3D electrode coordinates. With ``B`` the
    batch size, ``C = n_chans``, ``T = n_times``, ``P`` the number of
    non-overlapping temporal patches of length ``patch_size`` (rounded
    according to ``on_non_divisible``), and ``D = embed_dim``::

        x (B, C, T), pos (B or 1, C, 3)
        -> PatchTokenizer (non-overlapping patches)      (B, C, P, patch_size)
        -> pack real channels (if ch_mask)               (N_real, P, patch_size)
        -> patch_embed (2-layer MLP)                     (N_real, P, D)
        -> prepend temporal_cls_token                    (N_real, 1 + P, D)
        -> temporal_encoder (ALiBi pre-norm blocks)      (N_real, 1 + P, D)
        -> temporal CLS summary, unpack channels         (B, C, D)
        -> + pos_coord(pos * coord_scale)                (B, C, D)
        -> prepend channel_cls_token                     (B, 1 + C, D)
        -> channel_encoder (pre-norm blocks, ch_mask)    (B, 1 + C, D)
        -> channel CLS token (+ optional L2 norm)        (B, D)
        -> final_layer                                   (B, n_outputs) or (B, D)

    .. rubric:: Macro Components

    - ``NeuroShieldFM.patch_tokenizer`` **Temporal Patching**

      *Operations:* Splits each channel into non-overlapping temporal patches of
      length ``patch_size`` (50 samples = 100 ms at 500 Hz), padding or
      cropping non-divisible windows according to ``on_non_divisible`` (default
      ``"pad"``, matching the reference). *Role:* Enables variable-length
      windows without resizing any weight matrix.

    - ``NeuroShieldFM.patch_embed`` **Patch Encoder**

      *Operations:* Two-layer MLP
      ``Linear(patch_size, embed_dim) -> activation -> Linear(embed_dim, embed_dim)``
      without extra normalization (the reference ``mlp_patch`` embedder).
      *Role:* Maps raw temporal patch waveforms into ``embed_dim`` tokens.

    - ``NeuroShieldFM.temporal_encoder`` **Temporal Transformer with ALiBi**

      *Operations:* Stack of ``temporal_depth`` pre-norm transformer blocks
      operating independently on each channel's sequence
      ``[CLS_t, p_1, ..., p_P]``. Bidirectional ALiBi attention biases
      :math:`b_{h,i,j} = -m_h |i - j|` (with geometric head slopes :math:`m_h`)
      are added to every head's attention logits. *Role:* Summarizes each
      channel's temporal dynamics into a single vector ``(B, C, D)`` while
      extrapolating smoothly to unseen window lengths.

    - ``NeuroShieldFM.pos_coord`` **3D Coordinate Position Encoder**

      *Operations:* Scales 3D electrode coordinates by ``coord_scale`` (default
      ``100.0``, metres to centimetres) and maps ``(x, y, z)`` through a
      two-layer MLP ``Linear(3, embed_dim) -> activation -> Linear(embed_dim, embed_dim)``.
      *Role:* Injects continuous 3D scalp geometry so arbitrary electrode
      layouts and channel orderings share one encoder without a fixed channel
      vocabulary.

    - ``NeuroShieldFM.channel_encoder`` **Geometry-Aware Channel Transformer**

      *Operations:* Stack of ``channel_depth`` pre-norm transformer blocks over
      ``[CLS_c, c_1, ..., c_C]``, masking padded channels via ``ch_mask``.
      The output CLS token is optionally L2-normalized (``normalize_embedding=True``,
      matching the reference ``emb_norm="l2"`` for cosine-similarity
      authentication). *Role:* Aggregates variable channel sets into a single
      device-agnostic representation.

    - ``NeuroShieldFM.final_layer`` **Classification / Embedding Head**

      *Operations:* ``nn.Linear(embed_dim, n_outputs)`` when ``n_outputs > 0``,
      or ``nn.Identity()`` when ``n_outputs == 0`` (pure authentication
      embedding mode). *Role:* Projects embeddings to downstream task logits or
      returns the L2-normalized authentication embedding directly; replaceable
      via :meth:`reset_head`.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Non-overlapping ``patch_size`` windows (50 samples = 100 ms
      at 500 Hz) encoded per channel with bidirectional ALiBi relative distance
      biases, supporting variable recording lengths at inference.
    - **Spatial:** Continuous 3D electrode coordinates in metres (MNE head /
      ``standard_1005`` / ``biosemi256`` template frame), scaled by
      ``coord_scale=100`` and projected by ``pos_coord``. Missing channels in
      mixed-montage batches are masked via ``ch_mask``.
    - **Spectral:** No explicit spectral transform; temporal frequency
      characteristics are learned directly from raw time-domain patches.

    .. rubric:: Additional Mechanisms

    - **Input requirements (pretrained recipe):** Common-average reference,
      50 Hz and 60 Hz notch filters, 1–45 Hz band-pass filter, resampled to
      **500 Hz**, in **microvolts (µV)**. The authors reject windows whose
      99.5th percentile of ``|x|`` lies outside ``[0.5, 400] µV`` and clip
      retained windows to ``[-400, +400] µV``; no hidden per-channel
      normalization is applied (``chan_norm="none"``).
    - **Reference naming and equivalence:** Parameters ``patch_size`` and
      ``drop_prob`` correspond to ``patch_len`` and ``dropout`` in
      ``BrainWaveTokEmbEncoder``. Both transformer stages use
      :class:`~braindecode.modules.PreNormTransformerBlock` with
      :class:`~braindecode.modules.MultiHeadAttention` and
      :class:`~braindecode.modules.FeedForwardBlock`, which split the
      reference's fused QKV matrices into separate ``queries``, ``keys``, and
      ``values`` linear layers without changing the computation.
    - **Omitted HPO-only options:** The reference training script
      (``eeg_auth_train_optuna.py``) also included Optuna search alternatives
      (``linear``, ``cnn_simple``, and ``cnn_multiscale`` patch embedders,
      ``clip_value``, ``chan_norm``, training-time batch-sync ``mask_ratio``,
      and silent ``nan_to_num`` replacement) that are unused by the released
      foundation model and omitted here; unmasked ``NaN``/``Inf`` inputs are
      not silently zeroed.

    .. rubric:: Pretrained Weights

    The authors release an MIT-licensed foundation checkpoint
    (``replicate_best_trial_varlen_final.pth``, SHA-256
    ``ed40e281761299fdb6172e9b35bd4b7c780c5d38f3e6ce05068785bddd16b8ee``)
    trained with supervised contrastive loss on 14,965 subjects from TUH EEG,
    DVS-rsEEG (``ds005385``), and PREDICT (``ds005486``) at 500 Hz with
    variable crop lengths (200–1,000 samples). Its default hyperparameters
    match this class's defaults (``embed_dim=128``, ``num_heads=8``,
    ``temporal_depth=4``, ``channel_depth=6``, ``patch_size=50``,
    ``coord_scale=100.0``, ``normalize_embedding=True``). Once re-hosted in
    braindecode format on the Hugging Face Hub, it loads directly with
    :meth:`from_pretrained` (use ``n_outputs=0`` for raw 128-D L2-normalized
    authentication embeddings, or ``n_outputs=k`` to attach a classification
    head)::

        from braindecode.models import NeuroShieldFM

        model = NeuroShieldFM.from_pretrained("braindecode/neuroshield-fm", n_outputs=0)
        embeddings = model(eeg_uv, pos=electrode_xyz, ch_mask=valid_channels)

    Parameters
    ----------
    patch_size : int, default=50
        Number of time samples per non-overlapping temporal patch
        (``patch_len`` in the reference; 50 samples = 100 ms at 500 Hz).
    embed_dim : int, default=128
        Token embedding dimension for both temporal and channel transformers.
    num_heads : int, default=8
        Number of attention heads in both transformers; must divide
        ``embed_dim``.
    temporal_depth : int, default=4
        Number of pre-norm ALiBi transformer blocks in the temporal encoder.
    channel_depth : int, default=6
        Number of pre-norm transformer blocks in the geometry-aware channel
        encoder.
    mlp_ratio : int, default=4
        Feed-forward hidden dimension multiplier (``dim_feedforward =
        embed_dim * mlp_ratio``).
    drop_prob : float, default=0.1
        Dropout probability applied in attention and feed-forward blocks
        (``dropout`` in the reference).
    activation : type[nn.Module], default=nn.GELU
        Activation class used in ``patch_embed`` and ``pos_coord`` MLPs.
    ffn_activation : type[nn.Module], default=nn.ReLU
        Activation class used inside the transformer feed-forward blocks
        (both temporal and channel encoders use ReLU in the reference).
    norm_eps : float, default=1e-5
        Epsilon for every :class:`~torch.nn.LayerNorm` in the transformer
        blocks.
    coord_scale : float or None, default=100.0
        Static multiplicative scale applied to 3D electrode coordinates before
        ``pos_coord`` (100.0 converts metres to centimetres; ``None`` disables
        scaling).
    normalize_embedding : bool, default=True
        Whether to L2-normalize the channel CLS embedding (``emb_norm="l2"``
        in the reference) before returning features or passing to
        ``final_layer``.
    emb_norm_eps : float, default=1e-12
        Numerical floor epsilon for L2 embedding normalization.
    cls_init_std : float, default=1.0
        Standard deviation of the normal initialization for
        ``temporal_cls_token`` and ``channel_cls_token`` (``1.0`` matches
        ``torch.randn`` in the reference).
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How to handle input lengths not divisible by ``patch_size``:
        right zero-pad (``"pad"``, matching the reference), drop trailing
        samples (``"crop"``), or raise ``ValueError`` (``"error"``).
    channel_strategy : str, default="native"
        Montage adaptation strategy; see
        :class:`~braindecode.models.base.EEGModuleMixin`. NeuroShieldFM reads
        arbitrary montages natively via 3D positions, so ``"native"`` is the
        standard choice.
    channel_strategy_kwargs : dict or None, default=None
        Optional keyword arguments for ``channel_strategy``.

    References
    ----------
    .. [neuroshieldfm] Fallahi, M., Arias-Cabarcos, P., & Strufe, T. (2026).
       NeuroShield: A Device-Agnostic Foundation Model for EEG Authentication.
       https://github.com/kit-ps/NeuroShield-FM
    .. [alibi] Press, O., Smith, N. A., & Lewis, M. (2022).
       Train Short, Test Long: Attention with Linear Biases Enables Input
       Length Extrapolation. ICLR 2022. https://arxiv.org/abs/2108.12409
    """

    _time_axis = "free"
    _channel_axis = (
        "fixed"  # fixed: default_pos is sized by n_chans unless pos is given
    )
    _dynamic_chan_kwarg = "pos"
    _allows_zero_n_outputs = True
    __constants__ = ["_alibi_slopes", "_default_pos"]

    _default_pos: Optional[tuple[tuple[float, float, float], ...]]
    _alibi_slopes: tuple[float, ...]
    coord_scale: Optional[float]

    def __init__(
        self,
        # Braindecode signal parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model-specific parameters (defaults: released NeuroShield checkpoint)
        patch_size: PositiveInt = 50,
        embed_dim: PositiveInt = 128,
        num_heads: PositiveInt = 8,
        temporal_depth: PositiveInt = 4,
        channel_depth: PositiveInt = 6,
        mlp_ratio: PositiveInt = 4,
        drop_prob: Probability = 0.1,
        activation: type[nn.Module] = nn.GELU,
        ffn_activation: type[nn.Module] = nn.ReLU,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        coord_scale: Annotated[PositiveFloat, Field(allow_inf_nan=False)]
        | None = 100.0,
        normalize_embedding: bool = True,
        emb_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-12,
        cls_init_std: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1.0,
        on_non_divisible: Literal["pad", "crop", "error"] = "pad",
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

        check_divisible(embed_dim=embed_dim, num_heads=num_heads)
        # Released foundation checkpoint was pretrained at 500 Hz.
        warn_if_sfreq_differs("NeuroShieldFM", self._sfreq, 500.0)

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.temporal_depth = temporal_depth
        self.channel_depth = channel_depth
        self.mlp_ratio = mlp_ratio
        self.drop_prob = drop_prob
        self.coord_scale = float(coord_scale) if coord_scale is not None else None
        self.normalize_embedding = normalize_embedding
        self.emb_norm_eps = emb_norm_eps
        self.cls_init_std = cls_init_std
        self.on_non_divisible = on_non_divisible

        # Store default coordinates and fixed ALiBi slopes as immutable Python
        # tuples so meta-device construction -> to_empty() -> load_state_dict()
        # preserves them without uninitialized non-persistent buffers.
        if self._chs_info is not None and len(self._chs_info) == 0:
            raise ValueError("chs_info must not be empty.")
        with torch.device("cpu"):
            raw_pos = chs_info_positions(self._chs_info, "NeuroShieldFM")
        self._default_pos = (
            tuple((float(r[0]), float(r[1]), float(r[2])) for r in raw_pos.tolist())
            if raw_pos is not None
            else None
        )
        self._alibi_slopes = _alibi_slopes(num_heads)

        known_n_times = self._signal_param("n_times")
        self.patch_tokenizer = PatchTokenizer(
            patch_size=patch_size,
            n_times=known_n_times if known_n_times is not None else patch_size,
            learnable=False,
            on_non_divisible=on_non_divisible,
        )
        self.patch_embed = nn.Sequential(
            nn.Linear(patch_size, embed_dim),
            activation(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.temporal_cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.temporal_encoder = nn.ModuleList(
            [
                PreNormTransformerBlock(
                    embed_dim,
                    MultiHeadAttention(embed_dim, num_heads, drop_prob),
                    FeedForwardBlock(
                        embed_dim,
                        expansion=mlp_ratio,
                        drop_p=drop_prob,
                        activation=ffn_activation,
                    ),
                    drop_prob,
                    eps=norm_eps,
                )
                for _ in range(temporal_depth)
            ]
        )

        # 3: continuous (x, y, z) electrode coordinates.
        self.pos_coord = nn.Sequential(
            nn.Linear(3, embed_dim),
            activation(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.channel_cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.channel_encoder = nn.ModuleList(
            [
                PreNormTransformerBlock(
                    embed_dim,
                    MultiHeadAttention(embed_dim, num_heads, drop_prob),
                    FeedForwardBlock(
                        embed_dim,
                        expansion=mlp_ratio,
                        drop_p=drop_prob,
                        activation=ffn_activation,
                    ),
                    drop_prob,
                    eps=norm_eps,
                )
                for _ in range(channel_depth)
            ]
        )

        self.final_layer: nn.Module = (
            nn.Linear(embed_dim, self.n_outputs)
            if self.n_outputs > 0
            else nn.Identity()
        )

        # In "pad" mode forward pads any T >= 1 arithmetically (no grid snap needed).
        self._n_times_step = 1 if on_non_divisible == "pad" else patch_size
        self._snaps_in_prepare_inputs = False
        self._min_n_times = 1 if on_non_divisible == "pad" else patch_size

        self._init_parameters()

    def _init_parameters(self) -> None:
        """Initialize the temporal and channel CLS tokens from N(0, cls_init_std^2)."""
        nn.init.normal_(self.temporal_cls_token, std=self.cls_init_std)
        nn.init.normal_(self.channel_cls_token, std=self.cls_init_std)

    def reset_head(self, n_outputs: int) -> None:
        """Replace ``final_layer`` for ``n_outputs`` classes (``0`` for identity embeddings)."""
        self.final_layer = (
            nn.Linear(self.embed_dim, n_outputs) if n_outputs > 0 else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: Optional[torch.Tensor] = None,
        ch_mask: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Encode EEG windows into class logits or authentication embeddings.

        Parameters
        ----------
        x : torch.Tensor
            EEG tensor of shape ``(batch, n_chans, n_times)``.
        pos : torch.Tensor, optional
            3D electrode coordinates in metres, of shape
            ``(batch, n_chans, 3)``, ``(1, n_chans, 3)``, or ``(n_chans, 3)``.
            Defaults to the positions extracted from ``chs_info``.
        ch_mask : torch.Tensor, optional
            Boolean mask of shape ``(batch, n_chans)`` flagging valid channels
            (``True``) vs. padded slots (``False``); see
            :func:`~braindecode.functional.check_ch_mask`.
        return_features : bool, default=False
            If ``True``, return ``{"features", "cls_token", "tokens"}`` where
            ``"features"`` and ``"cls_token"`` hold the ``(batch, embed_dim)``
            channel CLS embedding (L2-normalized when ``normalize_embedding=True``)
            and ``"tokens"`` holds the ``(batch, n_chans, embed_dim)``
            per-channel output tokens (zero on padded channels).

        Returns
        -------
        torch.Tensor or dict of str to torch.Tensor
            Logits ``(batch, n_outputs)`` (or embeddings ``(batch, embed_dim)``
            when ``n_outputs=0``), or the feature dictionary when
            ``return_features=True``.
        """
        batch_size, n_chans, _ = x.shape
        # Validate optional channel mask: (B, C) bool or None.
        mask = check_ch_mask(ch_mask, x)

        # Resolve 3D electrode coordinates: (B or 1, C, 3).
        if pos is None:
            if self._default_pos is None:
                raise ValueError(
                    "NeuroShieldFM needs 3D electrode positions: pass pos to "
                    "forward, or build the model with chs_info containing "
                    "finite non-zero loc[:3]."
                )
            pos = torch.tensor(
                self._default_pos, device=x.device, dtype=x.dtype
            ).unsqueeze(0)  # (1, C, 3)
        else:
            if pos.dim() == 2:
                pos = pos.unsqueeze(0)  # (1, C, 3)
            if pos.dim() != 3 or pos.shape[0] not in (1, batch_size):
                raise ValueError(
                    f"pos must have shape (batch, {n_chans}, 3), "
                    f"(1, {n_chans}, 3), or ({n_chans}, 3), got {list(pos.shape)}."
                )
        if pos.shape[1] != n_chans or pos.shape[2] != 3:
            raise ValueError(
                f"pos must have shape (batch, {n_chans}, 3) or ({n_chans}, 3), "
                f"got {list(pos.shape)}."
            )
        pos = pos.to(device=x.device, dtype=x.dtype)  # (B or 1, C, 3)

        # Zero padded signal and coordinate slots before patching/MLP so NaNs never spread.
        chan_attn_mask: Optional[torch.Tensor] = None
        if mask is not None:
            x = x.masked_fill(~mask[:, :, None], 0.0)  # (B, C, T)
            pos = pos.expand(batch_size, n_chans, 3).masked_fill(
                ~mask[:, :, None], 0.0
            )  # (B, C, 3)
            key_mask = F.pad(mask, (1, 0), value=True)  # (B, 1 + C), CLS first
            chan_attn_mask = key_mask[:, None, None, :]  # (B, 1, 1, 1 + C)

        # Stage 1: Temporal patching and per-channel ALiBi transformer.
        # Non-overlapping patches: (B, C, P, patch_size).
        patches = self.patch_tokenizer(x)
        # Drop padded channels before temporal encoding: (N_real, P, patch_size).
        packed_patches = pack_channels(patches, mask)
        # Patch MLP embedding: (N_real, P, D).
        patch_tokens = self.patch_embed(packed_patches)
        # Prepend temporal CLS token: (N_real, 1 + P, D).
        temporal_cls = self.temporal_cls_token.expand(
            patch_tokens.shape[0], 1, self.embed_dim
        )
        seq = torch.cat([temporal_cls, patch_tokens], dim=1)  # (N_real, 1 + P, D)

        # Bidirectional ALiBi attention bias: (1, num_heads, 1 + P, 1 + P).
        # Keep at least float32 precision without downcasting float64 inputs.
        n_tokens = seq.shape[1]
        alibi_dtype = torch.promote_types(seq.dtype, torch.float32)
        positions = torch.arange(n_tokens, device=x.device, dtype=alibi_dtype)
        dist = (positions[None, :] - positions[:, None]).abs()  # (1 + P, 1 + P)
        alibi_slopes = torch.tensor(
            self._alibi_slopes, device=x.device, dtype=alibi_dtype
        )  # (num_heads,)
        alibi_bias = (
            -alibi_slopes.view(1, self.num_heads, 1, 1)
            * dist.view(1, 1, n_tokens, n_tokens)
        ).to(dtype=seq.dtype)

        # Temporal transformer layers: (N_real, 1 + P, D).
        for block in self.temporal_encoder:
            seq = block.forward_masked(seq, alibi_bias)
        # Extract temporal CLS summary and unpack to (B, C, D).
        channel_summaries = unpack_channels(seq[:, 0], mask, n_chans)

        # Stage 2: Geometry-aware channel transformer.
        # Scale coordinates (e.g. m -> cm) and embed: (B or 1, C, D).
        pos_scaled = pos * self.coord_scale if self.coord_scale is not None else pos
        pos_emb = self.pos_coord(pos_scaled)  # (B or 1, C, D)
        # Add coordinate embedding to channel tokens and prepend channel CLS: (B, 1 + C, D).
        channel_cls = self.channel_cls_token.expand(batch_size, 1, self.embed_dim)
        tokens = torch.cat([channel_cls, channel_summaries + pos_emb], dim=1)

        # Channel transformer layers with optional ch_mask: (B, 1 + C, D).
        for block in self.channel_encoder:
            tokens = (
                block(tokens)
                if chan_attn_mask is None
                else block.forward_masked(tokens, chan_attn_mask)
            )

        # Extract channel CLS readout and apply optional L2 normalization: (B, D).
        emb = tokens[:, 0]
        if self.normalize_embedding:
            emb = F.normalize(emb, p=2, dim=-1, eps=self.emb_norm_eps)

        if return_features:
            # Per-channel encoded tokens, zeroed on padded slots: (B, C, D).
            ch_tokens = tokens[:, 1:]
            if mask is not None:
                ch_tokens = ch_tokens.masked_fill(~mask[:, :, None], 0.0)
            return {"features": emb, "cls_token": emb, "tokens": ch_tokens}

        # Downstream head: (B, n_outputs) or (B, D) when n_outputs == 0.
        return self.final_layer(emb)


def _alibi_slopes(num_heads: int) -> tuple[float, ...]:
    """Geometric ALiBi head slopes from Press et al. (2022) [alibi]_.

    Returns a tuple of ``num_heads`` positive floats.
    """
    closest_pow2 = 2 ** int(math.floor(math.log2(num_heads)))
    start = 2.0 ** (-(2.0 ** -(math.log2(closest_pow2) - 3.0)))
    slopes = [start * (start**i) for i in range(closest_pow2)]
    if closest_pow2 < num_heads:
        extra_start = 2.0 ** (-(2.0 ** -(math.log2(2 * closest_pow2) - 3.0)))
        extra = [extra_start * (extra_start**i) for i in range(0, 2 * closest_pow2, 2)]
        slopes.extend(extra[: num_heads - closest_pow2])
    return tuple(float(s) for s in slopes)
