# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""UniNTFM unified dual-domain brain-region MoE foundation model for EEG."""

from __future__ import annotations

import math
import re
from typing import Annotated

import torch
import torch.nn.functional as F
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import apply_rotary, rotary_angles, rotary_frequencies
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    check_bounds,
    check_divisible,
    check_n_chans,
)
from braindecode.modules import DropPath, FeedForwardBlock


class UniNTFM(EEGModuleMixin, nn.Module):
    r"""UniNTFM from Chen et al (2026) [chen2026unintfm]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer` :bdg-success:`Convolution` :bdg-dark-line:`Channel`

    :Application: General
    :Modality: EEG
    :Task: Classification, Embedding
    :Sampling rate: 250 Hz
    :Inputs: n_chans, n_outputs

    .. figure:: ../_static/model/unintfm_arch.png
       :align: center
       :alt: UniNTFM Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of **Uni-NTFM** (*A Unified Foundation
    Model for EEG Signal Representation Learning*) from Chen et al.
    (*ICLR 2026*) [chen2026unintfm]_.

    .. rubric:: Architecture Overview

    ``UniNTFM`` organizes scalp EEG electrodes into ``n_regions`` anatomical
    brain regions (Frontal, Central, Parietal, Temporal, Occipital) with up to
    ``max_electrodes_per_region`` slots per region, extracts paired temporal
    and multi-band spectral embeddings per electrode slot, fuses both domains
    through bidirectional cross-attention, adds hierarchical region,
    intra-region electrode, and sequence positional embeddings, and encodes
    the resulting ``L = n_regions * max_electrodes_per_region`` token sequence
    with a rotary Mixture-of-Experts (MoE) Transformer::

        (batch, n_chans, n_times)
          -> slot_map (5-region anatomical routing + padding mask) -> (batch, L, n_times)
          ├──> time_projection (2-layer Conv1d+BN + AdaptiveAvgPool1d + Linear + LN)
          └──> real-valued DFT band power (n_freq_bands) -> freq_projection (MLP + LN)
          -> fusion (bidirectional Time<->Freq cross-attention + FFNs + concat proj + LN)
          -> + region_embedding + intra_region_pos_embedding + positional_embedding
          -> embed_drop -> n_layers _DualDomainStage (RoPE masked self-attention +
               sparse Top-K MoE / dense FFN)
          -> norm -> masked mean over active electrode slots -> head_drop -> final_layer
          -> (batch, n_outputs)

    .. rubric:: Macro Components

    - ``UniNTFM.region_projector`` **(Dual-Domain Region-Electrode Projector)**

      - *Operations:* For every routed electrode slot ``(batch * L, n_times)``,
        a two-stage 1-D convolutional stem (``Conv1d -> BatchNorm1d ->
        activation`` with kernels ``time_conv_kernel_sizes`` followed by global
        average pooling and a linear map) yields temporal embeddings, while a
        portable real-valued one-sided DFT computes mean power across
        ``n_freq_bands`` equally spaced bands in ``[freq_min, freq_max]`` Hz
        and projects them through a two-layer MLP. Both streams share a
        :class:`torch.nn.LayerNorm`.
      - *Role:* Aligns waveform dynamics and canonical spectral band power of
        each electrode into a shared ``embed_dim`` representation.

    - ``UniNTFM.fusion`` **(Bidirectional Dual-Domain Cross-Attention Fusion)**

      - *Operations:* First, normalized temporal tokens query normalized
        spectral tokens with a residual connection and a shared
        :class:`~braindecode.modules.FeedForwardBlock`; second, normalized
        spectral tokens query the updated temporal tokens with a residual
        connection and FFN; finally, the two ``embed_dim`` streams are
        concatenated to width ``2 * embed_dim``, linearly projected back to
        ``embed_dim``, and layer-normalized.
      - *Role:* Enables deep bidirectional time-frequency interaction before
        spatial-topological contextualization.

    - ``UniNTFM.stages`` **(RoPE Sparse Mixture-of-Experts Transformer Stack)**

      - *Operations:* Adds learned ``region_embedding``,
        ``intra_region_pos_embedding``, and ``positional_embedding``, then
        applies ``n_layers`` pre-norm :class:`_DualDomainStage` modules. Each
        stage performs multi-head self-attention with optional half-split
        rotary positional encodings (:func:`~braindecode.functional.apply_rotary`)
        and key masking over empty region slots, stochastic depth
        (:class:`~braindecode.modules.DropPath`), and either a top-k routed
        :class:`_SparseMoERouter` (whose experts are shared
        :class:`~braindecode.modules.FeedForwardBlock` modules) or a dense
        :class:`~braindecode.modules.FeedForwardBlock`.
      - *Role:* Models cross-region neural interactions while specializing
        sparse FFN experts across cortical zones and signal regimes.

    - ``UniNTFM.norm``, ``UniNTFM.head_drop``, and ``UniNTFM.final_layer``
      **(Masked-Pool Readout Head)**

      - *Operations:* Final :class:`torch.nn.LayerNorm` over the ``L`` region
        tokens, masked mean pooling over active (non-padded) electrode slots,
        dropout, and a linear projection to ``n_outputs``.
      - *Role:* Downstream classification or regression readout over variable
        montages and window lengths.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Variable-length 1-D convolutional stem with adaptive global
      average pooling accepts arbitrary window lengths
      ``n_times >= max(2, max(time_conv_kernel_sizes))`` without resizing
      weights.
    - **Spatial:** ``chs_info`` labels matching the 10-20 / 10-05 system are
      routed into the five canonical cortical lobes (Frontal, Central,
      Parietal, Temporal, Occipital) with unused slots masked out of attention
      keys and readout pooling; montages without recognizable labels are
      distributed deterministically across the ``n_regions`` regions.
      Hierarchical ``region_embedding``, ``intra_region_pos_embedding``, and
      ``positional_embedding`` preserve macro-region and electrode-slot
      identity.
    - **Spectral:** Portable real-valued cosine/sine DFT power spectrum
      computed without complex tensor operations, aggregated into
      ``n_freq_bands`` linear frequency bands via a dense indicator matrix
      (zero data-dependent control flow).

    .. rubric:: Additional Mechanisms

    - **Paper scaling presets:** [chen2026unintfm]_ defines four sizes over
      ``n_regions=5``: *Tiny* (57 M, ``embed_dim=256, n_layers=12,
      n_experts=8``, the default here with ``n_heads=8``), *Small* (427 M,
      ``embed_dim=512, n_layers=12, n_experts=16``), *Middle* (912 M,
      ``embed_dim=512, n_layers=26, n_experts=16``), and *Large* (1.9 B,
      ``embed_dim=768, n_layers=24, n_experts=16``); the reference training
      configuration also uses ``embed_dim=768, n_layers=13, n_heads=24,
      n_experts=16, top_k_experts=2``.
    - **Graph-safe sparse MoE and spectral bands:** Expert routing evaluates
      experts with a dense top-k scattered weight matrix rather than dynamic
      boolean indexing, and band-power pooling uses a dense mask matrix rather
      than ``mask.any()`` branching, ensuring clean ``torch.jit.script``,
      ``torch.export``, ``bfloat16``, and ONNX tracing.
    - **Downstream encoder scope:** Pretraining-only masked reconstruction
      heads, the learnable ``[MASK]`` token, and the unused ``raw_projection``
      branch from self-supervised pretraining are omitted in this downstream
      classification/regression encoder.
    - **Channel strategies:** Accepts ``channel_strategy`` and
      ``channel_strategy_kwargs`` through
      :class:`~braindecode.models.EEGModuleMixin` for external montage mapping.

    Parameters
    ----------
    n_regions : int, default=5
        Number of cortical brain regions (``5`` for Frontal, Central, Parietal,
        Temporal, Occipital in [chen2026unintfm]_).
    max_electrodes_per_region : int, default=24
        Maximum electrode slots allocated per brain region (``24`` in the
        reference, giving ``5 * 24 = 120`` sequence tokens).
    embed_dim : int, default=256
        Token embedding dimension (``256`` for Uni-NTFM-Tiny, ``512`` for
        Small/Middle, ``768`` for Large). Must be divisible by ``4`` and by
        ``n_heads`` (and by ``2 * n_heads`` when ``use_rotary_pos_emb=True``).
    n_layers : int, default=12
        Number of transformer encoder stages (``12`` for Tiny/Small, ``26``
        for Middle, ``24`` for Large, ``13`` in the reference config).
    n_heads : int, default=8
        Number of attention heads in cross-attention fusion and self-attention
        stages.
    mlp_ratio : float, default=4.0
        Hidden-width multiplier relative to ``embed_dim`` inside fusion FFNs
        and MoE/dense stage experts.
    use_moe : bool, default=True
        Use a sparse top-k Mixture-of-Experts FFN in each transformer stage;
        when ``False``, uses a single dense
        :class:`~braindecode.modules.FeedForwardBlock`.
    n_experts : int, default=8
        Number of routed FFN experts per MoE stage (``8`` for Tiny, ``16`` for
        Small/Middle/Large).
    top_k_experts : int, default=2
        Number of highest-scoring experts activated per token; must satisfy
        ``top_k_experts <= n_experts``.
    n_freq_bands : int, default=5
        Number of linearly spaced spectral power bands extracted between
        ``freq_min`` and ``freq_max`` Hz.
    freq_min : float, default=0.5
        Lower frequency bound in Hz for spectral band-power extraction; must
        be strictly less than ``freq_max``.
    freq_max : float, default=50.0
        Upper frequency bound in Hz for spectral band-power extraction.
    default_sfreq : float, default=250.0
        Fallback sampling frequency in Hz used for the DFT frequency grid when
        ``sfreq`` is not provided at construction.
    time_conv_kernel_sizes : tuple of (int, int), default=(7, 5)
        Pair of odd 1-D convolution kernel sizes for the two temporal stem
        layers inside ``region_projector``.
    use_rotary_pos_emb : bool, default=True
        Apply half-split rotary positional encodings (RoPE) to queries and
        keys in every transformer stage.
    rotary_base : float, default=10000.0
        Base frequency period for rotary positional encodings.
    drop_prob : float, default=0.1
        Dropout probability on embeddings, attention output projections, FFN
        experts, and the classification readout head.
    attn_drop_prob : float, default=0.1
        Dropout probability applied to attention weight matrices in both
        cross-attention fusion and self-attention stages.
    drop_path_prob : float, default=0.1
        Maximum stochastic-depth drop probability linearly scheduled from
        ``0`` to ``drop_path_prob`` across the ``n_layers`` stages.
    norm_eps : float, default=1e-6
        Epsilon for backbone :class:`torch.nn.LayerNorm` layers.
    gate_eps : float, default=1e-9
        Denominator clamp when re-normalizing top-k MoE gate weights.
    init_std : float, default=0.02
        Normal initialization standard deviation for region, intra-region, and
        sequence positional embeddings.
    activation : type[nn.Module], default=nn.ReLU
        Activation class used in ``region_projector`` and MoE/stage FFNs.
    fusion_activation : type[nn.Module], default=nn.GELU
        Activation class used in the bidirectional ``fusion`` FFNs.
    channel_strategy : str, default="native"
        Montage-mapping strategy handled by
        :class:`~braindecode.models.EEGModuleMixin`.
    channel_strategy_kwargs : dict or None, default=None
        Optional keyword arguments forwarded to the channel-mapping layer.

    References
    ----------
    .. [chen2026unintfm] Chen, Z., Zhang, Y., Lan, Q., Liu, T., Wang, H.,
       Ding, Y., Jia, Z., Chen, R., Wang, K., & Zhou, X. (2026). Uni-NTFM:
       A Unified Foundation Model for EEG Signal Representation Learning.
       International Conference on Learning Representations (ICLR 2026).
       https://arxiv.org/abs/2509.24222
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
        n_regions: PositiveInt = 5,
        max_electrodes_per_region: PositiveInt = 24,
        embed_dim: PositiveInt = 256,
        n_layers: PositiveInt = 12,
        n_heads: PositiveInt = 8,
        mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 4.0,
        use_moe: bool = True,
        n_experts: PositiveInt = 8,
        top_k_experts: PositiveInt = 2,
        n_freq_bands: PositiveInt = 5,
        freq_min: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.5,
        freq_max: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 50.0,
        default_sfreq: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 250.0,
        time_conv_kernel_sizes: tuple[OddInt, OddInt] = (7, 5),
        use_rotary_pos_emb: bool = True,
        rotary_base: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 10000.0,
        drop_prob: Probability = 0.1,
        attn_drop_prob: Probability = 0.1,
        drop_path_prob: Probability = 0.1,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        gate_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-9,
        init_std: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.02,
        activation: type[nn.Module] = nn.ReLU,
        fusion_activation: type[nn.Module] = nn.GELU,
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
        if not isinstance(fusion_activation, type) or not issubclass(
            fusion_activation, nn.Module
        ):
            raise ValueError(
                "fusion_activation must be an nn.Module subclass, "
                f"got {fusion_activation!r}."
            )
        if len(time_conv_kernel_sizes) != 2:
            raise ValueError(
                "time_conv_kernel_sizes must contain exactly 2 odd integers, "
                f"got {time_conv_kernel_sizes!r}."
            )
        if embed_dim % 4 != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by 4 for the "
                "temporal convolutional projection."
            )
        check_divisible(
            embed_dim=embed_dim,
            n_heads=n_heads,
            factor=2 if use_rotary_pos_emb else 1,
        )
        check_bounds(top_k_experts=top_k_experts, n_experts=n_experts)
        check_bounds(freq_min=freq_min, freq_max=freq_max, strict=True)

        self.n_regions = int(n_regions)
        self.max_electrodes_per_region = int(max_electrodes_per_region)
        self.seq_len = self.n_regions * self.max_electrodes_per_region
        self.embed_dim = int(embed_dim)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.use_moe = bool(use_moe)
        self.n_experts = int(n_experts)
        self.top_k_experts = int(top_k_experts)
        self.n_freq_bands = int(n_freq_bands)
        self.freq_min = float(freq_min)
        self.freq_max = float(freq_max)
        self.default_sfreq = float(default_sfreq)
        self.time_conv_kernel_sizes = (
            int(time_conv_kernel_sizes[0]),
            int(time_conv_kernel_sizes[1]),
        )
        self.use_rotary_pos_emb = bool(use_rotary_pos_emb)
        self.rotary_base = float(rotary_base)
        self.drop_prob = float(drop_prob)
        self.attn_drop_prob = float(attn_drop_prob)
        self.drop_path_prob = float(drop_path_prob)
        self.norm_eps = float(norm_eps)
        self.gate_eps = float(gate_eps)
        self.init_std = float(init_std)
        self.activation = activation
        self.fusion_activation = fusion_activation

        resolved_sfreq = (
            float(self.sfreq)
            if self._signal_param("sfreq") is not None
            else self.default_sfreq
        )
        self.spectral_sfreq = resolved_sfreq

        self._min_n_times = max(2, max(self.time_conv_kernel_sizes))

        # Pure-Python region-electrode routing table -> meta-device safe buffers
        slot_map, slot_valid = _build_region_routing(
            n_chans=self.n_chans,
            chs_info=self._signal_param("chs_info"),
            n_regions=self.n_regions,
            max_electrodes_per_region=self.max_electrodes_per_region,
        )
        self.register_buffer("slot_map", slot_map, persistent=False)
        self.register_buffer(
            "key_valid_mask", slot_valid.view(1, 1, 1, self.seq_len), persistent=False
        )
        self.register_buffer(
            "active_token_mask",
            slot_valid.to(dtype=torch.float32).view(1, self.seq_len, 1),
            persistent=False,
        )
        self.register_buffer(
            "region_ids",
            torch.tensor(
                [
                    r
                    for r in range(self.n_regions)
                    for _ in range(self.max_electrodes_per_region)
                ],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            "electrode_ids",
            torch.tensor(
                [
                    e
                    for _ in range(self.n_regions)
                    for e in range(self.max_electrodes_per_region)
                ],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            "position_ids",
            torch.tensor(list(range(self.seq_len)), dtype=torch.long),
            persistent=False,
        )

        # Dual-domain temporal + spectral region projector
        self.region_projector = _RegionDualProjector(
            embed_dim=self.embed_dim,
            n_freq_bands=self.n_freq_bands,
            freq_min=self.freq_min,
            freq_max=self.freq_max,
            sfreq=self.spectral_sfreq,
            time_conv_kernel_sizes=self.time_conv_kernel_sizes,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )

        # Bidirectional time <-> frequency cross-attention fusion
        mlp_hidden_dim = max(1, int(self.embed_dim * self.mlp_ratio))
        self.fusion = _CrossDomainFusion(
            embed_dim=self.embed_dim,
            n_heads=self.n_heads,
            mlp_hidden_dim=mlp_hidden_dim,
            drop_prob=self.drop_prob,
            attn_drop_prob=self.attn_drop_prob,
            norm_eps=self.norm_eps,
            activation=self.fusion_activation,
        )

        # Hierarchical brain-region, intra-region electrode, and sequence embeddings
        self.region_embedding = nn.Embedding(self.n_regions, self.embed_dim)
        self.intra_region_pos_embedding = nn.Embedding(
            self.max_electrodes_per_region, self.embed_dim
        )
        self.positional_embedding = nn.Embedding(self.seq_len, self.embed_dim)
        self.embed_drop = nn.Dropout(self.drop_prob)

        # RoPE + Sparse MoE (or dense FFN) Transformer stages
        dpr = [
            self.drop_path_prob * idx / max(self.n_layers - 1, 1)
            for idx in range(self.n_layers)
        ]
        self.stages = nn.ModuleList(
            [
                _DualDomainStage(
                    embed_dim=self.embed_dim,
                    n_heads=self.n_heads,
                    mlp_hidden_dim=mlp_hidden_dim,
                    use_moe=self.use_moe,
                    n_experts=self.n_experts,
                    top_k_experts=self.top_k_experts,
                    use_rotary_pos_emb=self.use_rotary_pos_emb,
                    rotary_base=self.rotary_base,
                    drop_prob=self.drop_prob,
                    attn_drop_prob=self.attn_drop_prob,
                    drop_path_prob=dpr[idx],
                    norm_eps=self.norm_eps,
                    gate_eps=self.gate_eps,
                    activation=self.activation,
                )
                for idx in range(self.n_layers)
            ]
        )

        self.norm = nn.LayerNorm(self.embed_dim, eps=self.norm_eps)
        self.head_drop = nn.Dropout(self.drop_prob)
        self.final_layer = nn.Linear(self.embed_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Initialize weights matching ``DualDomainTransformerMEM``."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=self.init_std)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                module.reset_running_stats()

    def _encode_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``(batch, n_chans, n_times)`` into tokens and masked-mean pooling."""
        # Route scalp channels into brain-region electrode slots: (batch, L, n_times)
        x_slots = torch.matmul(self.slot_map.to(dtype=x.dtype, device=x.device), x)

        # Dual-domain temporal and spectral projections: each (batch, L, embed_dim)
        time_features, freq_features = self.region_projector(x_slots)

        # Bidirectional time <-> frequency cross-attention fusion: (batch, L, embed_dim)
        fused = self.fusion(time_features, freq_features)

        # Hierarchical region, intra-region electrode, and sequence positional embeddings
        region_emb = self.region_embedding(self.region_ids).unsqueeze(0)
        electrode_emb = self.intra_region_pos_embedding(self.electrode_ids).unsqueeze(0)
        pos_emb = self.positional_embedding(self.position_ids).unsqueeze(0)
        tokens = self.embed_drop(fused + region_emb + electrode_emb + pos_emb)

        # RoPE masked self-attention + sparse MoE / dense FFN stages: (batch, L, embed_dim)
        for stage in self.stages:
            tokens = stage(tokens, self.key_valid_mask)
        tokens = self.norm(tokens)

        # Masked mean pooling over active (non-padded) electrode slots: (batch, embed_dim)
        weights = self.active_token_mask.to(dtype=tokens.dtype, device=tokens.device)
        pooled = (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return tokens, pooled

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Decode EEG windows with ``UniNTFM``.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": tokens, "embedding": pooled,
            "cls_token": None}`` where ``tokens`` has shape
            ``(batch, n_regions * max_electrodes_per_region, embed_dim)`` and
            ``pooled`` is the masked mean over active electrode slots of shape
            ``(batch, embed_dim)``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits ``(batch, n_outputs)``, or the feature dictionary when
            ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError("UniNTFM expects 3-D input (batch, n_chans, n_times).")
        check_n_chans(x, self.n_chans, "UniNTFM")
        # Encode routed region-electrode tokens and active-slot mean embedding
        tokens, pooled = self._encode_tokens(x)
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": tokens,
                "embedding": pooled,
                "cls_token": None,
            }
            return out
        # Dropout and linear downstream readout: (batch, n_outputs)
        return self.final_layer(self.head_drop(pooled))


class _RegionDualProjector(nn.Module):
    """Dual-domain temporal CNN and real-valued DFT band-power projector.

    Steps:
    1. Temporal branch: ``Conv1d(1, D//4, k1) -> BN -> act -> Conv1d(D//4, D//2, k2)
       -> BN -> act -> AdaptiveAvgPool1d(1) -> Flatten -> Linear(D//2, D) -> LN``.
    2. Spectral branch: one-sided real cosine/sine DFT power spectrum
       ``|X(f)|^2`` -> dense band-average pooling across ``n_freq_bands`` ->
       ``Linear(B, D//2) -> act -> Linear(D//2, D) -> LN``.

    Input shape: ``(batch, seq_len, n_times)``.
    Output shapes: ``(time_features, freq_features)``, each ``(batch, seq_len, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_freq_bands: int,
        freq_min: float,
        freq_max: float,
        sfreq: float,
        time_conv_kernel_sizes: tuple[int, int],
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.sfreq = sfreq
        k1, k2 = time_conv_kernel_sizes
        self.time_conv = nn.Sequential(
            nn.Conv1d(1, embed_dim // 4, kernel_size=k1, padding=k1 // 2),
            nn.BatchNorm1d(embed_dim // 4),
            activation(),
            nn.Conv1d(embed_dim // 4, embed_dim // 2, kernel_size=k2, padding=k2 // 2),
            nn.BatchNorm1d(embed_dim // 2),
            activation(),
        )
        self.time_linear = nn.Linear(embed_dim // 2, embed_dim)
        # Deterministic frequency-band edges in Hz (buffer so autograd has no dead param)
        step = (freq_max - freq_min) / float(n_freq_bands)
        edges = [freq_min + step * idx for idx in range(n_freq_bands + 1)]
        self.register_buffer(
            "freq_bands", torch.tensor(edges, dtype=torch.float32), persistent=False
        )
        self.freq_projection = nn.Sequential(
            nn.Linear(n_freq_bands, embed_dim // 2),
            activation(),
            nn.Linear(embed_dim // 2, embed_dim),
        )
        self.layer_norm = nn.LayerNorm(embed_dim, eps=norm_eps)

    def _compute_band_powers(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Compute one-sided real-DFT band powers ``(N, n_freq_bands)`` without complex ops."""
        n_times = x_flat.size(-1)
        n_freqs = n_times // 2 + 1
        compute_dtype = (
            torch.float64 if x_flat.dtype == torch.float64 else torch.float32
        )
        x_calc = x_flat.to(dtype=compute_dtype)

        # Real cosine/sine basis matching torch.fft.rfft(x, dim=-1): (n_freqs, n_times)
        freq_idx = torch.arange(n_freqs, device=x_flat.device, dtype=torch.int64)
        sample_idx = torch.arange(n_times, device=x_flat.device, dtype=torch.int64)
        phase = ((freq_idx.unsqueeze(1) * sample_idx.unsqueeze(0)) % n_times).to(
            dtype=compute_dtype
        )
        angles = (2.0 * math.pi) * phase / n_times
        real_part = torch.matmul(x_calc, angles.cos().transpose(0, 1))
        imag_part = -torch.matmul(x_calc, angles.sin().transpose(0, 1))
        # One-sided power spectrum: (N, n_freqs)
        power_spectrum = real_part.square() + imag_part.square()

        # Vectorized mean power per frequency band (0 for empty bands): (n_bands, n_freqs)
        freqs_hz = freq_idx.to(dtype=compute_dtype) * self.sfreq / n_times
        edges = self.freq_bands.to(dtype=compute_dtype, device=x_flat.device)
        in_band = (freqs_hz.unsqueeze(0) >= edges[:-1].unsqueeze(1)) & (
            freqs_hz.unsqueeze(0) < edges[1:].unsqueeze(1)
        )
        weights = in_band.to(dtype=compute_dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        # Band-averaged spectral features cast back to model dtype: (N, n_freq_bands)
        return torch.matmul(power_spectrum, weights.transpose(0, 1)).to(
            dtype=x_flat.dtype
        )

    def forward(self, x_slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, n_times = x_slots.shape
        # Flatten slots as independent 1-D signals: (batch * seq_len, n_times)
        x_flat = x_slots.reshape(batch_size * seq_len, n_times)
        # Temporal convolutional embedding with dynamic-length global mean pooling: (N, D)
        time_conv_out = self.time_conv(x_flat.unsqueeze(1)).mean(dim=-1)
        time_feat = self.layer_norm(self.time_linear(time_conv_out))
        # Multi-band spectral power embedding: (batch * seq_len, embed_dim)
        band_powers = self._compute_band_powers(x_flat)
        freq_feat = self.layer_norm(self.freq_projection(band_powers))
        # Restore sequence dimensions: each (batch, seq_len, embed_dim)
        return (
            time_feat.reshape(batch_size, seq_len, self.embed_dim),
            freq_feat.reshape(batch_size, seq_len, self.embed_dim),
        )


class _CrossDomainMixer(nn.Module):
    """Multi-head cross-domain projection mixer for ``_CrossDomainFusion``.

    Shared ``TimmAttention`` only supports single-stream self-attention,
    whereas ``UniNTFM`` queries one domain stream against the other.

    Steps: ``q_proj(query), k_proj(context), v_proj(context) -> split heads ->
    scaled dot-product softmax + attn_drop -> merge heads -> out_proj``.
    Input shapes: ``query (batch, seq_len, D)``, ``context (batch, seq_len, D)``.
    Output shape: ``(batch, seq_len, D)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        attn_drop_prob: float,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(attn_drop_prob)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, dim = query.shape
        # Project and split heads: (batch, n_heads, seq_len, head_dim)
        q = (
            self.q_proj(query)
            .reshape(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(context)
            .reshape(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(context)
            .reshape(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        # Scaled dot-product cross-attention weights: (batch, n_heads, seq_len, seq_len)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        weights = self.attn_drop(torch.softmax(scores, dim=-1))
        # Aggregate values and merge heads: (batch, seq_len, dim)
        mixed = (
            torch.matmul(weights, v).transpose(1, 2).reshape(batch_size, seq_len, dim)
        )
        return self.out_proj(mixed)


class _CrossDomainFusion(nn.Module):
    """Bidirectional time-frequency cross-attention fusion module.

    Shared ``PreNormBlock`` supports single-stream self-attention only, whereas
    ``UniNTFM`` performs sequential cross-domain querying (Time queries Freq,
    then Freq queries the updated Time) followed by concatenation projection.

    Steps:
    1. ``x_time = x_time + t_q_f_kv(norm1_t(x_time), norm1_f(x_freq))`` then FFN.
    2. ``x_freq = x_freq + f_q_t_kv(norm1_f(x_freq), norm1_t(x_time))`` then FFN.
    3. ``final_norm(final_proj(cat([x_time, x_freq], dim=-1)))``.

    Input shapes: ``x_time (batch, seq_len, D)``, ``x_freq (batch, seq_len, D)``.
    Output shape: ``(batch, seq_len, D)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        mlp_hidden_dim: int,
        drop_prob: float,
        attn_drop_prob: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        # Time-query / Frequency-KV branch
        self.t_q_f_kv = _CrossDomainMixer(
            embed_dim=embed_dim,
            n_heads=n_heads,
            attn_drop_prob=attn_drop_prob,
        )
        self.norm1_t = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.mlp_t = FeedForwardBlock(
            emb_size=embed_dim,
            expansion=1,
            drop_p=drop_prob,
            activation=activation,
            hidden_features=mlp_hidden_dim,
        )
        self.norm2_t = nn.LayerNorm(embed_dim, eps=norm_eps)

        # Frequency-query / Time-KV branch
        self.f_q_t_kv = _CrossDomainMixer(
            embed_dim=embed_dim,
            n_heads=n_heads,
            attn_drop_prob=attn_drop_prob,
        )
        self.norm1_f = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.mlp_f = FeedForwardBlock(
            emb_size=embed_dim,
            expansion=1,
            drop_p=drop_prob,
            activation=activation,
            hidden_features=mlp_hidden_dim,
        )
        self.norm2_f = nn.LayerNorm(embed_dim, eps=norm_eps)

        # Final concatenation projection and layer normalization
        self.final_proj = nn.Linear(2 * embed_dim, embed_dim)
        self.final_norm = nn.LayerNorm(embed_dim, eps=norm_eps)

    def forward(self, x_time: torch.Tensor, x_freq: torch.Tensor) -> torch.Tensor:
        # 1. Time stream queries frequency stream: (batch, seq_len, embed_dim)
        t_norm = self.norm1_t(x_time)
        f_norm = self.norm1_f(x_freq)
        x_time = x_time + self.t_q_f_kv(t_norm, f_norm)
        x_time = x_time + self.mlp_t(self.norm2_t(x_time))

        # 2. Frequency stream queries updated time stream: (batch, seq_len, embed_dim)
        t_norm = self.norm1_t(x_time)
        f_norm = self.norm1_f(x_freq)
        x_freq = x_freq + self.f_q_t_kv(f_norm, t_norm)
        x_freq = x_freq + self.mlp_f(self.norm2_f(x_freq))

        # 3. Concatenate both streams and project back to embed_dim: (batch, seq_len, D)
        fused = torch.cat((x_time, x_freq), dim=-1)
        return self.final_norm(self.final_proj(fused))


class _SparseMoERouter(nn.Module):
    """Graph-safe top-k sparse Mixture-of-Experts FFN layer.

    ``braindecode.modules`` has no Mixture-of-Experts router; each individual
    expert reuses :class:`~braindecode.modules.FeedForwardBlock`. Evaluates
    experts against a dense top-k scattered routing matrix so the computation
    graph has zero data-dependent control flow.

    Steps: ``gate -> softmax -> topk -> re-normalize -> dense scatter ->
    weighted sum over FeedForwardBlock experts``.
    Input and output shapes: ``(batch, seq_len, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        n_experts: int,
        top_k_experts: int,
        drop_prob: float,
        gate_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.top_k_experts = top_k_experts
        self.gate_eps = gate_eps
        self.gate = nn.Linear(embed_dim, n_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                FeedForwardBlock(
                    emb_size=embed_dim,
                    expansion=1,
                    drop_p=drop_prob,
                    activation=activation,
                    hidden_features=hidden_dim,
                )
                for _ in range(n_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Router softmax probabilities over all experts: (batch, seq_len, n_experts)
        gate_probs = F.softmax(self.gate(x), dim=-1)
        # Select top-k experts per token and re-normalize: (batch, seq_len, top_k)
        topk_probs, topk_indices = torch.topk(gate_probs, self.top_k_experts, dim=-1)
        topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(
            self.gate_eps
        )
        # Scatter top-k weights into dense mask (0 for unselected): (batch, seq_len, E)
        dense_weights = torch.zeros_like(gate_probs).scatter(
            -1, topk_indices, topk_weights
        )
        # Weighted combination across all experts: (batch, seq_len, embed_dim)
        out = torch.zeros_like(x)
        for idx, expert in enumerate(self.experts):
            out = out + expert(x) * dense_weights[..., idx : idx + 1]
        return out


class _DualDomainStage(nn.Module):
    """Pre-norm RoPE masked self-attention + MoE/dense FFN transformer stage.

    Shared ``PreNormBlock`` does not forward a boolean ``key_valid_mask`` into
    the attention sub-layer or couple half-split rotary encodings with a
    sparse Mixture-of-Experts FFN.

    Steps:
    1. ``norm1 -> qkv_proj -> optional RoPE (apply_rotary) -> masked SDPA ->
       proj -> proj_drop -> drop_path + residual``.
    2. ``norm2 -> (_SparseMoERouter | FeedForwardBlock) -> drop_path + residual``.

    Input shape: ``x (batch, seq_len, embed_dim)``, ``key_valid_mask (1, 1, 1, seq_len)``.
    Output shape: ``(batch, seq_len, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        mlp_hidden_dim: int,
        use_moe: bool,
        n_experts: int,
        top_k_experts: int,
        use_rotary_pos_emb: bool,
        rotary_base: float,
        drop_prob: float,
        attn_drop_prob: float,
        drop_path_prob: float,
        norm_eps: float,
        gate_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.scale = self.head_dim**-0.5
        self.use_rotary_pos_emb = use_rotary_pos_emb
        self.rotary_base = rotary_base

        self.norm1 = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.attn_drop = nn.Dropout(attn_drop_prob)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(drop_prob)
        self.drop_path = (
            DropPath(drop_path_prob) if drop_path_prob > 0.0 else nn.Identity()
        )

        self.norm2 = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.ffn: nn.Module
        if use_moe:
            self.ffn = _SparseMoERouter(
                embed_dim=embed_dim,
                hidden_dim=mlp_hidden_dim,
                n_experts=n_experts,
                top_k_experts=top_k_experts,
                drop_prob=drop_prob,
                gate_eps=gate_eps,
                activation=activation,
            )
        else:
            self.ffn = FeedForwardBlock(
                emb_size=embed_dim,
                expansion=1,
                drop_p=drop_prob,
                activation=activation,
                hidden_features=mlp_hidden_dim,
                output_drop_p=drop_prob,
            )

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape
        # Pre-norm QKV projection split across heads: each (batch, n_heads, seq_len, d)
        normed = self.norm1(x)
        qkv = (
            self.qkv_proj(normed)
            .reshape(batch_size, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Optional half-split rotary positional encoding on queries and keys
        if self.use_rotary_pos_emb:
            rot_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            inv_freq = rotary_frequencies(
                self.head_dim,
                base=self.rotary_base,
                device=q.device,
                dtype=rot_dtype,
            )
            positions = torch.arange(seq_len, device=q.device, dtype=rot_dtype)
            angles = rotary_angles(positions, inv_freq, interleaved=False)
            cos = angles.cos().to(dtype=q.dtype)
            sin = angles.sin().to(dtype=q.dtype)
            q = apply_rotary(q, cos, sin, interleaved=False)
            k = apply_rotary(k, cos, sin, interleaved=False)

        # Scaled dot-product attention with empty-slot key masking: (batch, H, L, L)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~key_valid_mask, float("-inf"))
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        # Aggregate values, project, and add attention residual: (batch, seq_len, D)
        attn_out = (
            torch.matmul(attn, v).transpose(1, 2).reshape(batch_size, seq_len, dim)
        )
        attn_out = self.proj_drop(self.proj(attn_out))
        x = x + self.drop_path(attn_out)

        # Pre-norm sparse MoE or dense FFN sub-layer with residual: (batch, seq_len, D)
        return x + self.drop_path(self.ffn(self.norm2(x)))


# Canonical 5 brain regions and 10-20 / 10-05 electrode membership of Uni-NTFM
# (Chen et al., ICLR 2026; ordered frontal, central, parietal, temporal, occipital).
_UNINTFM_BRAIN_REGIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "frontal",
        (
            "FP1",
            "FP2",
            "FPZ",
            "F3",
            "F4",
            "F7",
            "F8",
            "FZ",
            "F1",
            "F2",
            "F5",
            "F6",
            "F9",
            "F10",
            "AF3",
            "AF4",
            "AF7",
            "AF8",
            "AFZ",
            "FC1",
            "FC2",
            "FC3",
            "FC4",
            "FC5",
            "FC6",
            "FCZ",
        ),
    ),
    (
        "central",
        (
            "C3",
            "C4",
            "CZ",
            "C1",
            "C2",
            "C5",
            "C6",
            "CP1",
            "CP2",
            "CP3",
            "CP4",
            "CP5",
            "CP6",
            "CPZ",
        ),
    ),
    (
        "parietal",
        (
            "P3",
            "P4",
            "P7",
            "P8",
            "PZ",
            "P1",
            "P2",
            "P5",
            "P6",
            "P9",
            "P10",
            "PO3",
            "PO4",
            "PO7",
            "PO8",
            "POZ",
        ),
    ),
    (
        "temporal",
        (
            "T3",
            "T4",
            "T5",
            "T6",
            "T7",
            "T8",
            "FT7",
            "FT8",
            "FT9",
            "FT10",
            "TP7",
            "TP8",
            "TP9",
            "TP10",
        ),
    ),
    (
        "occipital",
        (
            "O1",
            "O2",
            "OZ",
            "I1",
            "I2",
            "IZ",
            "CB1",
            "CB2",
        ),
    ),
)

_REGION_PREFIX_FALLBACK: tuple[tuple[str, int], ...] = (
    ("FP", 0),
    ("AF", 0),
    ("FC", 0),
    ("FT", 3),
    ("TP", 3),
    ("CP", 1),
    ("PO", 2),
    ("CB", 4),
    ("F", 0),
    ("C", 1),
    ("P", 2),
    ("T", 3),
    ("O", 4),
)


def _match_region_index(label: str) -> int | None:
    """Map an EEG channel label to one of the 5 canonical Uni-NTFM brain regions."""
    norm = re.sub(r"^EEG[\s:_-]*", "", label.strip().upper())
    norm = re.split(r"[-/]", norm, maxsplit=1)[0]
    norm = re.sub(r"[^A-Z0-9]", "", norm)
    if not norm:
        return None
    for region_idx, (_, members) in enumerate(_UNINTFM_BRAIN_REGIONS):
        if norm in members:
            return region_idx
    for prefix, region_idx in _REGION_PREFIX_FALLBACK:
        if norm.startswith(prefix) and len(norm) <= 4:
            return region_idx
    return None


def _build_region_routing(
    n_chans: int,
    chs_info: list[dict] | None,
    n_regions: int,
    max_electrodes_per_region: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build meta-safe ``(R * E, n_chans)`` routing matrix and ``(R * E,)`` valid mask."""
    seq_len = n_regions * max_electrodes_per_region
    buckets: list[list[int]] = [[] for _ in range(n_regions)]

    matched_any = False
    unmatched: list[int] = []
    if (
        n_regions == len(_UNINTFM_BRAIN_REGIONS)
        and isinstance(chs_info, (list, tuple))
        and len(chs_info) >= n_chans
    ):
        for ch_idx, ch in enumerate(chs_info[:n_chans]):
            name = ch.get("ch_name", "") if isinstance(ch, dict) else ""
            region_idx = _match_region_index(str(name)) if name else None
            if region_idx is not None:
                buckets[region_idx].append(ch_idx)
                matched_any = True
            else:
                unmatched.append(ch_idx)

    if matched_any:
        # Place any unmatched channels into the least-populated regions so none are dropped
        for ch_idx in unmatched:
            target = min(range(n_regions), key=lambda r: len(buckets[r]))
            buckets[target].append(ch_idx)
    else:
        # Deterministic balanced assignment across regions for unnamed or custom-R montages
        for ch_idx in range(n_chans):
            buckets[(ch_idx * n_regions) // n_chans].append(ch_idx)

    # Convert per-region channel lists into a dense (seq_len, n_chans) routing matrix
    rows: list[list[float]] = [[0.0] * n_chans for _ in range(seq_len)]
    valid: list[bool] = [False] * seq_len
    for region_idx, ch_indices in enumerate(buckets):
        base = region_idx * max_electrodes_per_region
        n_in_region = len(ch_indices)
        if n_in_region == 0:
            continue
        if n_in_region <= max_electrodes_per_region:
            for slot_offset, ch_idx in enumerate(ch_indices):
                rows[base + slot_offset][ch_idx] = 1.0
                valid[base + slot_offset] = True
        else:
            # Overflow protection: average excess electrodes evenly across region slots
            slot_lists: list[list[int]] = [[] for _ in range(max_electrodes_per_region)]
            for pos, ch_idx in enumerate(ch_indices):
                slot_offset = (pos * max_electrodes_per_region) // n_in_region
                slot_lists[slot_offset].append(ch_idx)
            for slot_offset, group in enumerate(slot_lists):
                weight = 1.0 / float(len(group))
                for ch_idx in group:
                    rows[base + slot_offset][ch_idx] = weight
                valid[base + slot_offset] = True

    return (
        torch.tensor(rows, dtype=torch.float32),
        torch.tensor(valid, dtype=torch.bool),
    )
