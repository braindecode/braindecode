# Authors: Gabriel Mahuas, Victoria Shevchenko, Ugo Tanielian, Yassir Bendou,
#          Richard Gao (original CoCoT-EEG paper)
#          Braindecode developers (clean-room implementation)
#
# License: BSD-3-Clause
from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Annotated, Literal

import torch
import torch.nn.functional as F
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    check_bounds,
    check_divisible,
)
from braindecode.modules import (
    FeedForwardBlock,
    GatedLinearUnit,
    InceptionBlock,
    PreNormBlock,
    TimmAttention,
)


class CoCoTEEG(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""CoCoT-EEG from Mahuas et al. (2026) [cocoteeg]_.

    :bdg-danger:`Foundation Model` :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    .. figure:: ../_static/model/cocot_eeg_arch.png
       :align: center
       :alt: CoCoT-EEG architecture
       :width: 100%

       Overview of CoCoT-EEG: raw EEG channels are first processed by parallel
       multiscale 1D temporal convolutions across the full recording window,
       patchified in feature space via :math:`L_2` pooling, augmented with
       deterministic temporal Fourier positional encodings, contextualized by
       a pre-norm Transformer encoder with LayerScale and SwiGLU, pooled, and
       decoded by a residual GLU classification/regression head.

    .. versionadded:: 2.2

    Clean-room implementation of **CoCoT-EEG** (**Co**\ ntrastive-pretrained
    multiscale **Co**\ nvolutional **T**\ ransformer for EEG decoding) from
    [cocoteeg]_. In the paper, recordings are resampled to 100 Hz (5 s
    pretraining windows, 1–30 s downstream windows across 4–64 channels) and
    standardized per channel with robust median/MAD scaling
    :math:`x_{\text{norm}} = (x - \text{median}_{\text{ch}}) /
    (\text{MAD}_{\text{ch}} + 10^{-6})`.

    .. rubric:: Architecture Overview

    Unlike early-tokenization EEG foundation models that segment the raw signal
    into fixed patches before feature extraction, CoCoT-EEG embeds the full
    temporal sequence with parallel multiscale 1D convolutions first and
    patchifies in feature space afterwards. With ``C`` channels, ``T`` samples,
    patch size ``P``, :math:`S = \lfloor T / P \rfloor` patches and embedding
    dimension ``D``:

    .. code-block:: text

       EEG (B, C, T)
       -> Multiscale 1D Conv branches (Conv1d + GroupNorm + GELU), concat -> (B * C, D, T)
       -> L2 Pooling (kernel=P, stride=P) + LayerNorm -> (B, C, S, D)
       -> + Temporal Fourier PE (shared across channels) -> flatten -> (B, C * S, D)
       -> L x PreNormBlock (MHSA + LayerScale + DropPath + SwiGLU FFN) -> (B, C * S, D)
       -> Attention pooling (B, D) [or flatten (B, C * S * D)]
       -> Residual GLU head (Projector + L_h x GLU residual + LayerNorm + skip + Linear)
       -> logits (B, n_outputs)

    .. rubric:: Macro Components

    - ``CoCoTEEG.tokenizer`` **Multiscale convolutional tokenizer**

      *Operations.* Reshapes ``(B, C, T)`` to ``(B * C, 1, T)`` and applies
      :math:`N_k` parallel same-padded 1D temporal convolutions with odd kernel
      sizes :math:`\{k_i\}_{i=1}^{N_k}`, each producing :math:`D / N_k` feature
      maps followed by ``GroupNorm`` and ``activation``. Concatenated features
      :math:`H \in \mathbb{R}^{B \times C \times D \times T}` are patchified by
      non-overlapping :math:`L_2` pooling of size and stride ``patch_size``
      :math:`P`,

      .. math::

         Z[c, d, s] = \left(
             \sum_{t=0}^{P-1} \left|H[c, d, sP + t]\right|^2 + \epsilon
         \right)^{1/2},

      followed by ``LayerNorm`` over ``D``, addition of deterministic temporal
      Fourier positional features, and flattening to ``(B, C * S, D)``.

      *Role.* Extracts multi-scale time-frequency structure across patch
      boundaries directly in raw signal space before downsampling into
      information-dense temporal tokens.

    - ``CoCoTEEG.encoder`` **Transformer backbone**

      *Operations.* Stacks ``n_layers`` :class:`~braindecode.modules.PreNormBlock`
      layers operating over all :math:`N = C \cdot S` channel-time tokens. Each
      layer applies pre-LayerNorm multi-head self-attention
      (:class:`~braindecode.modules.TimmAttention`) and a gated SwiGLU
      feed-forward network (:class:`~braindecode.modules.FeedForwardBlock` with
      ``gated=True``), both modulated by learnable LayerScale parameters
      initialized to ``layer_scale`` (:math:`10^{-4}`) and linearly scheduled
      stochastic depth (:class:`~braindecode.modules.DropPath`).

      *Role.* Models global spatio-temporal interactions across all electrodes
      and time patches without fixed montage assumptions.

    - ``CoCoTEEG.attention_pool`` **Simplified attention pooling**

      *Operations.* Projects each token :math:`u_n \in \mathbb{R}^D` onto a
      learnable scalar score :math:`w^\top u_n + b`, normalizes across the
      :math:`C \cdot S` tokens with softmax, and returns the weighted sum
      ``(B, D)`` (used when ``pooling="attention"``).

      *Role.* Produces a fixed-width representation invariant to both channel
      count and window duration.

    - ``CoCoTEEG.final_layer`` **Residual GLU prediction head**

      *Operations.* Projects the pooled (or flattened) features to
      ``head_hidden_dim`` with ``activation`` and dropout, applies
      ``head_n_layers`` residual blocks
      :math:`h \leftarrow h + \alpha \cdot \mathrm{Dropout}(\mathrm{GLU}(\mathrm{Linear}(\mathrm{LayerNorm}(h))))`
      with scaled residual factor :math:`\alpha` (``head_residual_scale``),
      adds a skip connection from the head input after final ``LayerNorm``, and
      maps to ``n_outputs`` logits via a linear layer.

      *Role.* Decodes downstream classification logits or regression targets
      without a trailing softmax.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Deterministic Fourier positional encodings over patch index
      :math:`s \in \{0, \ldots, S - 1\}` with linearly spaced timescales
      :math:`\{\tau_m\}_{m=0}^{D/2 - 1}` between ``fourier_min_timescale`` and
      ``fourier_max_timescale``:

      .. math::

         \phi_{2m}(s) = \sin\!\left(\frac{s}{\tau_m}\right), \qquad
         \phi_{2m+1}(s) = \cos\!\left(\frac{s}{\tau_m}\right).

      The same temporal encoding is broadcast across every channel.
    - **Spatial.** Intentionally topology-agnostic: no electrode coordinates or
      channel embeddings are used, allowing one model to operate across
      heterogeneous montages (Sec. 3.3.2 of [cocoteeg]_ shows explicit 3D
      spatial PE yields inconsistent gains).
    - **Spectral.** Learned implicitly by the parallel multi-scale temporal
      convolutional filter bank spanning short (30 ms at 100 Hz) to long
      (1.21 s at 100 Hz) receptive fields.

    .. rubric:: Additional Mechanisms

    - **Feature extraction & headless mode.** Calling
      ``model(x, return_features=True)`` returns
      ``{"features": tokens, "embedding": embedding, "cls_token": None}`` where
      ``tokens`` has shape ``(B, C * S, embed_dim)`` and ``embedding`` has shape
      ``(B, embed_dim)``. Construct with ``n_outputs=None`` for an encoder-only
      feature extractor and attach a task head later via
      :meth:`reset_head`.
    - **Pretraining objective (paper).** In [cocoteeg]_, the backbone and
      attention pooling are pretrained with Momentum Contrast (MoCo; momentum
      0.999, temperature :math:`\tau = 0.07`, queue size 65,536, two-layer
      SimCLR MLP projector ``2048 -> 128``) using EEG augmentations (channel
      dropout, Gaussian noise, time masking, per-channel scaling/offset,
      band-stop filtering, phase jitter). This class implements the encoder and
      downstream prediction head only (not the MoCo momentum queue, projector,
      or augmentation pipeline).
    - **Equivalence notes.** Clean-room implementation from [cocoteeg]_ (no
      public upstream repository was released with the paper). Where [cocoteeg]_
      specifies kernel sizes spanning ``k = 3`` to ``121`` without enumerating
      intermediate taps, ``kernel_sizes`` defaults to 8 geometrically spaced
      odd lengths ``(3, 5, 9, 15, 25, 43, 73, 121)``. Default
      ``pooling="attention"`` pairs the paper's Sec. 2.4 attention pooling with
      the Sec. 2.3 residual GLU head so a single model handles arbitrary channel
      counts and durations; pass ``pooling="flatten"`` (with explicit
      ``n_chans`` and ``n_times``) to reproduce the fixed-geometry flattened
      head described in Sec. 2.3.

    Parameters
    ----------
    patch_size : int, default=50
        Temporal :math:`L_2` pooling kernel size and stride in samples (0.5 s
        at 100 Hz; Table 1 of [cocoteeg]_). Trailing samples beyond
        :math:`\lfloor T / P \rfloor \cdot P` are dropped.
    kernel_sizes : sequence of int, default=(3, 5, 9, 15, 25, 43, 73, 121)
        Odd kernel sizes for the parallel 1D temporal convolution branches.
        ``embed_dim`` must be divisible by ``len(kernel_sizes)``.
    n_groups : int, default=8
        Number of groups for ``GroupNorm`` inside each convolutional branch.
        Must divide ``embed_dim // len(kernel_sizes)``.
    l2_pool_eps : float, default=1e-12
        Small positive floor inside the :math:`L_2` pooling square root for
        finite gradients on silent inputs.
    fourier_min_timescale : float, default=1.0
        Minimum timescale :math:`\tau_0` of the linearly spaced temporal
        Fourier positional encoding.
    fourier_max_timescale : float, default=100.0
        Maximum timescale :math:`\tau_{D/2 - 1}` of the linearly spaced
        temporal Fourier positional encoding; must exceed
        ``fourier_min_timescale``.
    embed_dim : int, default=512
        Token embedding dimension (Table 1 of [cocoteeg]_). Must be even and
        divisible by ``n_heads`` and ``len(kernel_sizes)``.
    n_layers : int, default=12
        Number of Transformer encoder blocks (Table 1 of [cocoteeg]_).
    n_heads : int, default=8
        Number of attention heads per Transformer block (Table 1 of
        [cocoteeg]_).
    ffn_dim : int or None, default=None
        Hidden width of the SwiGLU feed-forward network. Defaults to
        ``4 * embed_dim`` (2048 when ``embed_dim=512``, Table 1 of
        [cocoteeg]_).
    drop_prob : float, default=0.1
        Dropout probability applied in attention, feed-forward layers, and the
        classification head.
    drop_path_rate : float, default=0.1
        Maximum stochastic depth (DropPath) rate linearly scheduled across
        encoder blocks (Table 1 of [cocoteeg]_).
    layer_scale : float, default=1e-4
        Initial value of the learnable per-channel LayerScale parameters in
        each Transformer block (Sec. 2.3 of [cocoteeg]_).
    norm_eps : float, default=1e-6
        Epsilon for ``LayerNorm`` layers in the tokenizer, encoder, and head.
    activation : type of nn.Module, default=nn.GELU
        Activation class used in the multiscale convolutional branches, the
        head projector, and the residual GLU gates.
    ffn_activation : type of nn.Module, default=nn.SiLU
        Gate activation class used inside the Transformer SwiGLU feed-forward
        blocks (``nn.SiLU`` gives SwiGLU).
    pooling : {'attention', 'flatten'}, default='attention'
        How encoder token features ``(B, C * S, D)`` are aggregated before the
        classification head. ``'attention'`` applies the paper's simplified
        attention pooling (Sec. 2.4) and supports variable ``n_chans`` and
        ``n_times``; ``'flatten'`` concatenates all ``C * S * D`` token
        features (Sec. 2.3) and fixes the input geometry to ``(n_chans,
        n_times)``.
    head_hidden_dim : int, default=1024
        Hidden dimension :math:`d_{\text{proj}}` of the residual GLU
        classification head (Table 2 of [cocoteeg]_).
    head_n_layers : int, default=2
        Number of residual GLU blocks :math:`L_h` in the classification head
        (Table 2 of [cocoteeg]_).
    head_residual_scale : float, default=0.5
        Scaled residual multiplier :math:`\alpha` applied to each GLU block in
        the classification head (Sec. 2.3 of [cocoteeg]_).
    channel_strategy : str, default="native"
        How another input montage reaches the encoder; see
        :class:`~braindecode.models.base.EEGModuleMixin`.
    channel_strategy_kwargs : dict or None, default=None
        Options for :class:`~braindecode.modules.ChannelLayer`.

    References
    ----------
    .. [cocoteeg] G. Mahuas, V. Shevchenko, U. Tanielian, Y. Bendou, and
       R. Gao. CoCoT-EEG: Contrastive-Pretrained Multiscale Convolutional
       Transformer for EEG Decoding. arXiv:2607.09543 (2026).
       https://arxiv.org/abs/2607.09543
    """

    __jit_ignored_attributes__ = [
        *EEGModuleMixin.__jit_ignored_attributes__,
        "_activation",
    ]
    _time_axis = "free"
    _channel_axis = "free"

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
        # Multiscale convolutional tokenizer parameters
        patch_size: PositiveInt = 50,
        kernel_sizes: Annotated[Sequence[OddInt], Field(min_length=1)] = (
            3,
            5,
            9,
            15,
            25,
            43,
            73,
            121,
        ),
        n_groups: PositiveInt = 8,
        l2_pool_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-12,
        fourier_min_timescale: Annotated[
            PositiveFloat, Field(allow_inf_nan=False)
        ] = 1.0,
        fourier_max_timescale: Annotated[
            PositiveFloat, Field(allow_inf_nan=False)
        ] = 100.0,
        # Transformer encoder parameters
        embed_dim: Annotated[int, Field(ge=2, multiple_of=2)] = 512,
        n_layers: PositiveInt = 12,
        n_heads: PositiveInt = 8,
        ffn_dim: PositiveInt | None = None,
        drop_prob: Probability = 0.1,
        drop_path_rate: Probability = 0.1,
        layer_scale: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-4,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        activation: type[nn.Module] = nn.GELU,
        ffn_activation: type[nn.Module] = nn.SiLU,
        # Pooling and classification head parameters
        pooling: Literal["attention", "flatten"] = "attention",
        head_hidden_dim: PositiveInt = 1024,
        head_n_layers: NonNegativeInt = 2,
        head_residual_scale: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 0.5,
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

        resolved_kernels = tuple(int(k) for k in kernel_sizes)
        resolved_ffn_dim = 4 * embed_dim if ffn_dim is None else ffn_dim

        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        check_divisible(embed_dim=embed_dim, n_branches=len(resolved_kernels))
        branch_dim = embed_dim // len(resolved_kernels)
        check_divisible(branch_dim=branch_dim, n_groups=n_groups)
        check_bounds(
            fourier_min_timescale=fourier_min_timescale,
            fourier_max_timescale=fourier_max_timescale,
            strict=True,
        )
        for name, act in (
            ("activation", activation),
            ("ffn_activation", ffn_activation),
        ):
            if not isinstance(act, type) or not issubclass(act, nn.Module):
                raise ValueError(f"{name} must be an nn.Module class, got {act!r}.")

        self._min_n_times = patch_size
        declared_n_times = self._signal_param("n_times")
        if declared_n_times is not None:
            check_bounds(patch_size=patch_size, n_times=declared_n_times)

        self.tokenizer = _MultiScaleConvTokenizer(
            kernel_sizes=resolved_kernels,
            embed_dim=embed_dim,
            n_groups=n_groups,
            patch_size=patch_size,
            l2_pool_eps=l2_pool_eps,
            fourier_min_timescale=fourier_min_timescale,
            fourier_max_timescale=fourier_max_timescale,
            norm_eps=norm_eps,
            activation=activation,
        )

        # Linearly increasing stochastic depth schedule across encoder layers.
        dpr = (
            [drop_path_rate * i / (n_layers - 1) for i in range(n_layers)]
            if n_layers > 1
            else [float(drop_path_rate)]
        )
        norm_factory = partial(nn.LayerNorm, eps=norm_eps)
        self.encoder = nn.Sequential(
            *[
                PreNormBlock(
                    dim=embed_dim,
                    attn=TimmAttention(
                        dim=embed_dim,
                        num_heads=n_heads,
                        qkv_bias=True,
                        attn_drop=drop_prob,
                        proj_drop=drop_prob,
                    ),
                    mlp=FeedForwardBlock(
                        emb_size=embed_dim,
                        expansion=1,
                        drop_p=drop_prob,
                        activation=ffn_activation,
                        hidden_features=resolved_ffn_dim,
                        gated=True,
                        output_drop_p=drop_prob,
                    ),
                    norm_layer=norm_factory,
                    drop_path=dpr[i],
                    layer_scale=layer_scale,
                )
                for i in range(n_layers)
            ]
        )

        self.pooling = pooling
        self.attention_pool: nn.Linear | None
        if pooling == "attention":
            self.attention_pool = nn.Linear(embed_dim, 1)
            head_in_dim = embed_dim
        else:
            declared_n_chans = self._signal_param("n_chans")
            if declared_n_chans is None or declared_n_times is None:
                raise ValueError(
                    "pooling='flatten' requires both n_chans and n_times "
                    "(or input_window_seconds and sfreq)."
                )
            self.attention_pool = None
            self._time_axis = "fixed"
            self._channel_axis = "fixed"
            self._feature_axes_flexible = (True, True)
            # Number of non-overlapping L2-pooled patches: floor(n_times / patch_size).
            n_patches = declared_n_times // patch_size
            head_in_dim = declared_n_chans * n_patches * embed_dim

        self._head_in_dim = head_in_dim
        self._head_hidden_dim = head_hidden_dim
        self._head_n_layers = head_n_layers
        self._head_residual_scale = head_residual_scale
        self._drop_prob = drop_prob
        self._norm_eps = norm_eps
        self._activation = activation
        self.final_layer = self._build_head(self.n_outputs)

    def _build_head(self, n_outputs: int) -> _GLUHead:
        """Build the residual GLU classification/regression head."""
        return _GLUHead(
            in_features=self._head_in_dim,
            hidden_dim=self._head_hidden_dim,
            n_outputs=n_outputs,
            n_layers=self._head_n_layers,
            drop_prob=self._drop_prob,
            activation=self._activation,
            residual_scale=self._head_residual_scale,
            norm_eps=self._norm_eps,
        )

    def reset_head(self, n_outputs: int) -> None:
        """Replace the downstream residual GLU head for ``n_outputs`` targets."""
        self.final_layer = self._build_head(n_outputs)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Forward pass returning predictions or encoder features.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            If ``True``, return a dictionary with ``"features"`` of shape
            ``(batch, n_chans * n_patches, embed_dim)``, ``"embedding"`` of
            shape ``(batch, embed_dim)``, and ``"cls_token": None``.

        Returns
        -------
        torch.Tensor or dict
            Logits of shape ``(batch, n_outputs)``, or the feature dictionary
            when ``return_features=True``.
        """
        # Stage 1: multiscale conv stem, L2 pooling, LayerNorm, temporal Fourier PE.
        tokens = self.tokenizer(x)  # (batch, n_chans * n_patches, embed_dim)
        # Stage 2: Transformer encoder over all channel-time tokens.
        tokens = self.encoder(tokens)  # (batch, n_chans * n_patches, embed_dim)
        # Stage 3: token pooling into fixed-width embedding.
        if self.attention_pool is not None:
            attn_weights = F.softmax(
                self.attention_pool(tokens), dim=1
            )  # (batch, n_chans * n_patches, 1)
            embedding = (tokens * attn_weights).sum(dim=1)  # (batch, embed_dim)
            if return_features:
                return {"features": tokens, "embedding": embedding, "cls_token": None}
            head_input = embedding  # (batch, embed_dim)
        else:
            if return_features:
                return {
                    "features": tokens,
                    "embedding": tokens.mean(dim=1),  # (batch, embed_dim)
                    "cls_token": None,
                }
            head_input = tokens.flatten(1)  # (batch, n_chans * n_patches * embed_dim)
        # Stage 4: residual GLU head on pooled or flattened token representation.
        return self.final_layer(head_input)  # (batch, n_outputs)


class _MultiScaleConvTokenizer(nn.Module):
    """Parallel multiscale 1D conv stem, L2 pooling, and temporal Fourier PE.

    Applies parallel same-padded 1D convolutions (each with GroupNorm and
    activation) to every EEG channel independently, patchifies in feature space
    via non-overlapping L2 pooling, normalizes tokens with LayerNorm, adds
    deterministic temporal Fourier positional encodings shared across channels,
    and flattens channel and patch dimensions.

    Input shape: ``(batch, n_chans, n_times)``.
    Output shape: ``(batch, n_chans * n_patches, embed_dim)``, where
    ``n_patches = n_times // patch_size``.
    """

    def __init__(
        self,
        kernel_sizes: tuple[int, ...],
        embed_dim: int,
        n_groups: int,
        patch_size: int,
        l2_pool_eps: float,
        fourier_min_timescale: float,
        fourier_max_timescale: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        branch_dim = embed_dim // len(kernel_sizes)
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.l2_pool_eps = l2_pool_eps
        self.fourier_min_timescale = fourier_min_timescale
        self.fourier_max_timescale = fourier_max_timescale
        self.conv_bank = InceptionBlock(
            [
                nn.Sequential(
                    nn.Conv1d(1, branch_dim, kernel_size=k, padding=k // 2),
                    nn.GroupNorm(n_groups, branch_dim),
                    activation(),
                )
                for k in kernel_sizes
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, n_chans, n_times = x.shape
        # Fold batch and channel axes for channel-independent 1D convolutions.
        flat_x = x.reshape(batch * n_chans, 1, n_times)  # (batch * n_chans, 1, n_times)
        # Parallel multiscale temporal convolutions concatenated along features.
        features = self.conv_bank(flat_x)  # (batch * n_chans, embed_dim, n_times)
        # Feature-space patchification via L2 pooling with kernel=stride=patch_size.
        pooled_sq = F.avg_pool1d(
            features.square(), kernel_size=self.patch_size, stride=self.patch_size
        )  # (batch * n_chans, embed_dim, n_patches)
        tokens = torch.sqrt(
            pooled_sq * self.patch_size + self.l2_pool_eps
        )  # (batch * n_chans, embed_dim, n_patches)
        n_patches = tokens.shape[-1]
        # Restore (batch, n_chans, n_patches, embed_dim) and apply LayerNorm.
        tokens = tokens.transpose(1, 2).reshape(
            batch, n_chans, n_patches, self.embed_dim
        )  # (batch, n_chans, n_patches, embed_dim)
        tokens = self.norm(tokens)  # (batch, n_chans, n_patches, embed_dim)
        # Deterministic temporal Fourier positional encoding shared across channels.
        # Compute in at least float32 (keeping float64 when active) for bf16/fp16 precision.
        pe_dtype = torch.promote_types(tokens.dtype, torch.float32)
        positions = torch.arange(
            n_patches, device=x.device, dtype=pe_dtype
        )  # (n_patches,)
        timescales = torch.linspace(
            self.fourier_min_timescale,
            self.fourier_max_timescale,
            self.embed_dim // 2,
            device=x.device,
            dtype=pe_dtype,
        )  # (embed_dim // 2,)
        angles = positions.unsqueeze(1) / timescales.unsqueeze(
            0
        )  # (n_patches, embed_dim // 2)
        pe = (
            torch.stack((angles.sin(), angles.cos()), dim=-1)
            .reshape(1, 1, n_patches, self.embed_dim)
            .to(dtype=tokens.dtype)
        )  # (1, 1, n_patches, embed_dim)
        tokens = tokens + pe  # (batch, n_chans, n_patches, embed_dim)
        # Flatten channel and patch dimensions into the token sequence.
        return tokens.reshape(
            batch, n_chans * n_patches, self.embed_dim
        )  # (batch, n_chans * n_patches, embed_dim)


class _GLUHead(nn.Module):
    """CoCoT-EEG downstream residual GLU prediction head.

    Projects input features to ``hidden_dim`` with activation and dropout,
    applies ``n_layers`` scaled pre-LayerNorm residual GLU blocks using
    :class:`~braindecode.modules.GatedLinearUnit`, adds a skip connection from
    the head input after final LayerNorm, and maps to ``n_outputs`` logits.
    The shared ``MLP`` and ``FeedForwardBlock`` in ``braindecode.modules`` do
    not provide this multi-block scaled-residual GLU stack with an outer input
    skip connection.

    Input shape: ``(batch, in_features)``.
    Output shape: ``(batch, n_outputs)``.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        n_outputs: int,
        n_layers: int,
        drop_prob: float,
        activation: type[nn.Module],
        residual_scale: float,
        norm_eps: float,
    ) -> None:
        super().__init__()
        self.residual_scale = residual_scale
        self.projector = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim, eps=norm_eps),
                    nn.Linear(hidden_dim, 2 * hidden_dim),
                    GatedLinearUnit(activation=activation),
                    nn.Dropout(drop_prob),
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim, eps=norm_eps)
        self.skip: nn.Module = (
            nn.Linear(in_features, hidden_dim, bias=False)
            if in_features != hidden_dim
            else nn.Identity()
        )
        self.out_proj = nn.Linear(hidden_dim, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Project input features to head hidden dimension.
        h = self.projector(x)  # (batch, hidden_dim)
        # Apply scaled residual GLU blocks.
        for block in self.blocks:
            h = h + self.residual_scale * block(h)  # (batch, hidden_dim)
        # Final LayerNorm plus outer skip connection from head input.
        h = self.norm(h) + self.skip(x)  # (batch, hidden_dim)
        # Linear prediction layer (no trailing softmax).
        return self.out_proj(h)  # (batch, n_outputs)
