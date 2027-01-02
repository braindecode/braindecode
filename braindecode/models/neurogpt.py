# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""NeuroGPT: EEG Conformer chunk encoder with a causal GPT-2 chunk backbone."""

from __future__ import annotations

from functools import partial
from typing import Annotated, Dict, Literal, Optional, Union

import torch
from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from torch import Tensor, nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    check_bounds,
    check_divisible,
    check_n_chans,
)
from braindecode.modules import (
    FeedForwardBlock,
    MultiHeadAttention,
    PreNormBlock,
    PreNormTransformerBlock,
    TimmAttention,
    TimmMlp,
)


class NeuroGPT(EEGModuleMixin, nn.Module):
    r"""NeuroGPT from Cui et al. (2024) [cui2024neurogpt]_.

    :bdg-danger:`Foundation Model` :bdg-success:`Convolution`

    :Application: General
    :Modality: EEG
    :Task: Prediction, Embedding
    :Sampling rate: 250 Hz
    :Inputs: n_chans, n_outputs
    :Example: ``NeuroGPT(n_chans=22, n_outputs=4, n_times=1000, sfreq=250.0)``
    :bdg-info:`Attention/Transformer`

    .. figure:: ../_static/model/neurogpt_arch.png
       :align: center
       :alt: NeuroGPT Architecture
       :width: 680px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of **Neuro-GPT** from Cui et al.
    (*IEEE ISBI*, 2024) [cui2024neurogpt]_, pairing a spatio-temporal EEG
    Conformer chunk encoder with a GPT-2-style causal Transformer backbone for
    EEG representation learning and downstream classification.

    .. rubric:: Architecture Overview

    With ``B`` the batch size, ``C = n_chans``, ``T = n_times``, ``N`` the
    number of sliding chunks ``(T - chunk_samples) // chunk_stride + 1``,
    ``L`` the intra-chunk token count
    ``((chunk_samples - filter_time_length + 1) - pool_time_length) // pool_time_stride + 1``
    (``27`` for the default 500-sample 2 s chunk at 250 Hz), ``F = n_filters_time``
    (``40``), and ``D = embed_dim`` (``768``):

    ::

        x: (B, C, T)
          -> unfold sliding chunks (chunk_samples, chunk_stride) -> (B * N, C, chunk_samples)
          -> chunk_stem: Conv2d(1, F, (1, k)) -> Conv2d(F, F, (C, 1)) -> BN -> conv_activation
                         -> AvgPool2d((1, P), (1, S)) -> Dropout -> Conv2d(F, F, (1, 1))
               -> (B * N, L, F)
          -> + encoder_pos_embed -> encoder_layers PreNorm self-attention blocks -> encoder_norm
               -> flatten (B, N, L * F) -> chunk_proj -> (B, N, D)
          -> + chunk_pos_embed[:N] -> pos_drop
          -> n_layers causal PreNorm Transformer blocks (lower-triangular mask) -> final_norm
               -> tokens: (B, N, D)
          -> pool_mode ("mean" or "last") -> (B, D) -> head_drop -> final_layer -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``NeuroGPT.chunk_stem`` **(Spatio-Temporal Convolutional Stem)**

      - *Operations:* :class:`_ChunkConvStem` applies a temporal
        :class:`torch.nn.Conv2d` ``(1, filter_time_length)`` followed by a
        full-montage spatial :class:`torch.nn.Conv2d` ``(n_chans, 1)``,
        :class:`torch.nn.BatchNorm2d`, ``conv_activation`` (default
        :class:`torch.nn.ELU`), temporal :class:`torch.nn.AvgPool2d`,
        :class:`torch.nn.Dropout`, and a ``1x1`` channel-mixing projection.
      - *Role:* Extracts denoised spatio-temporal local patch sequences
        ``(B * N, L, F)`` independently from every 2-second EEG chunk.

    - ``NeuroGPT.encoder_blocks`` **(Intra-Chunk Conformer Encoder)**

      - *Operations:* Adds learned intra-chunk positional embeddings
        ``encoder_pos_embed`` and applies ``encoder_layers`` shared
        :class:`~braindecode.modules.PreNormBlock` layers built from
        :class:`~braindecode.modules.TimmAttention` and
        :class:`~braindecode.modules.TimmMlp`, followed by ``encoder_norm``
        and linear ``chunk_proj`` mapping ``L * F`` (``27 * 40 = 1080`` by
        default) into ``embed_dim``.
      - *Role:* Integrates intra-chunk temporal structure before projecting
        each EEG chunk into a single GPT-style latent token.

    - ``NeuroGPT.decoder_blocks`` **(Causal Chunk-Sequence GPT Backbone)**

      - *Operations:* Adds learned chunk-sequence positional embeddings
        ``chunk_pos_embed`` (linearly interpolated when ``N > max_chunks``),
        applies ``pos_drop``, and passes the ``N`` chunk tokens through
        ``n_layers`` shared :class:`~braindecode.modules.PreNormTransformerBlock`
        stages (:class:`~braindecode.modules.MultiHeadAttention` +
        :class:`~braindecode.modules.FeedForwardBlock`) using a strict
        lower-triangular causal attention mask, followed by ``final_norm``.
      - *Role:* Models autoregressive multi-chunk temporal context so chunk
        ``t`` attends only to chunks ``<= t``.

    - ``NeuroGPT.head_drop`` and ``NeuroGPT.final_layer`` **(Downstream Head)**

      - *Operations:* Aggregates contextualized chunk tokens via mean or
        last-chunk pooling (``pool_mode``), applies ``head_drop``, and maps
        to ``n_outputs`` logits through :class:`torch.nn.Linear`.
      - *Role:* Downstream EEG classification or regression readout.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Two-level hierarchy — local ``filter_time_length``
      convolution and pooling within each ``chunk_samples`` window (default
      500 samples = 2 s at 250 Hz with ``chunk_stride=450`` for 10% overlap),
      intra-chunk bidirectional self-attention, and inter-chunk causal
      self-attention across all chunks of arbitrary length ``T >= chunk_samples``.
    - **Spatial:** The spatial convolution ``(n_chans, 1)`` learns montage-wide
      spatial filters per chunk. Passing ``channel_strategy`` (for example
      ``"spline"`` or ``"idw"``) maps arbitrary electrode layouts onto the
      canonical 22-channel 10-20 target montage ``NEUROGPT_CHANNEL_ORDER``
      before encoding.
    - **Spectral:** Implicitly learned through the temporal FIR filterbank
      ``(1, filter_time_length)`` and temporal average pooling; no explicit
      Fourier or wavelet transform is used.

    .. rubric:: Additional Mechanisms

    - **Strict causal chunk attention:** Every layer in ``decoder_blocks`` uses
      a lower-triangular boolean attention mask so chunk ``i`` never reads from
      future chunks ``j > i``.
    - **Variable-length recordings:** Declares ``_time_axis = "free"`` with
      ``_min_n_times = chunk_samples``. Recordings yielding more than
      ``max_chunks`` chunks interpolate ``chunk_pos_embed`` linearly along the
      chunk axis.
    - **Scope:** Implements the downstream encoder, causal GPT-2 backbone, and
      linear readout. Self-supervised masked/next-chunk pretraining objectives
      and reconstruction decoders are not part of this class.
    - **GPT-2 Base head count:** The paper's GPT-2 Base backbone uses
      ``embed_dim=768``, ``n_layers=12``, and ``n_heads=12``. The default here
      uses ``n_heads=8`` so the default head count divides both ``768`` and
      smaller embedding widths such as ``128``; pass ``n_heads=12`` for exact
      12-head GPT-2 Base parity.

    Parameters
    ----------
    chunk_samples : int, default=500
        Number of time samples per EEG chunk (2.0 s at 250 Hz in
        [cui2024neurogpt]_).
    chunk_stride : int, default=450
        Step in samples between consecutive sliding chunks (0.2 s / 10%
        overlap at 250 Hz in [cui2024neurogpt]_).
    n_filters_time : int, default=40
        Number of temporal filters and intra-chunk Conformer token width
        (``40`` in [cui2024neurogpt]_). Must be divisible by ``encoder_heads``.
    filter_time_length : int, default=25
        Temporal convolution kernel length inside ``chunk_stem``.
    pool_time_length : int, default=75
        Temporal average-pooling window length inside ``chunk_stem``.
    pool_time_stride : int, default=15
        Temporal average-pooling stride inside ``chunk_stem``.
    encoder_layers : int, default=6
        Number of intra-chunk pre-norm self-attention blocks in the Conformer
        encoder (``6`` in [cui2024neurogpt]_).
    encoder_heads : int, default=10
        Number of self-attention heads in ``encoder_blocks``.
    encoder_mlp_ratio : float, default=4.0
        FFN expansion multiplier inside ``encoder_blocks``.
    embed_dim : int, default=768
        Token embedding dimension of the causal GPT backbone (GPT-2 Base width
        ``768`` in [cui2024neurogpt]_). Must be divisible by ``n_heads``.
    n_layers : int, default=12
        Number of causal Transformer blocks in ``decoder_blocks`` (``12`` for
        GPT-2 Base in [cui2024neurogpt]_).
    n_heads : int, default=8
        Number of causal self-attention heads in ``decoder_blocks``.
    mlp_ratio : float, default=4.0
        FFN expansion multiplier inside ``decoder_blocks``.
    max_chunks : int, default=64
        Number of learned chunk-sequence positional slots in
        ``chunk_pos_embed`` (interpolated if a recording produces more chunks).
    pool_mode : {"mean", "last"}, default="mean"
        Aggregation over contextualized chunk tokens before ``final_layer``:
        ``"mean"`` averages across chunks and ``"last"`` selects the final
        causal chunk token.
    qkv_bias : bool, default=True
        Enable query/key/value projection biases in both Transformer stages.
    attn_drop_prob : float, default=0.1
        Dropout probability inside attention and feed-forward sub-layers.
    drop_prob : float, default=0.1
        Dropout probability in ``chunk_stem``, ``pos_drop``, and ``head_drop``.
    drop_path_prob : float, default=0.0
        Stochastic depth rate applied to residual branches in both Transformer
        stages.
    norm_eps : float, default=1e-5
        Numerical epsilon for all :class:`torch.nn.LayerNorm` layers.
    init_std : float, default=0.02
        Standard deviation for normal initialization of ``encoder_pos_embed``
        and ``chunk_pos_embed``.
    conv_activation : type[nn.Module], default=nn.ELU
        Activation class used inside ``chunk_stem``.
    activation : type[nn.Module], default=nn.GELU
        Activation class used inside the Conformer and causal GPT FFNs.
    channel_strategy : str, default="native"
        How to adapt input channels to the canonical 22-channel 10-20 montage
        (``"native"`` uses ``n_chans`` directly; see
        :class:`~braindecode.modules.ChannelLayer` for interpolation strategies).
    channel_strategy_kwargs : dict or None, default=None
        Optional keyword arguments forwarded to
        :class:`~braindecode.modules.ChannelLayer`.

    References
    ----------
    .. [cui2024neurogpt] Cui, W., Jeong, W., Thölke, P., Medani, T., Jerbi, K.,
       Joshi, A. A., & Leahy, R. M. (2024). Neuro-GPT: Towards A Foundation
       Model for EEG. In 2024 IEEE International Symposium on Biomedical
       Imaging (ISBI), pp. 1-5. https://doi.org/10.1109/ISBI56570.2024.10635453
       (preprint arXiv:2311.03764).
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
        chunk_samples: PositiveInt = 500,
        chunk_stride: PositiveInt = 450,
        n_filters_time: PositiveInt = 40,
        filter_time_length: PositiveInt = 25,
        pool_time_length: PositiveInt = 75,
        pool_time_stride: PositiveInt = 15,
        encoder_layers: NonNegativeInt = 6,
        encoder_heads: PositiveInt = 10,
        encoder_mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 4.0,
        embed_dim: PositiveInt = 768,
        n_layers: PositiveInt = 12,
        n_heads: PositiveInt = 8,
        mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 4.0,
        max_chunks: PositiveInt = 64,
        pool_mode: Literal["mean", "last"] = "mean",
        qkv_bias: bool = True,
        attn_drop_prob: Probability = 0.1,
        drop_prob: Probability = 0.1,
        drop_path_prob: Probability = 0.0,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        init_std: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.02,
        conv_activation: type[nn.Module] = nn.ELU,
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

        if not isinstance(conv_activation, type) or not issubclass(
            conv_activation, nn.Module
        ):
            raise ValueError(
                f"conv_activation must be an nn.Module subclass, got {conv_activation!r}."
            )
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )
        if pool_mode not in ("mean", "last"):
            raise ValueError(f"pool_mode must be 'mean' or 'last', got {pool_mode!r}.")

        check_divisible(n_filters_time=n_filters_time, encoder_heads=encoder_heads)
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        check_bounds(filter_time_length=filter_time_length, chunk_samples=chunk_samples)
        n_conv_steps = int(chunk_samples) - int(filter_time_length) + 1
        check_bounds(pool_time_length=pool_time_length, n_conv_steps=n_conv_steps)

        self.chunk_samples = int(chunk_samples)
        self.chunk_stride = int(chunk_stride)
        self.n_filters_time = int(n_filters_time)
        self.filter_time_length = int(filter_time_length)
        self.pool_time_length = int(pool_time_length)
        self.pool_time_stride = int(pool_time_stride)
        self.encoder_layers = int(encoder_layers)
        self.encoder_heads = int(encoder_heads)
        self.encoder_mlp_ratio = float(encoder_mlp_ratio)
        self.embed_dim = int(embed_dim)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.max_chunks = int(max_chunks)
        self.pool_mode = pool_mode
        self.qkv_bias = bool(qkv_bias)
        self.attn_drop_prob = float(attn_drop_prob)
        self.drop_prob = float(drop_prob)
        self.drop_path_prob = float(drop_path_prob)
        self.norm_eps = float(norm_eps)
        self.init_std = float(init_std)
        self.conv_activation = conv_activation
        self.activation = activation

        # Closed-form intra-chunk token count: (500 - 25 + 1 - 75) // 15 + 1 = 27
        self.n_intra_tokens = (
            n_conv_steps - self.pool_time_length
        ) // self.pool_time_stride + 1

        # Stage 1: Spatio-temporal EEG Conformer chunk encoder
        self.chunk_stem = _ChunkConvStem(
            n_chans=self.n_chans,
            n_filters_time=self.n_filters_time,
            filter_time_length=self.filter_time_length,
            pool_time_length=self.pool_time_length,
            pool_time_stride=self.pool_time_stride,
            drop_prob=self.drop_prob,
            activation=self.conv_activation,
        )
        self.encoder_pos_embed = nn.Parameter(
            torch.zeros(1, self.n_intra_tokens, self.n_filters_time)
        )
        enc_mlp_hidden = max(
            1, int(round(self.n_filters_time * self.encoder_mlp_ratio))
        )
        norm_layer = partial(nn.LayerNorm, eps=self.norm_eps)
        self.encoder_blocks = nn.ModuleList(
            [
                PreNormBlock(
                    dim=self.n_filters_time,
                    attn=TimmAttention(
                        dim=self.n_filters_time,
                        num_heads=self.encoder_heads,
                        qkv_bias=self.qkv_bias,
                        attn_drop=self.attn_drop_prob,
                        proj_drop=self.attn_drop_prob,
                    ),
                    mlp=TimmMlp(
                        in_features=self.n_filters_time,
                        hidden_features=enc_mlp_hidden,
                        act_layer=self.activation,
                        drop=self.attn_drop_prob,
                    ),
                    norm_layer=norm_layer,
                    drop_path=self.drop_path_prob,
                )
                for _ in range(self.encoder_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(self.n_filters_time, eps=self.norm_eps)
        self.chunk_proj = nn.Linear(
            self.n_intra_tokens * self.n_filters_time, self.embed_dim
        )

        # Stage 2: Causal chunk-sequence Transformer backbone (GPT-2 style)
        self.chunk_pos_embed = nn.Parameter(
            torch.zeros(1, self.max_chunks, self.embed_dim)
        )
        self.pos_drop = nn.Dropout(self.drop_prob)
        dec_mlp_hidden = max(1, int(round(self.embed_dim * self.mlp_ratio)))
        self.decoder_blocks = nn.ModuleList(
            [
                PreNormTransformerBlock(
                    dim=self.embed_dim,
                    attn=MultiHeadAttention(
                        emb_size=self.embed_dim,
                        num_heads=self.n_heads,
                        dropout=self.attn_drop_prob,
                        qkv_bias=self.qkv_bias,
                    ),
                    ffn=FeedForwardBlock(
                        emb_size=self.embed_dim,
                        expansion=1,
                        drop_p=self.attn_drop_prob,
                        activation=self.activation,
                        hidden_features=dec_mlp_hidden,
                    ),
                    drop_prob=self.attn_drop_prob,
                    eps=self.norm_eps,
                    drop_path=self.drop_path_prob,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.embed_dim, eps=self.norm_eps)

        # Downstream classification readout
        self.head_drop = nn.Dropout(self.drop_prob)
        self.final_layer = nn.Linear(self.embed_dim, self.n_outputs)

        self._min_n_times = self.chunk_samples
        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset submodule parameters and draw learned positional embeddings."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        nn.init.normal_(self.encoder_pos_embed, mean=0.0, std=self.init_std)
        nn.init.normal_(self.chunk_pos_embed, mean=0.0, std=self.init_std)

    def _chunk_positional_embedding(self, n_chunks: int) -> Tensor:
        """Return ``(1, n_chunks, embed_dim)`` chunk positional embeddings."""
        if n_chunks <= self.max_chunks:
            return self.chunk_pos_embed[:, :n_chunks, :]
        # Interpolate learned slots along the chunk axis when N > max_chunks
        return torch.nn.functional.interpolate(
            self.chunk_pos_embed.transpose(1, 2),
            size=n_chunks,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self, x: Tensor, return_features: bool = False
    ) -> Union[Tensor, Dict[str, Optional[Tensor]]]:
        """Encode EEG chunks with the Conformer stem and causal GPT backbone.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)`` with
            ``n_times >= chunk_samples``.
        return_features : bool, default=False
            When ``True``, return ``{"features": pooled, "cls_token": None,
            "tokens": tokens}``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits ``(batch, n_outputs)``, or the feature dictionary when
            ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"NeuroGPT expects 3-D input (batch, n_chans, n_times), got {x.ndim}-D."
            )
        check_n_chans(x, self.n_chans, "NeuroGPT")
        if x.shape[-1] < self.chunk_samples:
            raise ValueError(
                f"NeuroGPT needs at least {self.chunk_samples} time samples, "
                f"got {x.shape[-1]}."
            )

        batch_size, n_chans, _ = x.shape
        # Segment into sliding temporal chunks: (batch, n_chans, n_chunks, chunk_samples)
        chunks = x.unfold(-1, self.chunk_samples, self.chunk_stride)
        n_chunks = chunks.size(2)
        # Flatten batch and chunk axes for independent per-chunk encoding: (B * N, C, W)
        flat_chunks = chunks.permute(0, 2, 1, 3).reshape(
            batch_size * n_chunks, n_chans, self.chunk_samples
        )

        # Stage 1: Conformer CNN stem + intra-chunk positional encoding: (B * N, L, F)
        intra = self.chunk_stem(flat_chunks) + self.encoder_pos_embed
        # Intra-chunk self-attention blocks: (B * N, L, F)
        for enc_block in self.encoder_blocks:
            intra = enc_block(intra)
        intra = self.encoder_norm(intra)
        # Flatten intra-chunk tokens and project into GPT latent space: (B, N, D)
        tokens = self.chunk_proj(
            intra.reshape(
                batch_size, n_chunks, self.n_intra_tokens * self.n_filters_time
            )
        )

        # Stage 2: Add chunk positional embeddings and apply dropout: (B, N, D)
        tokens = self.pos_drop(tokens + self._chunk_positional_embedding(n_chunks))
        # Strict lower-triangular causal mask (True = attend): (1, 1, N, N)
        causal_mask = (
            torch.ones((n_chunks, n_chunks), device=tokens.device, dtype=torch.bool)
            .tril()
            .unsqueeze(0)
            .unsqueeze(0)
        )
        # Causal GPT-2 chunk-sequence blocks: (B, N, D)
        for dec_block in self.decoder_blocks:
            tokens = dec_block.forward_masked(tokens, causal_mask)
        # Final pre-head LayerNorm: (B, N, D)
        tokens = self.final_norm(tokens)

        # Pool contextualized chunk sequence to one embedding per trial: (B, D)
        if self.pool_mode == "last":
            pooled = tokens[:, -1]
        else:
            pooled = tokens.mean(dim=1)

        if return_features:
            out: Dict[str, Optional[Tensor]] = {
                "features": pooled,
                "cls_token": None,
                "tokens": tokens,
            }
            return out

        # Dropout and linear classification head: (B, n_outputs)
        return self.final_layer(self.head_drop(pooled))


class _ChunkConvStem(nn.Module):
    """Spatio-temporal 2-D convolutional stem for one EEG chunk.

    Steps: add singleton channel axis ``(N, 1, C, W)`` -> temporal
    ``Conv2d(1, F, (1, k))`` -> spatial ``Conv2d(F, F, (C, 1))`` ->
    ``BatchNorm2d(F)`` -> ``activation`` -> temporal ``AvgPool2d((1, P), (1, S))``
    -> ``Dropout`` -> ``Conv2d(F, F, (1, 1))`` -> transpose to token sequence.
    Input shape: ``(batch * n_chunks, n_chans, chunk_samples)``.
    Output shape: ``(batch * n_chunks, n_intra_tokens, n_filters_time)``.
    """

    def __init__(
        self,
        n_chans: int,
        n_filters_time: int,
        filter_time_length: int,
        pool_time_length: int,
        pool_time_stride: int,
        drop_prob: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.conv_time = nn.Conv2d(
            1, n_filters_time, kernel_size=(1, filter_time_length), stride=(1, 1)
        )
        self.conv_spat = nn.Conv2d(
            n_filters_time, n_filters_time, kernel_size=(n_chans, 1), stride=(1, 1)
        )
        self.bn = nn.BatchNorm2d(n_filters_time)
        self.act = activation()
        self.pool = nn.AvgPool2d(
            kernel_size=(1, pool_time_length), stride=(1, pool_time_stride)
        )
        self.drop = nn.Dropout(drop_prob)
        self.proj = nn.Conv2d(
            n_filters_time, n_filters_time, kernel_size=(1, 1), stride=(1, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        # Insert channel-feature axis for 2-D conv: (N, 1, n_chans, chunk_samples)
        h = x.unsqueeze(1)
        # Temporal filterbank followed by full-montage spatial filter: (N, F, 1, W_conv)
        h = self.conv_spat(self.conv_time(h))
        # Batch normalization, non-linearity, temporal pooling, dropout: (N, F, 1, L)
        h = self.drop(self.pool(self.act(self.bn(h))))
        # 1x1 mixing projection and contiguous token layout: (N, L, F)
        return self.proj(h).squeeze(2).transpose(1, 2).contiguous()


# Canonical 22-channel 10-20 scalp montage used by Neuro-GPT (Cui et al.,
# IEEE ISBI 2024; modern 10-20 labels T7/T8/P7/P8 for legacy T3/T4/T5/T6).
NEUROGPT_CHANNEL_ORDER: tuple[str, ...] = (
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "O2",
    "A1",
    "A2",
    "Oz",
)
NeuroGPT._channel_target = list(NEUROGPT_CHANNEL_ORDER)
