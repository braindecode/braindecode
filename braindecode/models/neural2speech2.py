# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Neural2Speech2 dual acoustic-linguistic pathway ECoG speech decoding encoder."""

from __future__ import annotations

from functools import partial
from typing import Annotated, Optional

import torch
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import sinusoidal_positional_encoding
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    check_bounds,
    check_divisible,
    check_n_chans,
)
from braindecode.modules import PreNormBlock, TimmAttention, TimmMlp


class Neural2Speech2(EEGModuleMixin, nn.Module):
    r"""Neural2Speech2 from Li et al (2025) [li2025neural2speech2]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent` :bdg-info:`Attention/Transformer`

    :Application: Speech Decoding
    :Modality: iEEG
    :Task: Prediction, Embedding
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs

    .. figure:: ../_static/model/neural2speech2_arch.png
       :align: center
       :alt: Neural2Speech2 Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of **Neural2Speech2** (*High-fidelity
    neural speech reconstruction through an efficient acoustic-linguistic
    dual-pathway framework*) from Li et al. (*eLife*, 2025/2026)
    [li2025neural2speech2]_. This class implements the standalone dual-pathway
    ECoG neural encoder and readout for speech decoding (utterance-level
    classification/regression via ``forward`` and frame-level acoustic sequence
    decoding via :meth:`decode_frames`); external autoregressive text-LLM
    sequence decoding belongs to ``neuroai``.

    .. rubric:: Architecture Overview

    ``Neural2Speech2`` encodes multi-channel intracranial ECoG recordings
    ``(batch, n_chans, n_times)`` into frame tokens with a strided 1-D
    convolutional patch stem and dynamic sinusoidal positional encodings,
    processes the frame sequence in parallel through a recurrent **acoustic
    pathway** (bidirectional LSTM) and a self-attention **linguistic pathway**
    (pre-norm Transformer), fuses both streams with a learned feature-wise
    sigmoid gate, and projects the pooled representation to ``n_outputs``::

        x: (B, C, T)
          -> patch_embed (Conv1d k=patch_size, s=patch_stride) -> transpose
          -> patch_norm (LayerNorm) -> patch_act -> + sinusoidal PE -> pos_drop
               -> tokens: (B, N_frames, D)
          -> [Acoustic Pathway]  acoustic_encoder (BiLSTM) -> acoustic_proj
               -> acoustic_norm -> h_ac: (B, N_frames, D)
          -> [Linguistic Pathway] linguistic_blocks[0..n_layers-1] (PreNorm)
               -> linguistic_norm -> h_ling: (B, N_frames, D)
          -> [Gated Cross-Fusion] g = sigmoid(fusion_gate([h_ac || h_ling]))
               -> fusion_norm(g * h_ac + (1 - g) * h_ling) -> h_fused: (B, N_frames, D)
          -> mean over N_frames -> head_drop -> final_layer -> (B, n_outputs)

    where ``B`` is the batch size, ``C = n_chans``, ``T = n_times``,
    ``N_frames = (T - patch_size) // patch_stride + 1``, and ``D = embed_dim``.
    The cross-pathway fusion gate computes

    .. math::

        g = \sigma\!\left(W_g [h_{\text{ac}} \parallel h_{\text{ling}}] + b_g\right),
        \qquad
        h_{\text{fused}} = \operatorname{LayerNorm}\!\left(
            g \odot h_{\text{ac}} + (1 - g) \odot h_{\text{ling}}
        \right).

    .. rubric:: Macro Components

    - ``Neural2Speech2.patch_embed``, ``patch_norm``, ``patch_act``, ``pos_drop``
      **(Strided Temporal ECoG Front-End)**

      - *Operations:* :class:`torch.nn.Conv1d` from ``n_chans`` to ``embed_dim``
        with kernel ``patch_size`` and stride ``patch_stride``, channel-last
        transposition, :class:`torch.nn.LayerNorm`, ``activation``, dynamic-length
        :func:`~braindecode.functional.sinusoidal_positional_encoding`, and
        dropout.
      - *Role:* Downsamples multi-channel ECoG recordings into frame-rate neural
        tokens of arbitrary sequence length while injecting temporal order.

    - ``Neural2Speech2.acoustic_encoder``, ``acoustic_proj``, ``acoustic_norm``
      **(Acoustic Pathway)**

      - *Operations:* ``acoustic_layers``-layer bidirectional
        :class:`torch.nn.LSTM` (hidden width ``acoustic_hidden_dim`` per
        direction), linear projection from ``2 * acoustic_hidden_dim`` to
        ``embed_dim``, and :class:`torch.nn.LayerNorm`.
      - *Role:* Models fine-grained local articulatory and acoustic trajectory
        dynamics (pitch, formants, voicing, and mel-envelope continuity) across
        consecutive ECoG frames.

    - ``Neural2Speech2.linguistic_blocks``, ``linguistic_norm``
      **(Linguistic Pathway)**

      - *Operations:* ``n_layers`` shared
        :class:`~braindecode.modules.PreNormBlock` layers built from
        :class:`~braindecode.modules.TimmAttention` and
        :class:`~braindecode.modules.TimmMlp`, followed by
        :class:`torch.nn.LayerNorm`.
      - *Role:* Captures long-range contextual and phonemic dependencies across
        the entire utterance via global multi-head self-attention.

    - ``Neural2Speech2.fusion_gate``, ``fusion_norm``
      **(Gated Acoustic-Linguistic Cross-Fusion)**

      - *Operations:* Linear gate ``fusion_gate`` mapping
        ``[h_ac || h_ling]`` of width ``2 * embed_dim`` to ``embed_dim``,
        element-wise sigmoid interpolation ``g * h_ac + (1 - g) * h_ling``, and
        :class:`torch.nn.LayerNorm`.
      - *Role:* Adaptively balances local acoustic precision and global
        linguistic context at every frame and feature dimension.

    - ``Neural2Speech2.head_drop`` and ``Neural2Speech2.final_layer``
      **(Readout Head)**

      - *Operations:* Temporal mean pooling over ``N_frames``, dropout
        ``head_drop``, and :class:`torch.nn.Linear` from ``embed_dim`` to
        ``n_outputs``.
      - *Role:* Maps fused dual-pathway neural representations to utterance-level
        predictions in ``forward``, or frame-level targets
        ``(batch, n_frames, n_outputs)`` in :meth:`decode_frames`.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Multi-scale complementary hierarchy — strided 1-D patch
      downsampling feeds both a bidirectional LSTM (local sequential continuity)
      and a Transformer encoder with dynamic sinusoidal positional encodings
      (global context over arbitrary window durations, ``_time_axis = "free"``).
    - **Spatial:** ``patch_embed`` mixes all ``n_chans`` intracranial ECoG
      electrodes jointly at each temporal stride without requiring electrode
      coordinates.
    - **Spectral:** Learned multi-channel 1-D temporal kernels of length
      ``patch_size`` extract broadband and high-gamma envelope modulations from
      the input ECoG time series.

    .. rubric:: Additional Mechanisms

    - **Frame-level sequence decoding:** Calling :meth:`decode_frames` returns
      ``(batch, n_frames, n_outputs)`` using the same ``head_drop`` and
      ``final_layer`` for frame-aligned acoustic regression (e.g., mel-spectrogram
      or pitch tracks).
    - **Pathway feature inspection:** Calling
      ``model(x, return_features=True)`` returns
      ``{"features": pooled, "acoustic_features": h_ac_pool, "linguistic_features": h_ling_pool, "cls_token": None}``
      (with ``"embedding"`` also populated by :class:`EEGModuleMixin`).
    - **Reuse of shared Braindecode primitives:** Positional encoding uses
      :func:`~braindecode.functional.sinusoidal_positional_encoding` and the
      linguistic pathway uses :class:`~braindecode.modules.PreNormBlock`,
      :class:`~braindecode.modules.TimmAttention`, and
      :class:`~braindecode.modules.TimmMlp` with zero private block copies.
    - **Scope limits:** External autoregressive text-LLM decoding, speech
      vocoders, and audio-side prosody pipelines are outside this class and
      belong to ``neuroai``.

    Parameters
    ----------
    patch_size : int, default=10
        Temporal kernel length (in samples) of the strided 1-D convolutional
        ECoG patch stem. Must be ``<= n_times`` when ``n_times`` is specified.
    patch_stride : int, default=5
        Temporal stride (in samples) of the 1-D convolutional ECoG patch stem.
    embed_dim : int, default=256
        Shared token embedding width across the stem, acoustic pathway
        projection, linguistic Transformer, and fusion gate. Must be divisible
        by ``n_heads``.
    acoustic_layers : int, default=2
        Number of stacked bidirectional LSTM layers in the acoustic pathway.
    acoustic_hidden_dim : int or None, default=None
        Per-direction hidden size of the acoustic bidirectional LSTM. When
        ``None``, defaults to ``max(1, embed_dim // 2)`` so the concatenated
        bidirectional width matches ``embed_dim`` for even widths.
    n_layers : int, default=3
        Number of pre-norm Transformer encoder blocks in the linguistic pathway.
    n_heads : int, default=8
        Number of self-attention heads in each linguistic Transformer block.
    mlp_ratio : float, default=4.0
        Feed-forward hidden-width expansion multiplier in each linguistic
        Transformer block.
    qkv_bias : bool, default=True
        Enable bias in the fused QKV projection of
        :class:`~braindecode.modules.TimmAttention`.
    pos_encoding_base : float, default=10000.0
        Longest wavelength base for
        :func:`~braindecode.functional.sinusoidal_positional_encoding`.
    attn_drop_prob : float, default=0.1
        Dropout probability inside linguistic self-attention and MLP sub-layers.
    drop_prob : float, default=0.1
        Dropout probability applied after positional encoding, between stacked
        acoustic LSTM layers (when ``acoustic_layers > 1``), and before
        ``final_layer``.
    norm_eps : float, default=1e-5
        Numerical epsilon for all :class:`torch.nn.LayerNorm` modules.
    activation : type[nn.Module], default=nn.GELU
        Activation class used in the strided temporal patch stem and linguistic
        Transformer FFNs.

    References
    ----------
    .. [li2025neural2speech2] Li, J., Guo, C., Zhang, C., Chang, E. F., &
       Li, Y. (2025). High-fidelity neural speech reconstruction through an
       efficient acoustic-linguistic dual-pathway framework. eLife.
       https://doi.org/10.7554/eLife.109400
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
        patch_size: PositiveInt = 10,
        patch_stride: PositiveInt = 5,
        embed_dim: PositiveInt = 256,
        acoustic_layers: PositiveInt = 2,
        acoustic_hidden_dim: PositiveInt | None = None,
        n_layers: PositiveInt = 3,
        n_heads: PositiveInt = 8,
        mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 4.0,
        qkv_bias: bool = True,
        pos_encoding_base: Annotated[
            PositiveFloat, Field(allow_inf_nan=False)
        ] = 10000.0,
        attn_drop_prob: Probability = 0.1,
        drop_prob: Probability = 0.1,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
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
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        known_n_times = self._signal_param("n_times")
        if known_n_times is not None:
            check_bounds(patch_size=patch_size, n_times=known_n_times)

        self.patch_size = int(patch_size)
        self._min_n_times = self.patch_size
        self.patch_stride = int(patch_stride)
        self.embed_dim = int(embed_dim)
        self.acoustic_layers = int(acoustic_layers)
        self.acoustic_hidden_dim = (
            max(1, self.embed_dim // 2)
            if acoustic_hidden_dim is None
            else int(acoustic_hidden_dim)
        )
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.qkv_bias = bool(qkv_bias)
        self.pos_encoding_base = float(pos_encoding_base)
        self.attn_drop_prob = float(attn_drop_prob)
        self.drop_prob = float(drop_prob)
        self.norm_eps = float(norm_eps)
        self.activation = activation

        # Strided 1-D convolutional temporal ECoG front-end
        self.patch_embed = nn.Conv1d(
            in_channels=self.n_chans,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_stride,
        )
        self.patch_norm = nn.LayerNorm(self.embed_dim, eps=self.norm_eps)
        self.patch_act = self.activation()
        self.pos_drop = nn.Dropout(self.drop_prob)

        # Acoustic pathway: stacked bidirectional LSTM + projection to embed_dim
        self.acoustic_encoder = nn.LSTM(
            input_size=self.embed_dim,
            hidden_size=self.acoustic_hidden_dim,
            num_layers=self.acoustic_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.drop_prob if self.acoustic_layers > 1 else 0.0,
        )
        self.acoustic_proj = nn.Linear(2 * self.acoustic_hidden_dim, self.embed_dim)
        self.acoustic_norm = nn.LayerNorm(self.embed_dim, eps=self.norm_eps)

        # Linguistic pathway: pre-norm Transformer encoder built from shared modules
        mlp_hidden = max(1, int(round(self.embed_dim * self.mlp_ratio)))
        norm_layer = partial(nn.LayerNorm, eps=self.norm_eps)
        self.linguistic_blocks = nn.ModuleList(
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
        self.linguistic_norm = nn.LayerNorm(self.embed_dim, eps=self.norm_eps)

        # Gated acoustic-linguistic cross-fusion
        self.fusion_gate = nn.Linear(2 * self.embed_dim, self.embed_dim)
        self.fusion_norm = nn.LayerNorm(self.embed_dim, eps=self.norm_eps)

        # Utterance / frame readout head
        self.head_drop = nn.Dropout(self.drop_prob)
        self.final_layer = nn.Linear(self.embed_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset all learnable submodule parameters."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()

    def _encode_pathways(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the strided stem, dual pathways, and gated cross-fusion.

        Steps: validate 3-D shape, channel count, and minimum length -> strided
        1-D convolution, ``LayerNorm``, ``activation``, and dynamic sinusoidal
        positional encoding -> parallel acoustic BiLSTM and linguistic
        Transformer pathways -> learned feature-wise sigmoid cross-fusion.
        Input shape: ``(batch, n_chans, n_times)``.
        Output shapes: three tensors of shape ``(batch, n_frames, embed_dim)``
        for ``(h_fused, h_ac, h_ling)``.
        """
        if x.ndim != 3:
            raise ValueError(
                "Neural2Speech2 expects 3-D input (batch, n_chans, n_times)."
            )
        check_n_chans(x, self.n_chans, "Neural2Speech2")
        if x.size(-1) < self.patch_size:
            raise ValueError(
                f"Input length ({x.size(-1)}) must be at least "
                f"patch_size ({self.patch_size})."
            )

        # Strided 1-D convolutional patch stem: (batch, n_frames, embed_dim)
        tokens = self.patch_embed(x).transpose(1, 2)
        tokens = self.patch_act(self.patch_norm(tokens))

        # Dynamic-length sinusoidal positional encoding: (batch, n_frames, embed_dim)
        pos = sinusoidal_positional_encoding(
            tokens.size(1),
            self.embed_dim,
            device=tokens.device,
            dtype=tokens.dtype,
            base=self.pos_encoding_base,
        ).unsqueeze(0)
        tokens = self.pos_drop(tokens + pos)

        # Acoustic pathway (bidirectional LSTM): (batch, n_frames, embed_dim)
        h_ac_seq, _ = self.acoustic_encoder(tokens)
        h_ac = self.acoustic_norm(self.acoustic_proj(h_ac_seq))

        # Linguistic pathway (pre-norm Transformer): (batch, n_frames, embed_dim)
        h_ling = tokens
        for block in self.linguistic_blocks:
            h_ling = block(h_ling)
        h_ling = self.linguistic_norm(h_ling)

        # Gated acoustic-linguistic cross-fusion: (batch, n_frames, embed_dim)
        gate = torch.sigmoid(self.fusion_gate(torch.cat((h_ac, h_ling), dim=-1)))
        h_fused = self.fusion_norm(gate * h_ac + (1.0 - gate) * h_ling)
        return h_fused, h_ac, h_ling

    def decode_frames(self, x: torch.Tensor) -> torch.Tensor:
        """Decode frame-level predictions across the temporal token sequence.

        Parameters
        ----------
        x : torch.Tensor
            Input ECoG tensor of shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Frame-level outputs of shape ``(batch, n_frames, n_outputs)``,
            where ``n_frames = (n_times - patch_size) // patch_stride + 1``.
        """
        # Dual-pathway fused frame sequence: (batch, n_frames, embed_dim)
        h_fused, _, _ = self._encode_pathways(x)
        # Frame-wise readout projection: (batch, n_frames, n_outputs)
        return self.final_layer(self.head_drop(h_fused))

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, Optional[torch.Tensor]]:
        """Decode ECoG windows with ``Neural2Speech2``.

        Parameters
        ----------
        x : torch.Tensor
            Input ECoG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return a dictionary with mean-pooled fused
            ``"features"``, ``"acoustic_features"``, ``"linguistic_features"``
            (each ``(batch, embed_dim)``), and ``"cls_token": None``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Utterance-level outputs of shape ``(batch, n_outputs)``, or the
            dual-pathway feature dictionary when ``return_features=True``.
        """
        # Dual-pathway encoding and gated fusion: 3 x (batch, n_frames, embed_dim)
        h_fused, h_ac, h_ling = self._encode_pathways(x)
        # Mean-pool fused frame sequence over time: (batch, embed_dim)
        pooled = h_fused.mean(dim=1)
        if return_features:
            # Mean-pool individual acoustic and linguistic pathways: (batch, embed_dim)
            h_ac_pool = h_ac.mean(dim=1)
            h_ling_pool = h_ling.mean(dim=1)
            out: dict[str, Optional[torch.Tensor]] = {
                "features": pooled,
                "acoustic_features": h_ac_pool,
                "linguistic_features": h_ling_pool,
                "cls_token": None,
            }
            return out
        # Utterance-level dropout and linear head: (batch, n_outputs)
        return self.final_layer(self.head_drop(pooled))
