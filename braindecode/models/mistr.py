# Authors: Mohammed Salah Al-Radhi <malradhi@tmit.bme.hu>
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: MIT
"""MiSTR multi-scale wavelet and temporal-attention network for iEEG speech decoding."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from pydantic import PositiveInt
from torch import nn

from braindecode.functional import daubechies_filters, wavelet_decomposition
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    check_bounds,
    check_divisible,
    check_n_chans,
)
from braindecode.modules import (
    FeedForwardBlock,
    LearnedPositionalEncoding,
    PostNormTransformerBlock,
    TimmAttention,
)


class MiSTR(EEGModuleMixin, nn.Module):
    r"""MiSTR from Al-Radhi et al (2025) [alradhi2025mistr]_.

    :bdg-primary:`Filterbank` :bdg-info:`Attention/Transformer`

    :Application: Speech Decoding
    :Modality: iEEG
    :Task: Prediction
    :Sampling rate: 1024 Hz
    :Inputs: n_chans, n_outputs, n_times

    .. figure:: ../_static/model/mistr_arch.png
       :align: center
       :alt: MiSTR Architecture
       :width: 640px

    .. versionadded:: 2.2

    PyTorch implementation of **MiSTR** (*Multi-Modal iEEG-to-Speech Synthesis
    with Transformer-Based Prosody Prediction and Neural Phase Reconstruction*)
    from Al-Radhi et al. (*Interspeech*, 2025) [alradhi2025mistr]_, adapted from
    the MIT-licensed reference implementation (``malradhi/MiSTR``). The class
    combines MiSTR's differentiable sliding-window Daubechies wavelet detail
    energy encoder, ``NeuralCompressor`` bottleneck encoder, and
    ``TemporalAttentionNetwork`` post-norm Transformer mapper into one
    end-to-end decoding module for intracranial EEG regression (e.g., Mel
    spectrogram bins) or classification. The offline audio-prosody extractor,
    autoencoder reconstruction decoder, and IHPR vocoder are outside this class.

    .. rubric:: Architecture Overview

    ``MiSTR`` slices an input recording ``(batch, n_chans, n_times)`` into
    overlapping temporal frames, extracts per-channel multi-level Daubechies
    wavelet detail energies for every frame, compresses each frame through a
    two-layer MLP bottleneck, contextualizes the frame sequence with a
    post-norm Transformer encoder using learned positional embeddings, and
    pools across frames before a linear output projection::

        x: (B, C, T)
          -> wavelet_encoder: unfold (W=patch_size, S=patch_stride) + L-level db<N> DWT
               -> detail sub-band energies -> (B, N_frames, C * L)
          -> compressor: Linear(C * L, H_comp) -> activation -> Linear(H_comp, d_lat)
               -> (B, N_frames, d_lat)
          -> input_proj + pos_encoding -> (B, N_frames, D)
          -> transformer_blocks[0..n_layers-1]: PostNorm self-attention + FFN
               -> frame features (B, N_frames, D)
          -> mean over N_frames -> pooled embedding (B, D)
          -> final_layer -> (B, n_outputs)

    where ``B`` is the batch size, ``C = n_chans``, ``T = n_times``,
    ``N_frames = (T - patch_size) // patch_stride + 1``,
    ``L = n_wavelet_levels``, ``H_comp = compressor_hidden_dim``,
    ``d_lat = latent_dim``, and ``D = embed_dim``.

    .. rubric:: Macro Components

    - ``MiSTR.wavelet_encoder`` **(Multi-Scale Wavelet Frame Encoder)**

      - *Operations:* Unfolds overlapping temporal windows of length
        ``patch_size`` with step ``patch_stride``, applies an
        ``n_wavelet_levels``-level periodic Daubechies-``db<N>`` discrete
        wavelet transform via
        :func:`~braindecode.functional.wavelet_decomposition`, drops the
        approximation coefficients :math:`cA_L`, and computes the squared
        :math:`\ell_2` energy :math:`E_{c,l} = \sum_k |cD_{c,l}[k]|^2` of each
        detail level ``l = L, ..., 1`` per channel ``c``, flattening to
        ``(B, N_frames, n_chans * n_wavelet_levels)``.
      - *Role:* Differentiable replacement for the reference
        ``extract_wavelet_coefficients`` (``db4``, ``level=5``) front-end that
        runs end-to-end on raw ``(batch, n_chans, n_times)`` tensors without
        external wavelet libraries.

    - ``MiSTR.compressor`` **(Neural Compressor Encoder)**

      - *Operations:* Two-layer MLP
        ``Linear(n_chans * n_wavelet_levels, compressor_hidden_dim)`` ->
        ``activation`` -> ``Linear(compressor_hidden_dim, latent_dim)``.
      - *Role:* Mirrors ``NeuralCompressor.encoder`` from the reference
        implementation to project multi-channel wavelet energies into a compact
        latent representation per time frame.

    - ``MiSTR.input_proj`` and ``MiSTR.pos_encoding`` **(Transformer Front-End)**

      - *Operations:* :class:`torch.nn.Linear` from ``latent_dim`` to
        ``embed_dim`` followed by
        :class:`~braindecode.modules.LearnedPositionalEncoding` of capacity
        ``max_seq_len`` (adding ``encoding[:, :N_frames, :]``).
      - *Role:* Maps compressed neural latents into the Transformer model
        dimension and injects frame order across up to ``max_seq_len`` windows.

    - ``MiSTR.transformer_blocks`` **(Post-Norm Temporal Transformer Stack)**

      - *Operations:* ``n_layers`` instances of
        :class:`~braindecode.modules.PostNormTransformerBlock` combining
        :class:`~braindecode.modules.TimmAttention` (multi-head self-attention
        with fused QKV bias) and :class:`~braindecode.modules.FeedForwardBlock`
        (inner width ``ffn_dim``, ``activation``).
      - *Role:* Models long-range temporal dependencies across consecutive
        neural frames; matches ``TemporalAttentionNetwork``'s post-norm
        ``nn.TransformerEncoderLayer`` stack to float64 machine precision when
        weights are aligned.

    - ``MiSTR.final_layer`` **(Output Linear Head)**

      - *Operations:* Mean pooling over ``N_frames`` followed by
        :class:`torch.nn.Linear` from ``embed_dim`` to ``n_outputs``.
      - *Role:* Maps pooled frame representations to ``n_outputs`` regression
        targets (e.g., Mel spectrogram bins) or class logits. Because mean
        pooling commutes with the affine head, pooling before ``final_layer``
        matches averaging frame-wise projections (as in
        ``train_temporal_attention``) while exposing a standard ``reset_head``
        interface.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Two-level hierarchy — overlapping sliding frames
      (``patch_size``, ``patch_stride``, corresponding to 50 ms windows with
      10 ms shift in [alradhi2025mistr]_) followed by full-sequence
      self-attention with learned positional embeddings over ``N_frames``.
    - **Spatial:** All ``n_chans`` electrodes are concatenated per frame after
      per-channel wavelet decomposition and fused jointly by ``compressor``;
      no explicit electrode coordinates or spatial attention are used.
    - **Spectral:** Fixed orthogonal Daubechies-``db<N>`` discrete wavelet
      filterbank computed analytically via
      :func:`~braindecode.functional.daubechies_filters` separates each frame
      into ``n_wavelet_levels`` octave detail bands.

    .. rubric:: Additional Mechanisms

    - **Frame-level feature extraction:** Calling
      ``model(x, return_features=True)`` returns
      ``{"features": (B, N_frames, embed_dim), "embedding": (B, embed_dim), "cls_token": None}``.
      Applying ``model.final_layer(out["features"])`` yields frame-wise
      predictions of shape ``(B, N_frames, n_outputs)``.
    - **Equivalence to reference:** With ``wavelet_encoder`` outputs fed as
      frame features, ``compressor`` + ``input_proj`` + ``pos_encoding`` +
      ``transformer_blocks`` + ``final_layer`` matches the upstream
      ``NeuralCompressor.encoder`` + ``TemporalAttentionNetwork`` forward and
      gradient pass in float64 to machine precision (``<= 1e-12``).
    - **Scope limits:** Does not compute auxiliary audio-side prosody features,
      does not normalize inputs internally, and does not accept ``ch_mask``.

    Parameters
    ----------
    patch_size : int, default=50
        Sliding-window frame length in samples (``window_length=0.05`` s in
        [alradhi2025mistr]_, 50 samples at 1000 Hz). Must be at least
        ``2 * wavelet_vanishing_moments`` and ``<= n_times``.
    patch_stride : int, default=10
        Step between consecutive sliding frames in samples
        (``frame_shift=0.01`` s in [alradhi2025mistr]_).
    n_wavelet_levels : int, default=5
        Number of discrete wavelet decomposition detail levels per channel
        (``level=5`` in ``extract_wavelet_coefficients``).
    wavelet_vanishing_moments : int, default=4
        Order ``N`` of the Daubechies ``dbN`` wavelet filterbank
        (``wavelet="db4"`` in ``extract_wavelet_coefficients``).
    compressor_hidden_dim : int, default=128
        Hidden width of ``compressor`` (``128`` in ``NeuralCompressor``).
    latent_dim : int, default=32
        Output latent width of ``compressor`` (``latent_dim=32`` in the
        reference).
    embed_dim : int, default=32
        Transformer model dimension after ``input_proj``
        (``dim_feedforward=input_dim`` in ``TemporalAttentionNetwork``). Must
        be divisible by ``n_heads``.
    n_heads : int, default=4
        Number of attention heads in each Transformer block (``num_heads=4``
        in ``TemporalAttentionNetwork``).
    n_layers : int, default=2
        Number of post-norm Transformer blocks (``num_layers=2`` in
        ``TemporalAttentionNetwork``).
    ffn_dim : int or None, default=None
        Feed-forward hidden width inside each Transformer block. When ``None``,
        defaults to ``embed_dim`` (matching ``dim_feedforward`` in
        ``TemporalAttentionNetwork``).
    max_seq_len : int, default=500
        Maximum supported number of temporal frames for ``pos_encoding``
        (``500`` in ``TemporalAttentionNetwork``).
    drop_prob : float, default=0.1
        Dropout probability in Transformer attention weights, FFN hidden
        activations, and post-norm residual branches (``dropout=0.1`` in
        ``TemporalAttentionNetwork``).
    activation : type[nn.Module], default=nn.ReLU
        Activation class used in ``compressor`` and Transformer FFNs
        (``nn.ReLU`` in the reference).

    References
    ----------
    .. [alradhi2025mistr] Al-Radhi, M. S., Németh, G., & Gerazov, B. (2025).
       MiSTR: Multi-Modal iEEG-to-Speech Synthesis with Transformer-Based
       Prosody Prediction and Neural Phase Reconstruction. In Proceedings of
       Interspeech 2025, Rotterdam, The Netherlands.
       https://doi.org/10.21437/interspeech.2025-1334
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
        patch_size: PositiveInt = 50,
        patch_stride: PositiveInt = 10,
        n_wavelet_levels: PositiveInt = 5,
        wavelet_vanishing_moments: PositiveInt = 4,
        compressor_hidden_dim: PositiveInt = 128,
        latent_dim: PositiveInt = 32,
        embed_dim: PositiveInt = 32,
        n_heads: PositiveInt = 4,
        n_layers: PositiveInt = 2,
        ffn_dim: PositiveInt | None = None,
        max_seq_len: PositiveInt = 500,
        drop_prob: Probability = 0.1,
        activation: type[nn.Module] = nn.ReLU,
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
        filter_len = 2 * int(wavelet_vanishing_moments)
        if int(patch_size) < filter_len:
            raise ValueError(
                f"patch_size ({patch_size}) must be at least 2 * "
                f"wavelet_vanishing_moments ({filter_len})."
            )
        check_bounds(patch_size=patch_size, n_times=self.n_times)
        self.n_frames = (self.n_times - int(patch_size)) // int(patch_stride) + 1
        if self.n_frames > int(max_seq_len):
            raise ValueError(
                f"n_times={self.n_times} yields {self.n_frames} frames with "
                f"patch_size={patch_size} and patch_stride={patch_stride}, "
                f"exceeding max_seq_len={max_seq_len}."
            )

        self.patch_size = int(patch_size)
        self.patch_stride = int(patch_stride)
        self.n_wavelet_levels = int(n_wavelet_levels)
        self.wavelet_vanishing_moments = int(wavelet_vanishing_moments)
        self.compressor_hidden_dim = int(compressor_hidden_dim)
        self.latent_dim = int(latent_dim)
        self.embed_dim = int(embed_dim)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.ffn_dim = self.embed_dim if ffn_dim is None else int(ffn_dim)
        self.max_seq_len = int(max_seq_len)
        self.drop_prob = float(drop_prob)
        self.activation = activation

        self.frame_feature_dim = self.n_chans * self.n_wavelet_levels
        self.wavelet_encoder = _WaveletFrameEncoder(
            patch_size=self.patch_size,
            patch_stride=self.patch_stride,
            n_wavelet_levels=self.n_wavelet_levels,
            wavelet_vanishing_moments=self.wavelet_vanishing_moments,
        )
        self.compressor = nn.Sequential(
            nn.Linear(self.frame_feature_dim, self.compressor_hidden_dim),
            self.activation(),
            nn.Linear(self.compressor_hidden_dim, self.latent_dim),
        )
        self.input_proj = nn.Linear(self.latent_dim, self.embed_dim)
        self.pos_encoding = LearnedPositionalEncoding(
            length=self.max_seq_len,
            dim=self.embed_dim,
            drop_prob=0.0,
        )
        self.transformer_blocks = nn.ModuleList(
            [
                PostNormTransformerBlock(
                    dim=self.embed_dim,
                    attn=TimmAttention(
                        dim=self.embed_dim,
                        num_heads=self.n_heads,
                        qkv_bias=True,
                        attn_drop=self.drop_prob,
                        proj_drop=0.0,
                    ),
                    ffn=FeedForwardBlock(
                        emb_size=self.embed_dim,
                        expansion=1,
                        drop_p=self.drop_prob,
                        activation=self.activation,
                        hidden_features=self.ffn_dim,
                    ),
                    drop_prob=self.drop_prob,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.final_layer = nn.Linear(self.embed_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset all learnable submodule parameters."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, Optional[torch.Tensor]]:
        """Decode iEEG windows with ``MiSTR``.

        Parameters
        ----------
        x : torch.Tensor
            Input signal tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return a dictionary with frame-level Transformer
            features ``"features"`` of shape ``(batch, n_frames, embed_dim)``,
            mean-pooled ``"embedding"`` of shape ``(batch, embed_dim)``, and
            ``"cls_token": None``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Output tensor of shape ``(batch, n_outputs)``, or the feature
            dictionary when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError("MiSTR expects 3-D input (batch, n_chans, n_times).")
        check_n_chans(x, self.n_chans, "MiSTR")
        # Extract sliding-window db<N> wavelet detail energies:
        # (batch, n_frames, n_chans * n_wavelet_levels)
        frame_energies = self.wavelet_encoder(x)
        n_frames = frame_energies.size(1)
        if n_frames > self.max_seq_len:
            raise ValueError(
                f"Input produced {n_frames} frames, exceeding "
                f"max_seq_len={self.max_seq_len}."
            )
        # Compress per-frame wavelet energies via NeuralCompressor encoder:
        # (batch, n_frames, latent_dim)
        latents = self.compressor(frame_energies)
        # Project latents to embed_dim and add learned frame positions:
        # (batch, n_frames, embed_dim)
        tokens = self.pos_encoding(self.input_proj(latents))
        # Contextualize frame sequence with post-norm Transformer blocks:
        # (batch, n_frames, embed_dim)
        for block in self.transformer_blocks:
            tokens = block(tokens)
        # Mean-pool contextualized frame representations: (batch, embed_dim)
        pooled = tokens.mean(dim=1)
        if return_features:
            out: dict[str, Optional[torch.Tensor]] = {
                "features": tokens,
                "embedding": pooled,
                "cls_token": None,
            }
            return out
        # Linear prediction head: (batch, n_outputs)
        return self.final_layer(pooled)


class _WaveletFrameEncoder(nn.Module):
    """Sliding-window multi-scale Daubechies wavelet detail-energy encoder.

    Steps: precompute the exact ``n_wavelet_levels``-level periodic
    Daubechies-``db<N>`` detail analysis matrix of shape
    ``(detail_len, 1, patch_size)`` via
    :func:`~braindecode.functional.wavelet_decomposition` (excluding ``cA_L``)
    -> apply a single strided ``conv1d`` (``stride=patch_stride``) across every
    channel -> split ``[cD_L, ..., cD_1]`` using precomputed closed-form
    section lengths and sum squared detail coefficients per level -> flatten
    channel and wavelet-level axes.
    Input shape: ``(batch, n_chans, n_times)``.
    Output shape: ``(batch, n_frames, n_chans * n_wavelet_levels)``.
    """

    def __init__(
        self,
        patch_size: int,
        patch_stride: int,
        n_wavelet_levels: int,
        wavelet_vanishing_moments: int,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.n_wavelet_levels = n_wavelet_levels
        filters = daubechies_filters(wavelet_vanishing_moments)
        # Closed-form section lengths for [cA_L, cD_L, cD_{L-1}, ..., cD_1]
        # matching braindecode.functional.wavelet_decomposition.
        filter_len = 2 * wavelet_vanishing_moments
        pad = (2 * filter_len - 3) // 2
        lengths: list[int] = []
        cur = patch_size
        for _ in range(n_wavelet_levels):
            padded = cur + pad + (pad + cur % 2)
            cur = (padded - filter_len) // 2 + 1
            lengths.append(cur)
        approx_len = lengths[-1]
        self._detail_split_sizes: list[int] = list(reversed(lengths))
        self._detail_len = sum(self._detail_split_sizes)
        # Analytical detail-subband basis: (detail_len, 1, patch_size)
        basis = wavelet_decomposition(torch.eye(patch_size), filters, n_wavelet_levels)
        detail_kernel = basis[:, approx_len:].transpose(0, 1).unsqueeze(1).contiguous()
        self.register_buffer("_detail_kernel", detail_kernel, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_chans, n_times = x.shape
        # Apply strided multi-level detail DWT basis to all channels:
        # (batch * n_chans, detail_len, n_frames)
        flat = x.reshape(batch_size * n_chans, 1, n_times)
        detail_coeffs = F.conv1d(
            flat, self._detail_kernel.to(dtype=x.dtype), stride=self.patch_stride
        )
        n_frames = detail_coeffs.size(-1)
        # Restore channel axis: (batch, n_chans, detail_len, n_frames)
        detail_coeffs = detail_coeffs.reshape(
            batch_size, n_chans, self._detail_len, n_frames
        )
        # Split [cD_L, ..., cD_1] and sum squared detail coefficients per level
        parts = torch.split(detail_coeffs, self._detail_split_sizes, dim=2)
        energies = [detail.square().sum(dim=2) for detail in parts]
        # Stack levels, move frames to dim 1, and flatten (n_chans, n_wavelet_levels):
        # (batch, n_frames, n_chans * n_wavelet_levels)
        return (
            torch.stack(energies, dim=2)
            .permute(0, 3, 1, 2)
            .reshape(batch_size, n_frames, n_chans * self.n_wavelet_levels)
        )
