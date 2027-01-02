# Authors: Mohammed Salah Al-Radhi <malradhi@ieee.org>
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: MIT
# Adapted from https://github.com/malradhi/Masked-iEEG-SSL
# Copyright (c) 2026 Mohammed Salah Al-Radhi and contributors
"""Masked self-supervised iEEG-to-speech Transformer from Al-Radhi et al. (2026)."""

from __future__ import annotations

from functools import partial
from typing import Annotated

import torch
from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    check_bounds,
    check_divisible,
    check_n_chans,
)
from braindecode.modules import PreNormBlock, TimmAttention, TimmMlp


class MaskediEEGSSL(EEGModuleMixin, nn.Module):
    r"""MaskediEEGSSL from Al-Radhi et al (2026) [alradhi2026]_.

    :bdg-info:`Attention/Transformer` :bdg-success:`Convolution`

    :Application: Speech Decoding
    :Modality: iEEG
    :Task: Prediction, Embedding
    :Sampling rate: 1000 Hz
    :Inputs: n_chans, n_outputs, n_times

    .. figure:: ../_static/model/maskedieegssl_arch.png
       :align: center
       :alt: MaskediEEGSSL Architecture
       :width: 640px

    .. versionadded:: 2.2

    PyTorch implementation of the participant-specific intracranial EEG
    (iEEG) speech-decoding Transformer from Al-Radhi et al. (2026)
    [alradhi2026]_, adapted from ``malradhi/Masked-iEEG-SSL`` (commit
    ``c1e41160``). The reference trains ``TransformerBackbone`` with masked
    neural reconstruction on high-gamma lag-expanded iEEG frames and
    fine-tunes ``EEGToMelModel`` to regress 23-band log-Mel acoustic frames.

    .. rubric:: Architecture Overview

    ``MaskediEEGSSL`` maps raw or frame-level iEEG windows to contextualized
    frame embeddings and a two-layer readout head. When ``frame_size > 1`` or
    ``frame_stride > 1``, a differentiable depthwise quadrature front-end
    extracts smooth per-contact envelope frames before optional multi-lag
    context stacking (matching the paper's 50 ms / 10 ms framing and
    ``2 * context_order + 1 = 9`` temporal lags). Setting ``frame_size=1``,
    ``frame_stride=1``, and ``context_order=0`` bypasses the front-end for
    direct frame-level parity with ``TransformerBackbone`` and
    ``EEGToMelModel``::

        (batch, n_chans, n_times)
          -> frame_extractor (quadrature depthwise Conv1d + envelope, or Identity)
               -> (batch, n_raw_frames, n_chans)
          -> temporal lag stacking (2 * context_order + 1 lags, step context_step)
               -> (batch, n_frames, feature_dim)
          -> input_proj + pos_embed[:, :n_frames] -> (batch, n_frames, embed_dim)
          -> blocks[0..n_layers-1]: PreNormBlock(TimmAttention, TimmMlp)
          -> norm (LayerNorm) -> (batch, n_frames, embed_dim)
          -> head_proj (Linear + head_activation) -> mean over frames
          -> final_layer (Linear) -> (batch, n_outputs)

    where ``n_raw_frames = (n_times - frame_size) // frame_stride + 1``,
    ``n_frames = n_raw_frames - 2 * context_order * context_step``, and
    ``feature_dim = (2 * context_order + 1) * n_chans``.

    .. rubric:: Macro Components

    - ``MaskediEEGSSL.frame_extractor`` **(Differentiable High-Gamma Frame Encoder)**

      - *Operations:* When ``frame_size > 1`` or ``frame_stride > 1``, applies
        :class:`_HighGammaFrameEncoder`, a depthwise two-channel quadrature
        ``Conv1d(n_chans, 2 * n_chans, frame_size, frame_stride, groups=n_chans)``
        followed by the smooth analytic amplitude
        :math:`a_{c,t} = \sqrt{r_{c,t}^2 + q_{c,t}^2 + \epsilon}`. When both
        equal ``1``, this stage is :class:`torch.nn.Identity`.
      - *Role:* Provides an end-to-end differentiable raw-iEEG front-end
        analogous to the 50 ms / 10 ms high-gamma Hilbert envelope in
        [alradhi2026]_ while keeping direct frame-level input exact.

    - ``MaskediEEGSSL.input_proj`` and ``MaskediEEGSSL.pos_embed`` **(Lag-Context Token Projection)**

      - *Operations:* Concatenates ``2 * context_order + 1`` lag frames spaced
        by ``context_step`` in lag-major contact-minor order (matching
        ``stack_temporal_features`` in the reference), projects
        ``feature_dim -> embed_dim`` with :class:`torch.nn.Linear`, and adds
        learned positional embeddings ``pos_embed`` of shape
        ``(1, n_frames, embed_dim)``.
      - *Role:* Encodes local temporal context around each frame and injects
        within-window frame order before self-attention.

    - ``MaskediEEGSSL.blocks`` and ``MaskediEEGSSL.norm`` **(Pre-Norm Transformer Backbone)**

      - *Operations:* ``n_layers`` shared
        :class:`~braindecode.modules.PreNormBlock` stages combining
        :class:`~braindecode.modules.TimmAttention` and
        :class:`~braindecode.modules.TimmMlp`, followed by a final
        :class:`torch.nn.LayerNorm`.
      - *Role:* Models long-range articulatory and auditory temporal context
        across all frames in the window. With ``frame_size=1``,
        ``frame_stride=1``, and ``context_order=0``, ``blocks`` and ``norm``
        match the reference ``TransformerBackbone`` numerically.

    - ``MaskediEEGSSL.head_proj`` and ``MaskediEEGSSL.final_layer`` **(Mel / Downstream Readout)**

      - *Operations:* ``head_proj`` applies
        ``Linear(embed_dim, head_hidden_dim)`` and ``head_activation``
        (``ReLU`` by default, matching ``mel_head[0:2]`` in
        ``EEGToMelModel``), followed by temporal mean pooling and
        ``final_layer = Linear(head_hidden_dim, n_outputs)``.
        :meth:`decode_frames` omits mean pooling to return frame-wise
        ``(batch, n_frames, n_outputs)`` predictions.
      - *Role:* Produces window-level predictions for Braindecode estimators
        or dense frame-wise log-Mel predictions via :meth:`decode_frames`.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Two-stage temporal modeling — strided framing
      (``frame_size``, ``frame_stride``) and symmetric lag stacking
      (``context_order``, ``context_step``) capture local +/-200 ms dynamics,
      and global pre-norm self-attention with learned frame positions models
      dependencies across the full window.
    - **Spatial:** Participant-specific full linear mixing across all
      implanted contacts (and their lag-expanded features) inside
      ``input_proj``; contact identity is fixed to ``n_chans``.
    - **Spectral:** Depthwise quadrature FIR filters in ``frame_extractor``
      learn band-selective envelope features directly from raw iEEG, or accept
      pre-extracted 70--170 Hz high-gamma envelopes when ``frame_size=1`` and
      ``frame_stride=1``.

    .. rubric:: Additional Mechanisms

    - **Direct frame-level mode and parity:** Setting ``frame_size=1``,
      ``frame_stride=1``, and ``context_order=0`` runs directly on
      pre-extracted frame tensors ``(batch, input_dim, n_frames)``;
      ``forward(x, return_features=True)["features"]`` matches
      ``TransformerBackbone`` and :meth:`decode_frames` matches
      ``EEGToMelModel``.
    - **Pretraining objective not bundled:** Masked-reconstruction pretraining
      (``SSLPretrainModel``, ``mask_token``, and masking schedules) is kept
      outside this class so every parameter receives gradients during
      supervised fine-tuning and evaluation.

    Parameters
    ----------
    embed_dim : int, default=128
        Transformer token width (``d_model=128`` in [alradhi2026]_). Must be
        divisible by ``n_heads``.
    n_heads : int, default=4
        Number of self-attention heads in each Transformer block
        (``nhead=4`` in [alradhi2026]_).
    n_layers : int, default=4
        Number of pre-norm Transformer encoder blocks (``num_layers=4`` in
        [alradhi2026]_).
    ff_dim : int, default=512
        Hidden width of the feed-forward MLP in each Transformer block
        (``ff_dim=512`` in [alradhi2026]_).
    head_hidden_dim : int, default=64
        Hidden width of the two-layer readout head (``mel_hidden_dim=64`` in
        [alradhi2026]_).
    frame_size : int, default=50
        Frame kernel length in samples (50 ms at 1000 Hz, matching
        ``win_length_sec=0.05`` in [alradhi2026]_). Set ``frame_size=1`` and
        ``frame_stride=1`` for pre-extracted frame features.
    frame_stride : int, default=10
        Frame hop length in samples (10 ms at 1000 Hz, matching
        ``frame_shift_sec=0.01`` in [alradhi2026]_).
    context_order : int, default=4
        Half-number of temporal lag contexts concatenated per frame
        (``model_order=4`` in [alradhi2026]_, yielding ``2 * 4 + 1 = 9``
        lags). Set ``0`` to disable lag stacking.
    context_step : int, default=5
        Frame spacing between consecutive lag contexts (``step_size=5`` in
        [alradhi2026]_).
    drop_prob : float, default=0.1
        Dropout probability in attention and feed-forward sub-layers
        (``dropout=0.1`` in [alradhi2026]_).
    qkv_bias : bool, default=True
        Include bias in the QKV projections of
        :class:`~braindecode.modules.TimmAttention`.
    norm_eps : float, default=1e-5
        Numerical epsilon for :class:`torch.nn.LayerNorm`.
    envelope_eps : float, default=1e-6
        Positive smoothing floor inside the quadrature envelope square root.
    init_std : float, default=0.02
        Normal initialization standard deviation for ``pos_embed``.
    activation : type[nn.Module], default=nn.GELU
        Activation class used inside the Transformer feed-forward blocks.
    head_activation : type[nn.Module], default=nn.ReLU
        Activation class used inside ``head_proj`` (``nn.ReLU`` in
        ``EEGToMelModel.mel_head``).

    References
    ----------
    .. [alradhi2026] Al-Radhi, M. S., Cengizli, S., Memon, S., & Verwoert, M.
       (2026). Masked Self-Supervised Representation Learning for
       Label-Efficient Speech Decoding from Intracranial EEG.
       https://github.com/malradhi/Masked-iEEG-SSL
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
        embed_dim: PositiveInt = 128,
        n_heads: PositiveInt = 4,
        n_layers: PositiveInt = 4,
        ff_dim: PositiveInt = 512,
        head_hidden_dim: PositiveInt = 64,
        frame_size: PositiveInt = 50,
        frame_stride: PositiveInt = 10,
        context_order: NonNegativeInt = 4,
        context_step: PositiveInt = 5,
        drop_prob: Probability = 0.1,
        qkv_bias: bool = True,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        envelope_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        init_std: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.02,
        activation: type[nn.Module] = nn.GELU,
        head_activation: type[nn.Module] = nn.ReLU,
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
        if not isinstance(head_activation, type) or not issubclass(
            head_activation, nn.Module
        ):
            raise ValueError(
                f"head_activation must be an nn.Module subclass, got "
                f"{head_activation!r}."
            )
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        check_bounds(frame_size=frame_size, n_times=self.n_times)

        self.embed_dim = int(embed_dim)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.ff_dim = int(ff_dim)
        self.head_hidden_dim = int(head_hidden_dim)
        self.frame_size = int(frame_size)
        self.frame_stride = int(frame_stride)
        self.context_order = int(context_order)
        self.context_step = int(context_step)
        self.drop_prob = float(drop_prob)
        self.qkv_bias = bool(qkv_bias)
        self.norm_eps = float(norm_eps)
        self.envelope_eps = float(envelope_eps)
        self.init_std = float(init_std)
        self.activation = activation
        self.head_activation = head_activation

        # Closed-form raw frame count and lag-trimmed window frame count
        n_raw_frames = (self.n_times - self.frame_size) // self.frame_stride + 1
        context_guard = self.context_order * self.context_step
        self.n_frames = n_raw_frames - 2 * context_guard
        if self.n_frames < 1:
            raise ValueError(
                f"n_times={self.n_times} yields {n_raw_frames} raw frames with "
                f"frame_size={self.frame_size} and frame_stride={self.frame_stride}, "
                f"which is too short for context_order={self.context_order} and "
                f"context_step={self.context_step} (needs at least "
                f"{2 * context_guard + 1} raw frames)."
            )
        self.n_lags = 2 * self.context_order + 1
        self.feature_dim = self.n_chans * self.n_lags

        if self.frame_size > 1 or self.frame_stride > 1:
            self.frame_extractor: nn.Module = _HighGammaFrameEncoder(
                n_chans=self.n_chans,
                frame_size=self.frame_size,
                frame_stride=self.frame_stride,
                envelope_eps=self.envelope_eps,
            )
        else:
            self.frame_extractor = nn.Identity()

        self.input_proj = nn.Linear(self.feature_dim, self.embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_frames, self.embed_dim))

        norm_layer = partial(nn.LayerNorm, eps=self.norm_eps)
        self.blocks = nn.ModuleList(
            [
                PreNormBlock(
                    dim=self.embed_dim,
                    attn=TimmAttention(
                        dim=self.embed_dim,
                        num_heads=self.n_heads,
                        qkv_bias=self.qkv_bias,
                        attn_drop=self.drop_prob,
                        proj_drop=self.drop_prob,
                    ),
                    mlp=TimmMlp(
                        in_features=self.embed_dim,
                        hidden_features=self.ff_dim,
                        act_layer=self.activation,
                        drop=self.drop_prob,
                    ),
                    norm_layer=norm_layer,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.norm = nn.LayerNorm(self.embed_dim, eps=self.norm_eps)
        self.head_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.head_hidden_dim),
            self.head_activation(),
        )
        self.final_layer = nn.Linear(self.head_hidden_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset submodule parameters and draw ``pos_embed`` from ``N(0, init_std^2)``."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        nn.init.normal_(self.pos_embed, mean=0.0, std=self.init_std)

    def _encode_frames(self, x: torch.Tensor) -> torch.Tensor:
        """Extract frame tokens and apply the pre-norm Transformer backbone."""
        if x.ndim != 3:
            raise ValueError(
                f"MaskediEEGSSL expects 3-D input (batch, n_chans, n_times), "
                f"got {x.ndim}-D."
            )
        check_n_chans(x, self.n_chans, "MaskediEEGSSL")
        # Per-contact frame amplitudes (or direct frames): (batch, n_raw_frames, n_chans)
        frames = self.frame_extractor(x).transpose(1, 2)
        if self.context_order > 0:
            # Stack 2 * context_order + 1 lags spaced by context_step: (batch, n_frames, F)
            n_frames = frames.size(1) - 2 * self.context_order * self.context_step
            lagged: list[torch.Tensor] = []
            for lag_idx in range(self.n_lags):
                start = lag_idx * self.context_step
                lagged.append(frames[:, start : start + n_frames, :])
            tokens = torch.cat(lagged, dim=-1)
        else:
            tokens = frames

        # Project frame features and add learned frame positions: (batch, n_frames, embed_dim)
        z = self.input_proj(tokens) + self.pos_embed[:, : tokens.size(1), :]
        # Contextualize across frames with pre-norm Transformer blocks: (batch, n_frames, embed_dim)
        for block in self.blocks:
            z = block(z)
        # Final backbone normalization: (batch, n_frames, embed_dim)
        return self.norm(z)

    def decode_frames(self, x: torch.Tensor) -> torch.Tensor:
        """Predict frame-wise outputs matching ``EEGToMelModel`` in [alradhi2026]_.

        Parameters
        ----------
        x : torch.Tensor
            Input iEEG tensor of shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Frame-level predictions of shape ``(batch, n_frames, n_outputs)``.
        """
        # Contextualized frame representations: (batch, n_frames, embed_dim)
        encoded = self._encode_frames(x)
        # Two-layer readout MLP applied per frame: (batch, n_frames, n_outputs)
        return self.final_layer(self.head_proj(encoded))

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Decode iEEG windows into window-level outputs or frame features.

        Parameters
        ----------
        x : torch.Tensor
            Input iEEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": encoded, "embedding": pooled,
            "cls_token": None}`` where ``encoded`` has shape
            ``(batch, n_frames, embed_dim)`` and ``pooled`` has shape
            ``(batch, embed_dim)``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Window-level predictions ``(batch, n_outputs)``, or the feature
            dictionary when ``return_features=True``.
        """
        # Contextualized frame representations: (batch, n_frames, embed_dim)
        encoded = self._encode_frames(x)
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": encoded,
                "embedding": encoded.mean(dim=1),
                "cls_token": None,
            }
            return out
        # Per-frame hidden readout and temporal mean pooling: (batch, head_hidden_dim)
        pooled = self.head_proj(encoded).mean(dim=1)
        # Final linear output layer: (batch, n_outputs)
        return self.final_layer(pooled)


class _HighGammaFrameEncoder(nn.Module):
    """Differentiable quadrature high-gamma envelope frame extractor.

    Steps: depthwise two-channel quadrature ``Conv1d`` with kernel
    ``frame_size`` and stride ``frame_stride`` -> reshape to
    ``(batch, n_chans, 2, n_frames)`` -> smooth analytic amplitude
    ``sqrt(real^2 + imag^2 + envelope_eps)``.
    Input shape: ``(batch, n_chans, n_times)``.
    Output shape: ``(batch, n_chans, n_frames)``.
    """

    def __init__(
        self,
        n_chans: int,
        frame_size: int,
        frame_stride: int,
        envelope_eps: float,
    ) -> None:
        super().__init__()
        self.n_chans = n_chans
        self.envelope_eps = envelope_eps
        self.quadrature_conv = nn.Conv1d(
            n_chans,
            2 * n_chans,
            kernel_size=frame_size,
            stride=frame_stride,
            groups=n_chans,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # In-phase and quadrature band-selective responses: (batch, 2 * n_chans, n_frames)
        iq = self.quadrature_conv(x)
        # Group channel quadrature pairs: (batch, n_chans, 2, n_frames)
        iq = iq.reshape(x.size(0), self.n_chans, 2, iq.size(2))
        # Smooth analytic envelope amplitude: (batch, n_chans, n_frames)
        return torch.sqrt(iq.square().sum(dim=2) + self.envelope_eps)
