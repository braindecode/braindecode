# Authors: Sheng Yan and the DARNet authors (original architecture)
#          TorchEEG contributors (reference PyTorch implementation)
#          Braindecode developers
#
# License: MIT

from __future__ import annotations

from typing import Annotated

import torch
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import (
    check_n_chans,
    scaled_dot_product_attention,
    sinusoidal_positional_encoding,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    check_divisible,
)


class DARNet(EEGModuleMixin, nn.Module, license="mit"):
    r"""Dual Attention Refinement Network (DARNet) from Yan et al. (2024) [darnet]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    :Application: Auditory Attention
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 64 Hz
    :Inputs: n_chans, n_outputs

    .. figure:: ../_static/model/darnet_arch.png
       :align: center
       :alt: DARNet architecture
       :width: 100%

       DARNet architecture: (a) spatiotemporal token construction with
       temporal and cross-channel spatial 2D convolutions plus sinusoidal
       positional encoding; (b) cascaded dual attention-refinement stages
       combining multi-head self-attention and strided 1D conv-pool temporal
       refinement; (c) multi-stage global average pooling fusion and linear
       classification. Original Braindecode diagram (BSD-3-Clause).

    .. versionadded:: 2.2

    A compact convolutional-attention classifier introduced for EEG auditory
    attention detection (DTU and KUL datasets, typically sampled at 64 Hz over
    0.1--2 s decision windows) [darnet]_. Adapted from the MIT-licensed
    TorchEEG implementation [torcheeg_darnet]_ (commit ``4fbe88b``) and
    cross-checked against the authors' reference code (``fchest/DARNet``,
    commit ``6254e7e``).

    .. rubric:: Architecture Overview

    Given an input window :math:`x \in \mathbb{R}^{B \times C \times T}` with
    batch size ``B``, ``C = n_chans`` electrodes, and ``T`` time samples,
    DARNet constructs ``T`` spatiotemporal tokens of width ``D = embed_dim``
    (via an expanded intermediate width ``M * D`` with
    ``M = token_expansion``), refines and coarsens the sequence through
    ``S = n_stages`` cascaded attention-refinement stages of lengths
    :math:`L_m = \lfloor (L_{m-1} - 1) / s_p \rfloor + 1` (:math:`L_0 = T`,
    pool stride :math:`s_p`), extracts a ``d_s = stage_out_dim`` summary from
    each stage, and classifies their concatenation:

    .. code-block:: text

       x (B, C, T) -> unsqueeze (B, 1, C, T)
       -> temporal Conv2d (1, k_t) + BN + act -> (B, M * D, C, T)
       -> spatial Conv2d (C, 1) + BN + act -> (B, T, D) + sinusoidal PE (T, D)
       -> S x [MHA (scale D^-1/2) + LayerNorm -> Conv1d + BN + ELU + MaxPool1d]
              with per-stage GAP (B, D) -> Linear -> summary s_m (B, d_s)
       -> concat [s_1, ..., s_S] (B, S * d_s) -> final_layer -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``DARNet.token_embedding`` **Spatiotemporal token constructor**

      *Operations.* Expands ``x`` to ``(B, 1, C, T)``, applies a same-padded
      temporal :class:`~torch.nn.Conv2d` of kernel ``(1, temporal_kernel_size)``
      to ``M * D`` feature maps (followed by :class:`~torch.nn.BatchNorm2d` and
      ``activation``), collapses the ``C`` electrodes via a valid-padded
      spatial :class:`~torch.nn.Conv2d` of kernel ``(C, 1)`` to ``D`` channels
      (followed by :class:`~torch.nn.BatchNorm2d` and ``activation``), reshapes
      to ``(B, T, D)``, and adds Vaswani sinusoidal positional encodings
      (:func:`~braindecode.functional.sinusoidal_positional_encoding`).

      *Role.* Couples local temporal filtering with a full-montage spatial
      projection so every time sample becomes one position-aware token.

    - ``DARNet.stages`` **Cascaded dual attention-refinement stages**

      *Operations.* An :class:`~torch.nn.ModuleList` of ``n_stages`` stages.
      Stage :math:`m` computes bias-free multi-head self-attention with
      full-embedding scaling and post-attention layer normalization (no
      residual connection and no output linear projection):

      .. math::

         \tilde{X}_m = \mathrm{LayerNorm}\!\left(
             \mathrm{Concat}_{h=1}^{H}\!\left(
                 \mathrm{softmax}\!\left(\frac{Q_h K_h^\top}{\sqrt{D}}\right) V_h
             \right)
         \right),

      then refines along time with ``Conv1d(D, D, k_r, padding=k_r // 2)``,
      :class:`~torch.nn.BatchNorm1d`, ``refine_activation`` (default
      :class:`~torch.nn.ELU`), and
      ``MaxPool1d(k_p, stride=s_p, padding=k_p // 2)`` to produce
      :math:`X_m \in \mathbb{R}^{B \times L_m \times D}`, together with a
      global-average-pooled stage summary
      :math:`s_m = W_m \bigl(\frac{1}{L_m}\sum_{t=1}^{L_m} X_{m,t}\bigr) \in \mathbb{R}^{B \times d_s}`.

      *Role.* Captures global temporal dependencies at multiple temporal
      resolutions while progressively compressing redundant token positions.

    - ``DARNet.final_layer`` **Multi-stage fusion classifier**

      *Operations.* Concatenates all stage summaries
      :math:`[s_1, \dots, s_S] \in \mathbb{R}^{B \times (S \cdot d_s)}` and
      applies :class:`~torch.nn.Linear` to ``n_outputs``.

      *Role.* Combines fine- and coarse-scale temporal summaries for the final
      decision.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Handled jointly by the initial ``(1, temporal_kernel_size)``
      convolution, additive sinusoidal positional encoding (base
      ``pos_freq_base``), global self-attention in each stage, and strided
      conv-max-pool temporal refinement across stages.
    - **Spatial.** A learned ``(n_chans, 1)`` 2D spatial convolution mixes all
      electrodes in fixed channel order after temporal expansion; no 3D sensor
      coordinates are consumed natively.
    - **Spectral.** No explicit Fourier or filterbank transform is performed;
      frequency selectivity is learned implicitly in the time-domain
      convolutional filters.

    .. rubric:: Additional Mechanisms

    - **Attention scaling and projection.** Matching [darnet]_ and
      [torcheeg_darnet]_, attention logits are scaled by
      :math:`D^{-1/2}` (``embed_dim ** -0.5``) rather than per-head
      :math:`(D / H)^{-1/2}`, Q/K/V projections are bias-free, and
      :class:`~torch.nn.LayerNorm` is applied directly to the concatenated
      heads without an output linear projection or residual shortcut.
    - **Attention dropout.** Both reference repositories instantiate
      ``nn.Dropout(drop_prob)`` in the attention submodule without calling it
      in ``forward``; this implementation applies ``drop_prob`` to the
      attention weights during training and disables it in ``eval()``,
      preserving exact ``eval()`` equivalence with [torcheeg_darnet]_ (up to
      float32 positional-table precision when evaluated in float64).
    - **Input requirements and variable length.** The model performs no
      internal signal normalization (apply dataset or per-window scaling such
      as min-max or z-score normalization upstream, e.g. on 64 Hz EEG for
      auditory attention detection). Any window length ``n_times >= 1`` is
      accepted (``_time_axis = "free"``) for a fixed channel count
      (``_channel_axis = "fixed"``; use ``model.adapt_input(chs_info=...)`` to
      remap named montages).

    Parameters
    ----------
    embed_dim : int, default=16
        Token embedding dimension ``D`` (``d_model`` in [torcheeg_darnet]_).
        Must be divisible by ``n_heads``.
    token_expansion : int, default=4
        Channel expansion factor ``M`` of the first temporal 2D convolution
        (producing ``token_expansion * embed_dim`` intermediate feature maps).
    temporal_kernel_size : int, default=8
        Temporal kernel length of the initial ``(1, temporal_kernel_size)``
        same-padded 2D convolution.
    n_stages : int, default=2
        Number of cascaded dual attention-refinement stages (``stack1`` and
        ``stack2`` in [torcheeg_darnet]_).
    n_heads : int, default=8
        Number of attention heads per stage (``num_heads`` in
        [torcheeg_darnet]_). Must evenly divide ``embed_dim``.
    drop_prob : float, default=0.1
        Attention weight dropout probability during training (``attn_dropout``
        in [torcheeg_darnet]_).
    refine_kernel_size : int, default=3
        Odd kernel size of each stage's 1D refinement convolution.
    pool_kernel_size : int, default=3
        Odd kernel size of each stage's 1D max-pooling layer.
    pool_stride : int, default=2
        Stride of each stage's 1D max-pooling layer.
    stage_out_dim : int, default=4
        Output dimension ``d_s`` of each stage's global-average-pooled linear
        summary readout.
    pos_freq_base : float, default=10000.0
        Wavelength base of the Vaswani sinusoidal temporal positional encoding.
    batch_norm_eps : float, default=1e-5
        Epsilon for :class:`~torch.nn.BatchNorm2d` and
        :class:`~torch.nn.BatchNorm1d` layers.
    layer_norm_eps : float, default=1e-5
        Epsilon for post-attention :class:`~torch.nn.LayerNorm` in each stage.
    activation : type[nn.Module], default=nn.GELU
        Activation class used after both 2D convolutions in
        ``token_embedding``.
    refine_activation : type[nn.Module], default=nn.ELU
        Activation class used in each stage's 1D convolutional refinement
        module.

    References
    ----------
    .. [darnet] Yan, S., Fan, C., Zhang, H., Yang, X., Tao, J., & Lv, Z.
       (2024). DARNet: Dual Attention Refinement Network with Spatiotemporal
       Construction for Auditory Attention Detection. In *Advances in Neural
       Information Processing Systems (NeurIPS)*, 37, 31688-31707.
       https://doi.org/10.52202/079017-0995
    .. [torcheeg_darnet] TorchEEG contributors.
       ``torcheeg.models.transformer.darnet.DARNet`` (MIT License, commit
       ``4fbe88b``). https://github.com/torcheeg/torcheeg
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
        embed_dim: PositiveInt = 16,
        token_expansion: PositiveInt = 4,
        temporal_kernel_size: PositiveInt = 8,
        n_stages: PositiveInt = 2,
        n_heads: PositiveInt = 8,
        drop_prob: Probability = 0.1,
        refine_kernel_size: OddInt = 3,
        pool_kernel_size: OddInt = 3,
        pool_stride: PositiveInt = 2,
        stage_out_dim: PositiveInt = 4,
        pos_freq_base: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 10000.0,
        batch_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        layer_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        activation: type[nn.Module] = nn.GELU,
        refine_activation: type[nn.Module] = nn.ELU,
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

        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        for name, act_cls in (
            ("activation", activation),
            ("refine_activation", refine_activation),
        ):
            if not isinstance(act_cls, type) or not issubclass(act_cls, nn.Module):
                raise ValueError(
                    f"{name} must be an nn.Module subclass, got {act_cls!r}."
                )

        # Same-padded Conv2d/Conv1d preserve L >= 1; odd-kernel MaxPool1d with
        # padding = k // 2 maps L >= 1 to (L - 1) // pool_stride + 1 >= 1.
        self._min_n_times = 1

        self.token_embedding = _TokenConstructor(
            self.n_chans,
            embed_dim,
            token_expansion,
            temporal_kernel_size,
            pos_freq_base,
            batch_norm_eps,
            activation,
        )
        self.stages = nn.ModuleList(
            [
                _RefinementStage(
                    embed_dim,
                    n_heads,
                    drop_prob,
                    refine_kernel_size,
                    refine_activation,
                    pool_kernel_size,
                    pool_stride,
                    stage_out_dim,
                    batch_norm_eps,
                    layer_norm_eps,
                )
                for _ in range(n_stages)
            ]
        )
        self.final_layer = nn.Linear(n_stages * stage_out_dim, self.n_outputs)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify EEG windows of shape ``(batch, n_chans, n_times)``."""
        if x.ndim != 3:
            raise ValueError("DARNet expects 3D input (batch, n_chans, n_times).")
        check_n_chans(x, self.n_chans, "DARNet")
        # Construct sinusoidally positioned temporal tokens: (batch, n_times, embed_dim).
        tokens = self.token_embedding(x)
        # Run cascaded attention-refinement stages and collect per-stage summaries.
        summaries: list[torch.Tensor] = []
        for stage in self.stages:
            # tokens: (batch, seq_len, embed_dim), summary: (batch, stage_out_dim)
            tokens, summary = stage(tokens)
            summaries.append(summary)
        # Concatenate stage summaries: (batch, n_stages * stage_out_dim).
        fused = torch.cat(summaries, dim=-1)
        # Project fused multi-stage features to logits: (batch, n_outputs).
        return self.final_layer(fused)


class _TokenConstructor(nn.Module):
    """Spatiotemporal 2D-convolutional token constructor with sinusoidal positions.

    Steps:
    1. Temporal expansion ``Conv2d(1, M*D, (1, k_t), padding="same") + BN + act``
       on ``(batch, 1, n_chans, n_times) -> (batch, M*D, n_chans, n_times)``.
    2. Spatial projection ``Conv2d(M*D, D, (n_chans, 1)) + BN + act`` collapsing
       electrodes to ``(batch, D, 1, n_times) -> (batch, n_times, D)``.
    3. Add dynamic Vaswani sinusoidal positional encoding ``(n_times, D)``.

    Input shape: ``(batch, n_chans, n_times)``.
    Output shape: ``(batch, n_times, embed_dim)``.
    """

    def __init__(
        self,
        n_chans: int,
        embed_dim: int,
        token_expansion: int,
        temporal_kernel_size: int,
        pos_freq_base: float,
        batch_norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.pos_freq_base = pos_freq_base
        hidden_channels = token_expansion * embed_dim
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(
                1,
                hidden_channels,
                kernel_size=(1, temporal_kernel_size),
                padding="same",
            ),
            nn.BatchNorm2d(hidden_channels, eps=batch_norm_eps),
            activation(),
        )
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(hidden_channels, embed_dim, kernel_size=(n_chans, 1)),
            nn.BatchNorm2d(embed_dim, eps=batch_norm_eps),
            activation(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Temporal filtering per electrode: (batch, M * embed_dim, n_chans, n_times).
        features = self.temporal_conv(x.unsqueeze(1))
        # Cross-channel spatial projection to tokens: (batch, n_times, embed_dim).
        tokens = self.spatial_conv(features).squeeze(2).transpose(1, 2)
        # Vaswani sinusoidal temporal positional table: (n_times, embed_dim).
        pos = sinusoidal_positional_encoding(
            tokens.size(1),
            self.embed_dim,
            device=tokens.device,
            dtype=tokens.dtype,
            base=self.pos_freq_base,
        )
        # Position-encoded temporal tokens: (batch, n_times, embed_dim).
        return tokens + pos


class _RefinementStage(nn.Module):
    """Dual attention-refinement stage with pooled summary readout.

    Shared :class:`~braindecode.modules.MultiHeadAttention` appends a learned
    ``nn.Linear(inner_dim, emb_size)`` output projection, whereas DARNet
    applies ``nn.LayerNorm(embed_dim)`` directly to the concatenated heads
    without an output linear layer or residual shortcut.

    Steps:
    1. Bias-free Q/K/V projections and SDPA scaled by ``embed_dim ** -0.5``,
       followed by ``LayerNorm(embed_dim)`` -> ``(batch, seq_len, embed_dim)``.
    2. Temporal refinement ``Conv1d + BatchNorm1d + act + MaxPool1d`` ->
       ``(batch, out_len, embed_dim)`` with
       ``out_len = (seq_len - 1) // pool_stride + 1``.
    3. Global average pooling over ``out_len`` and ``Linear(embed_dim, stage_out_dim)``
       -> ``(batch, stage_out_dim)``.

    Input shape: ``(batch, seq_len, embed_dim)``.
    Output shapes: ``((batch, out_len, embed_dim), (batch, stage_out_dim))``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        drop_prob: float,
        refine_kernel_size: int,
        refine_activation: type[nn.Module],
        pool_kernel_size: int,
        pool_stride: int,
        stage_out_dim: int,
        batch_norm_eps: float,
        layer_norm_eps: float,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.scale = embed_dim**-0.5
        self.query = nn.Linear(embed_dim, embed_dim, bias=False)
        self.key = nn.Linear(embed_dim, embed_dim, bias=False)
        self.value = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_drop = nn.Dropout(drop_prob)
        self.attn_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.refine = nn.Sequential(
            nn.Conv1d(
                embed_dim,
                embed_dim,
                kernel_size=refine_kernel_size,
                padding=refine_kernel_size // 2,
            ),
            nn.BatchNorm1d(embed_dim, eps=batch_norm_eps),
            refine_activation(),
            nn.MaxPool1d(
                kernel_size=pool_kernel_size,
                stride=pool_stride,
                padding=pool_kernel_size // 2,
            ),
        )
        self.summary_proj = nn.Linear(embed_dim, stage_out_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, dim = x.shape
        # Project queries, keys and values into heads: (batch, n_heads, seq_len, head_dim).
        q = (
            self.query(x)
            .reshape(batch, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.key(x)
            .reshape(batch, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.value(x)
            .reshape(batch, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        # Multi-head attention scaled by embed_dim ** -0.5: (batch, n_heads, seq_len, head_dim).
        attended = scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop.p if self.training else 0.0,
            scale=self.scale,
        )
        # Merge heads and apply post-attention LayerNorm: (batch, seq_len, embed_dim).
        x = self.attn_norm(attended.transpose(1, 2).reshape(batch, seq_len, dim))
        # 1D convolutional refinement and strided max pooling: (batch, out_len, embed_dim).
        x = self.refine(x.transpose(1, 2)).transpose(1, 2)
        # Temporal global average pooling and linear summary: (batch, stage_out_dim).
        summary = self.summary_proj(x.mean(dim=1))
        return x, summary
