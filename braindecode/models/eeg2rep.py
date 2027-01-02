# Authors: Navid Mohammadi Foumani and the EEG2Rep authors (original model)
#          Braindecode developers (independent implementation)
#
# License: BSD-3-Clause
# Reference architecture: Navidfoumani/EEG2Rep at commit 8a72c39 (ACM KDD 2024).
from __future__ import annotations

from typing import Annotated

import torch
from pydantic import Field, FiniteFloat, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import (
    check_n_chans,
    sinusoidal_positional_encoding,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Probability, check_divisible
from braindecode.modules import FeedForwardBlock, MultiHeadAttention


class EEG2Rep(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""EEG2Rep from Mohammadi Foumani et al. (2024) [eeg2rep]_.

    :bdg-danger:`Foundation Model` :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    :Application: General
    :Modality: EEG
    :Task: Classification, Embedding
    :Sampling rate: 128 Hz
    :Inputs: n_chans, n_outputs
    :Example: ``EEG2Rep(n_chans=14, n_outputs=4, n_times=256, sfreq=128.0)``

    .. figure:: ../_static/model/eeg2rep_arch.png
       :align: center
       :alt: EEG2Rep architecture
       :width: 100%

       Overview of EEG2Rep: three-layer convolutional patch embedding, context
       Transformer on Semantic Subsequence Preserving (SSP) visible patches,
       exponential moving average (EMA) target Transformer on unmasked patches,
       and cross-attention latent-space predictor trained with :math:`L_2` plus
       VICReg variance-covariance regularization (this class implements the
       downstream convolutional tokenizer, context encoder, and classification
       head). Reproduced from Fig. 2 of [eeg2rep]_ (CC BY 4.0).

    .. versionadded:: 2.2

    EEG2Rep is a self-supervised Joint-Embedding Predictive Architecture (JEPA)
    for raw multi-channel EEG that predicts masked target representations in
    abstract latent space rather than reconstructing noisy time-domain waveforms
    [eeg2rep]_. This class implements the downstream encoder and linear head
    corresponding to ``EEG2Rep.forward`` and ``EEG2Rep.linear_prob`` in
    [eeg2rep_code]_ (commit ``8a72c39``). In [eeg2rep]_, 14-channel Emotiv EPOC
    recordings are band-pass filtered at 128 Hz into 2 s (256-sample) windows,
    and clinical TUAB/TUEV recordings are formed from 16 bipolar TCP derivations
    resampled to 200 Hz in [eeg2rep_code]_ (5 s and 10 s windows). The authors
    did not release public pretrained checkpoints, and the pretraining EMA
    target copy, learnable mask token, and cross-attention predictor are not
    part of this class.

    .. rubric:: Architecture Overview

    Given batch size ``B``, ``C`` channels, ``T`` time samples, temporal pooling
    factor ``M`` (``pool_size``), patch count ``P = T // M``, and embedding
    width ``D`` (``embed_dim``), a three-layer convolutional stem mixes all
    channels into ``D`` spatial filters and downsamples time into ``P`` tokens
    before dual-LayerNorm sinusoidal positional encoding, ``n_layers`` scaled
    post-LayerNorm Transformer blocks, mean pooling, and linear readout:

    .. code-block:: text

       x (B, C, T)
       -> input_embedding: Conv2d(C, 1) -> ReflectPad -> Conv2d(1, k) -> SiLU
          -> MaxPool(M) -> ReflectPad -> Conv2d(1, k) -> SiLU      -> (B, P, D)
       -> patch_norm: LayerNorm(D)                                 -> (B, P, D)
       -> + sinusoidal temporal positional encoding -> pos_norm    -> (B, P, D)
       -> encoder: n_layers x scaled post-LayerNorm Transformer    -> (B, P, D)
       -> temporal mean pooling                                    -> (B, D)
       -> final_layer: Linear(D, n_outputs)                        -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``EEG2Rep.input_embedding`` **Three-layer convolutional patch tokenizer**

      *Operations.* Reshapes ``x`` to ``(B, 1, C, T)``, applies a spatial filter
      bank ``Conv2d(1, D, kernel_size=(C, 1))`` collapsing the ``C`` channels
      into ``D`` learned spatial projections ``(B, 1, D, T)``, then applies two
      shared single-channel reflection-padded temporal convolutions
      ``Conv2d(1, 1, kernel_size=(1, k))`` (``k`` = ``conv_kernel_size``) with
      ``input_activation`` (SiLU) separated by ``MaxPool2d((1, M), stride=(1, M))``:

      .. math::

         U &= \sigma\!\left(\mathrm{Conv}_{1 \times k}\!\left(
             \mathrm{ReflectPad}(W_{\mathrm{spat}} x)\right)\right), \\
         \hat{S}_x &= \sigma\!\left(\mathrm{Conv}_{1 \times k}\!\left(
             \mathrm{ReflectPad}(\mathrm{MaxPool}_{1 \times M}(U))\right)\right)^\top
             \in \mathbb{R}^{P \times D}.

      *Role.* Extracts spatial scalp patterns first to boost signal-to-noise
      ratio while reflection padding and temporal max-pooling suppress boundary
      artifacts and local phase jitter.

    - ``EEG2Rep.patch_norm`` and ``EEG2Rep.pos_norm`` **Dual positional LayerNorms**

      *Operations.* Normalizes raw patch tokens with ``LayerNorm(D)``, adds
      deterministic Vaswani sinusoidal positional encodings :math:`E_{\mathrm{pos}}
      \in \mathbb{R}^{P \times D}`, and applies a second ``LayerNorm(D)``:

      .. math::

         S_x = \mathrm{LayerNorm}\!\left(
             \mathrm{LayerNorm}(\hat{S}_x) + E_{\mathrm{pos}}
         \right).

      *Role.* Balances convolutional token amplitudes against unit-amplitude
      sinusoidal position vectors before attention.

    - ``EEG2Rep.encoder`` **Scaled post-LayerNorm context Transformer**

      *Operations.* Stacks ``n_layers`` Transformer blocks combining
      :class:`~braindecode.modules.MultiHeadAttention` (``n_heads`` heads) and
      :class:`~braindecode.modules.FeedForwardBlock` (``hidden_dim`` width,
      ``activation``), each wrapped in a post-LayerNorm residual with a
      learnable scalar multiplier :math:`a` initialized to ``residual_scale``
      (:math:`10^{-8}`, ``SublayerConnection.a`` in [eeg2rep_code]_):

      .. math::

         h \leftarrow \mathrm{LayerNorm}\!\left(
             h + \mathrm{Dropout}\!\left(a \cdot f(h)\right)
         \right).

      *Role.* Contextualizes every preserved or unmasked temporal patch across
      the full window while keeping initial layers near identity for stable
      post-norm optimization.

    - ``EEG2Rep.final_layer`` **Linear readout head**

      *Operations.* Averages contextualized tokens across patches
      (:math:`\bar{h} = \frac{1}{P}\sum_{p=1}^{P} h_p \in \mathbb{R}^{D}`) and
      applies ``Linear(D, n_outputs)``.

      *Role.* Maps the fixed-width window representation to downstream class
      logits or regression targets.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Local receptive fields of width ``conv_kernel_size`` before
      and after ``pool_size`` temporal max-pooling yield ``P = T // pool_size``
      tokens indexed by sinusoidal positional encodings (base
      ``pos_freq_base=10000.0``). Trailing ``T % pool_size`` samples are dropped
      by ``MaxPool2d``.
    - **Spatial.** Full-montage linear spatial filtering via the ``(n_chans, 1)``
      first-layer kernel mixes all ``n_chans`` electrodes in acquisition order;
      different montages can be adapted onto the input channels through
      ``channel_strategy``.
    - **Spectral.** No explicit Fourier transform; frequency selectivity arises
      implicitly from the cascaded temporal convolutions and pooling.

    .. rubric:: Additional Mechanisms

    - **Feature extraction and linear probing.** ``model(x, return_features=True)``
      returns ``{"features": tokens, "embedding": embedding, "cls_token": None}``,
      where ``embedding`` (shape ``(B, embed_dim)``) matches ``EEG2Rep.linear_prob``
      in [eeg2rep_code]_. Build with ``n_outputs=None`` for headless self-supervised
      training and attach a task head via :meth:`reset_head`.
    - **Self-supervised pretraining objective (paper).** During pretraining
      [eeg2rep]_, Semantic Subsequence Preserving (SSP) samples :math:`\beta`
      contiguous visible blocks of width
      :math:`\lceil (1 - \rho) P / \beta \rceil` at mask ratio :math:`\rho` so
      preserved tokens form coherent temporal subsequences. The EMA target
      encoder (:math:`\bar{\theta} \leftarrow \tau \bar{\theta} + (1 - \tau)\theta`)
      encodes unmasked tokens :math:`y = f_{\bar{\theta}}(S_x)`, while a
      cross-attention predictor :math:`g_\phi` predicts masked target blocks from
      visible context tokens under latent :math:`L_2` reconstruction plus VICReg
      variance and covariance regularization:

      .. math::

         \mathcal{L} = \lambda \mathcal{L}_{\mathrm{rec}}
             + \mu\,v(\hat{Y}) + \gamma\,c(\hat{Y}).

    - **Equivalence notes.** Matches ``EEG2Rep.forward`` and ``EEG2Rep.linear_prob``
      in ``Models/model.py`` of [eeg2rep_code]_ at commit ``8a72c39`` when
      ``hidden_dim=256`` (the ``main.py`` CLI default; Appendix B.1 specifies
      ``4 * embed_dim``, the default here when ``hidden_dim=None``). Sinusoidal
      positions are generated dynamically for any window of at least
      ``pool_size * (conv_kernel_size // 2 + 1)`` samples rather than capped at
      a fixed construction buffer length.

    Parameters
    ----------
    embed_dim : int, default=16
        Token and pooled representation width :math:`d_e` (``emb_size`` in the
        reference; Appendix B.1 of [eeg2rep]_), divisible by ``n_heads``.
    n_layers : int, default=4
        Number of context Transformer encoder blocks (``layers`` in the
        reference).
    n_heads : int, default=8
        Number of self-attention heads per block (``num_heads`` in the
        reference).
    hidden_dim : int or None, default=None
        Feed-forward hidden width (``dim_ff`` in the reference). Defaults to
        ``4 * embed_dim`` as described in Appendix B.1 of [eeg2rep]_ (pass
        ``hidden_dim=256`` to match ``main.py`` in [eeg2rep_code]_).
    conv_kernel_size : int, default=7
        Temporal kernel width ``k`` of both reflection-padded convolutions in
        ``input_embedding`` (hard-coded to ``7`` in ``InputEmbedding`` of
        [eeg2rep_code]_).
    pool_size : int, default=2
        Temporal max-pooling kernel size and stride ``m`` in
        ``input_embedding`` (``pooling_size=2`` in [eeg2rep_code]_).
    drop_prob : float, default=0.1
        Dropout probability on attention weights, feed-forward outputs, and
        scaled residual branches (``dropout`` in the reference).
    activation : type of nn.Module, default=nn.GELU
        Activation class inside each Transformer feed-forward block.
    input_activation : type of nn.Module, default=nn.SiLU
        Activation class after each temporal convolution in ``input_embedding``
        (``nn.SiLU`` in ``InputEmbedding`` of [eeg2rep_code]_).
    residual_scale : float, default=1e-8
        Initial value of the learnable scalar multiplier on each Transformer
        sub-layer update (``SublayerConnection.a`` in [eeg2rep_code]_).
    layer_norm_eps : float, default=1e-5
        Epsilon for all :class:`~torch.nn.LayerNorm` layers.
    pos_freq_base : float, default=10000.0
        Base period of the sinusoidal temporal positional encoding.
    channel_strategy : str, default="native"
        How to adapt another input montage onto ``n_chans``; see
        :class:`~braindecode.models.EEGModuleMixin`.
    channel_strategy_kwargs : dict or None, default=None
        Additional options for :class:`~braindecode.modules.ChannelLayer`.

    References
    ----------
    .. [eeg2rep] N. Mohammadi Foumani, G. Mackellar, S. Ghane, S. Irtza,
       N. Nguyen, and M. Salehi (2024). EEG2Rep: Enhancing Self-supervised EEG
       Representation Through Informative Masked Inputs. In Proceedings of the
       30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining
       (KDD '24), pp. 5544-5555. https://doi.org/10.1145/3637528.3671600
    .. [eeg2rep_code] N. Mohammadi Foumani et al. EEG2Rep official PyTorch
       repository. https://github.com/Navidfoumani/EEG2Rep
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
        n_layers: PositiveInt = 4,
        n_heads: PositiveInt = 8,
        hidden_dim: PositiveInt | None = None,
        conv_kernel_size: PositiveInt = 7,
        pool_size: PositiveInt = 2,
        drop_prob: Probability = 0.1,
        activation: type[nn.Module] = nn.GELU,
        input_activation: type[nn.Module] = nn.SiLU,
        residual_scale: FiniteFloat = 1e-8,
        layer_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        pos_freq_base: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 10000.0,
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

        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        for param_name, act_cls in (
            ("activation", activation),
            ("input_activation", input_activation),
        ):
            if not isinstance(act_cls, type) or not issubclass(act_cls, nn.Module):
                raise ValueError(
                    f"{param_name} must be an nn.Module class, got {act_cls!r}."
                )

        # Second ReflectionPad2d pads the pooled sequence (T // pool_size) by
        # pad_right = conv_kernel_size // 2, requiring T // pool_size > pad_right.
        self._min_n_times = pool_size * (conv_kernel_size // 2 + 1)

        resolved_hidden_dim = 4 * embed_dim if hidden_dim is None else hidden_dim
        self.embed_dim = embed_dim
        self.pos_freq_base = float(pos_freq_base)

        self.input_embedding = _ConvInputTokenizer(
            self.n_chans,
            embed_dim,
            conv_kernel_size,
            pool_size,
            input_activation,
        )
        self.patch_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.pos_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.encoder = nn.Sequential(
            *[
                _ContextLayer(
                    embed_dim,
                    n_heads,
                    resolved_hidden_dim,
                    drop_prob,
                    activation,
                    residual_scale,
                    layer_norm_eps,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Return class logits or contextualized patch tokens and pooled embedding."""
        # Mix channels and extract pooled temporal patches: (batch, patches, embed_dim).
        tokens = self.input_embedding(x)
        # Normalize convolutional patch embeddings: (batch, patches, embed_dim).
        tokens = self.patch_norm(tokens)
        # Generate Vaswani sinusoidal positions for the runtime patch count: (patches, embed_dim).
        pos = sinusoidal_positional_encoding(
            tokens.size(1),
            self.embed_dim,
            base=self.pos_freq_base,
            device=tokens.device,
            dtype=tokens.dtype,
        )
        # Add positional encoding and re-normalize: (batch, patches, embed_dim).
        tokens = self.pos_norm(tokens + pos.unsqueeze(0))
        # Contextualize tokens across all patches in the window: (batch, patches, embed_dim).
        tokens = self.encoder(tokens)
        # Average patch tokens into one window vector: (batch, embed_dim).
        embedding = tokens.mean(dim=1)
        if return_features:
            return {"features": tokens, "embedding": embedding, "cls_token": None}
        # Map pooled window embedding to output logits: (batch, n_outputs).
        return self.final_layer(embedding)


class _ConvInputTokenizer(nn.Module):
    """Three-layer spatial-temporal convolutional patch stem of EEG2Rep.

    Steps:
    1. Spatial filter bank ``Conv2d(1, embed_dim, (n_chans, 1))``:
       ``(batch, n_chans, n_times) -> (batch, 1, embed_dim, n_times)``.
    2. Reflection-padded temporal ``Conv2d(1, 1, (1, conv_kernel_size))``,
       activation, and ``MaxPool2d((1, pool_size))``:
       ``-> (batch, 1, embed_dim, n_times // pool_size)``.
    3. Second reflection-padded temporal ``Conv2d(1, 1, (1, conv_kernel_size))``
       and activation:
       ``-> (batch, n_times // pool_size, embed_dim)``.
    """

    def __init__(
        self,
        n_chans: int,
        embed_dim: int,
        conv_kernel_size: int,
        pool_size: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.n_chans = n_chans
        pad_left = (conv_kernel_size - 1) // 2
        pad_right = conv_kernel_size - 1 - pad_left
        self.spatial_conv = nn.Conv2d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=(n_chans, 1),
        )
        self.temporal_pad = nn.ReflectionPad2d((pad_left, pad_right, 0, 0))
        self.temporal_conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=(1, conv_kernel_size),
        )
        self.temporal_conv2 = nn.Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=(1, conv_kernel_size),
        )
        self.activation = activation()
        self.pool = nn.MaxPool2d(
            kernel_size=(1, pool_size),
            stride=(1, pool_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"EEG2Rep expects 3D input (batch, n_chans, n_times), got {x.ndim}D."
            )
        check_n_chans(x, self.n_chans, "EEG2Rep")
        # Add singleton input-channel axis for 2D spatial filtering: (batch, 1, n_chans, n_times).
        out = x.unsqueeze(1)
        # Collapse n_chans into embed_dim spatial filters: (batch, embed_dim, 1, n_times).
        out = self.spatial_conv(out)
        # Move embed_dim to the height axis for shared temporal filtering: (batch, 1, embed_dim, n_times).
        out = out.transpose(1, 2)
        # First reflection-padded temporal convolution and activation: (batch, 1, embed_dim, n_times).
        out = self.activation(self.temporal_conv1(self.temporal_pad(out)))
        # Downsample time by pool_size into P = n_times // pool_size patches: (batch, 1, embed_dim, patches).
        out = self.pool(out)
        # Second reflection-padded temporal convolution and activation: (batch, 1, embed_dim, patches).
        out = self.activation(self.temporal_conv2(self.temporal_pad(out)))
        # Drop singleton channel and transpose to sequence-first tokens: (batch, patches, embed_dim).
        return out.squeeze(1).transpose(1, 2)


class _ContextLayer(nn.Module):
    """Post-LayerNorm Transformer block with per-sublayer learned residual scalars.

    Maps ``(batch, patches, embed_dim)`` to ``(batch, patches, embed_dim)`` by
    composing :class:`~braindecode.modules.MultiHeadAttention` and
    :class:`~braindecode.modules.FeedForwardBlock`. Shared
    :class:`~braindecode.modules.PostNormTransformerBlock` lacks the learnable
    scalar multiplier ``a`` initialized to ``1e-8`` on each residual branch.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        hidden_dim: int,
        drop_prob: float,
        activation: type[nn.Module],
        residual_scale: float,
        layer_norm_eps: float,
    ) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.attn = MultiHeadAttention(
            emb_size=embed_dim,
            num_heads=n_heads,
            dropout=drop_prob,
        )
        self.ffn = FeedForwardBlock(
            emb_size=embed_dim,
            expansion=1,
            drop_p=0.0,
            activation=activation,
            hidden_features=hidden_dim,
            output_drop_p=drop_prob,
        )
        self.attn_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.ffn_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.residual_drop = nn.Dropout(drop_prob)
        self.attn_scale = nn.Parameter(torch.tensor(self.residual_scale))
        self.ffn_scale = nn.Parameter(torch.tensor(self.residual_scale))

    def reset_parameters(self) -> None:
        """Reset both sub-layer residual scalars to ``residual_scale``."""
        nn.init.constant_(self.attn_scale, self.residual_scale)
        nn.init.constant_(self.ffn_scale, self.residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Multi-head self-attention with scaled post-LayerNorm residual: (batch, patches, embed_dim).
        x = self.attn_norm(x + self.residual_drop(self.attn_scale * self.attn(x)))
        # Position-wise feed-forward with scaled post-LayerNorm residual: (batch, patches, embed_dim).
        return self.ffn_norm(x + self.residual_drop(self.ffn_scale * self.ffn(x)))
