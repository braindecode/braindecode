# Authors: Yizhe Zhang et al. (original BIT paper and MIT reference code)
#          Braindecode developers
#
# License: MIT

from __future__ import annotations

import math
from typing import Annotated, Literal

import torch
import torch.nn.functional as F
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import (
    apply_rotary,
    check_n_chans,
    pad_or_crop_to_patches,
    patch_count,
    rotary_angles,
    rotary_frequencies,
    scaled_dot_product_attention,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Probability
from braindecode.modules import FeedForwardBlock


class BIT(EEGModuleMixin, nn.Module, license="mit"):
    r"""BIT neural speech encoder from Zhang et al. (2026) [zhang2026bit]_.

    :bdg-info:`Attention/Transformer`

    :Application: Speech Decoding
    :Modality: iEEG
    :Task: Prediction, Embedding
    :Sampling rate: 50 Hz
    :Inputs: n_chans, n_outputs

    .. versionadded:: 2.2

    BraIn-to-Text (BIT) is an intracranial speech BCI framework that couples a
    patch-based Rotary Position Embedding (RoPE) neural Transformer encoder
    with downstream phoneme CTC heads or multimodal audio language models
    [zhang2026bit]_. This class ports the standalone neural encoder and linear
    readout (``NeuralEncoder`` + ``ReadOut`` in ``models/ndt.py`` of the
    MIT-licensed ``yzhang511/bit`` repository [bitcode]_) for window-level
    classification/regression or frame-level CTC sequence decoding; the
    autoregressive ``Qwen2Audio`` token generator in ``models/bci.py`` is
    outside Braindecode's single-tensor encoder scope.

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/bit_arch.png
        :align: center
        :alt: BIT neural encoder architecture
        :width: 100%

    Given 3-D neural activity :math:`x \in \mathbb{R}^{B \times C \times T}`
    (such as binned intracortical threshold crossings and spike-band power, or
    high-gamma iEEG/ECoG channels), ``BIT`` applies depthwise Gaussian temporal
    smoothing, groups every :math:`P = \text{patch\_size}` consecutive time
    bins across all :math:`C` channels into a patch vector of width
    :math:`C \cdot P`, projects patches with a double-LayerNorm read-in layer,
    contextualizes the sequence of :math:`N_p` patches with :math:`L` pre-norm
    RoPE Transformer layers under an optional bidirectional/causal context
    window, and maps the normalized latent sequence to window-level or
    patch-level logits::

        x (B, C, T)
          -> smooth_and_noise: depthwise Gaussian conv (+ optional train noise)
             -> (B, C, T)
          -> pad_or_crop_to_patches(patch_size=P) + transpose + reshape
             -> patches (B, N_p, C * P)
          -> read_in: LayerNorm(C * P) -> Linear(C * P, D) -> LayerNorm(D)
             + embed_drop -> tokens (B, N_p, D)
          -> layers: L x (_BITLayer with patch-strided RoPE + sliding context mask)
             -> (B, N_p, D)
          -> out_norm + factors_proj -> features (B, N_p, D_out)   [return_features]
          -> mean pool over N_p (pool="mean") -> embedding (B, D_out)
             -> final_layer -> logits (B, n_outputs)
             (or pool="none" -> final_layer per patch -> (B, n_outputs, N_p))

    .. rubric:: Macro Components

    - ``BIT.smooth_and_noise`` **Gaussian temporal smoother and spike-noise augmenter**

      *Operations.* Depthwise 1-D convolution along time with a normalized
      Gaussian window :math:`w[k] \propto \exp(-k^2 / (2 \sigma^2))` of width
      :math:`1 + 2 \lfloor m \sigma + 0.5 \rfloor` (default
      :math:`\sigma = 2.0`, :math:`m = 3` -> 13 bins). When
      ``enable_noise=True`` and ``self.training`` is active, adds elementwise
      Gaussian white noise (:math:`\sigma_{\mathrm{white}}`) and per-channel
      constant baseline jitter (:math:`\sigma_{\mathrm{offset}}`), matching
      ``SmoothAndNoise`` in ``models/model_utils.py``.

      *Role.* Smooths discrete multi-unit spike counts or high-frequency power
      estimates into continuous firing-rate trajectories before patching.

    - ``BIT.read_in`` and ``BIT.embed_drop`` **Multi-channel patch embedder**

      *Operations.* After right-padding or cropping :math:`T` to tile
      ``patch_size`` (:math:`P`), transposes :math:`(B, C, T') \to (B, T', C)`,
      reshapes non-overlapping blocks of :math:`P` time bins into
      :math:`(B, N_p, C P)`, and applies
      ``LayerNorm(C * P) -> Linear(C * P, embed_dim) -> LayerNorm(embed_dim)``
      followed by ``Dropout(embed_drop_prob)`` (the ``patch_embedder`` in
      ``models/ndt.py``).

      *Role.* Jointly embeds instantaneous cross-electrode population activity
      and short-horizon (:math:`P`-bin) local temporal structure into width
      :math:`D`.

    - ``BIT.layers`` **Fixup-scaled RoPE Transformer stack**

      *Operations.* Stack of ``n_layers`` (:math:`L = 7`) pre-norm blocks. Each
      block applies ``LayerNorm -> _TemporalContextMixing`` and
      ``LayerNorm -> FeedForwardBlock`` with residual connections. Queries and
      keys are rotated by half-split RoPE evaluated at sample-strided patch
      timestamps :math:`t_i = i \cdot P` (:math:`i = 0, \dots, N_p - 1`,
      matching ``spikes_timestamp[:, 0::patch_size]`` in ``models/ndt.py``).
      When ``fixup_init=True``, residual output weights (``out_proj``,
      MLP ``up_proj`` and ``down_proj``) are scaled by
      :math:`c_{\mathrm{fix}} L^{-1/4}` (:math:`c_{\mathrm{fix}} = 0.67`) and
      value weights by :math:`\sqrt{2}\, c_{\mathrm{fix}} L^{-1/4}`.

      *Role.* Captures long-range articulatory and phonemic context across the
      neural sequence while stabilizing deep residual updates.

    - ``BIT.out_norm``, ``BIT.factors_proj``, and ``BIT.final_layer`` **Latent projection and readout**

      *Operations.* Normalizes encoder tokens with ``LayerNorm(embed_dim)``,
      applies an optional latent bottleneck ``Dropout -> Linear -> activation``
      when ``factors_dim`` is set (``Identity`` by default, matching
      ``factors.active: false`` in ``ndt.yaml``), and projects either the
      mean-pooled window embedding :math:`(B, D_{\mathrm{out}})` to
      :math:`(B, \text{n\_outputs})` (``pool="mean"``) or every patch token to
      dense logits :math:`(B, \text{n\_outputs}, N_p)` (``pool="none"``).

      *Role.* Supports both window-level decoding and CTC phoneme sequence
      training without embedding a ``LogSoftmax`` inside ``final_layer``.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** combines intra-patch temporal concatenation (:math:`P = 5`
      consecutive bins, e.g., 100 ms at 20 ms binning), Gaussian kernel
      smoothing (:math:`\sigma = 2` bins), sample-strided RoPE (:math:`t_i =
      i P`), and configurable forward/backward context horizons
      (``context_forward``, ``context_backward``).
    - **Spatial:** ``read_in`` mixes all :math:`C` recording channels jointly
      within each :math:`(C \cdot P)` patch vector, matching session-specific
      intracortical array read-ins in [zhang2026bit]_.
    - **Spectral:** operates directly on time-domain neural features (binned
      threshold crossings, spike-band power, or high-gamma envelopes) with a
      low-pass Gaussian temporal pre-filter rather than an explicit FFT bank.

    .. rubric:: Additional Mechanisms

    - **Precision preservation vs. reference bfloat16 cast:** ``NeuralAttention``
      in ``yzhang511/bit`` casts ``q, k, v`` unconditionally to ``bfloat16`` for
      CUDA FlashAttention; ``BIT`` keeps ``x.dtype`` throughout so CPU,
      ``float32``, ``float64``, TorchScript, ``torch.export``, and ONNX preserve
      full numerical precision (exact ``float64`` parity holds when the
      reference's ``bfloat16`` cast is disabled).
    - **Masked pretraining and LLM generation:** random span masking
      (``NeuralEmbeddingLayer.masker``) and ``Qwen2Audio`` prompt decoding
      (``BCI_AudioLLM``) are pretraining / multimodal LLM stages omitted here;
      ``model(x, return_features=True)`` returns ``{"features": patch_tokens,
      "embedding": patch_tokens.mean(dim=1), "cls_token": None}`` for external
      projectors or CTC heads.

    Parameters
    ----------
    patch_size : int, default=5
        Number of consecutive time bins grouped into each patch
        (``embedder.patch_size`` in ``ndt.yaml``).
    embed_dim : int, default=384
        Transformer hidden width :math:`D` (``transformer.hidden_size`` in
        ``ndt.yaml``). Must be divisible by ``n_heads``.
    n_layers : int, default=7
        Number of stacked Transformer encoder layers (``transformer.n_layers``
        in ``ndt.yaml``).
    n_heads : int, default=6
        Number of attention heads (``transformer.n_heads`` in ``ndt.yaml``).
        When ``use_rope=True``, ``embed_dim // n_heads`` must be even.
    mlp_dim : int, default=512
        Intermediate feed-forward width (``transformer.inter_size`` in
        ``ndt.yaml``).
    drop_prob : float, default=0.4
        Dropout probability used for attention weights, pre-output-projection
        attention dropout, and MLP output dropout (``transformer.dropout`` in
        ``ndt.yaml``).
    embed_drop_prob : float, default=0.2
        Dropout probability applied after ``read_in`` (``embedder.dropout`` in
        ``ndt.yaml``).
    smooth_sd : float or None, default=2.0
        Standard deviation (in time samples) of the depthwise Gaussian temporal
        smoother (``smooth_and_noise.smooth_sd`` in ``ndt.yaml``). Pass
        ``None`` or ``0.0`` to disable temporal smoothing.
    smooth_truncation : int, default=3
        Half-width multiplier :math:`m` of the Gaussian smoothing kernel, giving
        kernel length ``1 + 2 * round(smooth_truncation * smooth_sd)``
        (``1 + 6 * smooth_sd`` when ``smooth_truncation=3``).
    enable_noise : bool, default=False
        Whether to inject additive white and constant-offset Gaussian noise
        during ``self.training`` (disabled during downstream evaluation and LLM
        alignment via ``disable_masking`` in ``eval_phoneme.py`` / ``bci.py``).
    white_noise_sd : float, default=0.2
        Standard deviation of per-sample additive Gaussian white noise when
        ``enable_noise=True`` and ``self.training`` is ``True``
        (``smooth_and_noise.white_noise_sd``).
    constant_offset_sd : float, default=0.05
        Standard deviation of per-channel constant baseline noise when
        ``enable_noise=True`` and ``self.training`` is ``True``
        (``smooth_and_noise.constant_offset_sd``).
    use_rope : bool, default=True
        Apply half-split Rotary Position Embeddings at sample-strided patch
        timestamps :math:`t_i = i \cdot \text{patch\_size}`
        (``transformer.use_rope``).
    rope_theta : float, default=10000.0
        Base period :math:`\theta` of the rotary inverse frequencies
        (``transformer.rope_theta``).
    context_forward : int, default=-1
        Maximum number of future patches :math:`j - i` visible to query patch
        :math:`i` (``encoder.context.forward``). ``-1`` allows full future
        context; ``0`` yields causal attention with respect to future steps.
    context_backward : int, default=-1
        Maximum number of past patches :math:`i - j` visible to query patch
        :math:`i` (``encoder.context.backward``). ``-1`` allows full past
        context.
    attention_bias : bool, default=True
        Include bias terms in ``query``, ``key``, ``value``, and ``out_proj``
        linear layers (``transformer.attention_bias``).
    mlp_bias : bool, default=True
        Include bias terms in the two feed-forward linear projections
        (``transformer.mlp_bias``).
    fixup_init : bool, default=True
        Apply T-Fixup depth scaling to residual projections and value weights in
        :meth:`_init_parameters` (``transformer.fixup_init``).
    fixup_coeff : float, default=0.67
        Leading constant :math:`c_{\mathrm{fix}}` in the Fixup factor
        :math:`c_{\mathrm{fix}} \cdot \text{n\_layers}^{-1/4}`.
    factors_dim : int or None, default=None
        Optional latent projection dimension after ``out_norm``
        (``factors.size`` when ``factors.active`` is ``True`` in ``ndt.yaml``;
        ``None`` keeps ``Identity``).
    factors_drop_prob : float, default=0.0
        Dropout probability before the optional ``factors_proj`` layer
        (``factors.dropout``).
    factors_bias : bool, default=True
        Include a bias in the optional ``factors_proj`` linear layer
        (``factors.bias``).
    factors_activation : type[nn.Module], default=nn.ReLU
        Activation class applied after the optional ``factors_proj`` linear
        layer (``factors.act``).
    layer_norm_eps : float, default=1e-5
        ``eps`` argument for all :class:`torch.nn.LayerNorm` layers.
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How to handle ``n_times`` not divisible by ``patch_size``: right
        zero-pad (``"pad"``), drop trailing samples (``"crop"``), or raise a
        ``ValueError`` (``"error"``).
    pool : {"mean", "none"}, default="mean"
        Temporal aggregation before ``final_layer``: ``"mean"`` pools across
        patches to return ``(batch, n_outputs)``, while ``"none"`` returns
        per-patch logits ``(batch, n_outputs, n_patches)`` for CTC decoding.
    activation : type[nn.Module], default=nn.GELU
        Activation class inside each Transformer feed-forward block
        (``transformer.act`` in ``ndt.yaml``).

    References
    ----------
    .. [zhang2026bit] Zhang, Y., et al. (2026). BIT: End-to-End Speech Decoding
       from Neural Activity with Audio LLMs. International Conference on
       Learning Representations (ICLR 2026).
       https://doi.org/10.48550/arXiv.2511.21740
    .. [bitcode] Zhang, Y., et al. BraIn-to-Text (BIT) reference implementation
       (``models/ndt.py`` and ``models/model_utils.py``, MIT License).
       https://github.com/yzhang511/bit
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
        patch_size: PositiveInt = 5,
        embed_dim: PositiveInt = 384,
        n_layers: PositiveInt = 7,
        n_heads: PositiveInt = 6,
        mlp_dim: PositiveInt = 512,
        drop_prob: Probability = 0.4,
        embed_drop_prob: Probability = 0.2,
        smooth_sd: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] | None = 2.0,
        smooth_truncation: PositiveInt = 3,
        enable_noise: bool = False,
        white_noise_sd: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.2,
        constant_offset_sd: Annotated[
            NonNegativeFloat, Field(allow_inf_nan=False)
        ] = 0.05,
        use_rope: bool = True,
        rope_theta: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 10000.0,
        context_forward: int = -1,
        context_backward: int = -1,
        attention_bias: bool = True,
        mlp_bias: bool = True,
        fixup_init: bool = True,
        fixup_coeff: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 0.67,
        factors_dim: PositiveInt | None = None,
        factors_drop_prob: Probability = 0.0,
        factors_bias: bool = True,
        factors_activation: type[nn.Module] = nn.ReLU,
        layer_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        on_non_divisible: Literal["pad", "crop", "error"] = "pad",
        pool: Literal["mean", "none"] = "mean",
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
        if not isinstance(factors_activation, type) or not issubclass(
            factors_activation, nn.Module
        ):
            raise ValueError(
                "factors_activation must be an nn.Module subclass, "
                f"got {factors_activation!r}."
            )
        if embed_dim % n_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by n_heads ({n_heads})."
            )
        head_dim = embed_dim // n_heads
        if use_rope and head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({head_dim}) must be even when use_rope=True, "
                f"got embed_dim={embed_dim}, n_heads={n_heads}."
            )
        if context_forward < -1:
            raise ValueError(f"context_forward must be >= -1, got {context_forward}.")
        if context_backward < -1:
            raise ValueError(f"context_backward must be >= -1, got {context_backward}.")
        if on_non_divisible not in ("pad", "crop", "error"):
            raise ValueError(
                "on_non_divisible must be 'pad', 'crop', or 'error', "
                f"got {on_non_divisible!r}."
            )
        if pool not in ("mean", "none"):
            raise ValueError(f"pool must be 'mean' or 'none', got {pool!r}.")

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.mlp_dim = mlp_dim
        self.drop_prob = drop_prob
        self.embed_drop_prob = embed_drop_prob
        self.smooth_sd = smooth_sd
        self.smooth_truncation = smooth_truncation
        self.enable_noise = enable_noise
        self.white_noise_sd = white_noise_sd
        self.constant_offset_sd = constant_offset_sd
        self.use_rope = use_rope
        self.rope_theta = rope_theta
        self.context_forward = context_forward
        self.context_backward = context_backward
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.fixup_init = fixup_init
        self.fixup_coeff = fixup_coeff
        self.factors_dim = factors_dim
        self.factors_drop_prob = factors_drop_prob
        self.factors_bias = factors_bias
        self.factors_activation = factors_activation
        self.layer_norm_eps = layer_norm_eps
        self.on_non_divisible = on_non_divisible
        self.pool = pool
        self.activation = activation

        if pool == "none":
            self._time_axis = "dense"

        self._min_n_times = patch_size if on_non_divisible == "crop" else 1
        if self._signal_param("n_times") is not None:
            patch_count(self.n_times, patch_size, on_non_divisible)

        # Depthwise temporal Gaussian smoother + optional training spike noise
        self.smooth_and_noise = _SmoothAndNoise(
            smooth_sd=smooth_sd,
            smooth_truncation=smooth_truncation,
            enable_noise=enable_noise,
            white_noise_sd=white_noise_sd,
            constant_offset_sd=constant_offset_sd,
        )

        # Multi-channel patch read-in: LayerNorm -> Linear -> LayerNorm + Dropout
        patch_dim = self.n_chans * patch_size
        self.read_in = nn.Sequential(
            nn.LayerNorm(patch_dim, eps=layer_norm_eps),
            nn.Linear(patch_dim, embed_dim),
            nn.LayerNorm(embed_dim, eps=layer_norm_eps),
        )
        self.embed_drop = nn.Dropout(embed_drop_prob)

        # Pre-norm RoPE Transformer encoder stack
        self.layers = nn.ModuleList(
            [
                _BITLayer(
                    embed_dim=embed_dim,
                    n_heads=n_heads,
                    mlp_dim=mlp_dim,
                    patch_size=patch_size,
                    drop_prob=drop_prob,
                    use_rope=use_rope,
                    rope_theta=rope_theta,
                    attention_bias=attention_bias,
                    mlp_bias=mlp_bias,
                    layer_norm_eps=layer_norm_eps,
                    activation=activation,
                )
                for _ in range(n_layers)
            ]
        )

        # Final LayerNorm and optional latent factor bottleneck
        self.out_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        out_dim = factors_dim if factors_dim is not None else embed_dim
        if factors_dim is not None:
            self.factors_proj: nn.Module = nn.Sequential(
                nn.Dropout(factors_drop_prob),
                nn.Linear(embed_dim, factors_dim, bias=factors_bias),
                factors_activation(),
            )
        else:
            self.factors_proj = nn.Dropout(factors_drop_prob)

        self.final_layer = nn.Linear(out_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset module parameters and apply optional T-Fixup residual scaling."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        if self.fixup_init:
            scale = self.fixup_coeff * (self.n_layers**-0.25)
            value_scale = scale * math.sqrt(2.0)
            for layer in self.layers:
                layer.attn.out_proj.weight.mul_(scale)
                layer.attn.value.weight.mul_(value_scale)
                layer.mlp[0].weight.mul_(scale)
                layer.mlp[3].weight.mul_(scale)

    def _build_context_mask(
        self, n_patches: int, device: torch.device
    ) -> torch.Tensor | None:
        """Build ``(1, 1, n_patches, n_patches)`` boolean sliding context mask."""
        if self.context_forward == -1 and self.context_backward == -1:
            return None
        idx = torch.arange(n_patches, device=device)
        # diff[i, j] = j - i (positive for future keys j > i, negative for past j < i)
        diff = idx.unsqueeze(0) - idx.unsqueeze(1)
        allowed = torch.ones((n_patches, n_patches), dtype=torch.bool, device=device)
        if self.context_forward >= 0:
            allowed = allowed & (diff <= self.context_forward)
        if self.context_backward >= 0:
            allowed = allowed & (-diff <= self.context_backward)
        # Diagonal self-attention is always permitted, matching self_mask | context_mask
        allowed = allowed | (diff == 0)
        return allowed.unsqueeze(0).unsqueeze(0)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Encode neural activity ``x`` into logits or contextualized patch tokens.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            If ``True``, return ``{"features": patch_tokens, "embedding":
            pooled_tokens, "cls_token": None}`` before ``final_layer``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits of shape ``(batch, n_outputs)`` when ``pool="mean"`` or
            ``(batch, n_outputs, n_patches)`` when ``pool="none"``, or the
            feature dictionary when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"BIT expects a 3-D input (batch, n_chans, n_times), got {x.shape}."
            )
        check_n_chans(x, self.n_chans, "BIT")

        # Smooth firing-rate trajectories and optionally inject train noise: (B, C, T)
        x = self.smooth_and_noise(x)
        # Pad or crop time axis so patch_size tiles it cleanly: (B, C, N_p * P)
        x = pad_or_crop_to_patches(x, self.patch_size, self.on_non_divisible)
        batch_size, n_chans, n_times = x.shape
        n_patches = n_times // self.patch_size

        # Match BIT patch layout (B, T, C) -> (B, N_p, P * C)
        patches = x.transpose(1, 2).reshape(
            batch_size, n_patches, self.patch_size * n_chans
        )
        # Embed patches with LayerNorm -> Linear -> LayerNorm and dropout: (B, N_p, D)
        tokens = self.embed_drop(self.read_in(patches))

        # Optional sliding-window / causal boolean mask: (1, 1, N_p, N_p) or None
        attn_mask = self._build_context_mask(n_patches, tokens.device)

        # Contextualize patch sequence across stacked RoPE Transformer layers: (B, N_p, D)
        for layer in self.layers:
            tokens = layer(tokens, attn_mask)

        # Normalize token representations and apply optional factor bottleneck: (B, N_p, D_out)
        features = self.factors_proj(self.out_norm(tokens))
        # Mean-pool patch sequence for window-level summary embedding: (B, D_out)
        embedding = features.mean(dim=1)
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": features,
                "embedding": embedding,
                "cls_token": None,
            }
            return out

        if self.pool == "none":
            # Project each patch token to class/phoneme logits: (B, n_outputs, N_p)
            return self.final_layer(features).transpose(1, 2)
        # Project pooled window representation to output logits: (B, n_outputs)
        return self.final_layer(embedding)


class _SmoothAndNoise(nn.Module):
    """Depthwise 1-D Gaussian temporal smoother and training-mode noise augmenter.

    Steps:
        1. Convolve each channel independently with a normalized 1-D Gaussian
           kernel of width ``1 + 2 * round(smooth_truncation * smooth_sd)`` -> ``(B, C, T)``.
        2. When ``enable_noise`` and ``self.training`` are both ``True``, add
           elementwise white noise ``(B, C, T)`` and per-channel offset jitter
           ``(B, C, 1)`` -> ``(B, C, T)``.

    Input shape: ``(batch, n_chans, n_times)``.
    Output shape: ``(batch, n_chans, n_times)``.
    """

    def __init__(
        self,
        smooth_sd: float | None,
        smooth_truncation: int,
        enable_noise: bool,
        white_noise_sd: float,
        constant_offset_sd: float,
    ) -> None:
        super().__init__()
        self.enable_noise = enable_noise
        self.white_noise_sd = white_noise_sd
        self.constant_offset_sd = constant_offset_sd
        self.smooth = smooth_sd is not None and smooth_sd > 0.0
        if self.smooth and smooth_sd is not None:
            half_width = int(round(smooth_truncation * smooth_sd))
            grid = torch.arange(-half_width, half_width + 1, dtype=torch.float64)
            kernel = torch.exp(-0.5 * (grid / smooth_sd).square())
            kernel = kernel / kernel.sum()
            self.pad = half_width
        else:
            kernel = torch.empty(0, dtype=torch.float64)
            self.pad = 0
        self.register_buffer("kernel", kernel, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.smooth and self.kernel.numel() > 0:
            n_chans = x.size(1)
            # Depthwise Gaussian temporal smoothing across time: (B, C, T)
            weight = (
                self.kernel.to(dtype=x.dtype, device=x.device)
                .view(1, 1, -1)
                .expand(n_chans, 1, -1)
            )
            x = F.conv1d(x, weight, padding=self.pad, groups=n_chans)

        if self.enable_noise and self.training:
            if self.white_noise_sd > 0.0:
                # Per-sample Gaussian white noise: (B, C, T)
                x = x + self.white_noise_sd * torch.randn(
                    x.shape, dtype=x.dtype, device=x.device
                )
            if self.constant_offset_sd > 0.0:
                # Per-channel constant baseline offset jitter: (B, C, 1)
                offset_shape = (x.size(0), x.size(1), 1)
                x = x + self.constant_offset_sd * torch.randn(
                    offset_shape, dtype=x.dtype, device=x.device
                )
        return x


class _TemporalContextMixing(nn.Module):
    """Multi-head temporal self-mixing with sample-strided RoPE and pre-proj dropout.

    Steps:
        1. Project ``x`` with ``query``, ``key``, ``value`` linears and split
           into ``n_heads`` -> ``(B, H, N_p, d_h)``.
        2. If ``use_rope``, rotate ``q`` and ``k`` with half-split RoPE at
           sample timestamps ``0, P, 2P, ..., (N_p - 1)P`` -> ``(B, H, N_p, d_h)``.
        3. Compute ``scaled_dot_product_attention`` under ``attn_mask`` -> ``(B, H, N_p, d_h)``.
        4. Merge heads -> ``(B, N_p, D)``, apply ``dropout``, then ``out_proj`` -> ``(B, N_p, D)``.

    Input shape: ``(batch, n_patches, embed_dim)``.
    Output shape: ``(batch, n_patches, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        patch_size: int,
        drop_prob: float,
        use_rope: bool,
        rope_theta: float,
        use_bias: bool,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.patch_size = patch_size
        self.drop_prob = drop_prob
        self.use_rope = use_rope

        self.query = nn.Linear(embed_dim, embed_dim, bias=use_bias)
        self.key = nn.Linear(embed_dim, embed_dim, bias=use_bias)
        self.value = nn.Linear(embed_dim, embed_dim, bias=use_bias)
        self.dropout = nn.Dropout(drop_prob)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=use_bias)

        inv_freq = (
            rotary_frequencies(self.head_dim, base=rope_theta, dtype=torch.float64)
            if use_rope
            else torch.empty(0, dtype=torch.float64)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch_size, n_patches, _ = x.shape

        # Project and split heads: (B, H, N_p, d_h)
        q = (
            self.query(x)
            .reshape(batch_size, n_patches, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        k = (
            self.key(x)
            .reshape(batch_size, n_patches, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        v = (
            self.value(x)
            .reshape(batch_size, n_patches, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )

        if self.use_rope:
            # Sample-strided timestamps 0, P, 2P, ... as in BIT spikes_timestamp[:, 0::P]
            positions = (
                torch.arange(n_patches, device=x.device, dtype=self.inv_freq.dtype)
                * self.patch_size
            )
            angles = rotary_angles(positions, self.inv_freq, interleaved=False)
            cos = angles.cos().to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
            sin = angles.sin().to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
            # Half-split rotary rotation on queries and keys: (B, H, N_p, d_h)
            q = apply_rotary(q, cos, sin, interleaved=False)
            k = apply_rotary(k, cos, sin, interleaved=False)

        # Scaled dot-product attention over valid context window: (B, H, N_p, d_h)
        dropout_p = self.drop_prob if self.training else 0.0
        out = scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p
        )
        # Reassemble heads and apply pre-projection dropout + linear projection: (B, N_p, D)
        out = out.permute(0, 2, 1, 3).reshape(batch_size, n_patches, self.embed_dim)
        return self.out_proj(self.dropout(out))


class _BITLayer(nn.Module):
    """Pre-norm BIT encoder layer pairing ``_TemporalContextMixing`` and ``FeedForwardBlock``.

    Steps:
        1. ``x = x + attn(ln1(x), attn_mask)`` -> ``(B, N_p, D)``.
        2. ``x = x + mlp(ln2(x))`` -> ``(B, N_p, D)``.

    Input shape: ``(batch, n_patches, embed_dim)``.
    Output shape: ``(batch, n_patches, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        mlp_dim: int,
        patch_size: int,
        drop_prob: float,
        use_rope: bool,
        rope_theta: float,
        attention_bias: bool,
        mlp_bias: bool,
        layer_norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.attn = _TemporalContextMixing(
            embed_dim=embed_dim,
            n_heads=n_heads,
            patch_size=patch_size,
            drop_prob=drop_prob,
            use_rope=use_rope,
            rope_theta=rope_theta,
            use_bias=attention_bias,
        )
        self.ln2 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.mlp = FeedForwardBlock(
            emb_size=embed_dim,
            expansion=1,
            drop_p=0.0,
            activation=activation,
            hidden_features=mlp_dim,
            bias=mlp_bias,
            output_drop_p=drop_prob,
        )

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Pre-norm temporal self-mixing residual: (B, N_p, D)
        x = x + self.attn(self.ln1(x), attn_mask)
        # Pre-norm feed-forward residual: (B, N_p, D)
        return x + self.mlp(self.ln2(x))
