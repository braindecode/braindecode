# Authors: Wei-Bang Jiang, Yansen Wang, Bao-Liang Lu, Dongsheng Li (original implementation)
#          Braindecode developers (adaptation)
#
# License: MIT
#
# Adapted from https://github.com/935963004/NeuroLM (MIT License) at commit 0cda987
# (model/model_neural_transformer.py, model/model.py, dataset.py, train_vq.py).
from __future__ import annotations

import re
from collections.abc import Sequence
from functools import partial
from typing import Annotated, Literal

import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import (
    check_n_chans,
    init_weights_,
    patch_count,
    rescale_parameter,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    Sizes,
    check_bounds,
    check_divisible,
    check_same_length,
    resolve_channel_indices,
    warn_if_sfreq_differs,
)
from braindecode.modules import (
    FeedForwardBlock,
    PatchTokenizer,
    PreNormTransformerBlock,
    TimmAttention,
)


class NeuroLM(EEGModuleMixin, nn.Module, license="mit"):
    r"""NeuroLM from Jiang et al. (2025) [jiang2025neurolm]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model` :bdg-dark-line:`Channel`

    :Application: General
    :Modality: EEG
    :Task: Classification,Embedding
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs

    .. figure:: ../_static/model/neurolm_arch.png
       :align: center
       :alt: NeuroLM EEG encoder architecture
       :width: 100%

       Overview of the NeuroLM text-aligned EEG ``NeuralTransformer`` encoder
       and classification head implemented in Braindecode.

    .. versionadded:: 2.2

    NeuroLM is a multi-task EEG foundation framework pretrained on roughly
    25,000 hours of EEG by learning a text-aligned vector-quantized (VQ) neural
    tokenizer that reconstructs temporal waveforms and Fourier amplitude
    spectra while adversarially aligning EEG token representations to a
    language embedding space [jiang2025neurolm]_. This class adapts the
    ``NeuralTransformer`` EEG encoder and classification head from the authors'
    reference repository (``935963004/NeuroLM`` at commit ``0cda987``)
    [neurolm_code]_ to Braindecode's ``(B, C, T) -> (B, n_outputs)`` API.
    Autoregressive ``GPT-2`` text-token generation (as well as the pretraining
    VQ codebook, dual reconstruction decoders, and gradient-reversal domain
    classifier) is outside Braindecode's scope.

    .. rubric:: Architecture Overview

    Given batch size ``B``, ``C`` EEG channels, ``T`` samples, patch length
    ``L`` (``patch_size=200``, 1 s at 200 Hz), ``P`` non-overlapping temporal
    patches per channel, and token width ``D`` (``embed_dim=768``), tokens are
    ordered in time-major, channel-minor order ``(B, P * C, L)`` and encoded by
    a multi-stage temporal convolution stem followed by bidirectional pre-norm
    Transformer blocks and mean-pooled classification:

    .. code-block:: text

       EEG (B, C, T) -> PatchTokenizer (time-major) -> patches (B, P, C, L)
       -> flatten (B, P * C, L) -> TemporalConv stem -> (B, P * C, D)
       -> + spatial pos_embed(C, D) + temporal time_embed(P, D) -> Dropout
       -> n_layers x PreNormTransformerBlock (bidirectional MHA + GELU FFN)
       -> mean over P * C tokens (B, D) -> fc_norm -> final_layer -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``NeuroLM.patch_tokenizer`` **Time-major patch segmentation**

      *Operations.* Splits each channel into ``P`` non-overlapping patches of
      ``L`` samples via :class:`~braindecode.modules.PatchTokenizer` with
      ``output_order="patch_channel"`` (cropping trailing samples by default,
      matching ``dataset.py`` in [neurolm_code]_).

      *Role.* Produces 1-second per-electrode waveform segments arranged so
      all ``C`` channels of patch ``p`` sit contiguously at indices
      ``p * C .. (p + 1) * C - 1``.

    - ``NeuroLM.temporal_conv`` **Intra-patch temporal convolution stem**

      *Operations.* Reshapes all patches to ``(B, 1, P * C, L)`` and applies
      three ``Conv2d -> GroupNorm -> activation`` stages along the within-patch
      time axis (default kernels ``(15, 3, 3)``, strides ``(8, 1, 1)``, symmetric
      padding ``k // 2``, ``conv_channels=16``, ``conv_groups=4``), permutes the
      ``F`` output frames and ``M`` channels into ``(F * M)`` features per patch
      (``25 * 16 = 400`` at defaults), and projects to ``D`` with
      ``Linear(F * M, D) -> activation``:

      .. math::

         z_{p,c} = \phi\!\left(W_{\mathrm{proj}}\,\mathrm{vec}_{T,C}\!\left(
             \mathrm{ConvStem}(x_{p,c})
         \right) + b_{\mathrm{proj}}\right) \in \mathbb{R}^{D}.

      *Role.* Extracts local morphological features within each 1-second patch
      independently of channel count while decoupling ``embed_dim`` from
      ``patch_size``.

    - ``NeuroLM.pos_embed`` and ``NeuroLM.time_embed`` **Spatial and temporal
      index embeddings**

      *Operations.* Learned lookup tables ``Embedding(max_channels, D)`` and
      ``Embedding(max_time_patches, D)`` added to each token before
      ``NeuroLM.pos_drop``:

      .. math::

         h^{(0)}_{p,c} = \mathrm{Dropout}\!\left(
             z_{p,c} + e^{\mathrm{chan}}_{s(c)} + e^{\mathrm{time}}_{p}
         \right),

      where :math:`s(c)` is the channel's index in
      :data:`NEUROLM_CHANNEL_ORDER`.

      *Role.* Injects electrode identity across variable montages and patch
      order across variable window lengths.

    - ``NeuroLM.encoder`` **Bidirectional pre-norm Transformer stack**

      *Operations.* Stacks ``n_layers`` pre-norm Transformer blocks
      (:class:`~braindecode.modules.PreNormTransformerBlock`) with bias-free
      ``LayerNorm`` (``eps=layer_norm_eps``), multi-head self-attention
      (:class:`~braindecode.modules.TimmAttention`), and a ``mlp_ratio``-expanded
      feed-forward network (:class:`~braindecode.modules.FeedForwardBlock`).
      Residual output projections are rescaled at initialization by
      :math:`1 / \sqrt{2 \ell}` in layer :math:`\ell \in \{1, \dots, n_{\mathrm{layers}}\}`.

      *Role.* Contextualizes every electrode-patch token across all channels
      and time steps in the window.

    - ``NeuroLM.fc_norm`` and ``NeuroLM.final_layer`` **Pooled readout and
      classification head**

      *Operations.* Mean-pools encoder tokens across ``P * C``, applies
      ``LayerNorm(D, eps=fc_norm_eps)`` (with affine weight and bias), and maps
      to ``n_outputs`` via ``Linear(D, n_outputs)`` whose weights and bias are
      scaled by ``head_init_scale``.

      *Role.* Aggregates variable-length token sequences into a fixed-width
      window representation and class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Sub-second waveform structure is captured by the strided
      ``(15, 3, 3)`` convolutional stem within each patch; inter-patch ordering
      up to ``max_time_patches`` patches is encoded by ``time_embed``.
    - **Spatial.** Channel names in ``chs_info`` (with optional clinical
      ``"EEG "`` prefixes and ``"-REF"``/``"-LE"``/``"-AR"`` suffixes stripped)
      are matched case-insensitively against NeuroLM's 139-entry 10-20 / 10-05
      and bipolar table (:data:`NEUROLM_CHANNEL_ORDER`, index ``0`` = ``"FP1"``,
      no ``[CLS]`` offset). Unknown positioned electrodes fall back to their
      nearest ``standard_1005`` site; unnamed inputs without ``chs_info`` use
      sequential indices ``0 .. n_chans - 1``.
    - **Spectral.** No explicit FFT is computed in the encoder; frequency-domain
      alignment enters during VQ pretraining where a separate spectral decoder
      reconstructs one-sided Fourier magnitudes [jiang2025neurolm]_.

    .. rubric:: Additional Mechanisms

    - **Expected input preprocessing.** The reference pipeline band-pass filters
      EEG between 0.1 and 75 Hz, applies a 50 or 60 Hz notch filter, resamples
      to 200 Hz, and divides microvolt signals by 100 (units of ``100 uV``)
      before patching [jiang2025neurolm]_ [neurolm_code]_. No amplitude scaling
      is performed inside ``forward``.
    - **Feature extraction and headless mode.** ``model(x, return_features=True)``
      returns ``{"features": fc_norm(tokens), "embedding": fc_norm(tokens.mean(1)),
      "cls_token": None}``, matching ``return_all_tokens=True`` and
      ``return_all_tokens=False`` in ``NeuralTransformer`` [neurolm_code]_. Build
      with ``n_outputs=None`` for a headless encoder and attach a classifier via
      :meth:`reset_head`.
    - **Reference configuration note.** Although the dataclass ``NTConfig`` in
      ``model_neural_transformer.py`` retains LaBraM's stale ``n_head=10,
      n_embd=400`` defaults, ``TemporalConv`` outputs 768 dimensions and both
      ``train_vq.py`` and ``model_neurolm.py`` instantiate the VQ-aligned
      ``NeuralTransformer`` encoder with ``n_layer=12, n_head=12, n_embd=768,
      out_chans=16, bias=False`` across NeuroLM-B, NeuroLM-L, and NeuroLM-XL
      (where larger LLM backbones project the 768-dim encoder tokens to 1024 or
      1600 externally) [neurolm_code]_. Those active encoder settings are the
      defaults here, and ``embed_dim`` is parameterized directly in the stem's
      linear projection so any width divisible by ``n_heads`` is supported.

    Parameters
    ----------
    patch_size : int, default=200
        Number of time samples per patch (1.0 s at 200 Hz; ``patch_size`` in the
        reference).
    embed_dim : int, default=768
        Transformer token embedding dimension (``n_embd`` in the reference),
        divisible by ``n_heads``.
    n_layers : int, default=12
        Number of pre-norm Transformer encoder blocks (``n_layer`` in the
        reference).
    n_heads : int, default=12
        Number of self-attention heads per block (``n_head`` in the reference).
    mlp_ratio : float, default=4.0
        Expansion factor of the feed-forward hidden dimension relative to
        ``embed_dim`` (fixed to ``4`` in the reference ``MLP``).
    conv_channels : int, default=16
        Output channels of each 2D convolution in the temporal patch stem
        (``out_chans`` in the reference), divisible by ``conv_groups``.
    conv_groups : int, default=4
        Number of groups for each :class:`~torch.nn.GroupNorm` layer in the
        temporal stem (``4`` in the reference ``TemporalConv``).
    conv_kernel_sizes : sequence of int, default=(15, 3, 3)
        Odd temporal kernel sizes of the convolutional stem stages; each stage
        uses symmetric padding ``k // 2``.
    conv_strides : sequence of int, default=(8, 1, 1)
        Temporal strides of the convolutional stem stages, matching the length
        of ``conv_kernel_sizes``.
    bias : bool, default=False
        Whether to include learnable bias parameters in the Transformer linear
        projections and block ``LayerNorm`` layers (``bias`` in the reference).
    drop_prob : float, default=0.0
        Dropout probability applied to summed positional embeddings, attention
        weights, and Transformer sub-layer outputs (``dropout`` in the
        reference).
    activation : type[nn.Module], default=nn.GELU
        Activation module class used in the temporal convolution stem and
        Transformer feed-forward blocks.
    max_channels : int, default=256
        Vocabulary capacity of the spatial electrode embedding table
        ``pos_embed`` (``256`` in the reference).
    max_time_patches : int, default=64
        Maximum number of temporal patches supported by ``time_embed`` (``64``
        in the reference, corresponding to 64 s at 200 Hz).
    layer_norm_eps : float, default=1e-5
        Epsilon of the pre-norm ``LayerNorm`` layers inside each Transformer
        block (``1e-5`` in the reference ``model.py``).
    fc_norm_eps : float, default=1e-6
        Epsilon of the readout ``fc_norm`` layer (``1e-6`` in the reference
        ``NeuralTransformer``).
    init_std : float, default=0.02
        Standard deviation of the truncated-normal initialization for linear
        weights (``0.02`` in the reference).
    head_init_scale : float, default=0.001
        Multiplier applied to ``final_layer`` weights and bias after truncated
        normal initialization (``init_scale`` in the reference).
    on_non_divisible : {"pad", "crop", "error"}, default="crop"
        Policy when the input time length is not a multiple of ``patch_size``:
        drop trailing samples (``"crop"``, matching the reference data loader),
        zero-pad on the right (``"pad"``), or raise a :class:`ValueError`
        (``"error"``).

    References
    ----------
    .. [jiang2025neurolm] Jiang, W.-B., Wang, Y., Lu, B.-L., & Li, D. (2025).
       NeuroLM: A Universal Multi-Task Foundation Model for Bridging the Gap
       between Language and EEG Signals. The Thirteenth International
       Conference on Learning Representations (ICLR 2025).
       https://arxiv.org/abs/2409.00101
    .. [neurolm_code] Jiang, W.-B. (2025). NeuroLM official PyTorch repository.
       https://github.com/935963004/NeuroLM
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
        patch_size: PositiveInt = 200,
        embed_dim: PositiveInt = 768,
        n_layers: PositiveInt = 12,
        n_heads: PositiveInt = 12,
        mlp_ratio: PositiveFloat = 4.0,
        conv_channels: PositiveInt = 16,
        conv_groups: PositiveInt = 4,
        conv_kernel_sizes: Annotated[Sequence[OddInt], Field(min_length=1)] = (
            15,
            3,
            3,
        ),
        conv_strides: Sizes = (8, 1, 1),
        bias: bool = False,
        drop_prob: Probability = 0.0,
        activation: type[nn.Module] = nn.GELU,
        max_channels: PositiveInt = 256,
        max_time_patches: PositiveInt = 64,
        layer_norm_eps: PositiveFloat = 1e-5,
        fc_norm_eps: PositiveFloat = 1e-6,
        init_std: PositiveFloat = 0.02,
        head_init_scale: NonNegativeFloat = 0.001,
        on_non_divisible: Literal["pad", "crop", "error"] = "crop",
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
    ) -> None:
        self.on_non_divisible = on_non_divisible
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

        # Pretraining corpus is resampled to 200 Hz (1-second patches of 200 samples).
        warn_if_sfreq_differs("NeuroLM", self._signal_param("sfreq"), 200.0)
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        check_divisible(conv_channels=conv_channels, conv_groups=conv_groups)
        check_same_length(
            conv_kernel_sizes=conv_kernel_sizes, conv_strides=conv_strides
        )
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )
        ffn_dim = int(round(embed_dim * mlp_ratio))
        if ffn_dim < 1:
            raise ValueError(
                f"embed_dim * mlp_ratio must be at least 1, got {ffn_dim}."
            )

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.mlp_ratio = mlp_ratio
        self.conv_channels = conv_channels
        self.conv_groups = conv_groups
        self.conv_kernel_sizes = tuple(conv_kernel_sizes)
        self.conv_strides = tuple(conv_strides)
        self.bias = bias
        self.drop_prob = drop_prob
        self.activation = activation
        self.max_channels = max_channels
        self.max_time_patches = max_time_patches
        self.layer_norm_eps = layer_norm_eps
        self.fc_norm_eps = fc_norm_eps
        self.init_std = init_std
        self.head_init_scale = head_init_scale

        self._n_times_step = patch_size
        self._min_n_times = 1 if on_non_divisible == "pad" else patch_size

        declared_n_times = self._signal_param("n_times")
        if declared_n_times is not None and declared_n_times >= self._min_n_times:
            n_patches = patch_count(declared_n_times, patch_size, on_non_divisible)
            check_bounds(n_patches=n_patches, max_time_patches=max_time_patches)

        indices = _resolve_neurolm_channels(
            self._signal_param("chs_info"), self.n_chans, max_channels
        )
        self.channel_indices: torch.Tensor
        self.register_buffer(
            "channel_indices",
            torch.tensor(indices, dtype=torch.long),
            persistent=False,
        )

        self.patch_tokenizer = PatchTokenizer(
            patch_size=patch_size,
            n_times=declared_n_times if declared_n_times is not None else patch_size,
            learnable=False,
            on_non_divisible=on_non_divisible,
            output_order="patch_channel",
        )
        self.temporal_conv = _TemporalConv(
            patch_size=patch_size,
            conv_channels=conv_channels,
            conv_groups=conv_groups,
            kernel_sizes=self.conv_kernel_sizes,
            strides=self.conv_strides,
            embed_dim=embed_dim,
            activation=activation,
        )
        self.pos_embed = nn.Embedding(max_channels, embed_dim)
        self.time_embed = nn.Embedding(max_time_patches, embed_dim)
        self.pos_drop = nn.Dropout(p=drop_prob)

        norm_layer = partial(nn.LayerNorm, bias=bias)
        blocks: list[nn.Module] = []
        for _ in range(n_layers):
            attn = TimmAttention(
                dim=embed_dim,
                num_heads=n_heads,
                qkv_bias=bias,
                attn_drop=drop_prob,
                proj_drop=0.0,
            )
            if not bias:
                attn.proj.register_parameter("bias", None)
            ffn = FeedForwardBlock(
                emb_size=embed_dim,
                expansion=1,
                hidden_features=ffn_dim,
                drop_p=0.0,
                activation=activation,
                bias=bias,
            )
            blocks.append(
                PreNormTransformerBlock(
                    dim=embed_dim,
                    attn=attn,
                    ffn=ffn,
                    drop_prob=drop_prob,
                    eps=layer_norm_eps,
                    norm_layer=norm_layer,
                )
            )
        self.encoder = nn.Sequential(*blocks)
        self.fc_norm = nn.LayerNorm(embed_dim, eps=fc_norm_eps)
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)

        self._init_parameters()

    def _init_parameters(self) -> None:
        """Initialize linear, normalization, residual projection, and head weights."""
        linear_init = partial(nn.init.trunc_normal_, std=self.init_std)
        self.apply(partial(init_weights_, weights={nn.Linear: linear_init}))
        for layer_id, block in enumerate(self.encoder):
            rescale_parameter(block[0].fn[1].proj.weight.data, layer_id + 1)
            rescale_parameter(block[1].fn[1][3].weight.data, layer_id + 1)
        if isinstance(self.final_layer, nn.Linear):
            self.final_layer.weight.data.mul_(self.head_init_scale)
            if self.final_layer.bias is not None:
                self.final_layer.bias.data.mul_(self.head_init_scale)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Encode an EEG window into class logits or contextualized token features.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG batch of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            If ``True``, return a dictionary with ``"features"`` of shape
            ``(batch, n_patches * n_chans, embed_dim)``, ``"embedding"`` of
            shape ``(batch, embed_dim)``, and ``"cls_token": None``.

        Returns
        -------
        torch.Tensor or dict
            Class logits of shape ``(batch, n_outputs)``, or the feature
            dictionary when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"NeuroLM expects 3D input (batch, n_chans, n_times), got {x.shape}."
            )
        check_n_chans(x, self.channel_indices.shape[0], "NeuroLM")
        # Segment into time-major patches: (batch, n_patches, n_chans, patch_size).
        patches = self.patch_tokenizer(x)
        batch_size, n_patches, n_chans, patch_len = patches.shape
        if n_patches > self.max_time_patches:
            raise ValueError(
                f"Input produces {n_patches} patches, exceeding "
                f"max_time_patches ({self.max_time_patches})."
            )
        # Flatten patch-channel grid for temporal stem: (batch, n_patches * n_chans, patch_size).
        n_tokens = n_patches * n_chans
        tokens = patches.reshape(batch_size, n_tokens, patch_len)
        # Extract intra-patch temporal features: (batch, n_patches * n_chans, embed_dim).
        tokens = self.temporal_conv(tokens)
        # Reshape to broadcast electrode and patch embeddings: (batch, n_patches, n_chans, embed_dim).
        tokens = tokens.reshape(batch_size, n_patches, n_chans, self.embed_dim)
        # Add spatial electrode embeddings: (batch, n_patches, n_chans, embed_dim).
        tokens = tokens + self.pos_embed(self.channel_indices)
        # Add temporal patch embeddings: (batch, n_patches, n_chans, embed_dim).
        time_indices = torch.arange(n_patches, device=x.device, dtype=torch.long)
        tokens = tokens + self.time_embed(time_indices).unsqueeze(1)
        # Flatten sequence and apply positional dropout: (batch, n_patches * n_chans, embed_dim).
        tokens = self.pos_drop(tokens.reshape(batch_size, n_tokens, self.embed_dim))
        # Contextualize across all patches and channels: (batch, n_patches * n_chans, embed_dim).
        tokens = self.encoder(tokens)
        # Mean-pool tokens and normalize: (batch, embed_dim).
        embedding = self.fc_norm(tokens.mean(dim=1))
        if return_features:
            # Normalize per-token features, matching upstream return_all_tokens=True.
            token_features = self.fc_norm(tokens)
            out: dict[str, torch.Tensor | None] = {
                "features": token_features,
                "embedding": embedding,
                "cls_token": None,
            }
            return out
        # Project pooled representation to class logits: (batch, n_outputs).
        return self.final_layer(embedding)


class _TemporalConv(nn.Module):
    """Multi-stage 2D temporal convolution stem for per-patch EEG embeddings.

    Steps:
    1. Unsqueeze a singleton channel axis: ``(batch, n_tokens, patch_size) ->
       (batch, 1, n_tokens, patch_size)``.
    2. Apply ``Conv2d((1, k), stride=(1, s), padding=(0, k // 2)) -> GroupNorm ->
       activation`` per stage along the within-patch temporal axis.
    3. Permute frames before conv channels ``(batch, n_tokens, n_frames, conv_channels)``
       and flatten to ``(batch, n_tokens, n_frames * conv_channels)``.
    4. Project to ``embed_dim`` with ``Linear -> activation``:
       ``(batch, n_tokens, embed_dim)``.
    """

    def __init__(
        self,
        *,
        patch_size: int,
        conv_channels: int,
        conv_groups: int,
        kernel_sizes: tuple[int, ...],
        strides: tuple[int, ...],
        embed_dim: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        stages: list[nn.Module] = []
        n_frames = patch_size
        for stage_idx, (kernel_size, stride) in enumerate(zip(kernel_sizes, strides)):
            in_channels = 1 if stage_idx == 0 else conv_channels
            padding = kernel_size // 2  # symmetric padding for odd kernel_size
            stages.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        conv_channels,
                        kernel_size=(1, kernel_size),
                        stride=(1, stride),
                        padding=(0, padding),
                    ),
                    nn.GroupNorm(conv_groups, conv_channels),
                    activation(),
                )
            )
            n_frames = (n_frames + 2 * padding - kernel_size) // stride + 1
        self.stages = nn.ModuleList(stages)
        self.proj = nn.Sequential(
            nn.Linear(n_frames * conv_channels, embed_dim),
            activation(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Add singleton input channel for 2D convolution: (batch, 1, n_tokens, patch_size).
        x = x.unsqueeze(1)
        # Apply strided temporal Conv2d + GroupNorm + activation stages: (batch, conv_channels, n_tokens, n_frames).
        for stage in self.stages:
            x = stage(x)
        # Rearrange (B, C, N, F) -> (B, N, F * C) matching upstream rearrange('B C NA T -> B NA (T C)').
        x = x.permute(0, 2, 3, 1).flatten(2)
        # Project flattened temporal features to embed_dim: (batch, n_tokens, embed_dim).
        return self.proj(x)


# NeuroLM's 139-entry channel vocabulary from 935963004/NeuroLM@0cda987
# (dataset.py lines 12-29). Index 0 is "FP1" (no [CLS] token offset); index 136
# is the upstream sequence-padding marker "pad".
NEUROLM_CHANNEL_ORDER: tuple[str, ...] = (
    "FP1",
    "FPZ",
    "FP2",
    "AF9",
    "AF7",
    "AF5",
    "AF3",
    "AF1",
    "AFZ",
    "AF2",
    "AF4",
    "AF6",
    "AF8",
    "AF10",
    "F9",
    "F7",
    "F5",
    "F3",
    "F1",
    "FZ",
    "F2",
    "F4",
    "F6",
    "F8",
    "F10",
    "FT9",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FCZ",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "FT10",
    "T9",
    "T7",
    "C5",
    "C3",
    "C1",
    "CZ",
    "C2",
    "C4",
    "C6",
    "T8",
    "T10",
    "TP9",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPZ",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "TP10",
    "P9",
    "P7",
    "P5",
    "P3",
    "P1",
    "PZ",
    "P2",
    "P4",
    "P6",
    "P8",
    "P10",
    "PO9",
    "PO7",
    "PO5",
    "PO3",
    "PO1",
    "POZ",
    "PO2",
    "PO4",
    "PO6",
    "PO8",
    "PO10",
    "O1",
    "OZ",
    "O2",
    "O9",
    "CB1",
    "CB2",
    "IZ",
    "O10",
    "T3",
    "T5",
    "T4",
    "T6",
    "M1",
    "M2",
    "A1",
    "A2",
    "CFC1",
    "CFC2",
    "CFC3",
    "CFC4",
    "CFC5",
    "CFC6",
    "CFC7",
    "CFC8",
    "CCP1",
    "CCP2",
    "CCP3",
    "CCP4",
    "CCP5",
    "CCP6",
    "CCP7",
    "CCP8",
    "T1",
    "T2",
    "FTT9h",
    "TTP7h",
    "TPP9h",
    "FTT10h",
    "TPP8h",
    "TPP10h",
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
    "pad",
    "I1",
    "I2",
)

_NEUROLM_CHANNEL_TO_INDEX: dict[str, int] = {
    name.upper(): idx
    for idx, name in enumerate(NEUROLM_CHANNEL_ORDER)
    if name.lower() != "pad"
}
_EDF_AFFIX_RE = re.compile(r"^eeg\s+|-(ref|le|ar)$", flags=re.I)


def _lookup_neurolm_name(ch_name: str) -> int | None:
    """Match a channel name against :data:`NEUROLM_CHANNEL_ORDER` case-insensitively."""
    cleaned = ch_name.strip()
    if not cleaned:
        return None
    direct = _NEUROLM_CHANNEL_TO_INDEX.get(cleaned.upper())
    if direct is not None:
        return direct
    stripped = _EDF_AFFIX_RE.sub("", cleaned).strip()
    return _NEUROLM_CHANNEL_TO_INDEX.get(stripped.upper())


def _resolve_neurolm_channels(
    chs_info: list[dict] | None, n_chans: int, max_channels: int
) -> list[int]:
    """Resolve input channel slots in ``[0, max_channels)`` from ``chs_info``."""
    if not chs_info:
        check_bounds(n_chans=n_chans, max_channels=max_channels)
        return list(range(n_chans))

    resolved: list[int | None] = [
        _lookup_neurolm_name(str(ch.get("ch_name", ""))) for ch in chs_info
    ]
    missing_positions = [idx for idx, slot in enumerate(resolved) if slot is None]
    if missing_positions:
        unknown_chs = [chs_info[idx] for idx in missing_positions]
        coord_targets = tuple(
            "" if name.lower() == "pad" else name for name in NEUROLM_CHANNEL_ORDER
        )
        by_pos = (
            resolve_channel_indices(unknown_chs, coord_targets, montage="standard_1005")
            if max_channels >= len(NEUROLM_CHANNEL_ORDER)
            else None
        )
        if by_pos is not None:
            for idx, slot in zip(missing_positions, by_pos):
                resolved[idx] = slot
        else:
            check_bounds(n_chans=n_chans, max_channels=max_channels)
            return list(range(n_chans))

    indices = [int(slot) for slot in resolved if slot is not None]
    if any(slot >= max_channels for slot in indices):
        raise ValueError(
            f"Resolved channel index ({max(indices)}) exceeds max_channels ({max_channels})."
        )
    return indices
