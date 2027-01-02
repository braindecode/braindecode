# Authors: Haoning Wang, Wenchao Yang, Shuai Shen, Yang Li (original implementation)
#          Braindecode developers (adaptation)
#
# License: MIT
#
# Adapted from https://github.com/KAST-BAR/KAST-BAR (MIT License) at commit 53d262c
# (model/model_bth_dual_stream.py, model/model_neural_transformer.py,
# model/model.py, model/standard_1020_chorder.py, dataset_maker/dataset4STARLM.py).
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
    TimmMlp,
)


class KASTBAR(EEGModuleMixin, nn.Module, license="mit"):
    r"""KASTBAR from Wang et al. (2026) [wang2026kastbar]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model` :bdg-dark-line:`Channel`

    :Application: General
    :Modality: EEG
    :Task: Classification,Embedding
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs

    .. figure:: ../_static/model/kastbar_arch.png
       :align: center
       :alt: KASTBAR dual-stream hierarchical attention EEG encoder architecture
       :width: 100%

       Overview of the KAST-BAR Dual-Stream Hierarchical Attention (DSHA) EEG
       encoder and classification head implemented in Braindecode.

    .. versionadded:: 2.2

    KAST-BAR (Knowledge-Anchored Semantically-Dynamic Topology Brain
    Autoregressive Model) is an EEG foundation framework pretrained across 21
    datasets that models non-Euclidean brain topology via a Dual-Stream
    Hierarchical Attention (DSHA) neural encoder [wang2026kastbar]_. This class
    adapts the standalone neural EEG encoder (``NeuralTransformer`` and
    ``BTH_DualStream`` cross-scale dual-stream hierarchy) from the official
    repository (``KAST-BAR/KAST-BAR`` at commit ``53d262c``) [kastbar_code]_
    with a pooled downstream classification head for Braindecode's
    ``(B, C, T) -> (B, n_outputs)`` API. The pretraining vector-quantized
    codebook, raw/spectral reconstruction decoders, KASP/STAR text-refinement
    modules, and autoregressive LLM token decoder (``EEGBARLLM``) belong to
    ``neuroai`` and are outside Braindecode's scope.

    .. rubric:: Architecture Overview

    Given batch size ``B``, ``C`` EEG channels, ``T`` samples, patch length
    ``L`` (``patch_size=200``, 1 s at 200 Hz), ``P`` non-overlapping temporal
    patches per channel, Transformer width ``D`` (``embed_dim=768``), and
    encoder bottleneck width ``D_z`` (``latent_dim=128``), input windows are
    encoded into patch-electrode tokens, scattered onto the canonical
    90-electrode 10-20 topology, aggregated into five nested anatomical scales
    (1, 3, 12, 36, and 90 spatial groups), refined by coupled global-to-local
    and local-to-global cross-scale attention streams, and projected to the
    latent representation before mean-pooled classification:

    .. code-block:: text

       EEG (B, C, T) -> PatchTokenizer (time-major) -> patches (B, P, C, L)
       -> flatten (B, P * C, L) -> temporal_conv -> (B, P * C, D)
       -> + pos_embed(C, D) + time_embed(P, D) -> pos_drop
       -> n_layers x PreNormTransformerBlock -> fc_norm -> (B, P * C, D)
       -> scatter to 90-electrode 10-20 grid (B, P, 90, D)
       -> 5-scale anatomical mean pooling: s1(1), s2(3), s3(12), s4(36), s5(90)
       -> n_fusion_layers x Dual-Stream CrossScaleFusion:
            s1 <- CrossAttn(s1, [s2, s3, s4, s5, s1])
            s5 <- CrossAttn(s5, [s4, s3, s2, s1, s5])
       -> concat [s1, s5] (B, P, 91, D) + residual_scale * mean([s2, s3, s4])
       -> flatten (B, P * 91, D) -> encode_task_layer -> (B, P * 91, D_z)
       -> mean over P * 91 tokens (B, D_z) -> final_layer -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``KASTBAR.patch_tokenizer`` **Time-major patch segmentation**

      *Operations.* Splits each channel into ``P`` non-overlapping patches of
      ``L`` samples via :class:`~braindecode.modules.PatchTokenizer` with
      ``output_order="patch_channel"`` (cropping trailing samples by default,
      matching ``dataset4STARLM.py`` in [kastbar_code]_).

      *Role.* Produces 1-second per-electrode segments in time-major order so
      all ``C`` channels of patch ``p`` occupy indices
      ``p * C .. (p + 1) * C - 1``.

    - ``KASTBAR.temporal_conv`` **Intra-patch temporal convolution stem**

      *Operations.* Reshapes patches to ``(B, 1, P * C, L)``, applies three
      ``Conv2d -> GroupNorm -> activation`` stages along the within-patch time
      axis (default kernels ``(15, 3, 3)``, strides ``(8, 1, 1)``, symmetric
      padding ``k // 2``, ``conv_channels=16``, ``conv_groups=4``), flattens
      output frames before conv channels ``(B, P * C, F * M)`` (``25 * 16 = 400``
      at defaults), and projects to ``D`` with ``Linear(F * M, D) -> activation``.

      *Role.* Extracts sub-second temporal morphology within each patch while
      decoupling ``embed_dim`` from ``patch_size``.

    - ``KASTBAR.pos_embed`` and ``KASTBAR.time_embed`` **Spatial and temporal
      index embeddings**

      *Operations.* Learned lookup tables ``Embedding(max_channels, D)`` and
      ``Embedding(max_time_patches, D)`` summed with patch embeddings before
      ``KASTBAR.pos_drop``:

      .. math::

         h^{(0)}_{p,c} = \mathrm{Dropout}\!\left(
             z_{p,c} + e^{\mathrm{chan}}_{s(c)} + e^{\mathrm{time}}_{p}
         \right),

      where :math:`s(c) \in \{0, \dots, 89\}` is the electrode's canonical slot
      in :data:`KASTBAR_CHANNEL_ORDER`.

      *Role.* Encodes electrode identity across heterogeneous montages and
      temporal patch order across variable window lengths.

    - ``KASTBAR.encoder`` and ``KASTBAR.fc_norm`` **Base spatiotemporal
      Transformer encoder**

      *Operations.* Stacks ``n_layers`` bidirectional pre-norm Transformer
      blocks (:class:`~braindecode.modules.PreNormTransformerBlock`) with
      :class:`~braindecode.modules.TimmAttention` and
      :class:`~braindecode.modules.FeedForwardBlock`, followed by
      ``LayerNorm(D, eps=fc_norm_eps)``. Residual output projections are
      rescaled at initialization by :math:`1 / \sqrt{2 \ell}` in layer
      :math:`\ell \in \{1, \dots, n_{\mathrm{layers}}\}`.

      *Role.* Builds contextualized single-scale patch-electrode features
      before hierarchical spatial aggregation.

    - ``KASTBAR.main_stream_s1_layers`` and ``KASTBAR.main_stream_s5_layers``
      **Dual-Stream Hierarchical Attention (DSHA)**

      *Operations.* Scatters encoded tokens onto the 90-electrode 10-20 grid
      ``(B, P, 90, D)`` (leaving unobserved slots at zero) and computes five
      nested spatial averages :math:`s_1 \dots s_5` with ``(1, 3, 12, 36, 90)``
      groups per patch from :data:`KASTBAR_SCALE_GROUPS`. Across
      ``n_fusion_layers`` pre-norm cross-attention + MLP stages
      (:class:`torch.nn.MultiheadAttention` and
      :class:`~braindecode.modules.TimmMlp`), the global stream :math:`s_1`
      progressively attends over ``s2, s3, s4, s5, s1`` while the local
      electrode stream :math:`s_5` attends over ``s4, s3, s2, s1, s5`` (with
      :math:`s_1` updated first at each step, matching ``dual_stream_forward``
      in [kastbar_code]_):

      .. math::

         y = \mathrm{Concat}(s_1, s_5)
             + \alpha \, \mathrm{Mean}\!\left(
                 \mathrm{Concat}(s_2, s_3, s_4)
               \right) \in \mathbb{R}^{B \times P \times 91 \times D},

      where :math:`\alpha` is ``residual_scale`` (``0.1`` by default).

      *Role.* Couples whole-brain global context with electrode-level local
      dynamics across a five-level anatomical scalp hierarchy.

    - ``KASTBAR.encode_task_layer`` and ``KASTBAR.final_layer`` **Latent
      projection and classification head**

      *Operations.* Projects each of the ``P * 91`` multi-scale tokens through
      ``Linear(D, D) -> Tanh -> Linear(D, D_z)``, mean-pools across all
      ``P * 91`` tokens to ``(B, D_z)``, and maps to ``n_outputs`` via
      ``Linear(D_z, n_outputs)`` scaled by ``head_init_scale``.

      *Role.* Produces the compact multi-scale token representation expected by
      Stage-1 tokenization and aggregates variable-length sequences into class
      logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Local sub-second dynamics are extracted by the strided
      ``(15, 3, 3)`` 2D convolution stem within each patch; inter-patch order
      up to ``max_time_patches`` is encoded by ``time_embed``.
    - **Spatial.** Channel names in ``chs_info`` (stripping optional clinical
      ``"EEG "`` prefixes and ``"-REF"``/``"-LE"``/``"-AR"`` suffixes and
      applying legacy aliases in :data:`KASTBAR_CHANNEL_ALIASES`, such as
      ``T3 -> T7`` and ``M1 -> TP9``) are matched case-insensitively to
      :data:`KASTBAR_CHANNEL_ORDER` (90 electrodes, index ``0`` = ``"AF9"``).
      Unmatched channels with 3D head coordinates fall back to their nearest
      ``standard_1005`` site in the 90-electrode grid; unnamed inputs without
      ``chs_info`` use sequential indices ``0 .. n_chans - 1`` (up to 90).
      Multi-scale grouping pools the 90-electrode grid via exact binary
      membership matrices divided by integer group cardinalities, giving
      identical float64 values to per-group ``mean`` in [kastbar_code]_.
    - **Spectral.** No explicit FFT is computed inside the encoder; spectral
      supervision enters during Stage-1 tokenizer pretraining via a separate
      frequency-amplitude decoder [wang2026kastbar]_.

    .. rubric:: Additional Mechanisms

    - **Expected input preprocessing.** The reference pipeline resamples EEG to
      200 Hz and divides microvolt signals by 100 (units of ``100 uV``) before
      1-second patching [kastbar_code]_. No amplitude scaling is performed
      inside ``forward``.
    - **Feature extraction and headless mode.** ``model(x, return_features=True)``
      returns ``{"features": token_features, "embedding": token_features.mean(1),
      "cls_token": None}``, where ``token_features`` has shape
      ``(batch, n_patches * 91, latent_dim)`` matching the pre-quantizer
      encoder output of ``BTH_DualStream`` [kastbar_code]_. Build with
      ``n_outputs=None`` for a headless encoder and attach a classifier via
      :meth:`reset_head`.
    - **Shared cross-scale fusion weights.** Setting ``share_cross_scale=True``
      (``--dual_shared`` in ``train_DSHA_tokenizer.py``) reuses one
      cross-scale fusion module across all steps of the global ``s1`` stream
      and one across all steps of the local ``s5`` stream.

    Parameters
    ----------
    patch_size : int, default=200
        Number of time samples per patch (1.0 s at 200 Hz; ``patch_size`` in the
        reference).
    embed_dim : int, default=768
        Transformer and dual-stream token dimension (``encoder_config.n_embd``
        in the reference), divisible by ``n_heads``.
    n_layers : int, default=4
        Number of pre-norm Transformer blocks in the base encoder
        (``encoder_config.n_layer`` in ``train_DSHA_tokenizer.py``).
    n_heads : int, default=12
        Number of attention heads in both the base Transformer encoder and
        cross-scale fusion layers (``encoder_config.n_head`` in the reference).
    mlp_ratio : float, default=4.0
        Feed-forward expansion factor in the base Transformer encoder blocks
        (fixed to ``4`` in ``model/model.py``).
    n_fusion_layers : int, default=5
        Number of dual-stream hierarchical cross-scale fusion steps
        (``num_layers`` in ``BTH_DualStream``).
    fusion_mlp_ratio : float, default=4.0
        Feed-forward expansion factor inside each cross-scale fusion module
        (``mlp_ratio`` in ``CrossScaleFusion``).
    share_cross_scale : bool, default=False
        Whether to share one cross-scale fusion module across all steps of each
        stream (``share_cross_scale`` in ``BTH_DualStream``).
    residual_scale : float, default=0.1
        Scalar multiplier on the pooled intermediate-scale residual
        ``mean([s2, s3, s4])`` added to ``concat([s1, s5])`` (``0.1`` in
        ``BTH_DualStream``).
    latent_dim : int, default=128
        Output dimension of ``encode_task_layer`` and pooled embedding width
        (``embed_dim`` in ``BTH_DualStream``).
    conv_channels : int, default=16
        Output channels of each 2D convolution in the temporal stem
        (``out_chans`` in the reference), divisible by ``conv_groups``.
    conv_groups : int, default=4
        Number of groups for each :class:`~torch.nn.GroupNorm` layer in the
        temporal stem (``4`` in ``TemporalConv``).
    conv_kernel_sizes : sequence of int, default=(15, 3, 3)
        Odd temporal kernel sizes of the convolutional stem stages; each stage
        uses symmetric padding ``k // 2``.
    conv_strides : sequence of int, default=(8, 1, 1)
        Temporal strides of the convolutional stem stages, matching the length
        of ``conv_kernel_sizes``.
    bias : bool, default=False
        Whether to include learnable biases in the base Transformer encoder
        linear projections and pre-norm ``LayerNorm`` layers (``bias`` in
        ``encoder_config``).
    drop_prob : float, default=0.0
        Dropout probability in the base encoder positional dropout, attention
        weights, and Transformer sub-layers (``dropout`` in ``encoder_config``).
    cross_scale_drop_prob : float, default=0.1
        Dropout probability in the dual-stream cross-scale attention and MLP
        sub-layers (``dropout`` in ``CrossScaleFusion``).
    activation : type[nn.Module], default=nn.GELU
        Activation module class used in the temporal stem, base Transformer
        feed-forward blocks, and cross-scale fusion MLPs.
    max_channels : int, default=256
        Vocabulary capacity of the spatial electrode embedding table
        ``pos_embed`` (``256`` in ``NeuralTransformer``).
    max_time_patches : int, default=64
        Maximum number of temporal patches supported by ``time_embed`` (``64``
        in ``NeuralTransformer``).
    layer_norm_eps : float, default=1e-5
        Epsilon of the pre-norm ``LayerNorm`` layers in the base encoder and
        cross-scale fusion modules (``1e-5`` in the reference).
    fc_norm_eps : float, default=1e-6
        Epsilon of ``fc_norm`` after the base Transformer encoder (``1e-6`` in
        ``NeuralTransformer``).
    init_std : float, default=0.02
        Standard deviation of the truncated-normal initialization for linear
        and cross-attention projection weights (``0.02`` in the reference).
    head_init_scale : float, default=0.001
        Multiplier applied to ``final_layer`` weights and bias after truncated
        normal initialization (``init_scale`` in ``NeuralTransformer``).
    on_non_divisible : {"pad", "crop", "error"}, default="crop"
        Policy when the input time length is not a multiple of ``patch_size``:
        drop trailing samples (``"crop"``, matching the reference data loader),
        zero-pad on the right (``"pad"``), or raise a :class:`ValueError`
        (``"error"``).

    References
    ----------
    .. [wang2026kastbar] Wang, H., Yang, W., Shen, S., & Li, Y. (2026).
       KAST-BAR: Knowledge-Anchored Semantically-Dynamic Topology Brain
       Autoregressive Modeling for Universal Neural Interpretation.
       International Conference on Machine Learning (ICML 2026).
       https://arxiv.org/abs/2605.13133
    .. [kastbar_code] Wang, H., Yang, W., Shen, S., & Li, Y. (2026).
       KAST-BAR official PyTorch repository.
       https://github.com/KAST-BAR/KAST-BAR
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
        n_layers: PositiveInt = 4,
        n_heads: PositiveInt = 12,
        mlp_ratio: PositiveFloat = 4.0,
        n_fusion_layers: PositiveInt = 5,
        fusion_mlp_ratio: PositiveFloat = 4.0,
        share_cross_scale: bool = False,
        residual_scale: NonNegativeFloat = 0.1,
        latent_dim: PositiveInt = 128,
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
        cross_scale_drop_prob: Probability = 0.1,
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
        warn_if_sfreq_differs("KASTBAR", self._signal_param("sfreq"), 200.0)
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
        fusion_ffn_dim = int(embed_dim * fusion_mlp_ratio)
        if fusion_ffn_dim < 1:
            raise ValueError(
                f"embed_dim * fusion_mlp_ratio must be at least 1, got {fusion_ffn_dim}."
            )

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.mlp_ratio = mlp_ratio
        self.n_fusion_layers = n_fusion_layers
        self.fusion_mlp_ratio = fusion_mlp_ratio
        self.share_cross_scale = share_cross_scale
        self.residual_scale = residual_scale
        self.latent_dim = latent_dim
        self.conv_channels = conv_channels
        self.conv_groups = conv_groups
        self.conv_kernel_sizes = tuple(conv_kernel_sizes)
        self.conv_strides = tuple(conv_strides)
        self.bias = bias
        self.drop_prob = drop_prob
        self.cross_scale_drop_prob = cross_scale_drop_prob
        self.activation = activation
        self.max_channels = max_channels
        self.max_time_patches = max_time_patches
        self.layer_norm_eps = layer_norm_eps
        self.fc_norm_eps = fc_norm_eps
        self.init_std = init_std
        self.head_init_scale = head_init_scale
        self.n_standard_channels = len(KASTBAR_CHANNEL_ORDER)

        self._n_times_step = patch_size
        self._min_n_times = 1 if on_non_divisible == "pad" else patch_size

        declared_n_times = self._signal_param("n_times")
        if declared_n_times is not None:
            n_patches = patch_count(declared_n_times, patch_size, on_non_divisible)
            check_bounds(n_patches=n_patches, max_time_patches=max_time_patches)

        indices = _resolve_kastbar_channels(
            self._signal_param("chs_info"), self.n_chans, max_channels
        )
        self.register_buffer(
            "channel_indices",
            torch.tensor(indices, dtype=torch.long),
            persistent=False,
        )

        # Register exact binary membership masks and integer group counts for scales s2, s3, s4.
        for scale_idx, buffer_suffix in ((1, "s2"), (2, "s3"), (3, "s4")):
            mask_rows, group_counts = _build_scale_pool_tables(
                KASTBAR_SCALE_GROUPS[scale_idx]
            )
            self.register_buffer(
                f"scale_mask_{buffer_suffix}",
                torch.tensor(mask_rows, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                f"scale_count_{buffer_suffix}",
                torch.tensor(group_counts, dtype=torch.float32).view(1, 1, -1, 1),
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

        n_unique_fusion = 1 if share_cross_scale else n_fusion_layers
        self.main_stream_s1_layers = nn.ModuleList(
            [
                _CrossScaleFusion(
                    embed_dim=embed_dim,
                    n_heads=n_heads,
                    mlp_hidden_dim=fusion_ffn_dim,
                    drop_prob=cross_scale_drop_prob,
                    norm_eps=layer_norm_eps,
                    activation=activation,
                )
                for _ in range(n_unique_fusion)
            ]
        )
        self.main_stream_s5_layers = nn.ModuleList(
            [
                _CrossScaleFusion(
                    embed_dim=embed_dim,
                    n_heads=n_heads,
                    mlp_hidden_dim=fusion_ffn_dim,
                    drop_prob=cross_scale_drop_prob,
                    norm_eps=layer_norm_eps,
                    activation=activation,
                )
                for _ in range(n_unique_fusion)
            ]
        )

        self.encode_task_layer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Tanh(),
            nn.Linear(embed_dim, latent_dim),
        )
        self.final_layer = nn.Linear(latent_dim, self.n_outputs)

        self._init_parameters()

    def _init_parameters(self) -> None:
        """Initialize linear, cross-attention, normalization, residual, and head weights."""
        linear_init = partial(nn.init.trunc_normal_, std=self.init_std)
        self.apply(partial(init_weights_, weights={nn.Linear: linear_init}))
        for module in self.modules():
            if isinstance(module, nn.MultiheadAttention):
                if module.in_proj_weight is not None:
                    nn.init.trunc_normal_(module.in_proj_weight, std=self.init_std)
                if module.in_proj_bias is not None:
                    nn.init.zeros_(module.in_proj_bias)
        for layer_id, block in enumerate(self.encoder):
            rescale_parameter(block[0].fn[1].proj.weight.data, layer_id + 1)
            rescale_parameter(block[1].fn[1][3].weight.data, layer_id + 1)
        if isinstance(self.final_layer, nn.Linear):
            self.final_layer.weight.data.mul_(self.head_init_scale)
            if self.final_layer.bias is not None:
                self.final_layer.bias.data.mul_(self.head_init_scale)

    def _fuse_dual_stream(
        self,
        s1: torch.Tensor,
        s2: torch.Tensor,
        s3: torch.Tensor,
        s4: torch.Tensor,
        s5: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run coupled global-to-local (``s1``) and local-to-global (``s5``) cross-scale fusion."""
        if self.share_cross_scale:
            for step in range(self.n_fusion_layers):
                # Global stream s1 attends over s2 -> s3 -> s4 -> s5 -> s1.
                branch_s1 = _select_s1_branch(step, s1, s2, s3, s4, s5)
                for s1_layer in self.main_stream_s1_layers:
                    s1 = s1_layer(s1, branch_s1)
                # Local stream s5 attends over s4 -> s3 -> s2 -> updated s1 -> s5.
                branch_s5 = _select_s5_branch(step, s1, s2, s3, s4, s5)
                for s5_layer in self.main_stream_s5_layers:
                    s5 = s5_layer(s5, branch_s5)
        else:
            for step, (s1_layer, s5_layer) in enumerate(
                zip(self.main_stream_s1_layers, self.main_stream_s5_layers)
            ):
                # Global stream s1 attends over s2 -> s3 -> s4 -> s5 -> s1.
                branch_s1 = _select_s1_branch(step, s1, s2, s3, s4, s5)
                s1 = s1_layer(s1, branch_s1)
                # Local stream s5 attends over s4 -> s3 -> s2 -> updated s1 -> s5.
                branch_s5 = _select_s5_branch(step, s1, s2, s3, s4, s5)
                s5 = s5_layer(s5, branch_s5)
        return s1, s5

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Encode an EEG window with the DSHA encoder into class logits or multi-scale features.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG batch of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            If ``True``, return a dictionary with ``"features"`` of shape
            ``(batch, n_patches * 91, latent_dim)``, ``"embedding"`` of shape
            ``(batch, latent_dim)``, and ``"cls_token": None``.

        Returns
        -------
        torch.Tensor or dict
            Class logits of shape ``(batch, n_outputs)``, or the feature
            dictionary when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"KASTBAR expects 3D input (batch, n_chans, n_times), got {x.ndim}D."
            )
        check_n_chans(x, self.channel_indices.shape[0], "KASTBAR")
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
        # Add spatial electrode and temporal patch embeddings: (batch, n_patches, n_chans, embed_dim).
        tokens = tokens.reshape(batch_size, n_patches, n_chans, self.embed_dim)
        tokens = tokens + self.pos_embed(self.channel_indices)
        time_indices = torch.arange(n_patches, device=x.device, dtype=torch.long)
        tokens = tokens + self.time_embed(time_indices).unsqueeze(1)
        # Flatten sequence and apply positional dropout: (batch, n_patches * n_chans, embed_dim).
        tokens = self.pos_drop(tokens.reshape(batch_size, n_tokens, self.embed_dim))
        # Contextualize tokens with bidirectional base Transformer and fc_norm: (batch, n_tokens, embed_dim).
        tokens = self.fc_norm(self.encoder(tokens))
        # Scatter active electrodes onto canonical 90-channel 10-20 grid: (batch, n_patches, 90, embed_dim).
        tokens_4d = tokens.reshape(batch_size, n_patches, n_chans, self.embed_dim)
        scatter_idx = self.channel_indices.view(1, 1, n_chans, 1).expand(
            batch_size, n_patches, n_chans, self.embed_dim
        )
        grid_4d = tokens_4d.new_zeros(
            (batch_size, n_patches, self.n_standard_channels, self.embed_dim)
        ).scatter(2, scatter_idx, tokens_4d)
        # Pool canonical 90-electrode grid into five nested anatomical scales.
        # s1: (batch, n_patches, embed_dim), s2: (batch, n_patches, 3, embed_dim),
        # s3: (batch, n_patches, 12, embed_dim), s4: (batch, n_patches, 36, embed_dim),
        # s5: (batch, n_patches * 90, embed_dim).
        s1 = grid_4d.mean(dim=2)
        s2_4d = torch.matmul(self.scale_mask_s2, grid_4d) / self.scale_count_s2
        s3_4d = torch.matmul(self.scale_mask_s3, grid_4d) / self.scale_count_s3
        s4_4d = torch.matmul(self.scale_mask_s4, grid_4d) / self.scale_count_s4
        s2 = s2_4d.reshape(batch_size, -1, self.embed_dim)
        s3 = s3_4d.reshape(batch_size, -1, self.embed_dim)
        s4 = s4_4d.reshape(batch_size, -1, self.embed_dim)
        s5 = grid_4d.reshape(batch_size, -1, self.embed_dim)
        # Refine global s1 and local s5 via dual-stream cross-scale attention.
        s1, s5 = self._fuse_dual_stream(s1, s2, s3, s4, s5)
        # Concatenate refined global and local streams: (batch, n_patches, 91, embed_dim).
        s1_4d = s1.reshape(batch_size, n_patches, 1, self.embed_dim)
        s5_4d = s5.reshape(
            batch_size, n_patches, self.n_standard_channels, self.embed_dim
        )
        fused_4d = torch.cat([s1_4d, s5_4d], dim=2)
        # Inject scaled mean residual from intermediate scales s2, s3, s4: (batch, n_patches, 91, embed_dim).
        residual_pooled = torch.cat([s2_4d, s3_4d, s4_4d], dim=2).mean(
            dim=2, keepdim=True
        )
        fused_4d = fused_4d + self.residual_scale * residual_pooled
        # Project multi-scale tokens to latent_dim: (batch, n_patches * 91, latent_dim).
        fused_tokens = fused_4d.reshape(batch_size, -1, self.embed_dim)
        token_features = self.encode_task_layer(fused_tokens)
        # Mean-pool multi-scale token representations: (batch, latent_dim).
        embedding = token_features.mean(dim=1)
        if return_features:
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
        # Rearrange (B, C, NA, T) -> (B, NA, T * C) matching upstream TemporalConv.
        x = x.permute(0, 2, 3, 1).flatten(2)
        # Project flattened temporal features to embed_dim: (batch, n_tokens, embed_dim).
        return self.proj(x)


class _CrossScaleFusion(nn.Module):
    """Pre-norm cross-scale multi-head attention and MLP fusion stage.

    Steps:
    1. Apply ``LayerNorm`` to ``main_stream`` queries: ``(batch, n_q, embed_dim)``.
    2. Cross-attend normalized queries over ``branch_stream`` keys and values
       ``(batch, n_kv, embed_dim)`` with :class:`torch.nn.MultiheadAttention`,
       apply residual dropout, and add to ``main_stream``.
    3. Apply pre-norm ``LayerNorm`` and :class:`~braindecode.modules.TimmMlp`
       with residual addition: ``(batch, n_q, embed_dim)``.
    """

    def __init__(
        self,
        *,
        embed_dim: int,
        n_heads: int,
        mlp_hidden_dim: int,
        drop_prob: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.norm_cross_attn = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.cross_scale_attn = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=drop_prob, batch_first=True
        )
        self.dropout = nn.Dropout(drop_prob)
        self.norm_mlp = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.mlp = TimmMlp(
            in_features=embed_dim,
            hidden_features=mlp_hidden_dim,
            act_layer=activation,
            drop=drop_prob,
        )

    def forward(
        self, main_stream: torch.Tensor, branch_stream: torch.Tensor
    ) -> torch.Tensor:
        # Normalize main-stream queries: (batch, n_q, embed_dim).
        norm_main = self.norm_cross_attn(main_stream)
        # Cross-attend main stream over branch stream keys/values: (batch, n_q, embed_dim).
        cross_attn_out, _ = self.cross_scale_attn(
            norm_main, branch_stream, branch_stream, need_weights=False
        )
        # Residual update after cross-attention: (batch, n_q, embed_dim).
        main_stream = main_stream + self.dropout(cross_attn_out)
        # Pre-norm feed-forward residual update: (batch, n_q, embed_dim).
        return main_stream + self.mlp(self.norm_mlp(main_stream))


def _select_s1_branch(
    step: int,
    s1: torch.Tensor,
    s2: torch.Tensor,
    s3: torch.Tensor,
    s4: torch.Tensor,
    s5: torch.Tensor,
) -> torch.Tensor:
    """Select the key/value scale branch for the global ``s1`` stream at ``step``."""
    if step == 0:
        return s2
    if step == 1:
        return s3
    if step == 2:
        return s4
    if step == 3:
        return s5
    return s1


def _select_s5_branch(
    step: int,
    s1: torch.Tensor,
    s2: torch.Tensor,
    s3: torch.Tensor,
    s4: torch.Tensor,
    s5: torch.Tensor,
) -> torch.Tensor:
    """Select the key/value scale branch for the local ``s5`` stream at ``step``."""
    if step == 0:
        return s4
    if step == 1:
        return s3
    if step == 2:
        return s2
    if step == 3:
        return s1
    return s5


# Canonical 90-electrode 10-20 channel order from KAST-BAR/KAST-BAR@53d262c
# (model/standard_1020_chorder.py, ``standard_1020``).
KASTBAR_CHANNEL_ORDER: tuple[str, ...] = (
    "AF9",
    "AF7",
    "F9",
    "FP1",
    "AF5",
    "AF3",
    "F7",
    "F5",
    "F3",
    "FPZ",
    "AF1",
    "AFZ",
    "AF2",
    "F1",
    "FZ",
    "F2",
    "FP2",
    "AF4",
    "AF6",
    "AF8",
    "AF10",
    "F10",
    "F4",
    "F6",
    "F8",
    "FT9",
    "FT7",
    "A1",
    "T9",
    "T7",
    "TP9",
    "TP7",
    "FC5",
    "FC3",
    "C5",
    "C3",
    "CP5",
    "CP3",
    "FC1",
    "FCZ",
    "FC2",
    "C1",
    "CZ",
    "C2",
    "CP1",
    "CPZ",
    "CP2",
    "FC4",
    "FC6",
    "C4",
    "C6",
    "CP4",
    "CP6",
    "FT8",
    "FT10",
    "T8",
    "T10",
    "A2",
    "TP8",
    "TP10",
    "P9",
    "P7",
    "P5",
    "P3",
    "PO9",
    "PO7",
    "PO5",
    "PO3",
    "P1",
    "PZ",
    "P2",
    "PO1",
    "POZ",
    "PO2",
    "P4",
    "P6",
    "P8",
    "P10",
    "PO4",
    "PO6",
    "PO8",
    "PO10",
    "O9",
    "O1",
    "I1",
    "OZ",
    "IZ",
    "O2",
    "O10",
    "I2",
)

# Legacy/alternate 10-20 electrode name aliases from KAST-BAR/KAST-BAR@53d262c
# (model/standard_1020_chorder.py, ``standard_1020_change``).
KASTBAR_CHANNEL_ALIASES: dict[str, str] = {
    "CB1": "PO7",
    "CB2": "PO8",
    "T1": "T9",
    "T2": "T10",
    "T3": "T7",
    "T4": "T8",
    "T5": "T9",
    "T6": "T10",
    "M1": "TP9",
    "M2": "TP10",
}

# Five-level nested anatomical channel hierarchy from KAST-BAR/KAST-BAR@53d262c
# (model/standard_1020_chorder.py, ``ms_ch_lst`` / ``ms_ch_dict``):
# scale 0: 1 global group (90 chs)
# scale 1: 3 macro-regions (anterior 25, central-temporal 35, posterior 30)
# scale 2: 12 regional clusters
# scale 3: 36 local sub-clusters
# scale 4: 90 individual electrodes
_KASTBAR_TREE: tuple[tuple[tuple[tuple[str, ...], ...], ...], ...] = (
    (
        (("AF9", "AF7", "F9"), ("FP1", "AF5", "AF3"), ("F7", "F5", "F3")),
        (("FPZ", "AF1", "AFZ", "AF2"), ("F1", "FZ", "F2")),
        (("FP2", "AF4", "AF6"), ("AF8", "AF10", "F10"), ("F4", "F6", "F8")),
    ),
    (
        (("FT9", "FT7"), ("A1", "T9", "T7"), ("TP9", "TP7")),
        (("FC5", "FC3"), ("C5", "C3"), ("CP5", "CP3")),
        (("FC1", "FCZ", "FC2"), ("C1", "CZ", "C2"), ("CP1", "CPZ", "CP2")),
        (("FC4", "FC6"), ("C4", "C6"), ("CP4", "CP6")),
        (("FT8", "FT10"), ("T8", "T10", "A2"), ("TP8", "TP10")),
    ),
    (
        (("P9", "P7"), ("P5", "P3"), ("PO9", "PO7"), ("PO5", "PO3")),
        (("P1", "PZ", "P2"), ("PO1", "POZ", "PO2")),
        (("P4", "P6"), ("P8", "P10"), ("PO4", "PO6"), ("PO8", "PO10")),
        (("O9", "O1", "I1"), ("OZ", "IZ"), ("O2", "O10", "I2")),
    ),
)

KASTBAR_SCALE_GROUPS: tuple[tuple[tuple[str, ...], ...], ...] = (
    (KASTBAR_CHANNEL_ORDER,),
    tuple(
        tuple(ch for region in macro for sub in region for ch in sub)
        for macro in _KASTBAR_TREE
    ),
    tuple(
        tuple(ch for sub in region for ch in sub)
        for macro in _KASTBAR_TREE
        for region in macro
    ),
    tuple(sub for macro in _KASTBAR_TREE for region in macro for sub in region),
    tuple((ch,) for ch in KASTBAR_CHANNEL_ORDER),
)

_KASTBAR_CHANNEL_TO_INDEX: dict[str, int] = {
    name.upper(): idx for idx, name in enumerate(KASTBAR_CHANNEL_ORDER)
}
_EDF_AFFIX_RE = re.compile(r"^eeg\s+|-(ref|le|ar)$", flags=re.I)


def _build_scale_pool_tables(
    groups: tuple[tuple[str, ...], ...],
) -> tuple[list[list[float]], list[float]]:
    """Build exact binary membership rows and integer group counts for a spatial scale."""
    n_std = len(KASTBAR_CHANNEL_ORDER)
    mask_rows: list[list[float]] = []
    counts: list[float] = []
    for group in groups:
        row = [0.0] * n_std
        for ch_name in group:
            row[_KASTBAR_CHANNEL_TO_INDEX[ch_name]] = 1.0
        mask_rows.append(row)
        counts.append(float(len(group)))
    return mask_rows, counts


def _lookup_kastbar_name(ch_name: str) -> int | None:
    """Match a channel name against :data:`KASTBAR_CHANNEL_ORDER` and aliases."""
    cleaned = ch_name.strip()
    if not cleaned:
        return None
    upper = cleaned.upper()
    upper = KASTBAR_CHANNEL_ALIASES.get(upper, upper)
    direct = _KASTBAR_CHANNEL_TO_INDEX.get(upper)
    if direct is not None:
        return direct
    stripped = _EDF_AFFIX_RE.sub("", cleaned).strip().upper()
    stripped = KASTBAR_CHANNEL_ALIASES.get(stripped, stripped)
    return _KASTBAR_CHANNEL_TO_INDEX.get(stripped)


def _resolve_kastbar_channels(
    chs_info: list[dict] | None, n_chans: int, max_channels: int
) -> list[int]:
    """Resolve input channel slots in ``[0, min(max_channels, 90))`` from ``chs_info``."""
    slot_limit = min(max_channels, len(KASTBAR_CHANNEL_ORDER))
    if not chs_info:
        check_bounds(n_chans=n_chans, max_channels=slot_limit)
        return list(range(n_chans))

    resolved: list[int | None] = [
        _lookup_kastbar_name(str(ch.get("ch_name", ""))) for ch in chs_info
    ]
    missing_positions = [idx for idx, slot in enumerate(resolved) if slot is None]
    if missing_positions:
        unknown_chs = [chs_info[idx] for idx in missing_positions]
        by_pos = (
            resolve_channel_indices(
                unknown_chs, KASTBAR_CHANNEL_ORDER, montage="standard_1005"
            )
            if max_channels >= len(KASTBAR_CHANNEL_ORDER)
            else None
        )
        if by_pos is not None:
            for idx, slot in zip(missing_positions, by_pos):
                resolved[idx] = slot
        else:
            check_bounds(n_chans=n_chans, max_channels=slot_limit)
            return list(range(n_chans))

    indices = [int(slot) for slot in resolved if slot is not None]
    if any(slot >= max_channels for slot in indices):
        raise ValueError(
            f"Resolved channel index ({max(indices)}) exceeds max_channels ({max_channels})."
        )
    return indices
