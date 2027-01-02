# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""BrainPro process-conditioned EEG foundation model with topographic retrieval."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from functools import lru_cache, partial
from typing import Annotated, Dict, Literal, Optional, Union

import mne
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import Tensor, nn

from braindecode.functional import check_ch_mask
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Fraction,
    OddInt,
    Probability,
    check_bounds,
    check_divisible,
    extract_channel_locations_from_chs_info,
    warn_if_sfreq_differs,
)
from braindecode.modules import PatchTokenizer, PreNormBlock, TimmAttention, TimmMlp
from braindecode.util import resolve_montage_name


class BrainPro(EEGModuleMixin, nn.Module):
    r"""BrainPro from Ding et al. (2025) [ding2025brainpro]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer` :bdg-success:`Convolution` :bdg-dark-line:`Channel`

    :Application: General
    :Modality: EEG
    :Task: Classification, Embedding
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs
    :Example: ``BrainPro(n_chans=22, n_outputs=4, n_times=1000, sfreq=200.0)``

    .. figure:: ../_static/model/brainpro_arch.png
       :align: center
       :alt: BrainPro Architecture
       :width: 720px

    .. versionadded:: 2.2

    Clean-room BSD-3-Clause PyTorch implementation of **BrainPro** (*Process-conditioned
    Pretraining with Topographic Retrieval for Large EEG Models*) from Ding et al.
    (2025) [ding2025brainpro]_.

    BrainPro decouples heterogeneous scalp electrode montages from its transformer
    backbone through a differentiable **Topographic Retrieval** front-end onto a
    universal scalp hemisphere template, tokenizes retrieved traces with a
    multi-scale depthwise-separable temporal stem, and routes token representations
    across a **Shared Universal Encoder** (:math:`\mathcal{E}_S`) in parallel with
    **Process-Conditioned Encoder Branches** (:math:`\{\mathcal{E}_A, \mathcal{E}_M,
    \mathcal{E}_O\}` for Affective, Motor, and Auxiliary/Cognitive neural processes).

    .. rubric:: Architecture Overview

    For a batch of ``B`` windows with ``C`` electrodes at 3-D coordinates
    :math:`P \in \mathbb{R}^{C \times 3}`, ``T`` time samples segmented into ``P_t``
    non-overlapping patches of length ``L`` (``patch_size``, default 1.0 s at 200 Hz),
    ``K`` universal scalp template anchors (``n_template_channels``), ``R`` cortical
    macro-region tokens (``n_regions``), ``M`` parallel process branches
    (``n_process_branches``), and token width ``D`` (``embed_dim``):

    .. code-block:: text

        x (B, C, T) + coords (C, 3) [+ optional ch_mask (B, C)]
          -> topo_retriever: spherical Gaussian / cosine-distance retrieval W_topo (B, K, C)
               -> x_topo (B, K, T)
          -> patch_tokenizer: pad/crop into non-overlapping patches -> (B, P_t, K, L)
          -> temporal_stem: multi-scale depthwise-separable Conv2d + Linear -> (B, P_t, K, D)
          -> + spatial_embed -> cortical-region softmax pooling (K -> R)
               + region_embed + time_embed -> tokens Z (B, P_t * R, D)
          -> parallel encoders:
               shared_encoder(Z)        -> H_S (B, P_t * R, D)
               process_branches[m](Z)   -> H_m (B, P_t * R, D), m = 0..M-1
          -> process_router (or explicit process_id) -> routing weights alpha (B, M)
          -> H_P = sum_m alpha_m H_m -> process_fusion_gate(H_S, H_P) -> H (B, P_t * R, D)
          -> norm -> mean pool -> head_drop -> final_layer -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``BrainPro.topo_retriever`` **(Montage-Agnostic Topographic Retrieval)**

      - *Operations:* Normalizes input electrode coordinates :math:`\hat{p}_c` and
        ``K`` upper-hemisphere Fibonacci template anchors :math:`\hat{u}_k` onto the
        unit sphere and computes row-normalized spherical Gaussian retrieval weights

        .. math::

            W_{\text{topo}}[k, c] =
            \frac{\exp\!\left((\hat{u}_k^\top \hat{p}_c - 1) / \tau\right)}
                 {\sum_{c' \in \mathcal{V}} \exp\!\left((\hat{u}_k^\top \hat{p}_{c'} - 1) / \tau\right)},

        where :math:`\tau = \exp(-\text{log\_precision})` is a learnable bandwidth
        and :math:`\mathcal{V}` is the set of unmasked channels. Applying
        :math:`x_{\text{topo}} = W_{\text{topo}} x` maps arbitrary channel layouts
        into a canonical ``(B, K, T)`` topographic space with exact permutation
        invariance under simultaneous reordering of ``x`` and ``coords``.
      - *Role:* Aligns heterogeneous datasets (varying channel counts, subsets, and
        electrode orderings) onto a shared cortical geometry before temporal encoding.

    - ``BrainPro.patch_tokenizer`` and ``BrainPro.temporal_stem`` **(Multi-Scale Temporal Patch Tokenizer)**

      - *Operations:* :class:`~braindecode.modules.PatchTokenizer` partitions
        ``x_topo`` into ``P_t`` patches of ``patch_size`` samples. Each patch trace
        passes through parallel strided temporal convolutions (one branch per kernel
        in ``temporal_kernel_sizes``) with :class:`torch.nn.GroupNorm`,
        ``activation``, and depthwise-separable refinement, then concatenates scales
        and projects to ``embed_dim``.
      - *Role:* Extracts multi-band morphological waveform features within each
        temporal patch while keeping the time axis unconstrained.

    - ``BrainPro.spatial_embed``, ``BrainPro.region_logits``, ``BrainPro.region_embed``,
      and ``BrainPro.time_embed`` **(Spatial-Region Compression & Positional Embeddings)**

      - *Operations:* Adds learned template-channel embeddings, aggregates ``K``
        template streams into ``n_regions`` macro-region tokens via softmax weights
        over ``region_logits``, and adds learned region and temporal patch embeddings
        (linearly interpolated when ``P_t > max_time_patches``).
      - *Role:* Preserves cortical topography and temporal ordering while bounding
        the self-attention sequence length to ``P_t * n_regions``.

    - ``BrainPro.shared_encoder``, ``BrainPro.process_branches``,
      ``BrainPro.process_router``, and ``BrainPro.process_fusion_gate``
      **(Process-Branched Parallel Encoders)**

      - *Operations:* ``shared_encoder`` stacks ``shared_depth`` shared
        :class:`~braindecode.modules.PreNormBlock` layers built from
        :class:`~braindecode.modules.TimmAttention` and
        :class:`~braindecode.modules.TimmMlp`. In parallel, ``process_branches``
        maintains ``n_process_branches`` specialized stacks of ``branch_depth``
        :class:`~braindecode.modules.PreNormBlock` layers (by default Affective
        :math:`\mathcal{E}_A`, Motor :math:`\mathcal{E}_M`, and Auxiliary/Cognitive
        :math:`\mathcal{E}_O`). A softmax router (or explicit ``process_id`` one-hot
        conditioning) produces weights :math:`\alpha \in \Delta^{M-1}` to aggregate
        branch outputs :math:`H_P = \sum_m \alpha_m H_m`, which are fused with
        :math:`H_S` via a sigmoid gate
        :math:`H = (1 - g) \odot H_S + g \odot H_P`.
      - *Role:* Separates general neural dynamics from neurocognitive process-specific
        representations while supporting both labeled-protocol conditioning and
        automatic soft routing.

    - ``BrainPro.norm``, ``BrainPro.head_drop``, and ``BrainPro.final_layer`` **(Readout Head)**

      - *Operations:* Applies final :class:`torch.nn.LayerNorm`, global mean pooling
        over spatiotemporal tokens, dropout (``drop_prob``), and a single
        :class:`torch.nn.Linear` projection to ``n_outputs``.
      - *Role:* Produces downstream predictions and clean pooled embeddings for
        :meth:`reset_head` and ``return_features=True``.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Non-overlapping ``patch_size`` windows (default 1.0 s at 200 Hz)
      processed by multi-scale strided convolutions plus learned ``time_embed`` with
      automatic interpolation beyond ``max_time_patches`` (``_time_axis = "free"``).
    - **Spatial:** 3-D scalp coordinates from ``chs_info[i]["loc"][:3]``, falling
      back to MNE ``standard_1005`` name lookup (with ``EEG `` prefix, reference
      suffix, legacy 10-20 alias, and bipolar midpoint handling) and deterministic
      upper-hemisphere Fibonacci coordinates when unnamed, driving topographic
      retrieval onto ``n_template_channels`` anchors (``_channel_axis = "free"``).
    - **Spectral:** Implicitly modeled by the parallel multi-scale temporal
      convolutional kernels ``temporal_kernel_sizes`` inside ``temporal_stem``; no
      explicit FFT is performed in ``forward``.

    .. rubric:: Additional Mechanisms

    - **Feature and routing extraction:** ``model(x, return_features=True)`` returns
      ``{"features": features, "cls_token": None, "process_weights": alpha}`` (with
      ``"embedding"`` populated automatically by :class:`EEGModuleMixin`).
    - **Padded batches:** Passing ``ch_mask`` (shape ``(B, C)``) zeroes padded
      electrodes and excludes them from the topographic retrieval softmax so padded
      recordings yield the same outputs as unpadded recordings.
    - **Protocol conditioning:** Passing ``process_id`` (a 0-D or 1-D integer tensor
      of branch indices in ``[0, n_process_branches - 1]``) switches routing from
      learned soft weights to exact one-hot selection of the target process branch.
    - **Shared primitives:** All transformer encoder stages reuse
      :class:`~braindecode.modules.PreNormBlock`,
      :class:`~braindecode.modules.TimmAttention`,
      :class:`~braindecode.modules.TimmMlp`, and
      :class:`~braindecode.modules.PatchTokenizer`.

    Parameters
    ----------
    patch_size : int, default=200
        Number of time samples per temporal patch (1.0 s at 200 Hz).
    embed_dim : int, default=256
        Token and transformer hidden width; must be divisible by ``n_heads``.
    n_heads : int, default=8
        Number of attention heads in ``shared_encoder`` and ``process_branches``.
    shared_depth : int, default=4
        Number of :class:`~braindecode.modules.PreNormBlock` layers in the shared
        universal encoder :math:`\mathcal{E}_S`.
    branch_depth : int, default=2
        Number of :class:`~braindecode.modules.PreNormBlock` layers in each
        process-conditioned branch :math:`\mathcal{E}_m`.
    n_process_branches : int, default=3
        Number of parallel process-conditioned encoder branches (default 3:
        Affective, Motor, and Auxiliary/Cognitive).
    n_template_channels : int, default=32
        Number of canonical upper-hemisphere scalp anchors in the topographic
        retrieval template.
    n_regions : int, default=4
        Number of cortical macro-region tokens produced per temporal patch after
        aggregating ``n_template_channels`` template streams.
    temporal_kernel_sizes : tuple of int, default=(5, 11, 21)
        Odd kernel sizes for the parallel multi-scale temporal convolution stem.
    stem_channels : int, default=8
        Number of output channels per scale branch in ``temporal_stem``; must be
        divisible by ``stem_groups``.
    stem_groups : int, default=4
        Number of groups in the :class:`torch.nn.GroupNorm` layers of
        ``temporal_stem``.
    stem_stride : int, default=10
        Temporal downsampling stride inside each ``patch_size`` patch.
    refine_kernel_size : int, default=3
        Odd kernel size of the depthwise refinement convolution in ``temporal_stem``.
    mlp_ratio : float, default=4.0
        Feed-forward expansion multiplier in each transformer block.
    max_time_patches : int, default=64
        Native length of learned temporal patch embeddings ``time_embed``; longer
        windows smoothly interpolate ``time_embed``.
    topo_temperature : float, default=0.2
        Initial spherical Gaussian temperature :math:`\tau_0` of
        ``topo_retriever`` (learned via ``log_precision``).
    router_temperature : float, default=1.0
        Softmax temperature scaling logits of ``process_router``.
    qkv_bias : bool, default=True
        Enable QKV linear biases in :class:`~braindecode.modules.TimmAttention`.
    drop_prob : float, default=0.1
        Dropout probability applied before ``final_layer`` and on token embeddings.
    attn_drop_prob : float, default=0.0
        Dropout probability inside attention weights and transformer FFNs.
    drop_path_prob : float, default=0.1
        Maximum stochastic-depth rate linearly scheduled across encoder blocks.
    norm_eps : float, default=1e-6
        Numerical epsilon for :class:`torch.nn.LayerNorm` and
        :class:`torch.nn.GroupNorm`.
    topo_eps : float, default=1e-6
        Numerical epsilon for unit-sphere coordinate normalization in
        ``topo_retriever``.
    init_std : float, default=0.02
        Truncated-normal initialization standard deviation for learned embeddings
        and linear weights.
    activation : type[nn.Module], default=nn.GELU
        Activation class used in ``temporal_stem`` and transformer FFNs.
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        Policy for handling window lengths not divisible by ``patch_size``.
    channel_strategy : str, default="native"
        Montage adaptation strategy handled by :class:`EEGModuleMixin`.
    channel_strategy_kwargs : dict or None, default=None
        Optional keyword arguments forwarded to
        :class:`~braindecode.modules.ChannelLayer`.

    References
    ----------
    .. [ding2025brainpro] Ding, Y., Zhang, W., Wang, S., et al. (2025).
       BrainPro: Process-conditioned Pretraining with Topographic Retrieval for
       Large EEG Models. arXiv:2509.22050. https://arxiv.org/abs/2509.22050
    """

    _time_axis = "free"
    _channel_axis = "free"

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
        embed_dim: PositiveInt = 256,
        n_heads: PositiveInt = 8,
        shared_depth: PositiveInt = 4,
        branch_depth: PositiveInt = 2,
        n_process_branches: PositiveInt = 3,
        n_template_channels: PositiveInt = 32,
        n_regions: PositiveInt = 4,
        temporal_kernel_sizes: tuple[OddInt, ...] = (5, 11, 21),
        stem_channels: PositiveInt = 8,
        stem_groups: PositiveInt = 4,
        stem_stride: PositiveInt = 10,
        refine_kernel_size: OddInt = 3,
        mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 4.0,
        max_time_patches: PositiveInt = 64,
        topo_temperature: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 0.2,
        router_temperature: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1.0,
        qkv_bias: bool = True,
        drop_prob: Probability = 0.1,
        attn_drop_prob: Probability = 0.0,
        drop_path_prob: Fraction = 0.1,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        topo_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        init_std: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.02,
        activation: type[nn.Module] = nn.GELU,
        on_non_divisible: Literal["pad", "crop", "error"] = "pad",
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

        # BrainPro pretraining nominal rate is 200 Hz (1.0 s patches of 200 samples).
        warn_if_sfreq_differs("BrainPro", self._sfreq, 200.0)

        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )
        if not temporal_kernel_sizes:
            raise ValueError("temporal_kernel_sizes must contain at least one kernel.")
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        check_divisible(stem_channels=stem_channels, stem_groups=stem_groups)
        check_bounds(stem_stride=stem_stride, patch_size=patch_size)

        mlp_hidden_dim = int(round(embed_dim * mlp_ratio))
        if mlp_hidden_dim < 1:
            raise ValueError(
                f"int(round(embed_dim * mlp_ratio)) must be >= 1, got {mlp_hidden_dim}."
            )

        known_n_times = self._signal_param("n_times")
        if known_n_times is not None and on_non_divisible == "crop":
            check_bounds(patch_size=patch_size, n_times=known_n_times)
        if known_n_times is not None and on_non_divisible == "error":
            if known_n_times % patch_size != 0:
                raise ValueError(
                    f"Time dimension ({known_n_times}) is not divisible by "
                    f"patch_size ({patch_size})."
                )

        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.n_heads = int(n_heads)
        self.shared_depth = int(shared_depth)
        self.branch_depth = int(branch_depth)
        self.n_process_branches = int(n_process_branches)
        self.n_template_channels = int(n_template_channels)
        self.n_regions = int(n_regions)
        self.temporal_kernel_sizes = tuple(int(k) for k in temporal_kernel_sizes)
        self.stem_channels = int(stem_channels)
        self.stem_groups = int(stem_groups)
        self.stem_stride = int(stem_stride)
        self.refine_kernel_size = int(refine_kernel_size)
        self.mlp_ratio = float(mlp_ratio)
        self.max_time_patches = int(max_time_patches)
        self.topo_temperature = float(topo_temperature)
        self.router_temperature = float(router_temperature)
        self.qkv_bias = bool(qkv_bias)
        self.drop_prob = float(drop_prob)
        self.attn_drop_prob = float(attn_drop_prob)
        self.drop_path_prob = float(drop_path_prob)
        self.norm_eps = float(norm_eps)
        self.topo_eps = float(topo_eps)
        self.init_std = float(init_std)
        self.activation = activation
        self.on_non_divisible = on_non_divisible

        # Resolve 3-D scalp coordinates for configured input channels and universal template.
        input_coords_np = _resolve_scalp_coordinates(
            chs_info=self._chs_info,
            n_chans=self.n_chans,
            topo_eps=self.topo_eps,
        )
        template_coords_np = _fibonacci_hemisphere_coords_np(self.n_template_channels)
        self.register_buffer(
            "input_coords",
            torch.tensor(input_coords_np, dtype=torch.float32),
            persistent=False,
        )
        self.topo_retriever = _TopographicRetriever(
            template_coords=template_coords_np,
            topo_temperature=self.topo_temperature,
            topo_eps=self.topo_eps,
        )

        # Non-divisible padding/cropping is applied unconditionally before tokenization
        # so torch.export can trace dynamic window lengths without modulo guards.
        nominal_patches = (
            (known_n_times + self.patch_size - 1) // self.patch_size
            if known_n_times is not None
            else 1
        )
        self.patch_tokenizer = PatchTokenizer(
            patch_size=self.patch_size,
            n_times=nominal_patches * self.patch_size,
            learnable=False,
            on_non_divisible="error",
            output_order="channel_patch",
        )
        self.temporal_stem = _MultiScaleTemporalTokenizer(
            patch_size=self.patch_size,
            n_template_channels=self.n_template_channels,
            embed_dim=self.embed_dim,
            temporal_kernel_sizes=self.temporal_kernel_sizes,
            stem_channels=self.stem_channels,
            stem_groups=self.stem_groups,
            stem_stride=self.stem_stride,
            refine_kernel_size=self.refine_kernel_size,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )

        self.spatial_embed = nn.Parameter(
            torch.zeros(1, 1, self.n_template_channels, self.embed_dim)
        )
        self.region_logits = nn.Parameter(
            torch.zeros(self.n_regions, self.n_template_channels)
        )
        self.region_embed = nn.Parameter(
            torch.zeros(1, 1, self.n_regions, self.embed_dim)
        )
        self.time_embed = nn.Parameter(
            torch.zeros(1, self.max_time_patches, 1, self.embed_dim)
        )
        self.pos_drop = nn.Dropout(p=self.drop_prob)

        norm_layer = partial(nn.LayerNorm, eps=self.norm_eps)
        shared_dpr = [
            self.drop_path_prob * i / max(self.shared_depth - 1, 1)
            for i in range(self.shared_depth)
        ]
        self.shared_encoder = nn.Sequential(
            *[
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
                        hidden_features=mlp_hidden_dim,
                        act_layer=self.activation,
                        drop=self.attn_drop_prob,
                    ),
                    norm_layer=norm_layer,
                    drop_path=shared_dpr[i],
                )
                for i in range(self.shared_depth)
            ]
        )

        branch_dpr = [
            self.drop_path_prob * i / max(self.branch_depth - 1, 1)
            for i in range(self.branch_depth)
        ]
        self.process_branches = nn.ModuleList(
            [
                nn.Sequential(
                    *[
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
                                hidden_features=mlp_hidden_dim,
                                act_layer=self.activation,
                                drop=self.attn_drop_prob,
                            ),
                            norm_layer=norm_layer,
                            drop_path=branch_dpr[i],
                        )
                        for i in range(self.branch_depth)
                    ]
                )
                for _ in range(self.n_process_branches)
            ]
        )

        self.process_router = nn.Sequential(
            nn.LayerNorm(self.embed_dim, eps=self.norm_eps),
            nn.Linear(self.embed_dim, self.n_process_branches),
        )
        self.process_fusion_gate = nn.Linear(self.embed_dim * 2, self.embed_dim)

        self.norm = nn.LayerNorm(self.embed_dim, eps=self.norm_eps)
        self.head_drop = nn.Dropout(p=self.drop_prob)
        self.final_layer = nn.Linear(self.embed_dim, self.n_outputs)

        self._init_parameters()
        if self.on_non_divisible == "error":
            self._n_times_step = self.patch_size
        self._snaps_in_prepare_inputs = "pad_only"
        self._min_n_times = 1 if self.on_non_divisible == "pad" else self.patch_size

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Initialize learned positional/region parameters and linear weights."""
        if self.init_std > 0.0:
            nn.init.trunc_normal_(self.spatial_embed, std=self.init_std)
            nn.init.trunc_normal_(self.region_logits, std=self.init_std)
            nn.init.trunc_normal_(self.region_embed, std=self.init_std)
            nn.init.trunc_normal_(self.time_embed, std=self.init_std)
        else:
            nn.init.zeros_(self.spatial_embed)
            nn.init.zeros_(self.region_logits)
            nn.init.zeros_(self.region_embed)
            nn.init.zeros_(self.time_embed)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if self.init_std > 0.0:
                    nn.init.trunc_normal_(module.weight, std=self.init_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        self.topo_retriever.reset_parameters()

    def forward(
        self,
        x: Tensor,
        return_features: bool = False,
        ch_mask: Optional[Tensor] = None,
        coords: Optional[Tensor] = None,
        process_id: Optional[Tensor] = None,
    ) -> Union[Tensor, Dict[str, Optional[Tensor]]]:
        """Encode EEG windows with topographic retrieval and process-branched encoders.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            If ``True``, return ``{"features": features, "cls_token": None,
            "process_weights": process_weights}`` before ``final_layer``.
        ch_mask : torch.Tensor or None, default=None
            Optional boolean channel validity mask of shape ``(batch, n_chans)``
            where ``True`` marks real electrodes and ``False`` marks padding.
        coords : torch.Tensor or None, default=None
            Optional 3-D electrode coordinates of shape ``(n_chans, 3)`` or
            ``(batch, n_chans, 3)`` overriding the construction-time montage.
        process_id : torch.Tensor or None, default=None
            Optional 0-D or 1-D integer tensor of process branch indices in
            ``[0, n_process_branches - 1]`` for explicit protocol-conditioned
            routing (``0`` = Affective, ``1`` = Motor, ``2`` = Auxiliary/Cognitive).

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Class logits of shape ``(batch, n_outputs)``, or the feature and
            process-routing dictionary when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"BrainPro expects 3-D input (batch, n_chans, n_times), got {x.ndim}-D."
            )
        ch_mask = check_ch_mask(ch_mask, x)
        batch_size, n_in_chans, _ = x.shape

        if ch_mask is not None:
            # Zero out padded channels so NaN padding never enters retrieval: (batch, C, T)
            x = x.masked_fill(~ch_mask.unsqueeze(-1), 0.0)

        # Resolve per-sample 3-D electrode coordinates matching x.dtype: (batch, C, 3)
        if coords is not None:
            if (
                coords.ndim == 2
                and coords.shape[0] == n_in_chans
                and coords.shape[1] == 3
            ):
                ch_coords = (
                    coords.to(device=x.device, dtype=x.dtype)
                    .unsqueeze(0)
                    .expand(batch_size, -1, -1)
                )
            elif (
                coords.ndim == 3
                and coords.shape[0] == batch_size
                and coords.shape[1] == n_in_chans
                and coords.shape[2] == 3
            ):
                ch_coords = coords.to(device=x.device, dtype=x.dtype)
            else:
                raise ValueError(
                    "coords must have shape (n_chans, 3) or (batch, n_chans, 3)."
                )
        elif n_in_chans <= self.input_coords.shape[0]:
            ch_coords = (
                self.input_coords[:n_in_chans]
                .to(device=x.device, dtype=x.dtype)
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )
        else:
            ch_coords = (
                _fibonacci_hemisphere_coords_torch(
                    n_in_chans, device=x.device, dtype=x.dtype
                )
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )

        # Topographic retrieval onto universal scalp template anchors: (batch, K, T)
        x_topo = self.topo_retriever(x, ch_coords, ch_mask)

        # Pad or crop unconditionally to whole patches for dynamic-time export: (batch, K, P_t * L)
        n_times = x_topo.shape[-1]
        if self.on_non_divisible == "pad":
            n_patches_pad = (n_times + self.patch_size - 1) // self.patch_size
            n_pad = n_patches_pad * self.patch_size - n_times
            x_topo = F.pad(x_topo, (0, n_pad))
        elif self.on_non_divisible == "crop":
            n_patches_crop = n_times // self.patch_size
            x_topo = x_topo[..., : n_patches_crop * self.patch_size]

        # Segment template signals into temporal patches: (batch, K, P_t, patch_size)
        patches = self.patch_tokenizer(x_topo)
        n_patches = patches.shape[2]

        # Multi-scale depthwise-separable temporal tokenization: (batch, P_t, K, D)
        patch_tokens = self.temporal_stem(patches) + self.spatial_embed

        # Aggregate K template channels into R cortical macro-region tokens: (batch, P_t, R, D)
        region_weights = F.softmax(self.region_logits, dim=-1)
        region_tokens = torch.matmul(region_weights, patch_tokens)

        # Add learned region and temporal patch embeddings (interpolated beyond max_time_patches)
        if n_patches <= self.max_time_patches:
            time_pos = self.time_embed[:, :n_patches, :, :]
        else:
            time_pos = (
                F.interpolate(
                    self.time_embed.squeeze(2).transpose(1, 2),
                    size=[n_patches],
                    mode="linear",
                    align_corners=False,
                )
                .transpose(1, 2)
                .unsqueeze(2)
            )
        tokens = region_tokens + self.region_embed + time_pos
        # Flatten regions and patches while keeping P_t dynamic for export: (batch, R * P_t, D)
        tokens = self.pos_drop(torch.cat(tokens.unbind(2), dim=1))

        # Run shared universal encoder E_S in parallel with process branches {E_m}: (batch, L, D)
        shared_tokens = self.shared_encoder(tokens)
        branch_outputs: list[Tensor] = []
        for branch in self.process_branches:
            branch_outputs.append(branch(tokens))
        # Stack parallel process branch outputs: (batch, M, L, D)
        stacked_branches = torch.stack(branch_outputs, dim=1)

        # Compute protocol-conditioned or input-conditioned process routing weights: (batch, M)
        if process_id is not None:
            if process_id.ndim == 0:
                pid = process_id.to(device=x.device, dtype=torch.long).expand(
                    batch_size
                )
            elif process_id.ndim == 1 and process_id.shape[0] == batch_size:
                pid = process_id.to(device=x.device, dtype=torch.long)
            else:
                raise ValueError(
                    "process_id must be a 0-D scalar tensor or 1-D tensor of length batch_size."
                )
            if not torch.jit.is_scripting() and not torch.compiler.is_compiling():
                if bool((pid < 0).any()) or bool(
                    (pid >= self.n_process_branches).any()
                ):
                    raise ValueError(
                        f"process_id values must be in [0, {self.n_process_branches - 1}]."
                    )
            process_weights = F.one_hot(pid, num_classes=self.n_process_branches).to(
                dtype=x.dtype
            )
        else:
            shared_summary = shared_tokens.mean(dim=1)
            route_logits = self.process_router(shared_summary) / self.router_temperature
            process_weights = F.softmax(route_logits, dim=-1)

        # Weighted combination across process branches: (batch, L, D)
        routed_tokens = (
            stacked_branches * process_weights.unsqueeze(-1).unsqueeze(-1)
        ).sum(dim=1)

        # Gated fusion of shared representation H_S and process representation H_P: (batch, L, D)
        gate = torch.sigmoid(
            self.process_fusion_gate(torch.cat((shared_tokens, routed_tokens), dim=-1))
        )
        fused = (1.0 - gate) * shared_tokens + gate * routed_tokens

        # Final LayerNorm and global spatiotemporal mean pooling: (batch, D)
        features = self.norm(fused).mean(dim=1)
        if return_features:
            out: Dict[str, Optional[Tensor]] = {
                "features": features,
                "cls_token": None,
                "process_weights": process_weights,
            }
            return out

        # Head dropout and linear classification/regression readout: (batch, n_outputs)
        return self.final_layer(self.head_drop(features))


class _TopographicRetriever(nn.Module):
    """Differentiable spherical Gaussian topographic retrieval front-end.

    Steps:
    1. Unit-normalize input electrode coordinates ``(batch, C, 3)`` and template
       anchor coordinates ``(K, 3)`` on the unit sphere.
    2. Compute pairwise spherical Gaussian logits
       ``(u_k^T p_c - 1) * exp(log_precision)`` of shape ``(batch, K, C)``.
    3. Mask invalid channels (when ``ch_mask`` is provided) and apply softmax
       across input channels ``C`` to form ``W_topo (batch, K, C)``.
    4. Retrieve universal template traces ``bmm(W_topo, x)`` of shape
       ``(batch, K, T)``.
    """

    def __init__(
        self,
        *,
        template_coords: np.ndarray,
        topo_temperature: float,
        topo_eps: float,
    ) -> None:
        super().__init__()
        self.topo_temperature = float(topo_temperature)
        self.topo_eps = float(topo_eps)
        self.register_buffer(
            "template_coords",
            torch.tensor(template_coords, dtype=torch.float32),
            persistent=False,
        )
        self.log_precision = nn.Parameter(
            torch.tensor(math.log(1.0 / self.topo_temperature), dtype=torch.float32)
        )

    def reset_parameters(self) -> None:
        """Restore learnable log-precision to ``log(1 / topo_temperature)``."""
        with torch.no_grad():
            self.log_precision.fill_(math.log(1.0 / self.topo_temperature))

    def forward(
        self,
        x: Tensor,
        coords: Tensor,
        ch_mask: Optional[Tensor] = None,
    ) -> Tensor:
        # Unit-normalize input electrode coordinates: (batch, C, 3)
        in_unit = F.normalize(coords, p=2.0, dim=-1, eps=self.topo_eps)
        # Match template anchor dtype/device and compute cosine similarity: (batch, K, C)
        tmpl = self.template_coords.to(device=x.device, dtype=x.dtype)
        cos_sim = torch.matmul(tmpl.unsqueeze(0), in_unit.transpose(1, 2))
        # Spherical Gaussian kernel logits -(||u - p||^2 / 2) * precision: (batch, K, C)
        precision = torch.exp(self.log_precision).to(dtype=x.dtype)
        logits = (cos_sim - 1.0) * precision
        if ch_mask is not None:
            # Exclude padded electrodes from retrieval softmax: (batch, K, C)
            logits = logits.masked_fill(~ch_mask.unsqueeze(1), float("-inf"))
        weights = F.softmax(logits, dim=-1)
        # Project input EEG onto universal template anchors: (batch, K, T)
        return torch.bmm(weights, x)


class _MultiScaleTemporalTokenizer(nn.Module):
    """Multi-scale depthwise-separable temporal convolutional patch tokenizer.

    Steps:
    1. Stack channel and patch dimensions of ``(batch, K, P_t, patch_size)``
       via ``unbind(1)`` into ``(batch, 1, K * P_t, patch_size)`` so ``P_t``
       stays dynamic under ``torch.export``.
    2. Apply one strided 2-D temporal convolution + GroupNorm + activation +
       depthwise-separable refinement branch per kernel in
       ``temporal_kernel_sizes``: each ``(batch, stem_channels, K * P_t, n_frames)``.
    3. Concatenate scales, flatten ``(n_scales * stem_channels * n_frames)``,
       project via Linear + LayerNorm, and restore ``(batch, P_t, K, embed_dim)``.
    """

    def __init__(
        self,
        *,
        patch_size: int,
        n_template_channels: int,
        embed_dim: int,
        temporal_kernel_sizes: Sequence[int],
        stem_channels: int,
        stem_groups: int,
        stem_stride: int,
        refine_kernel_size: int,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.n_template_channels = n_template_channels
        self.embed_dim = embed_dim
        # Closed-form output frame count for odd same-padded strided Conv2d:
        # floor((L + 2*(k//2) - k) / stride) + 1 = floor((L - 1) / stride) + 1.
        n_frames = (patch_size - 1) // stem_stride + 1
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        1,
                        stem_channels,
                        kernel_size=(1, k),
                        stride=(1, stem_stride),
                        padding=(0, k // 2),
                    ),
                    nn.GroupNorm(stem_groups, stem_channels, eps=norm_eps),
                    activation(),
                    nn.Conv2d(
                        stem_channels,
                        stem_channels,
                        kernel_size=(1, refine_kernel_size),
                        padding=(0, refine_kernel_size // 2),
                        groups=stem_channels,
                    ),
                    nn.Conv2d(stem_channels, stem_channels, kernel_size=(1, 1)),
                    nn.GroupNorm(stem_groups, stem_channels, eps=norm_eps),
                    activation(),
                )
                for k in temporal_kernel_sizes
            ]
        )
        in_features = len(temporal_kernel_sizes) * stem_channels * n_frames
        self.proj = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.LayerNorm(embed_dim, eps=norm_eps),
        )

    def forward(self, patches: Tensor) -> Tensor:
        # Stack template and patch axes while keeping P_t dynamic: (batch, 1, K * P_t, L)
        flat = torch.cat(patches.unbind(1), dim=1).unsqueeze(1)
        # Apply parallel multi-scale temporal branches and concatenate: (batch, S * C_stem, K * P_t, F)
        scale_feats: list[Tensor] = []
        for branch in self.branches:
            scale_feats.append(branch(flat))
        merged = torch.cat(scale_feats, dim=1).permute(0, 2, 1, 3).flatten(2)
        # Project to embed_dim and unstack K static template channels: (batch, P_t, K, D)
        projected = self.proj(merged)
        return torch.stack(projected.chunk(self.n_template_channels, dim=1), dim=2)


# Legacy 10-20 to 10-10 electrode name aliases used during MNE standard_1005 lookup.
_LEGACY_CHANNEL_ALIASES: dict[str, str] = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}


def _fibonacci_hemisphere_coords_np(n_points: int) -> np.ndarray:
    """Return deterministic unit-hemisphere Fibonacci lattice coordinates ``(n_points, 3)``."""
    idx = np.arange(n_points, dtype=np.float64)
    z = (idx + 0.5) / float(n_points)
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    theta = idx * golden_angle
    return np.stack((r * np.cos(theta), r * np.sin(theta), z), axis=-1).astype(
        np.float32
    )


def _fibonacci_hemisphere_coords_torch(
    n_points: int, device: torch.device, dtype: torch.dtype
) -> Tensor:
    """Return deterministic unit-hemisphere Fibonacci lattice coordinates ``(n_points, 3)``."""
    idx = torch.arange(n_points, device=device, dtype=dtype)
    z = (idx + 0.5) / float(n_points)
    r = torch.sqrt((1.0 - z * z).clamp(min=0.0))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    theta = idx * golden_angle
    return torch.stack((r * torch.cos(theta), r * torch.sin(theta), z), dim=-1)


@lru_cache(maxsize=1)
def _standard_1005_positions() -> dict[str, np.ndarray]:
    """Cached upper-case ``standard_1005`` head-frame 3-D positions from MNE."""
    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    montage.apply_trans(mne.channels.compute_native_head_t(montage))
    return {
        name.upper(): np.asarray(pos, dtype=np.float64)
        for name, pos in montage.get_positions()["ch_pos"].items()
    }


def _lookup_standard_1005_coord(
    label: str, table: dict[str, np.ndarray]
) -> np.ndarray | None:
    """Resolve an electrode label (handling prefix, suffix, alias, and bipolar A-B)."""
    clean = re.sub(r"^EEG[\s:_-]*", "", label.strip().upper())
    clean = re.sub(r"-(REF|LE|AR)$", "", clean)
    if clean in table:
        return table[clean]
    alias = _LEGACY_CHANNEL_ALIASES.get(clean)
    if alias is not None and alias in table:
        return table[alias]
    if "-" in clean:
        parts = clean.split("-", 1)
        left = table.get(_LEGACY_CHANNEL_ALIASES.get(parts[0], parts[0]))
        right = table.get(_LEGACY_CHANNEL_ALIASES.get(parts[1], parts[1]))
        if left is not None and right is not None:
            return 0.5 * (left + right)
    return None


def _resolve_scalp_coordinates(
    *,
    chs_info: list[dict] | None,
    n_chans: int,
    topo_eps: float,
) -> np.ndarray:
    """Resolve unit-sphere 3-D scalp coordinates ``(n_chans, 3)`` from ``chs_info``."""
    fallback = _fibonacci_hemisphere_coords_np(n_chans).astype(np.float64)
    if chs_info is None:
        return fallback.astype(np.float32)

    raw_locs = extract_channel_locations_from_chs_info(
        chs_info, num_channels=n_chans, fill_missing=True
    )
    mne_table: dict[str, np.ndarray] | None = None
    resolved = np.empty((n_chans, 3), dtype=np.float64)
    for idx in range(n_chans):
        coord: np.ndarray | None = None
        if raw_locs is not None and idx < len(raw_locs):
            xyz = np.asarray(raw_locs[idx], dtype=np.float64)
            if np.isfinite(xyz).all() and float(np.linalg.norm(xyz)) > topo_eps:
                coord = xyz
        if coord is None and idx < len(chs_info) and isinstance(chs_info[idx], dict):
            raw_name = str(chs_info[idx].get("ch_name", ""))
            if raw_name:
                if mne_table is None:
                    mne_table = _standard_1005_positions()
                coord = _lookup_standard_1005_coord(raw_name, mne_table)
        if coord is None:
            coord = fallback[idx]
        norm = max(float(np.linalg.norm(coord)), topo_eps)
        resolved[idx] = coord / norm
    return resolved.astype(np.float32)
