# Authors: Zhige Chen and the HEAR authors (original implementation)
#          Braindecode developers (adaptation)
#
# License: MIT
# Reference: OrangeP0P/HEAR at commit e5a685c and OrangeP0P/eeg-arena (models/HEAR).
from __future__ import annotations

import math
from typing import Annotated, Literal

import mne
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from torch import Tensor, nn

from braindecode.functional import check_n_chans, patch_count
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Fraction,
    OddInt,
    Probability,
    check_divisible,
    extract_channel_locations_from_chs_info,
    warn_if_sfreq_differs,
)
from braindecode.modules import DropPath, PatchTokenizer
from braindecode.util import resolve_montage_name


class HEAR(EEGModuleMixin, nn.Module, license="mit"):
    r"""HEAR from Chen et al. (2025/2026) [hear]_.

    :bdg-danger:`Foundation Model` :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    :Application: General
    :Modality: EEG
    :Task: Prediction, Embedding
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs

    .. figure:: ../_static/model/hear_arch.png
       :align: center
       :alt: HEAR architecture
       :width: 100%

       Overview of HEAR: heterogeneous electrode coordinate mapping, three-stage
       temporal convolutional patch stem, 3-D coordinate spatial MLP embedding,
       temporal-slice multi-head channel attention across available electrodes,
       and a spatially guided Transformer biased by pairwise 3-D coordinate
       differences. Reproduced from [hear_code]_ (MIT).

    .. versionadded:: 2.2

    **Heterogeneous Electrode Adaptive Representation** (HEAR) is an EEG
    foundation model pretrained on 8,782 hours of heterogeneous EEG spanning
    more than 150 electrode layouts [hear]_. This class implements the
    downstream encoder and classifier matching ``NeuralTransformer`` and
    ``Model`` in [hear_code]_ (commit ``e5a685c``) and ``OrangeP0P/eeg-arena``
    (``models/HEAR``), preserving the encoder submodule names (``cls_token``,
    ``time_embed``, ``patch_embed``, ``spatial_encoder``, ``elec_mha``,
    ``spatial_bias_mlp``, ``blocks``, ``norm``, ``fc_norm``) of the Base
    (``depth=6, num_heads=4, layer_scale_init_value=0.1``) and Large
    (``depth=12, num_heads=8, layer_scale_init_value=1e-4``) configurations.
    Inputs are expected at **200 Hz** (1.0 s patches of ``patch_size=200``
    samples).

    .. rubric:: Architecture Overview

    For batch size ``B``, ``C`` channels with 3-D scalp coordinates
    :math:`P \in \mathbb{R}^{C \times 3}`, ``T`` samples segmented into ``W``
    non-overlapping patches of length ``L`` (``patch_size``), and derived token
    width ``D = n_frames * conv_channels`` (``25 * 8 = 200`` by default):

    .. code-block:: text

       x (B, C, T)
       -> patch_tokenizer: split/pad/crop into patches             -> (B, C, W, L)
       -> patch_embed: 3x (Conv2d -> GroupNorm -> GELU)            -> (B, C * W, D)
       -> prepend cls_token + spatial_encoder(coords) + time_embed -> (B, 1 + C * W, D)
       -> elec_mha: temporal-slice channel attention per patch     -> (B, 1 + C * W, D)
       -> blocks: depth x spatially guided pre-norm Transformer
          with pairwise 3-D relative bias spatial_bias_mlp         -> (B, 1 + C * W, D)
       -> mean-pool patch tokens -> fc_norm (or cls_token)         -> (B, D)
       -> head_mlp -> final_layer: Linear(D, n_outputs)            -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``HEAR.patch_tokenizer`` and ``HEAR.patch_embed`` **Temporal convolutional patch stem**

      *Operations.* Segments each electrode trace into ``W`` non-overlapping
      patches of ``L`` samples, stacks ``C * W`` patches onto the height axis of
      a 4-D tensor ``(B, 1, C * W, L)``, and applies one strided temporal
      convolution ``Conv2d(1, conv_channels, (1, stem_kernel_size), stride=(1, stem_stride))``
      followed by two unit-stride ``(1, refine_kernel_size)`` convolutions, each
      paired with ``GroupNorm(conv_groups, conv_channels)`` and ``activation``
      (GELU), flattening the ``n_frames`` temporal steps and ``conv_channels``
      filters into ``D = n_frames * conv_channels``.

      *Role.* Extracts local morphological waveform features per electrode
      patch while normalizing filter groups jointly across all channel-time
      tokens of each recording window.

    - ``HEAR.spatial_encoder`` and ``HEAR.time_embed`` **Coordinate and temporal embeddings**

      *Operations.* Maps 3-D electrode coordinates :math:`p_c \in \mathbb{R}^3`
      through a two-layer MLP ``Linear(3, spatial_embed_hidden_dim) -> ReLU -> Linear(..., D)``
      broadcast across time patches, adds learned temporal patch embeddings
      ``time_embed[:, :W]`` broadcast across channels, prepends ``cls_token``
      (receiving zero spatial/temporal offset), and applies ``pos_drop``.

      *Role.* Anchors tokens continuously in 3-D physical electrode space so
      unseen montages receive smooth geometric representations without a fixed
      channel index table.

    - ``HEAR.elec_mha`` and ``HEAR.spatial_bias_mlp`` **Temporal-slice channel mixing & pairwise spatial bias**

      *Operations.* Reshapes patch tokens into ``B * W`` per-slice sequences of
      length ``C`` and runs multi-head self-attention ``elec_mha`` across the
      ``C`` available electrodes within each time slice. In parallel, maps all
      pairwise 3-D coordinate differences :math:`\Delta p_{ij} = p_i - p_j \in \mathbb{R}^3`
      through ``spatial_bias_mlp`` to form per-head attention biases
      :math:`B_{\mathrm{rel}} \in \mathbb{R}^{H \times (1 + CW) \times (1 + CW)}`
      (zero on ``cls_token`` rows and columns).

      *Role.* Exchanges instantaneous cross-channel information per time slice
      and guides subsequent global self-attention by physical inter-electrode
      vector displacement.

    - ``HEAR.blocks`` **Spatially guided Transformer encoder**

      *Operations.* Stacks ``depth`` pre-LayerNorm Transformer blocks with
      per-head query/key ``LayerNorm``, additive :math:`B_{\mathrm{rel}}`
      before softmax, GELU feed-forward network, CaiT per-feature layer-scale
      parameters ``gamma_1, gamma_2``, and linearly increasing
      :class:`~braindecode.modules.DropPath`.

      *Role.* Models joint spatio-temporal dependencies across the full
      window.

    - ``HEAR.head_mlp`` and ``HEAR.final_layer`` **Downstream readout**

      *Operations.* Mean-pools contextualized patch tokens through ``fc_norm``
      (or reads ``norm(x)[:, 0]`` when ``use_mean_pooling=False``), applies a
      two-layer ELU bottleneck MLP ``head_mlp`` (when ``head_expansion > 0``),
      and projects to ``n_outputs`` via ``final_layer``.

      *Role.* Maps the 200-D window representation to downstream targets while
      keeping ``final_layer`` a single ``Linear`` module for :meth:`reset_head`.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** ``patch_size``-sample patches (1.0 s at 200 Hz) encoded by
      a strided three-layer convolutional stem plus learned ``time_embed`` up
      to ``max_time_patches`` patches.
    - **Spatial.** Continuous 3-D coordinates resolved from ``chs_info[i]["loc"][:3]``
      (falling back to HEAR's 108-electrode ``standard_1020`` coordinate table
      and MNE's ``standard_1005`` head-frame montage in ``"heterogeneous"``
      mode, or exclusively HEAR's 108-electrode table in ``"standard_1020"``
      mode) drive both additive ``spatial_encoder`` tokens and pairwise
      ``spatial_bias_mlp`` attention biases.
    - **Spectral.** Implicit in the multi-layer convolutional stem; no explicit
      Fourier transform is computed in ``forward``.

    .. rubric:: Additional Mechanisms

    - **Feature extraction.** ``model(x, return_features=True)`` returns
      ``{"features": pooled, "cls_token": cls_token, "tokens": patch_tokens}``
      prior to ``head_mlp`` and ``final_layer``, matching ``extract_features``
      in ``OrangeP0P/eeg-arena``.
    - **Non-divisible windows.** Controlled by ``on_non_divisible``
      (``"pad"`` default right zero-pads, ``"crop"`` drops trailing samples,
      ``"error"`` requires an exact multiple of ``patch_size``).

    Parameters
    ----------
    patch_size : int, default=200
        Number of time samples per patch (1.0 s at 200 Hz).
    conv_channels : int, default=8
        Output channels of each convolution in ``patch_embed`` (``out_chans``
        in [hear_code]_). Together with ``patch_size``, ``stem_kernel_size``,
        and ``stem_stride``, determines ``embed_dim = n_frames * conv_channels``
        (``200`` by default).
    conv_groups : int, default=4
        Number of groups in the three ``GroupNorm`` layers of ``patch_embed``.
    stem_kernel_size : int, default=15
        Odd temporal kernel size of the first strided convolution in
        ``patch_embed``.
    stem_stride : int, default=8
        Temporal stride of the first convolution in ``patch_embed``.
    refine_kernel_size : int, default=3
        Odd temporal kernel size of the second and third convolutions in
        ``patch_embed``.
    depth : int, default=6
        Number of spatially guided Transformer blocks (``6`` for HEAR-Base,
        ``12`` for HEAR-Large).
    num_heads : int, default=4
        Number of attention heads in ``elec_mha`` and each Transformer block
        (``4`` for HEAR-Base, ``8`` for HEAR-Large); must divide derived
        ``embed_dim``.
    mlp_ratio : float, default=4.0
        Expansion factor of each Transformer block's feed-forward hidden width.
    qkv_bias : bool, default=True
        If ``True``, learn separate ``q_bias`` and ``v_bias`` vectors on the
        bias-free ``qkv`` projection (as in BEiT and ``HEARConfig``).
    use_qk_norm : bool, default=True
        If ``True``, apply per-head ``LayerNorm`` to queries and keys.
    use_abs_pos_emb : bool, default=True
        If ``True``, add 3-D coordinate embeddings from ``spatial_encoder``.
    use_rel_pos_bias : bool, default=True
        If ``True``, run temporal-slice ``elec_mha`` and add pairwise 3-D
        relative spatial biases from ``spatial_bias_mlp`` in every block.
    use_mean_pooling : bool, default=True
        If ``True``, mean-pool patch tokens through ``fc_norm``; if ``False``,
        apply ``norm`` and read out the prepended ``cls_token``.
    spatial_embed_hidden_dim : int, default=64
        Hidden width of the 3-D coordinate MLP ``spatial_encoder``.
    spatial_bias_hidden_dim : int or None, default=None
        Hidden width of ``spatial_bias_mlp``; defaults to ``embed_dim // 2``.
    max_time_patches : int, default=128
        Maximum number of temporal patches allocated in ``time_embed``.
    head_expansion : int, default=4
        Expansion factor of the two-layer ELU bottleneck ``head_mlp`` before
        ``final_layer`` (``4`` in ``OrangeP0P/eeg-arena``; ``0`` bypasses
        ``head_mlp``).
    drop_prob : float, default=0.5
        Dropout probability in ``head_mlp`` (``dropout`` in ``HEARConfig``;
        applied before ``final_layer`` when ``head_expansion == 0``).
    pos_drop_prob : float, default=0.0
        Dropout probability on token embeddings and block feed-forward/output
        projections (``drop_rate`` in ``HEARConfig``).
    attn_drop_prob : float, default=0.0
        Dropout probability on Transformer attention weights
        (``attn_drop_rate`` in ``HEARConfig``).
    drop_path_prob : float, default=0.1
        Maximum stochastic-depth rate across ``blocks``
        (``drop_path_rate`` in ``HEARConfig``).
    layer_scale_init_value : float, default=0.1
        Initial value of ``gamma_1`` and ``gamma_2`` layer-scale vectors
        (``0.1`` for HEAR-Base, ``1e-4`` for HEAR-Large; ``0.0`` disables
        layer scale).
    layer_norm_eps : float, default=1e-6
        Epsilon of all ``LayerNorm`` layers.
    group_norm_eps : float, default=1e-5
        Epsilon of all ``GroupNorm`` layers in ``patch_embed``.
    init_std : float, default=0.02
        Truncated-normal standard deviation for weight initialization.
    head_init_scale : float, default=0.001
        Multiplicative scale applied to ``final_layer`` weights and biases at
        initialization when ``head_expansion == 0`` (``init_scale`` in
        [hear_code]_).
    activation : type of nn.Module, default=nn.GELU
        Activation class in ``patch_embed`` and Transformer MLPs.
    spatial_activation : type of nn.Module, default=nn.ReLU
        Activation class in ``spatial_encoder`` and ``spatial_bias_mlp``.
    head_activation : type of nn.Module, default=nn.ELU
        Activation class in ``head_mlp``.
    channel_mode : {"heterogeneous", "standard_1020"}, default="heterogeneous"
        Electrode coordinate resolution policy (``hear_channel_mode`` in
        ``HEARConfig``).
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How ``patch_tokenizer`` handles window lengths not divisible by
        ``patch_size``.
    channel_strategy : str, default="native"
        How another input montage is mapped onto ``chs_info``; see
        :class:`~braindecode.models.EEGModuleMixin`.
    channel_strategy_kwargs : dict or None, default=None
        Optional keyword arguments forwarded to
        :class:`~braindecode.modules.ChannelLayer`.

    References
    ----------
    .. [hear] Z. Chen, C. Qin, W. You, R. Liu, C. Chu, R. Yang, K. C. Tan,
       and J. Wu (2025). HEAR: An EEG Foundation Model with Heterogeneous
       Electrode Adaptive Representation. arXiv:2510.12515
       (ICLR 2026). https://arxiv.org/abs/2510.12515
    .. [hear_code] Z. Chen et al. HEAR official repository and checkpoints
       (MIT License). https://github.com/OrangeP0P/HEAR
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
        conv_channels: PositiveInt = 8,
        conv_groups: PositiveInt = 4,
        stem_kernel_size: OddInt = 15,
        stem_stride: PositiveInt = 8,
        refine_kernel_size: OddInt = 3,
        depth: PositiveInt = 6,
        num_heads: PositiveInt = 4,
        mlp_ratio: PositiveFloat = 4.0,
        qkv_bias: bool = True,
        use_qk_norm: bool = True,
        use_abs_pos_emb: bool = True,
        use_rel_pos_bias: bool = True,
        use_mean_pooling: bool = True,
        spatial_embed_hidden_dim: PositiveInt = 64,
        spatial_bias_hidden_dim: PositiveInt | None = None,
        max_time_patches: PositiveInt = 128,
        head_expansion: NonNegativeInt = 4,
        drop_prob: Probability = 0.5,
        pos_drop_prob: Probability = 0.0,
        attn_drop_prob: Probability = 0.0,
        drop_path_prob: Fraction = 0.1,
        layer_scale_init_value: NonNegativeFloat = 0.1,
        layer_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        group_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        init_std: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 0.02,
        head_init_scale: NonNegativeFloat = 0.001,
        activation: type[nn.Module] = nn.GELU,
        spatial_activation: type[nn.Module] = nn.ReLU,
        head_activation: type[nn.Module] = nn.ELU,
        channel_mode: Literal["heterogeneous", "standard_1020"] = "heterogeneous",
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

        warn_if_sfreq_differs("HEAR", self._sfreq, 200.0)

        for param_name, act_cls in (
            ("activation", activation),
            ("spatial_activation", spatial_activation),
            ("head_activation", head_activation),
        ):
            if not isinstance(act_cls, type) or not issubclass(act_cls, nn.Module):
                raise ValueError(
                    f"{param_name} must be an nn.Module class, got {act_cls!r}."
                )

        check_divisible(conv_channels=conv_channels, conv_groups=conv_groups)
        # First temporal conv output length per patch: (L + 2*(k//2) - k) // stride + 1.
        n_frames = (
            patch_size + 2 * (stem_kernel_size // 2) - stem_kernel_size
        ) // stem_stride + 1
        if n_frames < 1:
            raise ValueError(
                f"patch_size={patch_size} produces {n_frames} temporal frames for "
                f"stem_kernel_size={stem_kernel_size}, stem_stride={stem_stride}; need >= 1."
            )
        embed_dim = n_frames * conv_channels
        check_divisible(embed_dim=embed_dim, num_heads=num_heads)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        if mlp_hidden_dim < 1:
            raise ValueError(
                f"int(embed_dim * mlp_ratio) must be >= 1, got {mlp_hidden_dim} "
                f"for embed_dim={embed_dim}, mlp_ratio={mlp_ratio}."
            )
        resolved_bias_hidden = (
            max(1, embed_dim // 2)
            if spatial_bias_hidden_dim is None
            else spatial_bias_hidden_dim
        )

        known_n_times = self._signal_param("n_times")
        if known_n_times is not None:
            nominal_patches = patch_count(known_n_times, patch_size, on_non_divisible)
            if nominal_patches > max_time_patches:
                raise ValueError(
                    f"Window of n_times={known_n_times} produces {nominal_patches} "
                    f"patches of size {patch_size}, exceeding max_time_patches={max_time_patches}."
                )

        coords = _resolve_hear_coordinates(
            self._chs_info,
            n_chans=self.n_chans,
            explicit_chs_info=self._chs_info is not None,
            channel_mode=channel_mode,
        )

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.max_time_patches = max_time_patches
        self.use_abs_pos_emb = use_abs_pos_emb
        self.use_rel_pos_bias = use_rel_pos_bias
        self.use_mean_pooling = use_mean_pooling
        self.head_expansion = head_expansion
        self.init_std = float(init_std)
        self.head_init_scale = float(head_init_scale)

        self.register_buffer(
            "input_coords",
            torch.tensor(coords, dtype=torch.float32),
            persistent=False,
        )
        self.patch_tokenizer = PatchTokenizer(
            patch_size=patch_size,
            n_times=known_n_times if known_n_times is not None else patch_size,
            learnable=False,
            on_non_divisible=on_non_divisible,
        )
        self.patch_embed = _TemporalConvStem(
            conv_channels=conv_channels,
            conv_groups=conv_groups,
            stem_kernel_size=stem_kernel_size,
            stem_stride=stem_stride,
            refine_kernel_size=refine_kernel_size,
            group_norm_eps=group_norm_eps,
            activation=activation,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.time_embed = nn.Parameter(torch.zeros(1, max_time_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=pos_drop_prob)

        self.spatial_encoder: _CoordinateProjector | None
        if use_abs_pos_emb:
            self.spatial_encoder = _CoordinateProjector(
                hidden_dim=spatial_embed_hidden_dim,
                embed_dim=embed_dim,
                activation=spatial_activation,
            )
        else:
            self.spatial_encoder = None

        self.elec_mha: nn.MultiheadAttention | None
        self.spatial_bias_mlp: nn.Sequential | None
        if use_rel_pos_bias:
            self.elec_mha = nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                batch_first=True,
            )
            self.spatial_bias_mlp = nn.Sequential(
                nn.Linear(3, resolved_bias_hidden),
                spatial_activation(),
                nn.Linear(resolved_bias_hidden, num_heads),
            )
        else:
            self.elec_mha = None
            self.spatial_bias_mlp = None

        dpr = [drop_path_prob * i / max(depth - 1, 1) for i in range(depth)]
        self.blocks = nn.ModuleList(
            [
                _SpatialGuidedLayer(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_hidden_dim=mlp_hidden_dim,
                    qkv_bias=qkv_bias,
                    use_qk_norm=use_qk_norm,
                    attn_drop_prob=attn_drop_prob,
                    proj_drop_prob=pos_drop_prob,
                    drop_path_prob=dpr[i],
                    layer_scale_init_value=layer_scale_init_value,
                    layer_norm_eps=layer_norm_eps,
                    activation=activation,
                )
                for i in range(depth)
            ]
        )
        self.norm: nn.Module = (
            nn.Identity()
            if use_mean_pooling
            else nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        )
        self.fc_norm: nn.LayerNorm | None = (
            nn.LayerNorm(embed_dim, eps=layer_norm_eps) if use_mean_pooling else None
        )

        if head_expansion > 0:
            head_hidden = embed_dim * head_expansion
            self.head_mlp: nn.Module = nn.Sequential(
                nn.Linear(embed_dim, head_hidden),
                head_activation(),
                nn.Dropout(p=drop_prob),
                nn.Linear(head_hidden, embed_dim),
                head_activation(),
            )
        else:
            self.head_mlp = nn.Dropout(p=drop_prob)
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)

        self._init_parameters()
        if on_non_divisible == "error":
            self._n_times_step = patch_size
        self._snaps_in_prepare_inputs = "pad_only"
        self._min_n_times = 1 if on_non_divisible == "pad" else patch_size

    def _init_parameters(self) -> None:
        """Apply HEAR's truncated-normal, layer-depth rescaling, and head initialization."""
        nn.init.trunc_normal_(self.cls_token, std=self.init_std)
        nn.init.trunc_normal_(self.time_embed, std=self.init_std)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=self.init_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        with torch.no_grad():
            for layer_idx, layer in enumerate(self.blocks):
                scale = math.sqrt(2.0 * (layer_idx + 1))
                layer.attn.proj.weight.div_(scale)
                layer.mlp.fc2.weight.div_(scale)
            if self.head_expansion == 0 and isinstance(self.final_layer, nn.Linear):
                self.final_layer.weight.mul_(self.head_init_scale)
                if self.final_layer.bias is not None:
                    self.final_layer.bias.mul_(self.head_init_scale)

    def forward(
        self, x: Tensor, return_features: bool = False
    ) -> Tensor | dict[str, Tensor | None]:
        """Encode raw EEG windows into class logits or pooled/token features."""
        if x.ndim != 3:
            raise ValueError(
                f"HEAR expects 3D input (batch, n_chans, n_times), got {x.ndim}D."
            )
        check_n_chans(x, self.n_chans, "HEAR")

        # Segment signal into non-overlapping patches: (batch, n_chans, n_patches, patch_size).
        patches = self.patch_tokenizer(x)
        batch_size, n_chans, n_patches, _ = patches.shape
        if n_patches > self.max_time_patches:
            raise ValueError(
                f"HEAR received {n_patches} temporal patches, exceeding "
                f"max_time_patches={self.max_time_patches}."
            )

        # Extract local temporal features across channel-patch grid: (batch, n_chans * n_patches, embed_dim).
        patch_tokens = self.patch_embed(patches)
        # Prepend learned CLS token: (batch, 1 + n_chans * n_patches, embed_dim).
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat((cls_tokens, patch_tokens), dim=1)

        coords = self.input_coords.to(device=x.device, dtype=x.dtype)
        if self.spatial_encoder is not None:
            # Project 3-D electrode coordinates and broadcast over time patches: (1, n_chans * n_patches, embed_dim).
            spatial = self.spatial_encoder(coords)
            spatial_grid = (
                spatial.unsqueeze(1)
                .expand(-1, n_patches, -1)
                .reshape(1, n_chans * n_patches, self.embed_dim)
            )
            cls_zero = tokens.new_zeros((1, 1, self.embed_dim))
            tokens = tokens + torch.cat((cls_zero, spatial_grid), dim=1)

        # Broadcast temporal patch embeddings across channels: (1, n_chans * n_patches, embed_dim).
        time_grid = self.time_embed[:, :n_patches, :].repeat(1, n_chans, 1)
        tokens = torch.cat((tokens[:, :1, :], tokens[:, 1:, :] + time_grid), dim=1)
        # Apply embedding dropout: (batch, 1 + n_chans * n_patches, embed_dim).
        tokens = self.pos_drop(tokens)

        rel_pos_bias: Tensor | None = None
        if self.elec_mha is not None and self.spatial_bias_mlp is not None:
            # Reshape patch tokens to attend across electrodes within each time slice: (batch * n_patches, n_chans, embed_dim).
            cls_tok = tokens[:, :1, :]
            slice_tokens = (
                tokens[:, 1:, :]
                .reshape(batch_size, n_chans, n_patches, self.embed_dim)
                .permute(0, 2, 1, 3)
                .reshape(batch_size * n_patches, n_chans, self.embed_dim)
            )
            elec_out, _ = self.elec_mha(
                slice_tokens, slice_tokens, slice_tokens, need_weights=False
            )
            # Restore channel-major token sequence: (batch, 1 + n_chans * n_patches, embed_dim).
            elec_tokens = (
                elec_out.reshape(batch_size, n_patches, n_chans, self.embed_dim)
                .permute(0, 2, 1, 3)
                .reshape(batch_size, n_chans * n_patches, self.embed_dim)
            )
            tokens = torch.cat((cls_tok, elec_tokens), dim=1)

            # Pairwise 3-D coordinate differences -> per-head relative spatial bias: (1, num_heads, 1 + C*W, 1 + C*W).
            rel_coords = coords[:, None, :] - coords[None, :, :]
            bias_h_cc = self.spatial_bias_mlp(rel_coords).permute(2, 0, 1)
            bias_h_ctct = (
                bias_h_cc[:, :, None, :, None]
                .expand(-1, -1, n_patches, -1, n_patches)
                .reshape(1, self.num_heads, n_chans * n_patches, n_chans * n_patches)
            )
            rel_pos_bias = F.pad(bias_h_ctct, (1, 0, 1, 0))

        # Run spatially guided pre-LayerNorm Transformer stack: (batch, 1 + n_chans * n_patches, embed_dim).
        for block in self.blocks:
            tokens = block(tokens, rel_pos_bias)

        # Final normalization and patch-mean or CLS pooling: (batch, embed_dim).
        tokens = self.norm(tokens)
        out_cls = tokens[:, 0, :]
        out_patches = tokens[:, 1:, :]
        if self.fc_norm is not None:
            pooled = self.fc_norm(out_patches.mean(dim=1))
        else:
            pooled = out_cls

        if return_features:
            return {"features": pooled, "cls_token": out_cls, "tokens": out_patches}

        # Apply classifier neck and output linear projection: (batch, n_outputs).
        return self.final_layer(self.head_mlp(pooled))


class _TemporalConvStem(nn.Module):
    """Three-stage 2-D temporal convolution and GroupNorm patch stem of HEAR.

    Steps for ``patches`` of shape ``(batch, n_chans, n_patches, patch_size)``:
    1. Stack channel-patch axis and add singleton input channel:
       ``(batch, 1, n_chans * n_patches, patch_size)``.
    2. Strided ``conv1`` + ``norm1`` + activation, then two unit-stride
       ``(conv2, norm2)`` and ``(conv3, norm3)`` stages:
       ``(batch, conv_channels, n_chans * n_patches, n_frames)``.
    3. Interleave ``(n_frames, conv_channels)`` per patch:
       ``(batch, n_chans * n_patches, n_frames * conv_channels)``.
    """

    def __init__(
        self,
        *,
        conv_channels: int,
        conv_groups: int,
        stem_kernel_size: int,
        stem_stride: int,
        refine_kernel_size: int,
        group_norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            1,
            conv_channels,
            kernel_size=(1, stem_kernel_size),
            stride=(1, stem_stride),
            padding=(0, stem_kernel_size // 2),
        )
        self.act1 = activation()
        self.norm1 = nn.GroupNorm(conv_groups, conv_channels, eps=group_norm_eps)
        self.conv2 = nn.Conv2d(
            conv_channels,
            conv_channels,
            kernel_size=(1, refine_kernel_size),
            padding=(0, refine_kernel_size // 2),
        )
        self.act2 = activation()
        self.norm2 = nn.GroupNorm(conv_groups, conv_channels, eps=group_norm_eps)
        self.conv3 = nn.Conv2d(
            conv_channels,
            conv_channels,
            kernel_size=(1, refine_kernel_size),
            padding=(0, refine_kernel_size // 2),
        )
        self.norm3 = nn.GroupNorm(conv_groups, conv_channels, eps=group_norm_eps)
        self.act3 = activation()

    def forward(self, patches: Tensor) -> Tensor:
        # Flatten channel and patch dimensions without fixing dynamic n_patches: (batch, 1, C * W, patch_size).
        x = torch.cat(patches.unbind(1), dim=1).unsqueeze(1)
        # First strided temporal convolution, GroupNorm, and activation: (batch, conv_channels, C * W, n_frames).
        x = self.act1(self.norm1(self.conv1(x)))
        # Second temporal refinement convolution, GroupNorm, and activation: (batch, conv_channels, C * W, n_frames).
        x = self.act2(self.norm2(self.conv2(x)))
        # Third temporal refinement convolution, GroupNorm, and activation: (batch, conv_channels, C * W, n_frames).
        x = self.act3(self.norm3(self.conv3(x)))
        # Permute to frame-major filter-minor order matching rearrange 'B C NA T -> B NA (T C)': (batch, C * W, D).
        return x.permute(0, 2, 3, 1).flatten(2)


class _CoordinateProjector(nn.Module):
    """Two-layer 3-D electrode coordinate MLP preserving ``spatial_encoder.embed`` keys.

    Maps ``(n_chans, 3)`` scalp coordinates to ``(n_chans, embed_dim)``.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        embed_dim: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(3, hidden_dim),
            activation(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, coords: Tensor) -> Tensor:
        # Map 3-D electrode coordinates to token width: (n_chans, embed_dim).
        return self.embed(coords)


class _SpatialGuidedSelfMixing(nn.Module):
    """Multi-head self-attention with Q/K LayerNorm, BEiT Q/V biases, and additive spatial bias.

    Maps ``(batch, n_tokens, dim)`` and optional ``rel_pos_bias``
    ``(1, num_heads, n_tokens, n_tokens)`` to ``(batch, n_tokens, dim)``.
    Private because :class:`~braindecode.modules.TimmAttention` neither applies
    per-head Q/K LayerNorm nor accepts an additive relative bias tensor.
    """

    def __init__(
        self,
        *,
        dim: int,
        num_heads: int,
        qkv_bias: bool,
        use_qk_norm: bool,
        attn_drop_prob: float,
        proj_drop_prob: float,
        layer_norm_eps: float,
    ) -> None:
        super().__init__()
        head_dim = dim // num_heads
        all_head_dim = head_dim * num_heads
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, all_head_dim * 3, bias=False)
        self.q_bias: nn.Parameter | None
        self.v_bias: nn.Parameter | None
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(all_head_dim))
            self.v_bias = nn.Parameter(torch.zeros(all_head_dim))
        else:
            self.q_bias = None
            self.v_bias = None

        self.q_norm: nn.LayerNorm | None
        self.k_norm: nn.LayerNorm | None
        if use_qk_norm:
            self.q_norm = nn.LayerNorm(head_dim, eps=layer_norm_eps)
            self.k_norm = nn.LayerNorm(head_dim, eps=layer_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        self.attn_drop = nn.Dropout(p=attn_drop_prob)
        self.proj = nn.Linear(all_head_dim, dim)
        self.proj_drop = nn.Dropout(p=proj_drop_prob)

    def reset_parameters(self) -> None:
        """Reset BEiT query and value biases to zero."""
        if self.q_bias is not None:
            nn.init.zeros_(self.q_bias)
        if self.v_bias is not None:
            nn.init.zeros_(self.v_bias)

    def forward(self, x: Tensor, rel_pos_bias: Tensor | None = None) -> Tensor:
        batch_size, n_tokens, _ = x.shape
        # Fused QKV linear projection with optional Q/V bias: (batch, n_tokens, 3 * dim).
        qkv = self.qkv(x)
        if self.q_bias is not None and self.v_bias is not None:
            bias = torch.cat(
                (self.q_bias, torch.zeros_like(self.v_bias), self.v_bias), dim=0
            )
            qkv = qkv + bias.to(qkv.dtype)
        # Split heads into Q, K, V: each (batch, num_heads, n_tokens, head_dim).
        q, k, v = (
            qkv.reshape(batch_size, n_tokens, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        if self.q_norm is not None:
            q = self.q_norm(q).to(v.dtype)
        if self.k_norm is not None:
            k = self.k_norm(k).to(v.dtype)

        # Scaled dot-product scores plus pairwise 3-D relative spatial bias: (batch, num_heads, n_tokens, n_tokens).
        scores = (q * self.scale) @ k.transpose(-2, -1)
        if rel_pos_bias is not None:
            scores = scores + rel_pos_bias
        weights = self.attn_drop(scores.softmax(dim=-1))
        # Aggregate values, merge heads, and project: (batch, n_tokens, dim).
        out = (weights @ v).transpose(1, 2).reshape(batch_size, n_tokens, -1)
        return self.proj_drop(self.proj(out))


class _TwoLayerProjector(nn.Module):
    """BERT-style two-layer feed-forward sublayer preserving ``fc1``/``fc2`` keys.

    Maps ``(batch, n_tokens, dim)`` to ``(batch, n_tokens, dim)`` with dropout
    only after ``fc2`` (unlike :class:`~braindecode.modules.TimmMlp`, which
    applies dropout after both ``fc1`` and ``fc2``).
    """

    def __init__(
        self,
        *,
        in_features: int,
        hidden_features: int,
        drop_prob: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = activation()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(p=drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        # Expand to hidden width, activate, project back, and apply output dropout: (batch, n_tokens, dim).
        return self.drop(self.fc2(self.act(self.fc1(x))))


class _SpatialGuidedLayer(nn.Module):
    """Pre-LayerNorm Transformer layer with CaiT layer scale and relative spatial bias.

    Maps ``(batch, n_tokens, dim)`` and optional ``rel_pos_bias`` to
    ``(batch, n_tokens, dim)``. Private because
    :class:`~braindecode.modules.PreNormBlock` does not forward a second
    ``rel_pos_bias`` tensor into its attention module.
    """

    def __init__(
        self,
        *,
        dim: int,
        num_heads: int,
        mlp_hidden_dim: int,
        qkv_bias: bool,
        use_qk_norm: bool,
        attn_drop_prob: float,
        proj_drop_prob: float,
        drop_path_prob: float,
        layer_scale_init_value: float,
        layer_norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.layer_scale_init_value = float(layer_scale_init_value)
        self.norm1 = nn.LayerNorm(dim, eps=layer_norm_eps)
        self.attn = _SpatialGuidedSelfMixing(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_qk_norm=use_qk_norm,
            attn_drop_prob=attn_drop_prob,
            proj_drop_prob=proj_drop_prob,
            layer_norm_eps=layer_norm_eps,
        )
        self.drop_path: nn.Module = (
            DropPath(drop_path_prob) if drop_path_prob > 0.0 else nn.Identity()
        )
        self.norm2 = nn.LayerNorm(dim, eps=layer_norm_eps)
        self.mlp = _TwoLayerProjector(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            drop_prob=proj_drop_prob,
            activation=activation,
        )
        self.gamma_1: nn.Parameter | None
        self.gamma_2: nn.Parameter | None
        if self.layer_scale_init_value > 0.0:
            self.gamma_1 = nn.Parameter(self.layer_scale_init_value * torch.ones(dim))
            self.gamma_2 = nn.Parameter(self.layer_scale_init_value * torch.ones(dim))
        else:
            self.gamma_1 = None
            self.gamma_2 = None

    def reset_parameters(self) -> None:
        """Reset CaiT ``gamma_1`` and ``gamma_2`` vectors to ``layer_scale_init_value``."""
        if self.gamma_1 is not None:
            nn.init.constant_(self.gamma_1, self.layer_scale_init_value)
        if self.gamma_2 is not None:
            nn.init.constant_(self.gamma_2, self.layer_scale_init_value)

    def forward(self, x: Tensor, rel_pos_bias: Tensor | None = None) -> Tensor:
        # Spatially guided self-attention residual update: (batch, n_tokens, dim).
        attn_out = self.attn(self.norm1(x), rel_pos_bias)
        if self.gamma_1 is not None:
            attn_out = self.gamma_1 * attn_out
        x = x + self.drop_path(attn_out)
        # Feed-forward residual update: (batch, n_tokens, dim).
        mlp_out = self.mlp(self.norm2(x))
        if self.gamma_2 is not None:
            mlp_out = self.gamma_2 * mlp_out
        return x + self.drop_path(mlp_out)


def _normalize_hear_channel_key(name: str) -> str:
    """Normalize an electrode label as in ``OrangeP0P/eeg-arena`` ``HEAR``."""
    text = str(name).strip()
    if ":" in text:
        text = text.split(":", 1)[1]
    elif " " in text:
        text = text.split()[-1]
    return text.replace(" ", "").upper()


def _resolve_hear_coordinates(
    chs_info: list[dict] | None,
    *,
    n_chans: int,
    explicit_chs_info: bool,
    channel_mode: str,
) -> np.ndarray:
    """Resolve ``(n_chans, 3)`` electrode coordinates for ``HEAR``."""
    if not explicit_chs_info:
        if n_chans > len(_HEAR_LOCATION_STANDARD_1020):
            raise ValueError(
                f"HEAR without chs_info supports at most "
                f"{len(_HEAR_LOCATION_STANDARD_1020)} fallback electrodes, got n_chans={n_chans}."
            )
        return np.asarray(_HEAR_LOCATION_STANDARD_1020[:n_chans], dtype=np.float32)

    assert chs_info is not None
    standard_lookup = {
        _normalize_hear_channel_key(name): np.asarray(coord, dtype=np.float32)
        for name, coord in zip(
            _HEAR_STANDARD_1020_CHANNELS, _HEAR_LOCATION_STANDARD_1020
        )
    }

    if channel_mode == "standard_1020":
        coords: list[np.ndarray] = []
        missing: list[str] = []
        for idx, ch in enumerate(chs_info[:n_chans]):
            raw_name = str(ch.get("ch_name", idx))
            key = _normalize_hear_channel_key(raw_name)
            endpoint = key.split("-", 1)[0] if "-" in key else key
            found = standard_lookup.get(key)
            if found is None:
                found = standard_lookup.get(endpoint)
            if found is None:
                missing.append(raw_name)
            else:
                coords.append(found)
        if missing:
            raise ValueError(
                "HEAR channel_mode='standard_1020' could not match channels: "
                + ", ".join(missing[:5])
                + (" ..." if len(missing) > 5 else "")
            )
        return np.stack(coords, axis=0)

    # Heterogeneous mode: prefer explicit finite non-zero 3-D coordinates in
    # chs_info[i]["loc"][:3], then HEAR's 108-electrode table, then MNE standard_1005.
    raw_locs = extract_channel_locations_from_chs_info(
        chs_info, num_channels=n_chans, fill_missing=True
    )
    mne_lookup: dict[str, np.ndarray] | None = None
    coords = []
    missing = []
    for idx, ch in enumerate(chs_info[:n_chans]):
        if raw_locs is not None:
            xyz = raw_locs[idx]
            if np.isfinite(xyz).all() and not np.allclose(xyz, 0.0):
                coords.append(xyz.astype(np.float32))
                continue
        raw_name = str(ch.get("ch_name", idx))
        key = _normalize_hear_channel_key(raw_name)
        endpoint = key.split("-", 1)[0] if "-" in key else key
        found = standard_lookup.get(key)
        if found is None:
            found = standard_lookup.get(endpoint)
        if found is None:
            if mne_lookup is None:
                montage = mne.channels.make_standard_montage(
                    resolve_montage_name("standard_1005")
                )
                montage.apply_trans(mne.channels.compute_native_head_t(montage))
                mne_lookup = {
                    k.upper(): np.asarray(pos, dtype=np.float32)
                    for k, pos in montage.get_positions()["ch_pos"].items()
                }
            found = mne_lookup.get(key)
            if found is None:
                found = mne_lookup.get(endpoint)
        if found is None:
            missing.append(raw_name)
        else:
            coords.append(found)

    if missing:
        raise ValueError(
            "HEAR heterogeneous channel mode requires valid 3-D coordinates or "
            "known standard electrode names for every channel; missing: "
            + ", ".join(missing[:5])
            + (" ..." if len(missing) > 5 else "")
        )
    return np.stack(coords, axis=0)


# Canonical 108-electrode standard_1020 name list paired with
# _HEAR_LOCATION_STANDARD_1020, from MODEL_CHANNEL_SPACE_HEAR in
# OrangeP0P/eeg-arena (data/channels.py).
_HEAR_STANDARD_1020_CHANNELS: tuple[str, ...] = (
    "Fp1",
    "Fpz",
    "Fp2",
    "AF9",
    "AF7",
    "AF5",
    "AF3",
    "AF1",
    "AFz",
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
    "Fz",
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
    "FCz",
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
    "Cz",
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
    "CPz",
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
    "Pz",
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
    "POz",
    "PO2",
    "PO4",
    "PO6",
    "PO8",
    "PO10",
    "O1",
    "Oz",
    "O2",
    "O9",
    "Iz",
    "O10",
    "T3",
    "T5",
    "T4",
    "T6",
    "M1",
    "M2",
    "A1",
    "A2",
    "CCP1",
    "CCP2",
    "CCP3",
    "CCP4",
    "CCP5",
    "CCP6",
    "T1",
    "T2",
    "FTT9h",
    "TTP7h",
    "TPP9h",
    "FTT10h",
    "TPP8h",
    "TPP10h",
)

# Canonical 108 x 3 electrode coordinate table (in metres), from
# LOCATION_STANDARD_1020 in OrangeP0P/eeg-arena (models/HEAR/models/channel_info.py)
# and student.electrode_coords in OrangeP0P/HEAR pretrained checkpoints.
_HEAR_LOCATION_STANDARD_1020: tuple[tuple[float, float, float], ...] = (
    (-0.08061611652374268, -0.02908875234425068, -0.04131076857447624),
    (0.0014676303835585713, 0.08506715297698975, -0.03483611345291138),
    (0.08436284959316254, -0.02850276418030262, -0.041277434676885605),
    (-0.0294367, 0.0839171, -0.00699),
    (0.0001123, 0.088247, -0.001713),
    (0.0298723, 0.0848959, -0.00708),
    (-0.0489708, 0.0640872, -0.047683),
    (-0.0548397, 0.0685722, -0.01059),
    (-0.0454307, 0.0728622, 0.005978),
    (-0.0337007, 0.0768371, 0.021227),
    (-0.0184717, 0.0799041, 0.032752),
    (0.0002313, 0.080771, 0.035417),
    (0.0198203, 0.0803019, 0.032764),
    (0.0357123, 0.0777259, 0.021956),
    (0.0465843, 0.0738078, 0.006034),
    (0.0557433, 0.0696568, -0.010755),
    (0.0504352, 0.0638698, -0.048005),
    (-0.0701019, 0.0416523, -0.049952),
    (-0.0702629, 0.0424743, -0.01142),
    (-0.0644658, 0.0480353, 0.016921),
    (-0.0502438, 0.0531112, 0.042192),
    (-0.0274958, 0.0569311, 0.060342),
    (0.0003122, 0.058512, 0.066462),
    (0.0295142, 0.0576019, 0.05954),
    (0.0518362, 0.0543048, 0.040814),
    (0.0679142, 0.0498297, 0.016367),
    (0.0730431, 0.0444217, -0.012),
    (0.0721141, 0.0420667, -0.050452),
    (-0.0840759, 0.0145673, -0.050429),
    (-0.080775, 0.0141203, -0.011135),
    (-0.0772149, 0.0186433, 0.02446),
    (-0.0601819, 0.0227162, 0.055544),
    (-0.0340619, 0.0260111, 0.079987),
    (0.0003761, 0.02739, 0.088668),
    (0.0347841, 0.0264379, 0.078808),
    (0.0622931, 0.0237228, 0.05563),
    (0.0795341, 0.0199357, 0.024438),
    (0.0818151, 0.0154167, -0.01133),
    (0.0841131, 0.0143647, -0.050538),
    (-0.0858941, -0.0158287, -0.048283),
    (-0.0841611, -0.0160187, -0.009346),
    (-0.0802801, -0.0137597, 0.02916),
    (-0.0653581, -0.0116317, 0.064358),
    (-0.036158, -0.0099839, 0.089752),
    (0.0004009, -0.009167, 0.100244),
    (0.037672, -0.0096241, 0.088412),
    (0.0671179, -0.0109003, 0.06358),
    (0.0834559, -0.0127763, 0.029208),
    (0.0850799, -0.0150203, -0.00949),
    (0.0855599, -0.0163613, -0.048271),
    (-0.0856192, -0.0465147, -0.045707),
    (-0.0848302, -0.0460217, -0.007056),
    (-0.0795922, -0.0465507, 0.030949),
    (-0.0635562, -0.0470088, 0.065624),
    (-0.0355131, -0.0472919, 0.091315),
    (0.0003858, -0.047318, 0.099432),
    (0.0383838, -0.0470731, 0.090695),
    (0.0666118, -0.0466372, 0.06558),
    (0.0833218, -0.0461013, 0.031206),
    (0.0855488, -0.0455453, -0.00713),
    (0.0861618, -0.0470353, -0.045869),
    (-0.0730093, -0.0737657, -0.040998),
    (-0.0724343, -0.0734527, -0.002487),
    (-0.0672723, -0.0762907, 0.028382),
    (-0.0530073, -0.0787878, 0.05594),
    (-0.0286203, -0.0805249, 0.075436),
    (0.0003247, -0.081115, 0.082615),
    (0.0319197, -0.0804871, 0.076716),
    (0.0556667, -0.0785602, 0.056561),
    (0.0678877, -0.0759043, 0.028091),
    (0.0730557, -0.0730683, -0.00254),
    (0.0738947, -0.0743903, -0.04122),
    (-0.0549104, -0.0980448, -0.035465),
    (-0.0548404, -0.0975279, 0.002792),
    (-0.0484244, -0.0993408, 0.021599),
    (-0.0365114, -0.1008529, 0.037167),
    (-0.0189724, -0.101768, 0.046536),
    (0.0002156, -0.102178, 0.050608),
    (0.0198776, -0.101793, 0.046393),
    (0.0367816, -0.1008491, 0.036397),
    (0.0498196, -0.0994461, 0.021727),
    (0.0556666, -0.0976251, 0.00273),
    (0.0549876, -0.0980911, -0.035541),
    (-0.0294134, -0.112449, 0.008839),
    (0.0001076, -0.114892, 0.014657),
    (0.0298426, -0.112156, 0.0088),
    (-0.0293914, -0.114511, -0.01002),
    (0.0000525, -0.119343, -0.003936),
    (0.0295526, -0.113636, -0.010051),
    (-0.0841611, -0.0160187, -0.009346),
    (-0.0724343, -0.0734527, -0.002487),
    (0.0850799, -0.0150203, -0.00949),
    (0.0730557, -0.0730683, -0.00254),
    (-0.0860761, -0.0449897, -0.067986),
    (-0.0859331, -0.0310927, -0.008474),
    (-0.0661281, -0.0292957, 0.065898),
    (-0.0866321, -0.0312377, -0.047178),
    (-0.0369301, -0.0285699, 0.091734),
    (0.085393, -0.0009523, -0.04952),
    (0.0003959, -0.028163, 0.101269),
    (0.0622931, 0.0237228, 0.05563),
    (0.0622931, 0.0237228, 0.05563),
    (0.0671281, 0.0377998, 0.035296),
    (0.083888, 0.0019457, 0.008501),
    (0.0790059, -0.0289863, 0.049628),
    (0.0518851, 0.0077978, 0.073507),
    (0.0194198, -0.065595, 0.092405),
    (0.0506738, -0.0644822, 0.07613),
)
