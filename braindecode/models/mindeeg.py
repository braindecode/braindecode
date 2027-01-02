# Authors: Zhige Chen and the MIND-EEG contributors
#          Bruno Aristimunha <b.aristimunha@gmail.com> (braindecode adaptation)
#
# License: MIT
#
# Adapted from https://github.com/OrangeP0P/mind-eeg (MIT) at commit 6b254e0
# and the downstream classification head of https://github.com/OrangeP0P/eeg-arena
# at commit b2ea1f6 (``models/MIND/models/finetune_model.py``).
from __future__ import annotations

import re
from collections import OrderedDict
from functools import lru_cache
from typing import Annotated, Dict, Literal, Optional, Union

import mne
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt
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
from braindecode.models.util import (
    Probability,
    check_bounds,
    warn_if_sfreq_differs,
)
from braindecode.modules import GatedLinearUnit
from braindecode.modules.layers import RMSNorm
from braindecode.util import resolve_montage_name


class MINDEEG(EEGModuleMixin, nn.Module, license="mit"):
    r"""MIND-EEG from Chen et al (2026) [mindeeg]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    :Application: General
    :Modality: EEG
    :Task: Classification,Embedding
    :Sampling rate: 200 Hz
    :Inputs: chs_info, n_outputs
    :Example: ``MINDEEG(n_chans=22, chs_info=eeg_chs_info, n_outputs=4, n_times=1000, sfreq=200.0)``

    .. figure:: ../_static/model/mindeeg_arch.png
       :align: center
       :alt: MIND-EEG architecture
       :width: 100%

       MIND-EEG architecture from Chen et al. (2026) [mindeeg]_: (A) radial
       projection of heterogeneous montage systems onto a shared 95 mm head
       sphere and temporal patching; (B) endpoint-aware topographic geometry
       embedding added to linearly projected EEG patches; (C) Transformer
       encoder with physical-time rotary positional embeddings (RoPE). Reproduced
       from ``assets/mind-overview.png`` of ``OrangeP0P/mind-eeg`` at
       ``6b254e0`` (MIT).

    .. versionadded:: 2.2

    MIND-EEG is a topography-aware EEG foundation model pretrained with masked
    autoencoding on approximately 800,000 hours of heterogeneous EEG across 353
    datasets [mindeeg]_. This class implements the encoder and learned
    query-attention pooling of ``OrangeP0P/mind-eeg`` (commit ``6b254e0``) with
    the downstream classification head of ``OrangeP0P/eeg-arena`` (commit
    ``b2ea1f6``). The pretraining reconstruction decoder and mask token are not
    part of this class.

    .. rubric:: Architecture Overview

    Each input channel—either a single-electrode channel ``A`` or a bipolar
    derivation ``A-B``—is mapped to endpoints on a shared common head sphere of
    radius ``head_radius`` (95 mm) and described by a 23-dimensional geometric
    feature vector (midpoint, directed span vector, bipolar indicator, and soft
    spherical memberships over eight cortical region anchors). Overlapping
    temporal patches are projected linearly to ``embed_dim``, summed with their
    channel's topographic embedding, encoded by a pre-RMSNorm Transformer whose
    self-attention rotates queries and keys by each patch's physical start time
    in seconds, and pooled into one window representation. With :math:`B` the
    batch size, :math:`C` channels, :math:`W` = ``patch_size``, :math:`O` =
    ``patch_overlap``, stride :math:`S = W - O`, :math:`P` patches,
    :math:`N = C P` tokens and :math:`D` = ``embed_dim``::

        x (B, C, n_times)
        1. pad/crop to tiled overlapping patches -> (B, C, W + (P - 1) * S)
        2. sliding unfold (size W, step S)       -> (B, C, P, W)
        3. encoder.to_patch_embedding            -> (B, C, P, D)
        4. + encoder.geometry_encoder (C, 23->D) -> (B, N, D)
        5. encoder.transformer (depth layers)    -> (B, N, D)   tokens
        6. query-attention or mean pooling       -> (B, D)      features
        7. final_layer (RMSNorm, Dropout, Linear)-> (B, n_outputs)

    .. rubric:: Macro Components

    - ``MINDEEG.encoder.to_patch_embedding`` **Temporal patch projection**

      *Operations.* One :class:`~torch.nn.Linear` mapping each raw temporal
      patch :math:`x_{c,p} \in \mathbb{R}^{W}` to :math:`e^{\mathrm{w}}_{c,p}
      \in \mathbb{R}^{D}`.

      *Role.* Shared across all channels and time steps so one checkpoint serves
      montages of any channel count and window duration.

    - ``MINDEEG.encoder.geometry_encoder`` **Endpoint-aware topographic MLP**

      *Operations.* Given endpoints :math:`p_c^A, p_c^B \in \mathbb{R}^3` on the
      common head sphere, bipolar flag :math:`b_c \in \{0, 1\}` and 8-anchor
      soft region memberships :math:`r_c^A, r_c^B \in \Delta^7` with

      .. math::

          r_{c,k} = \frac{\exp\!\left(-d_{\mathrm{geo}}(p_c, a_k)^2 / (2\tau^2)\right)}
                         {\sum_{j=1}^{8} \exp\!\left(-d_{\mathrm{geo}}(p_c, a_j)^2 / (2\tau^2)\right)},

      where :math:`d_{\mathrm{geo}}(p, a) = \arccos(\hat{p} \cdot \hat{a})` and
      :math:`\tau` = ``region_temperature``, each channel forms a 23-D vector
      concatenating center (:math:`\frac{1}{2}(p_c^A + p_c^B)` if bipolar else
      :math:`p_c^A`), directed span (:math:`p_c^A - p_c^B` if bipolar else
      :math:`0`), :math:`b_c`, region coverage
      (:math:`\frac{1}{2}(r_c^A + r_c^B)` if bipolar else :math:`r_c^A`) and
      region orientation (:math:`r_c^A - r_c^B` if bipolar else :math:`0`),
      projected by ``Linear(23, geometry_hidden_dim) -> activation ->
      Linear(geometry_hidden_dim, D) -> LayerNorm(D)``.

      *Role.* Jointly represents monopolar scalp sites and directed bipolar
      montages (where ``A-B`` and ``B-A`` have opposite span and region
      orientation) in one continuous physical head coordinate frame.

    - ``MINDEEG.encoder.transformer`` **Physical-time rotary Transformer**

      *Operations.* ``depth`` residual pre-:class:`~braindecode.modules.layers.RMSNorm`
      blocks: bias-free multi-head self-attention (``num_heads`` heads of width
      ``head_dim``) rotating the first ``rotary_dim`` even features of queries
      and keys by physical time :math:`t_p = p \cdot S / f_s` in seconds,
      followed by a bias-free gated feed-forward sub-layer
      (:class:`~braindecode.modules.GatedLinearUnit`, GEGLU by default) of
      hidden width ``int(embed_dim * mlp_dim_ratio)``.

      *Role.* Encodes relative temporal separation directly in seconds while
      allowing full all-to-all spatio-temporal attention across channels and
      patches.

    - ``MINDEEG.cls_query_token`` and ``MINDEEG.final_layer`` **Pooling & Head**

      *Operations.* With ``pooling="attention"`` (default), the pretrained query
      :math:`q \in \mathbb{R}^{1 \times D}` attends over all :math:`N` encoder
      tokens via :math:`\mathrm{softmax}(q H^\top / \sqrt{D}) H`; with
      ``pooling="mean"``, tokens are averaged uniformly. ``final_layer``
      applies ``RMSNorm(D) -> Dropout(drop_prob) -> Linear(D, n_outputs)``.

      *Role.* Aggregates variable-size spatio-temporal token grids into a
      fixed-width window embedding before task classification; ``final_layer``
      is freshly initialized for downstream tasks.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Overlapping patches of ``patch_size`` samples with stride
      ``patch_size - patch_overlap``; TemporalRoPE rotates query/key pairs by
      each patch's physical start time :math:`p (W - O) / f_s` in seconds.
    - **Spatial.** Channel names in ``chs_info`` are resolved against 26 MNE
      built-in montage systems (recentered per template family and radially
      projected to the ``head_radius`` sphere), supporting both monopolar labels
      (``"C3"``, ``"10-20:T1"``) and bipolar labels (``"C3-A2"``, ``"F3-C3"``)
      around the eight 10-05 region anchors ``(F3, F4, C3, C4, T7, T8, P3, P4)``.
    - **Spectral.** No explicit frequency transform; the encoder operates
      directly on time-domain patches.

    .. rubric:: Additional Mechanisms

    - **Coordinate fallback.** Channels whose names do not match any of the 26
      MNE template systems fall back to finite non-zero 3D head-frame
      coordinates in ``chs_info[i]["loc"][:3]`` (recentered by the ``colin27``
      sphere center and projected onto the ``head_radius`` sphere). Channels
      with neither a matching template name nor valid 3D coordinates raise
      :class:`ValueError` at construction.
    - **Window handling.** By default (``on_non_divisible="crop"``), windows
      must contain at least ``patch_size`` samples and trailing samples that do
      not complete a patch are dropped, matching ``MIND.forward`` in the
      reference. Set ``on_non_divisible="pad"`` to right zero-pad shorter or
      untiled windows instead.

    .. rubric:: Pretrained Weights

    Four checkpoints pretrained on 800k hours of EEG are available on the
    Hugging Face Hub at ``OrangeJuicy/mind-eeg`` under the non-commercial
    **CC BY-NC 4.0** license (while the reference code is MIT). Because this
    class preserves the reference encoder and ``cls_query_token`` parameter
    names, every variant loads directly via :meth:`from_pretrained` with
    ``filename`` (``final_layer`` is not pretrained and is initialized for your
    downstream ``n_outputs``):

    - **Tiny** (``mind-tiny.safetensors``): ``embed_dim=384, num_heads=6, depth=10``
    - **Small** (``mind-small.safetensors``): ``embed_dim=384, num_heads=6, depth=22``
    - **Base** (``mind-base.safetensors``, default): ``embed_dim=512, num_heads=8, depth=22``
    - **Large** (``mind-large.safetensors``): ``embed_dim=640, num_heads=10, depth=22``

    .. code-block:: python

        import mne
        from braindecode.models import MINDEEG

        info = mne.create_info(["C3", "Cz", "C4"], sfreq=200.0, ch_types="eeg")
        model = MINDEEG.from_pretrained(
            "OrangeJuicy/mind-eeg",
            filename="mind-base.safetensors",
            chs_info=info["chs"],
            n_outputs=4,
            sfreq=200.0,
        )

    The authors' preprocessing pipeline resamples EEG to **200 Hz**, applies a
    **0.5–99.5 Hz** band-pass filter, z-scores each channel over the recording,
    and clips amplitudes to :math:`[-15, 15]` standard deviations before
    windowing [mindeeg]_.

    Parameters
    ----------
    embed_dim : int, default=512
        Token and pooled embedding dimension (384 for Tiny/Small, 512 for Base,
        640 for Large).
    depth : int, default=22
        Number of Transformer encoder layers (10 for Tiny, 22 for
        Small/Base/Large).
    num_heads : int, default=8
        Number of attention heads per layer (``heads`` in the reference; 6 for
        Tiny/Small, 8 for Base, 10 for Large).
    head_dim : int, default=64
        Feature dimension of each attention head.
    mlp_dim_ratio : float, default=2.66
        Ratio fixing the gated feed-forward hidden width
        ``int(embed_dim * mlp_dim_ratio)``.
    patch_size : int, default=200
        Temporal patch length in samples (1.0 s at 200 Hz).
    patch_overlap : int, default=20
        Overlap between consecutive temporal patches in samples (0.1 s at
        200 Hz, giving stride ``patch_size - patch_overlap = 180``).
    on_non_divisible : {"pad", "crop", "error"}, default="crop"
        How to handle a time axis that overlapping patches do not tile: crop
        trailing samples (as in the reference), right zero-pad, or raise
        :class:`ValueError`.
    geometry_hidden_dim : int, default=128
        Hidden width of the two-layer topographic geometry MLP
        (``hidden_dim`` in ``ElectrodeGeometryEncoder``).
    region_temperature : float, default=0.35
        Angular Gaussian temperature :math:`\tau` (in radians) for soft
        membership over the eight cortical region anchors
        (``mindx_region_temperature`` in ``eeg-arena``).
    head_radius : float, default=0.095
        Radius in metres of the shared common head sphere (``target_radius_m``
        in the reference coordinate registry).
    rope_base : float, default=10000.0
        Base period of the physical-time rotary positional embedding.
    rotary_fraction : float, default=1.0
        Fraction in ``(0, 1]`` of each head's features rotated by TemporalRoPE
        (rounded down to an even count of at least 2).
    pooling : {"attention", "mean"}, default="attention"
        Token pooling before ``final_layer``: learned query-attention pooling
        using ``cls_query_token`` (``"last"`` in the reference) or mean pooling
        over tokens (``"last_avg"`` in the reference).
    channel_system : str or None, default="10-5"
        Preferred MNE montage system checked before the 26-system fallback
        list (accepts ``"19"``, ``"10-20"``, ``"10-10"``, ``"10-5"``, ``"all"``,
        any of the 26 MNE montage names, or ``None``).
    activation : type[nn.Module], default=nn.GELU
        Activation class used in ``geometry_encoder`` and in the
        :class:`~braindecode.modules.GatedLinearUnit` feed-forward layers.
    drop_prob : float, default=0.1
        Dropout probability in ``final_layer`` (``dropout`` in ``eeg-arena``).
    norm_eps : float, default=1e-6
        Epsilon for :class:`~braindecode.modules.layers.RMSNorm` layers and
        spherical normalization.
    layer_norm_eps : float, default=1e-5
        Epsilon for the final :class:`~torch.nn.LayerNorm` of
        ``geometry_encoder``.
    channel_strategy : str, default="native"
        ``"native"`` resolves ``chs_info`` directly; another strategy maps
        input montages through :class:`~braindecode.modules.ChannelLayer` first.
    channel_strategy_kwargs : dict or None, default=None
        Optional keyword arguments forwarded to
        :class:`~braindecode.modules.ChannelLayer`.

    References
    ----------
    .. [mindeeg] Chen, Z., Liu, Z., Qin, C., Yang, R., Tan, K. C., & Wu, J.
       (2026). MIND-EEG: Scaling EEG Foundation Models with 800k Hours of
       Heterogeneous Data. arXiv:2612.24072. https://arxiv.org/abs/2612.24072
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
        embed_dim: PositiveInt = 512,
        depth: PositiveInt = 22,
        num_heads: PositiveInt = 8,
        head_dim: PositiveInt = 64,
        mlp_dim_ratio: PositiveFloat = 2.66,
        patch_size: PositiveInt = 200,
        patch_overlap: NonNegativeInt = 20,
        on_non_divisible: Literal["pad", "crop", "error"] = "crop",
        geometry_hidden_dim: PositiveInt = 128,
        region_temperature: PositiveFloat = 0.35,
        head_radius: PositiveFloat = 0.095,
        rope_base: PositiveFloat = 10000.0,
        rotary_fraction: Annotated[float, Field(gt=0.0, le=1.0)] = 1.0,
        pooling: Literal["attention", "mean"] = "attention",
        channel_system: str | None = "10-5",
        activation: type[nn.Module] = nn.GELU,
        drop_prob: Probability = 0.1,
        norm_eps: PositiveFloat = 1e-6,
        layer_norm_eps: PositiveFloat = 1e-5,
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

        check_bounds(patch_overlap=patch_overlap, patch_size=patch_size, strict=True)
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )
        # Even rotary feature width: RoPE rotates adjacent feature pairs.
        rotary_dim = int(head_dim * rotary_fraction)
        rotary_dim -= rotary_dim % 2
        if rotary_dim < 2:
            raise ValueError(
                f"int(head_dim * rotary_fraction) must contain at least one even "
                f"pair (>= 2), got {rotary_dim} for head_dim={head_dim}, "
                f"rotary_fraction={rotary_fraction}."
            )
        # Gated FFN hidden width from embed_dim and mlp_dim_ratio.
        mlp_dim = int(embed_dim * mlp_dim_ratio)
        if mlp_dim < 1:
            raise ValueError(
                f"int(embed_dim * mlp_dim_ratio) must be >= 1, got {mlp_dim} for "
                f"embed_dim={embed_dim}, mlp_dim_ratio={mlp_dim_ratio}."
            )

        # Pretrained checkpoints expect 200 Hz; default to 200 Hz if unspecified.
        warn_if_sfreq_differs("MINDEEG", self._sfreq, 200.0)
        sampling_rate = float(self._sfreq) if self._sfreq is not None else 200.0
        patch_stride = patch_size - patch_overlap

        known_n_times = self._signal_param("n_times")
        if known_n_times is not None:
            patch_count(known_n_times, patch_size, on_non_divisible, patch_stride)

        # Resolve 23-D endpoint geometry per channel from chs_info on the head sphere.
        channel_geometry = _resolve_mind_geometry(
            self.chs_info,
            channel_system=channel_system,
            head_radius=head_radius,
            region_temperature=region_temperature,
            eps=norm_eps,
        )

        self.encoder = _MINDEncoder(
            channel_geometry=channel_geometry,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            mlp_dim=mlp_dim,
            patch_size=patch_size,
            patch_stride=patch_stride,
            on_non_divisible=on_non_divisible,
            sampling_rate=sampling_rate,
            geometry_hidden_dim=geometry_hidden_dim,
            n_regions=len(_REGION_ANCHORS),
            rope_base=rope_base,
            activation=activation,
            norm_eps=norm_eps,
            layer_norm_eps=layer_norm_eps,
        )
        self.cls_query_token: Optional[nn.Parameter]
        if pooling == "attention":
            self.cls_query_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        else:
            self.cls_query_token = None

        # Downstream head matching OrangeP0P/eeg-arena finetune_model.py.
        self.final_layer = nn.Sequential(
            RMSNorm(embed_dim, eps=norm_eps),
            nn.Dropout(drop_prob),
            nn.Linear(embed_dim, self.n_outputs),
        )

        self._init_parameters()
        if on_non_divisible == "error":
            self._n_times_step = patch_stride
            self._n_times_offset = patch_size
        self._snaps_in_prepare_inputs = "pad_only"
        self._min_n_times = 1 if on_non_divisible == "pad" else patch_size

    def _init_parameters(self) -> None:
        """Draw ``cls_query_token`` from a standard normal distribution."""
        if self.cls_query_token is not None:
            nn.init.normal_(self.cls_query_token)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> Union[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """Encode EEG windows into class logits or pooled/token features.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch_size, n_chans, n_times)``.
        return_features : bool, default=False
            If ``True``, return ``{"features": pooled, "tokens": tokens,
            "cls_token": None}`` instead of the output of ``final_layer``.

        Returns
        -------
        torch.Tensor or dict
            Logits of shape ``(batch_size, n_outputs)``, or a dictionary with
            pooled ``"features"`` ``(batch_size, embed_dim)``, spatio-temporal
            ``"tokens"`` ``(batch_size, n_chans, n_patches, embed_dim)`` and
            ``"cls_token": None``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"MINDEEG expects 3D (batch, n_chans, n_times) input, got {x.ndim}D."
            )
        # Validate channel count against the resolved montage: (batch, C, n_times)
        check_n_chans(x, self.n_chans, "MINDEEG")

        # Tokenize and run the physical-time rotary Transformer: (batch, C, P, D)
        tokens = self.encoder(x)
        # Flatten channel-major token grid (unbind/cat keeps P dynamic in export): (batch, C * P, D)
        flat_tokens = torch.cat(tokens.unbind(1), dim=1)

        if self.cls_query_token is not None:
            # Broadcast learned query across the batch: (batch, 1, D)
            query = self.cls_query_token.expand(flat_tokens.shape[0], -1, -1)
            # Scaled dot-product query attention scores: (batch, 1, C * P)
            scores = torch.matmul(query, flat_tokens.transpose(-1, -2)) * (
                self.embed_dim**-0.5
            )
            # Attention-weighted token sum: (batch, D)
            pooled = torch.matmul(torch.softmax(scores, dim=-1), flat_tokens).squeeze(1)
        else:
            # Mean pooling over all channel-patch tokens: (batch, D)
            pooled = flat_tokens.mean(dim=1)

        if return_features:
            return {"features": pooled, "tokens": tokens, "cls_token": None}

        # RMSNorm, dropout, and linear classification projection: (batch, n_outputs)
        return self.final_layer(pooled)


class _ElectrodeGeometry(nn.Module):
    """Project 23-D channel endpoint and regional features to ``embed_dim``.

    Steps, for channel geometry ``(n_chans, 7 + 2 * n_regions)``::

        1. Linear(geometry_dim, hidden_dim), activation -> (n_chans, hidden_dim)
        2. Linear(hidden_dim, embed_dim), LayerNorm     -> (n_chans, embed_dim)
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        n_regions: int,
        activation: type[nn.Module],
        layer_norm_eps: float,
    ) -> None:
        super().__init__()
        # 3 center + 3 directed span + 1 bipolar flag + 2 * n_regions memberships
        geometry_dim = 7 + 2 * n_regions
        self.net = nn.Sequential(
            nn.Linear(geometry_dim, hidden_dim),
            activation(),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim, eps=layer_norm_eps),
        )

    def forward(self, channel_geometry: torch.Tensor) -> torch.Tensor:
        # Project precomputed per-channel geometry vectors: (n_chans, embed_dim)
        return self.net(channel_geometry)


class _TemporalRotaryAttention(nn.Module):
    """Pre-RMSNorm multi-head self-attention with physical-time RoPE. Private:
    ``braindecode.modules`` attentions fix ``head_dim = dim // num_heads``,
    rotate integer indices rather than physical seconds, and use different
    parameter names from the released MIND-EEG checkpoints.

    Steps, for tokens ``x (batch, n_tokens, dim)`` and ``time_positions (n_tokens,)``::

        1. RMSNorm, bias-free to_qkv, split into H heads -> q, k, v (batch, H, n_tokens, head_dim)
        2. Physical-time RoPE on first rotary_dim dims   -> q, k (batch, H, n_tokens, head_dim)
        3. Scaled dot-product attention across tokens    -> (batch, H, n_tokens, head_dim)
        4. Concatenate heads, bias-free to_out           -> (batch, n_tokens, dim)
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        rotary_dim: int,
        rope_base: float,
        norm_eps: float,
    ) -> None:
        super().__init__()
        inner_dim = num_heads * head_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.rope_base = rope_base
        self.norm = RMSNorm(dim, eps=norm_eps)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, time_positions: torch.Tensor) -> torch.Tensor:
        batch_size, n_tokens, _ = x.shape
        # Pre-norm and fused QKV projection: (batch, n_tokens, 3 * H * head_dim)
        qkv = self.to_qkv(self.norm(x))
        # Split Q, K, V and reshape heads: each (batch, H, n_tokens, head_dim)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch_size, n_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, n_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, n_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute rotary phases in at least float32: (1, 1, n_tokens, rotary_dim)
        angle_dtype = torch.promote_types(q.dtype, torch.float32)
        inv_freq = rotary_frequencies(
            self.rotary_dim, self.rope_base, device=q.device, dtype=angle_dtype
        )
        angles = rotary_angles(
            time_positions.to(angle_dtype), inv_freq, interleaved=True
        )
        cos = angles.cos()[None, None, :, :].to(q.dtype)
        sin = angles.sin()[None, None, :, :].to(q.dtype)

        # Rotate the active prefix and leave any pass-through suffix untouched
        q = torch.cat(
            (
                apply_rotary(q[..., : self.rotary_dim], cos, sin),
                q[..., self.rotary_dim :],
            ),
            dim=-1,
        )
        k = torch.cat(
            (
                apply_rotary(k[..., : self.rotary_dim], cos, sin),
                k[..., self.rotary_dim :],
            ),
            dim=-1,
        )

        # Multi-head scaled dot-product attention: (batch, H, n_tokens, head_dim)
        out = scaled_dot_product_attention(q, k, v)
        # Merge heads and project back to embed_dim: (batch, n_tokens, dim)
        return self.to_out(out.transpose(1, 2).flatten(2))


class _MINDEncoder(nn.Module):
    """Overlapping patch tokenizer, topographic embedding, and rotary Transformer.

    Steps, for input ``x (batch, n_chans, n_times)``::

        1. Pad or crop time axis to whole strides -> (batch, n_chans, tiled_times)
        2. Unfold sliding patches (W, step S)     -> (batch, n_chans, n_patches, W)
        3. Linear patch projection + geometry MLP -> (batch, n_chans * n_patches, D)
        4. Transformer layers with time RoPE (s)  -> (batch, n_chans, n_patches, D)
    """

    def __init__(
        self,
        channel_geometry: np.ndarray,
        embed_dim: int,
        depth: int,
        num_heads: int,
        head_dim: int,
        rotary_dim: int,
        mlp_dim: int,
        patch_size: int,
        patch_stride: int,
        on_non_divisible: str,
        sampling_rate: float,
        geometry_hidden_dim: int,
        n_regions: int,
        rope_base: float,
        activation: type[nn.Module],
        norm_eps: float,
        layer_norm_eps: float,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.on_non_divisible = on_non_divisible
        self.sampling_rate = sampling_rate

        # Non-persistent so checkpoints load onto any downstream montage.
        self.register_buffer(
            "channel_geometry",
            torch.tensor(channel_geometry, dtype=torch.float32),
            persistent=False,
        )
        self.to_patch_embedding = nn.Sequential(nn.Linear(patch_size, embed_dim))
        self.geometry_encoder = _ElectrodeGeometry(
            embed_dim=embed_dim,
            hidden_dim=geometry_hidden_dim,
            n_regions=n_regions,
            activation=activation,
            layer_norm_eps=layer_norm_eps,
        )
        # Key layout matches encoder.transformer.layers.<i>.{0,1} in released weights.
        self.transformer = nn.ModuleDict(
            {
                "layers": nn.ModuleList(
                    [
                        nn.ModuleList(
                            [
                                _TemporalRotaryAttention(
                                    dim=embed_dim,
                                    num_heads=num_heads,
                                    head_dim=head_dim,
                                    rotary_dim=rotary_dim,
                                    rope_base=rope_base,
                                    norm_eps=norm_eps,
                                ),
                                nn.Sequential(
                                    OrderedDict(
                                        net=nn.Sequential(
                                            RMSNorm(embed_dim, eps=norm_eps),
                                            nn.Linear(
                                                embed_dim, mlp_dim * 2, bias=False
                                            ),
                                            GatedLinearUnit(activation),
                                            nn.Linear(mlp_dim, embed_dim, bias=False),
                                        )
                                    )
                                ),
                            ]
                        )
                        for _ in range(depth)
                    ]
                )
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.on_non_divisible == "crop":
            # Strided conv2d drops trailing samples directly without a modulo guard
            if x.size(-1) < self.patch_size:
                raise ValueError(
                    f"Need at least one full patch of {self.patch_size} samples, "
                    f"got {x.size(-1)}."
                )
        else:
            # Pad or validate non-divisible time axis: (batch, C, tiled_times)
            x = pad_or_crop_to_patches(
                x, self.patch_size, self.on_non_divisible, self.patch_stride
            )
        # Linearly project sliding patches via 1xW conv2d (avoids unfold export guards):
        # (batch, 1, C, tiled_times) -> (batch, D, C, P) -> (batch, C, P, D)
        patch_linear = self.to_patch_embedding[0]
        projected = F.conv2d(
            x.unsqueeze(1),
            patch_linear.weight[:, None, None, :],
            patch_linear.bias,
            stride=(1, self.patch_stride),
        ).permute(0, 2, 3, 1)
        n_chans = projected.size(1)
        n_patches = projected.size(2)

        # Topographic embedding per channel: (C, embed_dim)
        spatial = self.geometry_encoder(self.channel_geometry.to(x.dtype))
        # Sum patch and spatial embeddings; cat over channels keeps P dynamic: (batch, C * P, D)
        channel_tokens = projected + spatial.unsqueeze(1)
        tokens = torch.cat(channel_tokens.unbind(1), dim=1)

        # Physical patch start times in seconds (at least float32): (C * P,)
        time_dtype = torch.promote_types(x.dtype, torch.float32)
        single_times = torch.arange(n_patches, device=x.device, dtype=time_dtype) * (
            self.patch_stride / self.sampling_rate
        )
        patch_times = torch.cat([single_times for _ in range(n_chans)], dim=0)

        # Residual pre-RMSNorm attention and gated feed-forward layers: (batch, C * P, D)
        for layer in self.transformer["layers"]:
            tokens = layer[0](tokens, patch_times) + tokens
            tokens = layer[1](tokens) + tokens

        # Restore channel and temporal patch axes without symbolic division: (batch, C, P, D)
        return torch.stack(
            [
                tokens[:, ch_idx * n_patches : (ch_idx + 1) * n_patches]
                for ch_idx in range(n_chans)
            ],
            dim=1,
        )


# Short montage aliases accepted by ``channel_system``, from
# ``PUBLIC_SYSTEM_MAP`` in ``OrangeP0P/mind-eeg/models/coordinates.py``.
_SYSTEM_ALIASES: dict[str, str] = {
    "19": "standard_1020",
    "10-20": "standard_1020",
    "10-10": "standard_1005",
    "10-5": "standard_1005",
}

# Ordered fallback list of the 26 MNE built-in montage systems in MIND-EEG's
# common-head coordinate registry (``DEFAULT_FALLBACK_SYSTEM_PRIORITY``).
_FALLBACK_SYSTEMS: tuple[str, ...] = (
    "standard_1005",
    "standard_1020",
    "standard_alphabetic",
    "standard_postfixed",
    "standard_prefixed",
    "standard_primed",
    "biosemi16",
    "biosemi32",
    "biosemi64",
    "biosemi128",
    "biosemi160",
    "biosemi256",
    "easycap-M1",
    "easycap-M10",
    "easycap-M43",
    "EGI_256",
    "GSN-HydroCel-32",
    "GSN-HydroCel-64_1.0",
    "GSN-HydroCel-65_1.0",
    "GSN-HydroCel-128",
    "GSN-HydroCel-129",
    "GSN-HydroCel-256",
    "GSN-HydroCel-257",
    "mgh60",
    "mgh70",
    "brainproducts-RNP-BA-128",
)

# Fitted head-frame sphere centers (in metres) per MNE montage family, from
# ``mapping.fit_families`` in MIND-EEG's ``channel_positions_head.json`` v1.0.0.
# Subtracting the family center from MNE's head-frame electrode positions and
# projecting to ``head_radius = 0.095`` m reproduces all 3,081 registry entries
# to 12-decimal JSON precision (max difference < 8e-9 m).
_SYSTEM_SPHERE_CENTERS: dict[str, tuple[float, float, float]] = {
    **dict.fromkeys(
        (
            "standard_1005",
            "standard_1020",
            "standard_alphabetic",
            "standard_postfixed",
            "standard_prefixed",
            "standard_primed",
            "mgh60",
            "mgh70",
        ),
        (-0.000990859804, 0.0147581505, 0.039311294419),
    ),
    **dict.fromkeys(
        (
            "biosemi16",
            "biosemi32",
            "biosemi64",
            "biosemi128",
            "biosemi160",
            "biosemi256",
            "easycap-M1",
            "easycap-M10",
            "easycap-M43",
            "brainproducts-RNP-BA-128",
        ),
        (0.0, 0.0, 0.040148734865),
    ),
    "EGI_256": (0.0, 0.008913892658, 0.041775437017),
    "GSN-HydroCel-32": (0.0, 0.004903283459, 0.033098210915),
    "GSN-HydroCel-64_1.0": (0.0, 0.004398558381, 0.037551480671),
    "GSN-HydroCel-65_1.0": (0.0, 0.004398558381, 0.037551480671),
    "GSN-HydroCel-128": (0.0, 0.003450454704, 0.034578198261),
    "GSN-HydroCel-129": (0.0, 0.003450454704, 0.034578198261),
    "GSN-HydroCel-256": (0.0, 0.002319664814, 0.026805908973),
    "GSN-HydroCel-257": (0.0, 0.002319664814, 0.026805908973),
}

# The two ``mne_overlay`` entries in MIND-EEG's ``channel_positions_head.json``:
# ``T1`` and ``T2`` inside ``standard_1020`` come from ``standard_postfixed``.
_OVERLAY_CHANNELS: dict[str, tuple[tuple[str, str], ...]] = {
    "standard_1020": (("T1", "standard_postfixed"), ("T2", "standard_postfixed")),
}

# Eight 10-05 cortical region anchor electrodes (``REGION_ANCHORS`` in MIND-EEG).
_REGION_ANCHORS: tuple[str, ...] = ("F3", "F4", "C3", "C4", "T7", "T8", "P3", "P4")


@lru_cache(maxsize=None)
def _raw_montage_head_positions(system_id: str) -> dict[str, np.ndarray]:
    """MNE head-frame electrode positions (metres) for one built-in montage."""
    montage = mne.channels.make_standard_montage(resolve_montage_name(system_id))
    montage.apply_trans(mne.channels.compute_native_head_t(montage))
    return dict(montage.get_positions()["ch_pos"])


@lru_cache(maxsize=None)
def _system_unit_directions(system_id: str) -> dict[str, np.ndarray]:
    """Uppercase electrode name -> unit vector on MIND-EEG's common head sphere."""
    center = np.asarray(_SYSTEM_SPHERE_CENTERS[system_id], dtype=np.float64)
    positions = dict(_raw_montage_head_positions(system_id))
    for ch_name, donor_system in _OVERLAY_CHANNELS.get(system_id, ()):
        positions[ch_name] = _raw_montage_head_positions(donor_system)[ch_name]
    directions: dict[str, np.ndarray] = {}
    for ch_name, xyz in positions.items():
        centered = xyz - center
        directions[ch_name.upper()] = centered / np.linalg.norm(centered)
    return directions


def _lookup_endpoint(
    system_id: str | None, name: str, head_radius: float
) -> np.ndarray | None:
    """Resolve one electrode name to ``(3,)`` float32 metres on the sphere."""
    key = name.strip().upper()
    if not key:
        return None
    if system_id is not None:
        unit = _system_unit_directions(system_id).get(key)
        if unit is not None:
            return (head_radius * unit).astype(np.float32)
    for fallback in _FALLBACK_SYSTEMS:
        unit = _system_unit_directions(fallback).get(key)
        if unit is not None:
            return (head_radius * unit).astype(np.float32)
    return None


def _split_bipolar(
    system_id: str | None, payload: str, head_radius: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Split ``A-B`` when there is a unique hyphen with two known endpoints."""
    candidates = []
    for idx, char in enumerate(payload):
        if char != "-" or idx == 0 or idx == len(payload) - 1:
            continue
        end_a = _lookup_endpoint(system_id, payload[:idx], head_radius)
        end_b = _lookup_endpoint(system_id, payload[idx + 1 :], head_radius)
        if end_a is not None and end_b is not None:
            candidates.append((end_a, end_b))
    return candidates[0] if len(candidates) == 1 else None


def _region_membership(
    positions: np.ndarray,
    anchors: np.ndarray,
    temperature: float,
    eps: float,
) -> np.ndarray:
    """Soft geodesic Gaussian membership over the eight cortical anchors."""
    unit_pos = positions / np.maximum(
        np.linalg.norm(positions, axis=-1, keepdims=True), eps
    )
    unit_anc = anchors / np.maximum(
        np.linalg.norm(anchors, axis=-1, keepdims=True), eps
    )
    cosine = np.einsum("...d,rd->...r", unit_pos, unit_anc)
    distance = np.arccos(np.clip(cosine, -1.0 + eps, 1.0 - eps))
    logits = -(distance**2) / (2.0 * temperature**2)
    logits -= logits.max(axis=-1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights.astype(np.float32)


def _resolve_mind_geometry(
    chs_info: list[dict],
    *,
    channel_system: str | None,
    head_radius: float,
    region_temperature: float,
    eps: float,
) -> np.ndarray:
    """Return ``(n_chans, 23)`` float32 geometry features for ``chs_info``."""
    system_id: str | None = None
    if channel_system is not None:
        cleaned = str(channel_system).strip().removeprefix("inferred:")
        if cleaned and cleaned.lower() != "all":
            system_id = _SYSTEM_ALIASES.get(cleaned, cleaned)
            if system_id not in _SYSTEM_SPHERE_CENTERS:
                raise ValueError(
                    f"Unknown channel_system={channel_system!r}. Choose None, 'all', "
                    f"one of {tuple(_SYSTEM_ALIASES)}, or one of {_FALLBACK_SYSTEMS}."
                )

    default_center = np.asarray(
        _SYSTEM_SPHERE_CENTERS["standard_1005"], dtype=np.float64
    )
    a_list: list[np.ndarray] = []
    b_list: list[np.ndarray] = []
    valid_list: list[bool] = []
    unresolved: list[str] = []

    for ch in chs_info:
        raw_name = str(ch.get("ch_name", "")).strip()
        payload = raw_name.split(":", 1)[1].strip() if ":" in raw_name else raw_name
        # Try exact MIND-EEG payload first, then strip common EDF prefixes/suffixes.
        stripped = re.sub(r"^eeg\s+|-(ref|le|ar)$", "", payload, flags=re.I).strip()
        candidates = (payload,) if stripped == payload else (payload, stripped)

        resolved = False
        for candidate in candidates:
            point = _lookup_endpoint(system_id, candidate, head_radius)
            if point is not None:
                a_list.append(point)
                b_list.append(np.zeros(3, dtype=np.float32))
                valid_list.append(False)
                resolved = True
                break
            pair = _split_bipolar(system_id, candidate, head_radius)
            if pair is not None:
                a_list.append(pair[0])
                b_list.append(pair[1])
                valid_list.append(True)
                resolved = True
                break

        if not resolved:
            loc = ch.get("loc")
            xyz = (
                np.asarray(loc, dtype=np.float64)[:3]
                if loc is not None and len(loc) >= 3
                else np.zeros(3, dtype=np.float64)
            )
            if np.isfinite(xyz).all() and np.abs(xyz).max() >= 1e-8:
                centered = xyz - default_center
                norm = np.linalg.norm(centered)
                if norm >= 1e-8:
                    a_list.append((head_radius * centered / norm).astype(np.float32))
                    b_list.append(np.zeros(3, dtype=np.float32))
                    valid_list.append(False)
                    resolved = True

        if not resolved:
            unresolved.append(raw_name)

    if unresolved:
        raise ValueError(
            "MINDEEG could not resolve electrode endpoints or valid 3D 'loc' "
            f"coordinates for channels: {unresolved} "
            f"(channel_system={channel_system!r})."
        )

    a = np.stack(a_list, axis=0)
    b = np.stack(b_list, axis=0)
    valid = np.asarray(valid_list, dtype=np.bool_)
    anchors = np.stack(
        [
            _lookup_endpoint("standard_1005", anchor, head_radius)
            for anchor in _REGION_ANCHORS
        ],
        axis=0,
    )
    region_a = _region_membership(a, anchors, region_temperature, eps)
    region_b = np.zeros_like(region_a)
    if valid.any():
        region_b[valid] = _region_membership(b[valid], anchors, region_temperature, eps)

    valid_col = valid[:, None]
    center = np.where(valid_col, 0.5 * (a + b), a).astype(np.float32)
    vector = np.where(valid_col, a - b, np.zeros_like(a)).astype(np.float32)
    bipolar = valid_col.astype(np.float32)
    coverage = np.where(valid_col, 0.5 * (region_a + region_b), region_a).astype(
        np.float32
    )
    difference = np.where(
        valid_col, region_a - region_b, np.zeros_like(region_a)
    ).astype(np.float32)
    return np.concatenate((center, vector, bipolar, coverage, difference), axis=-1)
