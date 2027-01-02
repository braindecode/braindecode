# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""MdJPT multi-dataset affective EEG channel-independent patch transformer."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Annotated, Literal

import mne
import numpy as np
import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    check_bounds,
    check_divisible,
    check_n_chans,
)
from braindecode.modules import (
    FeedForwardBlock,
    PostNormTransformerBlock,
    PreNormBlock,
    TimmAttention,
    TimmMlp,
)
from braindecode.util import resolve_montage_name


class MdJPT(EEGModuleMixin, nn.Module):
    r"""MdJPT from Zhang et al (2025) [zhang2025mdjpt]_.

    :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    :Application: Emotion Recognition
    :Modality: EEG
    :Task: Prediction, Embedding
    :Sampling rate: 125 Hz
    :Inputs: n_chans, n_outputs, n_times

    .. figure:: ../_static/model/mdjpt_arch.png
       :align: center
       :alt: MdJPT Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of **MdJPT** (*Multi-dataset Joint
    Pre-training Transformer* for emotional EEG decoding) from Zhang et al.
    (*NeurIPS*, 2025) [zhang2025mdjpt]_.

    .. rubric:: Architecture Overview

    ``MdJPT`` optionally aligns heterogeneous scalp EEG montages onto the
    canonical 60-electrode unified affective-EEG grid using 3-D spherical
    inverse-distance weighting derived from MNE ``standard_1005`` coordinates,
    normalizes each trial and channel independently along time with reversible
    instance normalization (``RevIN``), partitions each channel into strided
    temporal patches, encodes per-channel patch sequences with a shared
    channel-independent PatchTST transformer backbone, and classifies the
    pooled representations with a three-layer MLP readout::

        (batch, n_chans, n_times)
          -> channel_aligner (identity or 3-D spherical IDW -> C_m channels)
          -> revin_layer (per-trial, per-channel temporal RevIN)
          -> padding_patch_layer + unfold(patch_size, patch_stride)
               -> (batch, C_m, N_p, patch_size)
          -> patch_proj (Linear) + pos_embed + embed_drop
               -> (batch * C_m, N_p, embed_dim)
          -> encoder_layers[0..n_layers-1] (PostNorm or PreNorm Transformer)
               -> (batch, C_m, embed_dim, N_p)
          -> pool ("mean" over N_p or "flatten") -> head_mlp -> final_layer
               -> (batch, n_outputs)

    Here ``C_m`` is ``60`` when ``align_channels=True`` and ``n_chans``
    otherwise, and ``N_p = (n_times - patch_size) // patch_stride + 1``
    (plus ``1`` when ``padding_patch="end"``).

    .. rubric:: Macro Components

    - ``MdJPT.channel_aligner`` **(Optional 3-D Scalp Montage Aligner)**

      - *Operations:* Identity when ``align_channels=False`` or when input
        channels already match the 60 canonical electrodes in order; otherwise
        a fixed linear map :math:`W \in \mathbb{R}^{60 \times C}` built
        in-memory from ``chs_info`` and MNE ``standard_1005`` head-frame
        positions, copying matched electrodes exactly and interpolating missing
        sites from their ``n_interp_neighbors`` nearest 3-D neighbors by
        inverse-distance weighting :math:`w_j \propto \max(d_j, \epsilon)^{-p}`.
      - *Role:* Harmonizes heterogeneous emotional EEG datasets (such as SEED,
        SEED-IV, SEED-V, SEED-VII, FACED, and DEAP) onto a shared 60-electrode
        scalp space without external coordinate files.

    - ``MdJPT.revin_layer`` **(Per-Trial Reversible Instance Normalization)**

      - *Operations:* Stateless per-sample, per-channel temporal normalization
        :math:`\tilde{x}_{b,c,t} = \gamma_c \frac{x_{b,c,t} - \mu_{b,c}}{\sqrt{\sigma^2_{b,c} + \varepsilon}} + \beta_c`
        with detached mean/standard deviation along time (or subtracting the
        last sample when ``subtract_last=True``), keeping every sample in a
        batch strictly independent.
      - *Role:* Mitigates trial- and subject-level amplitude and baseline
        shifts across multi-dataset affective EEG recordings.

    - ``MdJPT.patch_proj`` and ``MdJPT.pos_embed`` **(Channel-Independent Patch Stem)**

      - *Operations:* Optional end replication padding, strided unfolding into
        ``(batch, C_m, N_p, patch_size)``, linear projection ``W_P`` to
        ``embed_dim``, additive learned positional encoding ``W_pos`` of shape
        ``(N_p, embed_dim)`` drawn from ``Uniform(-pos_init_bound, pos_init_bound)``,
        and residual dropout.
      - *Role:* Converts local EEG waveforms into temporal patch tokens while
        sharing temporal weights across all channels.

    - ``MdJPT.encoder_layers`` **(PatchTST Transformer Encoder)**

      - *Operations:* ``n_layers`` shared
        :class:`~braindecode.modules.PostNormTransformerBlock` (when
        ``pre_norm=False``, matching ``TSTEncoderLayer`` with ``LayerNorm``) or
        :class:`~braindecode.modules.PreNormBlock` (when ``pre_norm=True``)
        stages built from :class:`~braindecode.modules.TimmAttention` and
        :class:`~braindecode.modules.FeedForwardBlock` /
        :class:`~braindecode.modules.TimmMlp`.
      - *Role:* Captures long-range affective temporal dependencies across
        patches within each electrode channel.

    - ``MdJPT.head_mlp`` and ``MdJPT.final_layer`` **(Three-Layer MLP Readout)**

      - *Operations:* Temporal mean pooling over ``N_p`` (``pool="mean"``,
        matching ``cal_fea(mode="me")``) or full flattening (``pool="flatten"``),
        followed by two hidden linear-activation-dropout blocks
        (``head_hidden_dim`` then ``head_hidden_dim // 2``, matching
        ``simpleNN3``) and linear ``final_layer`` to ``n_outputs``.
      - *Role:* Maps channel-aggregated temporal representations to affective
        class logits or regression targets.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Overlapping strided patching (``patch_size``,
      ``patch_stride``) preserves local waveform morphology while learned
      positional embeddings and multi-head self-attention model multi-second
      emotional dynamics.
    - **Spatial:** Channel-independent temporal encoding shares weights across
      electrodes, optional 3-D spherical/IDW alignment maps arbitrary 10-05
      montages onto the 60 canonical affective electrodes, and the readout MLP
      fuses all channels jointly.
    - **Spectral:** Linear patch projection across raw time-domain segments
      learns data-driven local frequency filters directly from multi-band EEG.

    .. rubric:: Additional Mechanisms

    - **Batch independence:** Normalization in ``revin_layer`` and
      ``LayerNorm`` inside ``encoder_layers`` operate strictly per sample,
      with no cross-batch statistics or batch-size-one instability.
    - **Scope:** Cross-dataset contrastive and covariance alignment
      pre-training losses (SimCLR/CLISA and CDA) are training objectives
      outside this architecture class.

    Parameters
    ----------
    patch_size : int, default=32
        Number of time samples per temporal patch (``patch_len`` in
        ``PatchTST_single_backbone``; ``patch_size=32`` in the paper config).
    patch_stride : int, default=6
        Step size in samples between consecutive temporal patches (``stride``
        in ``PatchTST_single_backbone``; ``patch_stride=6`` in the paper
        config).
    padding_patch : {"end"} or None, default=None
        When ``"end"``, appends ``patch_stride`` replicated samples at the end
        of the window before unfolding (``padding_patch`` in
        ``PatchTST_single_backbone``).
    embed_dim : int, default=128
        Patch token embedding width (``d_model`` in
        ``PatchTST_single_backbone``). Must be divisible by ``n_heads``.
    n_heads : int, default=8
        Number of self-attention heads in ``encoder_layers``.
    n_layers : int, default=3
        Number of PatchTST transformer encoder layers (``n_layers`` in
        ``PatchTST_single_backbone``).
    mlp_ratio : float, default=2.0
        Feed-forward hidden-width multiplier relative to ``embed_dim`` when
        ``ffn_dim`` is ``None`` (gives ``d_ff=256`` for ``embed_dim=128``).
    ffn_dim : int or None, default=None
        Explicit feed-forward hidden width (``d_ff`` in
        ``PatchTST_single_backbone``). Overrides ``mlp_ratio`` when provided.
    pre_norm : bool, default=False
        Use :class:`~braindecode.modules.PreNormBlock` when ``True`` or
        post-norm :class:`~braindecode.modules.PostNormTransformerBlock` when
        ``False`` (``pre_norm`` in ``PatchTST_single_backbone``).
    qkv_bias : bool, default=True
        Include bias terms in the attention QKV projections.
    attn_drop_prob : float, default=0.0
        Dropout probability on self-attention weights (``attn_dropout`` in
        ``PatchTST_single_backbone``).
    drop_prob : float, default=0.0
        Residual and feed-forward dropout probability in the transformer
        encoder (``dropout`` in ``PatchTST_single_backbone``).
    revin : bool, default=True
        Enable per-trial, per-channel reversible instance normalization before
        patching.
    revin_affine : bool, default=True
        Include learnable per-channel scale and shift parameters in ``RevIN``
        (``affine`` in ``RevIN``).
    revin_eps : float, default=1e-5
        Numerical stability floor added to temporal variance inside ``RevIN``
        (``eps`` in ``RevIN``).
    subtract_last : bool, default=False
        Center each trial by its final time sample instead of its temporal
        mean inside ``RevIN``.
    align_channels : bool, default=False
        When ``True``, project input channels onto the canonical 60-electrode
        unified affective-EEG montage using 3-D spherical/IDW alignment from
        ``chs_info`` and MNE ``standard_1005`` coordinates (identity if input
        channels already match the canonical 60-channel order).
    n_interp_neighbors : int, default=3
        Maximum number of nearest positioned input electrodes averaged per
        missing canonical channel when ``align_channels=True``.
    interp_power : float, default=2.0
        Inverse-distance weighting exponent for 3-D channel interpolation;
        ``0.0`` computes an unweighted mean over the ``n_interp_neighbors``
        nearest electrodes.
    interp_eps : float, default=1e-6
        Distance floor for inverse-distance weighting during channel alignment.
    pool : {"mean", "flatten"}, default="mean"
        Temporal aggregation across patches before ``head_mlp``: ``"mean"``
        averages over ``n_patches`` per channel (matching ``cal_fea("me")``)
        and ``"flatten"`` flattens all ``(n_model_chans, embed_dim, n_patches)``.
    head_hidden_dim : int, default=128
        First hidden width of the three-layer MLP readout (``hidden_dim`` in
        ``simpleNN3``); the second hidden layer has width
        ``head_hidden_dim // 2``. Must be at least ``2``.
    head_drop_prob : float, default=0.1
        Dropout probability in ``head_mlp`` (``dropout`` in ``simpleNN3``).
    pos_init_bound : float, default=0.02
        Half-width of the uniform initialization ``[-b, b]`` for ``pos_embed``
        (matching ``positional_encoding("zeros")``).
    activation : type[nn.Module], default=nn.GELU
        Activation class used in the transformer feed-forward sub-layers.
    head_activation : type[nn.Module], default=nn.ReLU
        Activation class used in ``head_mlp`` (``F.relu`` in ``simpleNN3``).

    References
    ----------
    .. [zhang2025mdjpt] Zhang, Q., Zhong, J., Li, Z., Shen, X., & Liu, Q.
       (2025). Multi-dataset Joint Pre-training of Emotional EEG Enables
       Generalizable Affective Computing. Advances in Neural Information
       Processing Systems (NeurIPS 2025).
       https://doi.org/10.52202/085713-5515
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
        patch_size: PositiveInt = 32,
        patch_stride: PositiveInt = 6,
        padding_patch: Literal["end"] | None = None,
        embed_dim: PositiveInt = 128,
        n_heads: PositiveInt = 8,
        n_layers: PositiveInt = 3,
        mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 2.0,
        ffn_dim: PositiveInt | None = None,
        pre_norm: bool = False,
        qkv_bias: bool = True,
        attn_drop_prob: Probability = 0.0,
        drop_prob: Probability = 0.0,
        revin: bool = True,
        revin_affine: bool = True,
        revin_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        subtract_last: bool = False,
        align_channels: bool = False,
        n_interp_neighbors: PositiveInt = 3,
        interp_power: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 2.0,
        interp_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        pool: Literal["mean", "flatten"] = "mean",
        head_hidden_dim: PositiveInt = 128,
        head_drop_prob: Probability = 0.1,
        pos_init_bound: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.02,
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

        for act_name, act_cls in (
            ("activation", activation),
            ("head_activation", head_activation),
        ):
            if not isinstance(act_cls, type) or not issubclass(act_cls, nn.Module):
                raise ValueError(
                    f"{act_name} must be an nn.Module subclass, got {act_cls!r}."
                )
        if head_hidden_dim < 2:
            raise ValueError(
                "head_hidden_dim must be at least 2 so head_hidden_dim // 2 >= 1, "
                f"got {head_hidden_dim}."
            )
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        check_bounds(patch_size=patch_size, n_times=self.n_times)

        self.patch_size = int(patch_size)
        self.patch_stride = int(patch_stride)
        self.padding_patch = padding_patch
        self.embed_dim = int(embed_dim)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.mlp_ratio = float(mlp_ratio)
        self.ffn_dim = (
            int(ffn_dim)
            if ffn_dim is not None
            else max(1, int(round(self.embed_dim * self.mlp_ratio)))
        )
        self.pre_norm = bool(pre_norm)
        self.qkv_bias = bool(qkv_bias)
        self.attn_drop_prob = float(attn_drop_prob)
        self.drop_prob = float(drop_prob)
        self.revin = bool(revin)
        self.revin_affine = bool(revin_affine)
        self.revin_eps = float(revin_eps)
        self.subtract_last = bool(subtract_last)
        self.align_channels = bool(align_channels)
        self.n_interp_neighbors = int(n_interp_neighbors)
        self.interp_power = float(interp_power)
        self.interp_eps = float(interp_eps)
        self.pool = pool
        self.head_hidden_dim = int(head_hidden_dim)
        self.head_drop_prob = float(head_drop_prob)
        self.pos_init_bound = float(pos_init_bound)
        self.activation = activation
        self.head_activation = head_activation

        # Optional 3-D spherical/IDW scalp montage alignment onto 60 canonical sites
        if self.align_channels:
            align_matrix = _build_alignment_matrix(
                n_chans=self.n_chans,
                chs_info=self._signal_param("chs_info"),
                n_neighbors=self.n_interp_neighbors,
                interp_power=self.interp_power,
                interp_eps=self.interp_eps,
            )
            if align_matrix is None:
                self.channel_aligner: nn.Module = nn.Identity()
            else:
                self.channel_aligner = _SphericalChannelAligner(align_matrix)
            self.n_model_chans = len(_MDJPT_UNIFIED_CHANNELS)
        else:
            self.channel_aligner = nn.Identity()
            self.n_model_chans = self.n_chans

        # Per-trial reversible instance normalization along time
        if self.revin:
            self.revin_layer: nn.Module = _ReversibleInstanceScaler(
                num_features=self.n_model_chans,
                eps=self.revin_eps,
                affine=self.revin_affine,
                subtract_last=self.subtract_last,
            )
        else:
            self.revin_layer = nn.Identity()

        # Closed-form strided temporal patch count
        n_patches = (self.n_times - self.patch_size) // self.patch_stride + 1
        if self.padding_patch == "end":
            self.padding_patch_layer: nn.Module = nn.ReplicationPad1d(
                (0, self.patch_stride)
            )
            n_patches += 1
        else:
            self.padding_patch_layer = nn.Identity()
        self.n_patches = n_patches

        # Channel-independent linear patch projection + learned positional encoding
        self.patch_proj = nn.Linear(self.patch_size, self.embed_dim)
        self.pos_embed = nn.Parameter(torch.empty(self.n_patches, self.embed_dim))
        self.embed_drop = nn.Dropout(self.drop_prob)

        # Shared Braindecode transformer stages matching TSTEncoderLayer
        layers: list[nn.Module] = []
        for _ in range(self.n_layers):
            attn = TimmAttention(
                dim=self.embed_dim,
                num_heads=self.n_heads,
                qkv_bias=self.qkv_bias,
                attn_drop=self.attn_drop_prob,
                proj_drop=0.0,
                exact=True,
            )
            if self.pre_norm:
                mlp = TimmMlp(
                    in_features=self.embed_dim,
                    hidden_features=self.ffn_dim,
                    act_layer=self.activation,
                    drop=self.drop_prob,
                )
                layers.append(PreNormBlock(dim=self.embed_dim, attn=attn, mlp=mlp))
            else:
                ffn = FeedForwardBlock(
                    emb_size=self.embed_dim,
                    expansion=1,
                    hidden_features=self.ffn_dim,
                    drop_p=self.drop_prob,
                    activation=self.activation,
                )
                layers.append(
                    PostNormTransformerBlock(
                        dim=self.embed_dim,
                        attn=attn,
                        ffn=ffn,
                        drop_prob=self.drop_prob,
                    )
                )
        self.encoder_layers = nn.ModuleList(layers)

        # Three-layer MLP readout (simpleNN3) ending in final_layer
        readout_dim = (
            self.n_model_chans * self.embed_dim
            if self.pool == "mean"
            else self.n_model_chans * self.embed_dim * self.n_patches
        )
        second_hidden = self.head_hidden_dim // 2
        self.head_mlp = nn.Sequential(
            nn.Linear(readout_dim, self.head_hidden_dim),
            self.head_activation(),
            nn.Dropout(self.head_drop_prob),
            nn.Linear(self.head_hidden_dim, second_hidden),
            self.head_activation(),
            nn.Dropout(self.head_drop_prob),
        )
        self.final_layer = nn.Linear(second_hidden, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Draw ``pos_embed`` from ``Uniform(-pos_init_bound, pos_init_bound)``."""
        nn.init.uniform_(self.pos_embed, -self.pos_init_bound, self.pos_init_bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode affective EEG trials and predict class logits or targets.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Predictions of shape ``(batch, n_outputs)``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"MdJPT expects 3-D input (batch, n_chans, n_times), got {x.ndim}-D."
            )
        check_n_chans(x, self.n_chans, "MdJPT")

        # Align montage onto canonical 60 channels when enabled: (batch, C_m, n_times)
        x = self.channel_aligner(x)
        # Normalize each trial and channel along time: (batch, C_m, n_times)
        x = self.revin_layer(x)
        # Optional end replication padding: (batch, C_m, n_times_padded)
        x = self.padding_patch_layer(x)

        # Unfold into strided temporal patches: (batch, C_m, n_patches, patch_size)
        patches = x.unfold(dimension=-1, size=self.patch_size, step=self.patch_stride)
        # Project patches to token width: (batch, C_m, n_patches, embed_dim)
        tokens = self.patch_proj(patches)
        batch_size = x.shape[0]
        # Fold channels into batch axis for channel-independent attention: (batch * C_m, n_patches, embed_dim)
        tokens = tokens.reshape(
            batch_size * self.n_model_chans, self.n_patches, self.embed_dim
        )
        # Add learned patch positions and apply residual dropout: (batch * C_m, n_patches, embed_dim)
        tokens = self.embed_drop(tokens + self.pos_embed)

        # Contextualize temporal patch sequence: (batch * C_m, n_patches, embed_dim)
        for layer in self.encoder_layers:
            tokens = layer(tokens)

        # Restore channel and patch axes: (batch, C_m, embed_dim, n_patches)
        encoded = tokens.reshape(
            batch_size, self.n_model_chans, self.n_patches, self.embed_dim
        ).permute(0, 1, 3, 2)

        # Aggregate patches per channel or flatten all tokens: (batch, readout_dim)
        if self.pool == "mean":
            pooled = encoded.mean(dim=-1).flatten(start_dim=1)
        else:
            pooled = encoded.flatten(start_dim=1)

        # Three-layer MLP readout and final linear projection: (batch, n_outputs)
        hidden = self.head_mlp(pooled)
        return self.final_layer(hidden)


class _SphericalChannelAligner(nn.Module):
    """Fixed linear scalp-montage aligner using a precomputed 3-D IDW matrix.

    Steps: cast non-persistent alignment buffer ``weight`` to input dtype and
    multiply ``weight @ x`` across the channel axis.
    Input shape: ``(batch, n_chans, n_times)``.
    Output shape: ``(batch, n_canonical_chans, n_times)``.
    """

    def __init__(self, weight_matrix: np.ndarray) -> None:
        super().__init__()
        weight = torch.from_numpy(np.asarray(weight_matrix, dtype=np.float32)).to(
            torch.get_default_device()
        )
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Project input channels onto canonical scalp electrodes: (batch, C_m, n_times)
        return torch.matmul(self.weight.to(dtype=x.dtype), x)


class _ReversibleInstanceScaler(nn.Module):
    """Stateless per-trial, per-channel temporal reversible instance normalization.

    Steps: compute per-sample, per-channel temporal center (mean or last
    sample) and detached standard deviation ``sqrt(var + eps)``, standardize
    along time, and apply optional learnable per-channel affine scale and bias.
    Input shape: ``(batch, n_chans, n_times)``.
    Output shape: ``(batch, n_chans, n_times)``.
    """

    def __init__(
        self,
        num_features: int,
        eps: float,
        affine: bool,
        subtract_last: bool,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("affine_weight", None)
            self.register_parameter("affine_bias", None)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Reset learnable affine scale to ones and bias to zeros."""
        if self.affine_weight is not None and self.affine_bias is not None:
            nn.init.ones_(self.affine_weight)
            nn.init.zeros_(self.affine_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute detached temporal statistics per trial and channel: (batch, C, 1)
        if self.subtract_last:
            center = x[:, :, -1:]
        else:
            center = x.mean(dim=-1, keepdim=True).detach()
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        stdev = torch.sqrt(var + self.eps).detach()
        # Standardize each channel independently along time: (batch, C, n_times)
        x = (x - center) / stdev
        # Optional per-channel affine transform: (batch, C, n_times)
        weight = self.affine_weight
        bias = self.affine_bias
        if weight is not None and bias is not None:
            x = x * weight.view(1, -1, 1) + bias.view(1, -1, 1)
        return x


# Canonical 60-electrode unified affective-EEG scalp montage of MdJPT covering
# SEED, SEED-IV, SEED-V, SEED-VII, FACED, and DEAP (Zhang et al., NeurIPS 2025,
# config_multi.yaml ``uni_channels``).
_MDJPT_UNIFIED_CHANNELS: tuple[str, ...] = (
    "FP1",
    "FPZ",
    "FP2",
    "AF3",
    "AF4",
    "F7",
    "F5",
    "F3",
    "F1",
    "FZ",
    "F2",
    "F4",
    "F6",
    "F8",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FCZ",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "T7",
    "C5",
    "C3",
    "C1",
    "CZ",
    "C2",
    "C4",
    "C6",
    "T8",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPZ",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "P7",
    "P5",
    "P3",
    "P1",
    "PZ",
    "P2",
    "P4",
    "P6",
    "P8",
    "PO7",
    "PO5",
    "PO3",
    "POZ",
    "PO4",
    "PO6",
    "PO8",
    "O1",
    "OZ",
    "O2",
)

# Legacy 10-20 electrode synonyms mapped to modern 10-10 / 10-05 labels.
_LEGACY_CHANNEL_ALIASES: dict[str, str] = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}


def _normalize_channel_name(label: str) -> str:
    """Normalize an EEG electrode label for case-insensitive 10-05 matching."""
    norm = re.sub(r"^EEG[\s:_-]*", "", label.strip().upper())
    norm = re.sub(r"-(REF|LE|AR)$", "", norm)
    norm = re.sub(r"[^A-Z0-9]", "", norm)
    return _LEGACY_CHANNEL_ALIASES.get(norm, norm)


@lru_cache(maxsize=1)
def _standard_1005_positions() -> dict[str, np.ndarray]:
    """Head-frame 3-D positions (m) of MNE's ``standard_1005`` electrodes."""
    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    montage.apply_trans(mne.channels.compute_native_head_t(montage))
    return {
        _normalize_channel_name(name): np.asarray(pos, dtype=np.float64)
        for name, pos in montage.get_positions()["ch_pos"].items()
    }


def _unit_sphere_vectors(coords: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Project 3-D head-frame electrode coordinates onto the unit scalp sphere."""
    shifted = coords - center[None, :]
    norms = np.linalg.norm(shifted, axis=-1, keepdims=True)
    return shifted / np.maximum(norms, 1e-12)


def _build_alignment_matrix(
    n_chans: int,
    chs_info: list[dict] | None,
    n_neighbors: int,
    interp_power: float,
    interp_eps: float,
) -> np.ndarray | None:
    """Build the ``(60, n_chans)`` spherical/IDW montage alignment matrix.

    Returns ``None`` when the input channels already match
    ``_MDJPT_UNIFIED_CHANNELS`` in canonical order (identity mode).
    """
    n_canonical = len(_MDJPT_UNIFIED_CHANNELS)
    if chs_info is None:
        if n_chans == n_canonical:
            return None
        raise ValueError(
            f"align_channels=True requires chs_info when n_chans ({n_chans}) "
            f"does not match the {n_canonical} canonical MdJPT channels."
        )

    src_names = [
        _normalize_channel_name(str(ch.get("ch_name", ""))) for ch in chs_info[:n_chans]
    ]
    if len(src_names) == n_canonical and tuple(src_names) == _MDJPT_UNIFIED_CHANNELS:
        return None

    std_pos = _standard_1005_positions()
    tgt_coords = np.stack([std_pos[name] for name in _MDJPT_UNIFIED_CHANNELS], axis=0)
    # Template scalp sphere center from canonical 60-electrode coordinates
    sphere_center = tgt_coords.mean(axis=0)
    tgt_unit = _unit_sphere_vectors(tgt_coords, sphere_center)

    src_map: dict[str, int] = {}
    positioned_idx: list[int] = []
    positioned_xyz: list[np.ndarray] = []
    for idx, (ch, norm_name) in enumerate(zip(chs_info[:n_chans], src_names)):
        if norm_name and norm_name not in src_map:
            src_map[norm_name] = idx
        loc = ch.get("loc") if isinstance(ch, dict) else None
        xyz: np.ndarray | None = None
        if loc is not None:
            arr = np.asarray(loc, dtype=np.float64).ravel()
            if (
                arr.size >= 3
                and np.isfinite(arr[:3]).all()
                and np.linalg.norm(arr[:3]) > 1e-8
            ):
                xyz = arr[:3]
        if xyz is None and norm_name in std_pos:
            xyz = std_pos[norm_name]
        if xyz is not None:
            positioned_idx.append(idx)
            positioned_xyz.append(xyz)

    weight = np.zeros((n_canonical, n_chans), dtype=np.float64)
    has_positions = len(positioned_idx) > 0
    if has_positions:
        src_coords = np.stack(positioned_xyz, axis=0)
        src_unit = _unit_sphere_vectors(src_coords, sphere_center)
        # Geodesic angular distance on the unit scalp sphere
        cos_sim = np.clip(tgt_unit @ src_unit.T, -1.0, 1.0)
        geo_dist = np.arccos(cos_sim)
    else:
        geo_dist = np.empty((n_canonical, 0), dtype=np.float64)

    for t_idx, canonical_name in enumerate(_MDJPT_UNIFIED_CHANNELS):
        if canonical_name in src_map:
            weight[t_idx, src_map[canonical_name]] = 1.0
            continue
        if not has_positions:
            raise ValueError(
                "align_channels=True could not interpolate missing canonical "
                f"channel {canonical_name!r}: supply 3-D coordinates or "
                "standard 10-05 channel names in chs_info."
            )
        dists = geo_dist[t_idx]
        k = min(n_neighbors, len(positioned_idx))
        nearest_local = np.argpartition(dists, k - 1)[:k]
        nearest_local = nearest_local[np.argsort(dists[nearest_local])]
        nearest_dists = dists[nearest_local]
        if interp_power == 0.0:
            raw_w = np.ones(k, dtype=np.float64)
        else:
            raw_w = np.maximum(nearest_dists, interp_eps) ** (-interp_power)
        norm_w = raw_w / raw_w.sum()
        for local_pos, w_val in zip(nearest_local, norm_w):
            weight[t_idx, positioned_idx[int(local_pos)]] = float(w_val)

    return weight
