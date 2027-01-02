# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""TSMMF bidirectional cross-modal EEG-fNIRS transformer for affective BCI."""

from __future__ import annotations

from functools import partial
from typing import Annotated

import torch
import torch.nn.functional as F
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    Sizes,
    _disable_batch_norm_training_if_batch_size_one,
    check_bounds,
    check_divisible,
    check_n_chans,
)
from braindecode.modules import PreNormBlock, TimmMlp


class TSMMF(EEGModuleMixin, nn.Module):
    r"""TSMMF from Si et al (2025) [si2025tsmmf]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-warning:`Interpretability` :bdg-dark-line:`Channel`

    :Application: Emotion Recognition
    :Modality: EEG, fNIRS
    :Task: Prediction
    :Sampling rate: 250 Hz
    :Inputs: n_chans, n_outputs, n_times

    .. figure:: ../_static/model/tsmmf_arch.png
       :align: center
       :alt: TSMMF Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of **Temporal-Spatial Multimodal Fusion**
    (*TSMMF*), the bidirectional cross-modal EEG + fNIRS transformer for
    multimodal affective brain-computer interfaces introduced by Si et al.
    (*Expert Systems with Applications*, 2025) [si2025tsmmf]_.

    .. rubric:: Architecture Overview

    ``TSMMF`` splits a synchronized multimodal ``(batch, n_chans, n_times)``
    window into EEG and fNIRS channels, downsamples fNIRS by ``fnirs_stride``
    to its native hemodynamic rate, extracts four local convolutional token
    streams (EEG spatial, fNIRS spatial, EEG temporal, fNIRS temporal), encodes
    each stream with ``[CLS]``-prepended self-attention, constructs joint
    modality-typed temporal and spatial context sequences, performs
    bidirectional cross-modal attention, and combines modality-specific and
    cross-modal representations via learned softmax branch weights::

        (batch, n_chans, n_times)
          ├──> EEG (n_eeg, T_eeg)   ──> eeg_spatial_stem (C_eeg tokens) + eeg_temporal_stem (T'_eeg tokens)
          └──> fNIRS (n_fnirs, T_n) ──> fnirs_spatial_stem (C_n tokens) + fnirs_temporal_stem (T'_n tokens)
          -> 4 intra-modal [CLS] self-attention encoders (self_depth blocks)
          -> temporal_context & spatial_context (modality-type embedding + context_depth blocks)
          -> 4 bidirectional cross-modal encoders (cross_depth blocks querying joint context)
          -> 3 attention-weighted [CLS] pools:
               h_eeg   = Gate([CLS_eeg_temp, CLS_eeg_spat])
               h_fnirs = Gate([CLS_nirs_temp, CLS_nirs_spat])
               h_cross = Gate([CLS_eeg_t_x, CLS_nirs_t_x, CLS_eeg_s_x, CLS_nirs_s_x])
          -> weighted concat [w_1 * h_eeg, w_2 * h_fnirs, w_3 * h_cross] (w = softmax(branch_logits))
          -> head_drop -> final_layer -> (batch, n_outputs)

    .. rubric:: Macro Components

    - ``TSMMF.eeg_spatial_stem``, ``TSMMF.fnirs_spatial_stem``,
      ``TSMMF.eeg_temporal_stem``, and ``TSMMF.fnirs_temporal_stem``
      **(Dual-Modality Spatial & Temporal Convolutional Extractors)**

      - *Operations:* Three-stage 2-D depthwise-separable convolutional stems
        with :class:`torch.nn.BatchNorm2d`, ``conv_activation``, dropout, and
        average pooling. Spatial stems filter each channel independently along
        time and mean-pool the residual temporal axis to yield one token per
        channel; temporal stems collapse the channel axis at stage 2 via a full
        spatial depthwise-separable kernel ``(C_mod, 1)`` to yield a sequence
        of temporal tokens.
      - *Role:* Aligns disparate EEG (60 ch @ 250 Hz) and fNIRS (40 ch @ 10 Hz)
        inputs into a shared ``embed_dim`` token space across both spatial and
        temporal views.

    - ``TSMMF.eeg_spatial_encoder``, ``TSMMF.fnirs_spatial_encoder``,
      ``TSMMF.eeg_temporal_encoder``, ``TSMMF.fnirs_temporal_encoder``,
      ``TSMMF.spatial_context``, and ``TSMMF.temporal_context``
      **(Intra-Modal & Modality-Typed Context Encoders)**

      - *Operations:* Prepend a learnable ``[CLS]`` token and additive learned
        positional embedding to each stream, apply ``self_depth`` pre-norm
        blocks (:class:`~braindecode.modules.PreNormBlock` +
        :class:`~braindecode.modules.TimmMlp`) with ``embed_dim ** -0.5``
        dot-product scaling, then concatenate EEG and fNIRS tokens along each
        axis with a 2-row modality-type embedding before ``context_depth``
        joint self-attention blocks.
      - *Role:* Reduces inter-modal distribution gaps prior to cross-attention.

    - ``TSMMF.eeg_temporal_cross``, ``TSMMF.fnirs_temporal_cross``,
      ``TSMMF.eeg_spatial_cross``, and ``TSMMF.fnirs_spatial_cross``
      **(Bidirectional Cross-Modal Transformer — BCMT)**

      - *Operations:* ``cross_depth`` pre-norm cross-attention blocks in which
        each modality's tokens query the joint EEG+fNIRS context along the
        corresponding temporal or spatial axis.
      - *Role:* Injects complementary hemodynamic and electrophysiological cues
        into every stream while preserving ``[CLS]`` summaries.

    - ``TSMMF.eeg_gate``, ``TSMMF.fnirs_gate``, ``TSMMF.fusion_gate``,
      ``TSMMF.branch_logits``, and ``TSMMF.final_layer``
      **(Adaptive Multi-Branch Fusion Readout)**

      - *Operations:* Softmax-scored linear gates fuse temporal and spatial
        ``[CLS]`` vectors within EEG, within fNIRS, and across the four
        cross-modal streams; softmax-normalized ``branch_logits`` weight the
        three ``embed_dim`` summaries before ``final_layer``
        (:class:`torch.nn.Linear` from ``3 * embed_dim`` to ``n_outputs``).
      - *Role:* Preserves unimodal specificity alongside cross-modal synergy;
        mathematically equivalent to the reference's weighted sum of three
        per-branch linear classifiers while exposing a single ``final_layer``
        compatible with :meth:`reset_head`.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Multi-stage temporal convolutions (``eeg_kernel_size=15``,
      ``fnirs_kernel_size=3``) and progressive average pooling produce compact
      temporal token sequences for EEG (``1000 -> 50``) and fNIRS
      (``40 -> 10``), contextualized by learned temporal positional embeddings.
    - **Spatial:** Per-channel spatial tokens preserve individual electrode and
      optode identities (with the paper's 40-channel anatomical fNIRS region
      permutation applied when ``n_fnirs_chans == 40`` and
      ``reorder_paper_fnirs=True``), enabling region-level attention inspection.
    - **Spectral:** Implicitly captured across fast electrophysiological and
      slow hemodynamic scales by the separate EEG/fNIRS temporal filter widths
      and ``fnirs_stride`` temporal decimation.

    .. rubric:: Additional Mechanisms

    - **Single-tensor and dual-tensor entry points:** :meth:`forward` follows
      Braindecode's ``(batch, n_chans, n_times)`` contract by splitting EEG and
      fNIRS channels (via ``n_fnirs_chans``, ``chs_info`` channel types/names,
      or a 60/40 ratio fallback) and average-pooling fNIRS along time by
      ``fnirs_stride``. :meth:`forward_modalities` accepts native dual-rate
      ``(eeg, fnirs)`` tensors directly and matches the reference
      ``HybridTransformer`` in float64 to machine precision.
    - **Closed-form token geometry:** Replaces the reference's dummy forward
      probe in ``__init__`` with exact integer pooling arithmetic.

    Parameters
    ----------
    n_fnirs_chans : int or None, default=None
        Number of fNIRS channels at the end of the channel axis (when
        ``chs_info`` does not explicitly label fNIRS/HbO/HbR channels). When
        ``None`` and ``chs_info`` has no fNIRS labels, defaults to
        ``max(1, (2 * n_chans) // 5)`` (yielding ``40`` fNIRS and ``60`` EEG
        channels on the paper's ``n_chans=100`` montage).
    fnirs_stride : int, default=25
        Temporal average-pooling factor applied to fNIRS channels in
        :meth:`forward` to decimate from the EEG sampling grid to the fNIRS
        rate (``250 Hz / 10 Hz = 25`` in [si2025tsmmf]_).
    reorder_paper_fnirs : bool, default=True
        Apply the reference's 40-optode anatomical permutation when the fNIRS
        stream has ``40`` channels.
    embed_dim : int, default=64
        Token and convolutional channel width (``emb_size=64`` in
        [si2025tsmmf]_). Must be divisible by ``n_heads``.
    n_heads : int, default=4
        Number of attention heads across all self- and cross-attention blocks.
    self_depth : int, default=2
        Number of pre-norm self-attention blocks in each of the four intra-modal
        encoders (``depth[0]`` in the reference).
    context_depth : int, default=1
        Number of joint modality-typed self-attention blocks in
        ``spatial_context`` and ``temporal_context`` (``1`` in the reference).
    cross_depth : int, default=2
        Number of bidirectional cross-modal attention blocks per stream
        (``depth[1]`` in the reference).
    mlp_ratio : float, default=2.0
        Hidden-width expansion ratio of every transformer FFN
        (``forward_expansion=2`` in [si2025tsmmf]_).
    eeg_kernel_size : int, default=15
        Odd temporal kernel size of the EEG convolutional stems.
    fnirs_kernel_size : int, default=3
        Odd temporal kernel size of the fNIRS convolutional stems.
    eeg_spatial_pools : sequence of int, default=(4, 2, 5)
        Temporal average-pooling factors of the 3-stage ``eeg_spatial_stem``.
    eeg_temporal_pools : sequence of int, default=(4, 1, 5)
        Temporal average-pooling factors of the 3-stage ``eeg_temporal_stem``.
    fnirs_pools : sequence of int, default=(2, 1, 2)
        Temporal average-pooling factors of the 3-stage fNIRS spatial and
        temporal stems.
    qkv_bias : bool, default=False
        Include bias terms in Q, K, V, and output projections (``False`` in
        the reference).
    spatial_stem_bias : bool, default=True
        Include convolution biases in the EEG/fNIRS spatial stems (``True`` in
        ``SpatialConvLayer``, while ``TemporalConvLayer`` uses ``False``).
    conv_drop_prob : float, default=0.25
        Dropout probability inside the four local convolutional stems.
    self_drop_prob : float, default=0.5
        Dropout probability in ``eeg_spatial_encoder`` (``self_dropout`` in
        the reference).
    cross_drop_prob : float, default=0.5
        Dropout probability across the remaining self-, context-, and
        cross-attention encoders (``cross_dropout`` in the reference).
    drop_prob : float, default=0.0
        Dropout probability on the fused multi-branch representation before
        ``final_layer``.
    branch_init_weights : tuple of (float, float, float), default=(1.0, 1.0, 0.5)
        Initial unnormalized logits ``(w_eeg, w_fnirs, w_cross)`` for the
        softmax branch mixture (``[1.0, 1.0, 0.5]`` in [si2025tsmmf]_).
    norm_eps : float, default=1e-5
        Numerical epsilon for :class:`torch.nn.LayerNorm` and
        :class:`torch.nn.BatchNorm2d`.
    init_std : float, default=0.02
        Standard deviation of the normal initialization for ``[CLS]``,
        positional, and gate parameters.
    conv_activation : type[nn.Module], default=nn.ReLU
        Activation class inside the four local convolutional stems.
    activation : type[nn.Module], default=nn.GELU
        Activation class inside all transformer FFN blocks.

    References
    ----------
    .. [si2025tsmmf] Si, X., Zhang, S., Yang, Z., Yu, J., & Ming, D. (2025).
       A bidirectional cross-modal transformer representation learning model
       for EEG-fNIRS multimodal affective BCI. Expert Systems with
       Applications, 267, 126081.
       https://doi.org/10.1016/j.eswa.2024.126081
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
        n_fnirs_chans: PositiveInt | None = None,
        fnirs_stride: PositiveInt = 25,
        reorder_paper_fnirs: bool = True,
        embed_dim: PositiveInt = 64,
        n_heads: PositiveInt = 4,
        self_depth: PositiveInt = 2,
        context_depth: PositiveInt = 1,
        cross_depth: PositiveInt = 2,
        mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 2.0,
        eeg_kernel_size: OddInt = 15,
        fnirs_kernel_size: OddInt = 3,
        eeg_spatial_pools: Sizes = (4, 2, 5),
        eeg_temporal_pools: Sizes = (4, 1, 5),
        fnirs_pools: Sizes = (2, 1, 2),
        qkv_bias: bool = False,
        spatial_stem_bias: bool = True,
        conv_drop_prob: Probability = 0.25,
        self_drop_prob: Probability = 0.5,
        cross_drop_prob: Probability = 0.5,
        drop_prob: Probability = 0.0,
        branch_init_weights: tuple[float, float, float] = (1.0, 1.0, 0.5),
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        init_std: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.02,
        conv_activation: type[nn.Module] = nn.ReLU,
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

        for name, act_cls in (
            ("activation", activation),
            ("conv_activation", conv_activation),
        ):
            if not isinstance(act_cls, type) or not issubclass(act_cls, nn.Module):
                raise ValueError(
                    f"{name} must be an nn.Module subclass, got {act_cls!r}."
                )
        if self.n_chans < 2:
            raise ValueError(
                f"TSMMF requires at least 2 channels (EEG + fNIRS), got {self.n_chans}."
            )
        if n_fnirs_chans is not None:
            check_bounds(n_fnirs_chans=n_fnirs_chans, n_chans=self.n_chans, strict=True)
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        for pool_name, pools in (
            ("eeg_spatial_pools", eeg_spatial_pools),
            ("eeg_temporal_pools", eeg_temporal_pools),
            ("fnirs_pools", fnirs_pools),
        ):
            if len(pools) != 3:
                raise ValueError(
                    f"{pool_name} must have length 3 (one per stem stage), got {tuple(pools)}."
                )
        if len(branch_init_weights) != 3:
            raise ValueError(
                "branch_init_weights must have 3 entries (eeg, fnirs, cross), "
                f"got {branch_init_weights!r}."
            )

        eeg_idx, fnirs_idx = _resolve_eeg_fnirs_indices(
            n_chans=self.n_chans,
            chs_info=self._signal_param("chs_info"),
            n_fnirs_chans=n_fnirs_chans,
        )
        self.n_eeg_chans = len(eeg_idx)
        self.n_fnirs_chans = len(fnirs_idx)
        self.fnirs_stride = int(fnirs_stride)
        self.reorder_paper_fnirs = bool(reorder_paper_fnirs)
        self.embed_dim = int(embed_dim)
        self.n_heads = int(n_heads)
        self.self_depth = int(self_depth)
        self.context_depth = int(context_depth)
        self.cross_depth = int(cross_depth)
        self.mlp_ratio = float(mlp_ratio)
        self.eeg_kernel_size = int(eeg_kernel_size)
        self.fnirs_kernel_size = int(fnirs_kernel_size)
        self.eeg_spatial_pools = tuple(int(p) for p in eeg_spatial_pools)
        self.eeg_temporal_pools = tuple(int(p) for p in eeg_temporal_pools)
        self.fnirs_pools = tuple(int(p) for p in fnirs_pools)
        self.qkv_bias = bool(qkv_bias)
        self.spatial_stem_bias = bool(spatial_stem_bias)
        self.conv_drop_prob = float(conv_drop_prob)
        self.self_drop_prob = float(self_drop_prob)
        self.cross_drop_prob = float(cross_drop_prob)
        self.drop_prob = float(drop_prob)
        self.branch_init_weights = (
            float(branch_init_weights[0]),
            float(branch_init_weights[1]),
            float(branch_init_weights[2]),
        )
        self.norm_eps = float(norm_eps)
        self.init_std = float(init_std)
        self.conv_activation = conv_activation
        self.activation = activation

        # Closed-form temporal length validation and token counts (no dummy forward)
        _pooled_length(self.n_times, self.eeg_spatial_pools, "EEG spatial stem")
        self.n_eeg_temporal_tokens = _pooled_length(
            self.n_times, self.eeg_temporal_pools, "EEG temporal stem"
        )
        if self.n_times < self.fnirs_stride:
            raise ValueError(
                f"n_times ({self.n_times}) must be >= fnirs_stride ({self.fnirs_stride})."
            )
        self.n_fnirs_times = self.n_times // self.fnirs_stride
        self.n_fnirs_temporal_tokens = _pooled_length(
            self.n_fnirs_times, self.fnirs_pools, "fNIRS stems"
        )

        self.register_buffer(
            "eeg_indices", torch.tensor(eeg_idx, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "fnirs_indices", torch.tensor(fnirs_idx, dtype=torch.long), persistent=False
        )
        if self.reorder_paper_fnirs and self.n_fnirs_chans == len(
            _TSMMF_FNIRS_40_ORDER
        ):
            fnirs_perm = list(_TSMMF_FNIRS_40_ORDER)
        else:
            fnirs_perm = list(range(self.n_fnirs_chans))
        self.register_buffer(
            "fnirs_order", torch.tensor(fnirs_perm, dtype=torch.long), persistent=False
        )

        # Four local intra-modal convolutional token stems
        self.eeg_spatial_stem = _ModalityConvStem(
            n_channels=self.n_eeg_chans,
            embed_dim=self.embed_dim,
            kernel_size=self.eeg_kernel_size,
            pools=self.eeg_spatial_pools,
            collapse_channels=False,
            bias=self.spatial_stem_bias,
            drop_prob=self.conv_drop_prob,
            norm_eps=self.norm_eps,
            activation=self.conv_activation,
        )
        self.fnirs_spatial_stem = _ModalityConvStem(
            n_channels=self.n_fnirs_chans,
            embed_dim=self.embed_dim,
            kernel_size=self.fnirs_kernel_size,
            pools=self.fnirs_pools,
            collapse_channels=False,
            bias=self.spatial_stem_bias,
            drop_prob=self.conv_drop_prob,
            norm_eps=self.norm_eps,
            activation=self.conv_activation,
        )
        self.eeg_temporal_stem = _ModalityConvStem(
            n_channels=self.n_eeg_chans,
            embed_dim=self.embed_dim,
            kernel_size=self.eeg_kernel_size,
            pools=self.eeg_temporal_pools,
            collapse_channels=True,
            bias=False,
            drop_prob=self.conv_drop_prob,
            norm_eps=self.norm_eps,
            activation=self.conv_activation,
        )
        self.fnirs_temporal_stem = _ModalityConvStem(
            n_channels=self.n_fnirs_chans,
            embed_dim=self.embed_dim,
            kernel_size=self.fnirs_kernel_size,
            pools=self.fnirs_pools,
            collapse_channels=True,
            bias=False,
            drop_prob=self.conv_drop_prob,
            norm_eps=self.norm_eps,
            activation=self.conv_activation,
        )

        mlp_hidden = max(1, int(round(self.embed_dim * self.mlp_ratio)))
        # Four [CLS]-prepended intra-modal self-attention streams
        self.eeg_spatial_encoder = _ClsStreamSelfStage(
            n_tokens=self.n_eeg_chans,
            depth=self.self_depth,
            dim=self.embed_dim,
            n_heads=self.n_heads,
            mlp_hidden=mlp_hidden,
            qkv_bias=self.qkv_bias,
            drop_prob=self.self_drop_prob,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )
        self.fnirs_spatial_encoder = _ClsStreamSelfStage(
            n_tokens=self.n_fnirs_chans,
            depth=self.self_depth,
            dim=self.embed_dim,
            n_heads=self.n_heads,
            mlp_hidden=mlp_hidden,
            qkv_bias=self.qkv_bias,
            drop_prob=self.cross_drop_prob,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )
        self.eeg_temporal_encoder = _ClsStreamSelfStage(
            n_tokens=self.n_eeg_temporal_tokens,
            depth=self.self_depth,
            dim=self.embed_dim,
            n_heads=self.n_heads,
            mlp_hidden=mlp_hidden,
            qkv_bias=self.qkv_bias,
            drop_prob=self.cross_drop_prob,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )
        self.fnirs_temporal_encoder = _ClsStreamSelfStage(
            n_tokens=self.n_fnirs_temporal_tokens,
            depth=self.self_depth,
            dim=self.embed_dim,
            n_heads=self.n_heads,
            mlp_hidden=mlp_hidden,
            qkv_bias=self.qkv_bias,
            drop_prob=self.cross_drop_prob,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )

        # Modality-typed joint spatial and temporal context encoders
        self.spatial_context = _TypedContextStage(
            depth=self.context_depth,
            dim=self.embed_dim,
            n_heads=self.n_heads,
            mlp_hidden=mlp_hidden,
            qkv_bias=self.qkv_bias,
            drop_prob=self.cross_drop_prob,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )
        self.temporal_context = _TypedContextStage(
            depth=self.context_depth,
            dim=self.embed_dim,
            n_heads=self.n_heads,
            mlp_hidden=mlp_hidden,
            qkv_bias=self.qkv_bias,
            drop_prob=self.cross_drop_prob,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )

        # Four bidirectional cross-modal encoder stacks (BCMT)
        self.eeg_temporal_cross = nn.ModuleList(
            [
                _CrossModalStage(
                    dim=self.embed_dim,
                    n_heads=self.n_heads,
                    mlp_hidden=mlp_hidden,
                    qkv_bias=self.qkv_bias,
                    drop_prob=self.cross_drop_prob,
                    norm_eps=self.norm_eps,
                    activation=self.activation,
                )
                for _ in range(self.cross_depth)
            ]
        )
        self.fnirs_temporal_cross = nn.ModuleList(
            [
                _CrossModalStage(
                    dim=self.embed_dim,
                    n_heads=self.n_heads,
                    mlp_hidden=mlp_hidden,
                    qkv_bias=self.qkv_bias,
                    drop_prob=self.cross_drop_prob,
                    norm_eps=self.norm_eps,
                    activation=self.activation,
                )
                for _ in range(self.cross_depth)
            ]
        )
        self.eeg_spatial_cross = nn.ModuleList(
            [
                _CrossModalStage(
                    dim=self.embed_dim,
                    n_heads=self.n_heads,
                    mlp_hidden=mlp_hidden,
                    qkv_bias=self.qkv_bias,
                    drop_prob=self.cross_drop_prob,
                    norm_eps=self.norm_eps,
                    activation=self.activation,
                )
                for _ in range(self.cross_depth)
            ]
        )
        self.fnirs_spatial_cross = nn.ModuleList(
            [
                _CrossModalStage(
                    dim=self.embed_dim,
                    n_heads=self.n_heads,
                    mlp_hidden=mlp_hidden,
                    qkv_bias=self.qkv_bias,
                    drop_prob=self.cross_drop_prob,
                    norm_eps=self.norm_eps,
                    activation=self.activation,
                )
                for _ in range(self.cross_depth)
            ]
        )

        # Stream-level attention gates and 3-branch softmax weighted readout
        self.eeg_gate = _StreamScoreGate(self.embed_dim)
        self.fnirs_gate = _StreamScoreGate(self.embed_dim)
        self.fusion_gate = _StreamScoreGate(self.embed_dim)
        self.branch_logits = nn.Parameter(torch.zeros(3))
        self.head_drop = nn.Dropout(self.drop_prob)
        self.final_layer = nn.Linear(3 * self.embed_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset parameters and restore TSMMF's initial ``(1.0, 1.0, 0.5)`` branch weights."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        for enc in (
            self.eeg_spatial_encoder,
            self.fnirs_spatial_encoder,
            self.eeg_temporal_encoder,
            self.fnirs_temporal_encoder,
        ):
            nn.init.normal_(enc.cls_token, mean=0.0, std=self.init_std)
            nn.init.normal_(enc.pos_emb, mean=0.0, std=self.init_std)
        for gate in (self.eeg_gate, self.fnirs_gate, self.fusion_gate):
            nn.init.normal_(gate.score_weight, mean=0.0, std=self.init_std)
        w0, w1, w2 = self.branch_init_weights
        self.branch_logits[0].fill_(w0)
        self.branch_logits[1].fill_(w1)
        self.branch_logits[2].fill_(w2)

    def _encode_dual_modalities(
        self, eeg: torch.Tensor, fnirs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode paired ``eeg`` and ``fnirs`` tensors into weighted and branch features."""
        # Reorder 40-channel fNIRS optodes when enabled: (batch, n_fnirs, T_fnirs)
        fnirs_ord = fnirs.index_select(1, self.fnirs_order)

        # Local convolutional spatial and temporal token extraction: (batch, N_tok, D)
        spat_eeg = self.eeg_spatial_stem(eeg)
        spat_fnirs = self.fnirs_spatial_stem(fnirs_ord)
        temp_eeg = self.eeg_temporal_stem(eeg)
        temp_fnirs = self.fnirs_temporal_stem(fnirs_ord)

        # Intra-modal [CLS] self-attention encoding: (batch, 1 + N_tok, D)
        spat_eeg_seq = self.eeg_spatial_encoder(spat_eeg)
        spat_fnirs_seq = self.fnirs_spatial_encoder(spat_fnirs)
        temp_eeg_seq = self.eeg_temporal_encoder(temp_eeg)
        temp_fnirs_seq = self.fnirs_temporal_encoder(temp_fnirs)

        # Modality-typed joint EEG+fNIRS context sequences along space and time
        spat_ctx = self.spatial_context(spat_eeg_seq, spat_fnirs_seq)
        temp_ctx = self.temporal_context(temp_eeg_seq, temp_fnirs_seq)

        # Bidirectional cross-modal refinement querying the joint contexts
        eeg_t_x = temp_eeg_seq
        for stage in self.eeg_temporal_cross:
            eeg_t_x = stage(eeg_t_x, temp_ctx)
        fnirs_t_x = temp_fnirs_seq
        for stage in self.fnirs_temporal_cross:
            fnirs_t_x = stage(fnirs_t_x, temp_ctx)
        eeg_s_x = spat_eeg_seq
        for stage in self.eeg_spatial_cross:
            eeg_s_x = stage(eeg_s_x, spat_ctx)
        fnirs_s_x = spat_fnirs_seq
        for stage in self.fnirs_spatial_cross:
            fnirs_s_x = stage(fnirs_s_x, spat_ctx)

        # Softmax attention fusion over [CLS] summaries (index 0): each (batch, D)
        eeg_feat = self.eeg_gate(
            torch.stack((temp_eeg_seq[:, 0], spat_eeg_seq[:, 0]), dim=1)
        )
        fnirs_feat = self.fnirs_gate(
            torch.stack((temp_fnirs_seq[:, 0], spat_fnirs_seq[:, 0]), dim=1)
        )
        cross_feat = self.fusion_gate(
            torch.stack(
                (eeg_t_x[:, 0], fnirs_t_x[:, 0], eeg_s_x[:, 0], fnirs_s_x[:, 0]),
                dim=1,
            )
        )

        # Softmax branch mixture weights [w_eeg, w_fnirs, w_cross]: (batch, 3 * D)
        weights = torch.softmax(self.branch_logits, dim=0)
        fused = torch.cat(
            (
                weights[0] * eeg_feat,
                weights[1] * fnirs_feat,
                weights[2] * cross_feat,
            ),
            dim=-1,
        )
        return fused, eeg_feat, fnirs_feat, cross_feat

    def forward_modalities(
        self,
        eeg: torch.Tensor,
        fnirs: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Run ``TSMMF`` directly on dual-rate ``eeg`` and ``fnirs`` tensors.

        Parameters
        ----------
        eeg : torch.Tensor
            EEG tensor of shape ``(batch, n_eeg_chans, n_times)``.
        fnirs : torch.Tensor
            fNIRS tensor of shape ``(batch, n_fnirs_chans, n_fnirs_times)``.
        return_features : bool, default=False
            When ``True``, return the fused and per-branch feature dictionary.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits ``(batch, n_outputs)`` or feature dictionary.
        """
        if (
            eeg.ndim != 3
            or eeg.size(1) != self.n_eeg_chans
            or eeg.size(2) != self.n_times
        ):
            raise ValueError(
                f"Expected eeg shape (batch, {self.n_eeg_chans}, {self.n_times}), "
                f"got {eeg.shape}."
            )
        if (
            fnirs.ndim != 3
            or fnirs.size(1) != self.n_fnirs_chans
            or fnirs.size(2) != self.n_fnirs_times
        ):
            raise ValueError(
                f"Expected fnirs shape (batch, {self.n_fnirs_chans}, "
                f"{self.n_fnirs_times}), got {fnirs.shape}."
            )
        fused, eeg_feat, fnirs_feat, cross_feat = self._encode_dual_modalities(
            eeg, fnirs
        )
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": fused,
                "eeg_features": eeg_feat,
                "fnirs_features": fnirs_feat,
                "cross_features": cross_feat,
                "cls_token": None,
            }
            return out
        return self.final_layer(self.head_drop(fused))

    def _split_and_downsample(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split ``(B, C, T)`` into ``eeg (B, C_eeg, T)`` and decimated ``fnirs``."""
        eeg = x.index_select(1, self.eeg_indices)
        fnirs_raw = x.index_select(1, self.fnirs_indices)
        if self.fnirs_stride > 1:
            n_keep = self.n_fnirs_times * self.fnirs_stride
            fnirs = F.avg_pool1d(
                fnirs_raw[:, :, :n_keep],
                kernel_size=self.fnirs_stride,
                stride=self.fnirs_stride,
            )
        else:
            fnirs = fnirs_raw
        return eeg, fnirs

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Decode synchronized EEG + fNIRS windows with ``TSMMF``.

        Parameters
        ----------
        x : torch.Tensor
            Synchronized multimodal input of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": fused, "eeg_features": h_eeg,
            "fnirs_features": h_fnirs, "cross_features": h_cross,
            "cls_token": None}``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Class logits ``(batch, n_outputs)``, or the feature dict when
            ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"TSMMF expects 3-D input (batch, n_chans, n_times), got {x.shape}."
            )
        check_n_chans(x, self.n_chans, "TSMMF")
        # Split EEG and fNIRS channels and decimate fNIRS by fnirs_stride
        eeg, fnirs = self._split_and_downsample(x)
        # Dual-stream local CNN + self/context/bidirectional cross-modal fusion
        fused, eeg_feat, fnirs_feat, cross_feat = self._encode_dual_modalities(
            eeg, fnirs
        )
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": fused,
                "eeg_features": eeg_feat,
                "fnirs_features": fnirs_feat,
                "cross_features": cross_feat,
                "cls_token": None,
            }
            return out
        # Weighted multi-branch linear readout: (batch, n_outputs)
        return self.final_layer(self.head_drop(fused))


class _ModalityConvStem(nn.Module):
    """Three-stage 2-D depthwise-separable convolutional stem for spatial or temporal tokens.

    Steps: ``Conv2d(1, D, (1, k))`` + BN + act + drop + ``AvgPool2d((1, p_0))`` ->
    depthwise-separable ``Conv2d`` (kernel ``(C, 1)`` for temporal stems or
    ``(1, k)`` for spatial stems) + BN + act + drop + ``AvgPool2d((1, p_1))`` ->
    depthwise-separable ``Conv2d((1, k))`` + BN + act + drop +
    ``AvgPool2d((1, p_2))`` -> mean over time (spatial) or squeeze channels
    (temporal) -> ``(batch, n_tokens, embed_dim)``.
    Input shape: ``(batch, n_channels, n_samples)``.
    Output shape: ``(batch, n_channels, embed_dim)`` (spatial) or
    ``(batch, n_temporal_tokens, embed_dim)`` (temporal).
    """

    def __init__(
        self,
        n_channels: int,
        embed_dim: int,
        kernel_size: int,
        pools: tuple[int, int, int],
        collapse_channels: bool,
        bias: bool,
        drop_prob: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.collapse_channels = collapse_channels
        pad = kernel_size // 2
        self.stage1 = nn.Sequential(
            nn.Conv2d(
                1, embed_dim, kernel_size=(1, kernel_size), padding=(0, pad), bias=bias
            ),
            nn.BatchNorm2d(embed_dim, eps=norm_eps),
            activation(),
            nn.Dropout(drop_prob),
            nn.AvgPool2d((1, pools[0])),
        )
        k2 = (n_channels, 1) if collapse_channels else (1, kernel_size)
        p2 = (0, 0) if collapse_channels else (0, pad)
        self.stage2 = nn.Sequential(
            nn.Conv2d(
                embed_dim,
                embed_dim,
                kernel_size=k2,
                padding=p2,
                groups=embed_dim,
                bias=bias,
            ),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=bias),
            nn.BatchNorm2d(embed_dim, eps=norm_eps),
            activation(),
            nn.Dropout(drop_prob),
            nn.AvgPool2d((1, pools[1])),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(
                embed_dim,
                embed_dim,
                kernel_size=(1, kernel_size),
                padding=(0, pad),
                groups=embed_dim,
                bias=bias,
            ),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=bias),
            nn.BatchNorm2d(embed_dim, eps=norm_eps),
            activation(),
            nn.Dropout(drop_prob),
            nn.AvgPool2d((1, pools[2])),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Three-stage 2-D convolutional filtering: (batch, 1, C, T) -> (batch, D, C', T')
        h = self.stage3(self.stage2(self.stage1(x.unsqueeze(1))))
        if self.collapse_channels:
            # Temporal stem: C'=1 -> (batch, T', D)
            return h.squeeze(2).transpose(1, 2)
        # Spatial stem: average over residual time T' -> (batch, C, D)
        return h.mean(dim=-1).transpose(1, 2)


class _EmbedScaledProjector(nn.Module):
    """Multi-head self- or cross-projection with TSMMF's ``embed_dim ** -0.5`` scale.

    Shared ``TimmAttention`` scales by ``head_dim ** -0.5`` and only handles
    self-attention, whereas ``TSMMF`` scales by ``embed_dim ** -0.5`` for both
    self- and cross-modal attention.

    Steps: separate ``queries``, ``keys``, ``values`` linears -> split into
    ``n_heads`` -> dot-product divided by ``sqrt(dim)`` -> softmax + dropout ->
    value sum -> output linear + dropout.
    Input shapes: ``query (B, N_q, dim)``, optional ``context (B, N_kv, dim)``.
    Output shape: ``(B, N_q, dim)``.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        qkv_bias: bool,
        drop_prob: float,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = dim**-0.5
        self.queries = nn.Linear(dim, dim, bias=qkv_bias)
        self.keys = nn.Linear(dim, dim, bias=qkv_bias)
        self.values = nn.Linear(dim, dim, bias=qkv_bias)
        self.att_drop = nn.Dropout(drop_prob)
        self.out_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj_drop = nn.Dropout(drop_prob)

    def forward(
        self, query: torch.Tensor, context: torch.Tensor | None = None
    ) -> torch.Tensor:
        kv = query if context is None else context
        bsz, q_len, _ = query.shape
        kv_len = kv.size(1)
        # Project Q, K, V and split heads: (batch, n_heads, len, head_dim)
        q = (
            self.queries(query)
            .reshape(bsz, q_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.keys(kv)
            .reshape(bsz, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.values(kv)
            .reshape(bsz, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        # Scale by embed_dim ** -0.5 matching TSMMF.py: (batch, n_heads, q_len, kv_len)
        scores = (q @ k.transpose(-2, -1)) * self.scale
        probs = self.att_drop(torch.softmax(scores, dim=-1))
        # Aggregate values and project back to dim: (batch, q_len, dim)
        mixed = (probs @ v).transpose(1, 2).reshape(bsz, q_len, self.dim)
        return self.proj_drop(self.out_proj(mixed))


class _ClsStreamSelfStage(nn.Module):
    """Prepend ``[CLS]``, add learned positions, and run ``depth`` ``PreNormBlock``s.

    Steps: ``cat([cls_token, x], dim=1) + pos_emb`` -> ``depth`` pre-norm blocks.
    Input shape: ``(batch, n_tokens, dim)``.
    Output shape: ``(batch, 1 + n_tokens, dim)``.
    """

    def __init__(
        self,
        n_tokens: int,
        depth: int,
        dim: int,
        n_heads: int,
        mlp_hidden: int,
        qkv_bias: bool,
        drop_prob: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_emb = nn.Parameter(torch.zeros(1, 1 + n_tokens, dim))
        norm_layer = partial(nn.LayerNorm, eps=norm_eps)
        self.blocks = nn.ModuleList(
            [
                PreNormBlock(
                    dim=dim,
                    attn=_EmbedScaledProjector(dim, n_heads, qkv_bias, drop_prob),
                    mlp=TimmMlp(
                        in_features=dim,
                        hidden_features=mlp_hidden,
                        act_layer=activation,
                        drop=drop_prob,
                    ),
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Prepend [CLS] and add learned positional embeddings: (batch, 1 + N, dim)
        tokens = torch.cat((self.cls_token.expand(x.size(0), -1, -1), x), dim=1)
        tokens = tokens + self.pos_emb
        for block in self.blocks:
            tokens = block(tokens)
        return tokens


class _TypedContextStage(nn.Module):
    """Concatenate EEG and fNIRS sequences, add modality-type embeddings, and mix.

    Matches ``ModalityTypeEmbedding`` + ``TransformerCatEncoder`` in ``TSMMF.py``
    (type index ``1`` on EEG tokens, type index ``0`` on fNIRS tokens).

    Steps: add ``type_embedding[1]`` to EEG and ``type_embedding[0]`` to fNIRS ->
    concatenate along sequence axis -> ``depth`` ``PreNormBlock``s.
    Input shapes: ``eeg_seq (B, L_eeg, dim)``, ``fnirs_seq (B, L_fnirs, dim)``.
    Output shape: ``(B, L_eeg + L_fnirs, dim)``.
    """

    def __init__(
        self,
        depth: int,
        dim: int,
        n_heads: int,
        mlp_hidden: int,
        qkv_bias: bool,
        drop_prob: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.type_embedding = nn.Embedding(2, dim)
        norm_layer = partial(nn.LayerNorm, eps=norm_eps)
        self.blocks = nn.ModuleList(
            [
                PreNormBlock(
                    dim=dim,
                    attn=_EmbedScaledProjector(dim, n_heads, qkv_bias, drop_prob),
                    mlp=TimmMlp(
                        in_features=dim,
                        hidden_features=mlp_hidden,
                        act_layer=activation,
                        drop=drop_prob,
                    ),
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, eeg_seq: torch.Tensor, fnirs_seq: torch.Tensor) -> torch.Tensor:
        # Modality type 1 for EEG tokens, type 0 for fNIRS tokens (matching TSMMF.py)
        w = self.type_embedding.weight
        context = torch.cat(
            (
                eeg_seq + w[1].view(1, 1, -1),
                fnirs_seq + w[0].view(1, 1, -1),
            ),
            dim=1,
        )
        for block in self.blocks:
            context = block(context)
        return context


class _CrossModalStage(nn.Module):
    """Pre-norm cross-modal stage querying joint ``context`` from primary ``x``.

    Shared ``PreNormBlock`` accepts a single tensor, whereas ``CrossEncoderBlock``
    normalizes ``x`` and ``context`` separately before cross-projection.

    Steps: ``y = x + attn(norm_q(x), norm_kv(context))`` then
    ``y + mlp(norm_ffn(y))``.
    Input shapes: ``x (B, L_q, dim)``, ``context (B, L_ctx, dim)``.
    Output shape: ``(B, L_q, dim)``.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        mlp_hidden: int,
        qkv_bias: bool,
        drop_prob: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim, eps=norm_eps)
        self.norm_kv = nn.LayerNorm(dim, eps=norm_eps)
        self.attn = _EmbedScaledProjector(dim, n_heads, qkv_bias, drop_prob)
        self.norm_ffn = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = TimmMlp(
            in_features=dim,
            hidden_features=mlp_hidden,
            act_layer=activation,
            drop=drop_prob,
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # Cross-modal query over normalized joint context: (batch, L_q, dim)
        x = x + self.attn(self.norm_q(x), self.norm_kv(context))
        # Pre-norm FFN residual: (batch, L_q, dim)
        return x + self.mlp(self.norm_ffn(x))


class _StreamScoreGate(nn.Module):
    """Softmax-weighted attention pooling across ``K`` ``[CLS]`` vectors (``AttentionFusion``).

    Steps: project ``(B, K, D)`` by ``score_weight (D, 1)`` -> ``softmax(dim=1)``
    -> weighted sum ``(B, D)``.
    Input shape: ``(batch, n_streams, dim)``.
    Output shape: ``(batch, dim)``.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score_weight = nn.Parameter(torch.zeros(dim, 1))

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        # Softmax gate over K stream summaries: (batch, K, 1) -> (batch, dim)
        alpha = torch.softmax(torch.matmul(streams, self.score_weight), dim=1)
        return (alpha * streams).sum(dim=1)


# 40-channel anatomical fNIRS optode permutation from DualConvLayer.py::channel_seq
# (Si et al., Expert Syst. Appl. 2025, 1-indexed list converted to 0-indexed).
_TSMMF_FNIRS_40_ORDER: tuple[int, ...] = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    12,
    16,
    17,
    20,
    22,
    23,
    26,
    28,
    29,
    32,
    34,
    35,
    38,
    15,
    19,
    18,
    21,
    25,
    24,
    27,
    31,
    30,
    33,
    37,
    36,
    39,
)


def _pooled_length(length: int, pools: tuple[int, ...], label: str) -> int:
    """Compute sequential 1-D average-pool output length and reject zero collapse."""
    cur = length
    for pool in pools:
        if cur < pool:
            raise ValueError(
                f"{label} collapses below 1 token for length={length} with "
                f"pools={pools}; increase n_times."
            )
        cur //= pool
    return cur


def _resolve_eeg_fnirs_indices(
    n_chans: int,
    chs_info: list[dict] | None,
    n_fnirs_chans: int | None,
) -> tuple[list[int], list[int]]:
    """Split ``0..n_chans-1`` into ``(eeg_indices, fnirs_indices)``."""
    if n_fnirs_chans is not None:
        n_eeg = n_chans - int(n_fnirs_chans)
        return list(range(n_eeg)), list(range(n_eeg, n_chans))

    if isinstance(chs_info, (list, tuple)) and len(chs_info) >= n_chans:
        fnirs_idx: list[int] = []
        eeg_idx: list[int] = []
        for idx, ch in enumerate(chs_info[:n_chans]):
            kind = str(ch.get("kind", "")).lower() if isinstance(ch, dict) else ""
            name = str(ch.get("ch_name", "")).lower() if isinstance(ch, dict) else ""
            if (
                "fnirs" in kind
                or kind in {"hbo", "hbr"}
                or "hbo" in name
                or "hbr" in name
                or "nirs" in name
            ):
                fnirs_idx.append(idx)
            else:
                eeg_idx.append(idx)
        if eeg_idx and fnirs_idx:
            return eeg_idx, fnirs_idx

    n_fnirs = max(1, (2 * n_chans) // 5)
    n_eeg = n_chans - n_fnirs
    return list(range(n_eeg)), list(range(n_eeg, n_chans))
