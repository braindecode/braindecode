# Authors: Georgios Mentzelopoulos et al. (original NeurIPS 2024 paper)
#          Braindecode developers (independent implementation)
#
# License: BSD-3-Clause

from __future__ import annotations

import math
from typing import Annotated, Optional

import numpy as np
import torch
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import check_n_chans
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    extract_channel_locations_from_chs_info,
)
from braindecode.modules import MultiHeadAttention, PreNormTransformerBlock


class SEEGNificant(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""sEEGnificant from Mentzelopoulos et al. (2024) [mentzelopoulos2024seegnificant]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    :Application: General
    :Modality: iEEG
    :Task: Prediction, Embedding
    :Sampling rate: 400 Hz
    :Inputs: chs_info, n_outputs, n_times

    .. versionadded:: 2.2

    ``SEEGNificant`` is a cross-patient stereotactic EEG (sEEG) decoding
    architecture designed to accommodate heterogeneous electrode placements and
    varying contact counts across neurosurgical participants
    [mentzelopoulos2024seegnificant]_. Raw per-contact waveforms are tokenized
    along time by a 2-D shallow convolutional stem, then processed through
    alternating per-electrode temporal self-attention blocks, multi-scale 3-D
    MNI Gaussian radial-basis-function (RBF) positional encodings, and
    padded-channel-masked spatial self-attention blocks before MLP aggregation
    and optional subject-indexed readout projections.

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/seegnificant_arch.png
        :align: center
        :alt: SEEGNificant architecture
        :width: 100%

    Given 3-D intracranial sEEG :math:`x \in \mathbb{R}^{B \times C \times T}`
    and 3-D MNI contact coordinates :math:`p \in \mathbb{R}^{B \times C \times 3}`
    (in millimetres, derived automatically from ``chs_info`` via ``coord_scale``
    or passed to ``forward``), ``SEEGNificant`` extracts temporal tokens of
    width ``embed_dim`` (:math:`D`), alternates temporal attention, 3-D
    multi-scale Gaussian RBF coordinate injection, and masked spatial attention
    for ``depth`` blocks, and maps the flattened representation through ``mlp``
    and per-subject (or single-subject) task projections::

        x (B, C, T) -> unsqueeze(1) -> (B, 1, C, T)
          -> patch_stem: Conv2d(1 -> D, (1, K_c)) -> BN -> AvgPool2d((1, K_p), (1, S_p)) -> Drop
             -> (B, D, C, T_tok)
          -> depth x:
               1. time_blocks[i] over T_tok per electrode: (B * C, T_tok, D)
               2. + mni_encoding(p): 3-D multi-scale Gaussian RBFs -> (B, D, C, 1)
               3. space_blocks[i] over C per time token (zero-coord padded mask): (B * T_tok, C, D)
             -> (B, D, C, T_tok)
          -> flatten -> (B, D * C * T_tok)
          -> mlp: Linear -> head_activation -> Dropout -> features (B, H_mlp)   [return_features]
          -> subject_proj: (n_subjects x) Linear(H_mlp -> H_head) -> head_activation -> Dropout
          -> final_layer: Linear(H_head, n_outputs) -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``SEEGNificant.patch_stem`` **Per-electrode convolutional temporal tokenizer**

      *Operations.* Applies ``Conv2d(1, embed_dim, (1, conv_kernel_size))``
      without spatial mixing across contacts, ``BatchNorm2d(embed_dim)``,
      ``AvgPool2d((1, pool_kernel_size), stride=(1, pool_stride))``, and
      ``Dropout(drop_prob)``, reducing :math:`T` samples to

      .. math::

          T_{\mathrm{tok}} = \left\lfloor \frac{(T - K_c + 1) - K_p}{S_p} \right\rfloor + 1

      temporal tokens per contact (:math:`T_{\mathrm{tok}} = 105` for the
      1.5-s / 600-sample 400 Hz window in [mentzelopoulos2024seegnificant]_).

      *Role.* Extracts smoothed local temporal envelopes independently on every
      implanted depth contact.

    - ``SEEGNificant.time_blocks`` **Intra-contact temporal Transformer blocks**

      *Operations.* ``depth`` :class:`~braindecode.modules.PreNormTransformerBlock`
      layers operating on ``(B * C, T_tok, D)`` with
      :class:`~braindecode.modules.MultiHeadAttention` scaled by
      :math:`D^{-1/2}` (matching ``scaling = emb_size ** 0.5`` in
      [mentzelopoulos2024seegnificant]_) and a 3-linear feed-forward sub-layer
      ``Linear(D, D) -> Dropout -> Linear(D, E * D) -> activation -> Dropout -> Linear(E * D, D)``.

      *Role.* Models single-contact temporal dynamics before cross-electrode
      interaction.

    - ``SEEGNificant.mni_encoding`` **Multi-scale 3-D MNI Gaussian RBF encoder**

      *Operations.* Evaluates each MNI coordinate :math:`p_{b, c, v}`
      (:math:`v \in \{x, y, z\}`) against :math:`M` grid centers
      ``arange(start, end, step)`` (default :math:`[-90, -70, \dots, 70]` mm,
      :math:`M = 9`) and :math:`S` spatial scales ``rbf_scales`` (default
      :math:`(1, 2, 4, 8, 16, 32, 64)` mm, :math:`S = 7`) using normalized
      1-D Gaussian densities

      .. math::

          \phi_{m, s}(u) = \frac{1}{\sigma_s \sqrt{2 \pi}}
          \exp\!\left(-\frac{(u - \mu_m)^2}{2 \sigma_s^2}\right),

      concatenating the :math:`3 M S = 189` features per contact and projecting
      with ``Linear(3 * M * S, embed_dim) -> Dropout(drop_prob)`` broadcast
      additively over :math:`T_{\mathrm{tok}}`.

      *Role.* Anchors arbitrarily placed depth electrodes in a continuous,
      multi-resolution anatomical MNI coordinate frame without using
      device-pinned ``torch.distributions`` objects.

    - ``SEEGNificant.space_blocks`` **Masked cross-contact spatial Transformer blocks**

      *Operations.* ``depth`` pre-norm blocks operating across electrodes
      ``(B * T_tok, C, D)`` at each time token. When ``mask_zero_coords=True``,
      contacts whose 3-D coordinate triplet sums to zero (:math:`p_{b, c} =
      (0, 0, 0)`) are treated as padded channels and masked symmetrically across
      query/key pairs so real contacts ignore padded slots while padded rows
      remain finite.

      *Role.* Aggregates distributed cortical and subcortical sEEG activity
      across variable-size electrode montages.

    - ``SEEGNificant.mlp``, ``SEEGNificant.subject_proj``, and ``SEEGNificant.final_layer`` **Global MLP and subject task head**

      *Operations.* Flattens ``(B, D, C, T_tok)`` to
      :math:`(B, D \cdot C \cdot T_{\mathrm{tok}})` (closed-form arithmetic:
      :math:`2 \times 28 \times 105 = 5880` in the 21-subject NeurIPS 2024
      setup), projects to ``mlp_hidden_dim`` (``128``) via
      ``Linear -> head_activation -> Dropout``, applies a shared or
      ``subject_index``-selected ``Linear(128, head_hidden_dim) -> head_activation -> Dropout``
      stage (``head_hidden_dim=16``), and maps to ``(B, n_outputs)`` through
      ``final_layer`` (plus optional ``output_activation``, ``None`` by default
      so unconstrained classification logits and signed regression targets work
      with :class:`~braindecode.EEGClassifier` and
      :class:`~braindecode.EEGRegressor`).

      *Role.* Separates cross-subject spatiotemporal feature extraction from
      subject-calibrated readout projections.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** requires ``n_times >= conv_kernel_size + pool_kernel_size - 1``
      (default ``79`` samples; 600 samples = 1.5 s at 400 Hz in
      [mentzelopoulos2024seegnificant]_).
    - **Spatial:** reads 3-D electrode coordinates from ``chs_info`` and scales
      from MNE metres to MNI millimetres by ``coord_scale=1000.0`` (override
      per batch by passing ``mni_coords`` in mm directly to :meth:`forward`).
    - **Spectral:** learns temporal filter envelopes directly from harmonized
      broadband / high-gamma sEEG traces via ``patch_stem``.

    .. rubric:: Additional Mechanisms

    - **Multi-subject routing:** when ``n_subjects > 1``, pass a 1-D integer
      ``subject_index`` tensor of shape ``(batch,)`` in ``[0, n_subjects - 1]``
      to :meth:`forward`; ``SEEGNificant`` gathers each sample's subject
      projection via tensor indexing without Python host-sync loops.
    - **Feature dictionary:** ``model(x, return_features=True)`` returns
      ``{"features": mlp_features, "embedding": mlp_features, "cls_token":
      None}`` of shape ``(batch, mlp_hidden_dim)``, matching ``returnFeatures``
      in [mentzelopoulos2024seegnificant]_.

    Parameters
    ----------
    embed_dim : int, default=2
        Token width :math:`D` per electrode and time token (``emb_size=2`` /
        ``latent_dim=2`` in the 21-subject NeurIPS 2024 model). Must be
        divisible by ``n_heads``.
    depth : int, default=1
        Number of alternating temporal + MNI-RBF + spatial Transformer stages
        (``depth=1`` / ``num_blocks=1`` in [mentzelopoulos2024seegnificant]_).
    n_heads : int, default=1
        Number of attention heads in temporal and spatial blocks
        (``num_heads=1`` in [mentzelopoulos2024seegnificant]_).
    ffn_expansion : int, default=4
        Hidden expansion factor of the 3-linear Transformer feed-forward block
        (``forward_expansion=4`` in [mentzelopoulos2024seegnificant]_).
    conv_kernel_size : int, default=40
        Temporal kernel length :math:`K_c` of the initial ``Conv2d`` layer.
    pool_kernel_size : int, default=40
        Temporal window length :math:`K_p` of ``AvgPool2d`` in ``patch_stem``.
    pool_stride : int, default=5
        Temporal stride :math:`S_p` of ``AvgPool2d`` in ``patch_stem``.
    rbf_grid_bounds : tuple of (float, float, float), default=(-90.0, 80.0, 20.0)
        ``(start, stop_exclusive, step)`` in millimetres defining the 1-D MNI
        RBF grid centers along each anatomical axis.
    rbf_scales : tuple of float, default=(1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
        Standard deviations (in millimetres) of the multi-scale Gaussian RBF
        basis functions at each MNI grid center.
    coord_scale : float, default=1000.0
        Multiplicative scale converting ``chs_info`` ``loc[:3]`` coordinates to
        millimetres (``1000.0`` converts standard MNE metres to MNI mm; use
        ``1.0`` if ``loc[:3]`` is already stored in mm).
    mask_zero_coords : bool, default=True
        Mask contacts with ``(0, 0, 0)`` MNI coordinates in ``space_blocks`` as
        padded channels.
    mlp_hidden_dim : int, default=128
        Output width of the shared post-Transformer ``mlp`` layer.
    head_hidden_dim : int, default=16
        Hidden width of each subject task projection before ``final_layer``.
    n_subjects : int, default=1
        Number of subject-specific ``mlp_hidden_dim -> head_hidden_dim`` task
        projections (``numParticipants`` in [mentzelopoulos2024seegnificant]_).
    subject_specific_final : bool, default=False
        When ``True`` and ``n_subjects > 1``, apply a separate
        ``head_hidden_dim -> n_outputs`` linear weight per subject inside
        ``final_layer`` (matching the 21 independent ``TaskHeads`` MLPs of
        Section 4.3 in [mentzelopoulos2024seegnificant]_).
    drop_prob : float, default=0.5
        Dropout probability across ``patch_stem``, ``mni_encoding``,
        Transformer blocks, ``mlp``, and ``subject_proj``.
    batch_norm_eps : float, default=1e-5
        ``eps`` argument of ``BatchNorm2d`` in ``patch_stem``.
    layer_norm_eps : float, default=1e-5
        ``eps`` argument of ``LayerNorm`` in temporal and spatial blocks.
    activation : type[nn.Module], default=nn.GELU
        Activation class inside the Transformer feed-forward sub-layers.
    head_activation : type[nn.Module], default=nn.ReLU
        Activation class used in ``mlp`` and ``subject_proj``.
    output_activation : type[nn.Module], default=nn.Identity
        Activation class applied after ``final_layer`` (for example ``nn.ReLU``
        when replicating non-negative reaction-time regression in
        [mentzelopoulos2024seegnificant]_; ``nn.Identity`` keeps unconstrained
        logits).

    References
    ----------
    .. [mentzelopoulos2024seegnificant] Mentzelopoulos, G., Chatzipantazis, E.,
       Ramayya, A., Hedlund, M., Buch, V., Daniilidis, K., Kording, K., &
       Vitale, F. (2024). Neural decoding from stereotactic EEG: accounting for
       electrode variability across subjects. Advances in Neural Information
       Processing Systems (NeurIPS 2024), 37, 108600-108624.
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
        embed_dim: PositiveInt = 2,
        depth: PositiveInt = 1,
        n_heads: PositiveInt = 1,
        ffn_expansion: PositiveInt = 4,
        conv_kernel_size: PositiveInt = 40,
        pool_kernel_size: PositiveInt = 40,
        pool_stride: PositiveInt = 5,
        rbf_grid_bounds: tuple[float, float, float] = (-90.0, 80.0, 20.0),
        rbf_scales: tuple[PositiveFloat, ...] = (
            1.0,
            2.0,
            4.0,
            8.0,
            16.0,
            32.0,
            64.0,
        ),
        coord_scale: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1000.0,
        mask_zero_coords: bool = True,
        mlp_hidden_dim: PositiveInt = 128,
        head_hidden_dim: PositiveInt = 16,
        n_subjects: PositiveInt = 1,
        subject_specific_final: bool = False,
        drop_prob: Probability = 0.5,
        batch_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        layer_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        activation: type[nn.Module] = nn.GELU,
        head_activation: type[nn.Module] = nn.ReLU,
        output_activation: type[nn.Module] = nn.Identity,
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
            ("output_activation", output_activation),
        ):
            if not isinstance(act_cls, type) or not issubclass(act_cls, nn.Module):
                raise ValueError(
                    f"{act_name} must be an nn.Module subclass, got {act_cls!r}."
                )
        if embed_dim % n_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by n_heads ({n_heads})."
            )
        grid_start, grid_end, grid_step = rbf_grid_bounds
        if grid_step <= 0.0 or grid_end <= grid_start:
            raise ValueError(
                "rbf_grid_bounds (start, stop, step) must satisfy step > 0 and "
                f"stop > start, got {rbf_grid_bounds!r}."
            )
        if len(rbf_scales) == 0:
            raise ValueError("rbf_scales must contain at least one positive scale.")

        min_times = conv_kernel_size + pool_kernel_size - 1
        self._min_n_times = min_times
        if self.n_times < min_times:
            raise ValueError(
                f"{type(self).__name__} needs at least {min_times} time "
                f"samples and got n_times={self.n_times}."
            )

        n_conv_times = self.n_times - conv_kernel_size + 1
        self.n_time_tokens = (n_conv_times - pool_kernel_size) // pool_stride + 1

        self.embed_dim = embed_dim
        self.depth = depth
        self.n_heads = n_heads
        self.ffn_expansion = ffn_expansion
        self.conv_kernel_size = conv_kernel_size
        self.pool_kernel_size = pool_kernel_size
        self.pool_stride = pool_stride
        self.rbf_grid_bounds = tuple(float(v) for v in rbf_grid_bounds)
        self.rbf_scales = tuple(float(v) for v in rbf_scales)
        self.coord_scale = coord_scale
        self.mask_zero_coords = mask_zero_coords
        self.mlp_hidden_dim = mlp_hidden_dim
        self.head_hidden_dim = head_hidden_dim
        self.n_subjects = n_subjects
        self.subject_specific_final = subject_specific_final
        self.drop_prob = drop_prob
        self.batch_norm_eps = batch_norm_eps
        self.layer_norm_eps = layer_norm_eps
        self.activation = activation
        self.head_activation = head_activation
        self.output_activation = output_activation

        coords_mm = _extract_mni_coords_mm(
            chs_info=self._signal_param("chs_info"),
            n_chans=self.n_chans,
            coord_scale=coord_scale,
        )
        self.register_buffer("default_mni_coords", coords_mm, persistent=False)

        # Shallow 2-D per-electrode temporal tokenizer (PatchEmbedding)
        self.patch_stem = nn.Sequential(
            nn.Conv2d(1, embed_dim, kernel_size=(1, conv_kernel_size), stride=(1, 1)),
            nn.BatchNorm2d(embed_dim, eps=batch_norm_eps),
            nn.AvgPool2d(kernel_size=(1, pool_kernel_size), stride=(1, pool_stride)),
            nn.Dropout(drop_prob),
        )

        # Per-contact temporal Transformer blocks (TimeTransformerEncoder)
        attn_scale = embed_dim**-0.5
        self.time_blocks = nn.ModuleList(
            [
                PreNormTransformerBlock(
                    dim=embed_dim,
                    attn=MultiHeadAttention(
                        emb_size=embed_dim,
                        num_heads=n_heads,
                        dropout=drop_prob,
                        scale=attn_scale,
                    ),
                    ffn=_build_seeg_ffn(
                        embed_dim=embed_dim,
                        expansion=ffn_expansion,
                        drop_prob=drop_prob,
                        activation=activation,
                    ),
                    drop_prob=drop_prob,
                    eps=layer_norm_eps,
                )
                for _ in range(depth)
            ]
        )

        # Multi-scale 3-D MNI Gaussian RBF coordinate encoder
        self.mni_encoding = _MNIGaussianCoordinates(
            embed_dim=embed_dim,
            grid_bounds=self.rbf_grid_bounds,
            scales=self.rbf_scales,
            drop_prob=drop_prob,
        )

        # Masked cross-contact spatial Transformer blocks (SpaceTransformerEncoder)
        self.space_blocks = nn.ModuleList(
            [
                _SpatialElectrodeStage(
                    embed_dim=embed_dim,
                    n_heads=n_heads,
                    ffn_expansion=ffn_expansion,
                    drop_prob=drop_prob,
                    layer_norm_eps=layer_norm_eps,
                    activation=activation,
                )
                for _ in range(depth)
            ]
        )

        # Closed-form flattened dimension: embed_dim * n_chans * n_time_tokens
        flat_features = embed_dim * self.n_chans * self.n_time_tokens
        self.mlp = nn.Sequential(
            nn.Linear(flat_features, mlp_hidden_dim),
            head_activation(),
            nn.Dropout(drop_prob),
        )

        use_subject_slots = subject_specific_final and n_subjects > 1
        self.subject_proj = _SubjectProjector(
            in_features=mlp_hidden_dim,
            out_features=head_hidden_dim,
            n_subjects=n_subjects,
            expand_subject_slots=use_subject_slots,
            drop_prob=drop_prob,
            activation=head_activation,
        )
        final_in_dim = (
            n_subjects * (head_hidden_dim + 1) if use_subject_slots else head_hidden_dim
        )
        self.final_layer = nn.Linear(
            final_in_dim, self.n_outputs, bias=not use_subject_slots
        )
        self.out_act = output_activation()

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset all submodule parameters."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()

    def _forward_impl(
        self,
        x: torch.Tensor,
        mni_coords: torch.Tensor | None,
        subject_index: torch.Tensor | None,
        return_features: bool,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Execute ``SEEGNificant`` forward logic outside the BN decorator scope."""
        if x.size(-1) != self.n_times:
            raise ValueError(
                f"SEEGNificant expects n_times={self.n_times}, got {x.size(-1)}."
            )

        batch_size = x.size(0)
        if mni_coords is None:
            coords = self.default_mni_coords.to(dtype=x.dtype, device=x.device).expand(
                batch_size, -1, -1
            )
        else:
            if (
                mni_coords.ndim != 3
                or mni_coords.size(0) != batch_size
                or mni_coords.size(1) != self.n_chans
                or mni_coords.size(2) != 3
            ):
                raise ValueError(
                    f"Expected mni_coords shape ({batch_size}, {self.n_chans}, 3), "
                    f"got {mni_coords.shape}."
                )
            coords = mni_coords.to(dtype=x.dtype, device=x.device)

        if self.n_subjects > 1:
            if subject_index is None:
                raise ValueError(
                    f"subject_index is required when n_subjects={self.n_subjects} > 1."
                )
            if subject_index.ndim != 1 or subject_index.size(0) != batch_size:
                raise ValueError(
                    f"Expected 1-D subject_index of length {batch_size}, "
                    f"got {subject_index.shape}."
                )
        elif subject_index is not None and (
            subject_index.ndim != 1 or subject_index.size(0) != batch_size
        ):
            raise ValueError(
                f"Expected 1-D subject_index of length {batch_size}, "
                f"got {subject_index.shape}."
            )

        # Tokenize per-contact waveforms: (B, 1, C, T) -> (B, D, C, T_tok)
        tokens = self.patch_stem(x.unsqueeze(1))
        n_tok = tokens.size(-1)

        # Identify zero-coordinate padded channels: (B * T_tok, C) boolean mask
        pad_mask: torch.Tensor | None = None
        if self.mask_zero_coords:
            padded_ch = coords.sum(dim=-1) == 0
            pad_mask = (
                padded_ch.unsqueeze(-1)
                .expand(batch_size, self.n_chans, n_tok)
                .permute(0, 2, 1)
                .reshape(batch_size * n_tok, self.n_chans)
            )

        # Alternating per-contact temporal attention, 3-D MNI RBFs, and spatial attention
        for time_block, space_block in zip(self.time_blocks, self.space_blocks):
            # Fold batch and electrodes for temporal self-attention: (B * C, T_tok, D)
            t_in = tokens.permute(0, 2, 3, 1).reshape(
                batch_size * self.n_chans, n_tok, self.embed_dim
            )
            t_out = time_block(t_in)
            tokens = t_out.reshape(
                batch_size, self.n_chans, n_tok, self.embed_dim
            ).permute(0, 3, 1, 2)

            # Inject multi-scale 3-D MNI Gaussian RBF coordinate embeddings: (B, D, C, T_tok)
            tokens = self.mni_encoding(tokens, coords)

            # Fold batch and time tokens for cross-contact spatial attention: (B * T_tok, C, D)
            s_in = tokens.permute(0, 3, 2, 1).reshape(
                batch_size * n_tok, self.n_chans, self.embed_dim
            )
            s_out = space_block(s_in, pad_mask)
            tokens = s_out.reshape(
                batch_size, n_tok, self.n_chans, self.embed_dim
            ).permute(0, 3, 2, 1)

        # Flatten spatiotemporal tensor and project via shared MLP: (B, H_mlp)
        flat = tokens.contiguous().reshape(batch_size, -1)
        mlp_features = self.mlp(flat)
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": mlp_features,
                "embedding": mlp_features,
                "cls_token": None,
            }
            return out

        # Subject-specific (or single-subject) hidden projection + output head: (B, n_outputs)
        head_hidden = self.subject_proj(mlp_features, subject_index)
        logits = self.final_layer(head_hidden)
        return self.out_act(logits)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        mni_coords: Optional[torch.Tensor] = None,
        subject_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Decode sEEG ``x`` into predictions or shared ``mlp`` embeddings.

        Parameters
        ----------
        x : torch.Tensor
            Input sEEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": mlp_features, "embedding":
            mlp_features, "cls_token": None}`` of shape ``(batch, mlp_hidden_dim)``.
        mni_coords : torch.Tensor or None, default=None
            Optional per-sample 3-D MNI contact coordinates in millimetres of
            shape ``(batch, n_chans, 3)``. Defaults to coordinates extracted
            from ``chs_info`` scaled by ``coord_scale``.
        subject_index : torch.Tensor or None, default=None
            1-D integer subject indices ``(batch,)`` in ``[0, n_subjects - 1]``
            required when ``n_subjects > 1``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Output tensor ``(batch, n_outputs)``, or the feature dictionary when
            ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                "SEEGNificant expects a 3-D input (batch, n_chans, n_times), "
                f"got {x.shape}."
            )
        check_n_chans(x, self.n_chans, "SEEGNificant")
        return self._forward_impl(x, mni_coords, subject_index, return_features)


def _build_seeg_ffn(
    embed_dim: int,
    expansion: int,
    drop_prob: float,
    activation: type[nn.Module],
) -> nn.Sequential:
    """Build the 3-linear ``FeedForwardBlock`` of ``seegnificant``."""
    hidden_dim = expansion * embed_dim
    return nn.Sequential(
        nn.Linear(embed_dim, embed_dim),
        nn.Dropout(drop_prob),
        nn.Linear(embed_dim, hidden_dim),
        activation(),
        nn.Dropout(drop_prob),
        nn.Linear(hidden_dim, embed_dim),
    )


class _MNIGaussianCoordinates(nn.Module):
    """Multi-scale 3-D MNI Gaussian RBF coordinate encoder (``mniPositionalEncoding``).

    Steps:
        1. Evaluate 1-D Normal PDFs at ``M * S`` ``(center, scale)`` pairs for
           each coordinate ``(x, y, z)`` -> ``(B, C, 3 * M * S)``.
        2. Project to ``embed_dim`` with ``Linear -> Dropout`` -> ``(B, C, D)``.
        3. Permute to ``(B, D, C, 1)`` and add to ``tokens`` -> ``(B, D, C, T_tok)``.

    Input shapes:
        ``tokens``: ``(batch, embed_dim, n_chans, n_time_tokens)``,
        ``mni_coords``: ``(batch, n_chans, 3)``.
    Output shape: ``(batch, embed_dim, n_chans, n_time_tokens)``.
    """

    def __init__(
        self,
        embed_dim: int,
        grid_bounds: tuple[float, float, float],
        scales: tuple[float, ...],
        drop_prob: float,
    ) -> None:
        super().__init__()
        means = torch.arange(
            start=grid_bounds[0],
            end=grid_bounds[1],
            step=grid_bounds[2],
            dtype=torch.float64,
        )
        stds = torch.tensor(scales, dtype=torch.float64)
        centers = means.repeat_interleave(stds.numel())
        repeated_stds = stds.repeat(means.numel())
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("scales", repeated_stds, persistent=False)

        in_features = 3 * centers.numel()
        self.projection = nn.Linear(in_features, embed_dim)
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, tokens: torch.Tensor, mni_coords: torch.Tensor) -> torch.Tensor:
        batch_size, n_chans, _ = mni_coords.shape
        centers = self.centers.to(dtype=tokens.dtype, device=tokens.device)
        scales = self.scales.to(dtype=tokens.dtype, device=tokens.device)

        # Closed-form Normal PDF at every (grid_center, scale) pair: (B, C, 3, M * S)
        z = (mni_coords.unsqueeze(-1) - centers) / scales
        norm_const = scales * math.sqrt(2.0 * math.pi)
        rbf = torch.exp(-0.5 * z.square()) / norm_const

        # Flatten (x, y, z) x (M * S) basis responses and project: (B, C, D)
        rbf_flat = rbf.reshape(batch_size, n_chans, -1)
        coord_emb = self.dropout(self.projection(rbf_flat))
        # Broadcast coordinate features across temporal tokens: (B, D, C, T_tok)
        return tokens + coord_emb.permute(0, 2, 1).unsqueeze(-1)


class _SpatialChannelMixing(nn.Module):
    """Cross-electrode self-mixing with symmetric padded-contact masking.

    Steps:
        1. Project ``x`` with ``queries``, ``keys``, ``values`` and split into
           ``n_heads`` -> ``(B_t, H, C, d_h)``.
        2. Compute scaled dot-product energies ``(Q @ K^T) / sqrt(D)`` and fill
           any ``(i, j)`` pair touching a padded channel with a large negative
           constant -> ``(B_t, H, C, C)``.
        3. Apply ``softmax``, ``att_drop``, multiply by ``V``, merge heads, and
           apply ``projection`` -> ``(B_t, C, D)``.

    Input shape: ``(batch * n_time_tokens, n_chans, embed_dim)``.
    Output shape: ``(batch * n_time_tokens, n_chans, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        drop_prob: float,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.scale = embed_dim**-0.5

        self.keys = nn.Linear(embed_dim, embed_dim)
        self.queries = nn.Linear(embed_dim, embed_dim)
        self.values = nn.Linear(embed_dim, embed_dim)
        self.att_drop = nn.Dropout(drop_prob)
        self.projection = nn.Linear(embed_dim, embed_dim)

    def forward(
        self, x: torch.Tensor, pad_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        bt, n_chans, _ = x.shape
        # Project queries, keys, and values across electrodes: (B_t, H, C, d_h)
        q = (
            self.queries(x)
            .reshape(bt, n_chans, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        k = (
            self.keys(x)
            .reshape(bt, n_chans, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        v = (
            self.values(x)
            .reshape(bt, n_chans, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )

        # Pairwise electrode scores scaled by emb_size ** -0.5: (B_t, H, C, C)
        energy = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if pad_mask is not None:
            # Symmetric padded-electrode mask: mask[i, j] = pad[i] | pad[j]
            pair_mask = pad_mask.unsqueeze(1).unsqueeze(3) | pad_mask.unsqueeze(
                1
            ).unsqueeze(2)
            fill_val = -1e4 if energy.dtype in (torch.float16, torch.bfloat16) else -1e9
            energy = energy.masked_fill(pair_mask, fill_val)

        # Softmax weights, attention dropout, and value aggregation: (B_t, C, D)
        att = self.att_drop(torch.softmax(energy, dim=-1))
        out = (
            torch.matmul(att, v)
            .permute(0, 2, 1, 3)
            .reshape(bt, n_chans, self.embed_dim)
        )
        return self.projection(out)


class _SpatialElectrodeStage(nn.Module):
    """Pre-norm spatial electrode stage pairing ``_SpatialChannelMixing`` and 3-linear FFN.

    Steps:
        1. ``x = x + attn_drop(attn(attn_norm(x), pad_mask))`` -> ``(B_t, C, D)``.
        2. ``x = x + ffn_drop(ffn(ffn_norm(x)))`` -> ``(B_t, C, D)``.

    Input shape: ``(batch * n_time_tokens, n_chans, embed_dim)``.
    Output shape: ``(batch * n_time_tokens, n_chans, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        ffn_expansion: int,
        drop_prob: float,
        layer_norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.attn = _SpatialChannelMixing(
            embed_dim=embed_dim,
            n_heads=n_heads,
            drop_prob=drop_prob,
        )
        self.attn_drop = nn.Dropout(drop_prob)

        self.ffn_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.ffn = _build_seeg_ffn(
            embed_dim=embed_dim,
            expansion=ffn_expansion,
            drop_prob=drop_prob,
            activation=activation,
        )
        self.ffn_drop = nn.Dropout(drop_prob)

    def forward(
        self, x: torch.Tensor, pad_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Pre-norm masked cross-electrode self-mixing residual: (B_t, C, D)
        x = x + self.attn_drop(self.attn(self.attn_norm(x), pad_mask))
        # Pre-norm 3-linear feed-forward residual: (B_t, C, D)
        return x + self.ffn_drop(self.ffn(self.ffn_norm(x)))


class _SubjectProjector(nn.Module):
    """Single- or multi-subject ``Linear -> activation -> Dropout`` projection.

    Steps:
        1. When ``n_subjects == 1``, apply ``Linear(in_features, out_features)`` -> ``(B, H_head)``.
        2. When ``n_subjects > 1``, gather per-sample ``weight[subject_index]`` and
           ``bias[subject_index]`` and compute ``bmm`` -> ``(B, H_head)``.
        3. Apply ``act`` and ``dropout``, and when ``expand_subject_slots=True``
           place ``[hidden, 1]`` into the sample's subject slot ->
           ``(B, n_subjects * (H_head + 1))``.

    Input shape: ``(batch, in_features)``.
    Output shape: ``(batch, out_features)`` or ``(batch, n_subjects * (out_features + 1))``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_subjects: int,
        expand_subject_slots: bool,
        drop_prob: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.n_subjects = n_subjects
        self.in_features = in_features
        self.out_features = out_features
        self.expand_subject_slots = expand_subject_slots
        if n_subjects == 1:
            self.linear: nn.Linear | None = nn.Linear(in_features, out_features)
            self.weights: nn.Parameter | None = None
            self.biases: nn.Parameter | None = None
        else:
            self.linear = None
            self.weights = nn.Parameter(
                torch.empty(n_subjects, out_features, in_features)
            )
            self.biases = nn.Parameter(torch.empty(n_subjects, out_features))
        self.act = activation()
        self.dropout = nn.Dropout(drop_prob)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.linear is not None:
            self.linear.reset_parameters()
        elif self.weights is not None and self.biases is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            for idx in range(self.n_subjects):
                nn.init.kaiming_uniform_(self.weights[idx], a=math.sqrt(5))
            nn.init.uniform_(self.biases, -bound, bound)

    def forward(
        self, x: torch.Tensor, subject_index: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.linear is not None:
            # Shared single-subject projection: (B, H_head)
            return self.dropout(self.act(self.linear(x)))

        assert self.weights is not None and self.biases is not None
        assert subject_index is not None
        idx = subject_index.to(dtype=torch.long, device=x.device)
        # Gather per-sample subject projection weights without host sync: (B, H_head)
        w = self.weights.index_select(0, idx)
        b = self.biases.index_select(0, idx)
        hidden = self.dropout(self.act(torch.bmm(w, x.unsqueeze(-1)).squeeze(-1) + b))
        if not self.expand_subject_slots:
            return hidden

        # Route [hidden, 1] into each sample's subject block for a single Linear final_layer
        ones = torch.ones((hidden.size(0), 1), dtype=hidden.dtype, device=hidden.device)
        aug = torch.cat((hidden, ones), dim=-1)
        one_hot = torch.nn.functional.one_hot(idx, num_classes=self.n_subjects).to(
            dtype=hidden.dtype
        )
        return (one_hot.unsqueeze(-1) * aug.unsqueeze(1)).reshape(
            hidden.size(0), self.n_subjects * (self.out_features + 1)
        )


def _extract_mni_coords_mm(
    chs_info: list[dict] | None,
    n_chans: int,
    coord_scale: float,
) -> torch.Tensor:
    """Extract ``(1, n_chans, 3)`` MNI coordinates in mm from ``chs_info``."""
    extracted = extract_channel_locations_from_chs_info(
        chs_info, num_channels=n_chans, fill_missing=True
    )
    if extracted is None:
        coords = np.zeros((n_chans, 3), dtype=np.float64)
    else:
        coords = np.asarray(extracted, dtype=np.float64).copy()
        coords[~np.isfinite(coords)] = 0.0
        coords *= coord_scale
    return torch.tensor(coords, dtype=torch.float32).unsqueeze(0)
