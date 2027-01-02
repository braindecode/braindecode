# Authors: Dulhan Jayalath (original SimpleB2T)
#          Oiwi Parker Jones (original SimpleB2T)
#          Meta Platforms, Inc. and affiliates (original SimpleConvTimeAgg)
#          Bruno Aristimunha <b.aristimunha@gmail.com> (Braindecode adaptation)
#
# License: Attribution-NonCommercial 4.0 International (CC BY-NC 4.0; see NOTICE.txt)
# Adapted from https://github.com/neural-processing-lab/SimpleB2T (MIT, commit 51ef953)
# and its vendored SimpleConvTimeAgg modules from Meta Platforms, Inc. (CC BY-NC 4.0).

"""SimpleB2T: isolated-window MEG/EEG word-embedding decoder."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal, Optional

import torch
from pydantic import NonNegativeInt, PositiveFloat, PositiveInt
from torch import Tensor, nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Fraction,
    OddInt,
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    has_valid_locations,
    positions_from_chs_info,
)
from braindecode.modules import ChannelMerger, Residual, SubjectLayers

__all__ = ["SimpleB2T"]


class SimpleB2T(EEGModuleMixin, nn.Module, license="cc-by-nc-4.0"):
    r"""SimpleB2T from Jayalath and Parker Jones (2026) [jayalath2026shortcuts]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    :Application: Speech Decoding
    :Modality: EEG, MEG
    :Task: Prediction, Embedding
    :Sampling rate: 50 Hz
    :Inputs: chs_info, n_outputs

    .. versionadded:: 2.2

    SimpleB2T (``ClinicalCNN`` paired with ``SimpleConvTimeAgg``, the ``"ours"``
    decoder of `neural-processing-lab/SimpleB2T
    <https://github.com/neural-processing-lab/SimpleB2T/tree/51ef953>`_) decodes
    each M/EEG word window independently into a unit-norm word-embedding space
    (frozen 1024-D T5-Large targets in the paper), preventing sequence decoders
    from exploiting inter-word timing shortcuts caused by overlapping neural
    windows. This class implements the neural encoder and residual MLP
    word-embedding projector together with a linear downstream head; the
    contrastive D-SigLIP loss, multi-observation score aggregation, and frozen
    language-model beam search belong to training and decoding and are not part
    of this module.

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/simpleb2t_arch.png
        :align: center
        :alt: SimpleB2T architecture
        :width: 100%

        SimpleB2T isolated-window M/EEG word-embedding decoder (original
        Braindecode diagram).

    Each window is processed in isolation without cross-word attention. A 2D
    Fourier spatial channel merger [defossez2023]_, a ``1 x 1`` channel
    projection, and a subject-specific linear layer standardize the sensor
    axis; a dilated residual ``Conv1d`` + ``GLU`` backbone extracts multi-scale
    temporal features without downsampling; additive temporal self-attention
    [dascoli2024]_ [bahdanau2015]_ aggregates the window into one vector that
    is L2-normalized; and a pre-norm residual MLP projects it onto the unit
    hypersphere before ``final_layer``. With batch size ``B``, ``C`` input
    sensors (``n_chans``), ``T`` time samples (``n_times``), ``V`` virtual
    channels (``n_virtual_channels``), initial width ``D_0``
    (``initial_linear``), conv width ``H`` (``conv_hidden``), and embedding
    width ``E`` (``embed_dim``)::

        x (B, C, T) -> spatial ChannelMerger       -> (B, V, T)   [or (B, C, T) without locations]
                    -> 1x1 input projection        -> (B, D_0, T)
                    -> subject linear layer        -> (B, D_0, T)
                    -> dilated Conv1d + GLU stack  -> (B, E, T)
                    -> temporal aggregation + L2   -> (B, E)
                    -> residual MLP + LN + L2      -> (B, E)      [return_features=True]
                    -> linear output head          -> (B, n_outputs)

    .. rubric:: Macro Components

    ``SimpleB2T.merger`` **2D Fourier spatial ChannelMerger** (optional)
        *Operations.* :class:`~braindecode.modules.ChannelMerger` min-max
        normalizes the 3D sensor ``(x, y)`` coordinates from ``chs_info`` onto
        ``[0, 1]^2``, evaluates a 2D Fourier basis of dimension ``F``
        (``fourier_emb_dim``), and computes ``V`` softmax-weighted sensor
        combinations mapping ``(B, C, T) -> (B, V, T)``. During training,
        sensors within Euclidean radius ``merger_drop_prob`` of a random center
        in ``[0, 1]^2`` are masked before the softmax.

        *Role.* Projects arbitrary sensor layouts onto a fixed virtual-channel
        basis. Auto-disables with a ``UserWarning`` when ``chs_info`` lacks
        usable 3D coordinates.

    ``SimpleB2T.initial_linear`` **1x1 input projection** (optional)
        *Operations.* ``nn.Conv1d(in_channels, D_0, kernel_size=1)`` mapping
        ``(B, V, T)`` (or ``(B, C, T)`` without the merger) to
        ``(B, D_0, T)``. Skipped when ``initial_linear=0``.

        *Role.* Expands the merged virtual channels into the wider ``D_0=512``
        representation consumed by the subject layer.

    ``SimpleB2T.subject_layers`` **Subject-specific linear layer** (optional)
        *Operations.* :class:`~braindecode.modules.SubjectLayers` applies a
        learned matrix :math:`\mathbf{W}_s \in \mathbb{R}^{D_0 \times D_0}` per
        subject ``s`` at every time step,
        :math:`\mathbf{u}_s(t) = \mathbf{W}_s^\top \mathbf{h}_s(t)`. With the
        default ``n_subjects=1``, ``subject_index=None`` selects subject ``0``.

        *Role.* Absorbs participant-specific spatial mixing before the shared
        temporal encoder.

    ``SimpleB2T.encoder`` **Dilated residual Conv1d + GLU sequence**
        *Operations.* ``_ConvSequence`` runs ``conv_depth`` same-padded
        ``Conv1d`` stages of odd ``kernel_size`` and exponentially growing
        dilation ``d_k = dilation_growth ** (k mod dilation_period)``. Input
        dropout (``input_drop_prob``) precedes stage ``0``. Non-final stages
        apply ``Conv1d -> BatchNorm1d -> activation -> Dropout``, add a
        residual skip connection whenever input and output channel widths match
        (``skip=True``), and apply a contextual ``Conv1d(ch, 2 * ch) -> GLU``
        gate every ``glu`` stages; the final stage is a linear dilated
        ``Conv1d`` projecting to ``E = embed_dim`` without normalization or
        activation, yielding ``(B, E, T)``.

        *Role.* Grows the temporal receptive field across the full word window
        while preserving sample-level temporal resolution for attention pooling.

    ``SimpleB2T.time_agg`` **Temporal aggregation and L2 normalization**
        *Operations.* Aggregates ``\mathbf{H} \in \mathbb{R}^{B \times E \times T}``
        across time and L2-normalizes the pooled vector:

        .. math::

            \alpha_t = \operatorname{softmax}_t\!\left(
                \mathbf{v}_a^\top \tanh(\mathbf{W}_a \mathbf{h}_t + \mathbf{b}_w) + b_v
            \right),
            \qquad
            \mathbf{c} = \sum_{t=1}^{T} \alpha_t \mathbf{h}_t,
            \qquad
            \mathbf{y} = \frac{\mathbf{c}}{\max(\|\mathbf{c}\|_2, \epsilon)}.

        ``time_agg_out="gap"`` replaces attention with temporal mean pooling
        and ``"linear"`` with a learned linear projection over fixed ``n_times``.

        *Role.* Focuses on informative neural latencies within the isolated
        word window without relying on adjacent words.

    ``SimpleB2T.projector`` **Pre-norm residual MLP projector and L2 normalization**
        *Operations.* ``mlp_depth`` residual blocks
        :math:`\mathbf{y} \leftarrow \mathbf{y} + \mathbf{W}_2 \operatorname{Dropout}(\phi(\mathbf{W}_1 \operatorname{LN}(\mathbf{y})))`
        with hidden width ``mlp_hidden_dim``, followed by ``LayerNorm(E)`` and
        L2 normalization :math:`\mathbf{z} = \tilde{\mathbf{z}} / \max(\|\tilde{\mathbf{z}}\|_2, \epsilon)`.

        *Role.* Maps the pooled neural vector onto the unit word-embedding
        hypersphere; ``model(x, return_features=True)`` exposes ``z`` as both
        ``"features"`` and ``"embedding"``.

    ``SimpleB2T.final_layer`` **Downstream linear head**
        *Operations.* ``nn.Linear(embed_dim, n_outputs)`` mapping
        ``(B, E) -> (B, n_outputs)``.

        *Role.* Adapts the unit embedding to classification or regression
        targets within Braindecode; build with ``n_outputs=None`` and call
        ``model(x, return_features=True)`` for pure unit-norm word embeddings.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** ``conv_depth=5`` dilated convolutions (``d = 1, 2, 4, 8, 16``
      with ``kernel_size=3`` and ``glu_context=1``) span a 67-sample
      (1.34 s at 50 Hz) receptive field per time step before Bahdanau attention
      pools over all ``T`` steps.
    - **Spatial:** 2D Fourier positional embeddings of ``chs_info`` coordinates
      drive ``n_virtual_channels=270`` spatial softmax attention heads,
      followed by ``1 x 1`` mixing and ``SubjectLayers``.
    - **Spectral:** No explicit time-frequency transform; frequency selectivity
      is learned jointly by the multi-dilation temporal kernels and GLU gates.

    .. rubric:: Additional Mechanisms

    - **Reference input preprocessing:** In [jayalath2026shortcuts]_, 306-channel
      LibriBrain MEG recordings are resampled to ``50 Hz``, cut into ``3.0 s``
      word-onset windows (``n_times=150``), baseline-corrected per channel by
      subtracting the mean over the first ``25`` samples (``0.5 s``), and
      clamped to ``[-5, 5]``.
    - **Equivalence with the reference implementation:** For identical weights,
      ``model(x, return_features=True)["features"]`` matches ``ClinicalCNN``
      (``neural-processing-lab/SimpleB2T@51ef953``) in float64 forward and
      backward. The reference's unused query projection
      (``BahdanauAttention.Ua``, an uninitialized ``LazyLinear`` never called
      when ``queries=None``) is omitted so all parameters are eagerly
      initialized and differentiable. With ``n_subjects=1``, shared merger
      heads ``(V, F)`` are identical to the reference's ``(1, V, F)`` slice.
    - **Scope:** Cross-word sequence context (``SentenceCNN``), ``ch_mask``,
      D-SigLIP loss, and Qwen beam-search decoding are not part of this class.

    Parameters
    ----------
    embed_dim : int, default=1024
        Width of the CNN output and unit word-embedding space (``dim`` and
        ``n_outputs`` of ``SimpleConvTimeAgg`` in the reference).
    use_channel_merger : bool, default=True
        Prepend :class:`~braindecode.modules.ChannelMerger` using 2D normalized
        sensor positions from ``chs_info`` (``merger`` in the reference).
        Auto-disables with a ``UserWarning`` when ``chs_info`` has no usable
        3D coordinates.
    n_virtual_channels : int, default=270
        Number of virtual channels output by the spatial merger
        (``merger_channels`` in the reference).
    fourier_emb_dim : int, default=2048
        Dimension of the 2D Fourier position basis; must satisfy
        ``fourier_emb_dim == 2 * n_freqs**2`` for an integer ``n_freqs``
        (``merger_pos_dim`` in the reference).
    merger_drop_prob : float, default=0.2
        Training-time spatial dropout radius in ``[0, 1)`` normalized position
        space (``merger_dropout`` in the reference).
    initial_linear : int, default=512
        Output channels of the ``1 x 1`` input projection; ``0`` omits the
        projection (``initial_linear`` in the reference).
    use_subject_layers : bool, default=True
        Apply :class:`~braindecode.modules.SubjectLayers` after the ``1 x 1``
        projection (``subject_layers`` in the reference).
    n_subjects : int, default=1
        Number of subject matrices in ``SubjectLayers`` (``n_subjects`` in the
        reference). When ``n_subjects > 1`` and ``use_subject_layers=True``,
        pass ``subject_index`` to :meth:`forward`.
    subject_layers_id : bool, default=False
        Initialize subject matrices to scaled identity instead of Gaussian draws
        (``subject_layers_id`` in the reference).
    conv_hidden : int, default=160
        Base channel width of intermediate dilated convolution stages
        (``hidden`` in the reference).
    conv_depth : int, default=5
        Number of dilated convolution stages (``depth`` of ``cnn`` in the
        reference).
    kernel_size : int, default=3
        Odd temporal kernel size of every dilated ``Conv1d`` stage
        (``kernel_size`` in the reference).
    growth : float, default=1.0
        Per-stage width multiplier ``round(conv_hidden * growth**k)`` before
        the final ``embed_dim`` stage (``growth`` in the reference).
    dilation_growth : int, default=2
        Multiplicative dilation factor between consecutive stages
        (``dilation_growth`` in the reference).
    dilation_period : int or None, default=5
        Reset dilation to ``1`` every ``dilation_period`` stages; ``None``
        disables resets (``dilation_period`` in the reference).
    skip : bool, default=True
        Add residual skip connections on stages whose input and output channel
        widths match (``skip`` in the reference).
    batch_norm : bool, default=True
        Apply ``BatchNorm1d`` after each non-final convolution
        (``batch_norm`` in the reference).
    glu : int, default=2
        Insert a contextual ``Conv1d -> GLU`` gate every ``glu`` stages; ``0``
        disables GLU gating (``glu`` in the reference).
    glu_context : int, default=1
        Half-width of the GLU ``Conv1d`` kernel ``1 + 2 * glu_context``
        (``glu_context`` in the reference).
    input_drop_prob : float, default=0.1
        Dropout probability in ``[0, 1)`` applied before the first convolution
        stage (``dropout_input`` in the reference).
    conv_drop_prob : float, default=0.0
        Dropout probability after each non-final convolution activation
        (``conv_dropout`` in the reference).
    time_agg_out : {"att", "gap", "linear"}, default="att"
        Temporal aggregation over ``(B, embed_dim, T)``: Bahdanau additive
        self-attention (``"att"``), global average pooling (``"gap"``), or a
        learned linear map over fixed ``n_times`` (``"linear"``)
        (``time_agg_out`` in the reference).
    att_hidden_dim : int, default=256
        Hidden dimension of the Bahdanau temporal attention scorer when
        ``time_agg_out="att"`` (``hidden_size`` in ``BahdanauAttention``).
    mlp_depth : int, default=4
        Number of pre-norm residual MLP blocks in ``projector``
        (``mlp_depth`` / ``ClinicalCNN.depth`` in the reference).
    mlp_hidden_dim : int, default=2048
        Hidden width of each residual MLP block (``mlp_hidden`` /
        ``ClinicalCNN.hidden`` in the reference).
    activation : type[nn.Module], default=nn.GELU
        Activation class used in the non-final convolution stages and in the
        residual MLP blocks (``gelu=True`` in the reference).
    drop_prob : float, default=0.0
        Dropout probability inside each residual MLP block after the activation.

    References
    ----------
    .. [jayalath2026shortcuts] Jayalath, D., & Parker Jones, O. (2026).
       Removing Timing Shortcuts Improves Non-Invasive Brain-to-Text.
       arXiv preprint arXiv:2609.40359.
    .. [defossez2023] Défossez, A., Caucheteux, C., Rapin, J., Kabeli, O., &
       King, J.-R. (2023). Decoding speech perception from non-invasive brain
       recordings. Nature Machine Intelligence, 5(10), 1097-1107.
    .. [dascoli2024] d'Ascoli, S., Bel, C., Rapin, J., Banville, H.,
       Benchetrit, Y., Pallier, C., & King, J.-R. (2024). Towards decoding
       individual words from non-invasive brain recordings. arXiv preprint
       arXiv:2412.17829.
    .. [bahdanau2015] Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural
       machine translation by jointly learning to align and translate. ICLR.
    """

    _time_axis = "free"
    _channel_axis = "fixed"
    _feature_axis = 1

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
        embed_dim: PositiveInt = 1024,
        use_channel_merger: bool = True,
        n_virtual_channels: PositiveInt = 270,
        fourier_emb_dim: PositiveInt = 2048,
        merger_drop_prob: Fraction = 0.2,
        initial_linear: NonNegativeInt = 512,
        use_subject_layers: bool = True,
        n_subjects: PositiveInt = 1,
        subject_layers_id: bool = False,
        conv_hidden: PositiveInt = 160,
        conv_depth: PositiveInt = 5,
        kernel_size: OddInt = 3,
        growth: PositiveFloat = 1.0,
        dilation_growth: PositiveInt = 2,
        dilation_period: PositiveInt | None = 5,
        skip: bool = True,
        batch_norm: bool = True,
        glu: NonNegativeInt = 2,
        glu_context: NonNegativeInt = 1,
        input_drop_prob: Fraction = 0.1,
        conv_drop_prob: Probability = 0.0,
        time_agg_out: Literal["att", "gap", "linear"] = "att",
        att_hidden_dim: PositiveInt = 256,
        mlp_depth: NonNegativeInt = 4,
        mlp_hidden_dim: PositiveInt = 2048,
        activation: type[nn.Module] = nn.GELU,
        drop_prob: Probability = 0.0,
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

        n_freqs = round((fourier_emb_dim / 2) ** 0.5)
        if 2 * n_freqs * n_freqs != fourier_emb_dim:
            raise ValueError(
                "fourier_emb_dim must equal 2 * n_freqs**2 for an integer n_freqs "
                f"(e.g. 128, 512, 2048), got fourier_emb_dim={fourier_emb_dim}."
            )

        if use_channel_merger and not has_valid_locations(self._chs_info):
            warnings.warn(
                "SimpleB2T: chs_info has no usable electrode locations "
                "('loc' missing, non-finite, or all-zero); disabling "
                "use_channel_merger.",
                UserWarning,
                stacklevel=2,
            )
            use_channel_merger = False

        self.embed_dim = embed_dim
        self.use_channel_merger = use_channel_merger
        self.n_subjects = n_subjects
        self.time_agg_out = time_agg_out

        # Spatial 2D Fourier merger: (B, n_chans, T) -> (B, n_virtual_channels, T).
        self.merger: ChannelMerger | None = None
        if use_channel_merger:
            assert self._chs_info is not None
            pos = torch.as_tensor(
                positions_from_chs_info(self._chs_info),
                dtype=torch.get_default_dtype(),
            )
            self.merger = ChannelMerger(
                out_channels=n_virtual_channels,
                pos_dim=fourier_emb_dim,
                dropout=merger_drop_prob,
            )
            in_channels = n_virtual_channels
        else:
            pos = torch.empty(0, 2, dtype=torch.get_default_dtype())
            in_channels = self.n_chans
        self.register_buffer("channel_positions", pos, persistent=False)

        # Optional 1x1 channel projection before SubjectLayers (reference order).
        self.initial_linear: nn.Conv1d | None = None
        if initial_linear > 0:
            self.initial_linear = nn.Conv1d(in_channels, initial_linear, kernel_size=1)
            in_channels = initial_linear

        # Optional per-subject 1x1 transformation: (B, in_channels, T) -> (B, in_channels, T).
        self.subject_layers: SubjectLayers | None = None
        if use_subject_layers:
            self.subject_layers = SubjectLayers(
                in_channels,
                in_channels,
                n_subjects,
                init_id=subject_layers_id,
            )

        # Channel schedule: [in_channels, round(H * g^0), ..., round(H * g^(D-2)), embed_dim].
        stage_widths = [
            int(round(conv_hidden * (growth**k))) for k in range(conv_depth)
        ]
        if any(width < 1 for width in stage_widths):
            raise ValueError(
                f"conv_hidden={conv_hidden} and growth={growth} across "
                f"conv_depth={conv_depth} produced a zero-width stage: {stage_widths}."
            )
        stage_widths[-1] = embed_dim
        encoder_channels = [in_channels, *stage_widths]

        self.encoder = _ConvSequence(
            encoder_channels,
            kernel_size=kernel_size,
            dilation_growth=dilation_growth,
            dilation_period=dilation_period,
            input_drop_prob=input_drop_prob,
            conv_drop_prob=conv_drop_prob,
            batch_norm=batch_norm,
            skip=skip,
            glu=glu,
            glu_context=glu_context,
            activation=activation,
        )

        # Temporal aggregation over (B, embed_dim, T) -> (B, embed_dim).
        if time_agg_out == "att":
            self.time_agg: nn.Module = nn.Sequential(
                nn.Linear(embed_dim, att_hidden_dim),
                nn.Tanh(),
                nn.Linear(att_hidden_dim, 1),
            )
        elif time_agg_out == "gap":
            self.time_agg = nn.AdaptiveAvgPool1d(1)
        else:
            self._time_axis = "fixed"
            self.time_agg = nn.Linear(self.n_times, 1)

        self._min_n_times = 1

        # Pre-norm residual MLP projector + final LayerNorm (ClinicalCNN.head).
        self.projector = nn.Sequential(
            *(
                Residual(
                    nn.Sequential(
                        nn.LayerNorm(embed_dim),
                        nn.Linear(embed_dim, mlp_hidden_dim),
                        activation(),
                        nn.Dropout(drop_prob),
                        nn.Linear(mlp_hidden_dim, embed_dim),
                    )
                )
                for _ in range(mlp_depth)
            ),
            nn.LayerNorm(embed_dim),
        )

        # Downstream linear output head: (B, embed_dim) -> (B, n_outputs).
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self,
        x: torch.Tensor,
        subject_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode a batch of isolated M/EEG windows.

        Parameters
        ----------
        x : torch.Tensor
            Input M/EEG batch of shape ``(batch, n_chans, n_times)``.
        subject_index : torch.Tensor, optional
            0-based integer subject indices of shape ``(batch,)`` in
            ``[0, n_subjects)``. Defaults to subject ``0`` when
            ``n_subjects == 1``; required when ``n_subjects > 1`` and
            ``use_subject_layers=True``.

        Returns
        -------
        torch.Tensor
            Output predictions of shape ``(batch, n_outputs)``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"Expected 3D input (batch, n_chans, n_times), got shape {x.shape}."
            )

        if self.merger is not None:
            # Broadcast 2D sensor positions across the batch: (batch, n_chans, 2).
            positions = self.channel_positions.unsqueeze(0).expand(x.shape[0], -1, -1)
            # Remap physical sensors onto virtual channels: (batch, n_virtual_channels, n_times).
            x = self.merger(x, positions)

        if self.initial_linear is not None:
            # 1x1 channel projection: (batch, initial_linear, n_times).
            x = self.initial_linear(x)

        if self.subject_layers is None:
            if subject_index is not None:
                raise ValueError("subject_index requires use_subject_layers=True.")
        else:
            if subject_index is None:
                if self.n_subjects > 1:
                    raise ValueError(
                        f"subject_index is required when n_subjects={self.n_subjects} > 1."
                    )
                # Default single-subject index 0: (batch,).
                subjects = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            else:
                if subject_index.ndim != 1 or subject_index.shape[0] != x.shape[0]:
                    raise ValueError(
                        f"Expected 1D subject_index of length {x.shape[0]}, "
                        f"got shape {subject_index.shape}."
                    )
                subjects = subject_index
            # Per-subject linear channel mixing: (batch, width, n_times).
            x = self.subject_layers(x, subjects)

        # Dilated residual Conv1d + GLU encoder preserving time length: (batch, embed_dim, n_times).
        x = self.encoder(x)

        if self.time_agg_out == "att":
            # Transpose time and feature axes for additive scoring: (batch, n_times, embed_dim).
            keys = x.transpose(1, 2)
            # Softmax temporal attention weights across n_times: (batch, 1, n_times).
            weights = torch.softmax(self.time_agg(keys).transpose(1, 2), dim=-1)
            # Attention-weighted sum across time: (batch, embed_dim).
            pooled = torch.bmm(weights, keys).squeeze(1)
        else:
            # Global average or fixed linear temporal pooling: (batch, embed_dim).
            pooled = self.time_agg(x).squeeze(-1)

        # L2-normalize pooled CNN representation onto the unit sphere: (batch, embed_dim).
        cnn_emb = torch.nn.functional.normalize(pooled, dim=-1)
        # Pre-norm residual MLP + LayerNorm + L2 normalization: (batch, embed_dim).
        word_emb = torch.nn.functional.normalize(self.projector(cnn_emb), dim=-1)
        # Downstream linear output head: (batch, n_outputs).
        return self.final_layer(word_emb)


class _ConvSequence(nn.Module):
    """Same-padded dilated residual Conv1d sequence with periodic GLU gating.

    Steps per stage ``k`` in ``0 .. conv_depth - 1``:
    1. Optional input dropout before stage ``0``.
    2. Same-padded ``Conv1d`` with dilation ``dilation_growth ** (k mod dilation_period)``.
    3. On non-final stages: optional ``BatchNorm1d``, ``activation()``, and dropout.
    4. Residual sum ``x + residual`` when ``skip=True`` and channel widths match.
    5. Contextual ``Conv1d(ch, 2 * ch) -> GLU(dim=1)`` every ``glu`` stages.

    Input shape: ``(batch, channels[0], n_times)``.
    Output shape: ``(batch, channels[-1], n_times)``.
    """

    def __init__(
        self,
        channels: Sequence[int],
        *,
        kernel_size: int,
        dilation_growth: int,
        dilation_period: int | None,
        input_drop_prob: float,
        conv_drop_prob: float,
        batch_norm: bool,
        skip: bool,
        glu: int,
        glu_context: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.skip = skip
        self.sequence = nn.ModuleList()
        self.glus = nn.ModuleList()

        dilation = 1
        n_stages = len(channels) - 1
        for k, (ch_in, ch_out) in enumerate(zip(channels[:-1], channels[1:])):
            is_last = k == n_stages - 1
            layers: list[nn.Module] = []

            if k == 0 and input_drop_prob > 0.0:
                layers.append(nn.Dropout(input_drop_prob))

            if dilation_period is not None and (k % dilation_period) == 0:
                dilation = 1

            pad = (kernel_size // 2) * dilation
            layers.append(
                nn.Conv1d(
                    ch_in,
                    ch_out,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=pad,
                    dilation=dilation,
                )
            )
            dilation *= dilation_growth

            if not is_last:
                if batch_norm:
                    layers.append(nn.BatchNorm1d(num_features=ch_out))
                layers.append(activation())
                if conv_drop_prob > 0.0:
                    layers.append(nn.Dropout(conv_drop_prob))

            self.sequence.append(nn.Sequential(*layers))

            # Identity rather than None so TorchScript can iterate self.glus.
            if glu > 0 and (k + 1) % glu == 0:
                self.glus.append(
                    nn.Sequential(
                        nn.Conv1d(
                            ch_out,
                            2 * ch_out,
                            kernel_size=1 + 2 * glu_context,
                            padding=glu_context,
                        ),
                        nn.GLU(dim=1),
                    )
                )
            else:
                self.glus.append(nn.Identity())

    def forward(self, x: Tensor) -> Tensor:
        """Run the dilated Conv1d + GLU stack on ``(batch, ch_in, n_times)``."""
        for stage, glu in zip(self.sequence, self.glus):
            residual = x  # (batch, stage_in, n_times)
            # Dilated Conv1d (+ BatchNorm + activation on non-final stages): (batch, stage_out, n_times).
            x = stage(x)
            if self.skip and x.shape[1] == residual.shape[1]:
                # Residual sum when channel widths match: (batch, stage_out, n_times).
                x = x + residual
            # Contextual GLU gate on scheduled stages (Identity otherwise): (batch, stage_out, n_times).
            x = glu(x)
        return x
