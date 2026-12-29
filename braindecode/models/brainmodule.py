# NeuralTrain reference: facebookresearch/neuroai (MIT), Meta Platforms, Inc. and affiliates.
# Authors: Meta Platforms, Inc. and affiliates (original)
#          Bruno Aristimunha <b.aristimunha@gmail.com> (Braindecode adaptation)
#          Hubert Banville <hubertjb@meta.com> (Braindecode adaptation and Review)
#
# License: Attribution-NonCommercial 4.0 International

"""BrainModule: Dilated Convolutional Encoder for EEG decoding."""

from __future__ import annotations

import math
import typing as tp
import warnings

import numpy as np
import torch
import torchaudio as ta
from torch import nn
from torch.nn import functional as F

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import has_valid_locations, positions_from_chs_info
from braindecode.modules import ChannelMerger
from braindecode.modules.layers import FourierEmb, SubjectLayers
from braindecode.util import channel_type_of

__all__ = ["BrainModule"]


class BrainModule(EEGModuleMixin, nn.Module, license="cc-by-nc-4.0"):
    r"""BrainModule from [brainmagick]_, also known as SimpleConv.

    A dilated convolutional encoder for EEG decoding, using residual
    connections and optional GLU gating for improved expressivity.

    :bdg-success:`Convolution`

    .. figure:: ../_static/model/simpleconv.png
        :align: center
        :alt: BrainModule Architecture
        :width: 500px

        Figure adapted Extended Data Fig. 4 from [brainmagick]_ to highlight only the model part.
        Architecture of the brain module. Architecture used to process the brain recordings.
        For each layer, the authors note first the number of output channels, while the number of time steps
        is constant throughout the layers. The model is composed of a spatial attention layer,
        then a 1x1 convolution without activation. A 'Subject Layer' is selected based on the subject index s,
        which consists in a 1x1 convolution learnt only for that subject with no activation. Then,
        the authors apply five convolutional blocks made of three convolutions. The first
        two use residual skip connection and increasing dilation, followed by a BatchNorm layer and a
        GELU activation. The third convolution is not residual, and uses a GLU activation
        (which halves the number of channels) and no normalization.
        Finally, the authors apply two 1x1 convolutions with a GELU in between.

    The BrainModule (also referred to as SimpleConv) is a deep dilated
    convolutional encoder specifically designed to decode perceived speech from
    non-invasive brain recordings like EEG and MEG. It is engineered to address
    the high noise levels and inter-individual variability inherent in
    non-invasive neuroimaging by using a single architecture trained across
    large cohorts while accommodating participant-specific differences.

    .. rubric:: Architecture Overview

    The BrainModule integrates three primary mechanisms to align brain activity
    with deep speech representations:

    1. **Spatial-temporal feature extraction.** Temporal processing is performed
       through dilated convolutions. An *optional* spatial attention layer
       (:class:`~braindecode.modules.ChannelMerger`, enabled via
       ``use_merger=True``) can remap sensor data based on physical electrode
       locations before the temporal stack; it is **off by default** so the
       default behavior is a plain channel projection.
    2. **Subject-specific adaptation.** To leverage inter-subject variability,
       the architecture includes a "Subject Layer" or participant-specific
       1x1 convolution that allows the model to share core weights across a
       cohort while learning individual-specific neural patterns.
    3. **Dilated residual blocks with gating.** The core encoder employs a
       stack of convolutional blocks featuring skip connections and increasing
       dilation to expand the receptive field without losing temporal
       resolution, supplemented by optional Gated Linear Units (GLU) for
       increased expressivity.

    .. rubric:: Macro Components

    ``BrainModule.input_projection`` (Initial Processing)
        **Operations.** Raw M/EEG input
        :math:`\mathbf{X} \in \mathbb{R}^{C \times T}` is optionally first
        processed through a spatial attention layer
        (:class:`~braindecode.modules.ChannelMerger`, only when
        ``use_merger=True``) that projects sensor locations onto a 2D plane
        using Fourier-parameterized functions, remapping the ``n_chans`` sensors
        to ``n_virtual_channels`` montage-agnostic virtual channels. This is
        followed by a subject-specific 1x1 convolution
        :math:`\mathbf{M}_s \in \mathbb{R}^{D_1 \times D_1}` if subject
        features are enabled. The resulting features are projected by a plain
        ``nn.Conv1d`` to the ``hidden_dim`` (default 320) to ensure
        compatibility with subsequent residual connections.

        **Role.** Converts high-dimensional, subject-dependent sensor data into
        a standardized latent space while preserving spatial and temporal
        relationships.

    ``BrainModule.encoder`` (Convolutional Sequence)
        **Operations.** Implemented via
        :class:`~braindecode.models.brainmodule._ConvSequence`, this component
        consists of a stack of ``k`` convolutional blocks. Each block typically
        contains: (a) **Residual dilated convolutions.** Two layers with kernel
        size 3, residual skip connections, and dilation factors that grow
        exponentially (e.g., powers of two with periodic resets) to capture
        multi-scale temporal context. (b) **GLU gating.** Every ``N`` layers
        (defined by ``glu``), a Gated Linear Unit is applied, which halves the
        channel dimension and introduces non-linear gating to filter
        intermediate representations.

        **Role.** Extracts deep hierarchical temporal features from the brain
        signal, significantly expanding the model's receptive field to align
        with the contextual windows of speech modules like wav2vec 2.0.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Increasing dilation factors across layers allow the model to
      integrate information over large time windows without the computational
      cost of standard large kernels, while a 150 ms input shift facilitates
      alignment between stimulus and brain response.
    - **Spatial:** When ``use_merger=True``, the optional spatial attention
      layer learns a softmax weighting over input sensors based on their
      electrode ``(x, y)`` coordinates, allowing the model to focus on regions
      typically activated during auditory stimulation (e.g., the temporal
      cortex). It auto-disables (with a warning) if ``chs_info`` lacks usable
      locations.
    - **Spectral:** Through the optional ``n_fft`` parameter, the model can
      apply an STFT transformation, converting time-domain signals into a
      spectrogram representation before encoding.

    .. rubric:: Additional Mechanisms

    - **Clamping and scaling:** The model relies on clamping input values
      (e.g., at 20 standard deviations) to prevent outliers and large
      electromagnetic artifacts from destabilizing the BatchNorm estimates and
      optimization process.
    - **Scaled subject embeddings:** When ``subject_dim`` is used, the
      :class:`~braindecode.models.brainmodule._ScaledEmbedding` layer scales up
      the learning rate for subject-specific features to prevent slow
      convergence in multi-participant training.


    - **_ConvSequence and residual logic:** This class handles the actual
      stacking of layers. It is designed to be flexible with the ``growth``
      parameter; if the channel size changes between layers (``growth != 1.0``),
      it automatically applies a 1x1 ``skip_projection`` convolution to the
      residual path so dimensions match for addition.
    - **_ChannelDropout:** Unlike standard dropout which zeroes individual
      neurons, this zeroes entire channels. It includes a rescale feature that
      multiplies the remaining channels by a factor
      ``total_channels / active_channels`` to maintain the expected value of the
      signal during training.
    - **_ScaledEmbedding:** This is a clever optimization for multi-subject
      learning. By dividing the initial weights by a scale and then multiplying
      the output by the same scale, it effectively increases the gradient
      magnitude for the embedding weights, allowing subject-specific features to
      learn faster than the shared backbone.


    Parameters
    ----------
    hidden_dim : int, default=320
        Hidden dimension for convolutional layers. Input is projected to this
        dimension before the convolutional blocks.
    depth : int, default=10
        Number of convolutional blocks. Each block contains a dilated convolution
        with batch normalization and activation, followed by a residual connection.
    kernel_size : int, default=3
        Convolutional kernel size. Must be odd for proper padding with dilation.
    growth : float, default=1.0
        Channel size multiplier: hidden_dim * (growth ** layer_index).
        Values > 1.0 grow channels deeper; < 1.0 shrink them.
        Note: growth != 1.0 disables residual connections between layers
        with different channel sizes.
    dilation_growth : float, default=2
        Dilation multiplier per layer (e.g., 2 means dilation doubles each layer).
        Improves receptive field exponentially. Requires odd kernel_size.
    dilation_period : int, default=5
        Reset dilation to 1 every N layers. Prevents dilation from growing
        too large and maintains local connectivity.
    merger_spatial_dims : int
        Use 2-D xy positions (default) or a 2000-feature 3-D xyz Fourier grid.
    time_agg_out : str
        Temporal pooling, "mean" or "linear". Linear learns one shared weight
        per encoder time step and requires the same encoded length on later calls.
    use_merger : bool, default=False
        If True, prepend a spatial Fourier
        :class:`~braindecode.modules.ChannelMerger` remapping the ``n_chans``
        sensors onto ``n_virtual_channels`` montage-agnostic virtual channels via
        softmax attention over a Fourier embedding of the electrode ``(x, y)``
        positions (from ``chs_info``). Default False preserves the plain
        channel-projection behavior. If ``chs_info`` has no usable locations
        (``loc`` missing or all-zero), ``use_merger`` auto-disables with a
        ``UserWarning`` (``get_config()`` still reports the *requested* value).
        Footgun: the merger weights exist only when active, so a saved
        ``state_dict`` reloads only into a model built with the same ``chs_info``;
        :meth:`get_config`/:meth:`from_config` (and Hugging Face) serialize
        ``chs_info`` and round-trip, but a manual ``state_dict`` copy dropping
        ``chs_info`` silently disables the merger and fails a strict load.
    n_virtual_channels : int, default=270
        Virtual output channels from the spatial merger. Only used when
        ``use_merger=True``; becomes the effective channel count for all
        downstream layers (subject layers, STFT, projection).
    merger_drop_prob : float, default=0.2
        Spatial-attention dropout *radius* of the merger (non-parametric,
        training only) -- NOT a Bernoulli probability. Each training step draws a
        random center in normalized ``[0, 1]^2`` position space and bans every
        channel within this radius. Must be in ``[0, 1)``; values ``>= 1`` ban
        all channels and zero the merger output. Only used when
        ``use_merger=True``.
    conv_drop_prob : float, default=0.0
        Dropout probability for convolutional layers.
    dropout_input : float, default=0.0
        Dropout probability applied to model input only.
    batch_norm : bool, default=True
        If True, apply batch normalization after each convolution.
    activation : type[nn.Module], default=nn.GELU
        Activation function class to use (e.g., nn.GELU, nn.ReLU, nn.ELU).
    n_subjects : int, default=200
        Number of unique subjects (for subject-specific pathways).
        Only used if subject_dim > 0.
    subject_dim : int, default=0
        Dimension of subject embeddings. If 0, no subject-specific features.
        If > 0, adds subject embeddings to the input before encoding.
    subject_layers : bool, default=False
        If True, apply subject-specific linear transformations to input channels.
        Each subject has its own weight matrix. Requires subject_dim > 0.
    subject_layers_dim : str, default="input"
        Where to apply subject layers: "input" or "hidden".
    subject_layers_id : bool, default=False
        If True, initialize subject layers as identity matrices.
    embedding_scale : float, default=1.0
        Scaling factor for subject embeddings learning rate.
    n_fft : int, optional
        FFT size for STFT processing. If None, no STFT is applied.
        If specified, applies spectrogram transform before encoding.
    fft_complex : bool, default=True
        If True, keep complex spectrogram. If False, use power spectrogram.
        Only used when n_fft is not None.
    channel_dropout_prob : float, default=0.0
        Probability of dropping each channel during training (at least 0.0, below 1.0).
        If 0.0, no channel dropout is applied.
    channel_dropout_type : str, optional
        If specified with chs_info, only drop channels of this type
        (e.g., 'eeg', 'ref', 'eog'). If None with dropout_prob > 0, drops any channel.
        Not supported together with ``use_merger=True`` (the merger remaps the raw
        sensors to virtual channels, so the ``chs_info`` channel types no longer
        match the tensor) -- raises ``ValueError`` if both are set.
    glu : int, default=2
        If > 0, applies Gated Linear Units (GLU) every N convolutional layers.
        GLUs gate intermediate representations for more expressivity.
        If 0, no GLU is applied.
    glu_context : int, default=1
        Context window size for GLU gates. If > 0, uses contextual information
        from neighboring time steps for gating. Requires glu > 0.

    References
    ----------
    .. [brainmagick] Défossez, A., Caucheteux, C., Rapin, J., Kabeli, O., & King, J. R.
       (2023). Decoding speech perception from non-invasive brain recordings. Nature
       Machine Intelligence, 5(10), 1097-1107.

    Notes
    -----
    - Input shape: (batch, n_chans, n_times)
    - Output shape: (batch, n_outputs)
    - The model uses dilated convolutions with stride=1 to maintain temporal
      resolution while achieving large receptive fields.
    - Residual connections are applied at every layer where input and output
      channels match.
    - Subject-specific features (subject_dim > 0, subject_layers) require passing
      subject indices in the forward pass as an optional parameter or via batch.
    - STFT processing (n_fft > 0) automatically transforms input to spectrogram domain.

    .. note::
        **Differences from the upstream brainmagick / neuraltrain SimpleConv**
        (all verified): default ``kernel_size`` is ``3`` (vs ``9``) and
        ``dilation_growth`` is ``2`` (vs ``2.5``), with non-integer values
        supported via the per-layer dilation int-cast; ``dilation_period=5``
        adds a periodic dilation reset the upstream DANCE config omits;
        ``batch_norm``, ``glu``, and the residual skip connections default **on**
        (upstream DANCE leaves them off); the head is ``AdaptiveAvgPool1d ->
        Linear`` yielding one ``(batch, n_outputs)`` prediction (upstream emits a
        per-timestep sequence); optional
        :class:`~braindecode.modules.layers.SubjectLayers`, STFT, and
        channel-dropout extras are added; and the spatial
        :class:`~braindecode.modules.ChannelMerger` (opt-in via
        ``use_merger=True``) is shared with DANCE.

    .. versionadded:: 1.2

    """

    _time_axis = "free"
    _channel_axis = "fixed"  # fixed: input_projection.weight
    _feature_axis = 1

    def __init__(
        self,
        # braindecode EEGModuleMixin parameters
        n_chans: int | None = None,
        n_outputs: int | None = None,
        n_times: int | None = None,
        sfreq: float | None = None,
        chs_info: list[dict] | None = None,
        input_window_seconds: float | None = None,
        ########
        # Model related parameters
        # Architecture
        hidden_dim: int = 320,
        depth: int = 10,
        kernel_size: int = 3,
        growth: float = 1.0,
        dilation_growth: float = 2,
        dilation_period: int = 5,
        # Spatial channel merger (optional)
        use_merger: bool = False,
        n_virtual_channels: int = 270,
        merger_drop_prob: float = 0.2,
        # Regularization
        conv_drop_prob: float = 0.0,
        dropout_input: float = 0.0,
        batch_norm: bool = True,
        activation: type[nn.Module] = nn.GELU,
        # Subject-specific features (optional)
        n_subjects: int = 200,
        subject_dim: int = 0,
        subject_layers: bool = False,
        subject_layers_dim: str = "input",
        subject_layers_id: bool = False,
        embedding_scale: float = 1.0,
        # STFT/Spectrogram (optional)
        n_fft: int | None = None,
        fft_complex: bool = True,
        # Channel dropout (optional)
        channel_dropout_prob: float = 0.0,
        channel_dropout_type: str | None = None,
        # GLU gates (optional)
        glu: int = 2,
        glu_context: int = 1,
        merger_spatial_dims: int = 2,
        time_agg_out: str = "mean",
    ) -> None:
        # Initialize EEGModuleMixin
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq

        # Store parameters for later use
        self.subject_dim = subject_dim
        self.n_subjects = n_subjects
        self.n_fft = n_fft
        self.fft_complex = fft_complex
        self.hidden_dim = hidden_dim

        # Spatial channel merger (optional): remaps n_chans -> n_virtual_channels
        # before everything else. Read the raw ``self._chs_info`` (None when
        # unset); the ``chs_info`` property would raise instead of auto-disabling
        # for ``use_merger=True`` callers who passed only ``n_chans``.
        if merger_spatial_dims not in (2, 3):
            raise ValueError("merger_spatial_dims must be 2 or 3.")
        if time_agg_out not in ("mean", "linear"):
            raise ValueError("time_agg_out must be mean or linear.")
        if use_merger and not has_valid_locations(self._chs_info):
            warnings.warn(
                "BrainModule: chs_info has no usable electrode locations "
                "('loc' missing, non-finite, or all-zero); disabling use_merger.",
                UserWarning,
            )
            use_merger = False
        self.use_merger = use_merger
        self.merger = None
        if use_merger:
            if n_virtual_channels <= 0:
                raise ValueError(
                    f"n_virtual_channels must be >= 1, got {n_virtual_channels}."
                )
            # merger_drop_prob is a spatial-attention *radius* in normalized
            # [0, 1) position space (NOT a Bernoulli probability): >= 1 bans every
            # channel and zeros the merger output.
            if not 0.0 <= merger_drop_prob < 1.0:
                raise ValueError(
                    "merger_drop_prob is a spatial dropout radius in [0, 1), got "
                    f"{merger_drop_prob}; values >= 1 ban all channels and zero "
                    "the merger output."
                )
            if merger_spatial_dims == 3:
                self.merger = _ChannelMerger3D(
                    n_virtual_channels, 2000, merger_drop_prob
                )
                xyz = np.asarray([ch["loc"][:3] for ch in self._chs_info])
                span = np.ptp(xyz, axis=0)
                pos = (xyz - xyz.min(axis=0)) / np.where(span > 0, span, 1)
            else:
                self.merger = ChannelMerger(
                    n_virtual_channels, dropout=merger_drop_prob
                )
                pos = positions_from_chs_info(self._chs_info)
            self.register_buffer(
                "channel_positions",
                torch.as_tensor(pos, dtype=torch.float32),
                persistent=False,
            )

        # Running channel count seen by the rest of the network. The merger runs
        # first in forward(), so every later stage uses the merged virtual
        # channels rather than the raw n_chans.
        channels = n_virtual_channels if self.use_merger else self.n_chans

        # use_merger + STFT applies the STFT to the virtual channels, so
        # input_projection and the STFT intermediate become large; warn (valid,
        # just memory-heavy) rather than forbid.
        if self.use_merger and n_fft is not None:
            warnings.warn(
                "Combining use_merger with n_fft (STFT) applies the STFT to "
                f"{n_virtual_channels} virtual channels, producing a very large "
                "input_projection and STFT intermediate tensor (memory-heavy).",
                UserWarning,
            )

        # Validate inputs
        _validate_brainmodule_params(
            subject_layers=subject_layers,
            subject_dim=subject_dim,
            depth=depth,
            kernel_size=kernel_size,
            growth=growth,
            dilation_growth=dilation_growth,
            channel_dropout_prob=channel_dropout_prob,
            channel_dropout_type=channel_dropout_type,
            glu=glu,
            glu_context=glu_context,
        )

        # Initialize channel dropout (optional)
        self.channel_dropout = None
        if channel_dropout_prob > 0:
            if self.use_merger and channel_dropout_type is not None:
                # The merger remaps n_chans -> virtual channels, so raw chs_info
                # indices/types no longer match the tensor; type-selective dropout
                # cannot be honored on virtual channels.
                raise ValueError(
                    "channel_dropout_type is not supported together with "
                    "use_merger=True (the spatial merger remaps channels to "
                    "montage-agnostic virtual channels)."
                )
            # Dropout runs before the merger, on the raw sensors. With use_merger
            # ch_info=None drops any sensor (type selection is rejected above).
            self.channel_dropout = _ChannelDropout(
                dropout_prob=channel_dropout_prob,
                ch_info=None if self.use_merger else self._chs_info,
                channel_type=channel_dropout_type,
            )

        # Channel accounting MUST follow the forward() order so every combination
        # is sized correctly: merger -> subject_layers -> STFT -> subject_embedding
        # -> input_projection. A different order mis-shapes input_projection /
        # SubjectLayers for combined configs (e.g. subject_layers + STFT).

        # Subject-specific modules (optional). subject_layers (a per-subject 1x1
        # map channels -> dim) runs before the STFT, as in brainmagick, so its
        # weights are (n_subjects, n_chans, dim). subject_embedding concatenates
        # ``subject_dim`` channels after the STFT.
        self.subject_embedding = None
        self.subject_layers_module = None
        if subject_layers:
            meg_dim = channels
            dim = hidden_dim if subject_layers_dim == "hidden" else meg_dim
            self.subject_layers_module = SubjectLayers(
                meg_dim, dim, n_subjects, subject_layers_id
            )
            channels = dim

        # STFT (optional) expands the channel axis: complex -> 2*freq_bins,
        # magnitude -> freq_bins.
        self.stft = None
        if n_fft is not None:
            self.stft = ta.transforms.Spectrogram(
                n_fft=n_fft,
                hop_length=n_fft // 2,
                normalized=True,
                power=None if fft_complex else 1,
                return_complex=True,
            )
            freq_bins = n_fft // 2 + 1
            channels *= 2 * freq_bins if fft_complex else freq_bins

        if subject_dim > 0:
            self.subject_embedding = _ScaledEmbedding(
                n_subjects, subject_dim, embedding_scale
            )
            channels += subject_dim

        # Initial projection layer: project input channels to hidden_dim
        # This is crucial for residual connections to work properly
        self.input_projection = nn.Conv1d(channels, hidden_dim, 1)

        # Build channel dimensions for encoder (all same size for residuals)
        # With growth=1.0, all layers have hidden_dim channels (residuals work)
        # With growth!=1.0, channels vary (residuals only where dims match)
        encoder_dims = [hidden_dim] + [
            int(round(hidden_dim * growth**k)) for k in range(depth)
        ]

        # Build encoder (stride=1, no downsampling)
        self.encoder = _ConvSequence(
            channels=encoder_dims,
            kernel_size=kernel_size,
            dilation_growth=dilation_growth,
            dilation_period=dilation_period,
            dropout=conv_drop_prob,
            dropout_input=dropout_input,
            batch_norm=batch_norm,
            glu=glu,
            glu_context=glu_context,
            activation=activation,
        )

        # Final layer: temporal aggregation + output projection
        # Use the last encoder dimension (may differ from hidden_dim if growth != 1)
        if time_agg_out == "linear":
            self._time_axis = "fixed"
        final_hidden_dim = encoder_dims[-1]
        self.final_layer = nn.Sequential(
            nn.LazyLinear(1) if time_agg_out == "linear" else nn.AdaptiveAvgPool1d(1),
            nn.Flatten(start_dim=1),
            nn.Linear(final_hidden_dim, self.n_outputs),
        )
        self._min_n_times = 1

    def reset_head(self, n_outputs: int) -> None:
        """Resize the output projection while retaining learned temporal pooling."""
        if isinstance(self.final_layer, nn.Sequential) and isinstance(
            self.final_layer[0], nn.Linear
        ):
            self._set_n_outputs(n_outputs)
            self.final_layer[-1] = nn.Linear(
                self.final_layer[-1].in_features, n_outputs
            )
        else:
            super().reset_head(n_outputs)

    def forward(
        self, x: torch.Tensor, subject_index: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG data of shape (batch, n_chans, n_times).
        subject_index : torch.Tensor, optional
            Subject indices of shape (batch,). Required if subject_dim > 0.

        Returns
        -------
        torch.Tensor
            Output logits/predictions of shape (batch, n_outputs).
        """
        # Validate input shape
        if x.dim() != 3:
            raise ValueError(
                f"Expected 3D input (batch, channels, time), got shape {x.shape}"
            )

        # Drop sensors first (as in brainmagick), while the channel axis still
        # holds sensors: after the merger or the STFT it holds other rows.
        if self.channel_dropout is not None:
            x = self.channel_dropout(x)

        # Apply the spatial channel merger first (if enabled): remaps the channel
        # axis n_chans -> n_virtual_channels before every other transform.
        if self.merger is not None:
            pos = self.channel_positions[None].expand(x.shape[0], -1, -1)
            x = self.merger(x, pos)  # (B, n_virtual_channels, T)

        # Apply subject layers if enabled
        if self.subject_layers_module is not None:
            if subject_index is None:
                raise ValueError(
                    "subject_index is required when subject_layers is enabled"
                )
            x = self.subject_layers_module(x, subject_index)

        # Apply STFT if enabled
        if self.stft is not None:
            # Pad for STFT window
            assert self.n_fft is not None, "n_fft must be set if stft is not None"
            pad_size = self.n_fft // 4
            x = F.pad(
                _pad_multiple(x, self.n_fft // 2), (pad_size, pad_size), mode="reflect"
            )

            # Apply STFT
            spec = self.stft(x)  # (batch, channels, freq, time)
            B, C, Fr, T = spec.shape

            if self.fft_complex:
                # Convert complex to real/imag channels
                spec = torch.view_as_real(spec).permute(0, 1, 2, 4, 3)
                x = spec.reshape(B, C * 2 * Fr, T)
            else:
                x = spec.reshape(B, C * Fr, T)

        # Apply subject embedding if enabled
        if self.subject_embedding is not None:
            if subject_index is None:
                raise ValueError("subject_index is required when subject_dim > 0")
            emb = self.subject_embedding(subject_index)  # (batch, subject_dim)
            emb = emb[:, :, None].expand(
                -1, -1, x.shape[-1]
            )  # (batch, subject_dim, time)
            x = torch.cat([x, emb], dim=1)  # Concatenate along channel dimension

        # Project input to hidden dimension
        x = self.input_projection(x)

        # Encode with residual dilated convolutions
        x = self.encoder(x)

        # Apply final layer (pool + linear)
        x = self.final_layer(x)

        return x


class _FourierEmb3D(FourierEmb):
    _spatial_dims = 3


class _ChannelMerger3D(ChannelMerger):
    _embedding_cls = _FourierEmb3D


class _ConvSequence(nn.Module):
    """Sequence of residual dilated convolutional layers with GLU activation.

    This is a simplified encoder-only architecture that maintains temporal
    resolution (stride=1) and applies residual connections at every layer
    where input and output channels match.

    Parameters
    ----------
    channels : Sequence[int]
        Channel dimensions for each layer. E.g., [320, 320, 320, 320] for
        a 3-layer network with 320 hidden dims.
    kernel_size : int, default=3
        Convolutional kernel size. Must be odd for proper padding with dilation.
    dilation_growth : float, default=2
        Dilation multiplier per layer. Improves receptive field exponentially.
    dilation_period : int, default=5
        Reset dilation to 1 every N layers.
    dropout : float, default=0.0
        Dropout probability after activation.
    dropout_input : float, default=0.0
        Dropout probability applied to input only.
    batch_norm : bool, default=True
        Whether to apply batch normalization.
    glu : int, default=2
        Apply GLU gating every N layers. If 0, no GLU.
    glu_context : int, default=1
        Context window for GLU convolution.
    activation : type, default=nn.GELU
        Activation function class.
    """

    def __init__(
        self,
        channels: tp.Sequence[int],
        kernel_size: int = 3,
        dilation_growth: float = 2,
        dilation_period: int = 5,
        dropout: float = 0.0,
        dropout_input: float = 0.0,
        batch_norm: bool = True,
        glu: int = 2,
        glu_context: int = 1,
        activation: tp.Any = None,
    ) -> None:
        super().__init__()

        if dilation_growth > 1:
            assert kernel_size % 2 != 0, (
                "Supports only odd kernel with dilation for now"
            )

        if activation is None:
            activation = nn.GELU

        self.sequence = nn.ModuleList()
        self.glus = nn.ModuleList()
        self.skip_projections = nn.ModuleList()  # For when chin != chout

        dilation = 1.0  # float accumulator (dilation_growth may be non-integer)
        channels = tuple(channels)

        for k, (chin, chout) in enumerate(zip(channels[:-1], channels[1:])):
            layers: tp.List[nn.Module] = []

            # Input dropout (only on first layer)
            if k == 0 and dropout_input > 0:
                layers.append(nn.Dropout(dropout_input))

            # Reset dilation periodically
            if dilation_period and (k % dilation_period) == 0:
                dilation = 1.0

            # Cast to int at use so a float dilation_growth (e.g. 2.5) yields an
            # integer Conv1d dilation/padding while the accumulator stays float
            # (per-block: 1, 2, 6, 15, 39, ... for growth=2.5, reset every
            # dilation_period). dilation_period=None matches upstream SimpleConv.
            int_dilation = int(dilation)

            # Dilated convolution with proper padding to maintain temporal size
            pad = kernel_size // 2 * int_dilation
            layers.extend(
                [
                    nn.Conv1d(
                        chin,
                        chout,
                        kernel_size=kernel_size,
                        stride=1,  # Always stride=1 for residual connections
                        padding=pad,
                        dilation=int_dilation,
                    ),
                ]
            )

            # Batch norm + activation + dropout
            if batch_norm:
                layers.append(nn.BatchNorm1d(num_features=chout))
            layers.append(activation())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            dilation *= dilation_growth

            self.sequence.append(nn.Sequential(*layers))

            # Add skip projection if channels don't match (for growth != 1.0).
            # Identity, not None: TorchScript drops None entries of a ModuleList.
            if chin != chout:
                self.skip_projections.append(nn.Conv1d(chin, chout, 1))
            else:
                self.skip_projections.append(nn.Identity())

            # GLU gating every N layers
            if glu > 0 and (k + 1) % glu == 0:
                self.glus.append(
                    nn.Sequential(
                        nn.Conv1d(
                            chout, 2 * chout, 1 + 2 * glu_context, padding=glu_context
                        ),
                        nn.GLU(dim=1),
                    )
                )
            else:
                self.glus.append(nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for module, glu, skip_proj in zip(
            self.sequence, self.glus, self.skip_projections
        ):
            x = skip_proj(x) + module(x)
            x = glu(x)
        return x


def _pad_multiple(x: torch.Tensor, base: int) -> torch.Tensor:
    """Pad tensor to be a multiple of base."""
    length = x.shape[-1]
    target = math.ceil(length / base) * base
    return F.pad(x, (0, target - length))


class _ScaledEmbedding(nn.Module):
    """Scaled embedding layer for subjects.

    Scales up the learning rate for the embedding to prevent slow convergence.
    Used for subject-specific representations.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, scale: float = 10.0):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data /= scale
        self.scale = scale

    def reset_parameters(self) -> None:
        """Draw the embedding again, divided by ``scale`` as at construction."""
        self.embedding.reset_parameters()
        self.embedding.weight.data /= self.scale

    @property
    def weight(self) -> torch.Tensor:
        """Get scaled embedding weights."""
        return self.embedding.weight * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Subject indices of shape (batch,).

        Returns
        -------
        torch.Tensor
            Scaled embeddings of shape (batch, embedding_dim).
        """
        return self.embedding(x) * self.scale


class _ChannelDropout(nn.Module):
    """Channel dropout with rescaling and optional ch_info support.

    Randomly drops channels during training and rescales output to maintain
    expected value. Optionally supports selective channel dropout based on
    channel type (EEG, reference, EOG, etc.) using ch_info metadata.

    Parameters
    ----------
    dropout_prob : float, default=0.0
        Probability of dropping each channel (0.0 to 1.0).
        If 0.0, no dropout is applied.
    ch_info : list of dict, optional
        Channel information (e.g., from raw.info['chs']).
        Each dict should have 'ch_name' and a channel type: a string
        'ch_type' (or string 'kind'), or MNE's FIFF-int 'kind'.
        If provided, enables selective channel dropout by type.
    channel_type : str, optional
        If specified with ch_info, only drop channels of this type
        (e.g., 'eeg', 'ref', 'eog'). If None, drop from all available channels.
    rescale : bool, default=True
        If True, rescale output to maintain expected value.
        scale_factor = n_channels / (n_channels - n_dropped)

    Examples
    --------
    >>> # Random channel dropout
    >>> dropout = _ChannelDropout(dropout_prob=0.1)
    >>> x = torch.randn(4, 32, 1000)
    >>> x_dropped = dropout(x)

    >>> # Selective EEG dropout using ch_info
    >>> ch_info = [{'ch_name': 'Fp1', 'ch_type': 'eeg'}, ...]
    >>> dropout_eeg = _ChannelDropout(
    ...     dropout_prob=0.1,
    ...     ch_info=ch_info,
    ...     channel_type='eeg'  # Only drop EEG channels
    ... )
    >>> x_dropped = dropout_eeg(x)  # Reference channels never dropped
    """

    def __init__(
        self,
        dropout_prob: float = 0.0,
        ch_info: list[dict] | None = None,
        channel_type: str | None = None,
        rescale: bool = True,
    ):
        super().__init__()

        if not 0.0 <= dropout_prob <= 1.0:
            raise ValueError(f"dropout_prob must be in [0.0, 1.0], got {dropout_prob}")
        if dropout_prob == 1.0 and rescale:
            # Dropping every channel would divide by zero when rescaling.
            raise ValueError(
                "dropout_prob=1.0 with rescale=True drops every channel; "
                "use dropout_prob < 1.0 or rescale=False"
            )
        if channel_type is not None and ch_info is None:
            raise ValueError("channel_type requires ch_info to be provided")

        self.dropout_prob = dropout_prob
        self.rescale = rescale
        self.ch_info = ch_info
        self.channel_type = channel_type

        # Compute droppable channel indices
        self.droppable_indices: list[int] | None = None
        if ch_info is not None:
            if channel_type is not None:
                # Drop only specific type
                self.droppable_indices = [
                    i
                    for i, ch in enumerate(ch_info)
                    if channel_type_of(ch) == channel_type
                ]
            else:
                # Drop any channel
                self.droppable_indices = list(range(len(ch_info)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with channel dropout.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Output of same shape as input, with selected channels randomly zeroed.
        """
        if not self.training or self.dropout_prob == 0:
            return x

        _, channels, _ = x.shape

        # Determine which channels to drop
        if self.droppable_indices is not None:
            # Only drop from specified indices
            n_droppable = len(self.droppable_indices)
            n_to_drop = max(1, int(n_droppable * self.dropout_prob))
            if n_to_drop > 0:
                drop_indices = torch.tensor(
                    self.droppable_indices, device=x.device, dtype=torch.long
                )
                # Randomly select which droppable indices to actually drop
                selected = torch.randperm(n_droppable, device=x.device)[:n_to_drop]
                drop_indices = drop_indices[selected]
            else:
                drop_indices = torch.tensor([], device=x.device, dtype=torch.long)
        else:
            # Drop from any channel
            n_to_drop = max(1, int(channels * self.dropout_prob))
            drop_indices = torch.randperm(channels, device=x.device)[:n_to_drop]

        # Rescaling divides by the surviving channels: never drop them all.
        if self.rescale and len(drop_indices) >= channels:
            drop_indices = drop_indices[: channels - 1]

        # Clone and apply dropout
        if len(drop_indices) > 0:
            x_out = x.clone()
            x_out[:, drop_indices, :] = 0

            # Rescale to maintain expected value
            if self.rescale:
                scale_factor = channels / (channels - len(drop_indices))
                x_out = x_out * scale_factor
        else:
            x_out = x

        return x_out

    def __repr__(self) -> str:
        return (
            f"ChannelDropout(dropout_prob={self.dropout_prob}, "
            f"rescale={self.rescale}, "
            f"channel_type={self.channel_type})"
        )


def _validate_brainmodule_params(
    subject_layers: bool,
    subject_dim: int,
    depth: int,
    kernel_size: int,
    growth: float,
    dilation_growth: float,
    channel_dropout_prob: float,
    channel_dropout_type: str | None,
    glu: int,
    glu_context: int,
) -> None:
    """Validate BrainModule parameters.

    Parameters
    ----------
    subject_layers : bool
        Whether to use subject-specific layer transformations.
    subject_dim : int
        Dimension of subject embeddings.
    depth : int
        Number of convolutional blocks.
    kernel_size : int
        Convolutional kernel size.
    growth : float
        Channel size multiplier per layer.
    dilation_growth : float
        Dilation multiplier per layer.
    channel_dropout_prob : float
        Channel dropout probability.
    channel_dropout_type : str or None
        Channel type to selectively drop.
    glu : int
        GLU gating interval.
    glu_context : int
        GLU context window size.

    Raises
    ------
    ValueError
        If any parameter combination is invalid.
    """
    validations = [
        (
            subject_layers and subject_dim == 0,
            "subject_layers=True requires subject_dim > 0",
        ),
        (depth < 1, "depth must be >= 1"),
        (kernel_size <= 0, "kernel_size must be > 0"),
        (kernel_size % 2 == 0, "kernel_size must be odd for proper padding"),
        (growth <= 0, "growth must be > 0"),
        (dilation_growth < 1, "dilation_growth must be >= 1"),
        (
            not 0.0 <= channel_dropout_prob < 1.0,
            "channel_dropout_prob must be in [0.0, 1.0)",
        ),
        (
            channel_dropout_type is not None and channel_dropout_prob == 0.0,
            "channel_dropout_type requires channel_dropout_prob > 0",
        ),
        (glu < 0, "glu must be >= 0"),
        (glu_context < 0, "glu_context must be >= 0"),
        (glu_context > 0 and glu == 0, "glu_context > 0 requires glu > 0"),
        (glu_context >= kernel_size, "glu_context must be < kernel_size"),
    ]

    for condition, message in validations:
        if condition:
            raise ValueError(message)
