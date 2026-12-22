# Authors: Ilia Semenkov <iliasemenkov@gmail.com>
#
# Copyright (c) 2026, Ilia Semenkov
# License: BSD (3-clause)
#
# Based on https://github.com/ivsemenkov/LISA (BSD-3-Clause).
"""LISA: interpretable spatial-temporal model for EEG and MEG."""

from __future__ import annotations

import math
import operator
import warnings
from collections.abc import Iterable, Mapping
from numbers import Real
from typing import Any

import numpy as np
import torch
from scipy.signal import firwin
from scipy.special import gammaln, lpmv
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.modules import MeanLayer


class LISA(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""LISA (Linear, Interpretable, Slim and Aware) from Semenkov et al. (2026).

    :bdg-success:`Convolution` :bdg-warning:`Interpretability` :bdg-dark-line:`Channel`

    .. versionadded:: 2.2

    LISA :footcite:`semenkov2026lisa` is a compact neural architecture for
    interpretable EEG and MEG decoding, designed to combine the expressive
    power of nonlinear neural networks with the physiological
    interpretability of spatial and temporal filtering.

    Originally developed for contrastive MEG-to-audio retrieval during
    natural speech perception, LISA builds on the architecture introduced
    by Défossez et al. (2023) :footcite:`defossez2023decoding` (see :class:`BrainModule`).
    It replaces two-dimensional Fourier-based spatial attention with
    three-dimensional spherical-harmonic spatial attention, introduces a
    low-dimensional representation with independent temporal filtering
    of each spatial component, and employs a compact dilated convolutional
    decoder.

    The central feature of LISA is its factorized spatial-temporal front
    end, in which each branch is associated with an explicit spatial
    filter and a temporal kernel. This representation enables joint
    analysis of the spatial, temporal, and spectral characteristics of
    the learned neural components.

    Spatial filters can be transformed into activation patterns
    :footcite:`HaufeEtAl2014` using the data covariance, visualized in sensor space,
    and projected into source space using an appropriate inverse model.
    The corresponding temporal kernels can be analyzed through their
    impulse and frequency responses. Together, these analyses provide
    insight into the spatial distributions and oscillatory characteristics
    of the neural activity extracted by the model.

    The Braindecode implementation is based on the
    `original implementation <https://github.com/ivsemenkov/LISA>`_
    and generalizes the architecture beyond its original speech retrieval
    task. Configurable spatial transformations, subject-specific and
    subject-independent processing, temporal filters, and alternative
    output heads support window-level classification and regression,
    sequence prediction, and feature extraction.

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/lisa_arch.png
        :align: center
        :alt: LISA architecture
        :width: 800px

    LISA first decomposes the input EEG or MEG signal into
    interpretable spatial-temporal components, then combines
    these components to solve the downstream decoding task.
    The architecture follows six processing stages, described
    below for an input tensor of shape :math:`(N, M, T)`,
    where :math:`N` is the batch size, :math:`M` is the number
    of sensors, and :math:`T` is the number of time samples.

    1. **3D Spatial Attention (optional).** To exploit the
       approximately spherical arrangement of EEG and MEG
       sensors around the head, LISA parameterizes spatial
       attention weights using real spherical harmonics.
       The weights are computed from the sensor coordinates
       and learnable harmonic coefficients, normalized with
       softmax, and used to combine the input channels into
       :math:`J` virtual channels. This layer requires 3D
       sensor coordinates provided through ``coordinates``
       or ``chs_info``.

       :math:`(N, M, T) \rightarrow (N, J, T)`.

    2. **Unmixing (optional).** A learnable 1x1 convolution
       with optional bias learns the shared part of the spatial
       transformation across subjects, producing
       :math:`U` virtual channels. While the attention weights
       are non-negative due to softmax, the unmixing layer
       can combine attention maps with both positive and
       negative coefficients.

       :math:`(N, J, T) \rightarrow (N, U, T)`.

    3. **Subject Projection (optional).** To account for
       inter-subject variability, LISA learns a separate
       linear spatial transformation for each subject,
       mapping the input to the final set of :math:`K`
       interpretable branches, while the rest of the network
       is shared across subjects. For unseen subjects, the
       model can use the average of the individual projection
       matrices or an additional shared matrix explicitly
       trained on data from multiple subjects.

       :math:`(N, U, T) \rightarrow (N, K, T)`.

    4. **Temporal Filtering.** A depthwise convolution applies
       a separate learnable FIR filter to each of the
       :math:`K` branches, allowing the model to extract
       information from different frequency ranges without
       mixing the spatial components. Each branch can therefore
       be characterized by its effective spatial filter and
       the frequency response of its temporal kernel.
       The kernels can also be initialized as conventional
       FIR filters and optionally frozen.

       :math:`(N, K, T) \rightarrow (N, K, T)`.

    5. **Decoder (optional).** A compact stack of dilated
       convolutional blocks with residual connections and
       gated linear units (GLUs) learns nonlinear interactions
       between the interpretable branches. Dilated convolutions
       allow the decoder to capture both short- and long-range
       temporal dependencies without reducing temporal
       resolution.

       :math:`(N, K, T) \rightarrow (N, D, T)`.

    6. **Output Head.** To support different decoding tasks,
       LISA provides three alternative output heads:

       - **Mean Pooling + Linear (default):** averages each
         feature channel over time before applying a linear
         layer. This discards explicit information about
         temporal positions but significantly reduces the
         number of trainable parameters in the output head
         and supports variable-length input windows.

       - **Flatten + Linear:** flattens the channel and time
         dimensions and applies a linear layer, preserving
         the full spatiotemporal representation and allowing
         the linear layer to learn different weights for
         each feature channel at each time point. This
         requires fixed-length input windows.

       - **Sequence:** applies an activation, a temporal
         convolution, and optional batch normalization.
         Designed for time-resolved decoding tasks, this head
         produces a sequence of prediction vectors rather
         than a single vector per window. The convolution
         stride controls the temporal resolution of the output.

       :math:`(N, D, T) \rightarrow (N, n_{\mathrm{outputs}})`
       for window-level predictions, or
       :math:`(N, D, T) \rightarrow (N, n_{\mathrm{outputs}}, T')`
       for sequence predictions.

    The shapes above assume that all optional stages are enabled.
    Disabled stages leave their input unchanged.
    The number of interpretable branches :math:`K` is configured
    via ``n_branches``. When disabling spatial attention, unmixing,
    or subject projection, ensure that the number of channels
    entering the temporal filtering stage matches ``n_branches``.
    If the decoder is disabled, :math:`D = K`.

    .. rubric:: Macro Components

    ``LISA.spatial_attention`` (3D Spatial Attention)
        **Operations.** The 3D sensor coordinates are converted
        to spherical coordinates, and real spherical harmonics
        of degrees 0 through :math:`L-1` are evaluated at the
        sensor positions, where :math:`L` is
        ``n_spatial_harmonics``.

        For virtual channel :math:`j` and sensor :math:`m`,
        the unnormalized attention weight is computed as

        .. math::

            c_{jm} = \sum_{\ell=0}^{L-1}
            \sum_{q=-\ell}^{\ell}
            \gamma_j^{q,\ell}
            Y_\ell^q(\theta_m, \varphi_m),

        where :math:`\theta_m` and :math:`\varphi_m` are the
        polar and azimuthal angles of sensor :math:`m`,
        :math:`Y_\ell^q` is a real spherical harmonic, and
        :math:`\gamma_j^{q,\ell}` is a learnable coefficient.

        The weights are normalized across sensors using softmax:

        .. math::

            \widetilde{\mathbf{c}}_j =
            \operatorname{softmax}(\mathbf{c}_j).

        The resulting attention matrix
        :math:`\mathbf{C} \in \mathbb{R}^{J \times M}`
        is applied to the input at each time point:

        .. math::

            \mathrm{SA}(\mathbf{x}(t)) =
            \mathbf{C}\mathbf{x}(t).

        **Role.** Incorporates the geometry of the sensor array
        into the parameterization of spatial weights. The attention
        weights are shared across subjects and independent of the
        input signal, preserving the linearity of the spatial
        attention transformation.

    ``LISA.unmixing`` (Unmixing)
        **Operations.** A pointwise convolution applies a learnable
        spatial transformation with optional bias:

        .. math::

            \mathbf{u}_s(t) =
            \mathbf{W}_u \mathbf{C} \mathbf{x}_s(t) + \mathbf{b}_u,

        where :math:`\mathbf{W}_u \in \mathbb{R}^{U \times J}`
        is the weight matrix and
        :math:`\mathbf{b}_u \in \mathbb{R}^{U}`
        is the optional bias. Here :math:`\mathbf{x}_s(t)`
        denotes the input signal of subject :math:`s`.
        The same transformation is applied at every time point.

        **Role.** Learns the shared part of the spatial
        transformation across subjects. Combining the non-negative
        attention maps with unrestricted coefficients allows the
        model to construct spatial filters with both positive
        and negative sensor weights.

    ``LISA.subject_projection`` (Subject Projection)
        **Operations.** A set of :math:`S` learnable matrices
        :math:`\mathbf{W}_s \in \mathbb{R}^{K \times U}`
        defines individual spatial transformations for each
        subject. The corresponding matrix is selected for
        each input sample, with individual subject indices
        :math:`s=0,\ldots,S-1`:

        .. math::

            \mathbf{a}_s(t) = \mathbf{W}_s \mathbf{u}_s(t).

        For unseen subjects, two alternative projections
        are available:

        - The mean of the individual projection matrices:

          .. math::

              \overline{\mathbf{W}} =
              \frac{1}{S}\sum_{s=0}^{S-1}\mathbf{W}_s.

        - An optional shared projection matrix
          :math:`\mathbf{W}_{\mathrm{shared}} \in \mathbb{R}^{K \times U}`,
          with its own trainable weights. This matrix is trained
          only on input samples for which the shared projection
          is explicitly selected during the forward pass.

        **Role.** Accounts for individual differences in
        the spatial distribution of recorded brain activity
        while allowing the remaining network parameters
        to be shared across subjects. The mean and learned
        shared projections enable application to subjects
        without individually trained projection matrices.

    ``LISA.temporal_filter`` (Temporal Filtering)
        **Operations.** With all three spatial layers enabled,
        their combined transformation can be represented as
        a single spatial filtering operation:

        .. math::

            \mathbf{a}_s(t) =
            \mathbf{W}^{(s)}\mathbf{x}_s(t) + \mathbf{b}^{(s)},

        where

        .. math::

            \mathbf{W}^{(s)} =
            \mathbf{W}_s \mathbf{W}_u \mathbf{C}
            \in \mathbb{R}^{K \times M},

        .. math::

            \mathbf{b}^{(s)} =
            \mathbf{W}_s \mathbf{b}_u \in \mathbb{R}^{K}.

        The bias term is omitted when the unmixing bias
        is disabled.

        A bias-free depthwise convolution then applies an
        independent temporal kernel :math:`h_k` to each
        component :math:`a_{s,k}(t)` of the spatially
        transformed signal
        :math:`\mathbf{a}_s(t) \in \mathbb{R}^{K}`:

        .. math::

            r_{s,k}(t) = (a_{s,k} \star h_k)(t),

        where :math:`s` denotes the subject, :math:`k` denotes
        the branch, and :math:`\star` denotes temporal
        cross-correlation, following the PyTorch convolution
        convention. Padding preserves the temporal length
        of the input.

        The temporal kernels can be initialized randomly or as
        low-pass, high-pass, or band-pass FIR filters and can
        optionally be frozen.

        **Role.** Each interpretable branch is defined by a
        pair of filters: one effective spatial filter and one
        temporal filter. This allows the model to jointly learn
        which spatial components of brain activity to extract
        and which spectral characteristics of each component
        are relevant to the decoding task. Multiple branches
        may capture similar spatial patterns but different
        frequency ranges, or vice versa. The spatial and
        temporal properties of each branch can be analyzed
        independently of the subsequent nonlinear decoder.

    ``LISA.decoder`` (Decoder)
        **Operations.** The decoder consists of :math:`B`
        convolutional blocks. The first block maps the
        :math:`K` interpretable branches to :math:`D` feature
        channels, while subsequent blocks maintain the same
        channel width. Each block contains three convolutional
        stages:

        1. Dilated Conv1d → Residual addition (except in the first
           block) → BatchNorm → Activation → Dropout.
        2. Dilated Conv1d → Residual addition → BatchNorm →
           Activation → Dropout.
        3. Dilated Conv1d (D to 2D) → GLU (2D to D) → Dropout.

        The dilation factors of the first two convolutions
        in block :math:`b`, indexed from zero, are

        .. math::

            d_{b,1} = \mathrm{base}^{(2b \bmod \mathrm{period})},

        .. math::

            d_{b,2} = \mathrm{base}^{((2b+1) \bmod \mathrm{period})},

        where :math:`\mathrm{base}` is the dilation base
        (``decoder_dilation_base``) and :math:`\mathrm{period}` is the
        dilation period (``decoder_dilation_period``).
        The third convolution uses a fixed dilation
        (``decoder_glu_dilation``). All convolutions use
        same padding to preserve the temporal length.

        **Role.** Learns nonlinear relationships between the
        interpretable branches and their temporal dynamics.
        Dilated convolutions provide a large temporal receptive
        field without downsampling or increasing the
        convolutional kernel size, while the residual connections
        and GLUs support nonlinear feature extraction.

    ``LISA.final_layer`` (Output Head)
        **Operations.** The output head maps the :math:`D`
        feature channels to ``n_outputs``, using one of three
        configurations:

        - **Mean Pooling + Linear** (``output_mode="window"``,
          ``window_pooling="mean"``, the default): averages each
          feature channel over time and applies a linear layer
          with a weight matrix of shape
          :math:`(n_{\mathrm{outputs}}, D)`.

        - **Flatten + Linear** (``output_mode="window"``,
          ``window_pooling="flatten"``): flattens the channel
          and time dimensions and applies a linear layer with
          a weight matrix of shape
          :math:`(n_{\mathrm{outputs}}, DT)`.

        - **Sequence** (``output_mode="sequence"``): applies
          an activation followed by a temporal convolution
          and optional batch normalization. The output sequence
          length is

          .. math::

              T' = \left\lfloor
              \frac{T+2\mathrm{pad}_{\mathrm{out}}-
              \mathrm{kernel}_{\mathrm{out}}}{\mathrm{stride}_{\mathrm{out}}}
              \right\rfloor + 1,

          where :math:`\mathrm{kernel}_{\mathrm{out}}`,
          :math:`\mathrm{stride}_{\mathrm{out}}`, and
          :math:`\mathrm{pad}_{\mathrm{out}}` are the sequence head
          kernel size, stride, and padding, respectively.

        **Role.** Adapts the model to different decoding tasks.
        Mean pooling is the default window head: it provides a
        compact output head and supports variable-length windows.
        Flattening preserves the full spatiotemporal
        representation at the cost of more parameters and a
        fixed input length. The sequence head enables
        time-resolved decoding and temporal resampling, as used
        in the original MEG-to-audio retrieval task.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Branch-specific FIR filters capture temporal
      characteristics of the extracted signals. The subsequent
      dilated convolutional decoder integrates information
      over longer time intervals.

    - **Spatial:** Coordinate-based spatial attention, shared
      unmixing, and subject-specific projections jointly learn
      spatial filters over the original EEG or MEG channels.

    - **Spectral:** Independent temporal filtering allows each
      spatial component to have its own frequency response.
      This enables the model to learn spatially specific
      spectral features relevant to the decoding task.

    .. rubric:: Additional Mechanisms

    - **Filter extraction:** :meth:`interpretable_filters`
      returns the effective spatial filters, their optional
      biases, and the temporal kernels for post-hoc analysis.

    - **Interpretable representation:** :meth:`forward_interpretable`
      provides direct access to the branch signals before
      nonlinear decoding.

    - **Feature extraction:** The model supports headless
      operation, providing the decoder features and their
      temporally averaged embedding without a prediction head.

    - **Transfer learning:** :meth:`reset_head` replaces the
      output head for a different number of outputs while
      retaining the learned front end and decoder.

    Parameters
    ----------
    n_branches : int, default 25
        Number of interpretable spatial-temporal branches
        :math:`K`. Each branch has one effective spatial
        filter and one temporal kernel.

    use_spatial_attention : bool, default True
        Enable spherical-harmonic spatial attention. If False,
        the spatial attention layer is skipped and the input
        signal is used directly by the next stage.
        Sensor coordinates are then not required.
    n_spatial_channels : int, default 270
        Number of virtual channels :math:`J` produced by spatial
        attention. Ignored when spatial attention is disabled.
    n_spatial_harmonics : int, default 24
        Number of spherical-harmonic degrees :math:`L`,
        from :math:`0` to :math:`L-1`, yielding :math:`L^2`
        basis functions. Ignored when spatial attention
        is disabled.
    coordinates : array-like of shape (n_chans, 3) or None, default None
        Cartesian sensor coordinates. Row :math:`m` contains
        the coordinates of input channel :math:`m`.
        If None, coordinates are obtained from ``chs_info``.
        All coordinates must be finite, nonzero vectors
        expressed in a common coordinate system and unit.
        Use a coordinate system centered approximately at the
        center of a sphere whose surface follows the curvature
        of the scalp in the region covered by the sensors.
        Coordinates are not recentered automatically.
        Ignored when spatial attention is disabled.

    use_unmixing : bool, default True
        Enable the learnable 1x1 convolution for shared
        spatial transformation.
    n_unmix_channels : int or None, default None
        Number of output channels :math:`U` of the unmixing
        layer. If None, preserves the input channel count
        when subject projection is enabled, or uses
        ``n_branches`` otherwise.
        Ignored when unmixing is disabled.
    unmixing_bias : bool, default True
        Include a learnable bias in the unmixing layer.
        Ignored when unmixing is disabled.

    n_subjects : int or None, default None
        Number of subjects :math:`S` with individual spatial
        projection matrices. If None, the subject projection
        layer is omitted entirely.
    shared_subject_projection : bool, default False
        Enable an additional trainable spatial projection
        matrix shared across subjects, selected with
        ``subject=-2``.
        Ignored when ``n_subjects`` is None.

    temporal_kernel_size : int or None, default None
        Kernel size of the depthwise temporal filtering layer
        in samples. Must be a positive odd integer. If None,
        the size is determined by ``temporal_kernel_seconds``.
    temporal_kernel_seconds : float, default 1.5
        Kernel duration of the depthwise temporal filtering
        layer in seconds. Converted to the nearest positive
        odd number of samples using ``sfreq``, with ties
        rounded up:
        ``max(1, 2 * floor(seconds * sfreq / 2) + 1)``.
        A warning is issued if rounding is required.
        Ignored when ``temporal_kernel_size`` is specified.
    temporal_padding_mode : {"zeros", "reflect", "replicate", "circular"}, default "zeros"
        Padding mode of the depthwise temporal filtering layer,
        as in :class:`torch.nn.Conv1d`. All modes preserve
        the temporal length of the input.
    temporal_filter_bands : iterable of (low, high) pairs or None, default None
        Frequency bands for FIR filter initialization.
        Each pair specifies two cutoff frequencies in Hz,
        either of which may be None:

        - ``(None, high)``: low-pass filter.
        - ``(low, high)``: band-pass filter.
        - ``(low, None)``: high-pass filter.

        All specified cutoff frequencies must lie strictly
        between zero and the Nyquist frequency. For band-pass
        filters, the lower cutoff must be below the upper cutoff.
        The iterable must not be empty, and ``(None, None)``
        is invalid.
        The number of bands must not exceed ``n_branches``.
        If fewer bands are provided, they are repeated cyclically
        across the branches. If ``temporal_filter_bands`` is
        None, the kernels are initialized randomly.
    freeze_temporal_filters : bool, default False
        Keep the temporal filter weights fixed during training.
        Applies to both randomly initialized kernels and
        kernels initialized using ``temporal_filter_bands``.

    n_decoder_blocks : int, default 2
        Number of convolutional blocks :math:`B` in the
        decoder. If 0, the decoder is disabled.
    decoder_channels : int or None, default None
        Number of feature channels :math:`D` in the decoder.
        The first block maps :math:`K` input channels to
        :math:`D` feature channels, and subsequent blocks
        maintain this width. If None, uses ``n_branches``.
        Ignored when the decoder is disabled.
    decoder_kernel_size : int, default 3
        Kernel size in samples for all three convolutions
        in each decoder block. Must be a positive odd integer.
    decoder_dilation_base : int, default 2
        Base :math:`\mathrm{base}` of the exponential dilation
        schedule for the first two convolutions in each decoder
        block. Determines the factor by which dilation increases
        within each cycle, expanding the temporal receptive
        field without increasing the kernel size.
        Must be a positive integer.
    decoder_dilation_period : int, default 5
        Period :math:`\mathrm{period}` of the exponential dilation
        schedule for the first two convolutions in each decoder
        block. Controls how often the schedule returns to
        dilation 1, preserving local temporal connectivity
        in deeper decoders.
        Must be a positive integer.
    decoder_glu_dilation : int, default 2
        Fixed dilation of the third convolution in each decoder
        block, preceding the gated linear unit (GLU).
        Independent of the exponential dilation schedule.
        Must be a positive integer.
    decoder_activation : type of nn.Module, default nn.GELU
        Activation class for the first two convolutions
        in each decoder block.
        Ignored when the decoder is disabled.
    drop_prob : float, default 0.0
        Dropout probability after the first two activations in each decoder block.
        Must be in the interval :math:`[0, 1)`.
        Must be 0 when the decoder is disabled.
    glu_drop_prob : float, default 0.0
        Dropout probability after the GLU in each decoder block.
        Must be in the interval :math:`[0, 1)`.
        Must be 0 when the decoder is disabled.

    output_mode : {"window", "sequence"}, default "window"
        Selects the output head according to the decoding task.

        - ``"window"``: predicts a single vector for the entire
          input window, e.g., for classification or regression.
        - ``"sequence"``: predicts a sequence of vectors for
          tasks with time-varying targets, e.g., speech decoding
          or movement trajectory reconstruction.
    window_pooling : {"mean", "flatten"}, default "mean"
        Determines how the representation of shape
        :math:`(N, D, T)` is processed before the linear
        transformation to ``n_outputs``.

        - ``"mean"``: aggregates information over time by
          averaging each channel independently, resulting in
          :math:`(N, D)`. Reduces the number of parameters in
          the linear layer and supports variable-length windows.
        - ``"flatten"``: reshapes the representation to
          :math:`(N, DT)`, retaining individual time samples.
          Requires fixed-length windows.

        Used only when ``output_mode="window"``.
    sequence_head_activation : type of nn.Module, default nn.GELU
        Activation function used in the sequence output head.
        Used only when ``output_mode="sequence"``.
    sequence_head_kernel_size : int, default 3
        Kernel size :math:`\mathrm{kernel}_{\mathrm{out}}`
        in samples of the :class:`torch.nn.Conv1d` in the
        sequence head. Must be a positive integer.
        Used only when ``output_mode="sequence"``.
    sequence_head_stride : int, default 1
        Stride :math:`\mathrm{stride}_{\mathrm{out}}`
        of the :class:`torch.nn.Conv1d` in the sequence head.
        Must be a positive integer.
        Used only when ``output_mode="sequence"``.
    sequence_head_padding : int, default 1
        Zero padding :math:`\mathrm{pad}_{\mathrm{out}}`
        in samples on each side, as in :class:`torch.nn.Conv1d`.
        Must be a non-negative integer.
        Used only when ``output_mode="sequence"``.
    sequence_head_batch_norm : bool, default False
        Whether to apply batch normalization as the final
        operation in the sequence head.
        Used only when ``output_mode="sequence"``.

    Notes
    -----
    When spatial attention is enabled and ``coordinates`` is
    None, sensor positions are obtained from ``loc[:3]`` of
    each channel in ``chs_info``.

    The default window head averages over time and accepts
    variable-length inputs. The window head with
    ``window_pooling="flatten"`` requires a fixed input length,
    specified either by ``n_times`` or by providing both
    ``input_window_seconds`` and ``sfreq``.

    The sampling frequency is required when the temporal kernel
    size is determined from ``temporal_kernel_seconds`` or when
    ``temporal_filter_bands`` is specified. Prefer specifying
    ``sfreq`` directly to ensure accurate filter design.
    If omitted, it can be calculated from ``n_times`` and
    ``input_window_seconds``.

    Most architectural defaults are adopted from the main model
    presented in the paper. The default temporal kernel duration
    is increased from 150 ms to 1.5 s to provide finer frequency
    resolution and enable learning of narrower frequency bands.
    Longer temporal kernels also improved retrieval performance
    in the experiments reported in the paper.

    The default decoder kernel size and dilation factors, as
    well as the sequence head kernel size, follow the original
    architecture evaluated at a sampling frequency of 100 Hz.
    These settings may need to be adapted to other sampling
    frequencies. The original retrieval head used stride 2,
    no padding, and batch normalization, as shown in the
    example below.

    The main architecture presented in the paper can be
    instantiated as follows, where ``meg_coordinates`` contains
    the Cartesian coordinates of the 208 MEG sensors:

    .. code-block:: python

        from braindecode.models import LISA

        model = LISA(
            n_chans=208,
            n_times=300,
            sfreq=100,
            n_outputs=768,
            coordinates=meg_coordinates,
            n_subjects=27,
            temporal_kernel_size=15,
            output_mode="sequence",
            sequence_head_stride=2,
            sequence_head_padding=0,
            sequence_head_batch_norm=True,
        )

    Setting ``n_outputs=None`` enables headless operation.
    An output head can subsequently be added using
    :meth:`reset_head`.

    With ``return_features=True``, the model returns a dictionary
    containing the representation before the output head
    (``features``, shape :math:`(N, D, T)`), its temporal average
    (``embedding``, shape :math:`(N, D)`), and ``cls_token=None``.

    See Also
    --------
    forward_interpretable : Branch signals before the decoder.
    interpretable_filters : Detached composed spatial and temporal filters.

    References
    ----------
    .. footbibliography::
    """

    MEAN_SUBJECT = -1
    SHARED_SUBJECT = -2

    # Default window head averages over time, so the class declaration is "free".
    # Flatten pooling sets the instance to "fixed", and the sequence head to "dense".
    _time_axis = "free"
    _channel_axis = "fixed"
    _feature_axis = 1

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Interpretable branch width
        n_branches: int = 25,
        # Spatial attention
        use_spatial_attention: bool = True,
        n_spatial_channels: int = 270,
        n_spatial_harmonics: int = 24,
        coordinates: Any = None,
        # Unmixing
        use_unmixing: bool = True,
        n_unmix_channels: int | None = None,
        unmixing_bias: bool = True,
        # Subject projection
        n_subjects: int | None = None,
        shared_subject_projection: bool = False,
        # Temporal filtering
        temporal_kernel_size: int | None = None,
        temporal_kernel_seconds: float = 1.5,
        temporal_padding_mode: str = "zeros",
        temporal_filter_bands: Iterable[Iterable[float | None]] | None = None,
        freeze_temporal_filters: bool = False,
        # Decoder
        n_decoder_blocks: int = 2,
        decoder_channels: int | None = None,
        decoder_kernel_size: int = 3,
        decoder_dilation_base: int = 2,
        decoder_dilation_period: int = 5,
        decoder_glu_dilation: int = 2,
        decoder_activation: type[nn.Module] = nn.GELU,
        drop_prob: float = 0.0,
        glu_drop_prob: float = 0.0,
        # Output head
        output_mode: str = "window",
        window_pooling: str = "mean",
        sequence_head_activation: type[nn.Module] = nn.GELU,
        sequence_head_kernel_size: int = 3,
        sequence_head_stride: int = 1,
        sequence_head_padding: int = 1,
        sequence_head_batch_norm: bool = False,
    ) -> None:
        if n_outputs is not None:
            n_outputs = _normalize_n_outputs(n_outputs)
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        if n_outputs is not None:
            self._update_init_kwargs(n_outputs=n_outputs)
        del n_outputs, n_chans, n_times, input_window_seconds, sfreq

        _require_bool("use_spatial_attention", use_spatial_attention)
        _require_bool("use_unmixing", use_unmixing)
        _require_int("n_branches", n_branches)
        if use_spatial_attention:
            self.spatial_attention = _SphericalMixing(
                n_chans=self.n_chans,
                n_spatial_channels=n_spatial_channels,
                n_spatial_harmonics=n_spatial_harmonics,
                coordinates=coordinates,
                chs_info=chs_info,
            )
            channels = n_spatial_channels
            if coordinates is not None:
                self._update_init_kwargs(
                    coordinates=self.spatial_attention.coordinates.tolist()
                )
        else:
            self.spatial_attention = None
            channels = self.n_chans
        del chs_info
        if use_unmixing:
            _require_bool("unmixing_bias", unmixing_bias)
            if n_unmix_channels is None:
                # Preserve the spatial width before subject projection;
                # otherwise, map directly to the interpretable branches.
                out_channels = channels if n_subjects is not None else n_branches
            else:
                _require_int("n_unmix_channels", n_unmix_channels)
                out_channels = n_unmix_channels
            self.unmixing = nn.Conv1d(
                channels, out_channels, kernel_size=1, bias=unmixing_bias
            )
            channels = out_channels
        else:
            self.unmixing = None
        if n_subjects is not None:
            self.subject_projection = _SubjectProjection(
                n_subjects=n_subjects,
                in_channels=channels,
                out_channels=n_branches,
                shared=shared_subject_projection,
                mean_index=self.MEAN_SUBJECT,
                shared_index=self.SHARED_SUBJECT,
            )
            channels = n_branches
        else:
            self.subject_projection = None
        if channels != n_branches:
            raise ValueError(
                f"The spatial width is {channels}, which must equal "
                f"n_branches={n_branches} when n_subjects is not set."
            )

        self.temporal_kernel_samples = _resolve_temporal_kernel_size(
            temporal_kernel_size,
            temporal_kernel_seconds,
            self.sfreq if temporal_kernel_size is None else None,
        )
        _require_bool("freeze_temporal_filters", freeze_temporal_filters)
        # Apply one independent temporal filter per branch
        # while preserving the number of time samples.
        if temporal_filter_bands is None:
            self.temporal_filter = nn.Conv1d(
                channels,
                channels,
                kernel_size=self.temporal_kernel_samples,
                padding=self.temporal_kernel_samples // 2,
                padding_mode=temporal_padding_mode,
                groups=channels,
                bias=False,
            )
        else:
            fir_conv = _DepthwiseFIRConv1d(
                channels=channels,
                kernel_size=self.temporal_kernel_samples,
                padding_mode=temporal_padding_mode,
                bands=temporal_filter_bands,
                sfreq=self.sfreq,
            )
            self.temporal_filter = fir_conv
            self._update_init_kwargs(temporal_filter_bands=fir_conv._bands)
        self.temporal_filter.weight.requires_grad_(not freeze_temporal_filters)

        _require_int("n_decoder_blocks", n_decoder_blocks, minimum=0)
        if n_decoder_blocks > 0:
            _require_module_class("decoder_activation", decoder_activation)
        for name, probability in (
            ("drop_prob", drop_prob),
            ("glu_drop_prob", glu_drop_prob),
        ):
            if (
                isinstance(probability, bool)
                or not isinstance(probability, Real)
                or not 0 <= probability < 1
            ):
                raise ValueError(f"{name} must be in [0, 1), got {probability!r}.")
            if n_decoder_blocks == 0 and probability != 0.0:
                raise ValueError(
                    f"{name} must be zero when the decoder is disabled, "
                    f"got {probability!r}."
                )
        if n_decoder_blocks == 0:
            self.decoder = None
        else:
            if decoder_channels is None:
                decoder_channels = channels
            _require_int("decoder_channels", decoder_channels)
            _require_int("decoder_kernel_size", decoder_kernel_size, odd=True)
            _require_int("decoder_dilation_base", decoder_dilation_base)
            _require_int("decoder_dilation_period", decoder_dilation_period)
            _require_int("decoder_glu_dilation", decoder_glu_dilation)
            blocks = []
            for block_index in range(n_decoder_blocks):
                # Cycle through dilation exponents across the first
                # two convolutions of successive decoder blocks.
                dilation1 = decoder_dilation_base ** (
                    (2 * block_index) % decoder_dilation_period
                )
                dilation2 = decoder_dilation_base ** (
                    (2 * block_index + 1) % decoder_dilation_period
                )
                blocks.append(
                    _DilatedDecoderBlock(
                        in_channels=channels,
                        out_channels=decoder_channels,
                        kernel_size=decoder_kernel_size,
                        dilation1=dilation1,
                        dilation2=dilation2,
                        dilation3=decoder_glu_dilation,
                        use_residual=block_index > 0,
                        activation=decoder_activation,
                        drop_prob=float(drop_prob),
                        glu_drop_prob=float(glu_drop_prob),
                    )
                )
                channels = decoder_channels
            self.decoder = nn.Sequential(*blocks)

        self._feature_channels = channels
        self.output_mode = output_mode
        padding = self.temporal_kernel_samples // 2
        # Minimum input length required by the temporal padding mode.
        self._min_n_times = {
            "reflect": padding + 1,
            "circular": max(1, padding),
        }.get(temporal_padding_mode, 1)

        if output_mode == "window":
            if window_pooling not in ("flatten", "mean"):
                raise ValueError(
                    "window_pooling must be 'flatten' or 'mean', "
                    f"got {window_pooling!r}."
                )
            self.window_pooling = window_pooling
            self._time_axis = "fixed" if window_pooling == "flatten" else "free"
        elif output_mode == "sequence":
            _require_int("sequence_head_kernel_size", sequence_head_kernel_size)
            _require_int("sequence_head_stride", sequence_head_stride)
            _require_int("sequence_head_padding", sequence_head_padding, minimum=0)
            _require_bool("sequence_head_batch_norm", sequence_head_batch_norm)
            _require_module_class("sequence_head_activation", sequence_head_activation)
            self.sequence_head_activation = sequence_head_activation
            self.sequence_head_kernel_size = sequence_head_kernel_size
            self.sequence_head_stride = sequence_head_stride
            self.sequence_head_padding = sequence_head_padding
            self.sequence_head_batch_norm = sequence_head_batch_norm
            self._time_axis = "dense"
            # A convolution needs at least kernel_size - 2 * padding samples.
            self._min_n_times = max(
                self._min_n_times,
                sequence_head_kernel_size - 2 * sequence_head_padding,
            )
        else:
            raise ValueError(
                f"output_mode must be 'window' or 'sequence', got {output_mode!r}."
            )

        self._check_declared_n_times()
        self.final_layer = self._make_head(self.n_outputs)

    def _make_head(self, n_outputs: int) -> nn.Sequential:
        """Build the configured output head with freshly initialized weights."""
        channels = self._feature_channels
        if self.output_mode == "window":
            if self.window_pooling == "flatten":
                layers = [
                    nn.Flatten(start_dim=1),
                    nn.Linear(channels * self.n_times, n_outputs),
                ]
            elif self.window_pooling == "mean":
                layers = [
                    MeanLayer(dim=-1, keepdim=False),
                    nn.Linear(channels, n_outputs),
                ]
            else:
                raise ValueError(
                    "window_pooling must be 'flatten' or 'mean', "
                    f"got {self.window_pooling!r}."
                )
        elif self.output_mode == "sequence":
            layers = [
                self.sequence_head_activation(),
                nn.Conv1d(
                    channels,
                    n_outputs,
                    kernel_size=self.sequence_head_kernel_size,
                    stride=self.sequence_head_stride,
                    padding=self.sequence_head_padding,
                ),
            ]
            if self.sequence_head_batch_norm:
                layers.append(nn.BatchNorm1d(n_outputs))
        else:
            raise ValueError(
                f"output_mode must be 'window' or 'sequence', got {self.output_mode!r}."
            )
        return nn.Sequential(*layers)

    def reset_head(self, n_outputs: int) -> None:
        """Create a new output head or replace the existing one
        with freshly initialized weights.

        The head is constructed using the architecture settings
        specified at model initialization (or their default values
        if omitted) and the new number of outputs. The backbone
        architecture and weights remain unchanged.

        Parameters
        ----------
        n_outputs : int
            Number of outputs of the new head.
            Must be a positive integer.
        """
        n_outputs = _normalize_n_outputs(n_outputs)
        self.final_layer = self._make_head(n_outputs)
        self._set_n_outputs(n_outputs)

    def get_output_shape(self) -> tuple[int, ...]:
        r"""Compute the model output shape for the configured input
        window with a batch size of 1, without running a forward pass.

        Returns
        -------
        tuple of int
            Output shape:

            - :math:`(1, \text{n_outputs})` in window mode.
            - :math:`(1, \text{n_outputs}, T')` in sequence mode.
            - :math:`(1, D, T)` when the output head is absent.
        """
        self._check_declared_n_times()
        n_times = self.n_times
        if isinstance(self.final_layer, nn.Identity):
            return (1, self._feature_channels, n_times)
        if self.output_mode == "window":
            return (1, self.n_outputs)

        time_out = (
            n_times + 2 * self.sequence_head_padding - self.sequence_head_kernel_size
        ) // self.sequence_head_stride + 1
        return (1, self.n_outputs, time_out)

    def forward(
        self, x: torch.Tensor, subject: int | torch.Tensor | None = None
    ) -> torch.Tensor:
        r"""Compute task-specific predictions from input brain signals
        or return the learned feature representation if no output
        head is configured.

        Parameters
        ----------
        x : torch.Tensor
            Input signals of shape :math:`(N, M, T)`.
        subject : int, torch.Tensor or None, default None
            Subject projection to apply. ``None`` is required when
            subject projections are disabled. With projections
            enabled, ``None`` applies the mean of the individual
            matrices, the same choice as ``-1``. That mean is
            computed from the matrices, so a training step updates
            every one of them. An integer or a one-element
            ``torch.long`` tensor applies one projection to the
            whole batch. A tensor of shape :math:`(N,)` gives each
            sample its own projection.

            Valid selector values are:

            - ``0`` to ``n_subjects - 1``: a specific subject.
            - ``-1``: the mean of the individual subject projections.
            - ``-2``: the shared subject projection, if enabled.

        Returns
        -------
        torch.Tensor
            Output tensor of shape:

            - :math:`(N, \text{n_outputs})` in window mode.
            - :math:`(N, \text{n_outputs}, T')` in sequence mode.
            - :math:`(N, D, T)` when the output head is absent.
        """
        # Interpretable front end: (N, K, T).
        x = self.forward_interpretable(x, subject)

        # Nonlinear temporal decoder: (N, D, T).
        if self.decoder is not None:
            x = self.decoder(x)

        # Window: (N, n_outputs).
        # Sequence: (N, n_outputs, T').
        # Headless: (N, D, T).
        return self.final_layer(x)

    def forward_interpretable(
        self, x: torch.Tensor, subject: int | torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the spatially and temporally filtered branch signals
        before the nonlinear decoder and output head.

        Each branch represents a learned component of brain activity
        defined by one effective spatial filter and one temporal filter.
        The branch signals can be used to analyze the activity of
        individual components over time.

        Parameters
        ----------
        x : torch.Tensor
            Input signals of shape :math:`(N, M, T)`.
        subject : int, torch.Tensor or None
            Subject selector, as described in :meth:`forward`.

        Returns
        -------
        torch.Tensor
            Branch signals of shape :math:`(N, K, T)`.
        """
        if self.spatial_attention is not None:
            # Spatial attention: (N, M, T) -> (N, J, T).
            x = self.spatial_attention(x)

        if self.unmixing is not None:
            # Channel unmixing: (N, channels, T) -> (N, U, T).
            x = self.unmixing(x)

        if self.subject_projection is not None:
            # None selects the mean of the individual matrices.
            if subject is None:
                subject = self.subject_projection.mean_index
            # Subject-specific projection: (N, channels, T) -> (N, K, T).
            x = self.subject_projection(x, subject)
        elif subject is not None:
            raise ValueError("Subject projections are disabled.")

        # Independent temporal filtering of each branch: (N, K, T).
        return self.temporal_filter(x)

    @torch.no_grad()
    def interpretable_filters(
        self, subject: int | None = None
    ) -> dict[str, torch.Tensor | None]:
        """Return the effective spatial and temporal filters
        of the interpretable branches.

        The effective spatial filters and biases are obtained by
        combining all enabled spatial transformations. Together
        with the temporal filters, they characterize the spatial
        and spectral properties of each branch.

        Parameters
        ----------
        subject : int or None, default None
            Selects which effective spatial filters to return.

            - ``None``: all individual subjects if subject projections
              are enabled, otherwise the common spatial filters.
            - ``0`` to ``n_subjects - 1``: a specific subject.
            - ``-1``: the mean of the individual subject projections.
            - ``-2``: the shared subject projection, if enabled.

            An integer selector requires subject projections to be enabled.

        Returns
        -------
        dict
            Dictionary containing:

            - ``spatial_filters``: effective spatial filters of shape
              :math:`(K, M)` or :math:`(S, K, M)` for all subjects.
            - ``spatial_bias``: effective spatial biases of shape
              :math:`(K,)` or :math:`(S, K)`, or None if no spatial
              bias is used.
            - ``temporal_filters``: temporal filter coefficients of
              shape ``(K, temporal_kernel_samples)``, shared across
              subjects.

            All returned tensors are detached copies on the model's
            device.
        """
        weight: torch.Tensor | None = None
        bias: torch.Tensor | None = None

        if self.spatial_attention is not None:
            # Spatial attention matrix: (J, M).
            weight = self.spatial_attention.attention_weights

        if self.unmixing is not None:
            # Compose the unmixing and preceding spatial transformation: (U, M).
            unmixing = self.unmixing.weight.squeeze(-1)
            weight = unmixing if weight is None else unmixing @ weight
            bias = self.unmixing.bias

        if self.subject_projection is not None:
            projection = self.subject_projection
            subject_weight = (
                projection.individual_weights
                if subject is None
                else projection._select_weight(subject)
            )
            # Compose the subject projection with the preceding spatial
            # transformations: (K, M) or (S, K, M).
            weight = subject_weight if weight is None else subject_weight @ weight
            if bias is not None:
                # Propagate the unmixing bias through the subject projection.
                bias = subject_weight @ bias
        elif subject is not None:
            raise ValueError("Subject projections are disabled.")

        if weight is None:
            # Without spatial transformations, each branch corresponds
            # directly to one input sensor.
            weight = torch.eye(
                self.n_chans,
                device=self.temporal_filter.weight.device,
                dtype=self.temporal_filter.weight.dtype,
            )

        return {
            "spatial_filters": weight.clone(),
            "spatial_bias": None if bias is None else bias.clone(),
            "temporal_filters": self.temporal_filter.weight.squeeze(1).clone(),
        }


class _DepthwiseFIRConv1d(nn.Conv1d):
    """Depthwise temporal convolution with FIR weight initialization.

    The convolution maps (N, channels, T) to (N, channels, T)
    with the same padding as the ordinary temporal convolution.
    Only weight initialization differs from nn.Conv1d.
    """

    def __init__(
        self,
        *,
        channels: int,
        kernel_size: int,
        padding_mode: str,
        bands: Iterable[Iterable[float | None]],
        sfreq: float,
    ) -> None:
        # Conv1d calls reset_parameters during construction.
        self._bands = None
        super().__init__(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            padding_mode=padding_mode,
            groups=channels,
            bias=False,
        )
        self._sfreq = sfreq
        self._bands = _initialize_temporal_fir(self, bands, sfreq)

    def reset_parameters(self) -> None:
        """Reset the convolution weights and restore the configured FIR filters."""
        super().reset_parameters()
        if self._bands is not None:
            _initialize_temporal_fir(self, self._bands, self._sfreq)


class _DilatedDecoderBlock(nn.Module):
    """Dilated temporal convolutional block with residual
    connections and a gated linear unit (GLU).

    The block implements LISA's specific combination of
    dilated convolutions, residual connections and channel-wise
    gating.

    The block processes an input of shape (N, in_channels, T)
    in three stages:

    1. Convolution to out_channels, optional residual connection,
       batch normalization, activation, and dropout.
    2. Convolution with a residual connection, batch
       normalization, activation, and dropout.
    3. Convolution to 2 * out_channels, GLU along the channel
       dimension, and dropout.

    All convolutions preserve the temporal length. The output
    has shape (N, out_channels, T).

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Kernel size in samples for all three convolutions.
        Must be a positive odd integer.
    dilation1 : int
        Dilation factor of the first convolution.
    dilation2 : int
        Dilation factor of the second convolution.
    dilation3 : int
        Dilation factor of the third convolution.
    use_residual : bool
        Enable the residual connection around the first
        convolution. Requires matching input and output
        channel counts.
    activation : type of nn.Module
        Activation class for the first two convolutions.
    drop_prob : float
        Dropout probability after the first two activations.
    glu_drop_prob : float
        Dropout probability after the GLU.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation1: int,
        dilation2: int,
        dilation3: int,
        use_residual: bool,
        activation: type[nn.Module],
        drop_prob: float,
        glu_drop_prob: float,
    ):
        super().__init__()
        self.use_residual = use_residual
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, dilation=dilation1, padding="same"
        )
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, dilation=dilation2, padding="same"
        )
        # Produce feature and gate channels for the GLU.
        self.conv3 = nn.Conv1d(
            out_channels,
            2 * out_channels,
            kernel_size,
            dilation=dilation3,
            padding="same",
        )
        self.batchnorm1 = nn.BatchNorm1d(out_channels)
        self.batchnorm2 = nn.BatchNorm1d(out_channels)
        self.activation1 = activation()
        self.activation2 = activation()
        self.glu = nn.GLU(dim=1)
        self.dropout1 = nn.Dropout(drop_prob)
        self.dropout2 = nn.Dropout(drop_prob)
        self.dropout3 = nn.Dropout(glu_drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Model nonlinear temporal dependencies in the input
        representation while preserving its temporal length.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(N, in_channels, T)``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(N, out_channels, T)``.
        """
        # First dilated convolution: (N, out_channels, T).
        h = self.conv1(x)

        # Optional residual connection: (N, out_channels, T).
        if self.use_residual:
            h = h + x

        # Normalize, activate, and apply dropout: (N, out_channels, T).
        h = self.dropout1(self.activation1(self.batchnorm1(h)))

        # Second dilated convolution with residual connection: (N, out_channels, T).
        h = h + self.conv2(h)

        # Normalize, activate, and apply dropout: (N, out_channels, T).
        h = self.dropout2(self.activation2(self.batchnorm2(h)))

        # Expand to 2 * out_channels, apply GLU and dropout: (N, out_channels, T).
        return self.dropout3(self.glu(self.conv3(h)))


class _SubjectProjection(nn.Module):
    """Subject-specific spatial projection without bias.

    Each subject has an individual learnable projection matrix.
    An additional trainable matrix shared across subjects can
    also be enabled. The mean projection is computed from the
    individual matrices, excluding the shared matrix.

    The selected projection is applied at every time point,
    transforming the input of shape (N, in_channels, T)
    into an output of shape (N, out_channels, T).

    Parameters
    ----------
    n_subjects : int
        Number of subjects with individual projection matrices.
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    shared : bool
        Enable an additional trainable projection matrix
        shared across subjects.
    mean_index : int
        Selector value for the mean projection. Must be outside
        the range [0, n_subjects - 1].
    shared_index : int
        Selector value for the shared projection. Must be outside
        the range [0, n_subjects - 1] and different from mean_index.
    """

    def __init__(
        self,
        *,
        n_subjects: int,
        in_channels: int,
        out_channels: int,
        shared: bool,
        mean_index: int,
        shared_index: int,
    ):
        super().__init__()
        _require_int("n_subjects", n_subjects)
        _require_int("in_channels", in_channels)
        _require_bool("shared", shared)
        limits = torch.iinfo(torch.long)
        for name, value in (("mean_index", mean_index), ("shared_index", shared_index)):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not limits.min <= value <= limits.max
                or 0 <= value < n_subjects
            ):
                raise ValueError(
                    f"{name}={value!r} must be an integer representable as torch.long "
                    f"outside [0, {n_subjects})."
                )
        if mean_index == shared_index:
            raise ValueError(
                "mean_index and shared_index must differ, "
                f"got mean_index={mean_index!r}, shared_index={shared_index!r}."
            )
        self.mean_index = mean_index
        self.shared_index = shared_index
        self.n_subjects = n_subjects
        self.shared = shared
        self.weights = nn.Parameter(
            torch.empty(n_subjects + int(shared), out_channels, in_channels)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Reinitialize the individual and optional shared projection matrices."""
        # Initialize through a flattened view to ensure fan-in
        # equals in_channels for every subject projection matrix.
        nn.init.kaiming_uniform_(self.weights.flatten(0, 1), a=math.sqrt(5))

    @property
    def individual_weights(self) -> torch.Tensor:
        """View of the individual projection matrices of shape
        ``(n_subjects, out_channels, in_channels)``.
        """
        return self.weights[: self.n_subjects]

    @property
    def shared_weight(self) -> torch.Tensor | None:
        """View of the shared projection matrix of shape
        ``(out_channels, in_channels)``, or None when disabled.
        """
        return self.weights[self.n_subjects] if self.shared else None

    @property
    def mean_weight(self) -> torch.Tensor:
        """Differentiable mean of the individual projection matrices,
        of shape ``(out_channels, in_channels)``. Computed on
        access rather than stored separately.
        """
        return self.individual_weights.mean(dim=0)

    def _select_weight(self, subject: int) -> torch.Tensor:
        """Select one individual, mean or shared matrix."""
        if isinstance(subject, int) and not isinstance(subject, bool):
            if 0 <= subject < self.n_subjects:
                return self.weights[subject]
            if subject == self.mean_index:
                return self.mean_weight
            if subject == self.shared_index and self.shared:
                return self.weights[self.n_subjects]
        raise ValueError(f"Invalid or disabled subject selector: {subject}.")

    def forward(
        self, x: torch.Tensor, subject: int | torch.Tensor | None
    ) -> torch.Tensor:
        """Apply the selected spatial projection to each input sample.

        Parameters
        ----------
        x : torch.Tensor
            Input signals of shape ``(N, in_channels, T)``.
        subject : int or torch.Tensor
            Projection selector. An integer or a one-element
            tensor selects the same projection for the entire
            batch. A tensor of shape ``(N,)`` allows individual,
            mean, and shared projections to be selected independently
            for each sample. Tensors must have dtype ``torch.long``
            and be one-dimensional.

        Returns
        -------
        torch.Tensor
            Projected signals of shape ``(N, out_channels, T)``.
        """
        if isinstance(subject, int) and not isinstance(subject, bool):
            # Apply one projection to the entire batch: (N, out_channels, T).
            return self._select_weight(subject) @ x

        if not isinstance(subject, torch.Tensor):
            raise ValueError("subject must be an int or a one-dimensional long tensor.")
        if subject.dtype != torch.long or subject.ndim != 1:
            raise ValueError("subject must be a one-dimensional long tensor.")
        if subject.shape[0] not in (1, x.shape[0]):
            raise ValueError("subject must contain one selector or one per sample.")

        # Map individual and shared selectors to their matrix indices.
        # Use a valid placeholder index for mean projections.
        # Invalid selectors receive an out-of-range index.
        individual = (subject >= 0) & (subject < self.n_subjects)
        mean = subject == self.mean_index
        if self.shared:
            special = mean | (subject == self.shared_index)
        else:
            special = mean
        indices = torch.where(individual, subject, self.weights.shape[0])
        indices = torch.where(special, self.weights.shape[0] - 1, indices)

        # Gather the selected projection matrices:
        # (1 or N, out_channels, in_channels).
        weights = self.weights.index_select(0, indices)

        # Replace placeholder matrices with the mean projection:
        # (1 or N, out_channels, in_channels).
        weights = torch.where(
            mean.unsqueeze(-1).unsqueeze(-1), self.mean_weight, weights
        )
        # Apply the selected projections: (N, out_channels, T).
        return weights @ x


class _SphericalMixing(nn.Module):
    """Spatial attention based on real spherical harmonics.

    The spherical-harmonic basis of shape :math:`(L^2, M)`
    is evaluated at the sensor positions and combined with
    learnable coefficients of shape :math:`(J, L^2)`.
    Softmax normalization across sensors produces a spatial
    attention matrix of shape :math:`(J, M)`.

    The same attention matrix is applied at every time point,
    transforming the input of shape :math:`(N, M, T)`
    into virtual channels of shape :math:`(N, J, T)`.

    Parameters
    ----------
    n_chans : int
        Number of input sensors :math:`M`.
    n_spatial_channels : int
        Number of virtual channels :math:`J`.
    n_spatial_harmonics : int
        Number of spherical-harmonic degrees :math:`L`,
        from :math:`0` to :math:`L-1`, yielding :math:`L^2`
        basis functions.
    coordinates : array-like or None
        Cartesian sensor coordinates of shape :math:`(M, 3)`.
        If None, positions are obtained from ``chs_info``.
    chs_info : list of dict or None
        Channel information used to obtain sensor coordinates
        from ``loc[:3]`` when ``coordinates`` is None.
    """

    def __init__(
        self,
        *,
        n_chans: int,
        n_spatial_channels: int,
        n_spatial_harmonics: int,
        coordinates: Any,
        chs_info: list[dict] | None,
    ):
        super().__init__()
        _require_int("n_spatial_channels", n_spatial_channels)
        _require_int("n_spatial_harmonics", n_spatial_harmonics)
        self.coordinates = _prepare_coordinates(coordinates, n_chans, chs_info)
        # Fixed spherical-harmonic basis evaluated at sensor positions: (L^2, M).
        self.register_buffer(
            "basis", _real_spherical_basis(self.coordinates, n_spatial_harmonics)
        )
        # Learnable harmonic coefficients: (J, L^2).
        self.coefficients = nn.Parameter(
            torch.empty(n_spatial_channels, n_spatial_harmonics**2)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Reinitialize the learnable harmonic coefficients."""
        # Use the standard deviation from Spatial3DAttentionLayer
        # in the original LISA repository (https://github.com/ivsemenkov/LISA).
        scale = 2.0 / (self.basis.shape[1] + self.coefficients.shape[0])
        with torch.no_grad():
            self.coefficients.normal_().mul_(scale)

    @property
    def attention_weights(self) -> torch.Tensor:
        """Spatial attention matrix of shape :math:`(J, M)`.

        Computed from the current learnable coefficients and
        spherical-harmonic basis, with softmax normalization
        across sensors. Not stored separately.
        """
        return torch.softmax(self.coefficients @ self.basis, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix input sensor signals using spatial attention.

        Parameters
        ----------
        x : torch.Tensor
            Input signals of shape :math:`(N, M, T)`.

        Returns
        -------
        torch.Tensor
            Spatially mixed signals of shape :math:`(N, J, T)`.
        """
        # Mix sensor signals into virtual channels: (N, J, T).
        return self.attention_weights @ x


def _require_bool(name: str, value: bool) -> None:
    """Require a boolean value."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be True or False, got {value!r}.")


def _require_module_class(name: str, value: Any) -> None:
    """Require an nn.Module class rather than a module instance."""
    if not isinstance(value, type) or not issubclass(value, nn.Module):
        raise ValueError(f"{name} must be an nn.Module class, got {value!r}.")


def _require_int(name: str, value: int, *, minimum: int = 1, odd: bool = False) -> None:
    """Require an integer satisfying the minimum value
    and optional oddness constraint.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    if odd and value % 2 == 0:
        raise ValueError(f"{name} must be odd, got {value!r}.")


def _normalize_n_outputs(value: int) -> int:
    """Convert an integer-like output count to a positive Python integer."""
    if isinstance(value, torch.Tensor):
        valid = (
            value.numel() == 1
            and value.dtype != torch.bool
            and not value.is_floating_point()
            and not value.is_complex()
            and not value.is_quantized
        )
    elif isinstance(value, np.ndarray):
        valid = value.ndim == 0 and np.issubdtype(value.dtype, np.integer)
    else:
        valid = not isinstance(value, (bool, np.bool_)) and hasattr(
            type(value), "__index__"
        )

    if not valid:
        raise ValueError(f"n_outputs must be a positive integer; got {value!r}.")

    n_outputs = operator.index(value)
    if n_outputs < 1:
        raise ValueError(f"n_outputs must be positive; got {n_outputs}.")
    return n_outputs


def _resolve_temporal_kernel_size(
    size: int | None, seconds: float, sfreq: float | None
) -> int:
    """Determine the temporal kernel size in samples.

    An explicitly specified kernel size takes precedence over
    the kernel duration. Otherwise, the duration is converted
    to the nearest positive odd number of samples, with ties
    rounded up. A warning is issued if rounding is required.

    Parameters
    ----------
    size : int or None
        Kernel size in samples. Must be a positive odd integer
        if specified.
    seconds : float
        Kernel duration in seconds. Ignored when size is specified.
    sfreq : float or None
        Sampling frequency in Hz. Required when the kernel size
        is determined from the duration.

    Returns
    -------
    int
        Temporal kernel size as a positive odd integer.
    """
    if size is not None:
        _require_int("temporal_kernel_size", size, odd=True)
        return size

    _require_positive_real("temporal_kernel_seconds", seconds)
    _require_positive_real("sfreq", sfreq)
    samples = float(seconds) * float(sfreq)
    if not math.isfinite(samples):
        raise ValueError("temporal_kernel_seconds * sfreq must be finite.")
    size = max(1, 2 * math.floor(samples / 2) + 1)
    if size != samples:
        warnings.warn(
            f"Temporal kernel length {samples:g} samples rounded "
            f"to the nearest positive odd integer ({size} samples).",
            UserWarning,
            stacklevel=4,
        )
    return size


def _require_positive_real(name: str, value: float | None) -> None:
    """Require a finite, strictly positive real number."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive, got {value!r}.")


def _is_iterable(value: Any) -> bool:
    """Check whether a value is iterable, excluding scalar arrays
    and tensors.
    """
    if isinstance(value, (np.ndarray, torch.Tensor)) and value.ndim == 0:
        return False

    return isinstance(value, Iterable) or (
        not hasattr(type(value), "__iter__") and hasattr(type(value), "__getitem__")
    )


def _initialize_temporal_fir(
    conv: nn.Conv1d, bands: Iterable[Iterable[float | None]], sfreq: float
) -> list[list[float | None]]:
    """Initialize temporal convolution kernels as FIR filters
    with specified frequency bands.

    The filter coefficients are computed using
    ``scipy.signal.firwin`` with a Hamming window and gain
    normalization. If fewer bands than branches are specified,
    the filters are assigned cyclically across branches.

    Parameters
    ----------
    conv : nn.Conv1d
        Depthwise temporal convolution whose weights
        are initialized in place.
    bands : iterable of (low, high) pairs
        Frequency bands specified by cutoff frequencies in Hz:

        - ``(None, high)``: low-pass filter.
        - ``(low, high)``: band-pass filter.
        - ``(low, None)``: high-pass filter.

        All specified cutoffs must lie strictly between zero
        and the Nyquist frequency. For band-pass filters,
        the lower cutoff must be below the upper cutoff.
        The iterable must not be empty, and ``(None, None)``
        is invalid.
        The number of bands must not exceed the number of branches.
    sfreq : float
        Sampling frequency in Hz.

    Returns
    -------
    list of list of float or None
        Validated cutoff pairs in a JSON-serializable format.
    """
    _require_positive_real("sfreq", sfreq)
    if not _is_iterable(bands):
        raise ValueError(
            f"temporal_filter_bands must contain cutoff pairs, got {bands!r}."
        )

    pairs = []
    for band in bands:
        if not _is_iterable(band):
            raise ValueError(
                f"temporal_filter_bands must contain cutoff pairs, got {band!r}."
            )
        pairs.append(list(band))
    if not pairs:
        raise ValueError("temporal_filter_bands must not be empty.")
    if len(pairs) > conv.out_channels:
        raise ValueError(
            f"Got {len(pairs)} temporal filter bands for {conv.out_channels} "
            "branches. The number of bands must not exceed the number of branches."
        )
    for pair in pairs:
        if len(pair) != 2 or pair == [None, None]:
            raise ValueError(
                "Each temporal filter band must specify two cutoff values, "
                f"at least one of which must be non-None; got {pair!r}."
            )
        for cutoff in pair:
            if cutoff is not None and (
                isinstance(cutoff, bool)
                or not isinstance(cutoff, Real)
                or not 0 < cutoff < sfreq / 2
            ):
                raise ValueError(
                    f"FIR cutoff {cutoff!r} must be inside (0, {sfreq / 2:g}) Hz."
                )
        low, high = pair
        if low is not None and high is not None and low >= high:
            raise ValueError(
                "A temporal filter band's low cutoff must be below its high cutoff, "
                f"got {pair!r}."
            )
    pairs = [
        [None if cutoff is None else float(cutoff) for cutoff in pair] for pair in pairs
    ]

    kernels = []
    for low, high in pairs:
        if low is None:
            cutoff, pass_zero = high, "lowpass"
        elif high is None:
            cutoff, pass_zero = low, "highpass"
        else:
            cutoff, pass_zero = [low, high], "bandpass"
        kernels.append(
            firwin(
                conv.kernel_size[0],
                cutoff,
                pass_zero=pass_zero,
                fs=sfreq,
                window="hamming",
                scale=True,
            )
        )
    weights = np.stack([kernels[i % len(kernels)] for i in range(conv.out_channels)])
    with torch.no_grad():
        conv.weight.copy_(
            torch.as_tensor(
                weights, dtype=conv.weight.dtype, device=conv.weight.device
            ).unsqueeze(1)
        )
    return pairs


def _prepare_coordinates(
    coordinates: Any, n_chans: int, chs_info: list[dict] | None
) -> np.ndarray:
    """Resolve and validate Cartesian sensor coordinates.

    Explicit coordinates take precedence over sensor positions
    obtained from ``chs_info``. The resulting coordinates must
    be finite and have no zero vectors, since the spherical
    direction of a zero vector is undefined.

    Parameters
    ----------
    coordinates : array-like or None
        Explicit Cartesian sensor coordinates.
    n_chans : int
        Number of input channels. Each channel must have
        a corresponding 3D sensor position.
    chs_info : list of dict or None
        Channel information from which ``loc[:3]`` is extracted
        when ``coordinates`` is None.

    Returns
    -------
    numpy.ndarray
        Sensor coordinates of shape ``(n_chans, 3)``
        and dtype ``float64``.
    """
    if coordinates is not None:
        if isinstance(coordinates, torch.Tensor):
            coordinates = coordinates.detach().cpu().numpy()
        array = np.asarray(coordinates, dtype=object)
    elif chs_info is None:
        raise ValueError(
            "LISA spatial attention needs coordinates of shape "
            "(n_chans, 3), or chs_info with a finite nonzero loc[:3] "
            "for every channel."
        )
    else:
        positions = []
        for channel in chs_info:
            if not isinstance(channel, Mapping) or "loc" not in channel:
                raise ValueError(
                    "LISA spatial attention needs chs_info with loc[:3] for every channel."
                )
            loc = np.asarray(channel["loc"], dtype=object)
            if loc.ndim != 1 or loc.size < 3:
                raise ValueError(
                    "LISA spatial attention needs chs_info with loc[:3] for every channel."
                )
            positions.append(loc[:3])
        array = np.asarray(positions, dtype=object)
    if array.shape != (n_chans, 3):
        raise ValueError(
            "coordinates must have shape (n_chans, 3) = "
            f"({n_chans}, 3), got {tuple(array.shape)}."
        )
    if not all(isinstance(value, Real) for value in array.flat):
        raise ValueError("coordinates must contain real numbers.")
    array = array.astype(np.float64)
    if not np.isfinite(array).all():
        raise ValueError("coordinates must be finite.")
    zero_rows = np.flatnonzero(np.all(array == 0, axis=1))
    if zero_rows.size:
        shown = zero_rows[:5].tolist()
        raise ValueError(
            f"coordinates rows {shown} are exactly (0, 0, 0). "
            "Their spherical direction is undefined."
        )
    return array


def _real_spherical_basis(coordinates: np.ndarray, n_harmonics: int) -> torch.Tensor:
    r"""Evaluate real spherical harmonics at the sensor positions.

    The basis functions are ordered by increasing degree
    :math:`\ell`, and within each degree by increasing order
    :math:`q`, from :math:`-\ell` to :math:`\ell`.

    The associated Legendre functions are evaluated using
    ``scipy.special.lpmv``. The normalization factors are
    computed using ``scipy.special.gammaln`` to avoid explicit
    factorial calculations. All computations are performed
    in float64 before conversion to the default PyTorch dtype.

    Parameters
    ----------
    coordinates : numpy.ndarray
        Cartesian sensor coordinates of shape :math:`(M, 3)`.
    n_harmonics : int
        Number of spherical-harmonic degrees :math:`L`,
        from :math:`0` to :math:`L-1`, yielding :math:`L^2`
        basis functions.

    Returns
    -------
    torch.Tensor
        Spherical-harmonic basis of shape :math:`(L^2, M)`,
        with one basis function per row and one sensor per
        column.
    """
    coordinates = np.asarray(coordinates, dtype=np.float64)
    horizontal = np.linalg.norm(coordinates[:, :2], axis=-1)
    theta = np.arctan2(horizontal, coordinates[:, 2])
    phi = np.arctan2(coordinates[:, 1], coordinates[:, 0])
    cosine = np.cos(theta)
    n_chans = coordinates.shape[0]
    values = np.zeros((n_harmonics**2, n_chans), dtype=np.float64)
    counter = -1
    for degree in range(n_harmonics):
        for order in range(-degree, degree + 1):
            counter += 1
            absolute = abs(order)
            log_scale = math.log(2 * degree + 1)
            log_scale -= math.log((2 if order == 0 else 1) * 2 * math.pi)
            log_scale += gammaln(degree - absolute + 1)
            log_scale -= gammaln(degree + absolute + 1)
            scale = math.exp(log_scale / 2.0)
            legendre = lpmv(absolute, degree, cosine)
            if order >= 0:
                azimuth = np.cos(order * phi)
            else:
                azimuth = np.sin(absolute * phi)
            values[counter] = scale * legendre * azimuth
    if not np.isfinite(values).all():
        raise ValueError(
            f"n_spatial_harmonics={n_harmonics} produced a non-finite spherical "
            "basis for these coordinates. The associated Legendre values "
            "overflowed."
        )
    basis = torch.tensor(values, dtype=torch.get_default_dtype())
    # Check finiteness after dtype conversion, except for meta tensors
    # that contain no numerical data.
    if not basis.is_meta and not torch.isfinite(basis).all():
        raise ValueError(
            f"n_spatial_harmonics={n_harmonics} produced a non-finite spherical "
            f"basis for these coordinates after conversion to {basis.dtype}."
        )
    return basis
