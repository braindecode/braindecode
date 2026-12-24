# Authors: Ilia Semenkov <iliasemenkov@gmail.com>
#
# Copyright (c) 2026, Ilia Semenkov
# License: BSD (3-clause)
#
# Based on https://github.com/ivsemenkov/LISA (BSD-3-Clause).
"""LISA: interpretable spatial-temporal model for EEG and MEG."""

from __future__ import annotations

import numpy as np
import torch
from scipy.signal import firwin
from scipy.special import gammaln, lpmv
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.modules import MeanLayer, Residual, SubjectLayers
from braindecode.modules.channels import _resolve


class LISA(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""LISA (Linear, Interpretable, Slim and Aware) from Semenkov et al. (2026).

    :bdg-success:`Convolution` :bdg-warning:`Interpretability` :bdg-dark-line:`Channel`

    .. versionadded:: 2.2

    LISA :footcite:`semenkov2026lisa` is a compact decoder with an affine front
    end: each branch has one spatial filter and one temporal kernel, which can
    be used to derive a spatial activation pattern (topography) and a frequency
    response, respectively. It was developed for
    contrastive MEG-to-audio retrieval during natural speech perception and
    builds on Défossez et al. (2023) :footcite:`defossez2023decoding`
    (:class:`BrainModule`): spherical harmonics of the 3D sensor positions
    replace the 2D Fourier spatial attention. This class follows the
    `authors' code <https://github.com/ivsemenkov/LISA/tree/6dfcf607bd30f9f4dea5ac07c7e65004e84ad9f7>`_
    and adds two window-level heads. The retrieval loss is not part of it.

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/lisa_arch.png
        :align: center
        :alt: LISA architecture
        :width: 800px

    Three spatial stages (attention, unmixing, subject projection) give
    :math:`K` branches, a depthwise convolution filters each branch in time, and
    a small dilated convolutional decoder combines the branches for the head.
    With :math:`M` sensors, :math:`J` virtual channels and :math:`T` samples,
    assuming spatial attention and unmixing are enabled::

        (N, M, T) -> spatial attention  -> (N, J, T)
                  -> unmixing           -> (N, J, T), or (N, K, T) without subjects
                  -> subject projection -> (N, K, T)
                  -> temporal filter    -> (N, K, T)    forward_interpretable
                  -> decoder            -> (N, K, T)
                  -> output head        -> (N, n_outputs), or (N, n_outputs, T')

    .. rubric:: Macro Components

    ``LISA.spatial_attention`` **3D spatial attention** (optional)
        *Operations.* The weight of sensor :math:`m`, at polar angle
        :math:`\theta_m` and azimuth :math:`\varphi_m`, in virtual channel
        :math:`j` is a softmax over the sensors of a learned combination of the
        real spherical harmonics :math:`Y_\ell^q` of degrees below :math:`L`:

        .. math::

            \mathbf{C}_j = \operatorname{softmax}_m \Big(
            \sum_{\ell=0}^{L-1} \sum_{q=-\ell}^{\ell}
            \gamma_j^{q,\ell} \, Y_\ell^q(\theta_m, \varphi_m) \Big),
            \qquad \mathbf{x}(t) \mapsto \mathbf{C}\mathbf{x}(t).

        *Role.* Puts the sensor geometry into the spatial weights. They do not
        depend on the signal, so the stage stays linear.

    ``LISA.unmixing`` **Unmixing** (optional)
        *Operations.* A 1x1 convolution,
        :math:`\mathbf{u}(t) = \mathbf{W}_u \mathbf{C}\mathbf{x}(t) + \mathbf{b}_u`.

        *Role.* The spatial transformation shared by all subjects. The attention
        maps are non-negative; the unmixing combines them with either sign.

    ``LISA.subject_projection`` **Subject projection** (with ``n_subjects``)
        *Operations.* One matrix :math:`\mathbf{W}_s` per subject, without bias
        (:class:`~braindecode.modules.SubjectLayers`):
        :math:`\mathbf{a}_s(t) = \mathbf{W}_s \mathbf{u}_s(t)`. Without a subject
        index, the mean of the matrices is applied.

        *Role.* Accounts for the differences between subjects while the rest of
        the network is shared. The mean is for subjects without a matrix.

    ``LISA.temporal_filter`` **Temporal filter**
        *Operations.* The spatial stages compose into one spatial filter per
        branch, :math:`\mathbf{W}^{(s)} = \mathbf{W}_s \mathbf{W}_u \mathbf{C}`,
        with bias :math:`\mathbf{b}^{(s)} = \mathbf{W}_s \mathbf{b}_u`. A
        depthwise convolution without bias then applies one kernel :math:`h_k`
        per branch, :math:`r_{s,k}(t) = (a_{s,k} \star h_k)(t)`, where
        :math:`\star` is the cross-correlation of :class:`torch.nn.Conv1d`.

        *Role.* Branches are not mixed here, so each one is described by a pair:
        its spatial filter and the frequency response of its kernel.

    ``LISA.decoder`` **Decoder**
        *Operations.* Each block has two stages of dilated convolution, residual
        sum, batch normalization and activation, then a third convolution from
        :math:`K` to :math:`2K` channels, a GLU and dropout. The first
        convolution of the first block has no residual sum. The first two
        convolutions of block :math:`b` take entries :math:`2b` and
        :math:`2b + 1` of ``decoder_dilations``, which is cycled.

        *Role.* Nonlinear interactions between the branches over a long temporal
        context, without downsampling.

    ``LISA.final_layer`` **Output head**
        *Operations.* ``"mean"``: average over time and a linear layer.
        ``"flatten"``: a linear layer on all the :math:`K T` values.
        ``"sequence"``: activation, strided convolution and batch normalization
        (the authors' ``single_conv`` head), of length
        :math:`T' = \lfloor (T - \mathrm{kernel}) / \mathrm{stride} \rfloor + 1`.
        The authors pad this convolution by one sample when the stride is not 2.

        *Role.* ``"mean"`` is the smallest head and takes windows of any length;
        ``"flatten"`` keeps the time course and needs a fixed length;
        ``"sequence"`` is the time-resolved head of the retrieval task.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** one kernel per branch, then the dilated decoder.
    - **Spatial:** one filter over the sensors per branch and subject,
      parameterized by the sensor positions.
    - **Spectral:** each branch has its own frequency response, learned freely or
      from the band-pass filters of ``temporal_filter_bands``.

    .. rubric:: Additional Mechanisms

    - **Interpretation:** :meth:`interpretable_filters` returns the filters of
      each branch, and :meth:`forward_interpretable` the branch signals. With the
      data covariance, a spatial filter gives an activation pattern
      :footcite:`HaufeEtAl2014`, which can be plotted or localized.
    - **Sensor positions:** ``chs_info[i]["loc"][:3]``, else the ``standard_1005``
      position of an EEG channel name; a channel with neither is refused. Only
      the direction from the origin is used and positions are not recentered:
      the origin should be near the center of the sphere that fits the scalp.
    - **Published configuration:** at 100 Hz, with 208 sensors in ``info["chs"]``
      and 768 audio features, 486,619 parameters. ``temporal_kernel_size=151``
      gave a better retrieval in the paper and is the default here.

      .. code-block:: python

          model = LISA(
              n_outputs=768,
              chs_info=info["chs"],
              n_times=300,
              n_subjects=27,
              temporal_kernel_size=15,
              output_mode="sequence",
          )

    Parameters
    ----------
    n_branches : int, default=25
        Number of branches :math:`K`, also the width of the decoder
        (``n_channels_unmix`` and ``n_channels_block`` in the authors' code).
    use_spatial_attention : bool, default=True
        Apply the spatial attention. Without it, no sensor position is needed.
    n_spatial_channels : int, default=270
        Number of virtual channels :math:`J` (``n_channels_attention``). Also the
        output width of the unmixing when ``n_subjects`` is set.
    n_spatial_harmonics : int, default=24
        Number of degrees :math:`L`, which gives :math:`L^2` harmonics.
    use_unmixing : bool, default=True
        Apply the unmixing. With neither unmixing nor subjects, the number of
        channels that reaches the temporal filter must equal ``n_branches``.
    n_subjects : int or None, default=None
        Number of subjects with their own projection. ``None`` removes the stage.
    temporal_kernel_size : int, default=151
        Length of the temporal kernels in samples: 1.5 s at the 100 Hz of the
        paper. Scale it with the sampling rate.
    temporal_filter_bands : list of (float, float) or None, default=None
        Band-pass edges in Hz that initialize the temporal kernels
        (:func:`scipy.signal.firwin`), cycled over the branches; needs ``sfreq``.
        ``None`` keeps the random initialization. The kernels stay trainable;
        ``model.temporal_filter.requires_grad_(False)`` freezes them.
    n_decoder_blocks : int, default=2
        Number of decoder blocks. ``0`` removes the decoder.
    decoder_kernel_size : int, default=3
        Kernel size of the decoder convolutions, in samples.
    decoder_dilations : tuple of int, default=(1, 2, 4, 8, 16)
        Dilations of the first two convolutions of the blocks, in turn.
    decoder_glu_dilation : int, default=2
        Dilation of the convolution before each GLU.
    activation : type of nn.Module, default=nn.GELU
        Activation of the decoder and of the sequence head.
    drop_prob : float, default=0.0
        Dropout after each GLU. The paper uses none.
    output_mode : {"mean", "flatten", "sequence"}, default="mean"
        Output head, see ``LISA.final_layer`` above.
    sequence_head_kernel_size : int, default=3
        Kernel size of the ``"sequence"`` head.
    sequence_head_stride : int, default=2
        Stride of the ``"sequence"`` head (``head_stride``).

    References
    ----------
    .. footbibliography::
    """

    # The "flatten" head makes an instance "fixed", the "sequence" head "dense".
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
        n_branches: int = 25,
        use_spatial_attention: bool = True,
        n_spatial_channels: int = 270,
        n_spatial_harmonics: int = 24,
        use_unmixing: bool = True,
        n_subjects: int | None = None,
        temporal_kernel_size: int = 151,
        temporal_filter_bands: list[tuple[float, float]] | None = None,
        n_decoder_blocks: int = 2,
        decoder_kernel_size: int = 3,
        decoder_dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        decoder_glu_dilation: int = 2,
        activation: type[nn.Module] = nn.GELU,
        drop_prob: float = 0.0,
        output_mode: str = "mean",
        sequence_head_kernel_size: int = 3,
        sequence_head_stride: int = 2,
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

        for name, value, minimum in (
            ("n_branches", n_branches, 1),
            ("n_spatial_channels", n_spatial_channels, 1),
            ("n_spatial_harmonics", n_spatial_harmonics, 1),
            ("n_subjects", 1 if n_subjects is None else n_subjects, 1),
            ("temporal_kernel_size", temporal_kernel_size, 1),
            ("n_decoder_blocks", n_decoder_blocks, 0),
            ("decoder_kernel_size", decoder_kernel_size, 1),
            ("decoder_dilations", min(decoder_dilations, default=0), 1),
            ("decoder_glu_dilation", decoder_glu_dilation, 1),
            ("sequence_head_kernel_size", sequence_head_kernel_size, 1),
            ("sequence_head_stride", sequence_head_stride, 1),
        ):
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}, got {value}.")
        time_axes = {"mean": "free", "flatten": "fixed", "sequence": "dense"}
        if output_mode not in time_axes:
            raise ValueError(
                f"output_mode must be one of {list(time_axes)}, got {output_mode!r}."
            )
        bands = temporal_filter_bands
        if bands is not None and (
            not 0 < len(bands) <= n_branches
            or any(len(band) != 2 or None in band for band in bands)
        ):
            raise ValueError(
                f"temporal_filter_bands must be 1 to n_branches={n_branches} "
                f"(low, high) pairs in Hz, got {bands}."
            )

        self.n_branches = n_branches
        self.use_unmixing = use_unmixing
        self.use_spatial_attention = use_spatial_attention
        self.temporal_filter_bands = temporal_filter_bands
        self.activation = activation
        self.output_mode = output_mode
        self.sequence_head_kernel_size = sequence_head_kernel_size
        self.sequence_head_stride = sequence_head_stride

        width = self.n_chans
        self.spatial_attention: nn.Module = nn.Identity()
        if use_spatial_attention:
            _, positions, *_ = _resolve(self.chs_info)
            self.spatial_attention = _SphericalAttention(
                positions, n_spatial_channels, n_spatial_harmonics
            )
            width = n_spatial_channels
        self.unmixing: nn.Module = nn.Identity()
        if use_unmixing:
            out = n_branches if n_subjects is None else n_spatial_channels
            self.unmixing = nn.Conv1d(width, out, kernel_size=1)
            width = out
        self.subject_projection = None
        if n_subjects is not None:
            self.subject_projection = SubjectLayers(width, n_branches, n_subjects)
            width = n_branches
        if width != n_branches:
            raise ValueError(
                f"{width} channels reach the temporal filter, which must equal "
                f"n_branches={n_branches} without unmixing and n_subjects."
            )
        self.temporal_filter = nn.Conv1d(
            n_branches,
            n_branches,
            temporal_kernel_size,
            padding="same",
            groups=n_branches,
            bias=False,
        )

        # Entries 2b and 2b + 1 of the cycled dilations go to block b.
        self.decoder = nn.Sequential(
            *(
                _decoder_block(
                    n_branches,
                    decoder_kernel_size,
                    dilations=(
                        decoder_dilations[2 * b % len(decoder_dilations)],
                        decoder_dilations[(2 * b + 1) % len(decoder_dilations)],
                        decoder_glu_dilation,
                    ),
                    first_residual=b > 0,
                    activation=activation,
                    drop_prob=drop_prob,
                )
                for b in range(n_decoder_blocks)
            )
        )

        self._time_axis = time_axes[output_mode]
        sequence = output_mode == "sequence"
        self._min_n_times = sequence_head_kernel_size if sequence else 1
        self._check_declared_n_times()
        self.final_layer = self._make_head(self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Initialization of the authors, over the PyTorch one of the layers."""
        if self.use_spatial_attention:
            coefficients = self.spatial_attention.coefficients
            n_chans = self.spatial_attention.harmonics.shape[1]
            nn.init.normal_(coefficients, std=2 / (n_chans + coefficients.shape[0]))
        if self.subject_projection is not None:
            # Each matrix as a PyTorch layer with n_in inputs, as the authors do.
            bound = self.subject_projection.weights.shape[1] ** -0.5
            nn.init.uniform_(self.subject_projection.weights, -bound, bound)
        if self.temporal_filter_bands is not None:
            weight = self.temporal_filter.weight  # (K, 1, kernel)
            # firwin refuses edges outside (0, sfreq / 2) or not increasing.
            kernels = [
                firwin(weight.shape[-1], band, pass_zero="bandpass", fs=self.sfreq)
                for band in self.temporal_filter_bands
            ]
            # It accepts NaN, which would make every output NaN.
            if not np.isfinite(kernels).all():
                raise ValueError(
                    "temporal_filter_bands and sfreq must be finite, got "
                    f"{self.temporal_filter_bands} and {self.sfreq}."
                )
            with torch.no_grad():
                for branch in range(self.n_branches):
                    kernel = torch.as_tensor(kernels[branch % len(kernels)])
                    weight[branch, 0].copy_(kernel)

    def _make_head(self, n_outputs: int) -> nn.Sequential:
        """Output head: (N, K, T) -> (N, n_outputs) or (N, n_outputs, T')."""
        if self.output_mode == "mean":
            return nn.Sequential(
                MeanLayer(dim=-1, keepdim=False),
                nn.Linear(self.n_branches, n_outputs),
            )
        if self.output_mode == "flatten":
            return nn.Sequential(
                nn.Flatten(), nn.Linear(self.n_branches * self.n_times, n_outputs)
            )
        return nn.Sequential(
            self.activation(),
            nn.Conv1d(
                self.n_branches,
                n_outputs,
                self.sequence_head_kernel_size,
                stride=self.sequence_head_stride,
            ),
            nn.BatchNorm1d(n_outputs),
        )

    def reset_head(self, n_outputs: int) -> None:
        """Replace the output head by a new one with ``n_outputs`` outputs.

        Parameters
        ----------
        n_outputs : int
            Number of outputs of the new head.
        """
        self._set_n_outputs(n_outputs)
        self.final_layer = self._make_head(self.n_outputs)

    def forward(
        self, x: torch.Tensor, subject_index: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Decode a batch of windows.

        Parameters
        ----------
        x : torch.Tensor
            Signals of shape ``(N, n_chans, n_times)``.
        subject_index : torch.Tensor or None
            Subject index of each window in ``[0, n_subjects)``, ``torch.long``
            of shape ``(N,)``. ``None`` applies the mean of the subject matrices
            when subject projection is enabled. Otherwise, it must be ``None``.

        Returns
        -------
        torch.Tensor
            ``(N, n_outputs)``, or ``(N, n_outputs, T')`` for the sequence head.
        """
        # Interpretable front end, one signal per branch: (N, K, T).
        x = self.forward_interpretable(x, subject_index)
        # Nonlinear decoder: (N, K, T).
        x = self.decoder(x)
        # Output head: (N, n_outputs) or (N, n_outputs, T').
        return self.final_layer(x)

    def forward_interpretable(
        self, x: torch.Tensor, subject_index: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Branch signals, before the nonlinear decoder.

        Parameters
        ----------
        x : torch.Tensor
            Signals of shape ``(N, n_chans, n_times)``.
        subject_index : torch.Tensor or None
            As in :meth:`forward`.

        Returns
        -------
        torch.Tensor
            Branch signals of shape ``(N, n_branches, n_times)``.
        """
        # Virtual channels from the sensor positions: (N, J, T).
        x = self.spatial_attention(x)
        # Spatial transformation shared by the subjects: (N, J or K, T).
        x = self.unmixing(x)
        # Projection of each subject, or their mean, on the branches: (N, K, T).
        if self.subject_projection is None:
            if subject_index is not None:
                raise ValueError("subject_index needs a model built with n_subjects.")
        elif subject_index is None:
            x = self.subject_projection.weights.mean(0).t() @ x
        else:
            x = self.subject_projection(x, subject_index)
        # One temporal kernel per branch: (N, K, T).
        return self.temporal_filter(x)

    @torch.no_grad()
    def interpretable_filters(self) -> dict[str, torch.Tensor | None]:
        """Spatial and temporal filters of the branches, as detached copies.

        Returns
        -------
        dict
            - ``spatial_filters``: the composed spatial stages,
              ``(n_branches, n_chans)``, or ``(n_subjects, n_branches, n_chans)``
              with ``n_subjects``; their mean over subjects is the filter applied
              without a subject index.
            - ``spatial_bias``: ``(n_branches,)`` or ``(n_subjects, n_branches)``;
              ``None`` without unmixing.
            - ``temporal_filters``: ``(n_branches, temporal_kernel_size)``.
        """
        kernels = self.temporal_filter.weight.squeeze(1).clone()  # (K, kernel)
        spatial = torch.eye(self.n_chans, dtype=kernels.dtype, device=kernels.device)
        bias = None
        if self.use_spatial_attention:
            spatial = self.spatial_attention.attention_weights()  # (J, M)
        if self.use_unmixing:
            spatial = self.unmixing.weight.squeeze(-1) @ spatial  # (J or K, M)
            bias = self.unmixing.bias.clone()
        if self.subject_projection is not None:
            subjects = self.subject_projection.weights.transpose(1, 2)  # (S, K, J)
            spatial = subjects @ spatial  # (S, K, M)
            bias = None if bias is None else subjects @ bias  # (S, K)
        return {
            "spatial_filters": spatial,
            "spatial_bias": bias,
            "temporal_filters": kernels,
        }


class _SphericalAttention(nn.Module):
    """Spatial attention computed from the direction of each sensor.

    Learned coefficients ``(J, L**2)`` times the harmonics ``(L**2, M)``, softmax
    over the ``M`` sensors, then the same ``(J, M)`` matrix at every time point:
    ``(N, M, T) -> (N, J, T)``. ``ChannelMerger`` uses 2D Fourier features of the
    positions instead.
    """

    def __init__(self, positions: np.ndarray, n_out: int, n_degrees: int) -> None:
        super().__init__()
        if not np.isfinite(positions).all():
            raise ValueError(
                "The spatial attention needs a position for every channel: set "
                "chs_info[i]['loc'][:3], or use_spatial_attention=False."
            )
        harmonics = _real_spherical_harmonics(positions, n_degrees)
        if not np.isfinite(harmonics).all():
            raise ValueError(
                f"The spherical harmonics overflow with n_spatial_harmonics={n_degrees}."
            )
        self.register_buffer(
            "harmonics", torch.tensor(harmonics, dtype=torch.get_default_dtype())
        )
        self.coefficients = nn.Parameter(torch.zeros(n_out, n_degrees**2))

    def attention_weights(self) -> torch.Tensor:
        """Weight of each sensor in each virtual channel, ``(J, M)``."""
        return torch.softmax(self.coefficients @ self.harmonics, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Weighted sums of the sensors: (J, M) @ (N, M, T) -> (N, J, T).
        return self.attention_weights() @ x


def _real_spherical_harmonics(positions: np.ndarray, n_degrees: int) -> np.ndarray:
    """Real spherical harmonics ``(n_degrees**2, M)`` at ``positions`` ``(M, 3)``.

    Ordered by degree ``l``, then by order ``q`` from ``-l`` to ``l`` (sine for
    ``q < 0``, cosine for ``q >= 0``), with the Condon-Shortley phase.
    ``scipy.special.sph_harm_y`` needs scipy 1.15, above the 1.14 of MNE.
    """
    x, y, z = positions.T
    cos_polar = np.cos(np.arctan2(np.hypot(x, y), z))
    azimuth = np.arctan2(y, x)
    degree = np.repeat(np.arange(n_degrees), 2 * np.arange(n_degrees) + 1)[:, None]
    signed = np.arange(n_degrees**2)[:, None] - degree * (degree + 1)
    order = np.abs(signed)
    # sqrt((2l + 1) / 4pi * (l - |q|)! / (l + |q|)!), times sqrt(2) for q != 0
    scale = np.sqrt((2 * degree + 1) / (4 * np.pi) * np.where(order == 0, 1, 2))
    scale = scale * np.exp(
        (gammaln(degree - order + 1) - gammaln(degree + order + 1)) / 2
    )
    angular = np.where(signed < 0, np.sin(order * azimuth), np.cos(order * azimuth))
    return scale * lpmv(order, degree, cos_polar) * angular


def _decoder_block(
    width: int,
    kernel_size: int,
    *,
    dilations: tuple[int, int, int],
    first_residual: bool,
    activation: type[nn.Module],
    drop_prob: float,
) -> nn.Sequential:
    """Decoder block, ``(N, width, T)`` to ``(N, width, T)``.

    Two stages of dilated convolution, residual sum, batch normalization and
    activation, then a convolution to twice the width, a GLU and dropout.
    """

    def conv(out: int, dilation: int) -> nn.Conv1d:
        return nn.Conv1d(width, out, kernel_size, dilation=dilation, padding="same")

    first = conv(width, dilations[0])
    return nn.Sequential(
        # First stage: (N, width, T).
        Residual(first) if first_residual else first,
        nn.BatchNorm1d(width),
        activation(),
        # Second stage: (N, width, T).
        Residual(conv(width, dilations[1])),
        nn.BatchNorm1d(width),
        activation(),
        # Values and gates, (N, 2 * width, T), then the GLU: (N, width, T).
        conv(2 * width, dilations[2]),
        nn.GLU(dim=1),
        nn.Dropout(drop_prob),
    )
