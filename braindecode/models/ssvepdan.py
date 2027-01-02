# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""SSVEP-DAN cross-domain data alignment network for SSVEP-based BCIs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Annotated, Literal

import torch
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    check_bounds,
    check_n_chans,
)
from braindecode.modules import FilterBankLayer


class SSVEPDAN(EEGModuleMixin, nn.Module):
    r"""SSVEPDAN from Chen et al (2024) [chen2024ssvepdan]_.

    :bdg-success:`Convolution` :bdg-primary:`Filterbank`

    :Application: SSVEP
    :Modality: EEG
    :Task: Classification
    :Sampling rate: 250 Hz
    :Inputs: n_chans, n_outputs, n_times

    .. figure:: ../_static/model/ssvepdan_arch.png
       :align: center
       :alt: SSVEPDAN Architecture
       :width: 100%

       Cross-domain spatial-filter encoder, batch normalization, optional
       temporal filtering, and pointwise nonlinear channel-reconstruction
       decoder per sub-band, followed by a linear classification readout.

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of **SSVEP-DAN** (*Cross-Domain Data
    Alignment Network for SSVEP-Based Brain-Computer Interfaces*) from Chen et
    al. (2024) [chen2024ssvepdan]_. SSVEP-DAN learns a lightweight spatial
    encoder and nonlinear pointwise channel decoder that aligns source-domain
    SSVEP trials (across subjects, sessions, or wet/dry headsets) into a target
    channel space, optionally across multiple SSVEP harmonic sub-bands, and
    pairs the aligned representation with a linear decoding head for end-to-end
    classification or regression in Braindecode.

    .. rubric:: Architecture Overview

    Each sub-band EEG window :math:`X_m \in \mathbb{R}^{B \times 1 \times C
    \times T}` (batch size :math:`B`, :math:`C` EEG channels, :math:`T` time
    samples, sub-band index :math:`m \in \{1, \dots, M\}`) passes through an
    independent alignment module that compresses the :math:`C` electrodes into
    :math:`F` latent spatial components, normalizes across the latent
    spatio-temporal map, optionally applies a same-length temporal convolution,
    and reconstructs all :math:`C` target-domain channels via a two-layer
    pointwise MLP. Flattening the :math:`M` aligned sub-band waveforms feeds
    ``final_layer``:

    .. code-block:: text

        x                                         (B, C, T)
        -> optional FilterBankLayer (or unsqueeze) (B, M, C, T)
        -> per-band spatial_conv (C, 1)           (B, F, 1, T)
        -> permute -> spatial_bn (BN2d(1))        (B, 1, F, T)
        -> optional temporal_conv + BN2d(1)       (B, 1, F, T)
        -> permute -> decoder (F -> D -> C)       (B, 1, T, C)
        -> permute -> aligned sub-bands           (B, M, C, T)
        -> flatten -> drop -> final_layer         (B, n_outputs)

    On the Tsinghua Benchmark setup (8 parieto-occipital channels, 1.5 s at
    250 Hz, ``n_times=375``, ``n_outputs=40``) with defaults ``F = 8`` and
    ``D = 64``, each single-band alignment network contains ``1,170``
    parameters, matching the reference ``DANet``.

    .. rubric:: Macro Components

    - ``SSVEPDAN.filter_bank`` **(Optional multi-subband filter bank)**

      *Operations.* When ``band_filters`` is specified, instantiates
      :class:`~braindecode.modules.FilterBankLayer` with the requested
      ``(low_freq, high_freq)`` passbands and ``filter_method`` (``"fir"`` or
      ``"iir"``), decomposing ``(B, C, T)`` into ``(B, M, C, T)``. Absent
      (``None``) when ``band_filters=None`` (single-band mode, ``M = 1``).

      *Role.* Separates fundamental and harmonic SSVEP responses into parallel
      sub-bands so each sub-band learns its own cross-domain alignment map,
      mirroring the 5-band Benchmark and 3-band Wearable pipelines in
      [chen2024ssvepdan]_.

    - ``SSVEPDAN.aligners`` **(Per-subband cross-domain alignment networks)**

      *Operations.* A :class:`torch.nn.ModuleList` of ``M`` independent
      ``_SubbandAligner`` modules. For sub-band input
      :math:`\tilde{X}_m \in \mathbb{R}^{B \times 1 \times C \times T}`, each
      aligner computes:

      .. math::

          H_m = \operatorname{BN}_1\!\left(
              \operatorname{permute}_{0,2,1,3}\!\left(
                  W_{\mathrm{sp},m} * \tilde{X}_m + b_{\mathrm{sp},m}
              \right)
          \right) \in \mathbb{R}^{B \times 1 \times F \times T},

      optionally applies a same-padded temporal convolution
      ``Conv2d(1, 1, (1, temporal_kernel_size)) -> BatchNorm2d(1)``, transposes
      to :math:`(B, 1, T, F)`, and reconstructs the :math:`C` target channels
      at every time step:

      .. math::

          \hat{X}_m = \operatorname{permute}_{0,1,3,2}\!\left(
              W_{2,m}\, \operatorname{Dropout}\!\left(
                  \phi\!\left(W_{1,m} H_m^\top + b_{1,m}\right)
              \right) + b_{2,m}
          \right) \in \mathbb{R}^{B \times 1 \times C \times T}.

      *Role.* Projects source-domain scalp topographies into a normalized
      latent space and nonlinearly reconstructs target-domain waveforms while
      preserving stimulus-locked phase and frequency structure.

    - ``SSVEPDAN.flatten``, ``SSVEPDAN.drop``, and ``SSVEPDAN.final_layer``
      **(Linear decoding readout)**

      *Operations.* Flattens the ``(B, M, C, T)`` aligned waveforms to
      ``(B, M * C * T)``, applies dropout (``drop_prob``), and maps to
      ``n_outputs`` raw logits via :class:`torch.nn.Linear`.

      *Role.* Enables end-to-end supervised classification or regression inside
      Braindecode while exposing the aligned waveforms directly through
      :meth:`align`.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** The canonical alignment network operates pointwise along
      time so stimulus-locked SSVEP phase is preserved without temporal
      smearing; setting ``temporal_kernel_size`` adds the paper's optional
      same-padded temporal convolution ablation (``DANet_temporoal``).
    - **Spatial:** Each sub-band encoder learns ``n_filters_spat`` full-montage
      spatial filters of kernel ``(n_chans, 1)``, and the pointwise decoder
      reconstructs all ``n_chans`` electrodes from the normalized latent
      components.
    - **Spectral:** When ``band_filters`` is provided,
      :class:`~braindecode.modules.FilterBankLayer` extracts harmonic SSVEP
      sub-bands prior to per-band alignment; when ``band_filters=None``,
      spectral filtering is expected upstream (matching the single-band
      ``DANet`` interface).

    .. rubric:: Additional Mechanisms

    - **Waveform alignment API:** Calling :meth:`align` runs only the
      cross-domain alignment stage and returns aligned EEG waveforms of shape
      ``(B, n_chans, n_times)`` in single-band mode (or
      ``(B, n_bands, n_chans, n_times)`` in multi-band mode, and
      ``(B, n_bands, n_chans, n_times)`` when given pre-filtered 4-D sub-band
      tensors). This supports MSE source-to-target alignment training and
      downstream TRCA decoding as in [chen2024ssvepdan]_.
    - **Equivalence with the reference implementation:** With default
      ``band_filters=None``, ``temporal_kernel_size=None``, ``drop_prob=0.0``,
      and ``activation=nn.Tanh``, :meth:`align` matches the reference
      ``DANet`` forward pass and parameter gradients to machine precision in
      float64. Setting ``activation=nn.Identity`` reproduces the reference
      ``DANet_linear`` ablation, and setting ``temporal_kernel_size=250``
      reproduces ``DANet_temporoal``. The paper's two-stage MSE alignment
      training loop and TRCA classifier are not part of this module.
    - **Input requirements and channel handling:** Fixed ``(n_chans, 1)``
      spatial kernels and linear readout require the exact ``n_chans`` and
      ``n_times`` specified at construction; ``ch_mask`` is not accepted.
      Specifying ``band_filters`` additionally requires ``sfreq``.

    Parameters
    ----------
    n_filters_spat : int, default=8
        Number of spatial convolutional filters :math:`F` in each sub-band
        encoder (``fc_in`` in the reference ``DANet``).
    latent_dim : int, default=64
        Hidden width :math:`D` of the pointwise channel-reconstruction decoder
        (``latsize`` in the reference ``DANet``).
    temporal_kernel_size : int or None, default=None
        Optional kernel length in samples of a same-padded temporal 2-D
        convolution ``(1, temporal_kernel_size)`` and batch normalization
        inserted after ``spatial_bn``. ``None`` builds the canonical ``DANet``;
        setting e.g. ``250`` (1 s at 250 Hz) builds the paper's
        ``DANet_temporoal`` ablation.
    band_filters : sequence of tuple of (float, float) or None, default=None
        Optional frequency passbands ``(low_freq, high_freq)`` in Hz for
        multi-subband decomposition via
        :class:`~braindecode.modules.FilterBankLayer` (requires ``sfreq``).
        When ``None``, a single alignment network operates directly on the
        3-D input tensor.
    filter_method : {"fir", "iir"}, default="fir"
        Filter design method passed to
        :class:`~braindecode.modules.FilterBankLayer` when ``band_filters`` is
        provided.
    bn_eps : float, default=1e-5
        Numerical stability epsilon passed to :class:`torch.nn.BatchNorm2d`.
    bn_momentum : float, default=0.1
        Running-statistics momentum passed to :class:`torch.nn.BatchNorm2d`.
    drop_prob : float, default=0.0
        Dropout probability applied inside the decoder after ``activation`` and
        before ``final_layer``. Default ``0.0`` matches the dropout-free
        reference ``DANet``.
    activation : type[nn.Module], default=nn.Tanh
        Activation class instantiated in the pointwise decoder
        (``nn.Tanh`` in the reference ``DANet``; ``nn.Identity`` for
        ``DANet_linear``).

    References
    ----------
    .. [chen2024ssvepdan] Chen, S.-Y., Chang, C.-M., Chiang, K.-J., & Wei,
       C.-S. (2024). SSVEP-DAN: Cross-Domain Data Alignment for SSVEP-Based
       Brain-Computer Interfaces. IEEE Transactions on Neural Systems and
       Rehabilitation Engineering, 32, 2027-2037.
       https://doi.org/10.1109/TNSRE.2024.3404432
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
        n_filters_spat: PositiveInt = 8,
        latent_dim: PositiveInt = 64,
        temporal_kernel_size: PositiveInt | None = None,
        band_filters: Sequence[tuple[float, float]] | None = None,
        filter_method: Literal["fir", "iir"] = "fir",
        bn_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        bn_momentum: Annotated[Probability, Field(allow_inf_nan=False)] = 0.1,
        drop_prob: Probability = 0.0,
        activation: type[nn.Module] = nn.Tanh,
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

        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )
        if temporal_kernel_size is not None:
            check_bounds(
                temporal_kernel_size=temporal_kernel_size,
                n_times=self.n_times,
            )

        parsed_bands: tuple[tuple[float, float], ...] | None = None
        if band_filters is not None:
            if isinstance(band_filters, (str, bytes)) or len(band_filters) == 0:
                raise ValueError(
                    "band_filters must be a non-empty sequence of (low, high) Hz pairs."
                )
            nyquist = self.sfreq / 2.0
            validated: list[tuple[float, float]] = []
            for band in band_filters:
                if isinstance(band, (str, bytes)) or len(band) != 2:
                    raise ValueError(
                        f"Each band_filters entry must be a (low, high) pair, got {band!r}."
                    )
                low, high = float(band[0]), float(band[1])
                if (
                    not (math.isfinite(low) and math.isfinite(high))
                    or low <= 0.0
                    or low >= high
                    or high >= nyquist
                ):
                    raise ValueError(
                        f"Each band (low, high) must satisfy 0 < low < high < sfreq/2 "
                        f"({nyquist}), got ({low}, {high})."
                    )
                validated.append((low, high))
            parsed_bands = tuple(validated)

        self.n_filters_spat = int(n_filters_spat)
        self.latent_dim = int(latent_dim)
        self.temporal_kernel_size = (
            int(temporal_kernel_size) if temporal_kernel_size is not None else None
        )
        self.band_filters = parsed_bands
        self.filter_method = filter_method
        self.bn_eps = float(bn_eps)
        self.bn_momentum = float(bn_momentum)
        self.drop_prob = float(drop_prob)
        self.activation = activation

        if self.band_filters is not None:
            self.filter_bank: nn.Module | None = FilterBankLayer(
                n_chans=self.n_chans,
                sfreq=self.sfreq,
                band_filters=list(self.band_filters),
                method=self.filter_method,
                verbose=False,
            )
            self.n_bands = len(self.band_filters)
        else:
            self.filter_bank = None
            self.n_bands = 1

        self.aligners = nn.ModuleList(
            [
                _SubbandAligner(
                    n_chans=self.n_chans,
                    n_filters_spat=self.n_filters_spat,
                    latent_dim=self.latent_dim,
                    temporal_kernel_size=self.temporal_kernel_size,
                    bn_eps=self.bn_eps,
                    bn_momentum=self.bn_momentum,
                    drop_prob=self.drop_prob,
                    activation=self.activation,
                )
                for _ in range(self.n_bands)
            ]
        )

        # Closed-form flattened feature dimension across all aligned sub-bands.
        n_features = self.n_bands * self.n_chans * self.n_times
        self.flatten = nn.Flatten(start_dim=1)
        self.drop = nn.Dropout(self.drop_prob)
        self.final_layer = nn.Linear(n_features, self.n_outputs)

    def _align_bands(self, x: torch.Tensor) -> torch.Tensor:
        """Align 3-D EEG input into ``(batch, n_bands, n_chans, n_times)``."""
        if self.filter_bank is not None:
            # Decompose raw EEG into harmonic sub-bands -> (batch, n_bands, n_chans, n_times)
            x_bands = self.filter_bank(x)
        else:
            # Single-band 4-D layout -> (batch, 1, n_chans, n_times)
            x_bands = x.unsqueeze(1)

        aligned_bands: list[torch.Tensor] = []
        for idx, aligner in enumerate(self.aligners):
            # Align each sub-band independently -> (batch, 1, n_chans, n_times)
            band_in = x_bands[:, idx : idx + 1, :, :]
            aligned_bands.append(aligner(band_in))
        # Concatenate aligned sub-bands -> (batch, n_bands, n_chans, n_times)
        return torch.cat(aligned_bands, dim=1)

    @_disable_batch_norm_training_if_batch_size_one
    def align(self, x: torch.Tensor) -> torch.Tensor:
        """Align source-domain EEG waveforms into the target channel space.

        Parameters
        ----------
        x : torch.Tensor
            Either 3-D raw/single-band EEG ``(batch, n_chans, n_times)`` or
            pre-filtered 4-D sub-band EEG
            ``(batch, n_bands, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Aligned EEG waveforms of shape ``(batch, n_chans, n_times)`` for
            3-D single-band input, or ``(batch, n_bands, n_chans, n_times)``
            for multi-band or 4-D input.
        """
        if x.ndim == 3:
            check_n_chans(x, self.n_chans, "SSVEPDAN")
            # Run filterbank (if configured) and per-band aligners -> (batch, n_bands, C, T)
            aligned = self._align_bands(x)
            return aligned.squeeze(1) if self.n_bands == 1 else aligned
        if x.ndim == 4:
            if x.shape[1] != self.n_bands:
                raise ValueError(
                    f"Expected {self.n_bands} sub-bands in 4-D input, got {x.shape[1]}."
                )
            if x.shape[2] != self.n_chans:
                raise ValueError(
                    f"SSVEPDAN expects {self.n_chans} channels in 4-D input, got {x.shape[2]}."
                )
            aligned_bands: list[torch.Tensor] = []
            for idx, aligner in enumerate(self.aligners):
                # Align pre-filtered sub-band idx -> (batch, 1, n_chans, n_times)
                aligned_bands.append(aligner(x[:, idx : idx + 1, :, :]))
            return torch.cat(aligned_bands, dim=1)
        raise ValueError(f"SSVEPDAN.align expects 3-D or 4-D input, got ndim={x.ndim}.")

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Align and classify multi-channel EEG windows.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Class logits of shape ``(batch, n_outputs)``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"SSVEPDAN expects 3-D input (batch, n_chans, n_times), got ndim={x.ndim}."
            )
        check_n_chans(x, self.n_chans, "SSVEPDAN")
        # Cross-domain sub-band spatial alignment -> (batch, n_bands, n_chans, n_times)
        aligned = self._align_bands(x)
        # Flatten aligned waveforms and apply readout dropout -> (batch, n_bands * n_chans * n_times)
        features = self.drop(self.flatten(aligned))
        # Linear classification readout -> (batch, n_outputs)
        return self.final_layer(features)


class _SubbandAligner(nn.Module):
    """Single-subband cross-domain alignment network (``DANet``).

    Steps: spatial ``Conv2d(1, n_filters_spat, (n_chans, 1))`` -> permute to
    ``(batch, 1, n_filters_spat, n_times)`` -> ``BatchNorm2d(1)`` -> optional
    same-padded temporal ``Conv2d(1, 1, (1, temporal_kernel_size))`` +
    ``BatchNorm2d(1)`` -> permute to ``(batch, 1, n_times, n_filters_spat)`` ->
    pointwise ``Linear -> activation -> Dropout -> Linear`` channel decoder ->
    permute to ``(batch, 1, n_chans, n_times)``.
    Input shape: ``(batch, 1, n_chans, n_times)``.
    Output shape: ``(batch, 1, n_chans, n_times)``.
    """

    def __init__(
        self,
        n_chans: int,
        n_filters_spat: int,
        latent_dim: int,
        temporal_kernel_size: int | None,
        bn_eps: float,
        bn_momentum: float,
        drop_prob: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.spatial_conv = nn.Conv2d(
            in_channels=1,
            out_channels=n_filters_spat,
            kernel_size=(n_chans, 1),
            padding=0,
        )
        self.spatial_bn = nn.BatchNorm2d(1, eps=bn_eps, momentum=bn_momentum)
        if temporal_kernel_size is not None:
            self.temporal_conv: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels=1,
                    out_channels=1,
                    kernel_size=(1, temporal_kernel_size),
                    padding="same",
                ),
                nn.BatchNorm2d(1, eps=bn_eps, momentum=bn_momentum),
            )
        else:
            self.temporal_conv = nn.Identity()
        self.decoder = nn.Sequential(
            nn.Linear(n_filters_spat, latent_dim),
            activation(),
            nn.Dropout(drop_prob),
            nn.Linear(latent_dim, n_chans),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Spatial filtering across electrodes -> (batch, n_filters_spat, 1, n_times)
        h = self.spatial_conv(x)
        # Transpose singleton spatial dim into BN channel dim -> (batch, 1, n_filters_spat, n_times)
        h = self.spatial_bn(h.permute(0, 2, 1, 3))
        # Optional temporal convolution + BN (Identity in canonical DANet) -> (batch, 1, n_filters_spat, n_times)
        h = self.temporal_conv(h)
        # Move spatial components last for pointwise nonlinear channel decoding -> (batch, 1, n_times, n_chans)
        decoded = self.decoder(h.permute(0, 1, 3, 2))
        # Restore (batch, 1, n_chans, n_times) layout
        return decoded.permute(0, 1, 3, 2)
