# Authors: Braindecode contributors
# Adapted from the complex-spectrum CNN in wzwvv/DG4BCI.
# Copyright (c) 2025 DG4BCI Contributors
# License: MIT (see NOTICE.txt)

from __future__ import annotations

import math
from numbers import Integral

import torch
from torch import nn

from braindecode.functional import spectral_input
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import _disable_batch_norm_training_if_batch_size_one


class SSVEPCCNN(EEGModuleMixin, nn.Module, license="mit"):
    r"""Complex-spectrum CNN (C-CNN) from Ravi et al. (2020) [ravi2020ccnn]_.

    :bdg-success:`Convolution`

    .. versionadded:: 2.2.0

    Classify steady-state visual evoked potentials from a fixed EEG window.
    Use the same electrode order and stimulus timing across windows because
    the model uses both the amplitude and the phase of each Fourier coefficient.
    This implementation follows the single-band
    `DG4BCI classifier <https://github.com/wzwvv/DG4BCI/blob/6a0c3b2ee640283f3ce7110593da9e59d4b003f4/Synthetic_Data_Generation/Model_based/SSVEP_AUG/Models/DeepL/CCNN.py>`_.

    .. rubric:: Architecture Overview

    For eight electrodes, one second at 256 Hz and twelve targets, the
    default classifier has 43,308 trainable parameters. Each trial follows::

        EEG (8, 256) -> real and imaginary coefficients (8, 220)
        -> spatial filters (16, 220) -> spectral filters (16, 211)
        -> flatten (3376,) -> logits (12,)

    .. rubric:: Macro Components

    - ``SSVEPCCNN.spatial`` — **Operations** use a pointwise convolution,
      batch normalization, activation and dropout. **Role** is to learn
      electrode combinations shared across all spectral coordinates.
    - ``SSVEPCCNN.spectral`` — **Operations** use a valid convolution followed
      by the same normalization, activation and dropout stages. **Role** is
      to learn local patterns across the concatenated spectral coordinates.
    - ``SSVEPCCNN.final_layer`` — **Operations** apply a linear map to the
      flattened features. **Role** is to assign one logit to each target.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time** — Zero-pad to ``round(sfreq / resolution)`` samples. Longer
      inputs would be truncated by the transform, so construction rejects them.
    - **Space** — The first convolution spans every electrode. A 1-D
      pointwise map is equivalent to the reference's full-height 2-D kernel.
    - **Frequency** — Round each edge to a bin and include both endpoints.
      The defaults select bins 10 through 119 of an 874-point DFT at 256 Hz.
      Scale by twice the reciprocal of the original window length.

    .. rubric:: Additional Mechanisms

    The differentiable transform places all real coefficients before the
    imaginary coefficients. The spectral kernel can span their boundary.
    The caller supplies any band-pass filtering and epoch selection.

    Parameters
    ----------
    resolution : float, default=0.293
        Requested frequency spacing in Hz.
    start_freq : float, default=3
        Lower frequency edge in Hz.
    end_freq : float, default=35
        Upper frequency edge in Hz, up to Nyquist. For odd transform
        lengths the last available bin lies just below Nyquist.
    channel_multiplier : int, default=2
        Number of spatial filters per electrode.
    kernel_size : int, default=10
        Width of the spectral convolution.
    activation : type of nn.Module, default=nn.ReLU
        Activation after each normalization.
    drop_prob : float, default=0.25
        Dropout probability after each activation.
    norm_eps : float, default=1e-5
        Positive batch normalization epsilon.

    References
    ----------
    .. [ravi2020ccnn] Ravi, A., Heydari Beni, N., Manuel, J., & Jiang, N.
       (2020). Comparing user-dependent and user-independent training of CNN
       for SSVEP BCI. Journal of Neural Engineering, 17, 026028.
       https://doi.org/10.1088/1741-2552/ab6a67
    """

    _time_axis = "fixed"
    _channel_axis = "fixed"

    def __init__(
        self,
        # Braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model-specific parameters
        resolution: float = 0.293,
        start_freq: float = 3.0,
        end_freq: float = 35.0,
        channel_multiplier: int = 2,
        kernel_size: int = 10,
        activation: type[nn.Module] = nn.ReLU,
        drop_prob: float = 0.25,
        norm_eps: float = 1e-5,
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

        for name, value in (
            ("n_chans", self.n_chans),
            ("n_outputs", self.n_outputs),
            ("n_times", self.n_times),
            ("kernel_size", kernel_size),
            ("channel_multiplier", channel_multiplier),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name}={value} must be a positive integer.")
        for name, value in (
            ("sfreq", self.sfreq),
            ("norm_eps", norm_eps),
            ("resolution", resolution),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name}={value} must be finite and positive.")
        if not 0 <= drop_prob <= 1:
            raise ValueError(f"drop_prob={drop_prob} must be in [0, 1].")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError("activation must be an nn.Module class.")
        if not 0 <= start_freq < end_freq <= self.sfreq / 2:
            raise ValueError("Expected 0 <= start_freq < end_freq <= sfreq / 2.")
        self.n_fft = round(self.sfreq / resolution)
        if self.n_times > self.n_fft:
            raise ValueError(
                f"n_times={self.n_times} exceeds the {self.n_fft}-point transform at resolution={resolution}."
            )
        self.first_bin = round(start_freq / resolution)
        # For odd N the nearest nominal Nyquist bin can lie outside rfft.
        last_bin = min(round(end_freq / resolution), self.n_fft // 2)
        if self.first_bin >= last_bin:
            raise ValueError(
                "start_freq and end_freq must select distinct one-sided bins at this resolution."
            )
        self.stop_bin = last_bin + 1
        self.scale = 2.0 / self.n_times
        width = 2 * (self.stop_bin - self.first_bin)
        if kernel_size > width:
            raise ValueError(
                f"kernel_size={kernel_size} exceeds the spectral width {width}."
            )
        channels = channel_multiplier * self.n_chans
        self.spatial = nn.Sequential(
            nn.Conv1d(self.n_chans, channels, 1),
            nn.BatchNorm1d(channels, eps=norm_eps),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.spectral = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size),
            nn.BatchNorm1d(channels, eps=norm_eps),
            activation(),
            nn.Dropout(drop_prob),
        )
        # Valid convolution loses kernel_size - 1 positions per feature map.
        self.final_layer = nn.Linear(
            channels * (width - kernel_size + 1), self.n_outputs
        )

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized target scores for each window."""
        # Form the complex spectrum in real-then-imaginary order (B,C,2F).
        spectrum = self._spectrum(x)
        # Mix the electrodes at each frequency (B,M,2F).
        spatial = self.spatial(spectrum)
        # Detect local patterns across spectral coordinates (B,M,W).
        filtered = self.spectral(spatial)
        # Read each filter and position separately (B,K).
        return self.final_layer(filtered.flatten(1))

    def _spectrum(self, x: torch.Tensor) -> torch.Tensor:
        """Map EEG (B,C,T) to scaled real and imaginary coefficients (B,C,2F)."""
        # Retain both band edges in the zero-padded spectrum (B,C,F).
        z = torch.fft.rfft(spectral_input(x), n=self.n_fft)[
            ..., self.first_bin : self.stop_bin
        ]
        # Concatenate quadratures and scale by the window length (B,C,2F).
        return (torch.cat((z.real, z.imag), dim=-1) * self.scale).to(x)
