# Authors: Braindecode contributors
# Adapted from Yudong Pan's SSVEPformer in wzwvv/DG4BCI.
# Copyright (c) 2025 DG4BCI Contributors
# License: MIT (see NOTICE.txt)

from __future__ import annotations

import math
from numbers import Integral
from operator import index

import torch
from torch import nn

from braindecode.functional import spectral_input
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import PreNormTransformerBlock


class SSVEPformer(EEGModuleMixin, nn.Module, license="mit"):
    r"""SSVEPformer from Chen et al (2023) [chen2023ssvepformer]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2.0

    Classify steady-state visual evoked potentials (SSVEPs) from the complex
    spectrum of a fixed EEG window. This single-band variant follows
    `DG4BCI <https://github.com/wzwvv/DG4BCI/blob/6a0c3b2ee640283f3ce7110593da9e59d4b003f4/Synthetic_Data_Generation/Model_based/SSVEP_AUG/Models/DeepL/SSVEPformer.py>`_.
    Supply EEG in consistent units and electrode order, without the extra
    singleton dimension of the reference.

    .. rubric:: Architecture Overview

    With batch size B, channels C, samples T, selected bins F, mixed channels
    M and output classes K, the steps are::

        EEG (B, C, T) -> spectrum (B, C, 2F)
        -> channel mixer (B, M, 2F) -> encoder (B, M, 2F)
        -> flattened features (B, M * 2F) -> logits (B, K)

    .. rubric:: Macro Components

    - ``SSVEPformer.channel_mixer`` — **Operations**: pointwise convolution,
      layer normalization, activation and dropout. **Role**: learn spatial
      combinations shared across spectral coordinates.
    - ``SSVEPformer.encoder`` — **Operations**: each pre-normalized residual
      block applies a convolution and a linear map in separate branches.
      **Role**: replace dot-product attention with local convolution, then
      mix all frequencies independently for each mixed channel.
    - ``SSVEPformer.final_layer`` — **Operations**: flatten, dropout, linear projection,
      layer normalization, activation, dropout and readout. **Role**: combine
      the flattened features into class scores.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time**: zero-pad T samples to N = round(sfreq / resolution).
      Construction rejects n_times above N to prevent FFT truncation.
    - **Space**: the mixer maps C electrodes to M = channel_multiplier × C.
    - **Frequency**: concatenate real and imaginary parts in that order,
      both multiplied by 2/T. The default 0.2 Hz grid selects bins 40–319
      (8–63.8 Hz at 250 or 256 Hz sampling).

    .. rubric:: Additional Mechanisms

    Each frequency edge is rounded separately to its nearest bin. The token
    width uses the difference of the two indices, so off-grid edges cannot
    produce a mismatch between the spectrum and layer normalization.
    The effective frequency spacing is sfreq / N.

    Parameters
    ----------
    resolution : float, default=0.2
        Requested DFT bin spacing in Hz.
    start_freq : float, default=8.0
        Inclusive lower edge in Hz.
    end_freq : float, default=64.0
        Exclusive upper edge in Hz, at most the Nyquist frequency.
    channel_multiplier : int, default=2
        Spatial features per input channel.
    depth : int, default=2
        Number of residual encoder blocks.
    kernel_size : int, default=31
        Odd spectral convolution width (reference ``attention_kernal_length``).
    head_multiplier : int, default=6
        Hidden units per class in the classifier. The product with
        ``n_outputs`` must be at least two for layer normalization.
    drop_prob : float, default=0.5
        Dropout probability in the mixer, encoder and classifier input.
    final_drop_prob : float, default=0.5
        Dropout probability before the last linear projection.
    activation : type of nn.Module, default=nn.GELU
        Activation class for all stages.
    norm_eps : float, default=1e-5
        Positive layer normalization epsilon.
    init_std : float, default=0.01
        Standard deviation of the normal convolution and linear weights.

    References
    ----------
    .. [chen2023ssvepformer] Chen, J., Zhang, Y., Pan, Y., Xu, P., & Guan, C.
       (2023). A transformer-based deep neural network model for SSVEP
       classification. Neural Networks, 164, 521–534.
       https://doi.org/10.1016/j.neunet.2023.04.045
    """

    _time_axis = "fixed"  # The spectrum uses the declared sample count for scaling.
    _channel_axis = "fixed"  # The pointwise mixer learns one weight per electrode.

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
        resolution: float = 0.2,
        start_freq: float = 8.0,
        end_freq: float = 64.0,
        channel_multiplier: int = 2,
        depth: int = 2,
        kernel_size: int = 31,
        head_multiplier: int = 6,
        drop_prob: float = 0.5,
        final_drop_prob: float = 0.5,
        activation: type[nn.Module] = nn.GELU,
        norm_eps: float = 1e-5,
        init_std: float = 0.01,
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
            ("n_times", self.n_times),
            ("n_outputs", self.n_outputs),
            ("channel_multiplier", channel_multiplier),
            ("head_multiplier", head_multiplier),
            ("depth", depth),
            ("kernel_size", kernel_size),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name}={value} must be a positive integer.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"activation={activation!r} must be an nn.Module class.")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size={kernel_size} must be odd.")
        for name, value in (
            ("drop_prob", drop_prob),
            ("final_drop_prob", final_drop_prob),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name}={value} must be in [0, 1].")
        for name, value in (
            ("norm_eps", norm_eps),
            ("sfreq", self.sfreq),
            ("init_std", init_std),
            ("resolution", resolution),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name}={value} must be finite and positive.")
        if not 0 <= start_freq < end_freq <= self.sfreq / 2:
            raise ValueError(
                f"Expected 0 <= start_freq={start_freq} < end_freq={end_freq} <= sfreq/2={self.sfreq / 2}."
            )

        self.n_fft = round(self.sfreq / resolution)
        if not 0 < self.n_times <= self.n_fft:
            raise ValueError(
                f"Expected 0 < n_times={self.n_times} <= {self.n_fft} for resolution={resolution}."
            )
        self.start_bin = round(start_freq / resolution)
        self.end_bin = round(end_freq / resolution)
        if self.start_bin >= self.end_bin:
            raise ValueError(
                f"start_freq={start_freq} and end_freq={end_freq} must span at least one bin at resolution={resolution}."
            )
        self.scale = 2.0 / self.n_times
        # Each frequency contributes one real and one imaginary coefficient.
        width = 2 * (self.end_bin - self.start_bin)
        channels = channel_multiplier * self.n_chans
        self.channel_mixer = nn.Sequential(
            nn.Conv1d(self.n_chans, channels, 1),
            nn.LayerNorm(width, eps=norm_eps),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.encoder = nn.Sequential(
            *(
                PreNormTransformerBlock(
                    dim=width,
                    attn=nn.Sequential(
                        nn.Conv1d(
                            channels, channels, kernel_size, padding=kernel_size // 2
                        ),
                        nn.LayerNorm(width, eps=norm_eps),
                        activation(),
                    ),
                    ffn=nn.Sequential(nn.Linear(width, width), activation()),
                    drop_prob=drop_prob,
                    eps=norm_eps,
                )
                for _ in range(depth)
            )
        )
        self.n_features = channels * width
        self.head_multiplier = head_multiplier
        self.norm_eps = norm_eps
        self.activation = activation
        self.drop_prob = drop_prob
        self.final_drop_prob = final_drop_prob
        self.init_std = init_std
        self.final_layer = (
            nn.Identity()
            if self._n_outputs is None
            else self._make_head(self.n_outputs)
        )
        self._init_parameters()

    def _make_head(self, n_outputs: int) -> nn.Sequential:
        hidden = self.head_multiplier * n_outputs
        if hidden < 2:
            raise ValueError(
                f"head_multiplier={self.head_multiplier} times n_outputs={n_outputs} "
                "must be at least 2 for layer normalization."
            )
        return nn.Sequential(
            nn.Flatten(),
            nn.Dropout(self.drop_prob),
            nn.Linear(self.n_features, hidden),
            nn.LayerNorm(hidden, eps=self.norm_eps),
            self.activation(),
            nn.Dropout(self.final_drop_prob),
            nn.Linear(hidden, n_outputs),
        )

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            nn.init.normal_(module.weight, std=self.init_std)

    def _init_parameters(self) -> None:
        self.apply(self._init_weights)

    def reset_head(self, n_outputs: int) -> None:
        """Rebuild both classifier projections for the new class count."""
        n_outputs = index(n_outputs)
        head = self._make_head(n_outputs).apply(self._init_weights)
        self._set_n_outputs(n_outputs)
        self.final_layer = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one vector of SSVEP class logits per EEG window."""
        # Transform the zero-padded EEG and retain the band (B, C, F).
        z = torch.fft.rfft(spectral_input(x), n=self.n_fft)[
            ..., self.start_bin : self.end_bin
        ]
        # Stack quadratures and scale by the original sample count (B, C, 2F).
        spectrum = (torch.cat((z.real, z.imag), dim=-1) * self.scale).to(x)
        # Mix electrodes at each spectral coordinate (B, M, 2F).
        mixed = self.channel_mixer(spectrum)
        # Apply local convolution and full-width mixing (B, M, 2F).
        encoded = self.encoder(mixed)
        # Collapse both axes and classify (B, K).
        return self.final_layer(encoded)
