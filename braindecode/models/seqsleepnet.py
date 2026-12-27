# Authors: Braindecode contributors
# License: MIT
# SeqSleepNet from Phan et al., with the recurrent architecture of PhysioEx
# (Copyright 2023 Guido Gagliardi, MIT, https://github.com/guidogagl/physioex).
"""Hierarchical recurrent sleep staging with learned spectral filters."""

from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.modules._sleep_spectrum import _SleepSpectrum


class SeqSleepNet(EEGModuleMixin, nn.Module, license="mit"):
    r"""SeqSleepNet from Phan et al. (2019) [seqsleepnet]_.

    :bdg-secondary:`Recurrent` :bdg-info:`Attention/Transformer` :bdg-primary:`Filterbank`

    .. versionadded:: 2.2.0

    SeqSleepNet assigns a sleep stage to each consecutive 30-second epoch.
    This implementation uses the PhysioEx variant [seqsleepnetphysioex]_
    with a bidirectional LSTM within epochs and a bidirectional GRU across
    epochs. Both past and future signals contribute to a prediction.

    Supply signals in microvolts. Multiply MNE data in volts by ``1e6``
    before calling the model. In volts, typical EEG power densities fall
    below the fixed noise floor used before conversion to decibels.

    .. rubric:: Architecture Overview

    For a batch of B windows with C channels and E epochs, the default
    spectral and recurrent dimensions give::

        Input at 100 Hz               (B, C, E * 3000)
        Log power density             (B, E, C, 29, 129)
        Learned spectral filters      (B, E, C, 29, 32)
        Join channels and filters     (B * E, 29, C * 32)
        Epoch LSTM                    (B * E, 29, 128)
        Frame attention and pooling   (B, E, 128)
        Sequence GRU                  (B, E, 128)
        Class logits                  (B, n_outputs, E)

    .. rubric:: Macro Components

    ``SeqSleepNet.spectrum`` and ``SeqSleepNet.filter_weights``
        **Operations.** Estimate the one-sided power spectral density in dB,
        then multiply by triangular filters with learned sigmoid gains.
        **Role.** Summarize each frame using channel-specific frequency bands.
    ``SeqSleepNet.epoch_encoder`` and ``SeqSleepNet.attention``
        **Operations.** A bidirectional LSTM encodes the frames. Two linear
        maps separated by a tanh score each frame. A softmax over frames
        weights the sum of LSTM states. **Role.** Produce one vector per epoch.
    ``SeqSleepNet.sequence_encoder`` and ``SeqSleepNet.final_layer``
        **Operations.** A bidirectional GRU processes the sequence of vectors
        and a linear layer maps each state to logits. **Role.** Use context
        from surrounding epochs to classify each epoch.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Two-second Hamming windows advance by one second within
      each epoch. The frame LSTM starts afresh at every epoch boundary.
    - **Spatial.** The LSTM receives all filtered channels in input order.
      Keep channel order fixed across windows.
    - **Spectral.** For a log spectrum :math:`X_c`, the filtered features
      are :math:`X_c (S \odot \sigma(W_c))`. The triangular bank :math:`S`
      has linearly spaced knots from DC to Nyquist and zero endpoint gains.

    .. rubric:: Additional Mechanisms

    Supply complete, contiguous epochs at 100 Hz. Apply any modality-specific
    bandpass filtering before calling the model. Unlike the spectrogram input
    of [seqsleepnetphysioex]_, this model takes signals, computes the spectra
    internally and returns logits with the class dimension before the epoch
    dimension.

    Parameters
    ----------
    n_fft : int, default=256
        Even FFT length of at least 200 samples (``nfft`` in PhysioEx).
    n_filters : int, default=32
        Triangular filters per channel (``D``), fewer than ``n_fft // 2``.
    epoch_hidden_size : int, default=64
        LSTM units per direction (``seqnhidden1``).
    epoch_layers : int, default=4
        Number of stacked LSTM layers (``seqnlayer1``).
    attention_size : int, default=32
        Hidden width of the frame scorer (``attentionsize``).
    sequence_hidden_size : int, default=64
        GRU units per direction (``seqnhidden2``).
    sequence_layers : int, default=4
        Number of stacked GRU layers (``seqnlayer2``).
    activation : type[nn.Module], default=nn.Tanh
        Hidden activation of the frame scorer.
    attention_init_std : float, default=0.1
        Standard deviation of the normal initialization of the frame scorer.
    drop_prob : float, default=0.0
        Dropout probability before the classifier.

    References
    ----------
    .. [seqsleepnet] Phan, H., Andreotti, F., Cooray, N., Chén, O. Y.,
       & De Vos, M. (2019). SeqSleepNet: End-to-End Hierarchical Recurrent
       Neural Network for Sequence-to-Sequence Automatic Sleep Staging.
       IEEE Transactions on Neural Systems and Rehabilitation Engineering,
       27(3), 400–410. https://doi.org/10.1109/TNSRE.2019.2896659
    .. [seqsleepnetphysioex] Gagliardi, G. PhysioEx, SeqSleepNet variant (MIT).
       https://github.com/guidogagl/physioex/blob/3ae757acc558b7f7d9aaabd1f3cf699283db0553/physioex/models/seqsleepnet.py
    """

    _channel_axis = "fixed"  # One gain matrix per input channel.
    _time_axis = "fixed"  # A window holds a whole number of sleep epochs.

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_fft: int = 256,
        n_filters: int = 32,
        epoch_hidden_size: int = 64,
        epoch_layers: int = 4,
        attention_size: int = 32,
        sequence_hidden_size: int = 64,
        sequence_layers: int = 4,
        activation: type[nn.Module] = nn.Tanh,
        attention_init_std: float = 0.1,
        drop_prob: float = 0.0,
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

        rate = self._signal_param("sfreq")
        if rate is not None and rate != 100:
            raise ValueError(f"sfreq={rate} must be 100 Hz.")
        # The sleep protocol fixes 30 seconds at 100 Hz per epoch.
        self.on_non_divisible = "error"
        if self.n_times <= 0 or self.n_times % 3000:
            raise ValueError(
                f"n_times={self.n_times} must be a positive multiple of 3000."
            )
        for name, value in (
            ("n_chans", self.n_chans),
            ("n_outputs", self.n_outputs),
            ("n_filters", n_filters),
            ("epoch_hidden_size", epoch_hidden_size),
            ("epoch_layers", epoch_layers),
            ("attention_size", attention_size),
            ("sequence_hidden_size", sequence_hidden_size),
            ("sequence_layers", sequence_layers),
        ):
            if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name}={value!r} must be a positive integer.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"activation={activation!r} must be an nn.Module class.")
        if not isinstance(drop_prob, Real) or not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob={drop_prob!r} must be in [0, 1).")
        if (
            not isinstance(attention_init_std, Real)
            or not 0 < attention_init_std < math.inf
        ):
            raise ValueError(
                f"attention_init_std={attention_init_std!r} must be positive and finite."
            )

        self.spectrum = _SleepSpectrum(n_fft=n_fft)
        # One interior bin per peak keeps adjacent knots distinct.
        if n_filters >= n_fft // 2:
            raise ValueError(
                f"n_filters={n_filters} must be less than n_fft // 2 ({n_fft // 2})."
            )
        n_bins = n_fft // 2 + 1
        # Quantize equally spaced knots in [0, 50] Hz to FFT bins.
        knots = torch.floor((n_fft + 1) * torch.linspace(0, 50, n_filters + 2) / 100)
        bins = torch.arange(n_bins)[:, None]
        left, center, right = knots[:-2], knots[1:-1], knots[2:]
        rising = (bins - left) / (center - left)
        falling = (right - bins) / (right - center)
        self.register_buffer("triangles", torch.minimum(rising, falling).clamp_min(0))
        self.filter_weights = nn.Parameter(torch.empty(self.n_chans, n_bins, n_filters))
        self.epoch_encoder = nn.LSTM(
            self.n_chans * n_filters,
            epoch_hidden_size,
            num_layers=epoch_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Sequential(
            nn.Linear(2 * epoch_hidden_size, attention_size),
            activation(),
            nn.Linear(attention_size, 1, bias=False),
            nn.Softmax(dim=1),
        )
        self.sequence_encoder = nn.GRU(
            2 * epoch_hidden_size,
            sequence_hidden_size,
            num_layers=sequence_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(float(drop_prob))
        self.final_layer = nn.Linear(2 * sequence_hidden_size, self.n_outputs)
        self.attention_init_std = attention_init_std
        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.normal_(self.filter_weights)
        for layer in self.attention:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=self.attention_init_std)
                if layer.bias is not None:
                    nn.init.normal_(layer.bias, std=self.attention_init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Split into epochs and compute log spectra (B, E, C, 29, bins).
        spectra = self.spectrum(x)
        # Restrict each learned gain to its triangular support (C, bins, filters).
        filters = self.triangles * self.filter_weights.sigmoid()
        # Filter each channel independently (B, E, C, 29, filters).
        bands = spectra @ filters
        # Group all channel features per frame (B * E, 29, C * filters).
        frames = bands.flatten(0, 1).transpose(1, 2).flatten(2)
        # Encode frames independently within each epoch (B * E, 29, 2H).
        states, _ = self.epoch_encoder(frames)
        # Weight and sum the frame states (B * E, 2H).
        pooled = (states * self.attention(states)).sum(dim=1)
        # Restore the sequence of epochs (B, E, 2H).
        epochs = pooled.unflatten(0, (x.size(0), -1))
        # Combine past and future epochs (B, E, 2H_sequence).
        sequence, _ = self.sequence_encoder(epochs)
        # Classify each epoch, keeping classes on axis one (B, outputs, E).
        return self.final_layer(self.dropout(sequence)).transpose(1, 2)
