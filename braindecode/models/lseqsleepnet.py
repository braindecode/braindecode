# Authors: Braindecode contributors
# License: MIT
# L-SeqSleepNet from Phan et al., following the PhysioEx implementation
# (Copyright 2023 Guido Gagliardi, MIT, https://github.com/guidogagl/physioex).
"""Sleep staging with bidirectional recurrence within and across blocks."""

from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.modules import Residual
from braindecode.modules._seqsleepnet import (
    _frame_attention,
    _init_frame_parameters,
    _sleep_filterbank,
)
from braindecode.modules._sleep_spectrum import _SleepSpectrum


class LSeqSleepNet(EEGModuleMixin, nn.Module, license="mit"):
    r"""L-SeqSleepNet from Phan et al. (2023) [lseqsleepnet]_.

    :bdg-secondary:`Recurrent` :bdg-info:`Attention/Transformer` :bdg-primary:`Filterbank`

    .. versionadded:: 2.2.0

    L-SeqSleepNet scores every 30-second sleep epoch in a long window.
    A 100-minute window at 100 Hz contains 600,000 samples. The default
    block size divides its 200 epochs into ten groups of twenty. The
    network uses future epochs as well as past ones, so use it offline.

    Supply contiguous signals in microvolts. Multiply MNE data in volts
    by ``1e6`` to keep EEG power above the spectral noise floor. Apply any
    modality-specific bandpass filtering before calling the model.

    .. rubric:: Architecture Overview

    With N windows, C channels and the reference sequence length::

        Input at 100 Hz                 (N, C, 600000)
        Log spectra                     (N, 200, C, 29, 129)
        Spectral filters, join channels (N * 200, 29, C * 32)
        Frame LSTM and attention        (N * 200, 128)
        Within-block LSTM and residual  (N * 10, 20, 128)
        Across-block LSTM and residual  (N * 20, 10, 128)
        Unfold and classify             (N, 200, 512)
        Class logits                    (N, n_outputs, 200)

    .. rubric:: Macro Components

    ``LSeqSleepNet.spectrum`` and ``LSeqSleepNet.filter_weights``
        **Operations.** Compute log power spectra and apply triangular
        filters with learned sigmoid gains. **Role.** Summarize each
        channel in frequency bands as in :class:`SeqSleepNet`.
    ``LSeqSleepNet.epoch_encoder`` and ``LSeqSleepNet.attention``
        **Operations.** Encode frames with a bidirectional LSTM and pool
        them with softmax weights from a tanh scorer. **Role.** Produce
        one embedding per epoch.
    ``LSeqSleepNet.intra`` and ``LSeqSleepNet.inter``
        **Operations.** Apply a bidirectional LSTM along each row of the
        block grid, then along each column. **Role.** First combine nearby
        epochs, then exchange information between distant blocks.
    ``LSeqSleepNet.classifier`` and ``LSeqSleepNet.final_layer``
        **Operations.** Two shared dense layers with activation and dropout
        precede a linear projection. **Role.** Score each epoch in time order.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Epoch ``i`` occupies row ``i // block_size`` and column
      ``i % block_size`` (zero-based). The model restores this order before
      classification. Each window must contain complete blocks.
    - **Spatial.** The frame encoder receives all channels in input order.
    - **Spectral.** Two-second Hamming windows advance by one second within
      each epoch. Triangular supports span DC to 50 Hz.

    .. rubric:: Additional Mechanisms

    This model follows the PhysioEx variant [lseqphysioex]_. Each LSTM
    uses standard gates without recurrent batch normalization. Each block
    adds the projected recurrent output to its input before layer
    normalization and dropout. The paper describes recurrent batch
    normalization and a different residual order in equations 9 and 12.

    Braindecode computes spectra from raw signals and derives the number
    of blocks (``B``) from ``n_times``. It rejects partial blocks and preserves
    all complete blocks, including those beyond epoch 200. PhysioEx accepts
    spectra and pads or truncates to a configured grid.

    Parameters
    ----------
    block_size : int, default=20
        Number of epochs per row (``K``). Must divide the epoch count.
    n_fft : int, default=256
        Even FFT length of at least 200 samples (``nfft``).
    n_filters : int, default=32
        Filters per channel (``D``), fewer than ``n_fft // 2``.
    epoch_hidden_size : int, default=64
        Frame LSTM units per direction (``epoch_hidden``).
    attention_size : int, default=64
        Width of the frame scorer (``epoch_attention``).
    intra_hidden_size : int, default=64
        Within-block units per direction (``seq_hidden_ss``).
    inter_hidden_size : int, default=64
        Across-block units per direction (``seq_hidden_ms``).
    classifier_size : int, default=512
        Width of both dense hidden layers (``d_clf``).
    activation : type[nn.Module], default=nn.ReLU
        Activation after each dense hidden layer.
    drop_prob : float, default=0.1
        Dropout probability after normalization and hidden activations.
    attention_init_std : float, default=0.1
        Standard deviation for the frame scorer's normal initialization.
    norm_eps : float, default=1e-5
        Stabilizer in each layer normalization.

    References
    ----------
    .. [lseqsleepnet] Phan, H. et al. (2023). L-SeqSleepNet: Whole-cycle
       Long Sequence Modeling for Automatic Sleep Staging. IEEE Journal of
       Biomedical and Health Informatics. https://doi.org/10.1109/JBHI.2023.3303197
    .. [lseqphysioex] Gagliardi, G. PhysioEx L-SeqSleepNet variant (MIT).
       https://github.com/guidogagl/physioex/blob/3ae757acc558b7f7d9aaabd1f3cf699283db0553/physioex/models/lseqsleepnet.py
    """

    _time_axis = "fixed"  # Each input contains complete blocks of epochs.
    _channel_axis = "fixed"  # Each channel has its own spectral gains.

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        block_size: int = 20,
        n_fft: int = 256,
        n_filters: int = 32,
        epoch_hidden_size: int = 64,
        attention_size: int = 64,
        intra_hidden_size: int = 64,
        inter_hidden_size: int = 64,
        classifier_size: int = 512,
        activation: type[nn.Module] = nn.ReLU,
        drop_prob: float = 0.1,
        attention_init_std: float = 0.1,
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

        rate = self._signal_param("sfreq")
        if rate is not None and rate != 100:
            raise ValueError(f"sfreq={rate} must be 100 Hz.")
        for name, value in (
            ("n_chans", self.n_chans),
            ("n_outputs", self.n_outputs),
            ("n_times", self.n_times),
            ("block_size", block_size),
            ("n_filters", n_filters),
            ("epoch_hidden_size", epoch_hidden_size),
            ("attention_size", attention_size),
            ("intra_hidden_size", intra_hidden_size),
            ("inter_hidden_size", inter_hidden_size),
            ("classifier_size", classifier_size),
        ):
            if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name}={value!r} must be a positive integer.")
        # Each block holds K complete 30-second epochs sampled at 100 Hz.
        self.on_non_divisible = "error"
        if self.n_times % (3000 * block_size):
            raise ValueError(
                f"n_times={self.n_times} must be a positive multiple of 3000 * block_size ({block_size=})."
            )
        self.block_size = int(block_size)
        self.n_blocks = int(self.n_times) // (3000 * self.block_size)
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"activation={activation!r} must be an nn.Module class.")
        if not isinstance(drop_prob, Real) or not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob={drop_prob!r} must be in [0, 1).")
        for name, value in (
            ("attention_init_std", attention_init_std),
            ("norm_eps", norm_eps),
        ):
            if not isinstance(value, Real) or not 0 < value < math.inf:
                raise ValueError(f"{name}={value!r} must be positive and finite.")

        self.spectrum = _SleepSpectrum(n_fft=n_fft)
        self.register_buffer("triangles", _sleep_filterbank(n_fft, n_filters))
        self.filter_weights = nn.Parameter(
            torch.empty(self.n_chans, n_fft // 2 + 1, n_filters)
        )
        width = 2 * epoch_hidden_size
        self.epoch_encoder = nn.LSTM(
            self.n_chans * n_filters,
            epoch_hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = _frame_attention(width, attention_size, nn.Tanh)
        self.intra = _sequence_stage(width, intra_hidden_size, norm_eps, drop_prob)
        self.inter = _sequence_stage(width, inter_hidden_size, norm_eps, drop_prob)
        self.classifier = nn.Sequential(
            nn.Linear(width, classifier_size),
            activation(),
            nn.Dropout(float(drop_prob)),
            nn.Linear(classifier_size, classifier_size),
            activation(),
            nn.Dropout(float(drop_prob)),
        )
        self.final_layer = nn.Linear(classifier_size, self.n_outputs)
        self.attention_init_std = attention_init_std
        self._init_parameters()

    def _init_parameters(self) -> None:
        _init_frame_parameters(
            self.filter_weights, self.attention, self.attention_init_std
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute log spectra for E epochs (N, E, C, 29, bins).
        spectra = self.spectrum(x)
        # Mask channel-specific gains with fixed triangles (C, bins, filters).
        filters = self.triangles * self.filter_weights.sigmoid()
        # Combine channel and filter axes for each frame (N * E, 29, C * filters).
        frames = (spectra @ filters).flatten(0, 1).transpose(1, 2).flatten(2)
        # Encode frames within each epoch (N * E, 29, width).
        states, _ = self.epoch_encoder(frames)
        # Pool over frames (N * E, width).
        epochs = (states * self.attention(states)).sum(dim=1)
        # Fold consecutive epochs into B rows of K epochs (N * B, K, width).
        rows = epochs.unflatten(0, (x.size(0) * self.n_blocks, self.block_size))
        # Encode each row independently (N * B, K, width).
        rows = self.intra(rows)
        # Group matching offsets across blocks (N * K, B, width).
        columns = (
            rows.unflatten(0, (x.size(0), self.n_blocks)).transpose(1, 2).flatten(0, 1)
        )
        # Connect corresponding positions across rows (N * K, B, width).
        columns = self.inter(columns)
        # Restore chronological order (N, E, width).
        sequence = (
            columns.unflatten(0, (x.size(0), self.block_size))
            .transpose(1, 2)
            .flatten(1, 2)
        )
        # Share the dense layers across epochs (N, E, classifier_size).
        features = self.classifier(sequence)
        # Put classes before time (N, outputs, E).
        return self.final_layer(features).transpose(1, 2)


def _sequence_stage(
    width: int, hidden_size: int, norm_eps: float, drop_prob: float
) -> nn.Sequential:
    """Mix positions along one grid axis, then normalize and drop features."""
    return nn.Sequential(
        Residual(_ProjectedBiLSTM(width, hidden_size)),
        nn.LayerNorm(width, eps=float(norm_eps)),
        nn.Dropout(float(drop_prob)),
    )


class _ProjectedBiLSTM(nn.Module):
    """Return a sequence with the same (batch, steps, width) as the input.

    Discard the final recurrent states and project both directions jointly.
    """

    def __init__(self, width: int, hidden_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(width, hidden_size, batch_first=True, bidirectional=True)
        self.projection = nn.Linear(2 * hidden_size, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Read both temporal directions (batch, steps, 2 * hidden_size).
        states, _ = self.lstm(x)
        # Project to the residual width (batch, steps, width).
        return self.projection(states)
