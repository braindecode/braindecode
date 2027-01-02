# Authors: Guido Gagliardi (PhysioEx implementation), Braindecode developers
# License: MIT
# Adapted from https://github.com/guidogagl/physioex (3ae757ac, MIT).
"""Recurrent TinySleepNet for sleep staging."""

from __future__ import annotations

from typing import Annotated

import torch
from pydantic import BeforeValidator, Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode._validation import Fraction, Probability
from braindecode.models._adapt import _adapt_pre_hook
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import _disable_batch_norm_training_if_batch_size_one


class TinySleepNet(EEGModuleMixin, nn.Module, license="mit"):
    r"""TinySleepNet from Supratak and Guo (2020) [tinysleepnet]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent`

    :Application: Sleep Staging
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 100 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``TinySleepNet(n_chans=1, n_outputs=5, n_times=3000, sfreq=100)``

    .. versionadded:: 2.2

    Score a raw EEG epoch or a sequence of consecutive epochs from one night.
    This implementation follows the recurrent PhysioEx model [tinyphysioex]_.
    The defaults target 30-second epochs at 100 Hz. Supply samples in a
    consistent unit and channel order. The model performs no resampling or
    amplitude scaling. The signal parameters describe **one epoch**.

    .. figure:: ../_static/model/tinysleepnet_arch.png
       :align: center
       :alt: TinySleepNet Architecture
       :width: 100%

    .. rubric:: Architecture Overview

    For a batch of B sequences, each with S epochs of 3000 samples::

        EEG (B, S, n_chans, 3000)
          -> strided convolution and pooling (B*S, 128, 63)
          -> three convolutions and pooling (B*S, 128, 16)
          -> flattened epoch vectors (B, S, 2048)
          -> unidirectional LSTM (B, S, 128)
          -> stage logits (B, n_outputs, S)

    A single epoch per example, shaped ``(B, n_chans, n_times)``, gives
    ``(B, n_outputs)`` without context from other examples. For sequences,
    pass labels shaped ``(B, S)`` to :class:`braindecode.EEGClassifier`.
    The class axis precedes the epoch axis, reversing the last two axes
    of the PhysioEx output.

    .. rubric:: Macro Components

    - ``feature_extractor``. **Operations** are temporal convolutions, batch
      normalization, activation and max pooling. **Role** is to encode each
      epoch with the same filters.
    - ``lstm``. **Operation** is a forward recurrence over epoch vectors.
      **Role** is to incorporate preceding epochs in each prediction.
    - ``final_layer``. **Operation** is a shared linear projection after
      dropout. **Role** is to score every epoch separately.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal**. At 100 Hz the first filters span half a second. The
      recurrent state starts at zero on every call.
    - **Spatial**. The first convolution mixes all input channels. Use one
      derivation to match the paper.
    - **Spectral**. Filters learn directly from the waveform.

    .. rubric:: Additional Mechanisms

    The first kernel and stride use explicit sample counts corresponding to
    PhysioEx's ``sf=100``. Padding and the LSTM input width are derived from
    the epoch length. During training, batch normalization pools statistics
    across epochs, including multiple epochs from one night. With only
    one epoch in the batch, it uses running statistics. Use
    ``eval()`` mode when testing dependence on past epochs only.

    Parameters
    ----------
    n_filters : int, default=128
        Number of output filters in each convolution.
    kernel_sizes : tuple of four ints, default=(50, 8, 8, 8)
        Temporal kernel widths in samples at each convolution's input.
    first_stride : int, default=6
        Stride of the first convolution in samples.
    pool_sizes : tuple of two ints, default=(8, 4)
        Max pooling widths and strides after the first and last convolution.
    n_rnn_units : int, default=128
        Hidden width of the single LSTM layer.
    drop_prob : float, default=0.5
        Dropout probability after each pool and after the LSTM.
    batch_norm_eps : float, default=0.001
        Finite positive constant added to the variance in batch normalization.
    batch_norm_momentum : float, default=0.01
        Weight of the current batch in running statistics.
    activation : type[nn.Module], default=nn.ReLU
        Activation after each batch normalization.

    References
    ----------
    .. [tinysleepnet] Supratak, A. and Guo, Y. (2020). TinySleepNet:
       An Efficient Deep Learning Model for Sleep Stage Scoring based on
       Raw Single-Channel EEG. EMBC. doi:10.1109/EMBC44109.2020.9176741.
    .. [tinyphysioex] Gagliardi, G. PhysioEx, `TinySleepNet implementation
       <https://github.com/guidogagl/physioex/blob/3ae757acc558b7f7d9aaabd1f3cf699283db0553/physioex/models/tinysleepnet.py>`_.
    """

    _time_axis = "fixed"  # The LSTM input width depends on samples per epoch.
    _channel_axis = "fixed"  # The first convolution spans all channels.

    _four_d_layout = "bect"

    def __init__(
        self,
        # Braindecode parameters
        n_outputs: PositiveInt | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model-specific parameters
        n_filters: PositiveInt = 128,
        kernel_sizes: tuple[
            _PositiveSize, _PositiveSize, _PositiveSize, _PositiveSize
        ] = (50, 8, 8, 8),
        first_stride: PositiveInt = 6,
        pool_sizes: tuple[_PositiveSize, _PositiveSize] = (8, 4),
        n_rnn_units: PositiveInt = 128,
        drop_prob: Fraction = 0.5,
        batch_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 0.001,
        batch_norm_momentum: Probability = 0.01,
        activation: type[nn.Module] = nn.ReLU,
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
                f"activation must be an nn.Module class, got {activation}."
            )

        layers: list[nn.Module] = []
        channels, length = self.n_chans, self.n_times
        for i, kernel in enumerate(kernel_sizes):
            stride = first_stride if i == 0 else 1
            pad, length = _same_padding(length, kernel, stride)
            layers.extend(
                [
                    pad,
                    nn.Conv1d(channels, n_filters, kernel, stride, bias=False),
                    nn.BatchNorm1d(
                        n_filters, eps=batch_norm_eps, momentum=batch_norm_momentum
                    ),
                    activation(),
                ]
            )
            channels = n_filters
            if i == 0 or i == len(kernel_sizes) - 1:
                pool = pool_sizes[0] if i == 0 else pool_sizes[1]
                pad, length = _same_padding(length, pool, pool)
                layers.extend([pad, nn.MaxPool1d(pool), nn.Dropout(drop_prob)])

        self.feature_extractor = nn.Sequential(*layers, nn.Flatten())
        self.lstm = nn.LSTM(n_filters * length, n_rnn_units, batch_first=True)
        self.dropout = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(n_rnn_units, self.n_outputs)

    def adapt_input(
        self,
        *,
        chs_info: list[dict] | None = None,
        sfreq: float | None = None,
        channel_strategy: str | None = None,
        channel_strategy_kwargs: dict | None = None,
    ) -> TinySleepNet:
        super().adapt_input(
            chs_info=chs_info,
            sfreq=sfreq,
            channel_strategy=channel_strategy,
            channel_strategy_kwargs=channel_strategy_kwargs,
        )
        keys = [
            k
            for k, h in self._forward_pre_hooks.items()
            if h in (_adapt_pre_hook, _adapt_epochs_pre_hook)
        ]
        for k in keys[1:]:
            del self._forward_pre_hooks[k]
        if keys:
            self._forward_pre_hooks[keys[0]] = _adapt_epochs_pre_hook
        return self

    @_disable_batch_norm_training_if_batch_size_one
    def _encode_epochs(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the singleton guard to the flattened batch of epochs."""
        return self.feature_extractor(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits for each epoch, preserving an optional sequence axis."""
        single = x.ndim == 3
        if single:
            x = x.unsqueeze(1)  # Add an epoch axis (B, 1, C, T).
        batch, epochs, channels, times = x.shape
        x = x.reshape(batch * epochs, channels, times)  # Pool epochs (B*S, C, T).
        x = self._encode_epochs(x)  # Encode each epoch (B*S, features).
        x = x.reshape(batch, epochs, -1)  # Restore night boundaries (B, S, features).
        x, _ = self.lstm(x)  # Accumulate temporal context (B, S, n_rnn_units).
        x = self.dropout(x)  # Regularize contextual vectors (B, S, n_rnn_units).
        if single:
            x = x.squeeze(1)  # Remove the added axis (B, n_rnn_units).
        logits = self.final_layer(x)  # Score stages (B, [S,] n_outputs).
        # Keep classes on axis one for cross entropy (B, n_outputs, [S]).
        return logits if single else logits.transpose(1, 2)


def _adapt_epochs_pre_hook(
    model: TinySleepNet, args: tuple, kwargs: dict
) -> tuple[tuple, dict]:
    """Keep the batch of montages aligned while adapting each epoch."""
    x = args[0] if args else kwargs.get("x")
    if not isinstance(x, torch.Tensor):
        return _adapt_pre_hook(model, args, kwargs)
    slices = x.unbind(1) if x.ndim == 4 else (x,)
    out = [
        _adapt_pre_hook(model, (s.contiguous(), *args[1:]), kwargs)[0][0]
        if args
        else _adapt_pre_hook(model, (), {**kwargs, "x": s.contiguous()})[1]["x"]
        for s in slices
    ]
    y = torch.stack(out, dim=1) if x.ndim == 4 else out[0]
    return ((y, *args[1:]), kwargs) if args else (args, {**kwargs, "x": y})


def _reject_bool(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("Input should be a valid integer")
    return value


_PositiveSize = Annotated[PositiveInt, BeforeValidator(_reject_bool)]


def _same_padding(length: int, kernel: int, stride: int) -> tuple[nn.ZeroPad1d, int]:
    """Pad for ceil(length / stride) positions, putting any extra sample last."""
    output = -(-length // stride)
    total = max(0, (output - 1) * stride + kernel - length)
    return nn.ZeroPad1d((total // 2, total - total // 2)), output
