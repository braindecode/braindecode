# Authors: Yudong Pan and DG4BCI contributors
# License: MIT (see NOTICE.txt)
"""SSVEPNet for visual stimulation frequency recognition."""

from __future__ import annotations

import math

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import _disable_batch_norm_training_if_batch_size_one
from braindecode.modules import Conv2dWithConstraint


class SSVEPNet(EEGModuleMixin, nn.Module, license="mit"):
    r"""SSVEPNet from Pan et al. (2022) [ssvepnet]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent`

    .. versionadded:: 2.2.0

    Classify the stimulus frequency of a steady-state visual evoked
    potential (SSVEP) from a fixed-length EEG window. This implementation
    follows the standalone ``ESNet`` in
    `DG4BCI <https://github.com/wzwvv/DG4BCI/blob/6a0c3b2ee640283f3ce7110593da9e59d4b003f4/Synthetic_Data_Generation/Model_based/SSVEP_AUG/Models/DeepL/SSVEPNet.py>`_.
    Each trial is packed independently to reproduce the reference's
    single-trial layout. Its batched views mix data from different trials.

    .. rubric:: Architecture Overview

    With the default settings, eight electrodes and 128 samples:

    .. code-block:: text

        EEG window             (batch, 8, 128)
        spatial filters     -> (batch, 16, 1, 128)
        temporal filters    -> (batch, 32, 1, 60)
        within-trial packing -> (batch, 60, 32)
        bidirectional LSTM  -> (batch, 60, 64)
        flatten and project -> (batch, 3840) -> (batch, 384) -> (batch, 76)
        logits              -> (batch, n_outputs)

    .. rubric:: Macro Components

    - **SSVEPNet.spatial** and **SSVEPNet.temporal**. *Operations*:
      convolution, batch normalization, activation and dropout. *Role*:
      mix electrodes and extract local waveforms at a reduced sample rate.
    - **SSVEPNet.lstm**. *Operations*: one bidirectional LSTM. *Role*:
      integrate context from both sides of each feature block.
    - **SSVEPNet.dense** and **SSVEPNet.final_layer**. *Operations*:
      two activated projections, dropout and a linear readout. *Role*:
      use all recurrent outputs to score each stimulus class. The first
      projection's parameter count grows quadratically with window length.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal**: the strided convolution yields
      ``L = (n_times - kernel_size) // stride + 1`` responses per filter.
      The LSTM reads contiguous blocks of the filter-major array. A step
      can span the end of one filter and the beginning of the next.
    - **Spatial**: the first convolution spans all electrodes in their
      training order and bounds each spatial filter's Euclidean norm.
    - **Spectral**: temporal filters learn frequency selectivity from the
      waveform. No Fourier transform is required.

    .. rubric:: Additional Mechanisms

    The paper uses spectral normalization of weights and label smoothing
    during training. Both are external to the standalone model. Apply
    :func:`torch.nn.utils.parametrizations.spectral_norm` to the temporal
    convolution and linear layers before creating the optimizer, and set
    ``label_smoothing`` on :class:`torch.nn.CrossEntropyLoss`. The spatial
    convolution already enforces ``max_norm``. Adding spectral normalization
    after that constraint can increase the filter norms above this bound.

    Parameters
    ----------
    filter_multipliers : tuple of int, default=(2, 4)
        Spatial and temporal filter counts per input channel (``F``).
        The temporal count also sets the hidden size per LSTM direction.
    kernel_size : int, default=10
        Length of the temporal filters in samples (``K``).
    stride : int, default=2
        Temporal stride in samples (``S``).
    dense_divisors : tuple of int, default=(10, 5)
        Successive integer divisors for the widths ``D1`` and ``D2``.
        The flattened width must be at least their product.
    max_norm : float, default=1.0
        Upper bound for each spatial filter norm.
    drop_prob : float, default=0.5
        Dropout probability after both convolutions and before the logits.
    activation : type[nn.Module], default=nn.PReLU
        Activation class for the convolutional and dense layers.

    References
    ----------
    .. [ssvepnet] Pan, Y., Chen, J., Zhang, Y., and Zhang, Y. (2022).
       An efficient CNN-LSTM network with spectral normalization and label
       smoothing technologies for SSVEP frequency recognition.
       Journal of Neural Engineering, 19(5). doi:10.1088/1741-2552/ac8dc5.
    """

    _time_axis = "fixed"  # The first dense layer spans the recurrent sequence.
    _channel_axis = "fixed"  # Spatial filters span the full montage.

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        filter_multipliers: tuple[int, int] = (2, 4),
        kernel_size: int = 10,
        stride: int = 2,
        dense_divisors: tuple[int, int] = (10, 5),
        max_norm: float = 1.0,
        drop_prob: float = 0.5,
        activation: type[nn.Module] = nn.PReLU,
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

        for name, size in (
            ("n_chans", self.n_chans),
            ("n_outputs", self.n_outputs),
            ("n_times", self.n_times),
            ("kernel_size", kernel_size),
            ("stride", stride),
        ):
            if not isinstance(size, int) or isinstance(size, bool) or size < 1:
                raise ValueError(f"{name} must be a positive integer, got {size}.")
        for name, sizes in (
            ("filter_multipliers", filter_multipliers),
            ("dense_divisors", dense_divisors),
        ):
            if len(sizes) != 2 or any(
                not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in sizes
            ):
                raise ValueError(
                    f"{name} must contain two positive integers, got {sizes}."
                )
        if not math.isfinite(max_norm) or max_norm <= 0:
            raise ValueError(f"max_norm must be finite and positive, got {max_norm}.")
        if not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation}."
            )

        spatial, temporal = (self.n_chans * m for m in filter_multipliers)
        # One step per valid temporal kernel, two hidden vectors per step.
        steps = (self.n_times - kernel_size) // stride + 1
        width = 2 * temporal * steps
        d1 = width // dense_divisors[0]
        d2 = d1 // dense_divisors[1]
        if d2 < 1:
            raise ValueError(
                f"n_times={self.n_times} gives too few steps for kernel_size={kernel_size}, "
                f"stride={stride}, {temporal} filters and dense_divisors={dense_divisors}. "
                "The last hidden layer must have at least one unit."
            )
        self.spatial = nn.Sequential(
            Conv2dWithConstraint(1, spatial, (self.n_chans, 1), max_norm=max_norm),
            nn.BatchNorm2d(spatial),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.temporal = nn.Sequential(
            nn.Conv2d(spatial, temporal, (1, kernel_size), stride=(1, stride)),
            nn.BatchNorm2d(temporal),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.lstm = nn.LSTM(temporal, temporal, batch_first=True, bidirectional=True)
        self.dense = nn.Sequential(
            nn.Linear(width, d1),
            activation(),
            nn.Linear(d1, d2),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.final_layer = nn.Linear(d2, self.n_outputs)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mix electrodes: (batch, spatial, 1, time).
        x = self.spatial(x.unsqueeze(1))
        # Filter and decimate: (batch, filters, 1, steps).
        x = self.temporal(x)
        # Pack each trial in ESNet's filter-major order: (batch, steps, filters).
        x = x.reshape(x.shape[0], x.shape[-1], x.shape[1])
        # Combine forward and reverse states: (batch, steps, 2 * filters).
        x, _ = self.lstm(x)
        # Project all recurrent states: (batch, D2).
        x = self.dense(x.flatten(1))
        # Score each frequency: (batch, n_outputs).
        return self.final_layer(x)
