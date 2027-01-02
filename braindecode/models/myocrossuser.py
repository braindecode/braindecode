# License: MIT (see NOTICE.txt)
# Adapted from LibEMG's DiscreteClassifier. The raw template is windowed here.
"""Discrete surface EMG gestures from overlapping Myo armband windows."""

from __future__ import annotations

from typing import Annotated

import torch
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode._validation import (
    Fraction,
    Probability,
    Sizes,
    check_bounds,
    check_same_length,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import MLP


class MyoCrossUser(EEGModuleMixin, nn.Module, license="mit"):
    r"""MyoCrossUser from Eddy et al. (2026) [myoeddy]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent`

    :Application: Gesture recognition (sEMG)
    :Modality: sEMG
    :Task: Prediction
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``MyoCrossUser(n_chans=8, n_outputs=2, n_times=250, sfreq=200.0)``

    .. versionadded:: 2.2

    The LibEMG classifier [myolibemg]_ combines a short-window convolutional
    encoder with a three-layer GRU [myodiscrete]_. Supply one segmented,
    fixed-duration sEMG template per example. The network returns logits
    from randomly initialized weights. Gesture detection and calibration
    are outside the model.

    .. figure:: ../_static/model/myocrossuser_arch.png
       :align: center
       :alt: MyoCrossUser Architecture
       :width: 100%

    .. rubric:: Architecture Overview

    For C channels and T samples, the defaults give W = 1 + (T - 10) // 5
    complete windows. For example, a 250-sample template has 49 windows::

        Raw template                     (batch, C, T)
        Overlapping windows              (batch, W, C, 10)
        Three convolution and pool steps (batch * W, 64, 1)
        GRU over window embeddings       (batch, W, 128)
        Last valid output                (batch, 128)
        Three activated linear maps      (batch, 32)
        Linear classifier                (batch, n_outputs)

    .. rubric:: Macro Components

    - ``MyoCrossUser.conv_layers``. **Operations.** Convolution, batch
      normalization, activation, max pooling and dropout in each block.
      **Role.** Encode short bursts jointly across channels.
    - ``MyoCrossUser.temporal``. **Operations.** Run a unidirectional GRU
      over the flattened window embeddings. **Role.** Summarize the gesture
      up to the last complete window.
    - ``MyoCrossUser.mlp`` and ``MyoCrossUser.final_layer``.
      **Operations.** Activated linear layers followed by a linear readout.
      **Role.** Map the selected state to gesture logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal. At 200 Hz the defaults cover 50 ms every 25 ms. Incomplete
      trailing windows are dropped.
    - Spatial. The reference uses eight channels in armband order. Keep
      placement, channel order and amplitude units consistent across users.
    - Spectral. Supply raw time samples. The temporal filters are learned.

    .. rubric:: Additional Mechanisms

    Right-pad shorter gestures and pass ``lengths`` as the number of
    complete windows per gesture. As in DiscreteMCI, padding becomes
    zero windows before batch normalization. The six reference labels
    in index order are nothing, close, flexion, extension, open and pinch.

    Parameters
    ----------
    window_size : int, default=10
        Samples per window. Must cover all pooling operations.
    window_increment : int, default=5
        Sample step between successive windows.
    conv_out_channels : sequence of int, default=(16, 32, 64)
        Output channels per convolution.
    conv_kernel_sizes : sequence of int, default=(3, 3, 3)
        Kernel lengths in samples at each layer.
    pool_size : int, default=2
        Width and stride of each max pool.
    temporal_hidden_size : int, default=128
        GRU hidden state width.
    temporal_layers : int, default=3
        Number of stacked GRU layers.
    mlp_layers : sequence of int, default=(128, 64, 32)
        Widths of the three activated linear layers.
    activation : type of nn.Module, default=nn.ReLU
        Activation after normalization and each hidden linear layer.
    drop_prob : float, default=0.2
        Dropout after each pool and between GRU layers.
    batch_norm_eps : float, default=1e-5
        Stability term in batch normalization.
    batch_norm_momentum : float, default=0.1
        Weight of new observations in running statistics.

    References
    ----------
    .. [myoeddy] Eddy, E., Campbell, E., Bateman, S. & Scheme, E. (2026).
       Comparing Temporal Deep Learning Architectures for Discrete
       Cross-User Myoelectric Control. Preprint, Section II.B.
       https://doi.org/10.48550/arXiv.2610.37374
    .. [myolibemg] LibEMG, DiscreteClassifier and Myo gesture labels.
       https://github.com/LibEMG/libemg/blob/c9b0bdc5ceadb2b36bcb2f006877e5ba1b4b974b/libemg/_discrete_models/MyoCrossUser.py
    .. [myodiscrete] Eddy, E. DiscreteMCI training configuration.
       https://github.com/eeddy/DiscreteMCI/blob/de74fff0cfb5b9b5ed9b3a0933eaf27ce2afa80b/train_model.py
    """

    _time_axis = "fixed"  # fixed: padded template and GRU step count
    _channel_axis = "fixed"  # fixed: conv_layers.0.weight

    def __init__(
        self,
        n_outputs: PositiveInt | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        window_size: PositiveInt = 10,
        window_increment: PositiveInt = 5,
        conv_out_channels: Sizes = (16, 32, 64),
        conv_kernel_sizes: Sizes = (3, 3, 3),
        pool_size: PositiveInt = 2,
        temporal_hidden_size: PositiveInt = 128,
        temporal_layers: PositiveInt = 3,
        mlp_layers: tuple[PositiveInt, PositiveInt, PositiveInt] = (128, 64, 32),
        activation: Annotated[type[nn.Module], Field()] = nn.ReLU,
        drop_prob: Fraction = 0.2,
        batch_norm_eps: PositiveFloat = 1e-5,
        batch_norm_momentum: Probability = 0.1,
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
        check_same_length(
            conv_out_channels=conv_out_channels,
            conv_kernel_sizes=conv_kernel_sizes,
        )
        stride = pool_size ** len(conv_out_channels)
        check_bounds(pool_stride=stride, window_size=window_size)
        check_bounds(window_size=window_size, n_times=self.n_times)

        self.window_size = window_size
        self.window_increment = window_increment
        self.n_windows = 1 + (self.n_times - window_size) // window_increment
        self.conv_layers = nn.Sequential()
        channels = self.n_chans
        for width, kernel in zip(conv_out_channels, conv_kernel_sizes):
            self.conv_layers.extend(
                [
                    nn.Conv1d(channels, width, kernel, padding="same"),
                    nn.BatchNorm1d(
                        width, eps=batch_norm_eps, momentum=batch_norm_momentum
                    ),
                    activation(),
                    nn.MaxPool1d(pool_size),
                    nn.Dropout(drop_prob),
                ]
            )
            channels = width
        # Each non-overlapping pool divides the sample count by pool_size.
        self.temporal = nn.GRU(
            channels * (window_size // stride),
            temporal_hidden_size,
            num_layers=temporal_layers,
            batch_first=True,
            dropout=drop_prob if temporal_layers > 1 else 0.0,
        )
        self.mlp = nn.Sequential(
            MLP(
                temporal_hidden_size,
                hidden_features=mlp_layers[:-1],
                out_features=mlp_layers[-1],
                activation=activation,
            ),
            activation(),
        )
        self.final_layer = nn.Linear(mlp_layers[-1], self.n_outputs)

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Classify templates using optional valid window counts.

        Parameters
        ----------
        x : torch.Tensor
            Right-padded templates of shape (batch, n_chans, n_times).
        lengths : torch.Tensor | None, default=None
            Int64 window counts of shape (batch,) on the input device,
            from one to the number of complete windows. Omit for full templates.
            Validate counts before calling a compiled or exported model.
        """
        # Extract complete windows, (batch, W, channels, window_size).
        x = x.unfold(-1, self.window_size, self.window_increment).transpose(1, 2)
        if lengths is not None:
            if (
                lengths.ndim != 1
                or lengths.size(0) != x.size(0)
                or lengths.dtype != torch.long
            ):
                raise ValueError(
                    "lengths must contain one int64 window count per template."
                )
            if lengths.device != x.device:
                raise ValueError("lengths must be on the input device.")
            # Check before updating batch statistics. Export cannot branch on values.
            if not torch.compiler.is_compiling() and bool(
                ((lengths < 1) | (lengths > self.n_windows)).any()
            ):
                raise ValueError(f"lengths must be between 1 and {self.n_windows}.")
            # Replace whole padded windows before normalization, same shape.
            valid = torch.arange(self.n_windows, device=x.device) < lengths[:, None]
            x = x.masked_fill(~valid[:, :, None, None], 0)
        # Encode windows independently, (batch * W, filters, pooled samples).
        x = self.conv_layers(x.flatten(0, 1))
        # Concatenate filter responses in each window, (batch, W, features).
        x = x.reshape(-1, self.n_windows, x.size(1) * x.size(2))
        # Integrate the ordered window features, (batch, W, hidden).
        x, _ = self.temporal(x)
        if lengths is None:
            # Read the final step of every full template, (batch, hidden).
            x = x[:, -1]
        else:
            # Select each gesture's last valid step, (batch, hidden).
            index = (lengths - 1).view(-1, 1, 1).expand(-1, 1, x.size(2))
            x = x.gather(1, index).squeeze(1)
        # Project the gesture state, (batch, mlp_layers[-1]).
        x = self.mlp(x)
        # Return class logits, (batch, n_outputs).
        return self.final_layer(x)
