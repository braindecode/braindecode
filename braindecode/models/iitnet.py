# Authors: Hogeon Seo, Seunghyeok Back, Seongju Lee, Deokhwan Park, Tae Kim,
#          and Kyoobin Lee (original implementation)
# Copyright (c) 2022 GIST-AILAB
# License: MIT
# Adapted from https://github.com/gist-ailab/IITNet-official/tree/4b863ce75b966cbf444d86a2905ce3b3d4e1055d

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin


class IITNet(EEGModuleMixin, nn.Module, license="mit"):
    r"""IITNet from Seo et al. (2020) [iitnet2020]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent`

    :Application: Sleep Staging
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 100 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``IITNet(n_chans=1, n_outputs=5, n_times=30000, sfreq=100)``

    .. versionadded:: 2.2

    The intra- and inter-epoch temporal context network scores the final sleep
    epoch of a sequence from raw single-channel EEG. This port follows the
    released ResNet-50 configuration of the authors' PyTorch code [iitnetcode]_.

    .. figure:: ../_static/model/iitnet_arch.png
       :align: center
       :alt: IITNet architecture
       :width: 700px

       IITNet extracts sub-epoch features with a shared residual encoder and
       aggregates the chronological feature sequence using a bidirectional LSTM.

    .. rubric:: Architecture Overview

    The same one-dimensional residual encoder processes each epoch separately.
    Sub-epoch features retain their chronological order across the epochs::

        (batch, 1, n_times) -> (batch, n_epochs, 1, epoch_samples)
        -> shared residual encoder per epoch -> (batch, D, subepochs)
        -> concatenate in time -> (batch, n_epochs * subepochs, D)
        -> bidirectional LSTM -> (batch, n_epochs * subepochs, 2 * H)
        -> concatenate last forward and first backward states -> (batch, 2 * H)
        -> linear head -> (batch, n_outputs)

    Here ``D = stage_widths[-1] * bottleneck_expansion`` and ``H`` is
    ``lstm_hidden_size``. With the reference settings and 3000 samples per epoch,
    the encoder produces 47 sub-epoch features of width 128 per epoch.

    .. rubric:: Macro Components

    ``IITNet.initial_layer``, ``IITNet.layer1`` through ``IITNet.layer4``
        **Operations.** A convolution and max pool, followed by four stages of
        bottleneck residual blocks (3, 4, 6, 3 blocks by default). An additional
        max pool follows stage two. The first block of a stage projects its
        shortcut when the width or stride changes. **Role.** Extract
        time-local representations of raw EEG within each epoch.

    ``IITNet.dropout`` and ``IITNet.lstm``
        **Operations.** Apply dropout to the encoded features, concatenate
        the ordered sub-epochs, and run a two-layer bidirectional LSTM.
        **Role.** Model temporal context within and across consecutive epochs.

    ``IITNet.final_layer``
        **Operations.** Concatenate the last forward LSTM state and first
        backward state, then apply a linear classifier. **Role.** Score the
        target sleep epoch using the whole input sequence.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** strided convolutions learn sub-epoch features; the LSTM
      integrates their temporal context.
    - **Spatial:** the model uses exactly one EEG channel.
    - **Spectral:** the convolution filters are learned from the time-domain
      signal.

    .. rubric:: Additional Mechanisms

    - Supply the epochs consecutively along the time axis. ``n_times`` is the
      total sample count, with ``n_times // n_epochs`` samples per epoch.
    - The official Sleep-EDF configurations use ``seq_len=1`` or ``seq_len=10``,
      30-second epochs at 100 Hz, EEG Fpz-Cz and five sleep stages (W, N1, N2,
      N3, REM). The loader uses the last epoch label (``target_idx=-1``).
      The reference preprocessing removes movement/unknown stages, merges N3/N4,
      retains 30-minute wake margins and scales EEG in volts by 100.
    - Epochs pass through the encoder separately, preserving the reference
      batch-normalization and dropout behavior during training. The LSTM uses
      PyTorch's implicit zero initial states on the input device.

    Parameters
    ----------
    n_epochs : int, default=10
        Number of consecutive epochs in an input window (reference ``seq_len``).
        Must divide ``n_times``; use 1 for the single-epoch configuration.
    stem_filters : int, default=16
        Output channels of the initial convolution.
    stem_kernel_size : int, default=7
        Odd kernel size of the initial convolution.
    stem_stride : int, default=2
        Stride of the initial convolution.
    pool_kernel_size : int, default=3
        Odd kernel size of both max-pooling layers.
    pool_stride : int, default=2
        Stride of both max-pooling layers.
    stage_widths : sequence of int, default=(16, 16, 32, 32)
        Inner bottleneck channels of the four residual stages.
    stage_blocks : sequence of int, default=(3, 4, 6, 3)
        Number of bottleneck blocks in each stage.
    stage_strides : sequence of int, default=(1, 2, 2, 2)
        Stride of the first bottleneck in each stage.
    bottleneck_expansion : int, default=4
        Multiplier from each bottleneck's inner channels to its output channels.
    bottleneck_kernel_size : int, default=3
        Odd temporal kernel size of the middle convolution in each bottleneck.
    lstm_hidden_size : int, default=128
        LSTM hidden size in each direction (reference ``hidden_dim``).
    lstm_num_layers : int, default=2
        Number of stacked bidirectional LSTM layers.
    drop_prob : float, default=0.5
        Dropout on the encoder output (reference ``dropout_rate``).
    activation : type[nn.Module], default=nn.ReLU
        Activation used in the encoder.

    References
    ----------
    .. [iitnet2020] Seo, H., Back, S., Lee, S., Park, D., Kim, T., & Lee, K.
       (2020). Intra- and inter-epoch temporal context network (IITNet) using
       sub-epoch features for automatic sleep scoring on raw single-channel EEG.
       Biomedical Signal Processing and Control, 61, 102037.
       https://doi.org/10.1016/j.bspc.2020.102037
    .. [iitnetcode] GIST-AILAB. Official IITNet implementation (MIT License).
       https://github.com/gist-ailab/IITNet-official/tree/4b863ce75b966cbf444d86a2905ce3b3d4e1055d
    """

    _time_axis = "fixed"  # A configured sequence of equally sized epochs.
    _channel_axis = "fixed"  # Single-channel encoder.

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_epochs: int = 10,
        stem_filters: int = 16,
        stem_kernel_size: int = 7,
        stem_stride: int = 2,
        pool_kernel_size: int = 3,
        pool_stride: int = 2,
        stage_widths: Sequence[int] = (16, 16, 32, 32),
        stage_blocks: Sequence[int] = (3, 4, 6, 3),
        stage_strides: Sequence[int] = (1, 2, 2, 2),
        bottleneck_expansion: int = 4,
        bottleneck_kernel_size: int = 3,
        lstm_hidden_size: int = 128,
        lstm_num_layers: int = 2,
        drop_prob: float = 0.5,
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

        if self.n_chans != 1:
            raise ValueError(f"n_chans ({self.n_chans}) must be 1 for IITNet.")
        positive = {
            "n_epochs": n_epochs,
            "stem_filters": stem_filters,
            "stem_stride": stem_stride,
            "pool_stride": pool_stride,
            "bottleneck_expansion": bottleneck_expansion,
            "lstm_hidden_size": lstm_hidden_size,
            "lstm_num_layers": lstm_num_layers,
        }
        for name, value in positive.items():
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} ({value}) must be a positive integer.")
        if self.n_times < n_epochs or self.n_times % n_epochs:
            raise ValueError(
                f"n_times ({self.n_times}) must be a positive multiple of n_epochs ({n_epochs})."
            )
        for name, kernel in (
            ("stem_kernel_size", stem_kernel_size),
            ("pool_kernel_size", pool_kernel_size),
            ("bottleneck_kernel_size", bottleneck_kernel_size),
        ):
            if not isinstance(kernel, int) or kernel < 1 or kernel % 2 == 0:
                raise ValueError(f"{name} ({kernel}) must be a positive odd integer.")
        for name, values in (
            ("stage_widths", stage_widths),
            ("stage_blocks", stage_blocks),
            ("stage_strides", stage_strides),
        ):
            if len(values) != 4 or any(not isinstance(v, int) or v < 1 for v in values):
                raise ValueError(
                    f"{name} ({values}) must contain four positive integers."
                )
        if not 0 <= drop_prob <= 1:
            raise ValueError(f"drop_prob ({drop_prob}) must be between 0 and 1.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"activation ({activation}) must be an nn.Module class.")

        self.n_epochs = n_epochs
        self.epoch_samples = self.n_times // n_epochs
        self.lstm_hidden_size = lstm_hidden_size
        # Odd kernels have symmetric padding; strided layers preserve ceil(T/stride).
        self.initial_layer = nn.Sequential(
            nn.Conv1d(
                1,
                stem_filters,
                stem_kernel_size,
                stem_stride,
                stem_kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm1d(stem_filters),
            activation(),
            nn.MaxPool1d(pool_kernel_size, pool_stride, pool_kernel_size // 2),
        )
        stages = []
        in_channels = stem_filters
        for width, n_blocks, stride in zip(stage_widths, stage_blocks, stage_strides):
            blocks = []
            for index in range(n_blocks):
                blocks.append(
                    _BottleneckBlock(
                        in_channels=in_channels,
                        width=width,
                        stride=stride if index == 0 else 1,
                        expansion=bottleneck_expansion,
                        kernel_size=bottleneck_kernel_size,
                        activation=activation,
                    )
                )
                in_channels = width * bottleneck_expansion
            stages.append(nn.Sequential(*blocks))
        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        self.maxpool = nn.MaxPool1d(
            pool_kernel_size, pool_stride, pool_kernel_size // 2
        )
        self.dropout = nn.Dropout(drop_prob)
        self.lstm = nn.LSTM(
            in_channels,
            lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.final_layer = nn.Linear(2 * lstm_hidden_size, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Apply the reference encoder's convolution initialization."""
        # The reference initializes convolution weights with fan-out Kaiming normal.
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return sleep-stage logits for the last epoch of each input sequence."""
        # Recover the epoch boundaries: (batch, epochs, 1, samples_per_epoch).
        epochs = x.reshape(x.shape[0], self.n_epochs, 1, self.epoch_samples)
        subepochs = []
        for index in range(self.n_epochs):
            # Encode one epoch at a time: (batch, channels, subepoch_samples).
            features = self.initial_layer(epochs[:, index])
            # First residual stage: (batch, stage_widths[0] * expansion, stage1_time).
            features = self.layer1(features)
            # Second residual stage: (batch, stage_widths[1] * expansion, stage2_time).
            features = self.layer2(features)
            # Additional temporal downsampling: (batch, channels, pooled_time).
            features = self.maxpool(features)
            # Third residual stage: (batch, stage_widths[2] * expansion, stage3_time).
            features = self.layer3(features)
            # Fourth residual stage: (batch, D, subepochs).
            features = self.layer4(features)
            # Regularize the epoch representation: (batch, D, subepochs).
            features = self.dropout(features)
            # Put sub-epochs in temporal order: (batch, subepochs, D).
            subepochs.append(features.transpose(1, 2))
        # Join the chronological sub-epoch features: (batch, epochs * subepochs, D).
        sequence = torch.cat(subepochs, dim=1)
        # Model temporal context in both directions: (batch, sequence, 2 * H).
        context, _ = self.lstm(sequence)
        # Read the final state of each direction: (batch, 2 * H).
        endpoints = torch.cat(
            (
                context[:, -1, : self.lstm_hidden_size],
                context[:, 0, self.lstm_hidden_size :],
            ),
            dim=1,
        )
        # Classify the final sleep epoch: (batch, n_outputs).
        return self.final_layer(endpoints)


class _BottleneckBlock(nn.Module):
    """Projected 1-D ResNet bottleneck from ``(batch, in_channels, time)``.

    The shared residual wrapper adds an unchanged input; this block can project
    the shortcut in both width and stride, then activates the residual sum.
    Its output is ``(batch, width * expansion, ceil(time / stride))``.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        width: int,
        stride: int,
        expansion: int,
        kernel_size: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        out_channels = width * expansion
        self.conv1 = nn.Conv1d(in_channels, width, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(width)
        self.conv2 = nn.Conv1d(
            width, width, kernel_size, stride, kernel_size // 2, bias=False
        )
        self.bn2 = nn.BatchNorm1d(width)
        self.conv3 = nn.Conv1d(width, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm1d(out_channels)
        self.relu = activation()
        self.downsample = (
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reduce the input width: (batch, width, time).
        out = self.relu(self.bn1(self.conv1(x)))
        # Learn temporal features: (batch, width, ceil(time / stride)).
        out = self.relu(self.bn2(self.conv2(out)))
        # Expand the channels: (batch, width * expansion, ceil(time / stride)).
        out = self.bn3(self.conv3(out))
        # Project the shortcut if needed, then activate the sum: same shape as out.
        return self.relu(out + self.downsample(x))
