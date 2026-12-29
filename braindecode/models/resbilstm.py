"""
ResBiLSTM: a residual and bidirectional LSTM network for epileptic seizure
detection from Wei Zhao et al. (2024).
"""

# Authors: Wei Zhao <zhaowei701@163.com>
#          Wang Chenzhang <shiheitianela@126.com> (braindecode adaptation)
# License: BSD-3-Clause

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from braindecode.models.base import EEGModuleMixin


class ResBiLSTM(EEGModuleMixin, nn.Module):
    r"""ResBiLSTM from Zhao et al. (2024) [resbilstm]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent`

    .. figure:: ../_static/model/resbilstm_arch.jpg
       :align: center
       :alt: ResBiLSTM architecture
       :width: 1000px

       Structure of ResBiLSTM: (A) LSTM unit, (B) bidirectional LSTM, and
       (C) overall seizure detection pipeline of three 1-D residual blocks
       with dropout, a bidirectional LSTM and a two-layer classifier.
       Reproduced from Fig. 2 of [resbilstm]_ (CC BY 4.0).

    .. versionadded:: 2.2.0

    Residual and bidirectional LSTM for epileptic seizure detection.

    ResBiLSTM detects epileptic seizures from single- or multi-channel EEG
    windows. A stack of three one-dimensional residual blocks extracts local
    temporal features while progressively downsampling the signal, and a
    bidirectional LSTM then models temporal dependencies. The final hidden
    states of the two LSTM directions are concatenated and passed through two
    fully connected layers to produce the class logits.

    .. rubric:: Architecture Overview

    .. code-block:: text

        input (batch, n_chans, n_times)
          -> residual block (n_chans -> 128, stride 2)  -> (batch, 128, n_times/2)
          -> residual block (128 -> 128, stride 1)      -> (batch, 128, n_times/2)
          -> residual block (128 -> 256, stride 2)      -> (batch, 256, n_times/4)
          -> transpose to (batch, n_times/4, 256)
          -> bidirectional LSTM (hidden 64)            -> (batch, n_times/4, 128)
          -> last hidden states concatenated           -> (batch, 128)
          -> FC1 (128) + ReLU -> FC2                   -> (batch, n_outputs)

    .. rubric:: Macro Components

    ``blocks`` : the three residual blocks, each followed by dropout.
    ``lstm`` : single-layer bidirectional LSTM over the residual features.
    ``final_layer`` : dropout, a hidden fully connected layer, activation,
        dropout and the output linear layer.

    The default widths ``(128, 128, 256)``, the LSTM size ``64`` and the first
    fully connected width ``128`` reproduce the M5 configuration reported in
    the paper.

    .. rubric:: Input Requirements

    - Input tensor shape: ``(batch_size, n_chans, n_times)``.
    - ``n_chans`` is fixed at construction; ``n_times`` is fixed and must be at
      least the product of the block strides (4 by default).

    .. rubric:: Differences from the Reference Implementation

    - The first residual block accepts ``n_chans`` input channels instead of
      the single channel of the original Bonn code, so the same model runs on
      multi-channel EEG.
    - The reference parameter names ``classify_number``, ``number_RnnCell`` and
      ``number_fc1`` map to ``n_outputs``, ``n_rnn_cells`` and ``n_fc`` here.
    - The reference's two dropouts around the first fully connected layer stay on
      in evaluation mode; here ``model.eval()`` turns them off. With them off, the
      outputs are equal for the same weights.

    Parameters
    ----------
    block_filters : tuple[int, int, int], default=(128, 128, 256)
        Output channels of the three residual blocks.
    block_strides : tuple[int, int, int], default=(2, 1, 2)
        Stride of each residual block; the product divides the window by 4.
    kernel_size : int, default=5
        Size of the 1D convolutions; must be odd for "same" padding.
    n_rnn_cells : int, default=64
        Hidden size of the bidirectional LSTM.
    n_fc : int, default=128
        Width of the first fully connected layer.
    drop_prob : float, default=0.2
        Dropout probability after each residual block and after the LSTM.
    final_drop_prob : float, default=0.5
        Dropout probability before the output layer.
    activation : type[nn.Module], default=nn.ReLU
        Activation class used inside the residual blocks and the classifier.

    References
    ----------
    .. [resbilstm] Zhao, W., Wang, W.-F., Patnaik, L. M., Zhang, B.-C.,
       Weng, S.-J., Xiao, S.-X., Wei, D.-Z. and Zhou, H.-F. (2024).
       Residual and bidirectional LSTM for epileptic seizure detection.
       Frontiers in Computational Neuroscience, 18, 1415967.
       doi: 10.3389/fncom.2024.1415967
    """

    _time_axis = "fixed"  # fixed: BiLSTM collapses time into the final hidden state
    _channel_axis = "fixed"  # fixed: blocks.0.conv1.weight

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        block_filters: tuple[int, int, int] = (128, 128, 256),
        block_strides: tuple[int, int, int] = (2, 1, 2),
        kernel_size: int = 5,
        n_rnn_cells: int = 64,
        n_fc: int = 128,
        drop_prob: float = 0.2,
        final_drop_prob: float = 0.5,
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

        if len(block_filters) != len(block_strides):
            raise ValueError(
                "block_filters and block_strides must have the same length, got "
                f"{len(block_filters)} and {len(block_strides)}."
            )
        if len(block_filters) == 0 or any(f < 1 for f in block_filters):
            raise ValueError(
                f"block_filters must be non-empty and positive, got {block_filters}."
            )
        if any(s < 1 for s in block_strides):
            raise ValueError(f"block_strides must all be >= 1, got {block_strides}.")
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError(
                f"kernel_size must be a positive odd number, got {kernel_size}."
            )
        if n_rnn_cells < 1:
            raise ValueError(f"n_rnn_cells must be >= 1, got {n_rnn_cells}.")
        if n_fc < 1:
            raise ValueError(f"n_fc must be >= 1, got {n_fc}.")
        if not (0.0 <= drop_prob < 1.0):
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")
        if not (0.0 <= final_drop_prob < 1.0):
            raise ValueError(
                f"final_drop_prob must be in [0, 1), got {final_drop_prob}."
            )

        self.block_filters = tuple(block_filters)
        self.block_strides = tuple(block_strides)
        self.kernel_size = kernel_size
        self.n_rnn_cells = n_rnn_cells
        self.n_fc = n_fc
        self.drop_prob = drop_prob
        self.final_drop_prob = final_drop_prob
        self.activation = activation

        blocks = []
        in_chans = self.n_chans
        for out_chans, stride in zip(self.block_filters, self.block_strides):
            blocks.append(
                _ResidualBlock(in_chans, out_chans, kernel_size, stride, activation)
            )
            blocks.append(nn.Dropout(drop_prob))
            in_chans = out_chans
        self.blocks = nn.Sequential(*blocks)

        self.lstm = nn.LSTM(in_chans, n_rnn_cells, batch_first=True, bidirectional=True)
        self.final_layer = nn.Sequential(
            nn.Dropout(drop_prob),
            nn.Linear(2 * n_rnn_cells, n_fc),
            activation(),
            nn.Dropout(final_drop_prob),
            nn.Linear(n_fc, self.n_outputs),
        )

        self._min_n_times = math.prod(self.block_strides)
        self._check_declared_n_times()

    def forward(self, x: Tensor) -> Tensor:
        """Pass the input through the residual blocks, BiLSTM and classifier."""
        x = self.blocks(x)  # (batch, block_filters[-1], ~n_times/4)
        x = x.transpose(1, 2)  # (batch, seq_len, block_filters[-1])
        _, (h, _) = self.lstm(x)  # h: (2, batch, n_rnn_cells)
        x = torch.cat([h[0], h[1]], dim=1)  # (batch, 2 * n_rnn_cells)
        return self.final_layer(x)  # (batch, n_outputs)


class _ResidualBlock(nn.Module):
    """Residual block: two 1D convolutions plus a skip connection.

    Paper-faithful kernel-5 1D residual block (``same`` padding, BN, 1x1
    stride downsampling); no shared braindecode.modules block matches it.

    Steps (``x`` in, ``out`` out):

        x -> conv1 -> BN -> act -> conv2 -> BN -> +downsample(x) -> act -> out

    Input shape: ``(batch, in_channels, length)``.
    Output shape: ``(batch, out_channels, length // stride)``.
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride, activation):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.activation = activation()
        padding = kernel_size // 2  # "same" padding for odd kernels

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            stride=stride,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            padding=padding,
            stride=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        identity = self.downsample(x)  # align the skip to the output shape
        out = self.activation(self.bn1(self.conv1(x)))  # conv1 -> BN -> act
        out = self.bn2(self.conv2(out))  # conv2 -> BN
        out = out + identity  # add the residual
        return self.activation(out)  # final activation
