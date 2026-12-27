# Copyright (c) 2024 xjtu-eeg
# Adapted from XJTU-EEG/LibEER, LibEER/models/CDCN.py.
# License: MIT (see NOTICE.txt)

from __future__ import annotations

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin


class CDCN(EEGModuleMixin, nn.Module, license="mit"):
    """CDCN from Gao et al. (2021) [gao2021cdcn]_.

    :bdg-success:`Convolution` :bdg-dark-line:`Channel`

    .. versionadded:: 2.2.0

    This channel-fused dense convolutional network follows LibEER [libeercdcn]_.
    Pass one ordered feature vector per electrode. Set ``n_times`` to its
    length (five in LibEER). Keep the electrode order, feature order and
    scaling consistent across examples.

    .. rubric:: Architecture Overview

    For 62 electrodes, five features and the default configuration::

        Input                             (batch, 62, 5)
        Feature fusion                    (batch, 24, 62, 1)
        Dense block 1 and transition      (batch, 96, 31, 1)
        Dense block 2 and transition      (batch, 168, 16, 1)
        Dense block 3 and normalization   (batch, 240, 16, 1)
        Global average and dropout        (batch, 240)
        Linear classifier                 (batch, n_outputs)

    .. rubric:: Macro Components

    - ``CDCN.stem``. **Operations.** Convolve across each electrode's features,
      normalize and activate. **Role.** Learn the same feature mixtures at
      every electrode.
    - ``CDCN.blocks``. **Operations.** Append each new convolution's maps
      to its input. Between blocks, mix maps with a pointwise convolution
      and max pool over electrodes. **Role.** Reuse local patterns while
      increasing the span of each response.
    - ``CDCN.final_layer``. **Operations.** Project the averaged maps.
      **Role.** Return unnormalized class scores.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal. Each example summarizes one window. Do not resample the
      feature axis.
    - Spatial. Neighbors are consecutive rows. The second transition
      appends one zero row before pooling to retain the last unpaired
      electrode group at the default pool size.
    - Spectral. Compute features such as band power before calling the model.

    .. rubric:: Additional Mechanisms

    The stem spans all supplied features, generalizing LibEER's five-wide
    kernel. Both dropout sites switch off in evaluation. LibEER's functional
    calls sample masks in both modes. In training, a batch of one needs at
    least two rows after pooling for batch normalization (six input
    electrodes with the defaults).

    Parameters
    ----------
    growth_rate : int, default=12
        Maps added per dense layer. The stem produces twice this number.
    block_layers : tuple of three int, default=(6, 6, 6)
        Number of convolutions in each dense block.
    kernel_size : int, default=3
        Odd width of each dense convolution along the electrode axis.
    pool_size : int, default=2
        Width and stride of both electrode pools. Requires at least
        ``pool_size`` electrodes.
    dense_drop_prob : float, default=0.5
        Dropout probability on new feature maps before concatenation.
    drop_prob : float, default=0.5
        Classifier dropout probability (``dropout`` in LibEER's YAML).
    activation : type of nn.Module, default=nn.ReLU
        Activation after each batch normalization.

    References
    ----------
    .. [gao2021cdcn] Gao, Z. et al. (2021). A Channel-Fused Dense Convolutional
       Network for EEG-Based Emotion Recognition. IEEE Transactions on
       Cognitive and Developmental Systems. https://doi.org/10.1109/TCDS.2020.2976112
    .. [libeercdcn] LibEER, CDCN.
       https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/CDCN.py
    """

    _time_axis = "fixed"  # fixed: stem.0.weight spans the feature vector
    _channel_axis = "fixed"  # fixed: ordered electrode neighborhoods

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        growth_rate: int = 12,
        block_layers: tuple[int, int, int] = (6, 6, 6),
        kernel_size: int = 3,
        pool_size: int = 2,
        dense_drop_prob: float = 0.5,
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
        if not isinstance(block_layers, (list, tuple)) or len(block_layers) != 3:
            raise ValueError(f"block_layers={block_layers} must have three entries.")
        for name, size in (
            ("growth_rate", growth_rate),
            ("pool_size", pool_size),
            ("kernel_size", kernel_size),
            ("n_times", self.n_times),
            ("n_outputs", self.n_outputs),
            ("n_chans", self.n_chans),
            *(("block_layers", n) for n in block_layers),
        ):
            if not isinstance(size, int) or isinstance(size, bool) or size < 1:
                raise ValueError(f"{name}={size} must be a positive integer.")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size={kernel_size} must be odd.")
        if self.n_chans < pool_size:
            raise ValueError(
                f"n_chans={self.n_chans} must be at least pool_size={pool_size}."
            )
        for name, p in (("dense_drop_prob", dense_drop_prob), ("drop_prob", drop_prob)):
            if not isinstance(p, (int, float)) or not 0 <= p < 1:
                raise ValueError(f"{name}={p} must be in [0, 1).")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"activation={activation} must be an nn.Module class.")

        self.on_non_divisible = "error"
        # First pool drops incomplete windows, second pads by pool_size - 1.
        self.pooled_rows = (self.n_chans // pool_size + pool_size - 1) // pool_size
        width = 2 * growth_rate
        self.stem = nn.Sequential(
            nn.Conv2d(1, width, (1, self.n_times), bias=False),
            nn.BatchNorm2d(width),
            activation(),
        )
        self.blocks = nn.Sequential()
        for i, count in enumerate(block_layers):
            block = nn.Sequential()
            for _ in range(count):
                block.append(
                    _DenseLayer(
                        nn.BatchNorm2d(width),
                        activation(),
                        nn.Conv2d(
                            width,
                            growth_rate,
                            (kernel_size, 1),
                            padding=(kernel_size // 2, 0),
                            bias=False,
                        ),
                        nn.Dropout(float(dense_drop_prob)),
                    )
                )
                width += growth_rate
            if i < 2:
                block.extend(
                    [nn.BatchNorm2d(width), activation(), nn.Conv2d(width, width, 1)]
                )
                if i == 1:
                    block.append(nn.ZeroPad2d((0, 0, 0, pool_size - 1)))
                block.append(nn.MaxPool2d((pool_size, 1)))
            self.blocks.append(block)
        self.tail = nn.Sequential(nn.BatchNorm2d(width), activation())
        self.dropout = nn.Dropout(float(drop_prob))
        self.final_layer = nn.Linear(width, self.n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.pooled_rows == 1 and x.size(0) == 1:
            raise ValueError("CDCN training needs batch size > 1 with one pooled row.")
        # Mix features independently at each electrode: (batch, 2 * growth_rate, C, 1).
        x = self.stem(x.unsqueeze(1))
        # Grow maps and reduce the electrode axis: (batch, width, pooled_rows, 1).
        x = self.blocks(x)
        # Normalize and activate the final maps: (batch, width, pooled_rows, 1).
        x = self.tail(x)
        # Average over electrode groups: (batch, width).
        x = x.mean(dim=(2, 3))
        # Regularize the pooled features during training: (batch, width).
        x = self.dropout(x)
        # Class scores: (batch, n_outputs).
        return self.final_layer(x)


class _DenseLayer(nn.Sequential):
    """Normalize, activate, convolve and drop new maps before concatenation.

    Input (batch, width, rows, 1) becomes (batch, width + growth_rate, rows, 1).
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_new = x
        for layer in self:
            # Compute the new branch: (batch, width or growth_rate, rows, 1).
            x_new = layer(x_new)
        # Append responses: (batch, width + growth_rate, rows, 1).
        return torch.cat((x, x_new), dim=1)
