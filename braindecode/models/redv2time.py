# Author: Nicolás I. Tapia Rivas
# License: MIT
# Adapted from https://github.com/nicolasigor/Sleep-EEG-Event-Detector/tree/24322278e3f3ef7535413a65a61fffc3ce4f4e01/sleeprnn/nn
"""Single-channel sleep event segmentation with REDv2-Time."""

from __future__ import annotations

import math
from typing import Annotated

import torch
from pydantic import Field, NonNegativeInt, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Fraction, OddInt, check_divisible


class REDv2Time(EEGModuleMixin, nn.Module, license="mit"):
    r"""REDv2-Time from Tapia-Rivas et al. (2024) [redv2]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent`

    :Application: Sleep Events
    :Modality: EEG
    :Task: Event Detection
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``REDv2Time(n_chans=1, n_outputs=2, n_times=5040)``

    .. versionadded:: 2.2

    The Sleep EEG Event Detector (SEED) [redcode]_ uses a separate binary
    model for each event type. Train with ``n_outputs=2`` for background
    versus K-complex, or background versus sleep spindle. Supply one
    filtered, normalized channel at 200 Hz. The MASS K-complex pipeline
    uses C3-CLE. Include 2.6 s of context on each side of a 20 s page
    (``n_times=5040``). Exclude the context from the target.

    .. figure:: ../_static/model/redv2time_arch.png
       :align: center
       :alt: REDv2Time Architecture
       :width: 100%

    .. rubric:: Architecture Overview

    With the reference settings, the sequence of shapes is::

        EEG with context        (batch, 1, 5040)
        Stem and average pool   (batch, 64, 2520)
        Dilated stage and pool  (batch, 128, 1260)
        Dilated stage and pool  (batch, 256, 630)
        First crop              (batch, 256, 600)
        Two bidirectional LSTMs (batch, 600, 512)
        Second crop and hidden  (batch, 128, 500)
        Logits                  (batch, n_outputs, 500)

    .. rubric:: Macro Components

    - **REDv2Time.stem**. Two temporal convolutions extract local features.
    - **REDv2Time.stages**. Each stage concatenates four pairs of dilated
      convolutions before pooling. The branch widths at dilations 1, 2, 4
      and 8 are respectively half, a quarter, an eighth and an eighth of
      the stage width.
    - **REDv2Time.lstm1** and **REDv2Time.lstm2**. Bidirectional recurrence
      uses context from both ends of the page to resolve transient events.
    - **REDv2Time.hidden** and **REDv2Time.final_layer**. Pointwise
      convolutions map each remaining frame to unnormalized class scores.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time**. Default frame i labels samples :math:`[520+8i,528+8i)`.
      Two crops remove convolutional and recurrent context in turn.
    - **Space**. One EEG derivation per input.
    - **Frequency**. Dilated filters operate directly on the waveform.

    .. rubric:: Additional Mechanisms

    Dropout shares a mask across time within each example. A single
    convolution combines the reference's two output projections. The
    positive bias starts at :math:`\log(p/(1-p))`. Filtering, normalization,
    threshold fitting and merging detections into events are external.

    .. note::

       On Apple Silicon with PyTorch 2.16.0, oneDNN can fail to create the
       CPU LSTM primitive for the reference window. If this happens, run
       inference inside ``with torch.backends.mkldnn.flags(enabled=False):``.

    Parameters
    ----------
    n_filters : int, default=64
        Stem width (BIGGER_STEM_FILTERS), a multiple of max_dilation.
    max_dilation : int, default=8
        Largest branch dilation (BIGGER_MAX_DILATION), a power of two.
    kernel_size : int, default=3
        Odd temporal kernel width in the stem and both dilated stages.
    pool_size : int, default=2
        Width and stride of each pool, at least two. The fixed page length
        must be divisible by the cube of this value.
    lstm_sizes : tuple of int, default=(256, 256)
        Units per direction (BIGGER_LSTM_1_SIZE and BIGGER_LSTM_2_SIZE).
    hidden_size : int, default=128
        Width of the pointwise hidden layer (FC_UNITS).
    conv_crop : int, default=15
        Frames removed on each side after pooling (0.6 s at 25 Hz).
    lstm_crop : int, default=50
        Frames removed on each side after recurrence (2 s at 25 Hz).
    positive_prior : float, default=0.1
        Initial event probability at zero hidden activation for two
        outputs (INIT_POSITIVE_PROBA).
    bn_eps : float, default=0.001
        Stabilizer for batch normalization.
    bn_momentum : float, default=0.01
        Fraction of new statistics used in running averages.
    activation : type of nn.Module, default=nn.ReLU
        Activation after each convolution except the classifier.
    input_drop_prob : float, default=0.2
        Dropout before the first LSTM (DROP_RATE_BEFORE_LSTM).
    drop_prob : float, default=0.5
        Dropout after each LSTM (DROP_RATE_HIDDEN).

    References
    ----------
    .. [redv2] Tapia-Rivas, N. I., Estévez, P. A. and Cortes-Briones, J. A.
       (2024). A robust deep learning detector for sleep spindles and
       K-complexes: towards population norms. Scientific Reports 14, 263.
       https://doi.org/10.1038/s41598-023-50736-7
    .. [redcode] Sleep EEG Event Detector, REDv2-Time implementation (MIT).
       https://github.com/nicolasigor/Sleep-EEG-Event-Detector/tree/24322278e3f3ef7535413a65a61fffc3ce4f4e01
    """

    _time_axis = "fixed"
    _channel_axis = "fixed"
    _feature_axis = 1

    def __init__(
        self,
        n_outputs: PositiveInt | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_filters: PositiveInt = 64,
        max_dilation: PositiveInt = 8,
        kernel_size: OddInt = 3,
        pool_size: Annotated[int, Field(ge=2)] = 2,
        lstm_sizes: tuple[PositiveInt, PositiveInt] = (256, 256),
        hidden_size: PositiveInt = 128,
        conv_crop: NonNegativeInt = 15,
        lstm_crop: NonNegativeInt = 50,
        positive_prior: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] = 0.1,
        bn_eps: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 0.001,
        bn_momentum: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)] = 0.01,
        activation: type[nn.Module] = nn.ReLU,
        input_drop_prob: Fraction = 0.2,
        drop_prob: Fraction = 0.5,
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
            raise ValueError(f"REDv2Time requires n_chans=1, got {self.n_chans}.")
        rate = self._signal_param("sfreq")
        if rate is not None and rate != 200:
            raise ValueError(f"sfreq={rate} must be 200 Hz.")
        if max_dilation & (max_dilation - 1):
            raise ValueError(
                f"max_dilation must be a power of two, got {max_dilation}."
            )
        check_divisible(n_filters=n_filters, max_dilation=max_dilation)
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"activation must be a module class, got {activation}.")

        # Three pools must leave at least one full frame after both symmetric crops.
        stride = pool_size**3
        self._min_n_times = stride * (2 * (conv_crop + lstm_crop) + 1)
        self.on_non_divisible = "error"
        if self.n_times % stride:
            raise ValueError(f"n_times={self.n_times} must be divisible by {stride}.")
        self.conv_crop = conv_crop
        self.lstm_crop = lstm_crop
        self.positive_prior = positive_prior

        self.input_norm = nn.BatchNorm1d(self.n_chans, eps=bn_eps, momentum=bn_momentum)
        self.stem = _conv_pair(
            self.n_chans, n_filters, kernel_size, 1, bn_eps, bn_momentum, activation
        )
        self.pool = nn.AvgPool1d(pool_size)
        self.stages = nn.ModuleList()
        for width in (2 * n_filters, 4 * n_filters):
            branches = nn.ModuleList()
            for exponent in range(int(max_dilation).bit_length()):
                dilation = 2**exponent
                # The widest dilation takes the remaining channels.
                filters = width // min(2 * dilation, max_dilation)
                branches.append(
                    _conv_pair(
                        width // 2,
                        filters,
                        kernel_size,
                        dilation,
                        bn_eps,
                        bn_momentum,
                        activation,
                    )
                )
            self.stages.append(branches)
        self.input_drop = nn.Dropout1d(input_drop_prob)
        self.lstm1 = nn.LSTM(
            4 * n_filters, lstm_sizes[0], batch_first=True, bidirectional=True
        )
        self.drop = nn.Dropout1d(drop_prob)
        self.lstm2 = nn.LSTM(
            2 * lstm_sizes[0], lstm_sizes[1], batch_first=True, bidirectional=True
        )
        self.hidden = nn.Sequential(
            nn.Conv1d(2 * lstm_sizes[1], hidden_size, 1), activation()
        )
        self.final_layer = nn.Conv1d(hidden_size, self.n_outputs, 1)
        self._init_parameters()

    def _init_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                self._init_conv(module)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if "bias" in name:
                        nn.init.zeros_(param)
                    if "bias_ih" in name:
                        # The reference CPU cell adds one to the forget gate.
                        nn.init.ones_(param.chunk(4)[1])

    def _init_conv(self, module: nn.Conv1d) -> None:
        nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
            if module is self.final_layer and module.out_channels == 2:
                prior = self.positive_prior
                nn.init.constant_(module.bias[1], math.log(prior / (1 - prior)))

    def reset_head(self, n_outputs: int) -> None:
        """Attach a new classifier and restore the event prior for binary output."""
        super().reset_head(n_outputs)
        self._init_conv(self.final_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return (batch, outputs, central frames) logits for (batch, 1, time)."""
        x = self.input_norm(x)  # Normalize the input (B, 1, T).
        x = self.pool(self.stem(x))  # Extract and pool features (B, F, T / P).
        for branches in self.stages:
            # Join features from different temporal scales (B, 2C, L).
            x = torch.cat([branch(x) for branch in branches], dim=1)
            x = self.pool(x)  # Reduce the sampling rate (B, 2C, L / P).
        c = self.conv_crop
        x = x[:, :, c : x.size(2) - c]  # Discard filter edges (B, 4F, S).
        x = self.input_drop(x)  # Mask whole feature sequences (B, 4F, S).
        x, _ = self.lstm1(x.transpose(1, 2))  # Read both ways (B, S, 2H1).
        x = self.drop(x.transpose(1, 2))  # Mask recurrent features (B, 2H1, S).
        x, _ = self.lstm2(x.transpose(1, 2))  # Refine context (B, S, 2H2).
        c = self.lstm_crop
        x = x[:, c : x.size(1) - c]  # Keep the central page (B, frames, 2H2).
        x = self.drop(x.transpose(1, 2))  # Mask final features (B, 2H2, frames).
        x = self.hidden(x)  # Project each frame (B, hidden, frames).
        return self.final_layer(x)  # Score each frame (B, outputs, frames).


def _conv_bn_act(
    inputs: int,
    outputs: int,
    kernel_size: int,
    dilation: int,
    bn_eps: float,
    bn_momentum: float,
    activation: type[nn.Module],
) -> nn.Sequential:
    """Dilated Conv1d, unscaled BatchNorm1d, and activation: (B, C_in, T) -> (B, C_out, T)."""
    bn = nn.BatchNorm1d(outputs, eps=bn_eps, momentum=bn_momentum)
    bn.weight.requires_grad_(False)  # scale=False learns only the shift.
    padding = dilation * (kernel_size // 2)
    return nn.Sequential(
        nn.Conv1d(
            inputs,
            outputs,
            kernel_size,
            padding=padding,
            dilation=dilation,
            bias=False,
        ),
        bn,
        activation(),
    )


def _conv_pair(
    inputs: int,
    outputs: int,
    kernel_size: int,
    dilation: int,
    bn_eps: float,
    bn_momentum: float,
    activation: type[nn.Module],
) -> nn.Sequential:
    """Two consecutive dilated convolution blocks: (B, C_in, T) -> (B, C_out, T)."""
    return nn.Sequential(
        _conv_bn_act(
            inputs, outputs, kernel_size, dilation, bn_eps, bn_momentum, activation
        ),
        _conv_bn_act(
            outputs, outputs, kernel_size, dilation, bn_eps, bn_momentum, activation
        ),
    )
