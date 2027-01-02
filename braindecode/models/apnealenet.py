# Authors: Tao Wang, Changhua Lu, Guohao Shen and Feng Hong (original work)
#
# License: Apache-2.0
# PyTorch adaptation of LeNet.py (Apache-2.0) at 4428b965536528b3bf468b7e15f243c81de84a04
# https://github.com/JackAndCole/Sleep-apnea-detection-through-a-modified-LeNet-5-convolutional-neural-network
"""Modified LeNet-5 for minute-level sleep apnea classification."""

from __future__ import annotations

from functools import partial
from numbers import Integral

import torch
from pydantic import PositiveInt
from torch import nn

from braindecode.functional import init_weights_
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Fraction, Sizes, check_same_length


class ApneaLeNet(EEGModuleMixin, nn.Module, license="apache-2.0"):
    r"""Modified LeNet-5 from Wang et al. (2019) [apnealenet]_.

    :bdg-success:`Convolution`

    :Application: Sleep Apnea
    :Modality: ECG
    :Task: Prediction
    :Sampling rate: 3 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``ApneaLeNet(n_chans=2, n_outputs=2, n_times=900)``

    .. versionadded:: 2.2

    This model classifies the middle minute of a five-minute window as
    normal (0) or apnea (1). It needs two minutes of future context.
    The authors' `Keras implementation <https://github.com/JackAndCole/Sleep-apnea-detection-through-a-modified-LeNet-5-convolutional-neural-network/blob/4428b965536528b3bf468b7e15f243c81de84a04/LeNet.py>`_
    takes **two derived features from a single ECG lead**. Extract them
    before calling the model. The reference configuration is
    ``ApneaLeNet(n_chans=2, n_times=900, n_outputs=2)``.

    .. figure:: ../_static/model/apnealenet_arch.png
       :align: center
       :alt: ApneaLeNet Architecture
       :width: 100%

    .. rubric:: Architecture Overview

    For a batch of B feature windows sampled at 3 Hz, the defaults give::

        Input (RR intervals, R-peak amplitudes)   (B, 2, 900)
        1. Conv1, ReLU, max pool                 (B, 32, 149)
        2. Conv3, ReLU, max pool                 (B, 64, 24)
        3. Dropout, transpose, flatten           (B, 1536)
        4. FC6, ReLU                             (B, 32)
        5. Linear classifier                     (B, 2)

    .. rubric:: Macro Components

    ``ApneaLeNet.encoder``
        **Operations.** Each stage applies an unpadded strided convolution,
        an activation and non-overlapping max pooling.
        **Role.** Combine beat timing and amplitude patterns across time.
    ``ApneaLeNet.dropout`` and ``ApneaLeNet.hidden``
        **Operations.** Drop individual values during training, flatten with
        all filters for each time step adjacent as in Keras, then apply a
        dense layer and activation. **Role.** Combine all positions in the
        window while preserving their order.
    ``ApneaLeNet.final_layer``
        **Operations.** Linear projection. **Role.** Return class logits
        before the reference softmax.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** For each one-minute label, include the two preceding and
      two following minutes. Split by recording before making overlapping
      windows. The `Apnea-ECG database <https://physionet.org/content/apnea-ecg/1.0.0/>`_
      assigns records a01–a20, b01–b05 and c01–c10 to training and x01–x35 to test.
    - **Spatial.** The first convolution mixes ordered features from one lead.
    - **Spectral.** The authors' `preprocessing <https://github.com/JackAndCole/Sleep-apnea-detection-through-a-modified-LeNet-5-convolutional-neural-network/blob/4428b965536528b3bf468b7e15f243c81de84a04/Preprocessing.py>`_
      bandpasses the 100 Hz ECG at 3–45 Hz before R-peak detection.
    - **R-peaks.** For each five-minute window, the authors use BioSPPy's
      ``hamilton_segmenter`` and refine peak locations with ``correct_rpeaks``
      (``tol=0.1`` seconds). They keep windows with an average of 40–200
      detected beats per minute. Changing the detector can change both
      input features and which windows pass these checks.
    - **Features.** Use RR intervals in seconds at the later peak, median
      filtered over three intervals, followed by amplitudes at the peaks.
      The authors require every rate computed as ``60 / RR`` after median
      filtering to fall within 20–300 beats per minute, inclusive.
      Min-max scale each series separately within the window, then interpolate
      with cubic splines at 3 Hz, filling outside each series with zeros.

    .. rubric:: Additional Mechanisms

    The reference applies L2 penalties to convolution weights and biases in
    the training loss. This model leaves regularization to the training loop.

    .. rubric:: Pretrained Weights

    The authors distribute a Keras model separately. This class initializes
    fresh parameters.

    Parameters
    ----------
    n_filters : tuple of int, default=(32, 64)
        Number of output filters in each convolutional stage.
    kernel_sizes : tuple of int, default=(5, 5)
        Convolution widths in samples of each stage's input.
    strides : tuple of int, default=(2, 2)
        Convolution strides, one per stage.
    pool_sizes : tuple of int, default=(3, 3)
        Width and stride of each max pool.
    hidden_size : int, default=32
        Width of the dense layer FC6.
    activation : type[nn.Module], default=nn.ReLU
        Activation after each convolution and FC6.
    drop_prob : float, default=0.8
        Dropout probability before flattening.

    References
    ----------
    .. [apnealenet] Wang T, Lu C, Shen G, Hong F. Sleep apnea detection from
       a single-lead ECG signal with automatic feature-extraction through a
       modified LeNet-5 convolutional neural network. PeerJ 7:e7731 (2019).
       https://doi.org/10.7717/peerj.7731
    """

    _time_axis = "fixed"  # FC6 reads every pooled position.
    _channel_axis = "fixed"  # Conv1 mixes the input features.

    def __init__(
        self,
        n_outputs: PositiveInt | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_filters: Sizes = (32, 64),
        kernel_sizes: Sizes = (5, 5),
        strides: Sizes = (2, 2),
        pool_sizes: Sizes = (3, 3),
        hidden_size: PositiveInt = 32,
        activation: type[nn.Module] = nn.ReLU,
        drop_prob: Fraction = 0.8,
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
        self.on_non_divisible = "error"

        for name, value in (
            ("n_chans", self.n_chans),
            ("n_times", self.n_times),
            ("n_outputs", self.n_outputs),
        ):
            if not isinstance(value, Integral):
                raise ValueError(f"{name} requires positive integers, got {value}.")
        for name, values in (
            ("n_filters", n_filters),
            ("kernel_sizes", kernel_sizes),
            ("strides", strides),
            ("pool_sizes", pool_sizes),
        ):
            if any(isinstance(v, bool) for v in values):
                raise ValueError(f"{name} requires positive integers, got {values}.")
        check_same_length(
            n_filters=n_filters,
            kernel_sizes=kernel_sizes,
            strides=strides,
            pool_sizes=pool_sizes,
        )
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation}."
            )

        # Work back from one pooled position to its receptive field in samples.
        minimum = 1
        for kernel, stride, pool in reversed(
            list(zip(kernel_sizes, strides, pool_sizes))
        ):
            minimum = kernel + stride * (pool * minimum - 1)
        if self.n_times < minimum:
            raise ValueError(f"n_times must be at least {minimum}, got {self.n_times}.")

        channels, length = self.n_chans, self.n_times
        stages = []
        for width, kernel, stride, pool in zip(
            n_filters, kernel_sizes, strides, pool_sizes
        ):
            stages.append(
                nn.Sequential(
                    nn.Conv1d(channels, width, kernel, stride=stride),
                    activation(),
                    nn.MaxPool1d(pool),
                )
            )
            # Count valid convolution positions, then complete pooling windows.
            length = ((length - kernel) // stride + 1) // pool
            channels = width
        self.encoder = nn.Sequential(*stages)
        self.dropout = nn.Dropout(drop_prob)
        self.hidden = nn.Sequential(
            nn.Linear(channels * length, hidden_size), activation()
        )
        self.final_layer = nn.Linear(hidden_size, self.n_outputs)

        self._init_parameters()

    def _init_parameters(self) -> None:
        """Use the Keras He normal and Glorot uniform initialization rules."""
        weights = {nn.Conv1d: _he_normal, nn.Linear: nn.init.xavier_uniform_}
        self.apply(partial(init_weights_, weights=weights))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encode the feature trajectories. x: (batch, filters, positions)
        x = self.encoder(x)
        # Regularize the pooled maps. x: (batch, filters, positions)
        x = self.dropout(x)
        # Keep filters at each position adjacent. x: (batch, positions * filters)
        x = x.transpose(1, 2).flatten(1)
        # Combine positions in FC6. x: (batch, hidden_size)
        x = self.hidden(x)
        # Classify the centre minute. logits: (batch, n_outputs)
        return self.final_layer(x)


def _he_normal(weight: torch.Tensor) -> None:
    """Initialize a Conv1d kernel with Keras HeNormal."""
    # Truncation at two standard deviations reduces the std by this factor.
    std = (2 / weight[0].numel()) ** 0.5 / 0.87962566103423978
    nn.init.trunc_normal_(weight, std=std, a=-2 * std, b=2 * std)
