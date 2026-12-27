# Authors: Guido Gagliardi (PhysioEx), Braindecode developers (adaptation)
# License: MIT (see NOTICE.txt)
"""Sleep staging with a centered context window."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral, Real

from torch import Tensor, nn

from braindecode.models.base import EEGModuleMixin


class TsinalisCNN(EEGModuleMixin, nn.Module, license="mit"):
    r"""TsinalisCNN from Tsinalis et al. (2016) [tsinalis2016]_.

    :bdg-success:`Convolution`

    .. versionadded:: 2.2.0

    This adaptation of the PhysioEx network [tsinaliscode]_ scores the middle
    epoch of five consecutive 30 s EEG epochs. Concatenate the epochs in time
    before passing them to the model. Convolutions can then span an epoch
    boundary. The target is the label of the third epoch.

    .. rubric:: Architecture Overview

    For the reference configuration, use one channel sampled at 100 Hz,
    15,000 samples per window and five stages (W, N1, N2, N3, REM)::

        Input                    (batch, 1, 15000)
        Temporal filters + pool  (batch, 20, 1479)
        Stack filters as rows    (batch, 1, 20, 1479)
        Cross-filter conv + pool (batch, 400, 1, 721)
        Flatten                  (batch, 288400)
        Two hidden layers        (batch, 500)
        Center-epoch logits      (batch, 5)

    .. rubric:: Macro Components

    ``TsinalisCNN.conv1`` and ``TsinalisCNN.pool1``
        **Operations.** A valid temporal convolution, activation and max
        pooling. **Role.** Detect local waveforms and retain peak responses.
    ``TsinalisCNN.conv2`` and ``TsinalisCNN.pool2``
        **Operations.** A valid convolution spanning all filter rows, activation
        and temporal max pooling. **Role.** Combine filter responses over time.
    ``TsinalisCNN.classifier`` and ``TsinalisCNN.final_layer``
        **Operations.** Two dropout, linear and activation blocks followed
        by a linear readout. **Role.** Use the position of each feature
        within the window to score the center epoch.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** At 100 Hz each pooled feature covers 599 samples. Adjacent
      features are 20 samples apart. The dense layers use all 721 positions.
    - **Spatial:** The reference uses one electrode. With multiple channels,
      the first convolution mixes them.
    - **Spectral:** The first convolution learns two-second filters directly
      on the waveform.

    .. rubric:: Additional Mechanisms

    Advance one epoch per prediction, keeping windows within one recording.
    Scoring requires 60 seconds of future context. To match the PhysioEx
    embedding utility at the edges, pad each recording with two zero epochs
    on each side before windowing. The model performs no padding, resampling
    or amplitude normalization.

    The reference configuration has 144,697,925 parameters. The first dense
    layer alone has 144,200,000 weights. Shorter windows reduce this cost
    but change the context and the required weight shape.

    Parameters
    ----------
    n_filters : sequence of int, default=(20, 400)
        Filter counts for the two convolutions (``n_filters_c1``, ``n_filters_c2``).
    kernel_seconds : float, default=2.0
        First kernel duration, rounded to the nearest sample.
    kernel_size : int, default=30
        Second kernel width in pooled time steps.
    pool_sizes : sequence of int, default=(20, 10)
        Temporal widths of the two pooling windows.
    pool_strides : sequence of int, default=(10, 2)
        Temporal strides of the two pooling windows.
    fc_size : int, default=500
        Width of both hidden layers.
    drop_prob : float, default=0.5
        Dropout probability before each hidden layer (``dropout`` in PhysioEx).
    activation : type[nn.Module], default=nn.ReLU
        Activation following both convolutions and both hidden layers.

    References
    ----------
    .. [tsinalis2016] Tsinalis, O., Matthews, P. M., Guo, Y., & Zafeiriou, S.
       (2016). Automatic Sleep Stage Scoring with Single-Channel EEG Using
       Convolutional Neural Networks. https://arxiv.org/abs/1610.01683
    .. [tsinaliscode] Gagliardi, G. et al.
       `PhysioEx implementation <https://github.com/guidogagl/physioex/blob/3ae757acc558b7f7d9aaabd1f3cf699283db0553/physioex/models/tsinalis.py>`_
       (`MIT license <https://github.com/guidogagl/physioex/blob/3ae757acc558b7f7d9aaabd1f3cf699283db0553/LICENSE>`_).
    """

    _time_axis = "fixed"  # fixed: classifier.1.weight
    _channel_axis = "fixed"  # fixed: conv1.0.weight

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_filters: Sequence[int] = (20, 400),
        kernel_seconds: float = 2.0,
        kernel_size: int = 30,
        pool_sizes: Sequence[int] = (20, 10),
        pool_strides: Sequence[int] = (10, 2),
        fc_size: int = 500,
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

        for name, pair in (
            ("n_filters", n_filters),
            ("pool_sizes", pool_sizes),
            ("pool_strides", pool_strides),
        ):
            if len(pair) != 2 or any(
                not isinstance(n, Integral) or isinstance(n, bool) or n < 1
                for n in pair
            ):
                raise ValueError(f"{name} must have two positive integers, got {pair}.")
        for name, value in (
            ("n_chans", self.n_chans),
            ("n_outputs", self.n_outputs),
            ("kernel_size", kernel_size),
            ("fc_size", fc_size),
        ):
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value}.")
        if not 0 <= drop_prob <= 1:
            raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation}."
            )

        if not isinstance(kernel_seconds, Real) or not math.isfinite(
            kernel_seconds * self.sfreq
        ):
            raise ValueError(
                f"kernel_seconds must give a finite sample count, got {kernel_seconds}."
            )
        first_kernel = round(kernel_seconds * self.sfreq)
        if first_kernel < 1:
            raise ValueError(
                f"kernel_seconds must span at least one sample, got {kernel_seconds}."
            )
        # Valid convolutions and pooling, with a unit stride for both convolutions.
        n_steps = self.n_times
        for kernel, pool, stride in zip(
            (first_kernel, kernel_size), pool_sizes, pool_strides
        ):
            n_steps = (n_steps - kernel + 1 - pool) // stride + 1
        if n_steps < 1:
            raise ValueError(
                f"n_times={self.n_times} is too short for the two pooling stages."
            )

        self.conv1 = nn.Sequential(
            nn.Conv1d(self.n_chans, n_filters[0], first_kernel), activation()
        )
        self.pool1 = nn.MaxPool1d(pool_sizes[0], pool_strides[0])
        self.conv2 = nn.Sequential(
            nn.Conv2d(1, n_filters[1], (n_filters[0], kernel_size)), activation()
        )
        self.pool2 = nn.MaxPool2d((1, pool_sizes[1]), (1, pool_strides[1]))
        self.classifier = nn.Sequential(
            nn.Dropout(drop_prob),
            nn.Linear(n_filters[1] * n_steps, fc_size),
            activation(),
            nn.Dropout(drop_prob),
            nn.Linear(fc_size, fc_size),
            activation(),
        )
        self.final_layer = nn.Linear(fc_size, self.n_outputs)

    def forward(self, x: Tensor) -> Tensor:
        """Score the center epoch of each window.

        Parameters
        ----------
        x : Tensor
            Continuous windows of shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        Tensor
            Stage logits of shape ``(batch, n_outputs)``.
        """
        x = self.conv1(x)  # Temporal filtering: (batch, filters1, time1)
        x = self.pool1(x)  # Local maxima: (batch, filters1, pooled1)
        x = x.unsqueeze(1)  # Stack rows: (batch, 1, filters1, pooled1)
        x = self.conv2(x)  # Mix rows: (batch, filters2, 1, time2)
        x = self.pool2(x)  # Local maxima: (batch, filters2, 1, pooled2)
        x = x.flatten(1)  # Keep position: (batch, filters2 * pooled2)
        x = self.classifier(x)  # Window features: (batch, fc_size)
        return self.final_layer(x)  # Center logits: (batch, n_outputs)
