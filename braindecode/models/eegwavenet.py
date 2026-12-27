# Authors: Braindecode developers
# License: BSD-3-Clause
"""Independent implementation of the EEGWaveNet architecture of Thuwajit et al."""

from __future__ import annotations

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import _disable_batch_norm_training_if_batch_size_one
from braindecode.modules import TimmMlp


class EEGWaveNet(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""EEGWaveNet from Thuwajit et al. (2022) [eegwavenet]_.

    :bdg-success:`Convolution`

    .. versionadded:: 2.2.0

    EEGWaveNet classifies EEG windows using temporal filters at several
    resolutions. This implementation follows the multiscale architecture
    in [eegwavenet]_. The paper illustrates four-second windows from
    21 channels sampled at 256 Hz. Keep channel order fixed across windows.
    The model returns window scores. Merging them into events requires
    a separate decision rule.

    .. rubric:: Architecture Overview

    Each decimation divides the sample count by ``downsample`` and rounds
    down. The first decimation feeds the cascade. Each subsequent one feeds
    both its own encoder and, except at the last scale, the next decimator.
    With the default settings and 1024 samples, the steps are::

        Input                         (batch, n_chans, 1024)
        Initial decimation            (batch, n_chans, 512)
        Five successive decimations   (batch, n_chans, 256 / 128 / 64 / 32 / 16)
        Five independent encoders     (batch, 32, 250 / 122 / 58 / 26 / 10)
        Temporal mean per scale       (batch, 32)
        Concatenate fine to coarse    (batch, 160)
        Fusion                        (batch, 64) -> (batch, 32)
        Class logits                  (batch, n_outputs)

    .. rubric:: Macro Components

    * ``EEGWaveNet.stem`` and ``EEGWaveNet.decimators``

      * **Operations** — Depthwise convolutions with equal kernel and stride.
      * **Role** — Reduce the sampling rate independently for each electrode.

    * ``EEGWaveNet.encoders``

      * **Operations** — Unpadded convolution, batch normalization and
        activation repeated at each scale, followed by a temporal mean.
      * **Role** — Summarize spatiotemporal patterns at each resolution.

    * ``EEGWaveNet.fusion`` and ``EEGWaveNet.final_layer``

      * **Operations** — Two linear layers with a hidden activation and
        a sigmoid on the fused features, then a linear classifier.
      * **Role** — Combine scales and return class logits before softmax.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    * **Temporal** — A fixed kernel spans more input samples at coarser scales.
    * **Spatial** — Each encoder's first convolution mixes all electrodes.
    * **Spectral** — The decimation filters are learned without fixed passbands.

    .. rubric:: Additional Mechanisms

    The default of two convolutions per encoder follows the release geometry.
    Set ``n_convs=3`` for the depth shown in the
    `authors' diagram <https://github.com/IoBT-VISTEC/EEGWaveNet/blob/3b1909873f6cde2d8b5a916327791cf9a59f975c/eegwavenet_fig.png>`_.
    Both settings use stride one within each encoder.
    Each convolution removes ``kernel_size - 1`` samples. To leave at least
    one sample at the coarsest scale, the input length must satisfy

    .. math::

        T \geq (1 + L(K - 1))\,d^{S+1},

    where :math:`L, K, d, S` denote ``n_convs``, ``kernel_size``,
    ``downsample`` and ``n_scales``. The minimum is 448 samples by default
    and 640 with three convolutions. For single-window batches, batch
    normalization uses running statistics.

    Parameters
    ----------
    n_scales : int, default=5
        Number of resolutions with an encoder.
    downsample : int, default=2
        Decimation factor at each stage, at least two.
    kernel_size : int, default=4
        Width of the encoder convolutions in samples at their scale.
    n_convs : int, default=2
        Number of convolutions in each encoder.
    n_filters : int, default=32
        Output channels of each encoder convolution.
    hidden_dim : int, default=64
        Hidden width of the fusion network.
    feature_dim : int, default=32
        Number of sigmoid features entering the classifier.
    activation : type[nn.Module], default=nn.LeakyReLU
        Activation class for the encoders and hidden fusion layer.
    drop_prob : float, default=0.0
        Dropout probability after the hidden activation and second fusion
        projection, in the interval [0, 1).

    References
    ----------
    .. [eegwavenet] Thuwajit, P., et al. (2022). EEGWaveNet: Multiscale CNN-Based
       Spatiotemporal Feature Extraction for EEG Seizure Detection.
       IEEE Transactions on Industrial
       Informatics. https://doi.org/10.1109/TII.2021.3133307
    """

    _time_axis = "free"
    _channel_axis = "fixed"  # The stem has one filter per electrode.

    def __init__(
        self,
        # Braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model-specific parameters
        n_scales: int = 5,
        downsample: int = 2,
        kernel_size: int = 4,
        n_convs: int = 2,
        n_filters: int = 32,
        hidden_dim: int = 64,
        feature_dim: int = 32,
        activation: type[nn.Module] = nn.LeakyReLU,
        drop_prob: float = 0.0,
    ) -> None:
        super().__init__(
            n_chans=n_chans,
            n_outputs=n_outputs,
            n_times=n_times,
            chs_info=chs_info,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        del n_chans, n_outputs, n_times, chs_info, input_window_seconds, sfreq

        for name, value, minimum in (
            ("n_chans", self.n_chans, 1),
            ("n_outputs", self.n_outputs, 1),
            ("n_scales", n_scales, 1),
            ("downsample", downsample, 2),
            ("kernel_size", kernel_size, 1),
            ("n_convs", n_convs, 1),
            ("n_filters", n_filters, 1),
            ("hidden_dim", hidden_dim, 1),
            ("feature_dim", feature_dim, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name}={value!r} must be an integer >= {minimum}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"activation={activation!r} must be an nn.Module class.")
        if not isinstance(drop_prob, (float, int)) or not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob={drop_prob!r} must be in [0, 1).")

        # Invert the valid convolutions, then the stem and all scale strides.
        min_coarse = 1 + n_convs * (kernel_size - 1)
        self._min_n_times = min_coarse * downsample ** (n_scales + 1)
        self._check_declared_n_times()

        decimators = [
            nn.Conv1d(
                self.n_chans,
                self.n_chans,
                kernel_size=downsample,
                stride=downsample,
                groups=self.n_chans,
            )
            for _ in range(n_scales + 1)
        ]
        self.stem = decimators[0]
        self.decimators = nn.ModuleList(decimators[1:])
        self.encoders = nn.ModuleList()
        for _ in range(n_scales):
            encoder = nn.Sequential()
            for layer in range(n_convs):
                in_channels = self.n_chans if layer == 0 else n_filters
                encoder.append(nn.Conv1d(in_channels, n_filters, kernel_size))
                encoder.append(nn.BatchNorm1d(n_filters))
                encoder.append(activation())
            self.encoders.append(encoder)

        self.fusion = nn.Sequential(
            TimmMlp(
                in_features=n_scales * n_filters,
                hidden_features=hidden_dim,
                out_features=feature_dim,
                act_layer=activation,
                drop=float(drop_prob),
            ),
            nn.Sigmoid(),
        )
        self.final_layer = nn.Linear(feature_dim, self.n_outputs)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Prepare the cascade: (batch, n_chans, n_times // downsample).
        x = self.stem(x)
        pooled = []
        for decimate, encode in zip(self.decimators, self.encoders):
            # Preserve the electrode axis: (batch, n_chans, scale_time).
            x = decimate(x)
            # Mix electrodes at this scale: (batch, n_filters, valid_time).
            features = encode(x)
            # Summarize each filter over time: (batch, n_filters).
            pooled.append(features.mean(dim=-1))
        # Join scales from fine to coarse: (batch, n_scales * n_filters).
        x = torch.cat(pooled, dim=1)
        # Fuse scale summaries: (batch, feature_dim).
        x = self.fusion(x)
        # Return logits: (batch, n_outputs).
        return self.final_layer(x)
