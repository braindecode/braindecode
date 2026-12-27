# Authors: Kalle Mäkelä (fNIRSAtlas), Braindecode developers
# Adapted from kalomak/fNIRSAtlas at 1f347de3, fnirsatlas/pipelines/dl/fnirsnet24.py
# License: MIT (see NOTICE.txt)

from __future__ import annotations

import math
from numbers import Integral

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import _disable_batch_norm_training_if_batch_size_one
from braindecode.modules import (
    Conv2dWithConstraint,
    LinearWithConstraint,
    SafeLog,
    Square,
)


class FNIRSNet24(EEGModuleMixin, nn.Module, license="mit"):
    r"""FNIRSNet24 from Pandey et al. (2024) [pandey2024]_.

    :bdg-success:`Convolution`

    .. versionadded:: 2.2.0

    Classify paired fNIRS responses using the two views in
    `fNIRSAtlas <https://github.com/kalomak/fNIRSAtlas/blob/1f347de3106ea995cdab997516cd790ed94bcb48/fnirsatlas/pipelines/dl/fnirsnet24.py>`_.
    Supply all HbO rows first, followed by the HbR rows in the same site
    order. Reorder alternating HbO/HbR channels before calling the model.
    Keep units, site order, sampling rate and window length consistent with
    training. The separate :class:`FNIRSNet` implements the 2023 delayed
    hemodynamic response model.

    .. important::

        The default `fNIRSAtlas preprocessing <https://github.com/kalomak/fNIRSAtlas/blob/1f347de3106ea995cdab997516cd790ed94bcb48/docs/preprocessing.md>`_
        uses micromolar concentration changes (µmol/L). If your data are in
        mol/L, multiply by ``1e6`` once before training and inference. The model
        performs no unit conversion. At molar scale, all pooled powers can
        fall below ``log_eps``, yielding identical features and zero gradients
        through the encoder.

    .. rubric:: Architecture Overview

    With S sites, T samples, W = T − 4 and P = floor((W − 25) / 8) + 1,
    the default filters give::

        (B, 2*S, T) -> (B, 2, S, T)
        -> view1 (B, 60, 1, W) and view2 (B, 20, 1, W)
        -> fusion (B, 10, 1, W) -> pooled log powers (B, 10*P)
        -> final_layer (B, n_outputs)

    .. rubric:: Macro Components

    - ``view1`` and ``view2``. **Operations** apply temporal and spatial
      convolutions in opposite orders, each followed by layer normalization
      and squaring. **Role** is to represent both local time courses and
      contrasts between sites.
    - ``fusion``. **Operations** batch-normalize the joined views, then
      apply depthwise temporal and pointwise convolutions, layer normalization
      and squaring. **Role** is to learn a power map from both views.
    - ``pool`` and ``final_layer``. **Operations** average power, take a
      clamped logarithm and apply dropout and a constrained linear readout.
      **Role** is to score each class from successive response intervals.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time**. Valid temporal filters shorten the window. At least 29
      samples are needed with the defaults. If the temporal filter spans
      the full window, each filter count must exceed one so that layer
      normalization retains variation.
    - **Space**. The spatial kernels span every site.
    - **Frequency**. Learned filters precede log-power pooling.
    - **Chromophores**. Two ordered rows per site become the input planes.

    .. rubric:: Additional Mechanisms

    Differentiable max-norm parametrizations replace the reference's in-place
    clipping. Gradients can differ when a constraint is active.

    Parameters
    ----------
    temporal_filters : int, default=20
        Channels after each temporal convolution.
    spatial_filters : int, default=60
        Channels after each spatial convolution.
    fusion_filters : int, default=10
        Power maps after fusion.
    temporal_kernel : int, default=5
        Valid temporal filter length in samples.
    fusion_kernel : int, default=10
        Padded temporal filter length in the fusion stage.
    pool_kernel : int, default=25
        Width of each power average.
    pool_stride : int, default=8
        Spacing between successive averages.
    activation : type[nn.Module], default=Square
        Nonlinearity after each layer normalization.
    drop_prob : float, default=0.3
        Probability of dropping a log-power value, in [0, 1).
    log_eps : float, default=1e-6
        Minimum input to the logarithm.
    norm_eps : float, default=1e-5
        Temporal layer and fusion batch normalization epsilon.
    spatial_eps : float, default=0.01
        Spatial layer normalization epsilon.
    fusion_eps : float, default=0.00193
        Fusion layer normalization epsilon.
    max_norm : float, default=2.0
        Maximum norm for temporal and fusion filters.
    spatial_max_norm : float, default=1.0
        Maximum norm for spatial filters.
    head_max_norm : float, default=0.5
        Maximum norm per output neuron.

    References
    ----------
    .. [pandey2024] Pandey, P. et al. (2024). fNIRSNET: A multi-view
       spatio-temporal convolutional neural network fusion for functional
       near-infrared spectroscopy-based auditory event classification.
       https://doi.org/10.1016/j.engappai.2024.109256
    """

    _time_axis = "fixed"  # Each layer norm has a time-specific affine map.
    _channel_axis = "fixed"  # Spatial convolutions span all paired sites.

    def __init__(
        self,
        # Signal parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model parameters
        temporal_filters: int = 20,
        spatial_filters: int = 60,
        fusion_filters: int = 10,
        temporal_kernel: int = 5,
        fusion_kernel: int = 10,
        pool_kernel: int = 25,
        pool_stride: int = 8,
        activation: type[nn.Module] = Square,
        drop_prob: float = 0.3,
        log_eps: float = 1e-6,
        norm_eps: float = 1e-5,
        spatial_eps: float = 1e-2,
        fusion_eps: float = 1.93e-3,
        max_norm: float = 2.0,
        spatial_max_norm: float = 1.0,
        head_max_norm: float = 0.5,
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
            ("n_outputs", self.n_outputs),
            ("n_chans", self.n_chans),
            ("temporal_filters", temporal_filters),
            ("spatial_filters", spatial_filters),
            ("fusion_filters", fusion_filters),
            ("temporal_kernel", temporal_kernel),
            ("fusion_kernel", fusion_kernel),
            ("pool_kernel", pool_kernel),
            ("pool_stride", pool_stride),
        ):
            if not isinstance(size, Integral) or size < 1:
                raise ValueError(f"{name} must be a positive integer, got {size}.")
        if self.n_chans % 2:
            raise ValueError(
                f"n_chans must be even for HbO/HbR pairs, got {self.n_chans}."
            )
        for name, value in (
            ("log_eps", log_eps),
            ("norm_eps", norm_eps),
            ("spatial_eps", spatial_eps),
            ("fusion_eps", fusion_eps),
            ("max_norm", max_norm),
            ("spatial_max_norm", spatial_max_norm),
            ("head_max_norm", head_max_norm),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation}."
            )
        if not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")

        # Valid convolution must leave at least one complete pooling window.
        self._min_n_times = temporal_kernel + pool_kernel - 1
        self._check_declared_n_times()
        sites = self.n_chans // 2
        width = self.n_times - temporal_kernel + 1
        if width == 1 and min(temporal_filters, spatial_filters, fusion_filters) == 1:
            raise ValueError(
                "Layer normalization needs at least two values per view and at fusion. "
                f"When n_times=temporal_kernel={temporal_kernel}, temporal_filters="
                f"{temporal_filters}, spatial_filters={spatial_filters} and "
                f"fusion_filters={fusion_filters} must each exceed one."
            )
        pooled_width = (width - pool_kernel) // pool_stride + 1
        self.view1 = nn.Sequential(
            Conv2dWithConstraint(
                2, temporal_filters, (1, temporal_kernel), bias=False, max_norm=max_norm
            ),
            nn.LayerNorm((temporal_filters, sites, width), eps=norm_eps),
            activation(),
            Conv2dWithConstraint(
                temporal_filters,
                spatial_filters,
                (sites, 1),
                bias=False,
                max_norm=spatial_max_norm,
            ),
            nn.LayerNorm((spatial_filters, 1, width), eps=spatial_eps),
            activation(),
        )
        self.view2 = nn.Sequential(
            Conv2dWithConstraint(
                2, spatial_filters, (sites, 1), bias=False, max_norm=spatial_max_norm
            ),
            nn.LayerNorm((spatial_filters, 1, self.n_times), eps=spatial_eps),
            activation(),
            Conv2dWithConstraint(
                spatial_filters,
                temporal_filters,
                (1, temporal_kernel),
                bias=False,
                max_norm=max_norm,
            ),
            nn.LayerNorm((temporal_filters, 1, width), eps=norm_eps),
            activation(),
        )
        joined = spatial_filters + temporal_filters
        # SAME padding assigns the extra sample of an even kernel to the right.
        self.fusion = nn.Sequential(
            nn.BatchNorm2d(joined, eps=norm_eps),
            nn.ZeroPad2d(((fusion_kernel - 1) // 2, fusion_kernel // 2, 0, 0)),
            Conv2dWithConstraint(
                joined,
                joined,
                (1, fusion_kernel),
                groups=joined,
                bias=False,
                max_norm=max_norm,
            ),
            Conv2dWithConstraint(
                joined, fusion_filters, 1, bias=False, max_norm=max_norm
            ),
            nn.LayerNorm((fusion_filters, 1, width), eps=fusion_eps),
            activation(),
        )
        self.pool = nn.Sequential(
            nn.AvgPool2d((1, pool_kernel), stride=(1, pool_stride)),
            SafeLog(log_eps),
            nn.Dropout(drop_prob),
            nn.Flatten(),
        )
        self.head_max_norm = head_max_norm
        self.final_layer = LinearWithConstraint(
            fusion_filters * pooled_width, self.n_outputs, max_norm=head_max_norm
        )

    def reset_head(self, n_outputs: int) -> None:
        """Replace the readout while retaining the per-class norm limit."""
        self._set_n_outputs(n_outputs)
        self.final_layer = LinearWithConstraint(
            self.final_layer.in_features, n_outputs, max_norm=self.head_max_norm
        )

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Split HbO and HbR into separate planes (B, 2, sites, T).
        paired = x.unflatten(1, (2, -1))
        # Join the two orders of filtering (B, spatial + temporal, 1, W).
        views = torch.cat((self.view1(paired), self.view2(paired)), dim=1)
        # Learn joint power maps (B, fusion_filters, 1, W).
        power = self.fusion(views)
        # Summarize successive intervals (B, fusion_filters * pooled_width).
        features = self.pool(power)
        # Score each class (B, n_outputs).
        return self.final_layer(features)
