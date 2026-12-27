# License: Apache-2.0 (see NOTICE.txt)
# Adapted from iMINDBench's single-session HTNet. Uses Braindecode's Hilbert
# transform, initialization and row constraints with a PyTorch classifier.
"""Hilbert-envelope decoding for time-domain recordings."""

from __future__ import annotations

import math
from functools import partial

import torch
from torch import nn

from braindecode.functional import hilbert_freq, init_weights_
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import MaxNormParametrize


class HTNet(EEGModuleMixin, nn.Module, license="apache-2.0"):
    r"""HTNet from Peterson et al. (2021) [htnet2021]_.

    :bdg-success:`Convolution`

    .. versionadded:: 2.2.0

    The iMINDBench single-session decoder [htnetbench]_ learns spatial
    filters on the amplitude envelopes of temporal filter responses.
    It expects aligned EEG or intracranial channels. It omits the
    cross-participant projection onto common brain regions.

    .. rubric:: Architecture Overview

    For C electrodes, T samples, F = f1, S = F × d and H = f2, with
    default pooling and integer division::

        Time-domain input                 (batch, C, T)
        Temporal filters and envelopes    (batch, F, C, T)
        Spatial filters and pooling       (batch, S, 1, T//4)
        Separable filters and pooling     (batch, H, 1, T//32)
        Flatten and classify              (batch, n_outputs)

    .. rubric:: Macro Components

    - ``HTNet.temporal_conv``. **Operations.** Convolve each electrode
      with shared kernels, then take the analytic magnitude.
      **Role.** Measure how each learned band's amplitude varies in time.
    - ``HTNet.spatial_depthwise``. **Operations.** Mix electrodes separately
      per band, activate and average pool. **Role.** Learn spatial patterns
      in the envelopes.
    - ``HTNet.separable``. **Operations.** Depthwise temporal convolution
      followed by pointwise mixing. **Role.** Combine changes across bands.
    - ``HTNet.final_layer``. **Operations.** Linearly project all pooled
      features. **Role.** Return one logit per output.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal. Defaults follow the iMINDBench one-second, 500 Hz recipe.
      A 500-sample window yields 15 pooled values per output filter.
    - Spatial. Keep electrode order, units and preprocessing consistent
      between training and inference. Pass time samples in the last axis.
    - Spectral. For a filter response :math:`u` and Hilbert transform
      :math:`\mathcal H`, the benchmark's ``compute_val="power"`` returns
      :math:`\sqrt{u^2 + (\mathcal H u)^2}`. This is the amplitude.
      The recipe uses no log transform, baseline correction or phase features.

    .. rubric:: Additional Mechanisms

    To reproduce the benchmark's training constraints, call
    ``model.apply_max_norm_constraints()`` after each ``optimizer.step()``.
    A forward pass alone leaves the weights unconstrained.

    Parameters
    ----------
    f1 : int, default=8
        Number of temporal filters.
    d : int, default=2
        Spatial filters per temporal filter.
    f2 : int, default=16
        Width of the pointwise projection.
    kernel_length : int, default=32
        Temporal kernel length in input samples.
    separable_kernel_length : int, default=8
        Depthwise kernel length after the first pool.
    pool_sizes : tuple of int, default=(4, 8)
        Width and stride of each average pool. Their product must fit in T.
    drop_prob : float, default=0.5
        Elementwise dropout probability after each pool (``dropout_rate``).
    activation : type of nn.Module, default=nn.ELU
        Activation before each pool.
    batch_norm_eps : float, default=0.001
        Stability term in batch normalization.
    batch_norm_momentum : float, default=0.01
        Weight of new observations in running statistics.
    depthwise_max_norm : float, default=1.0
        Post-update norm limit for each spatial filter.
    norm_rate : float, default=0.25
        Post-update norm limit for each classifier row.

    References
    ----------
    .. [htnet2021] Peterson, S. M., Steine-Hanson, Z., Davis, N.,
       Rao, R. P. N., & Brunton, B. W. (2021). Generalized neural decoders
       for transfer learning across participants and recording modalities.
       Journal of Neural Engineering, 18, 026014.
       https://doi.org/10.1088/1741-2552/abda0b
    .. [htnetbench] iMINDBench. HTNet single-session decoder.
       `Model <https://github.com/imindbench/iMINDBench/blob/3a2125aa6990b7a206659ab42407f24c0b66ada0/imindbench/models/htnet_model.py>`__
       and `500 Hz settings <https://github.com/imindbench/iMINDBench/blob/3a2125aa6990b7a206659ab42407f24c0b66ada0/imindbench/conf/model/htnet_500Hz.yaml>`__.
    """

    _time_axis = "fixed"  # fixed: final_layer.weight
    _channel_axis = "fixed"  # fixed: spatial_depthwise.weight

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        f1: int = 8,
        d: int = 2,
        f2: int = 16,
        kernel_length: int = 32,
        separable_kernel_length: int = 8,
        pool_sizes: tuple[int, int] = (4, 8),
        drop_prob: float = 0.5,
        activation: type[nn.Module] = nn.ELU,
        batch_norm_eps: float = 0.001,
        batch_norm_momentum: float = 0.01,
        depthwise_max_norm: float = 1.0,
        norm_rate: float = 0.25,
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
        if len(pool_sizes) != 2:
            raise ValueError(f"pool_sizes must have two entries, got {pool_sizes}.")
        for name, size in (
            ("n_chans", self.n_chans),
            ("n_outputs", self.n_outputs),
            ("f1", f1),
            ("d", d),
            ("f2", f2),
            ("kernel_length", kernel_length),
            ("separable_kernel_length", separable_kernel_length),
            ("pool_sizes", pool_sizes[0]),
            ("pool_sizes", pool_sizes[1]),
        ):
            if not isinstance(size, int) or isinstance(size, bool) or size < 1:
                raise ValueError(f"{name} must use positive integers, got {size}.")
        stride = math.prod(pool_sizes)
        if self.n_times < stride:
            raise ValueError(f"n_times must be at least {stride}, got {self.n_times}.")
        if not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")
        if not 0 <= batch_norm_momentum <= 1:
            raise ValueError(
                f"batch_norm_momentum must be in [0, 1], got {batch_norm_momentum}."
            )
        for name, value in (
            ("batch_norm_eps", batch_norm_eps),
            ("depthwise_max_norm", depthwise_max_norm),
            ("norm_rate", norm_rate),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )

        self.spatial_constraint = MaxNormParametrize(depthwise_max_norm)
        self.classifier_constraint = MaxNormParametrize(norm_rate)
        norm = partial(nn.BatchNorm2d, eps=batch_norm_eps, momentum=batch_norm_momentum)
        spatial = f1 * d
        self.temporal_conv = nn.Conv2d(
            1, f1, (1, kernel_length), padding="same", bias=False
        )
        self.bn_temporal = norm(f1)
        self.spatial_depthwise = nn.Conv2d(
            f1, spatial, (self.n_chans, 1), groups=f1, bias=False
        )
        self.pool1 = nn.Sequential(
            norm(spatial),
            activation(),
            nn.AvgPool2d((1, pool_sizes[0])),
            nn.Dropout(drop_prob),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(
                spatial,
                spatial,
                (1, separable_kernel_length),
                groups=spatial,
                padding="same",
                bias=False,
            ),
            nn.Conv2d(spatial, f2, 1, bias=False),
        )
        self.pool2 = nn.Sequential(
            norm(f2),
            activation(),
            nn.AvgPool2d((1, pool_sizes[1])),
            nn.Dropout(drop_prob),
        )
        # Each non-overlapping pool discards its incomplete trailing window.
        self.final_layer = nn.Linear(f2 * (self.n_times // stride), self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Use Glorot kernels and zero biases on construction and reset."""
        self.apply(
            partial(
                init_weights_, weights={(nn.Conv2d, nn.Linear): nn.init.xavier_uniform_}
            )
        )

    @torch.no_grad()
    def apply_max_norm_constraints(self) -> None:
        """Project spatial and classifier rows after an optimizer update."""
        spatial = self.spatial_depthwise.weight
        spatial.copy_(self.spatial_constraint(spatial))
        if isinstance(self.final_layer, nn.Linear):
            head = self.final_layer.weight
            head.copy_(self.classifier_constraint(head))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Filter each electrode independently, (batch, F, C, T).
        x = self.temporal_conv(x.unsqueeze(1))
        # Take analytic magnitude on the time axis, (batch, F, C, T).
        x = torch.linalg.vector_norm(hilbert_freq(x), dim=-1)
        # Normalize envelopes, then mix electrodes, (batch, S, 1, T).
        x = self.spatial_depthwise(self.bn_temporal(x))
        # Activate and pool, (batch, S, 1, T1).
        x = self.pool1(x)
        # Filter each trace and mix bands, (batch, H, 1, T1).
        x = self.separable(x)
        # Activate and pool again, (batch, H, 1, T2).
        x = self.pool2(x)
        # Classify all pooled samples, (batch, n_outputs).
        return self.final_layer(x.flatten(1))
