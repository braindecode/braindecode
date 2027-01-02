# Authors: Robin Schirrmeister <robintibor@gmail.com>
#
# License: BSD (3-clause)

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch
from einops.layers.torch import Rearrange
from pydantic import NonNegativeFloat, PositiveInt
from torch import nn
from torch.nn import init

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Probability
from braindecode.modules import (
    CombinedConv,
    Ensure4d,
    Expression,
    SafeLog,
    Square,
    SqueezeFinalOutput,
)


class ShallowFBCSPNet(EEGModuleMixin, nn.Sequential):
    r"""Shallow ConvNet model from Schirrmeister et al (2017) [Schirrmeister2017]_.

    :bdg-success:`Convolution`

    :Application: General
    :Modality: EEG
    :Task: Prediction
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``ShallowFBCSPNet(n_chans=22, n_outputs=4, n_times=1000, sfreq=250)``

    .. figure:: https://onlinelibrary.wiley.com/cms/asset/221ea375-6701-40d3-ab3f-e411aad62d9e/hbm23730-fig-0002-m.jpg
        :align: center
        :alt: ShallowNet Architecture

    Model described in [Schirrmeister2017]_.

    Parameters
    ----------
    n_filters_time : int
        Number of temporal filters.
    filter_time_length : int
        Length of the temporal filter.
    n_filters_spat : int
        Number of spatial filters.
    pool_time_length : int
        Length of temporal pooling filter.
    pool_time_stride : int
        Length of stride between temporal pooling filters.
    final_conv_length : int | str
        Length of the final convolution layer.
        If set to "auto", length of the input signal must be specified.
    conv_nonlin : type[nn.Module] | Callable
        Non-linear module class to be used after convolution layers.
        For backward compatibility, callables are also accepted and wrapped
        with :class:`~braindecode.modules.Expression`.
    pool_mode : str
        Method to use on pooling layers. "max" or "mean".
    activation_pool_nonlin : type[nn.Module]
        Non-linear module class to be used after pooling layers.
    split_first_layer : bool
        Split first layer into temporal and spatial layers (True) or just use temporal (False).
        There would be no non-linearity between the split layers.
    batch_norm : bool
        Whether to use batch normalisation.
    batch_norm_alpha : float
        Momentum for BatchNorm2d.
    drop_prob : float
        Dropout probability.

    References
    ----------
    .. [Schirrmeister2017] Schirrmeister, R. T., Springenberg, J. T., Fiederer,
       L. D. J., Glasstetter, M., Eggensperger, K., Tangermann, M., Hutter, F.
       & Ball, T. (2017).
       Deep learning with convolutional neural networks for EEG decoding and
       visualization.
       Human Brain Mapping , Aug. 2017.
       Online: http://dx.doi.org/10.1002/hbm.23730

    .. versionadded:: 0.5
    """

    _time_axis = "dense"
    _dense_conversion = True
    _channel_axis = "fixed"  # fixed: conv_time_spat.conv_spat.weight
    _feature_axis = 1

    def __init__(
        self,
        n_chans: int | None = None,
        n_outputs: int | None = None,
        n_times: int | None = None,
        n_filters_time: PositiveInt = 40,
        filter_time_length: PositiveInt = 25,
        n_filters_spat: PositiveInt = 40,
        pool_time_length: PositiveInt = 75,
        pool_time_stride: PositiveInt = 15,
        final_conv_length: Literal["auto"] | PositiveInt = "auto",
        conv_nonlin: type[nn.Module] | Callable = Square,
        pool_mode: Literal["mean", "max"] = "mean",
        activation_pool_nonlin: type[nn.Module] = SafeLog,
        split_first_layer: bool = True,
        batch_norm: bool = True,
        batch_norm_alpha: NonNegativeFloat | None = 0.1,
        drop_prob: Probability = 0.5,
        chs_info: list[dict] | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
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
        if final_conv_length == "auto":
            assert self.n_times is not None
        self.n_filters_time = n_filters_time
        self.filter_time_length = filter_time_length
        self.n_filters_spat = n_filters_spat
        self.pool_time_length = pool_time_length
        self.pool_time_stride = pool_time_stride
        self.final_conv_length = final_conv_length
        self.conv_nonlin = conv_nonlin
        self.pool_mode = pool_mode
        self.pool_nonlin = activation_pool_nonlin
        self.split_first_layer = split_first_layer
        self.batch_norm = batch_norm
        self.batch_norm_alpha = batch_norm_alpha
        self.drop_prob = drop_prob

        self.mapping = {
            "conv_classifier.weight": "final_layer.conv_classifier.weight",
            "conv_classifier.bias": "final_layer.conv_classifier.bias",
        }
        if self.split_first_layer:
            self.mapping.update(
                {
                    "conv_time.weight": "conv_time_spat.conv_time.weight",
                    "conv_spat.weight": "conv_time_spat.conv_spat.weight",
                    "conv_time.bias": "conv_time_spat.conv_time.bias",
                    "conv_spat.bias": "conv_time_spat.conv_spat.bias",
                }
            )

        self.add_module("ensuredims", Ensure4d())
        pool_class = dict(max=nn.MaxPool2d, mean=nn.AvgPool2d)[self.pool_mode]
        if self.split_first_layer:
            self.add_module("dimshuffle", Rearrange("batch C T 1 -> batch 1 T C"))
            self.add_module(
                "conv_time_spat",
                CombinedConv(
                    in_chans=self.n_chans,
                    n_filters_time=self.n_filters_time,
                    n_filters_spat=self.n_filters_spat,
                    filter_time_length=filter_time_length,
                    bias_time=True,
                    bias_spat=not self.batch_norm,
                ),
            )
            n_filters_conv = self.n_filters_spat
        else:
            self.add_module(
                "conv_time",
                nn.Conv2d(
                    self.n_chans,
                    self.n_filters_time,
                    (self.filter_time_length, 1),
                    stride=1,
                    bias=not self.batch_norm,
                ),
            )
            n_filters_conv = self.n_filters_time
        if self.batch_norm:
            self.add_module(
                "bnorm",
                nn.BatchNorm2d(
                    n_filters_conv, momentum=self.batch_norm_alpha, affine=True
                ),
            )
        if isinstance(self.conv_nonlin, type):
            self.add_module("conv_nonlin_exp", self.conv_nonlin())
        else:
            # Backward compat: accept a callable (e.g. square function)
            self.add_module("conv_nonlin_exp", Expression(self.conv_nonlin))
        self.add_module(
            "pool",
            pool_class(
                kernel_size=(self.pool_time_length, 1),
                stride=(self.pool_time_stride, 1),
            ),
        )
        self.add_module("pool_nonlin_exp", self.pool_nonlin())
        self.add_module("drop", nn.Dropout(p=self.drop_prob))
        if self.final_conv_length == "auto":
            # The temporal convolution keeps n_times - filter_time_length + 1
            # samples; the pooling windows them pool_time_stride apart
            n_conv = self.n_times - self.filter_time_length + 1
            self.final_conv_length = (
                n_conv - self.pool_time_length
            ) // self.pool_time_stride + 1
            if self.final_conv_length < 1:
                raise ValueError(
                    "The convolutions and poolings leave no time sample: too small "
                    f"`n_times`/`input_window_seconds` for the input {self.input_shape}."
                )

        # Incorporating classification module and subsequent ones in one final layer
        module = nn.Sequential()

        module.add_module(
            "conv_classifier",
            nn.Conv2d(
                n_filters_conv,
                self.n_outputs,
                (self.final_conv_length, 1),
                bias=True,
            ),
        )

        module.add_module("squeeze", SqueezeFinalOutput())

        self.add_module("final_layer", module)
        self._min_n_times = (
            (self.final_conv_length - 1) * self.pool_time_stride
            + self.pool_time_length
            + self.filter_time_length
            - 1
        )

        # Initialization, xavier is same as in paper...
        self._init_parameters()

        self.train()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the layers in order on ``x``, ``(batch, n_chans, n_times)``."""
        for module in self:
            x = module(x)
        return x

    def _init_parameters(self) -> None:
        """Model-specific initialization (see ``reset_parameters``)."""
        if self.split_first_layer:
            init.xavier_uniform_(self.conv_time_spat.conv_time.weight, gain=1)
            init.constant_(self.conv_time_spat.conv_time.bias, 0)
            init.xavier_uniform_(self.conv_time_spat.conv_spat.weight, gain=1)
            if not self.batch_norm:
                init.constant_(self.conv_time_spat.conv_spat.bias, 0)
        else:
            init.xavier_uniform_(self.conv_time.weight, gain=1)
            if not self.batch_norm:
                init.constant_(self.conv_time.bias, 0)
        if self.batch_norm:
            init.constant_(self.bnorm.weight, 1)
            init.constant_(self.bnorm.bias, 0)
        init.xavier_uniform_(self.final_layer.conv_classifier.weight, gain=1)
        init.constant_(self.final_layer.conv_classifier.bias, 0)
