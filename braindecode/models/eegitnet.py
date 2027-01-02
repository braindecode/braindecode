# Authors: Ghaith Bouallegue <ghaithbouallegue@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#
# License: BSD-3
import torch
from einops.layers.torch import Rearrange
from pydantic import NonNegativeInt, PositiveInt
from torch import nn
from torch.nn.utils.parametrize import register_parametrization

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Probability
from braindecode.modules import (
    DepthwiseConv2d,
    Ensure4d,
    InceptionBlock,
    LinearWithConstraint,
    MaxNormParametrize,
)


class EEGITNet(EEGModuleMixin, nn.Sequential):
    r"""EEG-ITNet from Salami, et al (2022) [Salami2022]_

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent`

    :Application: Motor Imagery
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 125 Hz
    :Example: ``EEGITNet(n_chans=22, n_outputs=4, n_times=500)``

    .. figure:: ../_static/model/eegitnet.jpg
        :align: center
        :alt: EEG-ITNet Architecture

    EEG-ITNet: An Explainable Inception Temporal
    Convolutional Network for motor imagery classification from
    Salami et al. 2022.

    See [Salami2022]_ for details.

    Code adapted from https://github.com/abbassalami/eeg-itnet

    Parameters
    ----------
    drop_prob : float
        Dropout probability.
    activation : nn.Module, default=nn.ELU
        Activation function class to apply. Should be a PyTorch activation
        module class like ``nn.ReLU`` or ``nn.ELU``. Default is ``nn.ELU``.
    n_filters_time : int, default=2
        Number of temporal filters in the first inception branch. The second
        and third branches use two and four times as many.
    kernel_length : int, optional
        Kernel length for inception branches. Determines the temporal receptive field.
        Default is 16.
    pool_kernel : int, optional
        Pooling kernel size for the average pooling layer. Default is 4.
    tcn_in_channel : int, optional
        Number of input channels for Temporal Convolutional (TC) blocks. Must equal
        ``7 * n_filters_time``, the width of the inception output. Default is 14.
    tcn_kernel_size : int, optional
        Kernel size for the TC blocks. Determines the temporal receptive field.
        Default is 4.
    tcn_padding : int, optional
        Padding size for the TC blocks to maintain the input dimensions. Default is 3.
    drop_prob : float, optional
        Dropout probability applied after certain layers to prevent overfitting.
        Default is 0.4.
    tcn_dilatation : int, optional
        Dilation rate for the first TC block. Subsequent blocks will have
        dilation rates multiplied by powers of 2. Default is 1.

    Notes
    -----
    This implementation is not guaranteed to be correct, has not been checked
    by original authors, only reimplemented from the paper based on author implementation.


    References
    ----------
    .. [Salami2022] A. Salami, J. Andreu-Perez and H. Gillmeister, "EEG-ITNet:
        An Explainable Inception Temporal Convolutional Network for motor
        imagery classification," in IEEE Access,
        doi: 10.1109/ACCESS.2022.3161489.

    .. versionadded:: 0.7
    """

    _time_axis = "fixed"  # fixed: final_layer.parametrizations.weight.original
    _channel_axis = (
        "fixed"  # fixed: inception_block.branches.0.2.parametrizations.weight.original
    )

    def __init__(
        self,
        # Braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        n_times: int | None = None,
        chs_info: list[dict] | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        # Model parameters
        n_filters_time: PositiveInt = 2,
        kernel_length: PositiveInt = 16,
        pool_kernel: PositiveInt = 4,
        tcn_in_channel: PositiveInt = 14,
        tcn_kernel_size: PositiveInt = 4,
        tcn_padding: NonNegativeInt = 3,
        drop_prob: Probability = 0.4,
        tcn_dilatation: PositiveInt = 1,
        activation: type[nn.Module] = nn.ELU,
    ) -> None:
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        self.mapping = {
            # final_layer is max-norm constrained, so its weight lives under the
            # parametrization buffer rather than ``final_layer.weight``.
            "classification.1.weight": "final_layer.parametrizations.weight.original",
            "classification.1.bias": "final_layer.bias",
        }

        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq

        # ======== Handling EEG input ========================
        self.add_module(
            "input_preprocess",
            nn.Sequential(Ensure4d(), Rearrange("ba ch t 1 -> ba 1 ch t")),
        )
        # ======== Inception branches ========================
        block11 = self._get_inception_branch(
            in_channels=self.n_chans,
            out_channels=n_filters_time,
            kernel_length=kernel_length,
            activation=activation,
        )
        block12 = self._get_inception_branch(
            in_channels=self.n_chans,
            out_channels=n_filters_time * 2,
            kernel_length=kernel_length * 2,
            activation=activation,
        )
        block13 = self._get_inception_branch(
            in_channels=self.n_chans,
            out_channels=n_filters_time * 4,
            kernel_length=kernel_length * 4,
            activation=activation,
        )
        self.add_module("inception_block", InceptionBlock((block11, block12, block13)))
        self.pool1 = self.add_module(
            "pooling",
            nn.Sequential(
                nn.AvgPool2d(kernel_size=(1, pool_kernel)), nn.Dropout(drop_prob)
            ),
        )
        if tcn_padding != tcn_dilatation * (tcn_kernel_size - 1):
            raise ValueError(
                "The TC blocks keep the time axis only with tcn_padding == "
                "tcn_dilatation * (tcn_kernel_size - 1)."
            )
        if tcn_in_channel != 7 * n_filters_time:
            raise ValueError(
                "tcn_in_channel must equal the inception output width, "
                f"7 * n_filters_time = {7 * n_filters_time}, got {tcn_in_channel}."
            )
        # =========== TC blocks =====================
        self.add_module(
            "TC_block1",
            _TCBlock(
                in_ch=tcn_in_channel,
                kernel_length=tcn_kernel_size,
                dilatation=tcn_dilatation,
                padding=tcn_padding,
                drop_prob=drop_prob,
                activation=activation,
            ),
        )
        # ================================
        self.add_module(
            "TC_block2",
            _TCBlock(
                in_ch=tcn_in_channel,
                kernel_length=tcn_kernel_size,
                dilatation=tcn_dilatation * 2,
                padding=tcn_padding * 2,
                drop_prob=drop_prob,
                activation=activation,
            ),
        )
        # ================================
        self.add_module(
            "TC_block3",
            _TCBlock(
                in_ch=tcn_in_channel,
                kernel_length=tcn_kernel_size,
                dilatation=tcn_dilatation * 4,
                padding=tcn_padding * 4,
                drop_prob=drop_prob,
                activation=activation,
            ),
        )
        # ================================
        self.add_module(
            "TC_block4",
            _TCBlock(
                in_ch=tcn_in_channel,
                kernel_length=tcn_kernel_size,
                dilatation=tcn_dilatation * 8,
                padding=tcn_padding * 8,
                drop_prob=drop_prob,
                activation=activation,
            ),
        )

        # ============= Dimensionality reduction ===================
        self.add_module(
            "dim_reduction",
            nn.Sequential(
                # The authors' DR layer keeps the width (14 filters, paper III-C),
                # it does not double it.
                nn.Conv2d(tcn_in_channel, tcn_in_channel, kernel_size=(1, 1)),
                nn.BatchNorm2d(tcn_in_channel),
                activation(),
                nn.AvgPool2d((1, tcn_kernel_size)),
                nn.Dropout(drop_prob),
            ),
        )
        # ============== Classifier ==================
        # Moved flatten to another layer
        self.add_module("flatten", nn.Flatten())

        # The inception branches keep the time axis ("same" padding) and
        # collapse the electrodes; the causal TC blocks keep it too. Only the
        # two average poolings shorten it.
        n_time = self.n_times // pool_kernel // tcn_kernel_size
        if n_time < 1:
            raise ValueError(
                "The convolutions and poolings leave no time sample: too small "
                f"`n_times`/`input_window_seconds` for the input {self.input_shape}."
            )
        num_features = tcn_in_channel * n_time

        # The authors constrain the final dense with ``max_norm(0.25)``.
        self.add_module(
            "final_layer",
            LinearWithConstraint(num_features, self.n_outputs, max_norm=0.25),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the layers in order on ``x``, ``(batch, n_chans, n_times)``."""
        for module in self:
            x = module(x)
        return x

    @staticmethod
    def _get_inception_branch(
        in_channels,
        out_channels,
        kernel_length,
        depth_multiplier=1,
        activation: type[nn.Module] = nn.ELU,
    ):
        # The authors constrain the spatial depthwise conv with
        # ``depthwise_constraint = MaxNorm(max_value=1)``.
        spatial_depthwise = DepthwiseConv2d(
            out_channels,
            kernel_size=(in_channels, 1),
            depth_multiplier=depth_multiplier,
            bias=False,
            padding="valid",
        )
        register_parametrization(
            spatial_depthwise, "weight", MaxNormParametrize(max_norm=1.0)
        )
        return nn.Sequential(
            nn.Conv2d(
                1,
                out_channels,
                kernel_size=(1, kernel_length),
                padding="same",
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            spatial_depthwise,
            nn.BatchNorm2d(out_channels),
            activation(),
        )


class _TCBlock(nn.Module):
    r"""
    Temporal Convolutional (TC) block.

    This module applies two depthwise separable convolutions with dilation and residual
    connections, commonly used in temporal convolutional networks to capture long-range
    dependencies in time-series data.

    Parameters
    ----------
    in_ch : int
        Number of input channels.
    kernel_length : int
        Length of the convolutional kernels.
    dilatation : int
        Dilatation rate for the convolutions.
    padding : int
        Amount of padding to add to the input.
    drop_prob : float, optional
        Dropout probability. Default is 0.4.
    activation : nn.Module class, optional
        Activation function class to use. Should be a PyTorch activation module class
        like ``nn.ReLU`` or ``nn.ELU``. Default is ``nn.ELU``.
    """

    def __init__(
        self,
        in_ch,
        kernel_length,
        dilatation,
        padding,
        drop_prob=0.4,
        activation: type[nn.Module] = nn.ELU,
    ):
        super().__init__()
        self.pad = padding
        self.tc1 = nn.Sequential(
            DepthwiseConv2d(
                in_ch,
                kernel_size=(1, kernel_length),
                depth_multiplier=1,
                dilation=(1, dilatation),
                bias=False,
                padding="valid",
            ),
            nn.BatchNorm2d(in_ch),
            activation(),
            nn.Dropout(drop_prob),
        )

        self.tc2 = nn.Sequential(
            DepthwiseConv2d(
                in_ch,
                kernel_size=(1, kernel_length),
                depth_multiplier=1,
                dilation=(1, dilatation),
                bias=False,
                padding="valid",
            ),
            nn.BatchNorm2d(in_ch),
            activation(),
            nn.Dropout(drop_prob),
        )

    def forward(self, x):
        residual = x
        paddings = (self.pad, 0, 0, 0, 0, 0, 0, 0)
        x = nn.functional.pad(x, paddings)
        x = self.tc1(x)
        x = nn.functional.pad(x, paddings)
        x = self.tc2(x) + residual
        return x
