from __future__ import annotations

from typing import Any, Literal

import torch
from einops.layers.torch import Rearrange
from mne.utils import warn
from pydantic import NonNegativeFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin, deprecated_init_flags
from braindecode.models.util import Sizes
from braindecode.modules import (
    Conv2dWithConstraint,
    FilterBankLayer,
    LinearWithConstraint,
)
from braindecode.modules.stats import STAT_LAYERS


@deprecated_init_flags(
    # 2.0 returned only the logits while tracing.
    return_features=lambda out: (
        out["logits"] if torch.jit.is_tracing() else (out["logits"], out["features"])
    ),
)
class FBMSNet(EEGModuleMixin, nn.Module):
    r"""FBMSNet from Liu et al (2022) [fbmsnet]_.

    :bdg-success:`Convolution` :bdg-primary:`Filterbank`

    .. figure:: https://raw.githubusercontent.com/Want2Vanish/FBMSNet/refs/heads/main/FBMSNet.png
        :align: center
        :alt: FBMSNet Architecture

    0. **FilterBank Layer**: Applying filterbank to transform the input.

    1. **Temporal Convolution Block**: Utilizes mixed depthwise convolution
       (MixConv) to extract multiscale temporal features from multiview EEG
       representations. The input is split into groups corresponding to different
       views each convolved with kernels of varying sizes.
       Kernel sizes are set relative to the EEG
       sampling rate, with ratio coefficients [0.5, 0.25, 0.125, 0.0625],
       dividing the input into four groups.

    2. **Spatial Convolution Block**: Applies depthwise convolution with a kernel
       size of (n_chans, 1) to span all EEG channels, effectively learning spatial
       filters. This is followed by batch normalization and the Swish activation
       function. A maximum norm constraint of 2 is imposed on the convolution
       weights to regularize the model.

    3. **Temporal Log-Variance Block**: Computes the log-variance.

    4. **Classification Layer**: A fully connected with weight constraint.

    Notes
    -----
    This implementation is not guaranteed to be correct and has not been checked
    by the original authors; it has only been reimplemented from the paper
    description and source code [fbmsnetcode]_. There is an extra layer here to
    compute the filterbank during bash time and not on data time. This avoids
    data-leak, and allows the model to follow the braindecode convention.

    Parameters
    ----------
    n_bands : int, default=9
        Number of input channels (e.g., number of frequency bands).
    n_filters_spat : int, default=36
        Number of output channels from the MixedConv2d layer.
    temporal_layer : str, default='LogVarLayer'
        Temporal aggregation layer to use.
    n_dim : int, default=3
        Dimension of the temporal reduction layer.
    stride_factor : int, default=4
        Stride factor for temporal segmentation.
    dilatability : int, default=8
        Expansion factor for the spatial convolution block.
    activation : nn.Module, default=nn.SiLU
        Activation function class to apply.
    kernels_weights : Sequence[int], default=(15, 31, 63, 125)
        Kernel sizes for the MixedConv2d layer.
    cnn_max_norm : float, default=2
        Maximum norm constraint for the convolutional layers.
    linear_max_norm : float, default=0.5
        Maximum norm constraint for the linear layers.
    filter_parameters : dict, default=None
        Dictionary of parameters to use for the FilterBankLayer.
        If None, a default Chebyshev Type II filter with transition bandwidth of
        2 Hz and stop-band ripple of 30 dB will be used.
    return_features : bool, default=False
        Deprecated, removed in 2.3: call ``model(x, return_features=True)`` instead.
        If True, the forward method returns the class logits and the flattened
        features before the final classification layer.
    verbose : bool, default False
        Verbose parameter to create the filter using mne.

    References
    ----------
    .. [fbmsnet] Liu, K., Yang, M., Yu, Z., Wang, G., & Wu, W. (2022).
        FBMSNet: A filter-bank multi-scale convolutional neural network for
        EEG-based motor imagery decoding. IEEE Transactions on Biomedical
        Engineering, 70(2), 436-445.
    .. [fbmsnetcode] Liu, K., Yang, M., Yu, Z., Wang, G., & Wu, W. (2022).
        FBMSNet: A filter-bank multi-scale convolutional neural network for
        EEG-based motor imagery decoding.
        https://github.com/Want2Vanish/FBMSNet

    .. versionadded:: 1.0
    """

    _time_axis = "free"
    _channel_axis = "fixed"  # fixed: spatial_conv.0.parametrizations.weight.original

    def __init__(
        self,
        # Braindecode parameters
        n_chans: int | None = None,
        n_outputs: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        # models parameters
        n_bands: PositiveInt | list[tuple[float, float]] | None = 9,
        n_filters_spat: PositiveInt = 36,
        temporal_layer: Literal[
            "VarLayer", "StdLayer", "LogVarLayer", "MeanLayer", "MaxLayer"
        ] = "LogVarLayer",
        n_dim: PositiveInt = 3,
        stride_factor: PositiveInt = 4,
        dilatability: PositiveInt = 8,
        activation: type[nn.Module] = nn.SiLU,
        kernels_weights: Sizes = (15, 31, 63, 125),
        cnn_max_norm: NonNegativeFloat = 2,
        linear_max_norm: NonNegativeFloat = 0.5,
        verbose: bool = False,
        filter_parameters: dict[Any, Any] | None = None,
        return_features: bool = False,
    ) -> None:
        super().__init__(
            n_chans=n_chans,
            n_outputs=n_outputs,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq

        # Parameters
        self.n_bands = n_bands
        self.n_filters_spat = n_filters_spat
        self.n_dim = n_dim
        self.stride_factor = stride_factor
        self.activation = activation
        self.dilatability = dilatability
        self.kernels_weights = kernels_weights
        self.filter_parameters = filter_parameters or {}
        self.out_channels_spatial = self.n_filters_spat * self.dilatability

        if self.n_times % self.stride_factor != 0:
            warn(
                f"Time dimension ({self.n_times}) is not divisible by"
                f" stride_factor ({self.stride_factor}). Input will be padded.",
                UserWarning,
            )

        # Layers
        # Following paper nomeclature
        self.spectral_filtering = FilterBankLayer(
            n_chans=self.n_chans,
            sfreq=self.sfreq,
            band_filters=self.n_bands,
            verbose=verbose,
            **self.filter_parameters,
        )
        # As we have an internal process to create the bands,
        # we get the values from the filterbank
        self.n_bands = self.spectral_filtering.n_bands

        # MixedConv2d Layer
        self.mix_conv = nn.Sequential(
            _MixedConv2d(
                in_channels=self.n_bands,
                out_channels=self.n_filters_spat,
                stride=1,
                dilation=1,
                depthwise=False,
                kernels_weights=kernels_weights,
            ),
            nn.BatchNorm2d(self.n_filters_spat),
        )

        # Spatial Convolution Block (SCB)
        self.spatial_conv = nn.Sequential(
            Conv2dWithConstraint(
                in_channels=self.n_filters_spat,
                out_channels=self.out_channels_spatial,
                kernel_size=(self.n_chans, 1),
                groups=self.n_filters_spat,
                max_norm=cnn_max_norm,
                padding=0,
            ),
            nn.BatchNorm2d(self.out_channels_spatial),
            self.activation(),
        )

        # Padding layer
        if self.n_times % self.stride_factor != 0:
            self.padding_size = stride_factor - (self.n_times % stride_factor)
            self.n_times_padded = self.n_times + self.padding_size
            self.padding_layer = nn.ConstantPad1d((0, self.padding_size), 0.0)
        else:
            self.padding_layer = nn.Identity()
            self.n_times_padded = self.n_times

        # Temporal Aggregation Layer
        self.temporal_layer = STAT_LAYERS[temporal_layer](dim=self.n_dim)  # type: ignore

        self.flatten_layer = Rearrange("batch ... -> batch (...)")

        # Final fully connected layer
        self.final_layer = LinearWithConstraint(
            in_features=self.out_channels_spatial * self.stride_factor,
            out_features=self.n_outputs,
            max_norm=linear_max_norm,
        )
        self._n_times_step = self.stride_factor
        self.on_non_divisible = "pad"
        self._snaps_in_prepare_inputs = False
        self._min_n_times = (
            2 if temporal_layer in ("VarLayer", "StdLayer", "LogVarLayer") else 1
        ) * self.stride_factor
        self._check_declared_n_times()

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """
        Forward pass of the FBMSNet model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape (batch_size, n_chans, n_times).
        return_features : bool, default=False
            If True, return ``{"features": features, "cls_token": None, "logits": logits}``.

        Returns
        -------
        torch.Tensor or dict
            Output tensor with shape (batch_size, n_outputs), or feature dict
            when ``return_features=True``.
            In TorchScript mode, only the output tensor is returned.
        """
        batch, _, _ = x.shape

        # shape: (batch, n_chans, n_times)
        x = self.spectral_filtering(x)
        # shape: (batch, n_bands, n_chans, n_times)

        # Mixed convolution
        x = self.mix_conv(x)
        # shape: (batch, self.n_filters_spat, n_chans, n_times)

        # Spatial convolution block
        x = self.spatial_conv(x)
        # shape: (batch, self.out_channels_spatial, 1, n_times)

        # Apply some padding to the input to make it divisible by the stride factor
        rem = x.shape[-1] % self.stride_factor
        if rem != 0 and self.on_non_divisible == "crop":
            x = x[..., : x.shape[-1] - rem]
        elif rem != 0:
            x = nn.functional.pad(x, (0, self.stride_factor - rem))
        # shape: (batch, self.out_channels_spatial, 1, n_times_padded)

        # Reshape for temporal layer
        x = x.view(batch, self.out_channels_spatial, self.stride_factor, -1)
        # shape: (batch, self.out_channels_spatial, self.stride_factor, n_times/self.stride_factor)

        # Temporal aggregation
        x = self.temporal_layer(x)
        # shape: (batch, self.out_channels_spatial, self.stride_factor, 1)

        # Flatten and classify
        features = self.flatten_layer(x)
        # shape: (batch, self.out_channels_spatial*self.stride_factor)

        logits = self.final_layer(features)
        # shape: (batch, n_outputs)
        if torch.jit.is_scripting() or torch.jit.is_tracing():
            return logits
        if return_features:
            return {"features": features, "cls_token": None, "logits": logits}
        return logits


class _MixedConv2d(nn.Module):
    r"""Mixed Grouped Convolution for multiscale feature extraction."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernels_weights=(15, 31, 63, 125),
        stride=1,
        dilation=1,
        depthwise=False,
    ):
        super().__init__()

        num_groups = len(kernels_weights)
        in_splits = self._split_channels(in_channels, num_groups)
        out_splits = self._split_channels(out_channels, num_groups)
        self.splits = in_splits

        self.convs = nn.ModuleList()
        # Create a convolutional layer for each kernel size
        for k, in_ch, out_ch in zip(kernels_weights, in_splits, out_splits):
            conv_groups = out_ch if depthwise else 1
            conv = nn.Conv2d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=(1, k),
                stride=stride,
                padding="same",
                dilation=dilation,
                groups=conv_groups,
                bias=False,
            )
            self.convs.append(conv)

    @staticmethod
    def _split_channels(num_chan, num_groups):
        """
        Splits the total number of channels into a specified
        number of groups as evenly as possible.

        Parameters
        ----------
        num_chan : int
            The total number of channels to split.
        num_groups : int
            The number of groups to split the channels into.

        Returns
        -------
        list of int
            A list containing the number of channels in each group.
            The first group may have more channels if the division is not even.
        """
        split = [num_chan // num_groups for _ in range(num_groups)]
        split[0] += num_chan - sum(split)
        return split

    def forward(self, x):
        # Split the input tensor `x` along the channel dimension (dim=1) into groups.
        # The size of each group is defined by `self.splits`, which is calculated
        # based on the number of input channels and the number of kernel sizes.
        x_split = torch.split(x, self.splits, 1)

        # For each split group, apply the corresponding convolutional layer.
        # `self.values()` returns the convolutional layers in the order they were added.
        # The result is a list of output tensors, one for each group.
        x_out = [conv(x_split[i]) for i, conv in enumerate(self.convs)]

        # Concatenate the outputs from all groups along the channel dimension (dim=1)
        # to form a single output tensor.
        x = torch.cat(x_out, 1)

        # Return the concatenated tensor as the output of the mixed convolution.
        return x
