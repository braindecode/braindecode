from typing import Any, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrize import register_parametrization

from .parametrization import MaxNormParametrize, reset_parametrized_weight


class AvgPool2dWithConv(nn.Module):
    """
    Compute average pooling using a convolution, to have the dilation parameter.

    Parameters
    ----------
    kernel_size: (int,int)
        Size of the pooling region.
    stride: (int,int)
        Stride of the pooling operation.
    dilation: int or (int,int)
        Dilation applied to the pooling filter.
    padding: int or (int,int)
        Padding applied before the pooling operation.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import AvgPool2dWithConv
    >>> module = AvgPool2dWithConv(kernel_size=(1, 4), stride=(1, 4))
    >>> inputs = torch.randn(2, 4, 1, 16)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 4, 1, 4])
    """

    def __init__(
        self, kernel_size: int, stride: int, dilation: int = 1, padding: int = 0
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.padding = padding
        # don't name them "weights" to
        # make sure these are not accidentally used by some procedure
        # that initializes parameters or something
        self._pool_weights = None

    def _apply(self, fn, recurse=True):
        if torch.is_tensor(self._pool_weights):
            self._pool_weights = fn(self._pool_weights)
        return super()._apply(fn, recurse)

    def _pool_weights_match_input(self, x, weight_shape):
        return (
            self._pool_weights is not None
            and tuple(self._pool_weights.size()) == tuple(weight_shape)
            and self._pool_weights.device == x.device
            and self._pool_weights.dtype == x.dtype
            and not self._pool_weights.is_inference()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Create weights for the convolution on demand:
        # size or type of x changed...
        in_channels = x.size()[1]
        weight_shape = (
            in_channels,
            1,
            self.kernel_size[0],
            self.kernel_size[1],
        )
        if not self._pool_weights_match_input(x, weight_shape):
            n_pool = int(np.prod(self.kernel_size))
            fill_value = float(np.float32(1.0) / np.float32(n_pool))
            self._pool_weights = torch.full(
                weight_shape, fill_value, device=x.device, dtype=x.dtype
            )

        pooled = F.conv2d(
            x,
            self._pool_weights,
            bias=None,
            stride=self.stride,
            dilation=self.dilation,
            padding=self.padding,
            groups=in_channels,
        )
        return pooled


class Conv2dWithConstraint(nn.Conv2d):
    """2D convolution with max-norm constraint on the weights.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import Conv2dWithConstraint
    >>> module = Conv2dWithConstraint(4, 8, kernel_size=(1, 3), padding=(0, 1), bias=False)
    >>> inputs = torch.randn(2, 4, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 8, 1, 64])
    """

    def __init__(self, *args: Any, max_norm: float = 1, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm
        # initialize the weights
        nn.init.xavier_uniform_(self.weight, gain=1)
        register_parametrization(self, "weight", MaxNormParametrize(self.max_norm))

    def reset_parameters(self) -> None:
        reset_parametrized_weight(self, nn.Conv2d.reset_parameters)
        if parametrize.is_parametrized(self, "weight"):
            # The constructor draws with xavier, not nn.Conv2d's kaiming.
            reset_parametrized_weight(
                self, lambda layer: nn.init.xavier_uniform_(layer.weight, gain=1)
            )


class Conv1dWithConstraint(nn.Conv1d):
    """1D convolution with max-norm constraint on the weights.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import Conv1dWithConstraint
    >>> module = Conv1dWithConstraint(4, 8, kernel_size=3, padding=1, bias=False)
    >>> inputs = torch.randn(2, 4, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 8, 64])
    """

    def __init__(self, *args: Any, max_norm: float = 1, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm
        register_parametrization(self, "weight", MaxNormParametrize(self.max_norm))

    def reset_parameters(self) -> None:
        reset_parametrized_weight(self, nn.Conv1d.reset_parameters)


class CombinedConv(nn.Module):
    """Merged convolutional layer for temporal and spatial convs in Deep4/ShallowFBCSP

    Numerically equivalent to the separate sequential approach, but this should be faster.

    Parameters
    ----------
    in_chans : int
        Number of EEG input channels.
    n_filters_time: int
        Number of temporal filters.
    filter_time_length: int
        Length of the temporal filter.
    n_filters_spat: int
        Number of spatial filters.
    bias_time: bool
        Whether to use bias in the temporal conv
    bias_spat: bool
        Whether to use bias in the spatial conv
    stride: int | tuple[int, int]
        Stride of the merged convolution. This is applied at the spatial
        convolution stage, matching the unmerged temporal-then-spatial form.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import CombinedConv
    >>> module = CombinedConv(in_chans=8, n_filters_time=4, n_filters_spat=4, filter_time_length=5)
    >>> inputs = torch.randn(2, 1, 100, 8)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 4, 96, 1])

    """

    def __init__(
        self,
        in_chans: int,
        n_filters_time: int = 40,
        n_filters_spat: int = 40,
        filter_time_length: int = 25,
        bias_time: bool = True,
        bias_spat: bool = True,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.bias_time = bias_time
        self.bias_spat = bias_spat
        self.conv_time = nn.Conv2d(
            1, n_filters_time, (filter_time_length, 1), bias=bias_time, stride=1
        )
        self.conv_spat = nn.Conv2d(
            n_filters_time,
            n_filters_spat,
            (1, in_chans),
            bias=bias_spat,
            stride=stride,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Merge time and spat weights into (n_filters_spat, in_chans, filter_time_length)
        # via matrix multiplication rather than materializing the 4D broadcast product
        # (n_filters_time, n_filters_spat, filter_time_length, in_chans).
        # time_weight: (n_filters_time, filter_time_length)
        time_weight = self.conv_time.weight.squeeze(1).squeeze(-1)
        # spat_weight: (n_filters_spat, n_filters_time, in_chans)
        spat_weight = self.conv_spat.weight.squeeze(2)
        # combined_weight: (n_filters_spat, in_chans, filter_time_length)
        combined_weight = torch.matmul(spat_weight.transpose(1, 2), time_weight)

        calculated_bias: Optional[torch.Tensor] = None

        # Calculate bias terms
        if self.bias_time:
            time_bias = self.conv_time.bias
            if time_bias is None:
                raise RuntimeError("conv_time.bias is None despite bias_time=True")
            # squeeze only the singleton kernel dimension: a bare squeeze() also
            # drops n_filters_spat / n_filters_time / in_chans when they are 1
            # calculated_bias: (n_filters_spat,)
            calculated_bias = (
                spat_weight.sum(-1).mm(time_bias.unsqueeze(-1)).squeeze(-1)
            )
        if self.bias_spat:
            spat_bias = self.conv_spat.bias
            if spat_bias is None:
                raise RuntimeError("conv_spat.bias is None despite bias_spat=True")
            if calculated_bias is None:
                calculated_bias = spat_bias
            else:
                calculated_bias = calculated_bias + spat_bias

        bias = calculated_bias

        # When the spatial kernel spans the full input width with unit spatial
        # dilation, run as 1D convolution over (batch, in_chans, n_times) rather
        # than 2D convolution over (batch, 1, n_times, in_chans). This avoids
        # large 2D kernel workspaces and preserves contiguous (batch, C, T) views
        # from ShallowFBCSPNet / Deep4Net's preceding Rearrange.
        if (
            x.ndim == 4
            and x.shape[1] == 1
            and x.shape[3] == spat_weight.shape[2]
            and self.conv_time.dilation[1] == 1
        ):
            # x_1d: (batch, in_chans, n_times)
            x_1d = x.squeeze(1).transpose(1, 2)
            # out: (batch, n_filters_spat, n_out_times, 1)
            return F.conv1d(
                x_1d,
                weight=combined_weight,
                bias=bias,
                stride=self.conv_spat.stride[0],
                dilation=self.conv_time.dilation[0],
            ).unsqueeze(-1)

        # Fallback for wider spatial inputs (sliding spatial window), spatial
        # dilation > 1, unbatched 3D inputs, or invalid shapes so F.conv2d
        # output shapes and error classes match the 2D formulation.
        # combined_weight_2d: (n_filters_spat, 1, filter_time_length, in_chans)
        combined_weight_2d = combined_weight.transpose(1, 2).unsqueeze(1)
        return F.conv2d(
            x,
            weight=combined_weight_2d,
            bias=bias,
            stride=self.conv_spat.stride,
            dilation=self.conv_time.dilation,
        )


class CausalConv1d(nn.Conv1d):
    """Causal 1-dimensional convolution

    Code modified from [1]_ and [2]_.

    Parameters
    ----------
    in_channels : int
        Input channels.
    out_channels : int
        Output channels (number of filters).
    kernel_size : int
        Kernel size.
    dilation : int, optional
        Dilation (number of elements to skip within kernel multiplication).
        Default to 1.
    **kwargs :
        Other keyword arguments to pass to torch.nn.Conv1d, except for
        `padding`!! The input is always left-padded with zeros, so
        `padding_mode` can only be ``"zeros"``.

    References
    ----------
    .. [1] https://discuss.pytorch.org/t/causal-convolution/3456/4
    .. [2] https://gist.github.com/paultsw/7a9d6e3ce7b70e9e2c61bc9287addefc

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import CausalConv1d
    >>> module = CausalConv1d(in_channels=4, out_channels=8, kernel_size=5, dilation=2)
    >>> inputs = torch.randn(2, 4, 128)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 8, 128])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        **kwargs: Any,
    ) -> None:
        if "padding" in kwargs:
            raise ValueError(
                "The padding parameter is controlled internally by "
                f"{type(self).__name__} class. You should not try to override this"
                " parameter."
            )
        padding_mode = kwargs.get("padding_mode", "zeros")
        if padding_mode != "zeros":
            # forward pads with zeros; reflect and circular would also read future samples
            raise ValueError(
                f"{type(self).__name__} left-pads its input with zeros, so "
                f"padding_mode must be 'zeros', got {padding_mode!r}."
            )

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=(kernel_size - 1) * dilation,
            **kwargs,
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = F.pad(X, (self.padding[0], 0))
        return F.conv1d(
            X,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=0,
            dilation=self.dilation,
            groups=self.groups,
        )


class DepthwiseConv2d(torch.nn.Conv2d):
    """
    Depthwise convolution layer.

    This class implements a depthwise convolution, where each input channel is
    convolved separately with its own filter (channel multiplier), effectively
    performing a spatial convolution independently over each channel.

    Parameters
    ----------
    in_channels : int
        Number of channels in the input tensor.
    depth_multiplier : int, optional
        Multiplier for the number of output channels. The total number of
        output channels will be `in_channels * depth_multiplier`. Default is 2.
    kernel_size : int or tuple, optional
        Size of the convolutional kernel. Default is 3.
    stride : int or tuple, optional
        Stride of the convolution. Default is 1.
    padding : int or tuple, optional
        Padding added to both sides of the input. Default is 0.
    dilation : int or tuple, optional
        Spacing between kernel elements. Default is 1.
    bias : bool, optional
        If True, adds a learnable bias to the output. Default is True.
    padding_mode : str, optional
        Padding mode to use. Options are 'zeros', 'reflect', 'replicate', or
        'circular'.
        Default is 'zeros'.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import DepthwiseConv2d
    >>> module = DepthwiseConv2d(in_channels=4, depth_multiplier=2, kernel_size=3, padding=1)
    >>> inputs = torch.randn(2, 4, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 8, 1, 64])
    """

    def __init__(
        self,
        in_channels: int,
        depth_multiplier: int = 2,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
    ) -> None:
        out_channels = in_channels * depth_multiplier
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=bias,
            padding_mode=padding_mode,
        )


class ChebyshevGraphConv(nn.Module):
    r"""Apply a Chebyshev spectral convolution to graph signals.

    Projects the concatenated responses of Chebyshev polynomials of orders
    zero through ``cheb_order - 1`` of a graph Laplacian. The bias-free linear
    projection mixes the input features and polynomial orders at each node.
    Both :class:`~braindecode.models.DGCNN` and
    :class:`~braindecode.models.GCNsNet` use this layer.

    Parameters
    ----------
    in_features : int
        Number of input features per node.
    out_features : int
        Number of output features per node.
    cheb_order : int
        Number of Chebyshev terms, including the unfiltered input.
    """

    def __init__(self, in_features: int, out_features: int, cheb_order: int) -> None:
        super().__init__()
        self.cheb_order = cheb_order
        self.projection = nn.Linear(in_features * cheb_order, out_features, bias=False)

    def forward(self, x: torch.Tensor, laplacian: torch.Tensor) -> torch.Tensor:
        r"""Apply Chebyshev graph convolution.

        Computes :math:`[T_0(\mathbf{L})\mathbf{x},\;\ldots,\;
        T_{K-1}(\mathbf{L})\mathbf{x}]` and projects the concatenation
        through a learned weight matrix.

        Parameters
        ----------
        x : Tensor, shape (B, N, F_in)
            Input node features, where *N* is the number of graph nodes
            (EEG channels) and *F_in* the input feature dimension.
        laplacian : Tensor, shape (N, N)
            Graph Laplacian.

        Returns
        -------
        Tensor, shape (B, N, F_out)
            Filtered node features.
        """
        # Every T_k(L) x below has the shape of x: (B, N, F_in)
        cheb_components = [x]  # T_0(L) x = x

        if self.cheb_order > 1:
            cheb_components.append(torch.matmul(laplacian, x))  # T_1(L) x = L x

        # T_k(L) x = 2 L T_{k-1}(L) x - T_{k-2}(L) x, the Chebyshev recurrence
        for _ in range(2, self.cheb_order):
            cheb_components.append(
                2 * torch.matmul(laplacian, cheb_components[-1]) - cheb_components[-2]
            )

        # (B, N, cheb_order * F_in) -> (B, N, F_out)
        return self.projection(torch.cat(cheb_components, dim=-1))
