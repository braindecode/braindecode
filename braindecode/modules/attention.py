"""
Attention modules used in the AttentionBaseNet from Martin Wimpff (2023).

Here, we implement some popular attention modules that can be used in the
AttentionBaseNet class.

"""

# Authors: Martin Wimpff <martin.wimpff@iss.uni-stuttgart.de>
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#
# License: BSD (3-clause)

import math
from collections.abc import Callable
from typing import Optional

import torch
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import Tensor, nn

from braindecode.functional import (
    _get_gaussian_kernel1d,
    apply_rotary,
    rotary_angles,
    rotary_frequencies,
    scaled_dot_product_attention,
)
from braindecode.functional.attention import (  # noqa: F401  (re-exported)
    _sdpa_math_dropout,
)


class SqueezeAndExcitation(nn.Module):
    """Squeeze-and-Excitation Networks from [Hu2018]_.

    Parameters
    ----------
    in_channels : int,
        number of input feature channels.
    reduction_rate : int,
        reduction ratio of the fully-connected layers.
    bias: bool, default=False
        if True, adds a learnable bias will be used in the convolution.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import SqueezeAndExcitation
    >>> module = SqueezeAndExcitation(in_channels=16, reduction_rate=4)
    >>> inputs = torch.randn(2, 16, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 16, 1, 64])

    References
    ----------
    .. [Hu2018] Hu, J., Albanie, S., Sun, G., Wu, E., 2018.
        Squeeze-and-Excitation Networks. CVPR 2018.
    """

    def __init__(
        self, in_channels: int, reduction_rate: int, bias: bool = False
    ) -> None:
        super(SqueezeAndExcitation, self).__init__()
        sq_channels = int(in_channels // reduction_rate)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(
            in_channels=in_channels, out_channels=sq_channels, kernel_size=1, bias=bias
        )
        self.nonlinearity = nn.ReLU()
        self.fc2 = nn.Conv2d(
            in_channels=sq_channels,
            out_channels=in_channels,
            kernel_size=1,
            bias=bias,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the Squeeze-and-Excitation block to the input tensor.

        Parameters
        ----------
        x: Pytorch.Tensor

        Returns
        -------
        scale*x: Pytorch.Tensor
        """
        scale = self.gap(x)
        scale = self.fc1(scale)
        scale = self.nonlinearity(scale)
        scale = self.fc2(scale)
        scale = self.sigmoid(scale)
        return scale * x


class GSoP(nn.Module):
    """
    Global Second-order Pooling Convolutional Networks from [Gao2018]_.

    Parameters
    ----------
    in_channels : int,
        number of input feature channels
    reduction_rate : int,
        reduction ratio of the fully-connected layers
    bias: bool, default=False
        if True, adds a learnable bias will be used in the convolution.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import GSoP
    >>> module = GSoP(in_channels=16, reduction_rate=4)
    >>> inputs = torch.randn(2, 16, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 16, 1, 64])

    References
    ----------
    .. [Gao2018] Gao, Z., Jiangtao, X., Wang, Q., Li, P., 2018.
        Global Second-order Pooling Convolutional Networks. CVPR 2018.
    """

    def __init__(
        self, in_channels: int, reduction_rate: int, bias: bool = True
    ) -> None:
        super(GSoP, self).__init__()
        sq_channels = int(in_channels // reduction_rate)
        self.pw_conv1 = nn.Conv2d(in_channels, sq_channels, 1, bias=bias)
        self.bn = nn.BatchNorm2d(sq_channels)
        self.rw_conv = nn.Conv2d(
            sq_channels,
            sq_channels * 4,
            (sq_channels, 1),
            groups=sq_channels,
            bias=bias,
        )
        self.pw_conv2 = nn.Conv2d(sq_channels * 4, in_channels, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the Global Second-order Pooling Convolutional Networks block.

        Parameters
        ----------
        x: Pytorch.Tensor

        Returns
        -------
        Pytorch.Tensor
        """
        scale = self.pw_conv1(x).squeeze(-2)  # b x c x t
        scale_zero_mean = scale - scale.mean(-1, keepdim=True)
        t = scale_zero_mean.shape[-1]
        cov = torch.bmm(scale_zero_mean, scale_zero_mean.transpose(1, 2)) / (t - 1)
        cov = cov.unsqueeze(-1)  # b x c x c x 1
        cov = self.bn(cov)
        scale = self.rw_conv(cov)  # b x c x 1 x 1
        scale = self.pw_conv2(scale)
        return scale * x


class FCA(nn.Module):
    """
    Frequency Channel Attention Networks from [Qin2021]_.

    Parameters
    ----------
    in_channels : int
        Number of input feature channels
    seq_len : int
        Sequence length along temporal dimension, default=62
    reduction_rate : int, default=4
        Reduction ratio of the fully-connected layers.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import FCA
    >>> module = FCA(in_channels=16, seq_len=64, reduction_rate=4, freq_idx=0)
    >>> inputs = torch.randn(2, 16, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 16, 1, 64])

    References
    ----------
    .. [Qin2021] Qin, Z., Zhang, P., Wu, F., Li, X., 2021.
        FcaNet: Frequency Channel Attention Networks. ICCV 2021.
    """

    def __init__(
        self,
        in_channels: int,
        seq_len: int = 62,
        reduction_rate: int = 4,
        freq_idx: int = 0,
    ) -> None:
        super(FCA, self).__init__()
        mapper_y = [freq_idx]
        if in_channels % len(mapper_y) != 0:
            raise ValueError("in_channels must be divisible by number of DCT filters")

        self.weight = nn.Parameter(
            self.get_dct_filter(seq_len, mapper_y, in_channels), requires_grad=False
        )
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_rate, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction_rate, in_channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the Frequency Channel Attention Networks block to the input.

        Parameters
        ----------
        x: Pytorch.Tensor

        Returns
        -------
        Pytorch.Tensor
        """
        scale = x.squeeze(-2) * self.weight
        scale = torch.sum(scale, dim=-1)
        scale = rearrange(self.fc(scale), "b c -> b c 1 1")
        return x * scale.expand_as(x)

    @staticmethod
    def get_dct_filter(seq_len: int, mapper_y: list, in_channels: int) -> torch.Tensor:
        """
        Util function to get the DCT filter.

        Parameters
        ----------
        seq_len: int
            Size of the sequence
        mapper_y:
            List of frequencies
        in_channels:
            Number of input channels.

        Returns
        -------
        torch.Tensor
        """
        dct_filter = torch.zeros(in_channels, seq_len)

        c_part = in_channels // len(mapper_y)

        for i, v_y in enumerate(mapper_y):
            for t_y in range(seq_len):
                filter = math.cos(math.pi * v_y * (t_y + 0.5) / seq_len) / math.sqrt(
                    seq_len
                )
                filter = filter * math.sqrt(2) if v_y != 0 else filter
                dct_filter[i * c_part : (i + 1) * c_part, t_y] = filter
        return dct_filter


class EncNet(nn.Module):
    """
    Context Encoding for Semantic Segmentation from [Zhang2018]_.

    Parameters
    ----------
    in_channels : int
        number of input feature channels
    n_codewords : int
        number of codewords

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import EncNet
    >>> module = EncNet(in_channels=16, n_codewords=8)
    >>> inputs = torch.randn(2, 16, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 16, 1, 64])

    References
    ----------
    .. [Zhang2018] Zhang, H. et al. 2018.
        Context Encoding for Semantic Segmentation. CVPR 2018.
    """

    def __init__(self, in_channels: int, n_codewords: int) -> None:
        super(EncNet, self).__init__()
        self.n_codewords = n_codewords
        self.codewords = nn.Parameter(torch.empty(n_codewords, in_channels))
        self.smoothing = nn.Parameter(torch.empty(n_codewords))
        self.reset_parameters()
        self.bn = nn.BatchNorm1d(n_codewords)
        self.fc = nn.Linear(in_channels, in_channels)

    def reset_parameters(self) -> None:
        """Draw the codewords and smoothing factors from uniform distributions."""
        std = 1 / (self.codewords.numel() ** (1 / 2))
        nn.init.uniform_(self.codewords.data, -std, std)
        nn.init.uniform_(self.smoothing, -1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply attention from the Context Encoding for Semantic Segmentation.

        Parameters
        ----------
        x: Pytorch.Tensor

        Returns
        -------
        Pytorch.Tensor
        """
        b, c, _, seq = x.shape
        # b x c x 1 x t -> b x t x k x c
        x_ = rearrange(x, pattern="b c 1 seq -> b seq 1 c")
        x_ = x_.expand(b, seq, self.n_codewords, c)
        cw_ = self.codewords.unsqueeze(0).unsqueeze(0)  # 1 x 1 x k x c
        a = self.smoothing.unsqueeze(0).unsqueeze(0) * (x_ - cw_).pow(2).sum(3)
        a = torch.softmax(a, dim=2)  # b x t x k

        # aggregate
        e = (a.unsqueeze(3) * (x_ - cw_)).sum(1)  # b x k x c
        e_norm = torch.relu(self.bn(e)).mean(1)  # b x c

        scale = torch.sigmoid(self.fc(e_norm))
        return x * scale.unsqueeze(2).unsqueeze(3)


class ECA(nn.Module):
    """
    Efficient Channel Attention [Wang2021]_.

    Parameters
    ----------
    in_channels : int
        number of input feature channels
    kernel_size : int
        kernel size of convolutional layer, determines degree of channel
        interaction, must be odd.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import ECA
    >>> module = ECA(in_channels=16, kernel_size=3)
    >>> inputs = torch.randn(2, 16, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 16, 1, 64])

    References
    ----------
    .. [Wang2021] Wang, Q. et al., 2021. ECA-Net: Efficient Channel Attention
        for Deep Convolutional Neural Networks. CVPR 2021.
    """

    def __init__(self, in_channels: int, kernel_size: int) -> None:
        super(ECA, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        if kernel_size % 2 != 1:
            raise ValueError("kernel size must be odd for same padding")
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the Efficient Channel Attention block to the input tensor.

        Parameters
        ----------
        x: Pytorch.Tensor

        Returns
        -------
        Pytorch.Tensor
        """
        scale = self.gap(x)
        scale = rearrange(scale, "b c 1 1 -> b 1 c")
        scale = self.conv(scale)
        scale = torch.sigmoid(rearrange(scale, "b 1 c -> b c 1 1"))
        return x * scale


class GatherExcite(nn.Module):
    """
    Gather-Excite Networks from [Hu2018b]_.

    Parameters
    ----------
    in_channels : int
        number of input feature channels
    seq_len : int, default=62
        sequence length along temporal dimension
    extra_params : bool, default=False
        whether to use a convolutional layer as a gather module
    use_mlp : bool, default=False
        whether to use an excite block with fully-connected layers
    reduction_rate : int, default=4
        reduction ratio of the excite block (if used)

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import GatherExcite
    >>> module = GatherExcite(in_channels=16, seq_len=64, extra_params=False, use_mlp=True)
    >>> inputs = torch.randn(2, 16, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 16, 1, 64])

    References
    ----------
    .. [Hu2018b] Hu, J., Albanie, S., Sun, G., Vedaldi, A., 2018.
        Gather-Excite: Exploiting Feature Context in Convolutional Neural Networks.
        NeurIPS 2018.
    """

    def __init__(
        self,
        in_channels: int,
        seq_len: int = 62,
        extra_params: bool = False,
        use_mlp: bool = False,
        reduction_rate: int = 4,
    ) -> None:
        super(GatherExcite, self).__init__()
        if extra_params:
            self.gather = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    in_channels,
                    (1, seq_len),
                    groups=in_channels,
                    bias=False,
                ),
                nn.BatchNorm2d(in_channels),
            )
        else:
            self.gather = nn.AdaptiveAvgPool2d(1)

        if use_mlp:
            self.mlp = nn.Sequential(
                nn.Conv2d(
                    in_channels, int(in_channels // reduction_rate), 1, bias=False
                ),
                nn.ReLU(),
                nn.Conv2d(
                    int(in_channels // reduction_rate), in_channels, 1, bias=False
                ),
            )
        else:
            self.mlp = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the Gather-Excite Networks block to the input tensor.

        Parameters
        ----------
        x: Pytorch.Tensor

        Returns
        -------
        Pytorch.Tensor
        """
        scale = self.gather(x)
        scale = torch.sigmoid(self.mlp(scale))
        return scale * x


class GCT(nn.Module):
    """
    Gated Channel Transformation from [Yang2020]_.

    Parameters
    ----------
    in_channels : int
        number of input feature channels

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import GCT
    >>> module = GCT(in_channels=16)
    >>> inputs = torch.randn(2, 16, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 16, 1, 64])

    References
    ----------
    .. [Yang2020] Yang, Z. Linchao, Z., Wu, Y., Yang, Y., 2020.
        Gated Channel Transformation for Visual Recognition. CVPR 2020.
    """

    def __init__(self, in_channels: int) -> None:
        super(GCT, self).__init__()
        self.alpha = nn.Parameter(torch.ones(1, in_channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, in_channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, in_channels, 1, 1))

    def reset_parameters(self) -> None:
        """Set a unit scale ``alpha`` and zero ``beta`` and ``gamma``."""
        nn.init.ones_(self.alpha)
        nn.init.zeros_(self.beta)
        nn.init.zeros_(self.gamma)

    def forward(self, x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """
        Apply the Gated Channel Transformation block to the input tensor.

        Parameters
        ----------
        x: Pytorch.Tensor
        eps: float, default=1e-5

        Returns
        -------
        Pytorch.Tensor
            the original tensor x multiplied by the gate.
        """
        embedding = (x.pow(2).sum((2, 3), keepdim=True) + eps).pow(0.5) * self.alpha
        norm = self.gamma / (embedding.pow(2).mean(dim=1, keepdim=True) + eps).pow(0.5)
        gate = 1.0 + torch.tanh(embedding * norm + self.beta)
        return x * gate


class SRM(nn.Module):
    """
    Attention module from [Lee2019]_.

    Parameters
    ----------
    in_channels : int
        number of input feature channels
    use_mlp : bool, default=False
        whether to use fully-connected layers instead of a convolutional layer,
    reduction_rate : int, default=4
        reduction ratio of the fully-connected layers (if used),

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import SRM
    >>> module = SRM(in_channels=16, use_mlp=False)
    >>> inputs = torch.randn(2, 16, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 16, 1, 64])

    References
    ----------
    .. [Lee2019] Lee, H., Kim, H., Nam, H., 2019. SRM: A Style-based
        Recalibration Module for Convolutional Neural Networks. ICCV 2019.
    """

    def __init__(
        self,
        in_channels: int,
        use_mlp: bool = False,
        reduction_rate: int = 4,
        bias: bool = False,
    ) -> None:
        super(SRM, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        if use_mlp:
            self.style_integration = nn.Sequential(
                Rearrange("b c n_metrics -> b (c n_metrics)"),
                nn.Linear(
                    in_channels * 2, in_channels * 2 // reduction_rate, bias=bias
                ),
                nn.ReLU(),
                nn.Linear(in_channels * 2 // reduction_rate, in_channels, bias=bias),
                Rearrange("b c -> b c 1"),
            )
        else:
            self.style_integration = nn.Conv1d(
                in_channels, in_channels, 2, groups=in_channels, bias=bias
            )
        self.bn = nn.BatchNorm1d(in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the Style-based Recalibration Module to the input tensor.

        Parameters
        ----------
        x: Pytorch.Tensor

        Returns
        -------
        Pytorch.Tensor
        """
        mu = self.gap(x).squeeze(-1)  # b x c x 1
        std = x.std(dim=(-2, -1), keepdim=True).squeeze(-1)  # b x c x 1
        t = torch.cat([mu, std], dim=2)  # b x c x 2
        z = self.style_integration(t)  # b x c x 1
        z = self.bn(z)
        scale = nn.functional.sigmoid(z).unsqueeze(-1)
        return scale * x


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module from [Woo2018]_.

    Parameters
    ----------
    in_channels : int
        number of input feature channels
    reduction_rate : int
        reduction ratio of the fully-connected layers
    kernel_size : int
        kernel size of the convolutional layer

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import CBAM
    >>> module = CBAM(in_channels=16, reduction_rate=4, kernel_size=3)
    >>> inputs = torch.randn(2, 16, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 16, 1, 64])

    References
    ----------
    .. [Woo2018] Woo, S., Park, J., Lee, J., Kweon, I., 2018.
        CBAM: Convolutional Block Attention Module. ECCV 2018.
    """

    def __init__(self, in_channels: int, reduction_rate: int, kernel_size: int) -> None:
        super(CBAM, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_rate, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction_rate, in_channels, 1, bias=False),
        )
        if kernel_size % 2 != 1:
            raise ValueError("kernel size must be odd for same padding")
        self.conv = nn.Conv2d(2, 1, (1, kernel_size), padding=(0, kernel_size // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the Convolutional Block Attention Module to the input tensor.

        Parameters
        ----------
        x: Pytorch.Tensor

        Returns
        -------
        Pytorch.Tensor
        """
        channel_attention = torch.sigmoid(
            self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x))
        )
        x = x * channel_attention
        spat_input = torch.cat(
            [torch.mean(x, dim=1, keepdim=True), torch.max(x, dim=1, keepdim=True)[0]],
            dim=1,
        )
        spatial_attention = torch.sigmoid(self.conv(spat_input))
        return x * spatial_attention


def _min_max_scale(x: torch.Tensor) -> torch.Tensor:
    """Scale each sample of ``x`` to [0, 1]; one without spread becomes 0."""
    low = torch.amin(x, dim=(1, 2, 3), keepdim=True)
    span = torch.amax(x, dim=(1, 2, 3), keepdim=True) - low
    # a span that rounding hides next to 1 is no spread (scriptable, unlike finfo)
    return (x - low) / span.masked_fill(1 + span == 1, 1.0)


class CAT(nn.Module):
    """
    Attention Mechanism from [Wu2023]_.

    Parameters
    ----------
    in_channels : int
        number of input feature channels
    reduction_rate : int
        reduction ratio of the fully-connected layers
    kernel_size : int
        kernel size of the convolutional layer
    bias : bool, default=False
        if True, adds a learnable bias will be used in the convolution,

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import CAT
    >>> module = CAT(in_channels=16, reduction_rate=4, kernel_size=3)
    >>> inputs = torch.randn(2, 16, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 16, 1, 64])

    References
    ----------
    .. [Wu2023] Wu, Z. et al., 2023
        CAT: Learning to Collaborate Channel and Spatial Attention from
        Multi-Information Fusion. IET Computer Vision 2023.
    """

    def __init__(
        self,
        in_channels: int,
        reduction_rate: int,
        kernel_size: int,
        bias: bool = False,
    ) -> None:
        super(CAT, self).__init__()
        self.gauss_filter = nn.Conv2d(1, 1, (1, 5), padding=(0, 2), bias=False)
        self.gauss_filter.weight = nn.Parameter(
            _get_gaussian_kernel1d(5, 1.0)[None, None, None, :], requires_grad=False
        )
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_rate, 1, bias=bias),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction_rate, in_channels, 1, bias=bias),
        )
        self.conv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=(1, kernel_size),
            padding=(0, kernel_size // 2),
            bias=bias,
        )

        self.c_alpha = nn.Parameter(torch.zeros(1))
        self.c_beta = nn.Parameter(torch.zeros(1))
        self.c_gamma = nn.Parameter(torch.zeros(1))
        self.s_alpha = nn.Parameter(torch.zeros(1))
        self.s_beta = nn.Parameter(torch.zeros(1))
        self.s_gamma = nn.Parameter(torch.zeros(1))
        self.c_w = nn.Parameter(torch.zeros(1))
        self.s_w = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Set the mixing weights to zero and restore the fixed Gaussian kernel."""
        self.gauss_filter.weight.copy_(_get_gaussian_kernel1d(5, 1.0))
        for weight in (self.c_alpha, self.c_beta, self.c_gamma, self.c_w):
            nn.init.zeros_(weight)
        for weight in (self.s_alpha, self.s_beta, self.s_gamma, self.s_w):
            nn.init.zeros_(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the CAT block to the input tensor.

        Parameters
        ----------
        x: Pytorch.Tensor

        Returns
        -------
        Pytorch.Tensor
        """
        b, c, h, w = x.shape
        x_blurred = self.gauss_filter(x.transpose(1, 2)).transpose(1, 2)

        c_gap = self.mlp(x.mean(dim=(-2, -1), keepdim=True))
        c_gmp = self.mlp(torch.amax(x_blurred, dim=(-2, -1), keepdim=True))
        # entropy over time, one value per channel: (b, c, 1, 1)
        log_pi = torch.log_softmax(x, dim=-1)
        c_gep = -(log_pi.exp() * log_pi).sum(dim=(-2, -1), keepdim=True)
        c_gep = self.mlp(_min_max_scale(c_gep))
        channel_score = torch.sigmoid(
            c_gap * self.c_alpha + c_gmp * self.c_beta + c_gep * self.c_gamma
        )
        channel_score = channel_score.expand(b, c, h, w)

        s_gap = x.mean(dim=1, keepdim=True)
        # maximum over channels, one value per position: (b, 1, h, w)
        s_gmp = torch.amax(x_blurred, dim=1, keepdim=True)
        # entropy over channels, one value per position: (b, 1, h, w)
        log_pi = torch.log_softmax(x, dim=1)
        s_gep = _min_max_scale(-(log_pi.exp() * log_pi).sum(dim=1, keepdim=True))
        spatial_score = (
            -s_gap * self.s_alpha + s_gmp * self.s_beta + s_gep * self.s_gamma
        )
        # the convolution takes in_channels maps: repeat the one map, (b, c, h, w)
        spatial_score = torch.sigmoid(self.conv(spatial_score.expand(b, c, h, w)))

        c_w = torch.exp(self.c_w) / (torch.exp(self.c_w) + torch.exp(self.s_w))
        s_w = torch.exp(self.s_w) / (torch.exp(self.c_w) + torch.exp(self.s_w))

        scale = channel_score * c_w + spatial_score * s_w
        return scale * x


class CATLite(nn.Module):
    """
    Modification of CAT without the convolutional layer from [Wu2023]_.

    Parameters
    ----------
    in_channels : int
        number of input feature channels
    reduction_rate : int
        reduction ratio of the fully-connected layers
    bias : bool, default=True
        if True, adds a learnable bias will be used in the convolution,

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import CATLite
    >>> module = CATLite(in_channels=16, reduction_rate=4)
    >>> inputs = torch.randn(2, 16, 1, 64)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 16, 1, 64])

    References
    ----------
    .. [Wu2023] Wu, Z. et al., 2023 CAT: Learning to Collaborate Channel and
        Spatial Attention from Multi-Information Fusion. IET Computer Vision 2023.
    """

    def __init__(
        self, in_channels: int, reduction_rate: int, bias: bool = True
    ) -> None:
        super(CATLite, self).__init__()
        self.gauss_filter = nn.Conv2d(1, 1, (1, 5), padding=(0, 2), bias=False)
        self.gauss_filter.weight = nn.Parameter(
            _get_gaussian_kernel1d(5, 1.0)[None, None, None, :], requires_grad=False
        )
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, int(in_channels // reduction_rate), 1, bias=bias),
            nn.ReLU(),
            nn.Conv2d(int(in_channels // reduction_rate), in_channels, 1, bias=bias),
        )

        self.c_alpha = nn.Parameter(torch.zeros(1))
        self.c_beta = nn.Parameter(torch.zeros(1))
        self.c_gamma = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Set the mixing weights to zero and restore the fixed Gaussian kernel."""
        self.gauss_filter.weight.copy_(_get_gaussian_kernel1d(5, 1.0))
        for weight in (self.c_alpha, self.c_beta, self.c_gamma):
            nn.init.zeros_(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the CATLite block to the input tensor.

        Parameters
        ----------
        x: Pytorch.Tensor

        Returns
        -------
        Pytorch.Tensor
        """
        b, c, h, w = x.shape
        x_blurred = self.gauss_filter(x.transpose(1, 2)).transpose(1, 2)

        c_gap = self.mlp(x.mean(dim=(-2, -1), keepdim=True))
        c_gmp = self.mlp(torch.amax(x_blurred, dim=(-2, -1), keepdim=True))
        # entropy over time, one value per channel: (b, c, 1, 1)
        log_pi = torch.log_softmax(x, dim=-1)
        c_gep = -(log_pi.exp() * log_pi).sum(dim=(-2, -1), keepdim=True)
        c_gep = self.mlp(_min_max_scale(c_gep))
        channel_score = torch.sigmoid(
            c_gap * self.c_alpha + c_gmp * self.c_beta + c_gep * self.c_gamma
        )
        channel_score = channel_score.expand(b, c, h, w)

        return channel_score * x


class TimmAttention(nn.Module):
    """Multi-head self-attention with timm's parameter names (``qkv``, ``proj``),
    as in ViT/MAE/BEiT checkpoints. EEGPT and EEGDINO use it, so their released
    weights load with the same keys.

    Parameters
    ----------
    dim : int
        Token width.
    num_heads : int, default=8
        Number of heads; ``head_dim = dim // num_heads``.
    qkv_bias : bool, default=False
        Bias of the fused ``qkv`` projection.
    qv_bias : bool, default=False
        BEiT's separate ``q_bias`` and ``v_bias`` parameters (the key has none)
        added after a bias-free ``qkv``.
    qk_norm : callable or None, default=None
        Optional per-head normalization layer factory ``qk_norm(head_dim, eps=1e-6)``
        applied to queries and keys (as in LaBraM and NeuroRVQ).
    attn_drop : float, default=0.0
        Dropout on the attention weights.
    proj_drop : float, default=0.0
        Dropout after the output projection.
    exact : bool, default=False
        timm's op order, ``softmax((q * scale) @ k^T) @ v``, bit-identical to
        the reference implementations (see
        :func:`braindecode.functional.scaled_dot_product_attention`); otherwise
        torch's kernels.
    rotary_runs : int, optional
        Rotate the queries and keys with RoPE (``head_dim`` must be even). The
        tokens form ``rotary_runs`` consecutive runs of equal length and the
        positions ``0 .. L - 1`` restart in each run; ``1`` is RoPE over the
        whole sequence. TinyMyo uses one run per channel. ``None`` adds no
        rotation.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import TimmAttention
    >>> attn = TimmAttention(dim=16, num_heads=4)
    >>> attn(torch.randn(2, 5, 16)).shape
    torch.Size([2, 5, 16])
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qv_bias: bool = False,
        qk_norm: Optional[Callable[..., nn.Module]] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        exact: bool = False,
        rotary_runs: Optional[int] = None,
        rotary_run_len: Optional[int] = None,
    ) -> None:
        super().__init__()
        if not 1 <= num_heads <= dim:
            raise ValueError(
                f"num_heads ({num_heads}) must be in [1, dim={dim}] so head_dim >= 1."
            )
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if rotary_runs is not None and rotary_runs < 1:
            raise ValueError(f"rotary_runs must be positive, got {rotary_runs}.")
        if rotary_run_len is not None and rotary_run_len < 1:
            raise ValueError(f"rotary_run_len must be positive, got {rotary_run_len}.")
        if rotary_runs is not None and self.head_dim % 2:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be even: RoPE rotates in pairs."
            )
        self.rotary_runs = rotary_runs
        # cos and sin of the build length, so forward does not rebuild them
        cos = sin = torch.empty(0, self.head_dim)
        if rotary_runs is not None and rotary_run_len is not None:
            positions = torch.arange(rotary_run_len, dtype=torch.float32)
            angles = rotary_angles(
                positions.repeat(rotary_runs), rotary_frequencies(self.head_dim)
            )
            cos, sin = angles.cos(), angles.sin()
        self.register_buffer("_rotary_cos", cos, persistent=False)
        self.register_buffer("_rotary_sin", sin, persistent=False)
        all_head_dim = self.head_dim * num_heads
        self.scale = self.head_dim**-0.5
        self.exact = exact
        self.qkv = nn.Linear(dim, all_head_dim * 3, bias=qkv_bias)
        self.q_bias: Optional[nn.Parameter]
        self.v_bias: Optional[nn.Parameter]
        if qv_bias:
            self.q_bias = nn.Parameter(torch.zeros(all_head_dim))
            self.v_bias = nn.Parameter(torch.zeros(all_head_dim))
        else:
            self.q_bias = None
            self.v_bias = None
        if qk_norm is not None:
            self.q_norm: Optional[nn.Module] = qk_norm(self.head_dim, eps=1e-6)
            self.k_norm: Optional[nn.Module] = qk_norm(self.head_dim, eps=1e-6)
        else:
            self.q_norm = None
            self.k_norm = None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(all_head_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def reset_parameters(self) -> None:
        """Set the query and value biases to zero."""
        for bias in (self.q_bias, self.v_bias):
            if bias is not None:
                nn.init.zeros_(bias)

    def _heads(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        qkv = self.qkv(x)
        if self.q_bias is not None and self.v_bias is not None:
            bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
            qkv = qkv + bias.to(qkv.dtype)  # keep autocast dtype
        qkv = qkv.reshape(qkv.shape[0], qkv.shape[1], 3, self.num_heads, -1)
        # unbind, not qkv[0..2]: the backward of three selects writes three
        # zero-filled copies of the whole qkv tensor and sums them.
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if getattr(self, "q_norm", None) is not None:
            q = self.q_norm(q).type_as(v)
        if getattr(self, "k_norm", None) is not None:
            k = self.k_norm(k).type_as(v)
        # Full models saved before RoPE have no rotary_runs attribute.
        rotary_runs = getattr(self, "rotary_runs", None)
        if rotary_runs is not None:
            q, k = self._rotate(q, k, rotary_runs)
        return q, k, v

    def _rotate(self, q: Tensor, k: Tensor, rotary_runs: int) -> tuple[Tensor, Tensor]:
        n_tokens = q.shape[-2]
        if n_tokens % rotary_runs:
            raise ValueError(
                f"Token count ({n_tokens}) must be divisible by rotary_runs ({rotary_runs})."
            )
        # Rotate in float32 at least, as the reference implementations do
        dtype = torch.promote_types(q.dtype, torch.float32)
        if self._rotary_cos.dtype == dtype == torch.float32 and (
            n_tokens == self._rotary_cos.shape[0]
        ):
            cos, sin = self._rotary_cos, self._rotary_sin
        else:
            positions = torch.arange(
                n_tokens // rotary_runs, device=q.device, dtype=dtype
            ).repeat(rotary_runs)
            angles = rotary_angles(
                positions,
                rotary_frequencies(self.head_dim, device=q.device, dtype=dtype),
            )
            cos, sin = angles.cos(), angles.sin()
        return (
            apply_rotary(q.to(dtype), cos, sin).to(q.dtype),
            apply_rotary(k.to(dtype), cos, sin).to(k.dtype),
        )

    def forward(self, x: Tensor, need_weights: bool = False) -> Tensor:
        """``(batch, seq, dim) -> (batch, seq, dim)``; with ``need_weights`` the
        attention weights ``(batch, heads, seq, seq)`` instead."""
        q, k, v = self._heads(x)
        if need_weights:
            return torch.softmax(
                q @ k.transpose(-2, -1) / math.sqrt(q.size(-1)), dim=-1
            )
        dropout_p = self.attn_drop.p if self.training else 0.0
        if self.exact:
            y = scaled_dot_product_attention(
                q * self.scale, k, v, dropout_p=dropout_p, scale=1.0, exact=True
            )
        else:
            y = scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        return self.proj_drop(self.proj(y.transpose(1, 2).flatten(2)))


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention block.

    Uses ``F.scaled_dot_product_attention`` for optimized attention
    kernels (flash-attention on CUDA, memory-efficient on other devices).

    Parameters
    ----------
    emb_size : int
        The embedding dimension.
    num_heads : int
        Number of attention heads. Must evenly divide ``emb_size`` when
        ``head_dim`` is ``None``.
    dropout : float, optional
        Dropout probability applied to attention weights. Default: 0.0.
    scale : float, optional
        Multiplier applied to attention scores before softmax. When ``None``,
        PyTorch's default ``head_dim ** -0.5`` is used.
    head_dim : int, optional
        Width of each head. When ``None``, ``emb_size // num_heads``; otherwise
        the query/key/value projections are ``num_heads * head_dim`` wide.
    qk_norm : bool, optional
        Apply a :class:`~torch.nn.LayerNorm` over ``head_dim`` to the queries
        and keys of each head (as in LaBraM and Du-IN). Default ``False``.
    qkv_bias : bool, optional
        Give the query, key and value projections a bias (fNIRS-T has none).
        Default ``True``.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import MultiHeadAttention
    >>> module = MultiHeadAttention(emb_size=32, num_heads=4, dropout=0.1)
    >>> inputs = torch.randn(2, 10, 32)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 10, 32])
    """

    def __init__(
        self,
        emb_size: int,
        num_heads: int,
        dropout: float = 0.0,
        scale: float | None = None,
        head_dim: int | None = None,
        qk_norm: bool = False,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        if num_heads < 1 or (head_dim is not None and head_dim < 1):
            raise ValueError(
                f"num_heads ({num_heads}) and head_dim ({head_dim}) must be positive."
            )
        if head_dim is None:
            if emb_size % num_heads != 0:
                raise ValueError(
                    f"emb_size ({emb_size}) must be divisible by num_heads ({num_heads})."
                )
            head_dim = emb_size // num_heads
        inner_dim = num_heads * head_dim
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.keys = nn.Linear(emb_size, inner_dim, bias=qkv_bias)
        self.queries = nn.Linear(emb_size, inner_dim, bias=qkv_bias)
        self.values = nn.Linear(emb_size, inner_dim, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(head_dim) if qk_norm else None
        self.k_norm = nn.LayerNorm(head_dim) if qk_norm else None
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(inner_dim, emb_size)

        self.rearrange_stack = Rearrange(
            "batch seq (heads head_dim) -> batch heads seq head_dim",
            heads=num_heads,
        )
        self.rearrange_unstack = Rearrange(
            "batch heads seq head_dim -> batch seq (heads head_dim)",
        )

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor
            Input tensor of shape ``(batch, seq, emb_size)``.
        mask : Tensor, optional
            Attention mask following the convention of
            :func:`torch.nn.functional.scaled_dot_product_attention`: for
            boolean masks ``True`` means the position **takes part** in
            attention and ``False`` that it is ignored (the opposite of the
            ``key_padding_mask`` of :class:`torch.nn.MultiheadAttention`);
            for float masks the values are **added** to the attention scores
            before softmax.
        """
        queries = self.rearrange_stack(self.queries(x))
        keys = self.rearrange_stack(self.keys(x))
        values = self.rearrange_stack(self.values(x))
        if self.q_norm is not None:
            queries = self.q_norm(queries)
        if self.k_norm is not None:
            keys = self.k_norm(keys)

        dp = self.att_drop.p if self.training else 0.0
        if self.scale is not None:
            queries = queries * (self.scale * self.head_dim**0.5)
        out = scaled_dot_product_attention(
            queries, keys, values, attn_mask=mask, dropout_p=dp
        )

        out = self.rearrange_unstack(out)
        return self.projection(out)


class CrissCrossTransformerEncoderLayer(nn.Module):
    """
    **Criss-Cross Transformer Encoder Layer** implementing the criss-cross attention mechanism
    proposed in Wang et al. (2025) [cbramod]_.

    This layer models spatial and temporal dependencies in EEG signals through parallel
    **Spatial Attention** (S-Attention) and **Temporal Attention** (T-Attention). Unlike
    standard Transformer layers that model all spatial-temporal dependencies together,
    this layer separates these heterogeneous dependencies:

    - **S-Attention**: Captures dependencies between EEG channels within a fixed time interval.
      For each temporal stripe across all channels, it applies self-attention independently,
      learning channel interactions while keeping time steps separate.

    - **T-Attention**: Captures dependencies between temporal patches within a fixed channel.
      For each channel across all time intervals, it applies self-attention independently,
      learning temporal dynamics while keeping channels separate.

    The attention heads are split equally between S-Attention and T-Attention, and their
    outputs are concatenated. This criss-cross design effectively captures EEG's unique
    structural characteristics—EEG signals exhibit heterogeneous spatial and temporal
    dependencies that differ from images (which have only spatial dependencies).

    Input shape: ``(batch, channels, n_patches, patch_size)``
    Output shape: ``(batch, channels, n_patches, patch_size)``

    .. figure:: https://braindecode.org/dev/_static/model/criss-cross-attention.png
       :align: center
       :alt: Criss-Cross Attention Mechanism

    References
    ----------
    .. [cbramod] Wang, J., Zhao, S., Luo, Z., Zhou, Y., Jiang, H., Li, S., Li, T., & Pan, G. (2025).
       CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding.
       In The Thirteenth International Conference on Learning Representations (ICLR 2025).
       https://arxiv.org/abs/2412.07236
    """

    __constants__ = ["norm_first"]

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: type[nn.Module] = nn.GELU,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        norm_first: bool = False,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.self_attn_s = nn.MultiheadAttention(
            d_model // 2,
            nhead // 2,
            dropout=dropout,
            bias=bias,
            # _sa_block always builds (batch, sequence, features) inputs
            batch_first=True,
        )
        self.self_attn_t = nn.MultiheadAttention(
            d_model // 2,
            nhead // 2,
            dropout=dropout,
            bias=bias,
            # _sa_block always builds (batch, sequence, features) inputs
            batch_first=True,
        )

        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias)

        # kept for the signature of nn.TransformerEncoderLayer: the input is
        # always (batch, channels, n_patches, patch_size)
        self.batch_first = batch_first
        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = activation()

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        is_causal: bool = False,
    ) -> Tensor:
        x = src
        if self.norm_first:
            x = x + self._sa_block(
                self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal
            )
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(
                x
                + self._sa_block(x, src_mask, src_key_padding_mask, is_causal=is_causal)
            )
            x = self.norm2(x + self._ff_block(x))
        return x

    # self-attention block
    def _sa_block(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor],
        key_padding_mask: Optional[Tensor],
        is_causal: bool = False,
    ) -> Tensor:
        bz, ch_num, patch_num, patch_size = x.shape
        # key_padding_mask is (batch, channels), True for padded channels: the
        # spatial attention of every patch skips them.
        s_key_padding_mask: Optional[Tensor] = None
        if key_padding_mask is not None:
            s_key_padding_mask = key_padding_mask.repeat_interleave(patch_num, dim=0)
        xs = x[:, :, :, : patch_size // 2]
        xt = x[:, :, :, patch_size // 2 :]
        xs = xs.permute(0, 2, 1, 3).reshape(bz * patch_num, ch_num, -1)
        xt = xt.reshape(bz * ch_num, patch_num, -1)
        xs = self.self_attn_s(
            xs,
            xs,
            xs,
            attn_mask=attn_mask,
            key_padding_mask=s_key_padding_mask,
            need_weights=False,
        )[0]
        xs = xs.reshape(bz, patch_num, ch_num, -1).permute(0, 2, 1, 3)
        xt = self.self_attn_t(
            xt,
            xt,
            xt,
            attn_mask=attn_mask,
            need_weights=False,
        )[0]
        xt = xt.reshape(bz, ch_num, patch_num, -1)
        x = torch.concat((xs, xt), dim=3)
        return self.dropout1(x)

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)
