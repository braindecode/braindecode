from __future__ import annotations

import torch
import torch.nn as nn
from mne.utils import warn
from pydantic import NonNegativeInt, PositiveInt

from braindecode.functional import _real_dft, spectral_input
from braindecode.models.base import (
    EEGModuleMixin,
    deprecated_forward_kwargs,
    deprecated_init_kwargs,
)
from braindecode.models.util import (
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
)


@deprecated_init_kwargs(removed_in="3.0", emb_size="embed_dim")
class ContraWR(EEGModuleMixin, nn.Module):
    r"""Contrast with the World Representation ContraWR from Yang et al (2023) [Yang2021]_.

    :bdg-success:`Convolution`

    .. figure:: ../_static/model/contrawr_arch.png
       :align: center
       :alt: ContraWR architecture
       :width: 1000px

       STFT convolutional encoder network of ContraWR (Figure 2 of the paper),
       reproduced from [Yang2021]_ (CC BY 4.0).

    This model is a convolutional neural network that uses a spectral
    representation with a series of convolutional layers and residual blocks.
    The model is designed to learn a representation of the EEG signal that can
    be used for sleep staging.

    Parameters
    ----------
    steps : int, optional
        Number of steps to take the frequency decomposition `hop_length`
        parameters by default 20.
    embed_dim : int, optional
        Embedding size for the final layer, by default 256.
    res_channels : list[int], optional
        Number of channels for each residual block, by default [32, 64, 128].
    activation : nn.Module, default=nn.ELU
        Activation function class to apply. Should be a PyTorch activation
        module class like ``nn.ReLU`` or ``nn.ELU``. Default is ``nn.ELU``.
    drop_prob : float, default=0.5
        The dropout rate for regularization. Values should be between 0 and 1.
    stride_res : int, default=2
        Stride of the convolution in each residual block.
    kernel_size_res : int, default=3
        Kernel size of the convolution in each residual block.
    padding_res : int, default=1
        Padding of the convolution in each residual block.
    emb_size : int, optional
        Deprecated, removed in 3.0: pass ``embed_dim`` instead.

    .. versionadded:: 0.9

    Notes
    -----
    This implementation is not guaranteed to be correct, has not been checked
    by original authors. The modifications are minimal and the model is expected
    to work as intended. the original code from [Code2023]_.

    References
    ----------
    .. [Yang2021] Yang, C., Xiao, C., Westover, M. B., & Sun, J. (2023).
       Self-supervised electroencephalogram representation learning for automatic
       sleep staging: model development and evaluation study. JMIR AI, 2(1), e46769.
    .. [Code2023] Yang, C., Westover, M.B. and Sun, J., 2023. BIOT
       Biosignal Transformer for Cross-data Learning in the Wild.
       GitHub https://github.com/ycq091044/BIOT (accessed 2024-02-13)
    """

    _time_axis = "free"
    _channel_axis = "fixed"  # fixed: convs.0.conv1.weight

    def __init__(
        self,
        n_chans: int | None = None,
        n_outputs: int | None = None,
        sfreq: float | None = None,
        embed_dim: PositiveInt = 256,
        res_channels: list[PositiveInt] = [32, 64, 128],
        steps: PositiveInt = 20,
        activation: type[nn.Module] = nn.ELU,
        drop_prob: Probability = 0.5,
        stride_res: PositiveInt = 2,
        kernel_size_res: PositiveInt = 3,
        padding_res: NonNegativeInt = 1,
        # Another way to pass the EEG parameters
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        *,
        emb_size: PositiveInt | None = None,
    ) -> None:
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        del n_outputs, n_chans, chs_info, n_times, sfreq, input_window_seconds
        if not isinstance(res_channels, list):
            raise ValueError("res_channels must be a list of integers.")

        if self.input_window_seconds < 1.0:
            warning_msg = (
                "The input window is less than 1 second, which may not be "
                "sufficient for the model to learn meaningful representations."
                "changing the `n_fft` to `n_times`."
            )
            warn(warning_msg, UserWarning)
            self.n_fft = self.n_times
        else:
            self.n_fft = int(self.sfreq)

        self.steps = steps

        res_channels = [self.n_chans] + res_channels + [embed_dim]

        self.torch_stft = _STFTModule(
            n_fft=self.n_fft,
            hop_length=int(self.n_fft // self.steps),
        )

        self.convs = nn.ModuleList(
            [
                _ResBlock(
                    in_channels=res_channels[i],
                    out_channels=res_channels[i + 1],
                    stride=stride_res,
                    use_downsampling=True,
                    pooling=True,
                    drop_prob=drop_prob,
                    kernel_size=kernel_size_res,
                    padding=padding_res,
                    activation=activation,
                )
                for i in range(len(res_channels) - 1)
            ]
        )
        self.adaptative_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten_layer = nn.Flatten()

        self.activation_layer = activation()
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)
        self._min_n_times = self.n_fft // 2 + 1

    @deprecated_forward_kwargs(X="x")
    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x: Tensor
            Input tensor of shape (batch_size, n_channels, n_times).
        Returns
        -------
        Tensor
            Output tensor of shape (batch_size, n_outputs).
        """
        x = self.torch_stft(x)

        for conv in self.convs:
            x = conv.forward(x)

        emb = self.adaptative_pool(x)
        emb = self.flatten_layer(emb)
        emb = self.activation_layer(emb)

        return self.final_layer(emb)


class _ResBlock(nn.Module):
    r"""Convolutional Residual Block 2D.

    This block stacks two convolutional layers with batch normalization,
    max pooling, dropout, and residual connection.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    stride : int (default=1)
        Stride of the convolutional layers.
    use_downsampling : bool (default=True)
        Whether to use a downsampling residual connection.
    pooling : bool (default=True)
        Whether to use max pooling.
    kernel_size : int (default=3)
        Kernel size of the convolutional layers.
    padding : int (default=1)
        Padding of the convolutional layers.
    activation: nn.Module, default=nn.ELU
        Activation function class to apply. Should be a PyTorch activation
        module class like ``nn.ReLU`` or ``nn.ELU``. Default is ``nn.ReLU``.
    drop_prob : float, default=0.5
        The dropout rate for regularization. Values should be between 0 and 1.

    Examples
    --------
    >>> import torch
    >>> model = ResBlock2D(6, 16, 1, True, True)
    >>> input_ = torch.randn((16, 6, 28, 150))  # (batch, channel, height, width)
    >>> output = model(input_)
    >>> output.shape
    torch.Size([16, 16, 14, 75])
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        use_downsampling=True,
        pooling=True,
        kernel_size=3,
        padding=1,
        drop_prob=0.5,
        activation: type[nn.Module] = nn.ReLU,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = activation()
        self.conv2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.maxpool = nn.MaxPool2d(
            kernel_size=kernel_size, stride=stride, padding=padding
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.use_downsampling = use_downsampling
        self.pooling = pooling
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """

        Parameters
        ----------
        x: Tensor
            Input tensor of shape (batch_size, n_channels, n_freqs, n_times).

        Returns
        -------
        Tensor
            Output tensor of shape (batch_size, n_channels, n_freqs, n_times).
        """
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.use_downsampling:
            residual = self.downsample(x)
            out += residual
        if self.pooling:
            out = self.maxpool(out)
        out = self.dropout(out)
        return out


class _STFTModule(nn.Module):
    r"""
    A PyTorch module that computes the Short-Time Fourier Transform (STFT)
    of an EEG batch tensor.

    Expects input of shape (batch_size, n_channels, n_times) and returns
    (batch_size, n_channels, n_freqs, n_times).
    """

    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        center: bool = True,
        onesided: bool = True,
        return_complex: bool = True,
        normalized: bool = True,
    ):
        """
        Parameters
        ----------
        n_fft : int
            Number of FFT points (window size).
        hop_length : int
            Number of samples between successive windows. ContraWR derives it
            as ``n_fft // steps``.
        """
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.center = center
        self.one_sided = onesided
        self.return_complex = return_complex
        self.normalized = normalized

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        if _real_dft.needs_real_dft(x) and self.center and self.one_sided:
            return self._forward_real_dft(x).to(x)
        B, C, T = x.shape
        # flatten batch & channel into one dim
        x_flat = spectral_input(x.reshape(B * C, T))
        window = torch.ones(self.n_fft, device=x_flat.device, dtype=x_flat.dtype)

        # compute stft on 2D tensor
        spec_flat = torch.stft(
            x_flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=window,
            normalized=self.normalized,
            center=self.center,
            onesided=self.one_sided,
            return_complex=self.return_complex,
        )

        F, L = spec_flat.shape[-2], spec_flat.shape[-1]
        spec = spec_flat.view(B, C, F, L)

        return torch.abs(spec).to(x)

    @torch.jit.unused
    @_real_dft.fp32_island
    def _forward_real_dft(self, x):
        # The magnitude above without complex tensors, on the device (Intel
        # Gaudi / HPU), instead of a host STFT and a host-to-device copy of
        # the whole spectrogram: reflect-padded frames (gathered, not a
        # strided unfold) times the one-sided DFT basis. No annotations: with
        # postponed annotations torch.jit.unused cannot resolve them.
        pad = self.n_fft // 2
        x = nn.functional.pad(x, (pad, pad), mode="reflect")
        n_frames = 1 + (x.shape[-1] - self.n_fft) // self.hop_length
        starts = torch.arange(n_frames, device=x.device) * self.hop_length
        index = (starts[:, None] + torch.arange(self.n_fft, device=x.device)).flatten()
        frames = x.index_select(-1, index).unflatten(-1, (n_frames, self.n_fft))
        real, imag = _real_dft.real_rfft(frames)
        magnitude = torch.sqrt(real * real + imag * imag)
        if self.normalized:
            magnitude = magnitude / self.n_fft**0.5
        return magnitude.transpose(-1, -2)
