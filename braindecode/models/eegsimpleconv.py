"""
EEG-SimpleConv is a 1D Convolutional Neural Network from Yassine El Ouahidi et al. (2023).

Originally designed for Motor Imagery decoding, from EEG signals.
The model offers competitive performances, with a low latency and is mainly composed of
1D convolutional layers.

"""

# Authors: Yassine El Ouahidi <eloua.yas@gmail.com>
#
# License: BSD-3

import torch
from pydantic import NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn
from torchaudio.transforms import Resample

from braindecode.models.base import EEGModuleMixin, deprecated_init_flags


@deprecated_init_flags(
    return_feature="features",
)
class EEGSimpleConv(EEGModuleMixin, torch.nn.Module):
    r"""EEGSimpleConv from Ouahidi, YE et al (2023) [Yassine2023]_.

    :bdg-success:`Convolution`

    .. figure:: https://raw.githubusercontent.com/elouayas/EEGSimpleConv/refs/heads/main/architecture.png
        :align: center
        :alt: EEGSimpleConv Architecture

    EEGSimpleConv is a 1D Convolutional Neural Network originally designed
    for decoding motor imagery from EEG signals. The model aims to have a
    very simple and straightforward architecture that allows a low latency,
    while still achieving very competitive performance.

    EEG-SimpleConv starts with a 1D convolutional layer, where each EEG channel
    enters a separate 1D convolutional channel. This is followed by a series of
    blocks of two 1D convolutional layers. Between the two convolutional layers
    of each block is a max pooling layer, which downsamples the data by a factor
    of 2. Each convolution is followed by a batch normalisation layer and a ReLU
    activation function. Finally, a global average pooling (in the time domain)
    is performed to obtain a single value per feature map, which is then fed
    into a linear layer to obtain the final classification prediction output.

    The paper and original code with more details about the methodological
    choices are available at the [Yassine2023]_ and [Yassine2023Code]_.

    The input shape should be three-dimensional matrix representing the EEG
    signals.

    ``(batch_size, n_channels, n_timesteps)``.

    Notes
    -----
    The authors recommend using the default parameters for MI decoding.
    Please refer to the original paper and code for more details.

    Recommended range for the choice of the hyperparameters, regarding the
    evaluation paradigm.

    |    Parameter    | Within-Subject | Cross-Subject |
    | feature_maps    | [64-144]       |   [64-144]    |
    | n_convs         |    1           |   [2-4]       |
    | resampling_freq | [70-100]       |   [50-80]     |
    | kernel_size     | [12-17]        |   [5-8]       |


    An intensive ablation study is included in the paper to understand the
    of each parameter on the model performance.

    .. versionadded:: 0.9

    Parameters
    ----------
    feature_maps : int
        Number of Feature Maps at the first Convolution, width of the model.
    n_convs : int
        Number of blocks of convolutions (2 convolutions per block), depth of the model.
    resampling_freq : int
        Resampling Frequency.
    kernel_size : int
        Size of the convolutions kernels.
    return_feature : bool, default=False
        Deprecated, removed in 2.3: call ``model(x, return_features=True)`` instead.
        If True, return the features before the final linear layer.
    activation : nn.Module, default=nn.ReLU
        Activation function class to apply. Should be a PyTorch activation
        module class like ``nn.ReLU`` or ``nn.ELU``. Default is ``nn.ReLU``.

    References
    ----------
    .. [Yassine2023] Yassine El Ouahidi, V. Gripon, B. Pasdeloup, G. Bouallegue
        N. Farrugia, G. Lioi, 2023. A Strong and Simple Deep Learning Baseline for
        BCI Motor Imagery Decoding. Arxiv preprint. arxiv.org/abs/2309.07159
    .. [Yassine2023Code] Yassine El Ouahidi, V. Gripon, B. Pasdeloup, G. Bouallegue
        N. Farrugia, G. Lioi, 2023. A Strong and Simple Deep Learning Baseline for
        BCI Motor Imagery Decoding. GitHub repository.
        https://github.com/elouayas/EEGSimpleConv

    """

    _time_axis = "free"
    _channel_axis = "fixed"  # fixed: conv.weight

    def __init__(
        self,
        # Base arguments
        n_outputs: int | None = None,
        n_chans: int | None = None,
        sfreq: float | None = None,
        # Model specific arguments
        feature_maps: PositiveInt = 128,
        n_convs: NonNegativeInt = 2,
        resampling_freq: PositiveFloat = 80,
        kernel_size: PositiveInt = 8,
        return_feature: bool = False,
        activation: type[nn.Module] = nn.ReLU,
        # Other ways to initialize the model
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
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

        if self.sfreq != resampling_freq:
            target_device = torch.get_default_device()
            with torch.device("cpu"):
                resample = Resample(
                    orig_freq=int(self.sfreq), new_freq=int(resampling_freq)
                )
            self.resample: torch.nn.Module = resample.to(target_device)
        else:
            self.resample = torch.nn.Identity()

        self.conv = torch.nn.Conv1d(
            self.n_chans,
            feature_maps,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )
        self.bn = torch.nn.BatchNorm1d(feature_maps)
        self.blocks = []
        new_feature_maps = feature_maps
        old_feature_maps = feature_maps
        for i in range(n_convs):
            if i > 0:
                # 1.414 = sqrt(2) allow constant flops.
                new_feature_maps = int(1.414 * new_feature_maps)
            self.blocks.append(
                torch.nn.Sequential(
                    (
                        torch.nn.Conv1d(
                            old_feature_maps,
                            new_feature_maps,
                            kernel_size=kernel_size,
                            padding=kernel_size // 2,
                            bias=False,
                        )
                    ),
                    (torch.nn.BatchNorm1d(new_feature_maps)),
                    (torch.nn.MaxPool1d(2) if i > 0 - 1 else torch.nn.MaxPool1d(1)),
                    (activation()),
                    (
                        torch.nn.Conv1d(
                            new_feature_maps,
                            new_feature_maps,
                            kernel_size=kernel_size,
                            padding=kernel_size // 2,
                            bias=False,
                        )
                    ),
                    (torch.nn.BatchNorm1d(new_feature_maps)),
                    (activation()),
                )
            )
            old_feature_maps = new_feature_maps
        self.blocks = torch.nn.ModuleList(self.blocks)
        self.final_layer = torch.nn.Linear(old_feature_maps, self.n_outputs)
        if kernel_size % 2 == 0:
            self._min_n_times = 1
        else:
            min_rs = 2**n_convs
            self._min_n_times = max(
                1, int((min_rs - 1) * self.sfreq / resampling_freq) + 1
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the model.

        Parameters
        ----------
        x: PyTorch Tensor
            Input tensor of shape (batch_size, n_channels, n_times)

        Returns
        -------
        PyTorch Tensor (optional)
            Output tensor of shape (batch_size, n_outputs)
        """
        x_rs = self.resample(x.contiguous())
        feat = torch.relu(self.bn(self.conv(x_rs)))
        for seq in self.blocks:
            feat = seq(feat)
        feat = feat.mean(dim=2)
        return self.final_layer(feat)
