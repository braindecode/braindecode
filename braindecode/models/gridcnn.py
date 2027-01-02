"""Convolutional classifiers for EEG projected onto an electrode grid."""

# Authors: TorchEEG Team
# License: MIT
# Adapted from torcheeg/{models/cnn/{stnet,ccnn,fbccnn},datasets/emotion_recognition/deap}.py
# https://github.com/torcheeg/torcheeg/tree/4fbe88bd348e4502538f3dac29d108cde6ccb54b

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Annotated, Literal

import torch
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt
from torch import Tensor, nn

from braindecode._validation import OddInt, Probability, check_bounds
from braindecode.models.base import EEGModuleMixin
from braindecode.modules.spatial_temporal import _SELU


class STNet(EEGModuleMixin, nn.Module, license="mit"):
    r"""STNet from Zhang et al. (2022) [stnet]_.

    :bdg-success:`Convolution`

    :Application: Emotion Recognition
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 128 Hz
    :Inputs: n_chans, n_outputs, n_times

    .. versionadded:: 2.2

    STNet classifies raw EEG windows using the spatial-temporal network
    from GANSER. This implements the classifier alone. Use 128 samples
    per window for the TorchEEG DEAP configuration.

    .. figure:: ../_static/model/stnet_arch.png
        :align: center
        :alt: STNet Architecture
        :width: 100%

    .. rubric:: Architecture Overview

    The model builds the grid that TorchEEG expects as input. T is
    ``n_times`` and the grid has height H and width W.

    .. code-block:: text

        (B, n_chans, T) -> (B, T, H, W) -> (B, 256, H, W) -> (B, 128, H, W) -> (B, 64, H, W)
                    -> (B, 32, H, W) -> (B, 16, H, W) -> (B, 1024) -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``encoder`` applies three spatial convolutions, then a depthwise
      convolution and pointwise mixing to reduce the number of maps.
    - ``branches`` sum three spatial scales without expanding the width.
    - ``projection`` combines all grid sites into a feature vector.
      ``final_layer`` maps this vector to class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time**. Each time sample becomes a map. The first layer mixes all samples.
    - **Space**. Each electrode occupies one cell. Empty cells are zero.
    - **Frequency**. Convolutions act on raw samples without a frequency transform.

    .. rubric:: Additional Mechanisms

    Dropout precedes SELU after each stage and the hidden linear layer.
    TorchEEG calls the window length ``chunk_size``.

    Parameters
    ----------
    grid_size : tuple of int, default=(9, 9)
        Height and width of the electrode grid.
    grid_indices : tuple of int, "deap" or None, default=None
        One zero-based flat cell index per input channel. None fills cells
        in row-major order without using electrode names. Use ``"deap"``
        for the TorchEEG 9 by 9 layout with names from ``chs_info`` or
        all 32 channels in the original DEAP order. Loading weights
        keeps the receiving model’s electrode layout.
    n_filters : tuple of int, default=(256, 128, 64, 32, 16)
        Spatial output widths in stage order.
    kernel_sizes : tuple of int, default=(3, 5, 5, 5)
        Odd kernel widths of the three dense and one depthwise convolutions.
    branch_kernel_sizes : tuple of int, default=(5, 3, 1)
        Three odd widths for parallel spatial filters.
    n_hidden : int, default=1024
        Projection width before classification.
    drop_prob : float, default=0.2
        Dropout probability.
    activation : type[nn.Module], default=nn.SELU
        Activation class for the convolutional stages and hidden layer.

    References
    ----------
    .. [stnet] Zhang, Z., Zhong, S. and Liu, Y. GANSER: A self-supervised data
       augmentation framework for EEG-based emotion recognition.
       IEEE Transactions on Affective Computing. doi:10.1109/TAFFC.2022.3170369
    """

    _time_axis = "fixed"  # First convolution mixes all input maps.
    _channel_axis = "fixed"  # One grid index per electrode.

    def __init__(
        self,
        n_outputs: PositiveInt | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        grid_size: tuple[PositiveInt, PositiveInt] = (9, 9),
        grid_indices: Sequence[NonNegativeInt] | Literal["deap"] | None = None,
        n_filters: Annotated[
            Sequence[PositiveInt], Field(min_length=5, max_length=5)
        ] = (256, 128, 64, 32, 16),
        kernel_sizes: tuple[OddInt, OddInt, OddInt, OddInt] = (3, 5, 5, 5),
        branch_kernel_sizes: tuple[OddInt, OddInt, OddInt] = (5, 3, 1),
        n_hidden: PositiveInt = 1024,
        drop_prob: Probability = 0.2,
        activation: type[nn.Module] = nn.SELU,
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

        self.sites = _grid_indices(
            self.n_chans,
            self.n_times,
            self._chs_info,
            grid_size,
            grid_indices,
            activation,
        )
        self.height, self.width = grid_size
        features = n_filters[-1] * self.height * self.width
        act = _SELU if activation is nn.SELU else activation
        layers: list[nn.Module] = []
        width = self.n_times
        for out, k in zip(n_filters[:3], kernel_sizes[:3]):
            # Odd kernels with k // 2 padding preserve the grid.
            layers.extend(
                [nn.Conv2d(width, out, k, padding=k // 2), nn.Dropout(drop_prob), act()]
            )
            width = out
        k = kernel_sizes[-1]
        layers.extend(
            [
                nn.Conv2d(width, width, k, padding=k // 2, groups=width),
                nn.Conv2d(width, n_filters[3], 1),
                nn.Dropout(drop_prob),
                act(),
            ]
        )
        self.encoder = nn.Sequential(*layers)
        self.branches = nn.ModuleList(
            nn.Conv2d(n_filters[3], n_filters[4], k, padding=k // 2)
            for k in branch_kernel_sizes
        )
        self.merge = nn.Sequential(nn.Dropout(drop_prob), act())
        self.projection = nn.Sequential(
            nn.Linear(features, n_hidden), nn.Dropout(drop_prob), act()
        )
        self.final_layer = nn.Linear(n_hidden, self.n_outputs)

    def forward(self, x: Tensor) -> Tensor:
        """Classify one electrode grid per window."""
        x = _project(
            x, self.sites, self.height, self.width
        )  # Place electrodes (B, T, H, W)
        x = self.encoder(x)  # Separable spatial features (B, filters[3], H, W)
        x = (
            self.branches[0](x) + self.branches[1](x) + self.branches[2](x)
        )  # Sum scales (B, filters[4], H, W)
        x = self.merge(x)  # Regularize merged maps (B, filters[4], H, W)
        x = self.projection(x.flatten(1))  # Combine all sites (B, hidden)
        return self.final_layer(x)  # Class logits (B, n_outputs)


class CCNN(EEGModuleMixin, nn.Module, license="mit"):
    r"""CCNN from Yang et al. (2018) [ccnn]_.

    :bdg-success:`Convolution`

    :Application: Emotion Recognition
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: precomputed
    :Inputs: n_chans, n_outputs, n_times

    .. versionadded:: 2.2

    The continuous convolutional neural network classifies electrode
    features. Supply four differential entropy values per electrode
    for the TorchEEG DEAP configuration. Here ``n_times`` counts features.
    Each input must contain exactly this many features per electrode.

    .. figure:: ../_static/model/ccnn_arch.png
        :align: center
        :alt: CCNN Architecture
        :width: 100%

    .. rubric:: Architecture Overview

    The model builds the grid that TorchEEG expects as input. T is
    ``n_times`` and the grid has height H and width W.

    .. code-block:: text

        (B, n_chans, T) -> (B, T, H, W) -> (B, 64, H, W) -> (B, 128, H, W)
                    -> (B, 256, H, W) -> (B, 64, H, W) -> (B, 1024) -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``encoder`` uses four convolutions without pooling. Asymmetric
      padding preserves electrode alignment for even kernels.
    - ``projection`` combines all grid sites into a feature vector.
      ``final_layer`` maps this vector to class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time**. The input summarizes a window before classification.
    - **Space**. Each electrode occupies one cell. Empty cells are zero.
    - **Frequency**. Compute band features externally and keep their order fixed.

    .. rubric:: Additional Mechanisms

    The hidden SELU follows TorchEEG, which adds it to the paper design.
    Elementwise dropout on the matrix of activations replaces TorchEEG's
    deprecated use of 2D spatial dropout. TorchEEG calls T ``in_channels``.

    Parameters
    ----------
    grid_size : tuple of int, default=(9, 9)
        Height and width of the electrode grid.
    grid_indices : tuple of int, "deap" or None, default=None
        One zero-based flat cell index per input channel. None fills cells
        in row-major order without using electrode names. Use ``"deap"``
        for the TorchEEG 9 by 9 layout with names from ``chs_info`` or
        all 32 channels in the original DEAP order. Loading weights
        keeps the receiving model’s electrode layout.
    n_filters : tuple of int, default=(64, 128, 256, 64)
        Spatial output widths in stage order.
    kernel_size : int, default=4
        Width and height of each spatial convolution.
    n_hidden : int, default=1024
        Projection width before classification.
    drop_prob : float, default=0.5
        Dropout probability.
    activation : type[nn.Module], default=nn.ReLU
        Activation class for the convolutional stages.

    References
    ----------
    .. [ccnn] Yang, Y., Wu, Q., Fu, Y. et al. Continuous convolutional neural
       network with 3D input for EEG-based emotion recognition. ICONIP.
       doi:10.1007/978-3-030-04239-4_39
    """

    _time_axis = "fixed"  # First convolution mixes all input maps.
    _channel_axis = "fixed"  # One grid index per electrode.

    def __init__(
        self,
        n_outputs: PositiveInt | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        grid_size: tuple[PositiveInt, PositiveInt] = (9, 9),
        grid_indices: Sequence[NonNegativeInt] | Literal["deap"] | None = None,
        n_filters: Annotated[
            Sequence[PositiveInt], Field(min_length=4, max_length=4)
        ] = (64, 128, 256, 64),
        kernel_size: PositiveInt = 4,
        n_hidden: PositiveInt = 1024,
        drop_prob: Probability = 0.5,
        activation: type[nn.Module] = nn.ReLU,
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

        self.on_non_divisible = "error"  # Never pad or discard feature bands.
        self.sites = _grid_indices(
            self.n_chans,
            self.n_times,
            self._chs_info,
            grid_size,
            grid_indices,
            activation,
        )
        self.height, self.width = grid_size
        features = n_filters[-1] * self.height * self.width
        # Total padding k - 1, with the extra cell on the right and bottom.
        left = (kernel_size - 1) // 2
        right = kernel_size // 2
        layers: list[nn.Module] = []
        width = self.n_times
        for out in n_filters:
            layers.extend(
                [
                    nn.ZeroPad2d((left, right, left, right)),
                    nn.Conv2d(width, out, kernel_size),
                    activation(),
                ]
            )
            width = out
        self.encoder = nn.Sequential(*layers)
        self.projection = nn.Sequential(
            nn.Linear(features, n_hidden), _SELU(), nn.Dropout(drop_prob)
        )
        self.final_layer = nn.Linear(n_hidden, self.n_outputs)

    def forward(self, x: Tensor) -> Tensor:
        """Classify one electrode grid per window."""
        x = _project(
            x, self.sites, self.height, self.width
        )  # Place electrodes (B, T, H, W)
        x = self.encoder(x)  # Preserve all spatial sites (B, filters[-1], H, W)
        x = self.projection(x.flatten(1))  # Combine all sites (B, hidden)
        return self.final_layer(x)  # Class logits (B, n_outputs)


class FBCCNN(EEGModuleMixin, nn.Module, license="mit"):
    r"""FBCCNN from Pan and Zheng (2021) [fbccnn]_.

    :bdg-success:`Convolution`

    :Application: Emotion Recognition
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: precomputed
    :Inputs: n_chans, n_outputs, n_times

    .. versionadded:: 2.2

    The frequency band correlation convolutional neural network classifies
    precomputed spectral features. Supply four power values per electrode
    for the TorchEEG DEAP configuration. Here ``n_times`` counts features.
    Each input must contain exactly this many features per electrode.

    .. figure:: ../_static/model/fbccnn_arch.png
        :align: center
        :alt: FBCCNN Architecture
        :width: 100%

    .. rubric:: Architecture Overview

    The model builds the grid that TorchEEG expects as input. T is
    ``n_times`` and the grid has height H and width W.

    .. code-block:: text

        (B, n_chans, T) -> (B, T, H, W) -> (B, C, H, W) for C = 12, 32, 64, 128, 256, 128, 32
                    -> (B, 512) -> (B, 128) -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``encoder`` uses seven convolutions without pooling. Batch
      normalization follows each activation to normalize the feature maps.
    - ``projection`` combines all grid sites into a feature vector.
      ``final_layer`` maps this vector to class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time**. The input summarizes a window before classification.
    - **Space**. Each electrode occupies one cell. Empty cells are zero.
    - **Frequency**. Compute band power externally and keep band order fixed.

    .. rubric:: Additional Mechanisms

    This implements the classifier alone. TorchEEG calls T ``in_channels``.
    Optional dropout after the dense projections defaults to zero.

    Parameters
    ----------
    grid_size : tuple of int, default=(9, 9)
        Height and width of the electrode grid. Batch normalization needs
        at least two cells to support single-window training batches.
    grid_indices : tuple of int, "deap" or None, default=None
        One zero-based flat cell index per input channel. None fills cells
        in row-major order without using electrode names. Use ``"deap"``
        for the TorchEEG 9 by 9 layout with names from ``chs_info`` or
        all 32 channels in the original DEAP order. Loading weights
        keeps the receiving model’s electrode layout.
    n_filters : tuple of int, default=(12, 32, 64, 128, 256, 128, 32)
        Spatial output widths in stage order.
    kernel_size : int, default=3
        Positive odd width and height of each spatial convolution.
    hidden_sizes : tuple of int, default=(512, 128)
        Two projection widths before classification.
    norm_eps : float, default=1e-5
        Positive constant for batch normalization.
    drop_prob : float, default=0.0
        Dropout probability.
    activation : type[nn.Module], default=nn.ReLU
        Activation class for convolutional and hidden layers.

    References
    ----------
    .. [fbccnn] Pan, B. and Zheng, W. Emotion recognition based on EEG using
       generative adversarial nets and convolutional neural network.
       Computational and Mathematical Methods in Medicine. doi:10.1155/2021/2520394
    """

    _time_axis = "fixed"  # First convolution mixes all input maps.
    _channel_axis = "fixed"  # One grid index per electrode.

    def __init__(
        self,
        n_outputs: PositiveInt | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        grid_size: tuple[PositiveInt, PositiveInt] = (9, 9),
        grid_indices: Sequence[NonNegativeInt] | Literal["deap"] | None = None,
        n_filters: Annotated[
            Sequence[PositiveInt], Field(min_length=7, max_length=7)
        ] = (12, 32, 64, 128, 256, 128, 32),
        kernel_size: OddInt = 3,
        hidden_sizes: tuple[PositiveInt, PositiveInt] = (512, 128),
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        drop_prob: Probability = 0.0,
        activation: type[nn.Module] = nn.ReLU,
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

        self.on_non_divisible = "error"  # Never pad or discard feature bands.
        self.sites = _grid_indices(
            self.n_chans,
            self.n_times,
            self._chs_info,
            grid_size,
            grid_indices,
            activation,
        )
        self.height, self.width = grid_size
        features = n_filters[-1] * self.height * self.width
        if self.height * self.width < 2:
            raise ValueError(
                f"grid_size must have at least two sites for batch normalization, got {grid_size}."
            )
        layers: list[nn.Module] = []
        width = self.n_times
        for out in n_filters:
            # Odd kernels with k // 2 padding preserve the grid.
            layers.extend(
                [
                    nn.Conv2d(width, out, kernel_size, padding=kernel_size // 2),
                    activation(),
                    nn.BatchNorm2d(out, eps=norm_eps),
                ]
            )
            width = out
        self.encoder = nn.Sequential(*layers)
        self.projection = nn.Sequential(
            nn.Linear(features, hidden_sizes[0]),
            activation(),
            nn.Dropout(drop_prob),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.final_layer = nn.Linear(hidden_sizes[1], self.n_outputs)

    def forward(self, x: Tensor) -> Tensor:
        """Classify one electrode grid per window."""
        x = _project(
            x, self.sites, self.height, self.width
        )  # Place electrodes (B, T, H, W)
        x = self.encoder(x)  # Normalize spatial maps (B, filters[-1], H, W)
        x = self.projection(x.flatten(1))  # Combine all sites (B, hidden)
        return self.final_layer(x)  # Class logits (B, n_outputs)


# Flat cell numbers in TorchEEG DEAPDataset.channels order on its 9 by 9 grid.
_DEAP = {
    "FP1": 3,
    "AF3": 12,
    "F3": 20,
    "F7": 18,
    "FC5": 28,
    "FC1": 30,
    "C3": 38,
    "T7": 36,
    "CP5": 46,
    "CP1": 48,
    "P3": 56,
    "P7": 54,
    "PO3": 66,
    "O1": 75,
    "OZ": 76,
    "PZ": 58,
    "FP2": 5,
    "AF4": 14,
    "FZ": 22,
    "F4": 24,
    "F8": 26,
    "FC6": 34,
    "FC2": 32,
    "CZ": 40,
    "C4": 42,
    "T8": 44,
    "CP6": 52,
    "CP2": 50,
    "P4": 60,
    "P8": 62,
    "PO4": 68,
    "O2": 77,
}


def _grid_indices(
    n_chans: int,
    n_times: int,
    chs_info: list[dict] | None,
    grid_size: tuple[int, int],
    grid_indices: Sequence[int] | str | None,
    activation: type[nn.Module],
) -> list[int]:
    """Validate the input geometry and return one flat index per channel."""
    check_bounds(min_chans=1, n_chans=n_chans)
    check_bounds(min_times=1, n_times=n_times)
    if not isinstance(activation, type) or not issubclass(activation, nn.Module):
        raise ValueError(f"activation must be a module class, got {activation}.")
    cells = math.prod(grid_size)
    if cells < n_chans:
        raise ValueError(f"grid_size={grid_size} must fit all {n_chans} electrodes.")
    if grid_indices is None:
        indices = tuple(range(n_chans))
    elif isinstance(grid_indices, str):
        if tuple(grid_size) != (9, 9):
            raise ValueError(
                f"grid_indices={grid_indices!r} requires 'deap' and grid_size=(9, 9), got {grid_size}."
            )
        if chs_info is None:
            if n_chans != len(_DEAP):
                raise ValueError(
                    f"grid_indices='deap' needs chs_info or 32 channels, got {n_chans}."
                )
            indices = tuple(_DEAP.values())
        else:
            names = [ch.get("ch_name") for ch in chs_info]
            if any(
                not isinstance(name, str) or name.upper() not in _DEAP for name in names
            ):
                raise ValueError(
                    f"grid_indices='deap' needs known DEAP names, got {names}."
                )
            indices = tuple(_DEAP[name.upper()] for name in names)
    else:
        indices = tuple(grid_indices)
    if (
        len(indices) != n_chans
        or any(not isinstance(i, int) or not 0 <= i < cells for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError(
            f"grid_indices must contain {n_chans} distinct integers in [0, {cells}), got {indices}."
        )
    return list(indices)


def _project(x: Tensor, sites: list[int], height: int, width: int) -> Tensor:
    """Scatter (B, electrodes, T) onto (B, T, H, W) without interpolation."""
    flat = x.new_zeros((x.size(0), x.size(2), height * width))  # Blank maps (B, T, H*W)
    # Keep montage metadata outside the weight state, including on meta builds.
    indices = torch.tensor(sites, dtype=torch.long, device=x.device)  # (electrodes,)
    flat = flat.index_copy(2, indices, x.transpose(1, 2))  # Place channels (B, T, H*W)
    return flat.unflatten(2, (height, width))  # Restore grid axes (B, T, H, W)
