# Authors: Braindecode developers
# Adapted from XJTU-EEG/LibEER (MIT), Copyright (c) 2024 xjtu-eeg.
# Broad projections follow LibEER/models/GCBNet_BLS.py at dddff977.
# License: MIT

from __future__ import annotations

import math

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.modules import ChebyshevGraphConv


class GCBNet(EEGModuleMixin, nn.Module, license="mit"):
    r"""GCB-Net from Zhang et al. (2022) [zhang2022gcb]_.

    :bdg-light:`Graph Neural Network` :bdg-success:`Convolution` :bdg-dark-line:`Channel`

    .. versionadded:: 2.2.0

    This EEG emotion classifier follows the single graph layer and B1ReLU
    configuration of `LibEER <https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/GCBNet.py>`_.
    Supply precomputed features in a consistent electrode and band order.
    For five bands set ``n_times=5``. Do not resample this axis.

    .. rubric:: Architecture Overview

    For C electrodes, H filters and P = floor(C/2)::

        Input                 (batch, C, n_times)
        Graph feature mixing (batch, C, H)
        Convolution and pool  (batch, H/2, P)
        Second convolution    (batch, H/4, P)
        Concatenate scales    (batch, C*H + P*(H/2 + H/4))
        Optional broad layer  (batch, groups * (1 + enhancements) * nodes)
        Dropout and readout   (batch, n_outputs)

    .. rubric:: Macro Components

    - ``GCBNet.graph_conv`` and ``GCBNet.residual``. *Operations.* Form
      :math:`L=I-D^{-1/2} A D^{-1/2}` from a learned rectified adjacency
      and its row sums plus epsilon. Combine :math:`X, LX, (2L^2-I)X`
      with a second projection of X. *Role.* LibEER's four-term filter
      repeats the identity term. Keeping both projections trainable
      preserves separate gradients.
    - ``GCBNet.conv1`` and ``GCBNet.conv2``. *Operations.* Convolve over
      electrodes with pairwise max pooling between layers. *Role.* Mix
      nearby entries of the ordered montage.
    - ``GCBNet.broad``. *Operations.* Optionally project the concatenated
      scales into groups of feature nodes. Apply each learned enhancement
      map to every group, followed by tanh. *Role.* Combine linear features
      with nonlinear responses shared across groups.
    - ``GCBNet.final_layer``. *Operations.* Classify the concatenated
      scales or their broad representation. *Role.* Retain all three
      scales, including on odd montages where pooling drops one slot.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time.** One prediction per window.
    - **Space.** Graph nodes and convolution positions follow input order.
    - **Frequency.** Bands are extracted upstream.

    .. rubric:: Additional Mechanisms

    A trainable per-filter bias precedes the graph activation. For
    `LibEER's GCB-Net-BLS <https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/GCBNet_BLS.py>`_,
    set ``broad_shape=(10, 10, 10)``. Its 100 linear features precede
    1,000 enhancement features. Both projections train by backpropagation.
    To match the `training objective <https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/GCBNet_BLS_train.py>`_,
    add ``0.001 * model.final_layer.weight.norm()`` to cross entropy.

    Parameters
    ----------
    n_filters : int, default=64
        Graph width (``layers[0]``), a positive multiple of four.
    kernel_size : int, default=7
        Odd electrode kernel width in both convolutions.
    degree_eps : float, default=1e-5
        Positive offset before the reciprocal square root.
    adj_bias_std : float, default=0.1
        Standard deviation for truncated normal adjacency bias initialization.
        If the draw disables every edge, center the initial edge weights
        before ReLU so the graph can learn.
    activation : type[nn.Module], default=nn.ReLU
        Activation after the graph projection and each convolution.
    drop_prob : float, default=0.5
        Dropout after graph projection and before classification.
    broad_shape : tuple of three int or None, default=None
        Feature groups, nodes per group and enhancement maps, respectively.
        All three counts must be positive. By default the classifier reads
        the multiscale features directly.

    References
    ----------
    .. [zhang2022gcb] Zhang, T., Wang, X., Xu, X., & Chen, C. L. P. (2022).
       GCB-Net: Graph Convolutional Broad Network and Its Application in
       Emotion Recognition. IEEE Transactions on Affective Computing,
       13(1), 379–388. https://doi.org/10.1109/TAFFC.2019.2937768
    """

    _time_axis = "fixed"  # band projection
    _channel_axis = "fixed"  # learned adjacency and classifier width

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_filters: int = 64,
        kernel_size: int = 7,
        degree_eps: float = 1e-5,
        adj_bias_std: float = 0.1,
        activation: type[nn.Module] = nn.ReLU,
        drop_prob: float = 0.5,
        broad_shape: tuple[int, int, int] | None = None,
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
        for name, value in (
            ("n_times", self.n_times),
            ("n_outputs", self.n_outputs),
            ("n_filters", n_filters),
            ("kernel_size", kernel_size),
        ):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value}.")
        if self.n_chans < 2:
            raise ValueError(
                f"n_chans must be at least two for pooling, got {self.n_chans}."
            )
        if n_filters % 4:
            raise ValueError(f"n_filters must be divisible by four, got {n_filters}.")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}.")
        for name, value in (("degree_eps", degree_eps), ("adj_bias_std", adj_bias_std)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}.")
        if not 0 <= drop_prob <= 1:
            raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )

        self.on_non_divisible = "error"
        self.degree_eps = degree_eps
        self.adj_bias_std = adj_bias_std
        self.adjacency = nn.Parameter(torch.empty(self.n_chans, self.n_chans))
        self.adj_bias = nn.Parameter(torch.empty(1))
        self.graph_conv = ChebyshevGraphConv(self.n_times, n_filters, cheb_order=3)
        self.residual = nn.Linear(self.n_times, n_filters, bias=False)
        self.graph_bias = nn.Parameter(torch.empty(1, 1, n_filters))
        self.activation = activation()
        self.dropout = nn.Dropout(drop_prob)
        half, quarter = n_filters // 2, n_filters // 4
        self.conv1 = nn.Conv1d(n_filters, half, kernel_size, padding=kernel_size // 2)
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(half, quarter, kernel_size, padding=kernel_size // 2)
        width = self.n_chans * n_filters + (self.n_chans // 2) * (half + quarter)
        if broad_shape is None:
            self.broad = nn.Identity()
        else:
            if (
                not isinstance(broad_shape, (tuple, list))
                or len(broad_shape) != 3
                or any(type(n) is not int or n < 1 for n in broad_shape)
            ):
                raise ValueError(
                    f"broad_shape={broad_shape} must contain three positive integers."
                )
            groups, nodes, enhancements = broad_shape
            self.broad = _BroadProjection(width, groups, nodes, enhancements)
            # Each enhancement adds one vector per feature group.
            width = groups * nodes * (1 + enhancements)
        self.final_layer = nn.Linear(width, self.n_outputs)
        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Initialize both graph projections as slices of the four-term filter."""
        nn.init.xavier_uniform_(self.adjacency)
        nn.init.trunc_normal_(self.adj_bias, std=self.adj_bias_std)
        # A fully inactive graph has zero gradients for both weights and bias.
        inactive = self.adjacency.max() + self.adj_bias <= 0
        self.adj_bias.copy_(
            torch.where(inactive, -self.adjacency.mean(), self.adj_bias)
        )
        nn.init.zeros_(self.graph_bias)
        # Xavier bound using the reference's four terms for the fan-in.
        limit = math.sqrt(6 / (4 * self.n_times + self.residual.out_features))
        for layer in (self.graph_conv.projection, self.residual):
            nn.init.uniform_(layer.weight, -limit, limit)
        for layer in (self.conv1, self.conv2):
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

        if isinstance(self.broad, _BroadProjection):
            for layer in (
                *self.broad.features,
                *self.broad.enhancements,
                self.final_layer,
            ):
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (batch, electrodes, bands) to (batch, n_outputs) logits."""
        # Rectified adjacency and inverse root degree (C, C) and (C,).
        adjacency = (self.adjacency + self.adj_bias).relu()
        scale = (adjacency.sum(1) + self.degree_eps).rsqrt()
        # Normalized Laplacian (C, C).
        laplacian = (
            torch.eye(adjacency.size(0), device=adjacency.device, dtype=adjacency.dtype)
            - scale[:, None] * adjacency * scale[None, :]
        )
        # Graph responses including the repeated identity term (batch, C, H).
        x = self.graph_conv(x, laplacian) + self.residual(x)
        # Apply B1ReLU and move electrodes last (batch, H, C).
        graph = self.activation(self.dropout(x) + self.graph_bias).transpose(1, 2)
        # Local features at pooled resolution (batch, H/2, P).
        pooled = self.pool(self.activation(self.conv1(graph)))
        # Coarser features (batch, H/4, P).
        coarse = self.activation(self.conv2(pooled))
        # Preserve feature-major order at each scale (batch, width).
        features = torch.cat(
            (graph.flatten(1), pooled.flatten(1), coarse.flatten(1)), dim=1
        )
        # Optional broad projection before dropout (batch, classifier width).
        features = self.broad(features)
        # Class logits (batch, n_outputs).
        return self.final_layer(self.dropout(features))


class _BroadProjection(nn.Module):
    """Map (batch, width) to (batch, groups * nodes * (1 + enhancements)).

    Every enhancement sees the same linear feature groups, in original order.
    """

    def __init__(self, width: int, groups: int, nodes: int, enhancements: int) -> None:
        super().__init__()
        self.features = nn.ModuleList(nn.Linear(width, nodes) for _ in range(groups))
        self.enhancements = nn.ModuleList(
            nn.Linear(nodes, nodes) for _ in range(enhancements)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Project each group independently (batch, groups, nodes).
        features = torch.stack([layer(x) for layer in self.features], dim=1)
        # Share each enhancement across groups (batch, groups, nodes) per map.
        extra = [torch.tanh(layer(features)) for layer in self.enhancements]
        # Keep feature groups first (batch, groups * nodes * (1 + enhancements)).
        return torch.cat([features] + extra, dim=1).flatten(1)
