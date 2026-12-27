# Authors: Braindecode developers
# Adapted from aikunyi/MedGNN (Apache-2.0). Reworked spectral and graph
# operations, shared encoder stages and the input API for Braindecode.
# License: Apache-2.0

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from braindecode.functional import _real_dft
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import FeedForwardBlock, MultiHeadAttention


class MedGNN(EEGModuleMixin, nn.Module, license="apache-2.0"):
    r"""MedGNN from Fan et al. (2025) [fan2025medgnn]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-light:`Graph Neural Network` :bdg-dark-line:`Channel`

    .. versionadded:: 2.2

    Classify a fixed EEG window with a separate electrode graph for each
    temporal resolution and example. This implementation follows the
    `authors' model <https://github.com/aikunyi/MedGNN/tree/80d17cd96e791fad59015cbd3aa207a6e34788d8>`_
    with the supervised settings of
    `ERP-Benchmark <https://github.com/DL4mHealth/ERP-Benchmark/blob/e2d9c772e3406aea10e98f22042943b58612dd28/scripts/MedGNN/supervised/MedGNN/S-1.sh>`_.
    Keep channel order and sampling rate consistent across examples.

    .. rubric:: Architecture Overview

    For C channels, T samples, width D, stride r and L = floor(T/r) + 1::

        EEG window                 (batch, C, T)
        Strided convolution        (batch, C, L)
        Difference encoding        (batch, L, D)
        Restoration + spectrum     (batch, C, D)
        Channel encoding           (batch, C, D)
        Graph propagation          (batch, D, C)
        Average across resolutions (batch, D, C)
        Flatten and read out       (batch, n_outputs)

    .. rubric:: Macro Components

    - ``MedGNN.branches``. *Operations.* Extend the last sample by r
      positions and convolve at stride r. *Role.* Preserve a final window
      at every resolution, including when r divides T exactly.
    - ``MedGNN.difference_layers`` and ``MedGNN.restore``. *Operations.*
      Attend to embedded first differences, project back to C channels
      and add the previous sample. *Role.* Encode changes relative to a
      local baseline. The first difference is zero.
    - ``MedGNN.channel_layers``. *Operations.* Attend across electrodes
      after adding time and spectral features. *Role.* Combine information
      from the full montage before constructing a graph.
    - ``MedGNN.graphs``. *Operations.* Use separately gated source and
      destination vectors to produce row-normalized directed edges A.
      *Role.* Combine local and propagated features :math:`[H, HA, HA^2]`.
    - ``MedGNN.final_layer``. *Operations.* Classify the mean graph
      features. *Role.* Combine scales with equal weights.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time.** Each resolution has its own temporal attention weights.
    - **Space.** A learned node vector for each channel receives a
      trial-dependent update before propagation.
    - **Frequency.** A complex affine map projects one-sided Fourier
      coefficients before the inverse transform to D samples. Real
      matrices implement both transforms and the complex multiplication.

    .. rubric:: Additional Mechanisms

    Each encoder stage shares its feed-forward layers and normalization
    across resolutions. As in the reference forward pass there is no final
    encoder norm. The reference's optional random feature masks are omitted.
    The dense Fourier bases suit short event-related potential windows and
    require quadratic storage in the downsampled length.

    Parameters
    ----------
    resolutions : tuple of int, default=(2, 4, 6, 8)
        Positive convolution widths and strides in samples (``resolution_list``).
    embed_dim : int, default=128
        Feature width D (``d_model``), at least two and divisible by ``num_heads``.
    num_heads : int, default=8
        Number of heads per resolution (``n_heads``).
    num_layers : int, default=6
        Depth of each temporal and channel encoder (``e_layers``).
    dim_feedforward : int, default=256
        Hidden width of the shared feed-forward networks (``d_ff``).
    node_dim : int, default=10
        Width of the source and destination vectors (``nodedim``).
    activation : type[nn.Module], default=nn.GELU
        Pointwise activation in the feed-forward networks.
    drop_prob : float, default=0.1
        Dropout in attention and feed-forward layers.

    References
    ----------
    .. [fan2025medgnn] Fan, W., et al. (2025). Towards Multi-resolution
       Spatiotemporal Graph Learning for Medical Time Series Classification.
       Proceedings of the ACM Web Conference 2025.
       https://doi.org/10.1145/3696410.3714514
    """

    _time_axis = "fixed"  # time and frequency projections for each resolution
    _channel_axis = "fixed"  # channel projections and learned node vectors

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        resolutions: tuple[int, ...] = (2, 4, 6, 8),
        embed_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 256,
        node_dim: int = 10,
        activation: type[nn.Module] = nn.GELU,
        drop_prob: float = 0.1,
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
        for key, value in (
            ("n_chans", self.n_chans),
            ("n_times", self.n_times),
            ("n_outputs", self.n_outputs),
            ("embed_dim", embed_dim),
            ("num_heads", num_heads),
            ("num_layers", num_layers),
            ("dim_feedforward", dim_feedforward),
            ("node_dim", node_dim),
        ):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer, got {value}.")
        if not resolutions or any(not isinstance(r, int) or r < 1 for r in resolutions):
            raise ValueError(
                f"resolutions must contain positive integers, got {resolutions}."
            )
        if embed_dim < 2:
            raise ValueError(
                f"embed_dim must be at least 2 for layer normalization, got {embed_dim}."
            )
        if embed_dim % num_heads:
            raise ValueError(
                f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}."
            )
        if not 0 <= drop_prob <= 1:
            raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )

        self.on_non_divisible = "error"
        self.branches = nn.ModuleList()
        self.restore = nn.ModuleList()
        self.temporal = nn.ModuleList()
        self.graphs = nn.ModuleList()
        for stride in resolutions:
            # One stride of trailing padding gives floor(T/r)+1 tokens.
            length = self.n_times // stride + 1
            self.branches.append(_Resolution(self.n_chans, stride, length, embed_dim))
            self.restore.append(nn.Linear(embed_dim, self.n_chans))
            self.temporal.append(nn.Linear(length, embed_dim))
            self.graphs.append(_Graph(self.n_chans, embed_dim, node_dim))

        args = (
            len(resolutions),
            embed_dim,
            num_heads,
            dim_feedforward,
            activation,
            drop_prob,
        )
        self.difference_layers = nn.ModuleList(
            _AcrossResolutions(*args) for _ in range(num_layers)
        )
        self.channel_layers = nn.ModuleList(
            _AcrossResolutions(*args) for _ in range(num_layers)
        )
        self.final_layer = nn.Linear(embed_dim * self.n_chans, self.n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (batch, channels, samples) to (batch, n_outputs) logits."""
        spectra, changes, previous = [], [], []
        for branch in self.branches:
            # Per resolution (B,C,D), (B,L,D) and (B,C,L).
            freq, delta, shift = branch(x)
            spectra.append(freq)
            changes.append(delta)
            previous.append(shift)
        # Attend across time within each resolution (B,L,D).
        for stage in self.difference_layers:
            changes = stage(changes)
        features = []
        for i, (restore, project) in enumerate(zip(self.restore, self.temporal)):
            # Restore samples from their preceding values (B,C,L).
            restored = restore(changes[i]).transpose(1, 2) + previous[i]
            # Add frequency and time features (B,C,D).
            features.append(project(restored) + spectra[i])
        # Attend across electrodes, then propagate on each graph (B,D,C).
        for layer in self.channel_layers:
            features = layer(features)
        messages = [graph(features[i]) for i, graph in enumerate(self.graphs)]
        # Average scales and read features in feature-major order (B,n_outputs).
        return self.final_layer(torch.stack(messages, dim=-1).mean(-1).flatten(1))


class _Resolution(nn.Module):
    """Return spectral features, first differences and the aligned previous samples."""

    def __init__(self, channels: int, stride: int, length: int, width: int):
        super().__init__()
        self.pad = nn.ReplicationPad1d((0, stride))
        self.downsample = nn.Conv1d(channels, channels, stride, stride=stride)
        self.spectrum = _Spectrum(length, width)
        self.difference = nn.Linear(channels, width)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = self.downsample(self.pad(x))
        previous = torch.cat((tokens[:, :, :1], tokens[:, :, :-1]), 2)
        delta = self.difference((tokens - previous).transpose(1, 2))
        return self.spectrum(tokens), delta, previous


class _Spectrum(nn.Module):
    """Project complex bins with real parameters, including both complex bias parts."""

    def __init__(self, length: int, width: int):
        super().__init__()
        n_in, n_out = length // 2 + 1, width // 2 + 1
        self.real = nn.Linear(n_in, n_out)
        self.imag = nn.Linear(n_in, n_out)
        self.reset_parameters()
        device = self.real.weight.device
        dtype = self.real.weight.dtype
        cosine, sine = _real_dft.real_dft_basis(length, device=device, dtype=dtype)
        self.register_buffer("analysis", torch.cat((cosine, -sine), 0))
        # Invert unit vectors for the stacked real and imaginary halves.
        real, imag = torch.eye(2 * n_out, device=device, dtype=dtype).chunk(2, dim=1)
        self.register_buffer("synthesis", _real_dft.real_irfft(real, imag, n=width))

    def reset_parameters(self) -> None:
        # The reference casts a real affine map to complex at initialization.
        nn.init.zeros_(self.imag.weight)
        nn.init.zeros_(self.imag.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r, i = F.linear(x, self.analysis).chunk(2, dim=-1)
        real = self.real(r) - F.linear(i, self.imag.weight)
        imag = self.imag(r) + F.linear(i, self.real.weight)
        return torch.cat((real, imag), dim=-1) @ self.synthesis


class _AcrossResolutions(nn.Module):
    """Use separate attention per resolution with shared feed-forward and norm layers."""

    def __init__(
        self,
        count: int,
        width: int,
        heads: int,
        hidden: int,
        activation: type[nn.Module],
        drop: float,
    ):
        super().__init__()
        self.attention = nn.ModuleList(
            MultiHeadAttention(width, heads, drop) for _ in range(count)
        )
        self.dropout = nn.Dropout(drop)
        self.norm1 = nn.LayerNorm(width)
        self.ff = FeedForwardBlock(
            width, 2, drop, activation, hidden_features=hidden, output_drop_p=drop
        )
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x: list[torch.Tensor]) -> list[torch.Tensor]:
        outputs = []
        for i, attend in enumerate(self.attention):
            y = self.norm1(x[i] + self.dropout(attend(x[i])))
            outputs.append(self.norm2(y + self.ff(y)))
        return outputs


class _NodeUpdate(nn.Module):
    """Condition one side of a directed graph on each example's features."""

    def __init__(self, channels: int, width: int, nodes: int):
        super().__init__()
        self.base = nn.Parameter(torch.empty(channels, nodes))
        self.reset_parameters()
        self.gate = nn.Sequential(nn.Linear(width + nodes, 1), nn.Tanh(), nn.ReLU())
        self.update = nn.Linear(width, nodes)

    def reset_parameters(self) -> None:
        nn.init.normal_(self.base)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base.expand(x.size(0), -1, -1)
        return base + self.gate(torch.cat((x, base), -1)) * self.update(x)


class _Graph(nn.Module):
    """Mix directed zero-, one- and two-hop messages through raw adjacency powers."""

    def __init__(self, channels: int, width: int, nodes: int):
        super().__init__()
        self.source = _NodeUpdate(channels, width, nodes)
        self.target = _NodeUpdate(channels, width, nodes)
        self.mix = nn.Conv1d(3 * width, width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        edges = self.source(x) @ self.target(x).transpose(1, 2)
        adjacency = edges.relu().softmax(-1)
        h = x.transpose(1, 2)
        one = h @ adjacency
        return self.mix(torch.cat((h, one, one @ adjacency), 1)).relu()
