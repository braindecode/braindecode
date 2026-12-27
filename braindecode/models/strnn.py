# Authors: Braindecode developers
# Adapted from XJTU-EEG/LibEER (MIT), Copyright (c) 2024 xjtu-eeg.
# License: MIT

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import resolve_channel_indices


class STRNN(EEGModuleMixin, nn.Module, license="mit"):
    r"""STRNN from Zhang et al. (2019) [zhang2019strnn]_.

    :bdg-secondary:`Recurrent` :bdg-dark-line:`Channel`

    .. versionadded:: 2.2.0

    This EEG emotion classifier follows the four SEED electrode scans in
    `LibEER <https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/STRNN.py>`_.
    Supply all 62 names in ``STRNN.channel_names`` through ``chs_info`` in input
    order. Names are matched case-insensitively. For features shaped
    (batch, windows, electrodes, bands), use
    ``x.transpose(1, 2).flatten(2)`` and set ``n_times`` to windows times
    bands (45 for nine windows with five bands each). Do not resample
    the feature axis.

    .. rubric:: Architecture Overview

    With W windows, F bands, H hidden units and P temporal projections::

        Electrode features    (batch, 62, W * F)
        Four spatial scans    (batch * W, 4, 62, H)
        Direction fusion      (batch, W, H)
        Two temporal scans    (batch, 2 * P)
        Classifier            (batch, n_outputs)

    .. rubric:: Macro Components

    - ``STRNN.predecessors``. *Operations.* For each direction, update
      :math:`h_i=\sigma(U x_i + V \sum_{j\in N_i}h_j+b)` using earlier
      neighbors only. *Role.* Propagate activity over the electrode grid.
      The directed graphs are acyclic, so parallel updates from zero
      recover the serial result after the longest path reaches its last node.
    - ``STRNN.fusion``. *Operations.* Project electrode states in each
      scan order, then combine all directions. *Role.* Produce one vector
      per window.
    - ``STRNN.forward_scan`` and ``STRNN.backward_scan``. *Operations.*
      Apply separate recurrent updates to the window sequence in opposite
      orders and project over windows. *Role.* Preserve both time directions.
    - ``STRNN.final_layer``. *Operations.* Read the concatenated projections
      with one linear map. *Role.* Sum the two directional contributions
      with a single output bias, equivalent at inference to summing the
      two reference biases.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time.** Chronological windows are contiguous within each electrode.
    - **Space.** The montage determines scan indices and earlier neighbors.
    - **Frequency.** Each window contains the same ordered band features.

    .. rubric:: Additional Mechanisms

    The two temporal directions use the same hidden width as the spatial
    scans. The optional classifier dropout is off in the reference.
    Each spatial update adds up to three earlier states. To limit growth
    at initialization, the spatial recurrent matrices use one third of
    their Xavier-normal scale. Loading weights replaces these matrices.

    Parameters
    ----------
    n_windows : int, default=9
        Number of successive windows (``sample_length``).
    n_hidden : int, default=30
        Hidden width (``sp_hidden`` and ``tp_hidden``).
    spatial_projection : int, default=10
        Number of electrode projections per direction (``sp_projection``).
    temporal_projection : int, default=5
        Number of window projections per direction (``tp_projection``).
    activation : type[nn.Module], default=nn.ReLU
        Pointwise recurrent activation.
    drop_prob : float, default=0.0
        Dropout probability before classification.

    References
    ----------
    .. [zhang2019strnn] Zhang, T., Zheng, W., Cui, Z., Zong, Y., & Li, Y.
       (2019). Spatial–Temporal Recurrent Neural Network for Emotion Recognition.
       IEEE Transactions on Cybernetics, 49(3), 839–847.
       https://doi.org/10.1109/TCYB.2017.2788081
    """

    _time_axis = "fixed"  # windows times bands
    _channel_axis = "fixed"  # SEED montage

    # LibEER data_utils/constants/seed.py, in the coordinate table's order.
    channel_names = tuple(
        (
            "FP1 FPZ FP2 AF3 AF4 F7 F5 F3 F1 FZ F2 F4 F6 F8 "
            "FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8 T7 C5 C3 C1 CZ C2 C4 C6 T8 "
            "TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 P7 P5 P3 P1 PZ P2 P4 P6 P8 "
            "PO7 PO5 PO3 POZ PO4 PO6 PO8 CB1 O1 OZ O2 CB2"
        ).split()
    )

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_windows: int = 9,
        n_hidden: int = 30,
        spatial_projection: int = 10,
        temporal_projection: int = 5,
        activation: type[nn.Module] = nn.ReLU,
        drop_prob: float = 0.0,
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
            ("n_times", self.n_times),
            ("n_outputs", self.n_outputs),
            ("n_windows", n_windows),
            ("n_hidden", n_hidden),
            ("spatial_projection", spatial_projection),
            ("temporal_projection", temporal_projection),
        ):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer, got {value}.")
        if self.n_times % n_windows:
            raise ValueError(
                f"n_times={self.n_times} must be divisible by n_windows={n_windows}."
            )
        if not 0 <= drop_prob <= 1:
            raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )
        slots = resolve_channel_indices(self.chs_info, self.channel_names)
        if slots is None or sorted(slots) != list(range(len(self.channel_names))):
            raise ValueError(
                "chs_info must contain each of the 62 SEED electrodes once, "
                f"got {self.n_chans} channels with slots {slots}."
            )

        self.on_non_divisible = "error"
        self.n_windows = n_windows
        self.n_bands = self.n_times // n_windows
        # Input order belongs to the receiving montage, even after weight transfer.
        self.channel_order = [slots.index(i) for i in range(len(slots))]
        order, neighbors, self.depth = _seed_scans()
        self.register_buffer("scan_order", torch.as_tensor(order))
        self.register_buffer(
            "predecessors", torch.as_tensor(neighbors, dtype=torch.get_default_dtype())
        )
        d = len(order)
        self.spatial_input = nn.Parameter(torch.empty(d, self.n_bands, n_hidden))
        self.spatial_recurrent = nn.Parameter(torch.empty(d, n_hidden, n_hidden))
        # The input, recurrent and extra spatial biases all contribute per node.
        self.spatial_bias = nn.Parameter(torch.empty(3, d, 1, n_hidden))
        self.spatial_read = nn.Parameter(
            torch.empty(d, self.n_chans, spatial_projection)
        )
        self.read_bias = nn.Parameter(torch.empty(d, 1, spatial_projection))
        self.activation = activation()
        self.fusion = nn.Linear(d * spatial_projection, 1)
        self.forward_scan = _TemporalScan(
            n_windows, n_hidden, temporal_projection, activation
        )
        self.backward_scan = _TemporalScan(
            n_windows, n_hidden, temporal_projection, activation
        )
        self.dropout = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(2 * temporal_projection, self.n_outputs)
        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Initialize spatial matrices per direction and both recurrent branches."""
        for param in (self.spatial_input, self.spatial_recurrent, self.spatial_read):
            for weight in param.unbind():
                nn.init.xavier_normal_(weight)
        # Each spatial scan sums up to three predecessor states.
        self.spatial_recurrent.div_(3)
        nn.init.zeros_(self.spatial_bias)
        nn.init.zeros_(self.read_bias)
        nn.init.xavier_normal_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)
        for branch in (self.forward_scan, self.backward_scan):
            nn.init.zeros_(branch.bias)
            for layer in (branch.input_map, branch.recurrent, branch.projection):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (batch, electrodes, windows * bands) to class logits."""
        # Align the input rows with the canonical SEED montage (batch, 62, W * F).
        x = x[:, self.channel_order]
        # Separate windows and bands (batch, electrodes, W, F).
        frames = x.unflatten(2, (self.n_windows, self.n_bands))
        # All windows use the same ordered montage (batch * W, 62, F).
        frames = frames.transpose(1, 2).flatten(0, 1)
        # Gather each scan and project bands (batch * W, 4, 62, H).
        inputs = frames[:, self.scan_order] @ self.spatial_input
        inputs = inputs + self.spatial_bias.sum(0)
        # A node at depth k has its final value after k iterations.
        h = torch.zeros_like(inputs)
        for _ in range(self.depth):
            # Sum previous neighboring states (batch * W, 4, 62, H).
            previous = self.predecessors @ h
            # Direction-specific recurrent update (batch * W, 4, 62, H).
            h = self.activation(inputs + previous @ self.spatial_recurrent)
        # Project each scan along electrodes (batch * W, 4, H, spatial_projection).
        spatial = h.transpose(2, 3) @ self.spatial_read + self.read_bias
        # Join directions per hidden unit (batch * W, H, 4 * spatial_projection).
        spatial = spatial.transpose(1, 2).flatten(2)
        # Fuse directions and restore chronological order (batch, W, H).
        sequence = self.fusion(spatial).reshape(x.shape[0], self.n_windows, -1)
        # Combine the chronological and reversed scans (batch, 2 * temporal_projection).
        features = torch.cat(
            (self.forward_scan(sequence), self.backward_scan(sequence.flip(1))), 1
        )
        # One logit vector per sequence (batch, n_outputs).
        return self.final_layer(self.dropout(features))


class _TemporalScan(nn.Module):
    """Recur over (batch, windows, hidden) and reduce to (batch, projections)."""

    def __init__(
        self, windows: int, hidden: int, projection: int, activation: type[nn.Module]
    ):
        super().__init__()
        self.windows = windows
        self.input_map = nn.Linear(hidden, hidden)
        self.recurrent = nn.Linear(hidden, hidden)
        self.bias = nn.Parameter(torch.empty(hidden))
        self.activation = activation()
        self.projection = nn.Linear(windows, projection)
        self.reduce = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input contribution per step (batch, windows, hidden).
        u = self.input_map(x)
        # Start the recurrence at zero (batch, hidden).
        h = torch.zeros_like(u[:, 0])
        states = []
        for i in range(self.windows):
            # Carry state from the preceding window (batch, hidden).
            h = self.activation(u[:, i] + self.recurrent(h) + self.bias)
            states.append(h)
        # Project along time (batch, hidden, projection).
        projected = self.projection(torch.stack(states, 2))
        # Read each temporal projection (batch, projection).
        return self.reduce(projected.transpose(1, 2)).squeeze(-1)


def _seed_scans() -> tuple[np.ndarray, np.ndarray, int]:
    """Build the four LibEER SEED scans, predecessor matrices and maximum depth."""
    # SEED grid and scan endpoints from LibEER/models/STRNN.py.
    positions = [(1, 4), (1, 5), (1, 6), (2, 4), (2, 6)]
    positions.extend((i, j) for i in range(3, 8) for j in range(1, 10))
    positions.extend((8, j) for j in range(2, 9))
    positions.extend((9, j) for j in range(3, 8))
    tail = [57, 51, 52, 53, 54, 55, 61, 59, 60, 50, 56, 58]
    rows = list(range(50)) + tail
    columns = list(range(5)) + list(np.arange(5, 50).reshape(5, 9).T.flat) + tail
    scans = [rows, columns[::-1], rows[::-1], columns]
    # Directions one and four use identical offsets but different scan orders.
    offsets = [(-1, -1), (-1, 1), (1, -1), (-1, -1)]
    neighbors = np.zeros((len(scans), len(rows), len(rows)), dtype=np.float32)
    depth = np.ones(neighbors.shape[:2], dtype=int)
    for d, (scan, (di, dj)) in enumerate(zip(scans, offsets)):
        previous = {}
        for k, idx in enumerate(scan):
            i, j = positions[idx]
            for point in ((i + di, j), (i, j + dj), (i + di, j + dj)):
                if point in previous:
                    p = previous[point]
                    neighbors[d, k, p] = 1
                    depth[d, k] = max(depth[d, k], depth[d, p] + 1)
            previous[i, j] = k
    return np.asarray(scans), neighbors, int(depth.max())
