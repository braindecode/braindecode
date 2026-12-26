# Authors: Braindecode developers
# Based on XJTU-EEG/LibEER (MIT), Copyright (c) 2024 xjtu-eeg.
# License: MIT

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import extract_channel_locations_from_chs_info


class RGNN(EEGModuleMixin, nn.Module, license="mit"):
    r"""RGNN from Zhong et al. (2022) [zhong2022rgnn]_.

    :bdg-light:`Graph Neural Network` :bdg-dark-line:`Channel`

    .. versionadded:: 2.2.0

    This EEG emotion classifier follows the signed graph in
    `LibEER's SymSimGCNNet <https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/RGNN_official.py>`_.
    Supply precomputed features such as differential entropy in five bands
    (``n_times=5``). Each row of the input must follow the order of
    ``chs_info``, with unique channel names and 3-D positions in metres.

    Keep the feature count and band order fixed. Do not use
    ``adapt_input(sfreq=...)`` to resample a feature axis.

    .. rubric:: Architecture Overview

    For batch size B, C electrodes, F input features and H hidden units,
    the classifier applies these steps::

        Electrode features         (B, C, F)
        Signed propagation         (B, C, F)
        Shared linear + activation (B, C, H)
        Sum over electrodes        (B, H)
        Dropout + linear           (B, n_outputs)

    .. rubric:: Macro Components

    - ``RGNN.edge_weight`` (*Operations*) stores the lower triangle of a
      symmetric matrix :math:`W`, including learnable self-loops. At
      initialization :math:`W_{ij}=s/\max(s,d_{ij}^2)` for distance
      :math:`d` in centimetres and scale :math:`s`. Subtract one for
      each global pair. (*Role*) Nearby electrodes exchange features and
      distant bilateral pairs start with opposing contributions.
    - ``RGNN.projection`` (*Operations*) maps :math:`S^K X` at each node,
      where :math:`S=D^{-1/2}WD^{-1/2}` and
      :math:`D_{ii}=\sum_j |W_{ij}|`. (*Role*) Mix features after
      propagation while preserving the signs of connections.
    - ``RGNN.final_layer`` (*Operations*) maps the sum of activated node
      features after dropout to logits. (*Role*) Predict one label per window.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time.** The last axis holds features of a single window.
    - **Space.** The ordered montage determines the initial dense graph.
    - **Frequency.** Extract bands outside the model and keep their order fixed.

    .. rubric:: Additional Mechanisms

    The model uses dense propagation and leaves explicitly isolated nodes
    at zero during propagation. It implements the classification path only.
    Domain adaptation and label smoothing are outside its scope.

    Parameters
    ----------
    n_filters : int, default=64
        Features per node after projection (``num_hiddens[0]`` in LibEER).
    n_steps : int, default=2
        Number of propagation steps (``K``).
    distance_scale : float, default=5.0
        Squared distance in cm² below which the local weight saturates.
    global_pairs : tuple of pairs of str or None, default=None
        Electrode pairs for the initial subtraction, matched without regard
        to case. By default use the available pairs among Fp1/Fp2, AF3/AF4,
        F5/F6, FC5/FC6, C5/C6, CP5/CP6, P5/P6, PO5/PO6 and O1/O2.
        Explicit pairs require both names. Use ``()`` for local weights alone.
    activation : type[nn.Module], default=nn.ReLU
        Activation applied to each projected node.
    drop_prob : float, default=0.7
        Dropout probability before the classifier.

    References
    ----------
    .. [zhong2022rgnn] Zhong, P., Wang, D., & Miao, C. (2022).
       EEG-Based Emotion Recognition Using Regularized Graph Neural Networks.
       IEEE Transactions on Affective Computing, 13(3), 1290–1301.
       https://doi.org/10.1109/TAFFC.2020.2994159
    """

    _time_axis = "fixed"  # projection.weight uses the feature count
    _channel_axis = "fixed"  # edge_weight uses the electrode order

    def __init__(
        self,
        # Braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model-specific parameters
        n_filters: int = 64,
        n_steps: int = 2,
        distance_scale: float = 5.0,
        global_pairs: tuple[tuple[str, str], ...] | None = None,
        activation: type[nn.Module] = nn.ReLU,
        drop_prob: float = 0.7,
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
            ("n_steps", n_steps),
            ("n_filters", n_filters),
            ("n_times", self.n_times),
            ("n_outputs", self.n_outputs),
        ):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if not np.isfinite(distance_scale) or distance_scale <= 0:
            raise ValueError(
                f"distance_scale must be finite and positive, got {distance_scale}."
            )
        if not 0 <= drop_prob <= 1:
            raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}.")

        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )

        # A missing band cannot be restored by padding a time sample.
        self.on_non_divisible = "error"
        self.n_steps = n_steps
        self.distance_scale = distance_scale
        self.global_pairs = global_pairs
        n = len(self.chs_info)
        if n < 2:
            raise ValueError(f"chs_info needs at least two electrodes, got {n}.")
        # A symmetric lookup gives both directions the same lower-triangle entry.
        i, j = np.tril_indices(n)
        indices = np.empty((n, n), dtype=np.int64)
        indices[i, j] = indices[j, i] = np.arange(len(i))
        self.register_buffer("edge_index", torch.as_tensor(indices))
        self.edge_weight = nn.Parameter(torch.empty(len(i)))
        self.projection = nn.Linear(self.n_times, n_filters)
        self.activation = activation()
        self.dropout = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(n_filters, self.n_outputs)
        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Restore the initial signed weights in the montage's electrode order."""
        names = [ch.get("ch_name") for ch in self.chs_info]
        if not all(isinstance(name, str) and name for name in names):
            raise ValueError(f"chs_info needs nonempty channel names, got {names}.")
        names = [name.upper() for name in names]
        if len(set(names)) != len(names):
            raise ValueError(
                f"chs_info needs unique nonempty channel names, got {names}."
            )
        xyz = extract_channel_locations_from_chs_info(self.chs_info, fill_missing=True)
        if xyz is None or not np.isfinite(xyz).all():
            raise ValueError(
                f"chs_info needs finite 3-D positions in metres, got {xyz}."
            )
        cm = xyz * 100  # MNE stores metres, LibEER computes distances in centimetres.
        squared = cdist(cm, cm, metric="sqeuclidean")
        graph = self.distance_scale / np.maximum(squared, self.distance_scale)
        pairs = self.global_pairs
        if pairs is None:
            pairs = tuple((a, b) for a, b in _GLOBAL_PAIRS if a in names and b in names)
        seen = set()
        for pair in pairs:
            if (
                not isinstance(pair, (tuple, list))
                or len(pair) != 2
                or any(
                    not isinstance(ch, str) or ch.upper() not in names for ch in pair
                )
            ):
                raise ValueError(
                    f"global_pairs needs two montage names per pair, got {pair}."
                )
            i, j = sorted(names.index(ch.upper()) for ch in pair)
            if i == j or (i, j) in seen:
                raise ValueError(
                    f"global_pairs needs distinct unordered edges, got {pair}."
                )
            seen.add((i, j))
            graph[j, i] -= 1
        self.edge_weight.copy_(torch.as_tensor(graph[np.tril_indices(len(names))]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ordered node features (batch, electrodes, features) to class logits."""
        # Reconstruct the signed adjacency (electrodes, electrodes).
        graph = self.edge_weight[self.edge_index]
        # Sum magnitudes per electrode so opposing edges cannot cancel.
        degree = graph.abs().sum(1)
        # Keep gradients finite for isolated electrodes with no incident weights.
        scale = degree.masked_fill(degree == 0, 1).rsqrt()
        # Normalize both endpoints (electrodes, electrodes).
        graph = scale[:, None] * graph * scale[None, :]
        for _ in range(self.n_steps):
            # Exchange features (batch, electrodes, features).
            x = graph @ x
        # Mix each electrode's features (batch, electrodes, n_filters).
        x = self.activation(self.projection(x))
        # Sum electrodes and regularize the window representation (batch, n_filters).
        x = self.dropout(x.sum(dim=1))
        # Class logits (batch, n_outputs).
        return self.final_layer(x)


# LibEER's SEED global pairs include all five DEAP pairs.
_GLOBAL_PAIRS = (
    ("FP1", "FP2"),
    ("AF3", "AF4"),
    ("F5", "F6"),
    ("FC5", "FC6"),
    ("C5", "C6"),
    ("CP5", "CP6"),
    ("P5", "P6"),
    ("PO5", "PO6"),
    ("O1", "O2"),
)
