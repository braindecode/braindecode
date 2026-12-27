# Adapted from https://github.com/tsy935/graphs4mer (b34dbd97), GRU branch.
# Copyright (c) 2022 Siyi Tang.
# License: MIT (see NOTICE.txt)

import math
from numbers import Integral, Real
from typing import Dict, Union

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin


class GraphS4merGRU(EEGModuleMixin, nn.Module, license="mit"):
    r"""GraphS4mer with a recurrent encoder from Tang et al. (2023) [graphs4mergru]_.

    :bdg-light:`Graph Neural Network` :bdg-secondary:`Recurrent` :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2

    This is the ``temporal_model="gru"`` option in the
    `authors' implementation <https://github.com/tsy935/graphs4mer/blob/b34dbd9704722b9a2b64235828837b8393469b91/model/graphs4mer.py>`_.
    It replaces the S4 encoder used for the published seizure benchmark
    with a shared, unidirectional GRU. The benchmark scores for S4 do
    not apply to this variant.

    .. rubric:: Architecture Overview

    Feed standardized time-domain EEG. The authors' seizure recipe uses
    60 seconds at 200 Hz, with 19 electrodes and six consecutive graphs.
    For B clips, C channels, T samples, G graphs and hidden width H::

        EEG                       (B, C, T)
        Recurrent states          (B*C, T, H)
        Interval means            (B*G, C, H)
        Electrode graphs          (B*G, C, C)
        Updated nodes             (B*G, C, H)
        Pooled features           (B, H)
        Clip logits               (B, n_outputs)

    .. rubric:: Macro Components

    - ``GraphS4merGRU.gru`` summarizes the history of each lead. Averaging
      states within intervals yields one node vector per lead and interval.
    - ``GraphS4merGRU.query`` and ``GraphS4merGRU.key`` estimate connectivity
      by scaled dot-product attention. A cosine nearest-neighbor graph
      supplies a second estimate. Both are symmetrized before mixing.
    - ``GraphS4merGRU.edge`` maps an edge weight to a vector. One graph
      isomorphism layer with edge features (GINE) [ginegru]_ aggregates
      rectified messages. ``GraphS4merGRU.update`` transforms the result.
    - ``GraphS4merGRU.final_layer`` classifies the temporal mean followed
      by the maximum over electrodes.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    The GRU runs continuously across interval boundaries. The spatial
    graph is computed separately for each clip and interval, without
    channel coordinates. Frequency information is implicit in the GRU
    states. No Fourier transform is applied.

    .. rubric:: Additional Mechanisms

    Each electrode counts itself first. For unit vectors we rank by
    squared distance to distinguish cosines close to one. Neighbors tied
    at the cutoff share the remaining weight equally. This avoids using
    channel order to break ties and can change edges relative to the
    reference implementation for equal or nearly equal similarities,
    particularly in float32 on long EEG clips.

    Edges below or equal to the threshold are removed. Unit self-loops
    are restored only for message passing. Dense tensor operations avoid
    a graph-library dependency and cost O(B G C² H) memory.

    With ``return_graph=True`` the model also returns three unweighted
    penalties computed before self-loop replacement. The seizure training
    script adds 0.05 times each penalty to the classification loss. The
    caller chooses whether to include them.

    Parameters
    ----------
    n_graphs : int, default=6
        Equal intervals per clip. The reference ``resolution`` is
        ``n_times // n_graphs`` samples.
    hidden_size : int, default=128
        Width of the recurrent and node representations.
    n_layers : int, default=4
        Stacked GRU layers (reference ``num_temporal_layers``).
    n_neighbors : int, default=2
        Cosine neighbors per node, including itself (reference ``K``).
    residual_weight : float, default=0.6
        Fraction of the cosine graph in the mixture.
    threshold : float, default=0.1
        Strict lower bound on retained edge weights.
    activation : type of nn.Module, default=nn.LeakyReLU
        Activation after the graph update.
    drop_prob : float, default=0.1
        Dropout between GRU layers and after the graph update.
    norm_eps : float, default=1e-6
        Positive floor for cosine norms and node degrees. Keeps empty
        neighborhoods finite.

    References
    ----------
    .. [graphs4mergru] Tang, S. et al. (2023). Modeling Multivariate
       Biosignals With Graph Neural Networks and Structured State Space
       Models. CHIL, PMLR 209, 50–71.
       https://proceedings.mlr.press/v209/tang23a.html
    .. [ginegru] Hu, W. et al. (2020). Strategies for Pre-training Graph
       Neural Networks. ICLR. https://arxiv.org/abs/1905.12265
    """

    _time_axis = "fixed"
    _channel_axis = "fixed"

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_graphs: int = 6,
        hidden_size: int = 128,
        n_layers: int = 4,
        n_neighbors: int = 2,
        residual_weight: float = 0.6,
        threshold: float = 0.1,
        activation: type[nn.Module] = nn.LeakyReLU,
        drop_prob: float = 0.1,
        norm_eps: float = 1e-6,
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
            ("n_chans", self.n_chans),
            ("n_times", self.n_times),
            ("n_outputs", self.n_outputs),
            ("n_graphs", n_graphs),
            ("hidden_size", hidden_size),
            ("n_layers", n_layers),
            ("n_neighbors", n_neighbors),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.n_times % n_graphs:
            raise ValueError(f"n_times={self.n_times} must be divisible by {n_graphs=}")
        if n_neighbors > self.n_chans:
            raise ValueError(f"{n_neighbors=} exceeds n_chans={self.n_chans}")
        for name, value in (
            ("drop_prob", drop_prob),
            ("residual_weight", residual_weight),
        ):
            if not isinstance(value, Real) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")
        if not isinstance(threshold, Real) or not 0 <= threshold < 1:
            raise ValueError(f"{threshold=} must be in [0, 1)")
        if (
            not isinstance(norm_eps, Real)
            or not math.isfinite(norm_eps)
            or norm_eps <= 0
        ):
            raise ValueError(f"{norm_eps=} must be finite and positive")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"{activation=} must be an nn.Module class")

        self.n_graphs = n_graphs
        self.resolution = self.n_times // n_graphs
        self.n_neighbors = n_neighbors
        self.residual_weight = residual_weight
        self.threshold = threshold
        self.norm_eps = norm_eps
        self.gru = nn.GRU(
            1,
            hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=drop_prob if n_layers > 1 else 0.0,
        )
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.scale = math.sqrt(hidden_size)
        self.register_buffer("self_loops", torch.eye(self.n_chans, dtype=torch.bool))
        self.edge = nn.Linear(1, hidden_size)
        self.eps = nn.Parameter(torch.zeros(1))
        self.update = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.final_layer = nn.Linear(hidden_size, self.n_outputs)

    def _init_parameters(self) -> None:
        nn.init.zeros_(self.eps)

    def forward(
        self, x: torch.Tensor, return_graph: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Classify EEG clips of shape ``(batch, channels, samples)``.

        With ``return_graph=True``, return ``logits``, pooled ``features``,
        symmetric ``attention`` and pruned ``adjacency`` of shape
        ``(batch, n_graphs, channels, channels)`` and scalar penalties
        ``feature_smoothing``, ``degree`` and ``sparse``.
        """
        batch, channels, samples = x.shape
        # Encode each electrode independently (B*C, T, H).
        states, _ = self.gru(x.reshape(batch * channels, samples, 1))
        # Average within intervals (B, C, G, H).
        means = states.reshape(
            batch, channels, self.n_graphs, self.resolution, -1
        ).mean(3)
        # Group electrodes by clip and interval (B*G, C, H).
        nodes = means.transpose(1, 2).reshape(batch * self.n_graphs, channels, -1)
        # Estimate and prune undirected connections (B*G, C, C).
        attention, adj = self._graph(nodes)
        # Every node also sends a unit-weight message to itself (B*G, C, C).
        weights = adj.masked_fill(self.self_loops, 1.0)
        # Add each projected edge to the sending node (B*G, C, C, H).
        messages = (nodes.unsqueeze(1) + self.edge(weights.unsqueeze(-1))).relu()
        # Remove absent edges even when the learned edge projection has bias.
        messages = messages.masked_fill(weights.unsqueeze(-1) == 0, 0.0)
        # GINE combines neighbors with a learnable root contribution (B*G, C, H).
        updated = self.update(messages.sum(2) + (1 + self.eps) * nodes)
        # Mean over intervals then max over electrodes (B, H).
        pooled = (
            updated.reshape(batch, self.n_graphs, channels, -1).mean(1).max(1).values
        )
        # Score the whole clip (B, n_outputs).
        logits = self.final_layer(pooled)
        if return_graph:
            out = _penalties(nodes, adj, self.norm_eps)
            out["logits"] = logits
            out["features"] = pooled
            out["attention"] = attention.reshape(
                batch, self.n_graphs, channels, channels
            )
            out["adjacency"] = adj.reshape(batch, self.n_graphs, channels, channels)
            return out
        return logits

    def _graph(self, nodes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Form two (B*G, C, C) edge matrices from (B*G, C, H) nodes."""
        # Normalize before computing cosine similarities (B*G, C, H).
        norm = torch.linalg.vector_norm(nodes, dim=-1, keepdim=True)
        unit = nodes / norm.clamp_min(self.norm_eps)
        # Keep the strongest nonnegative similarities (B*G, C, C).
        similarity = unit @ unit.transpose(1, 2)
        # Squared distance equals 2 - 2*cosine only for unit vectors.
        normalized = norm >= self.norm_eps
        ranked = -(unit.unsqueeze(2) - unit.unsqueeze(1)).square().sum(-1)
        ranked = torch.where(
            normalized & normalized.transpose(1, 2), ranked, 2 * (similarity - 1)
        )
        # Reserve the self-loop and divide remaining slots across cutoff ties.
        ranked = ranked.masked_fill(self.self_loops, 1.0)
        cutoff = ranked.topk(self.n_neighbors, dim=-1).values[..., -1:]
        better, tied = ranked > cutoff, ranked == cutoff
        share = (self.n_neighbors - better.sum(-1, keepdim=True)).to(nodes) / tied.sum(
            -1, keepdim=True
        ).clamp_min(1)
        nearest = similarity.clamp_min(0) * (better + tied * share)
        # Symmetrize before restoring unit self-similarity (B*G, C, C).
        nearest = ((nearest + nearest.transpose(1, 2)) * 0.5).masked_fill(
            self.self_loops, 1.0
        )
        # Learn row probabilities from the interval state (B*G, C, C).
        scores = self.query(nodes) @ self.key(nodes).transpose(1, 2)
        attention = (scores / self.scale).softmax(dim=-1)
        attention = (attention + attention.transpose(1, 2)) * 0.5
        # Mix the two graphs, retaining only edges above threshold (B*G, C, C).
        mixed = self.residual_weight * nearest + (1 - self.residual_weight) * attention
        return attention, mixed * (mixed > self.threshold)


def _penalties(
    nodes: torch.Tensor, adj: torch.Tensor, eps: float
) -> dict[str, torch.Tensor]:
    """Score (B*G, C, C) graphs before the message-passing self-loops."""
    _, channels, width = nodes.shape
    # Degrees and symmetric normalization (B*G, C) and (B*G, C, C).
    degree = adj.sum(-1).clamp_min(eps)
    inv = degree.rsqrt()
    normalized = inv.unsqueeze(2) * adj * inv.unsqueeze(1)
    # Apply the normalized Laplacian (B*G, C, H) and trace its quadratic form.
    diff = nodes - normalized @ nodes
    smoothing = (nodes * diff).sum((1, 2)).mean() / (channels * width) ** 2
    return {
        "feature_smoothing": smoothing,
        "degree": -degree.log().mean(),
        "sparse": adj.square().mean(),
    }
