# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#          Trung Le, Joel Ye (original STNDT and NDT)
#
# License: MIT
# Adapted from https://github.com/trungle93/STNDT at 92ffe21 (MIT).
# Copyright (c) 2022-2023 University of Washington. Developed in UW NeuroAI
# Lab by Trung Le.
"""Spatiotemporal Neural Data Transformer (STNDT) for binned spiking activity."""

from __future__ import annotations

import math

import torch
from pydantic import NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn

from braindecode._validation import Probability, check_divisible
from braindecode.functional import sinusoidal_positional_encoding
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import FeedForwardBlock


class STNDT(EEGModuleMixin, nn.Module, license="mit"):
    r"""Spatiotemporal Neural Data Transformer from Le and Shlizerman (2022) [le2022]_.

    :bdg-info:`Attention/Transformer`

    :Application: Neural population dynamics (spikes)
    :Modality: iEEG
    :Task: Prediction
    :Inputs: n_chans, n_outputs, n_times
    :Sampling rate: 200 Hz
    :Example: ``STNDT(n_chans=182, n_outputs=182, n_times=180, sfreq=200)``

    .. figure:: ../_static/model/stndt_arch.png
       :align: center
       :alt: STNDT architecture
       :width: 100%

       One STNDT layer: attention over the bins (blue), then a map of attention
       between the neurons (orange) that mixes them in each bin. Residuals and
       norms are not drawn. Original Braindecode illustration.

    .. versionadded:: 2.2

    STNDT infers the firing rates of a neural population from its binned spike
    counts. Each layer attends over time bins, as the Neural Data Transformer
    (NDT), then mixes the neurons with a second attention map, computed between
    the time courses of the neurons. It is trained by masked modeling and a
    contrastive loss; both belong to the training loop, not to the module. The
    implementation follows the authors' code (github.com/trungle93/STNDT, MIT).

    .. rubric:: Architecture Overview

    .. code-block:: text

        spike counts (batch, n_chans, n_times)
          -> bins: linear x sqrt(n_chans) + position      (batch, n_times, n_chans)
          -> neurons: linear x sqrt(n_times) + position   (batch, n_chans, n_times)
          -> n_layers layers, each:
               temporal attention and feed-forward        (batch, n_times, n_chans)
               attention map between neurons              (batch, n_chans, n_chans)
               map x bins, and feed-forward               (batch, n_times, n_chans)
          -> LayerNorm, dropout, linear readout           (batch, n_times, n_outputs)
          -> log firing rates                             (batch, n_outputs, n_times)

    .. rubric:: Macro Components

    ``STNDT.embedder``, ``STNDT.spatial_embedder``
        **Operations.** A linear map of each bin's population vector, and one of
        each neuron's time course.
        **Role.** Tokens of the two attentions, and the features that the
        contrastive loss compares.

    ``STNDT.layers``
        **Operations.** With :math:`Z` the output of a pre-norm transformer layer
        over bins, limited to a window around each bin, and :math:`S` the
        neurons' tokens (the spatial embedding in the first layer, :math:`Z^\top`
        of the previous layer in the others):

        .. math::

            A = \mathrm{softmax}(Q_S K_S^\top / \sqrt{T / h}), \qquad
            Z_{ST} = Z + (A\, \mathrm{LN}(Z)^\top)^\top

        averaged over the :math:`h` heads of :math:`A`, then a pre-norm
        feed-forward block.
        **Role.** Dynamics over time, then covariation between neurons.

    ``STNDT.final_layer``
        **Operations.** Dropout and a linear map to ``n_outputs`` log rates per bin.
        **Role.** Poisson rates, also of neurons and bins given as zeros.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** one token per bin, sinusoidal position, attention window.
    - **Spatial:** one token per neuron, sinusoidal position over the channel
      index, attention between all neurons.
    - **Spectral:** none.

    .. rubric:: Additional Mechanisms

    - Input requirements: spike counts per bin. Held-out neurons and future bins
      are channels and bins of zeros, and the output holds their predicted rates.
    - A forward hook on ``layers[i].spatial_attention`` receives the attention
      map; its column ``j`` is the weight that every neuron gives to neuron ``j``.
    - The contrastive loss of the authors' code compares the embeddings of two
      augmented views, not the output rates as the paper writes: with
      :func:`braindecode.training.info_nce` at temperature 0.07, the sum over the
      two embedders of ``info_nce(embed(view1).flatten(1), embed(view2).flatten(1))``.
    - The reference also holds value and output projections in its attention over
      neurons, whose output it does not use. They are left out here.

    Parameters
    ----------
    n_layers : int
        Number of layers (the reference's ``NUM_LAYERS``), 4 by default.
    n_heads : int
        Heads of both attentions (``NUM_HEADS``), 2 by default; must divide
        ``n_chans`` and ``n_times``.
    hidden_size : int
        Width of the feed-forward blocks (``HIDDEN_SIZE``), 128 by default.
    context_forward, context_backward : int or None
        Bins after and before its own that a bin attends to
        (``CONTEXT_FORWARD``, ``CONTEXT_BACKWARD``), 4 and 8 by default;
        ``None`` attends to all.
    init_range : float
        Half-width of the uniform initialization of the weights of ``embedder``
        and of the readout, 0.1 by default.
    activation : type[nn.Module]
        Feed-forward activation, :class:`torch.nn.ReLU` by default.
    drop_prob : float
        Dropout in the layers (``DROPOUT``), 0.1 by default. The map between
        neurons has none.
    drop_prob_embedding : float
        Dropout of the tokens (``DROPOUT_EMBEDDING``), 0.2 by default.
    drop_prob_rates : float
        Dropout before the readout (``DROPOUT_RATES``), 0.2 by default.

    References
    ----------
    .. [le2022] Le, T., & Shlizerman, E. (2022). STNDT: Modeling Neural
       Population Activity with Spatiotemporal Transformers. Advances in Neural
       Information Processing Systems, 35, 17926-17939. arXiv:2206.04727.
    """

    _time_axis = "fixed"  # fixed: spatial_embedder.weight, context_mask
    _channel_axis = "fixed"  # fixed: embedder.weight

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_layers: PositiveInt = 4,
        n_heads: PositiveInt = 2,
        hidden_size: PositiveInt = 128,
        context_forward: NonNegativeInt | None = 4,
        context_backward: NonNegativeInt | None = 8,
        init_range: PositiveFloat = 0.1,
        activation: type[nn.Module] = nn.ReLU,
        drop_prob: Probability = 0.1,
        drop_prob_embedding: Probability = 0.2,
        drop_prob_rates: Probability = 0.2,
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

        # the bins' tokens are n_chans wide, the neurons' tokens n_times
        check_divisible(n_chans=self.n_chans, n_heads=n_heads)
        check_divisible(n_times=self.n_times, n_heads=n_heads)

        self.embedder = nn.Linear(self.n_chans, self.n_chans)
        self.spatial_embedder = nn.Linear(self.n_times, self.n_times)
        self.register_buffer(
            "bin_position", _positions(self.n_times, self.n_chans), persistent=False
        )
        self.register_buffer(
            "neuron_position", _positions(self.n_chans, self.n_times), persistent=False
        )
        self.embedding_dropout = nn.Dropout(drop_prob_embedding)
        self.layers = nn.ModuleList(
            _SpatiotemporalLayer(
                n_chans=self.n_chans,
                n_times=self.n_times,
                n_heads=n_heads,
                hidden_size=hidden_size,
                activation=activation,
                drop_prob=drop_prob,
            )
            for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(self.n_chans)
        self.final_layer = nn.Sequential(
            nn.Dropout(drop_prob_rates), nn.Linear(self.n_chans, self.n_outputs)
        )

        # key j is hidden from query i unless i - backward <= j <= i + forward
        bins = torch.arange(self.n_times)
        offsets = bins[None] - bins[:, None]
        hidden = torch.zeros(self.n_times, self.n_times, dtype=torch.bool)
        if context_forward is not None:
            hidden |= offsets > context_forward
        if context_backward is not None:
            hidden |= -offsets > context_backward
        self.register_buffer("context_mask", hidden, persistent=False)

        self.init_range = init_range
        self._init_parameters()

    def _init_parameters(self) -> None:
        """The reference's initialization; every layer starts from the same weights."""
        for weight in (self.embedder.weight, self.final_layer[1].weight):
            nn.init.uniform_(weight, -self.init_range, self.init_range)
        nn.init.zeros_(self.final_layer[1].bias)
        first = self.layers[0]
        with torch.no_grad():
            # T-Fixup: 0.67 L^(-1/4), L = n_layers
            scale = 0.67 * len(self.layers) ** -0.25
            first.temporal.linear1.weight.mul_(scale)
            first.temporal.linear2.weight.mul_(scale)
            first.temporal.self_attn.out_proj.weight.mul_(scale)
        for projection in (
            first.spatial_attention.queries,
            first.spatial_attention.keys,
        ):
            # nn.MultiheadAttention: Xavier over its (3 n_times, n_times) q, k, v matrix
            bound = math.sqrt(6 / (4 * self.n_times))
            nn.init.uniform_(projection.weight, -bound, bound)
            nn.init.zeros_(projection.bias)
        for layer in self.layers[1:]:
            layer.load_state_dict(first.state_dict())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Log firing rates of the binned spike counts ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Spike counts, shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Log firing rates per bin, shape ``(batch, n_outputs, n_times)``.
        """
        # neurons: (batch, n_chans, n_times), one token per neuron
        neurons = self.spatial_embedder(x) * math.sqrt(self.n_times)
        neurons = self.embedding_dropout(neurons + self.neuron_position)
        # bins: (batch, n_times, n_chans), one token per time bin
        bins = self.embedder(x.transpose(1, 2)) * math.sqrt(self.n_chans)
        bins = self.embedding_dropout(bins + self.bin_position)
        for layer in self.layers:
            # bins: (batch, n_times, n_chans), attention over time, then neurons
            bins = layer(bins, neurons, self.context_mask)
            # neurons: (batch, n_chans, n_times), tokens of the next layer
            neurons = bins.transpose(1, 2)
        # rates: (batch, n_times, n_outputs), log rates
        rates = self.final_layer(self.norm(bins))
        return rates.transpose(1, 2)


def _positions(n_positions: int, dim: int) -> torch.Tensor:
    """Sinusoidal table ``(n_positions, dim)`` with the frequencies
    ``10000^(-2i / dim)`` for odd ``dim`` too, as the reference."""
    # the shared function takes the frequencies of the next even width
    base = 10000.0 ** ((dim + dim % 2) / dim)
    return sinusoidal_positional_encoding(n_positions, dim, base=base)


class _SpatiotemporalLayer(nn.Module):
    """One STNDT layer, ``(batch, n_times, n_chans)`` in and out.

    1. Pre-norm transformer layer over the time bins.
    2. Attention map ``(batch, n_chans, n_chans)`` from the neurons' tokens.
    3. The map mixes the neurons of the bins, with norm and residual.
    4. Pre-norm feed-forward block, with residual.
    """

    def __init__(
        self,
        n_chans: int,
        n_times: int,
        n_heads: int,
        hidden_size: int,
        activation: type[nn.Module],
        drop_prob: float,
    ) -> None:
        super().__init__()
        self.temporal = nn.TransformerEncoderLayer(
            n_chans,
            n_heads,
            dim_feedforward=hidden_size,
            dropout=drop_prob,
            activation=activation(),
            batch_first=True,
            norm_first=True,
        )
        self.spatial_attention = _SpatialAttentionMap(n_times, n_heads)
        self.spatial_norm = nn.LayerNorm(n_chans)
        self.spatial_dropout = nn.Dropout(drop_prob)
        self.feed_forward_norm = nn.LayerNorm(n_chans)
        self.feed_forward = FeedForwardBlock(
            n_chans,
            1,
            drop_prob,
            activation,
            hidden_features=hidden_size,
            output_drop_p=drop_prob,
        )

    def forward(
        self, bins: torch.Tensor, neurons: torch.Tensor, context_mask: torch.Tensor
    ) -> torch.Tensor:
        # bins: (batch, n_times, n_chans), attention over the window of each bin
        bins = self.temporal(bins, src_mask=context_mask)
        # weights: (batch, n_chans, n_chans), one row per attending neuron
        weights = self.spatial_attention(neurons)
        # mixed: (batch, n_times, n_chans), each neuron a weighted sum of neurons
        mixed = self.spatial_norm(bins) @ weights.transpose(1, 2)
        bins = bins + self.spatial_dropout(mixed)
        # bins: (batch, n_times, n_chans)
        return bins + self.feed_forward(self.feed_forward_norm(bins))


class _SpatialAttentionMap(nn.Module):
    """Attention weights between neurons, averaged over heads:
    ``(batch, n_chans, n_times) -> (batch, n_chans, n_chans)``. The shared
    attentions also hold value and output projections, never used here."""

    def __init__(self, n_times: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.norm = nn.LayerNorm(n_times)
        self.queries = nn.Linear(n_times, n_times)
        self.keys = nn.Linear(n_times, n_times)

    def forward(self, neurons: torch.Tensor) -> torch.Tensor:
        neurons = self.norm(neurons)
        # q, k: (batch, n_heads, n_chans, n_times / n_heads)
        q = self.queries(neurons).unflatten(-1, (self.n_heads, -1)).transpose(1, 2)
        k = self.keys(neurons).unflatten(-1, (self.n_heads, -1)).transpose(1, 2)
        # scores: (batch, n_heads, n_chans, n_chans)
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        # one map per window: (batch, n_chans, n_chans)
        return scores.softmax(dim=-1).mean(dim=1)
