# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#          Joel Ye, Chethan Pandarinath (original Neural Data Transformer)
#
# License: BSD (3-clause)
"""Neural Data Transformer (NDT) for binned spiking activity."""

from __future__ import annotations

import math

import torch
from pydantic import NonNegativeFloat, NonNegativeInt, PositiveInt
from torch import nn

from braindecode._validation import Probability, check_divisible
from braindecode.models.base import EEGModuleMixin


class NDT(EEGModuleMixin, nn.Module):
    r"""Neural Data Transformer from Ye and Pandarinath (2021) [ye2021]_.

    :bdg-info:`Attention/Transformer`

    :Application: Neural population dynamics (spikes)
    :Modality: Spikes
    :Task: Prediction
    :Sampling rate: 100 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``NDT(n_chans=192, n_outputs=192, n_times=70, sfreq=100)``

    .. figure:: ../_static/model/ndt_arch.png
       :align: center
       :alt: NDT architecture
       :width: 100%

       Sequential versus parallel population models: (a) binned spike counts
       mapped to inferred firing rates under a Poisson likelihood loss; (b) NDT
       replaces the sequential RNN encoder-decoder of LFADS with a stack of
       parallel Transformer layers; (c) observed single-trial spikes and
       NDT-inferred firing rates. Reproduced from Fig. 1 of [ye2021]_ (CC BY 4.0).

    .. versionadded:: 2.2

    The NDT infers the firing rates of a neural population from its binned
    spike counts with a non-recurrent transformer encoder, trained by masked
    modeling (the training loop, not the module, masks the input). The
    implementation follows the authors' ``NeuralDataTransformer``
    (github.com/snel-repo/neural-data-transformers, ``src/model.py``).

    .. rubric:: Architecture Overview

    .. code-block:: text

        spike counts (batch, n_chans, n_times)
          -> per-bin population vector, embedded       (batch, n_times, d_model)
          -> x sqrt(d_model) + position, dropout       (batch, n_times, d_model)
          -> n_layers transformer layers (local attention) and LayerNorm
          -> dropout, linear readout                   (batch, n_times, n_outputs)
          -> log firing rates                          (batch, n_outputs, n_times)

    with ``d_model = n_chans`` (``embed_dim=0``) or ``n_chans * embed_dim``.

    .. rubric:: Macro Components

    ``NDT.embedder``
        **Operations.** Identity on the counts (``embed_dim=0``), or a learned
        ``embed_dim``-vector per spike count, concatenated over channels.
        **Role.** Population state of each time bin.

    ``NDT.position``
        **Operations.** Learned (``learnable_position=True``) or sinusoidal
        position, added to the scaled embedding, then dropout.
        **Role.** Gives each bin its time.

    ``NDT.encoder``
        **Operations.** ``n_layers`` transformer layers (``pre_norm`` selects
        pre- or post-norm), each bin attending to the bins at most
        ``context_backward`` before and ``context_forward`` after it, then a
        LayerNorm.
        **Role.** Models the population dynamics without recurrence.

    ``NDT.final_layer``
        **Operations.** Dropout (``drop_prob_rates``) and a linear map to
        ``n_outputs`` log firing rates per bin.
        **Role.** Poisson rates, trained with a Poisson likelihood on the
        observed (or held-out) spike counts.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** one token per time bin; locality comes from the attention
      window, order from the position encoding.
    - **Spatial:** each token holds the whole population (all channels).
    - **Spectral:** none.

    .. rubric:: Additional Mechanisms

    - Input requirements: integer spike counts per bin (``embed_dim > 0``
      embeds counts up to ``max_spike_count``, larger counts are clipped).
    - ``fixup_init`` applies the T-Fixup scaling
      :math:`0.67 L^{-1/4}` to each layer's feed-forward and attention output
      weights. Like the reference, it leaves the value projection unscaled:
      the reference's ``self_attn.v_proj.weight`` key does not exist in
      PyTorch's fused ``in_proj_weight``.
    - The module does not mask: masked modeling, its zero and random
      replacements and its masked spans belong to the training loop.

    Parameters
    ----------
    embed_dim : int
        Width of the learned embedding of each channel's spike count; ``0``
        feeds the counts themselves (the reference's ``EMBED_DIM``).
    max_spike_count : int
        Largest embedded spike count; used when ``embed_dim > 0``. The
        embedding table has ``max_spike_count + 2`` entries, as the
        reference's (the extra index is its ``[MASK]`` token).
    n_layers : int
        Number of transformer layers (``NUM_LAYERS``).
    n_heads : int
        Attention heads (``NUM_HEADS``); must divide ``d_model``.
    hidden_size : int
        Width of each layer's feed-forward block (``HIDDEN_SIZE``).
    context_forward, context_backward : int or None
        Bins after and before its own that a bin attends to
        (``CONTEXT_FORWARD``, ``CONTEXT_BACKWARD``); ``None`` attends to all.
    learnable_position : bool
        Learned position embedding, else sinusoidal (``LEARNABLE_POSITION``).
    position_offset : bool
        Sinusoidal positions start at 1 instead of 0 (``POSITION.OFFSET``).
    pre_norm : bool
        Pre-norm layers, else post-norm (``PRE_NORM``).
    fixup_init : bool
        T-Fixup initialization (``FIXUP_INIT``).
    init_range : float
        Half-width of the uniform initialization of the count embedding and
        the readout weights.
    activation : type[nn.Module]
        Feed-forward activation (``ACTIVATION``).
    drop_prob : float
        Dropout in the attention and feed-forward blocks (``DROPOUT``).
    drop_prob_embedding : float
        Dropout after the position encoding (``DROPOUT_EMBEDDING``).
    drop_prob_rates : float
        Dropout before the readout (``DROPOUT_RATES``).

    References
    ----------
    .. [ye2021] Ye, J., & Pandarinath, C. (2021). Representation learning for
       neural population activity with Neural Data Transformers. Neurons,
       Behavior, Data analysis, and Theory, 5(3). arXiv:2108.01210.
    """

    _time_axis = "fixed"  # fixed: context_mask, one position per bin
    _channel_axis = "fixed"  # fixed: final_layer.1.weight

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        embed_dim: NonNegativeInt = 0,
        max_spike_count: PositiveInt = 20,
        n_layers: PositiveInt = 6,
        n_heads: PositiveInt = 2,
        hidden_size: PositiveInt = 128,
        context_forward: NonNegativeInt | None = 4,
        context_backward: NonNegativeInt | None = 8,
        learnable_position: bool = True,
        position_offset: bool = True,
        pre_norm: bool = True,
        fixup_init: bool = True,
        init_range: NonNegativeFloat = 0.1,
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

        # d_model = n_chans (counts) or n_chans * embed_dim (embedded counts)
        d_model = self.n_chans * max(embed_dim, 1)
        check_divisible(d_model=d_model, n_heads=n_heads)
        self.embed_dim = embed_dim
        self.max_spike_count = max_spike_count
        self.scale = math.sqrt(d_model)

        if embed_dim == 0:
            self.embedder: nn.Module = nn.Identity()
        else:
            self.embedder = nn.Embedding(max_spike_count + 2, embed_dim)
        self.position = _PositionEncoding(
            n_times=self.n_times,
            d_model=d_model,
            learnable=learnable_position,
            offset=position_offset,
            drop_prob=drop_prob_embedding,
        )
        layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward=hidden_size,
            dropout=drop_prob,
            activation=activation(),
            batch_first=True,
            norm_first=pre_norm,
        )
        self.encoder = nn.TransformerEncoder(
            layer, n_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.final_layer = nn.Sequential(
            nn.Dropout(drop_prob_rates), nn.Linear(d_model, self.n_outputs)
        )

        # key j is visible to query i iff i - back <= j <= i + forward
        offsets = torch.arange(self.n_times)[None] - torch.arange(self.n_times)[:, None]
        blocked = torch.zeros(self.n_times, self.n_times, dtype=torch.bool)
        if context_forward is not None:
            blocked |= offsets > context_forward
        if context_backward is not None:
            blocked |= -offsets > context_backward
        self.register_buffer("context_mask", blocked, persistent=False)
        self.init_range, self.fixup_init = init_range, fixup_init
        self._init_parameters()

    def _init_parameters(self) -> None:
        """The reference's ``init_weights``, then its per-layer T-Fixup."""
        if self.embed_dim > 0:
            nn.init.uniform_(self.embedder.weight, -self.init_range, self.init_range)
        nn.init.uniform_(self.final_layer[1].weight, -self.init_range, self.init_range)
        nn.init.zeros_(self.final_layer[1].bias)
        if self.fixup_init:
            # 0.67 L^(-1/4), L = n_layers
            gain = 0.67 * len(self.encoder.layers) ** (-1.0 / 4.0)
            with torch.no_grad():
                for block in self.encoder.layers:
                    block.linear1.weight.mul_(gain)
                    block.linear2.weight.mul_(gain)
                    block.self_attn.out_proj.weight.mul_(gain)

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
        # x: (batch, n_times, n_chans), one population vector per bin
        x = x.transpose(1, 2)
        if self.embed_dim > 0:
            # x: (batch, n_times, n_chans * embed_dim), each count embedded
            counts = x.round().long().clamp(0, self.max_spike_count)
            x = self.embedder(counts).flatten(start_dim=-2)
        # x: (batch, n_times, d_model), scaled tokens with their positions
        x = self.position(x * self.scale)
        # x: (batch, n_times, d_model), contextualized within the window
        x = self.encoder(x, mask=self.context_mask, is_causal=False)
        # x: (batch, n_times, n_outputs), log rates
        x = self.final_layer(x)
        return x.transpose(1, 2)


class _PositionEncoding(nn.Module):
    """Learned or sinusoidal position added to ``(batch, n_times, d_model)``
    tokens, then dropout; output of the same shape.

    Parameters
    ----------
    n_times : int
        Number of positions.
    d_model : int
        Token width (even for sinusoidal positions).
    learnable : bool
        Learned embedding, else fixed sinusoids.
    offset : bool
        Sinusoidal positions start at 1.
    drop_prob : float
        Dropout after the addition.
    """

    __constants__ = ["learnable"]  # TorchScript compiles the taken branch only

    def __init__(
        self,
        n_times: int,
        d_model: int,
        learnable: bool,
        offset: bool,
        drop_prob: float,
    ):
        super().__init__()
        self.dropout = nn.Dropout(drop_prob)
        self.learnable = learnable
        if learnable:
            self.embedding = nn.Embedding(n_times, d_model)
            self.register_buffer("index", torch.arange(n_times), persistent=False)
        else:
            if d_model % 2:
                raise ValueError(
                    f"sinusoidal positions need an even d_model, got {d_model}."
                )
            position = torch.arange(n_times, dtype=torch.float).unsqueeze(1) + float(
                offset
            )
            div_term = torch.exp(
                torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
            )
            table = torch.zeros(n_times, d_model)
            table[:, 0::2] = torch.sin(position * div_term)
            table[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("table", table, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_times, d_model) + (n_times, d_model) positions
        if self.learnable:
            position = self.embedding(self.index)
        else:
            position = self.table
        return self.dropout(x + position)
