# License: MIT (see NOTICE.txt)
# Adapted from XJTU-EEG/LibEER. Copyright (c) 2024 xjtu-eeg.
"""Channel and hidden-feature attention for EEG emotion recognition."""

from __future__ import annotations

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin


class ACRNN(EEGModuleMixin, nn.Module, license="mit"):
    r"""ACRNN from Tao et al. (2023) [acrnn2023]_.

    :bdg-success:`Convolution` :bdg-dark-line:`Channel` :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2.0

    LibEER's ACRNN [acrnnlibeer]_ classifies one EEG window at a time.
    It weights electrodes before convolution and hidden features before
    classification. Each LSTM layer receives a single step, even when
    pooling yields several positions. There is no state across windows.

    .. rubric:: Architecture Overview

    With C electrodes, T samples, F filters, H hidden features and P pooled
    positions, the default kernel and pool give P = 1 + (T - 119) // 10::

        EEG window and channel weighting       (batch, C, T)
        Joint spatial and temporal convolution (batch, F, T - 44)
        Max pooling and filter dropout         (batch, F, P)
        Flatten into one step                  (batch, F * P)
        Two stacked zero-state LSTM layers     (batch, H)
        Feature attention and dropout          (batch, H)
        Class logits                           (batch, n_outputs)

    .. rubric:: Macro Components

    - ``ACRNN.channel_attention``. **Operations.** Project temporal means
      through a tanh bottleneck and normalize by softmax. **Role.** Assign
      a window-specific weight to each electrode.
    - ``ACRNN.cnn``. **Operations.** Convolve across all channels, activate
      and max pool in time. **Role.** Detect local multichannel patterns.
    - ``ACRNN.gates``. **Operations.** For each layer, the previous hidden
      and cell states are zero, so only the input, candidate and output
      preactivations :math:`i, g, o` contribute to
      :math:`h = \sigma(o) \tanh(\sigma(i) \tanh(g))`. **Role.** Gate the
      pooled features and then the first layer's hidden representation.
    - ``ACRNN.attention``. **Operations.** Combine two projections of
      :math:`h` and score the result with an activated linear network
      :math:`s`. **Role.** Select features with
      :math:`h \odot \mathrm{softmax}(h \odot s)`.
    - ``ACRNN.final_layer``. **Operations.** Linearly project the attended
      features. **Role.** Return logits before LibEER's final softmax.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal. The default kernel and pool require at least 119 samples.
      LibEER's DEAP recipes use 128 or 384 samples at 128 Hz. Keep the
      sampling rate fixed because kernel widths are measured in samples.
    - Spatial. Keep electrode order and signal units consistent. LibEER
      standardizes the inputs before training. To evaluate on unseen
      participants, split by participant first. Fit the scaler on the
      training fold alone and reuse it unchanged for validation and test.
      The linked recipe includes validation data when fitting the scaler.
    - Spectral. Filters operate on time-domain samples without an explicit
      frequency transform.

    .. rubric:: Additional Mechanisms

    Folding the channel-spanning convolution into a 1D convolution preserves
    filter order. Each zero-state layer retains both LSTM biases but omits
    recurrent weights and the forget gate, whose contributions vanish.
    LibEER applies two independent dropout masks after feature attention.

    Parameters
    ----------
    attention_size : int, default=15
        Channel bottleneck width (``reduce``).
    n_filters : int, default=40
        Number of convolutional filters (``output_channel``).
    kernel_length : int, default=45
        Temporal width of each filter (``kernel_width``).
    pool_length : int, default=75
        Max pool width in samples (``pooling_width``).
    pool_stride : int, default=10
        Spacing of adjacent pooled positions (``pooling_stride``).
    hidden_size : int, default=64
        Width of both gated layers and feature attention (``hidden_dim``).
    drop_prob : float, default=0.5
        Probability of dropping a filter or an attended feature per mask.
    activation : type of nn.Module, default=nn.ELU
        Activation after convolution and before feature scoring.

    References
    ----------
    .. [acrnn2023] Tao, W., Li, C., Song, R., Cheng, J., Liu, Y., Wan, F.,
       & Chen, X. (2023). EEG-Based Emotion Recognition via Channel-Wise
       Attention and Self Attention. IEEE Transactions on Affective
       Computing, 14(1), 382–393. https://doi.org/10.1109/TAFFC.2020.3025777
    .. [acrnnlibeer] XJTU-EEG. LibEER
       `ACRNN <https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/ACRNN.py>`__
       and `training script <https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/ACRNN_train.py>`__.
    """

    _time_axis = "fixed"  # fixed: gates.0.projection.weight
    _channel_axis = "fixed"  # fixed: cnn.0.weight

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        attention_size: int = 15,
        n_filters: int = 40,
        kernel_length: int = 45,
        pool_length: int = 75,
        pool_stride: int = 10,
        hidden_size: int = 64,
        drop_prob: float = 0.5,
        activation: type[nn.Module] = nn.ELU,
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
            ("n_outputs", self.n_outputs),
            ("n_times", self.n_times),
            ("attention_size", attention_size),
            ("n_filters", n_filters),
            ("kernel_length", kernel_length),
            ("pool_length", pool_length),
            ("pool_stride", pool_stride),
            ("hidden_size", hidden_size),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value}.")
        minimum = kernel_length + pool_length - 1
        if self.n_times < minimum:
            raise ValueError(f"n_times must be at least {minimum}, got {self.n_times}.")
        if not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )

        self.channel_attention = nn.Sequential(
            nn.Linear(self.n_chans, attention_size),
            nn.Tanh(),
            nn.Linear(attention_size, self.n_chans),
            nn.Softmax(dim=-1),
        )
        self.cnn = nn.Sequential(
            nn.Conv1d(self.n_chans, n_filters, kernel_length),
            activation(),
            nn.MaxPool1d(pool_length, pool_stride),
            nn.Dropout1d(drop_prob),
        )
        n_positions = 1 + (self.n_times - minimum) // pool_stride
        self.gates = nn.Sequential(
            _ZeroStateLSTM(n_filters * n_positions, hidden_size),
            _ZeroStateLSTM(hidden_size, hidden_size),
        )
        self.direct = nn.Linear(hidden_size, hidden_size)
        self.vector = nn.Linear(hidden_size, hidden_size)
        self.context = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attention = nn.Sequential(
            activation(), nn.Linear(hidden_size, hidden_size)
        )
        self.dropout = nn.Sequential(nn.Dropout(drop_prob), nn.Dropout(drop_prob))
        self.final_layer = nn.Linear(hidden_size, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.normal_(self.direct.weight)
        nn.init.zeros_(self.direct.bias)
        nn.init.normal_(self.context.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Score temporal means for each electrode (batch, C).
        weights = self.channel_attention(x.mean(dim=-1))
        # Scale the complete electrode waveforms (batch, C, T).
        x = x * weights.unsqueeze(-1)
        # Pool local patterns and pack positions into one step (batch, F * P).
        x = self.cnn(x).flatten(1)
        # Extract the second layer's hidden features (batch, H).
        h = self.gates(x)
        # Combine direct and transformed hidden features (batch, H).
        features = self.direct(h) + self.context(self.vector(h))
        # Normalize scores over hidden features (batch, H).
        scores = (self.attention(features) * h).softmax(dim=-1)
        # Mask attended features independently twice (batch, H).
        x = self.dropout(scores * h)
        # Project to logits (batch, n_outputs).
        return self.final_layer(x)


class _ZeroStateLSTM(nn.Module):
    """Gate a single input (batch, in_features) into (batch, hidden_size)."""

    def __init__(self, in_features: int, hidden_size: int):
        super().__init__()
        self.projection = nn.Linear(in_features, 3 * hidden_size)
        self.recurrent_bias = nn.Parameter(torch.empty(3 * hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Use the LSTM initialization range for all three active gates.
        bound = (self.projection.out_features // 3) ** -0.5
        for parameter in self.parameters():
            nn.init.uniform_(parameter, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep both input and recurrent biases trainable (batch, 3 * H).
        gates = self.projection(x) + self.recurrent_bias
        # Separate input, candidate and output preactivations (batch, H) each.
        i, g, o = gates.chunk(3, dim=-1)
        # Write to the empty cell and expose its gated state (batch, H).
        return o.sigmoid() * (i.sigmoid() * g.tanh()).tanh()
