# License: MIT (see NOTICE.txt)
# Adapted from SCUT-IEL/STAnet. Copyright (c) 2023 SCUT-IEL.
"""Auditory spatial attention decoding from EEG."""

from __future__ import annotations

import math

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin


class STAnet(EEGModuleMixin, nn.Module, license="mit"):
    r"""STAnet from Su et al. (2022) [stanet2022]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    .. versionadded:: 2.2.0

    Decode the attended side from EEG alone. The authors' single-block
    configuration [stanetcode]_ uses 64 electrodes and 128 samples
    (one second at 128 Hz). A spatial gate weights each electrode at each
    time sample before a temporal attention layer mixes pooled observations.

    .. rubric:: Architecture Overview

    For C channels, T samples, S spatial filters, F temporal filters and
    P = T // pool_length pooled positions::

        Channel normalization                (batch, C, T)
        Pointwise spatial filters            (batch, T, C, S)
        Spatial gating                       (batch, T, C)
        Temporal filtering and pooling       (batch, P, F)
        Attention weights                    (batch, P, P)
        Weighted values                      (batch, P, F)
        Flatten and classify                 (batch, n_outputs)

    .. rubric:: Macro Components

    - ``STAnet.spatial_filters`` and ``STAnet.spatial_gate``.
      **Operations.** Apply the same affine filters to each scalar voltage,
      activate and take the maximum across filters. Project each resulting
      channel vector through a bottleneck. **Role.** Learn signed gains
      from the spatial pattern at each sample.
    - ``STAnet.temporal``. **Operations.** Convolve across all electrodes,
      apply tanh and max pool in time. **Role.** Extract local patterns and
      shorten the sequence before computing pairwise scores.
    - ``STAnet.key``, ``STAnet.query`` and ``STAnet.value``.
      **Operations.** Compute
      :math:`Y = \operatorname{softmax}_{\mathrm{rows}}
      (KQ^\top / \sqrt{T}) V`. Each column of the weight matrix sums to
      one. **Role.** Mix values across the decision window using the
      authors' normalization over keys.
    - ``STAnet.final_layer``. **Operations.** Linearly combine all pooled
      positions. **Role.** Produce one logit per class.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal. With default pooling, 128 samples yield 32 positions.
      Incomplete trailing pools are discarded. Keep the sampling rate fixed
      because widths are in samples.
    - Spatial. Preserve electrode order and signal units. Batch normalization
      uses one set of statistics per electrode.
    - Spectral. The convolution learns filters from time samples. The model
      takes no spectrogram or speech envelope.

    .. rubric:: Additional Mechanisms

    This implements the released ``sa_block_num=1`` configuration. A shared
    linear map implements the pointwise convolution. To recover the two
    independent sigmoid scores in the Keras model, use ``model(x).sigmoid()``.
    During training, PyTorch and Keras update the running variance using
    different variance estimators.

    Parameters
    ----------
    n_spatial_filters : int, default=10
        Pointwise filters before the maximum (``se_cnn_num``).
    spatial_hidden_size : int, default=8
        Width of the spatial bottleneck.
    n_filters : int, default=5
        Temporal filters and value width (``cnn_kernel_num``).
    kernel_length : int, default=5
        Temporal convolution width with same padding.
    pool_length : int, default=4
        Temporal pool width and stride (``cnn_block_len``).
    attention_size : int, default=50
        Width of the keys and queries (``sa_kq``).
    drop_prob : float, default=0.5
        Dropout probability before each dense projection (``ta_do_percent``).
    activation : type of nn.Module, default=nn.ELU
        Activation in the spatial gate and key and query projections.
    batch_norm_eps : float, default=0.001
        Stability term for electrode normalization.
    batch_norm_momentum : float, default=0.01
        Weight assigned to new statistics, equivalent to Keras momentum 0.99.

    References
    ----------
    .. [stanet2022] Su, E., Cai, S., Xie, L., Li, H., & Schultz, T. (2022).
       STAnet: A Spatiotemporal Attention Network for Decoding Auditory
       Spatial Attention From EEG. IEEE Transactions on Biomedical
       Engineering, 69(7), 2233–2242. https://doi.org/10.1109/TBME.2022.3140246
    .. [stanetcode] SCUT-IEL. `STAnet Keras implementation
       <https://github.com/SCUT-IEL/STAnet/blob/1d6dd30cee99e407b570dc134d34401c2c043aa9/model.py>`__.
    """

    _time_axis = "fixed"  # fixed: final_layer.weight
    _channel_axis = "fixed"  # fixed: temporal.0.weight

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_spatial_filters: int = 10,
        spatial_hidden_size: int = 8,
        n_filters: int = 5,
        kernel_length: int = 5,
        pool_length: int = 4,
        attention_size: int = 50,
        drop_prob: float = 0.5,
        activation: type[nn.Module] = nn.ELU,
        batch_norm_eps: float = 0.001,
        batch_norm_momentum: float = 0.01,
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
            ("n_spatial_filters", n_spatial_filters),
            ("spatial_hidden_size", spatial_hidden_size),
            ("n_filters", n_filters),
            ("kernel_length", kernel_length),
            ("pool_length", pool_length),
            ("attention_size", attention_size),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value}.")
        self._min_n_times = pool_length
        self._check_declared_n_times()
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )
        if not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")
        if not 0 <= batch_norm_momentum <= 1:
            raise ValueError(
                f"batch_norm_momentum must be in [0, 1], got {batch_norm_momentum}."
            )
        if not math.isfinite(batch_norm_eps) or batch_norm_eps <= 0:
            raise ValueError(
                f"batch_norm_eps must be finite and positive, got {batch_norm_eps}."
            )

        self.norm = nn.BatchNorm1d(
            self.n_chans, eps=batch_norm_eps, momentum=batch_norm_momentum
        )
        self.spatial_filters = nn.Linear(1, n_spatial_filters)
        self.activation = activation()
        self.spatial_gate = nn.Sequential(
            nn.Dropout(drop_prob),
            nn.Linear(self.n_chans, spatial_hidden_size),
            activation(),
            nn.Dropout(drop_prob),
            nn.Linear(spatial_hidden_size, self.n_chans),
            activation(),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(self.n_chans, n_filters, kernel_length, padding="same"),
            nn.Tanh(),
            nn.MaxPool1d(pool_length),
        )
        self.key = nn.Sequential(
            nn.Dropout(drop_prob), nn.Linear(n_filters, attention_size), activation()
        )
        self.query = nn.Sequential(
            nn.Dropout(drop_prob), nn.Linear(n_filters, attention_size), activation()
        )
        self.value = nn.Sequential(
            nn.Dropout(drop_prob), nn.Linear(n_filters, n_filters), nn.Tanh()
        )
        self.scale = math.sqrt(self.n_times)
        self.dropout = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(
            (self.n_times // pool_length) * n_filters, self.n_outputs
        )
        self._init_parameters()

    def _init_parameters(self) -> None:
        # Match Keras Glorot uniform initialization and zero biases.
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize electrodes and put channels last (batch, T, C).
        x = self.norm(x).transpose(1, 2)
        # Apply shared filters to each voltage (batch, T, C, S).
        features = self.activation(self.spatial_filters(x.unsqueeze(-1)))
        # Use the strongest filter response to predict signed gains (batch, T, C).
        gains = self.spatial_gate(features.max(dim=-1).values)
        # Convolve and pool gated EEG in time (batch, P, F).
        x = self.temporal((x * gains).transpose(1, 2)).transpose(1, 2)
        # Scale pairwise scores by the raw window length (batch, P, P).
        scores = (self.key(x) @ self.query(x).transpose(1, 2)) / self.scale
        # Normalize over keys, then mix values (batch, P, F).
        x = scores.softmax(dim=1) @ self.value(x)
        # Mask flattened features in time-major order (batch, P * F).
        x = self.dropout(x.flatten(1))
        # Return logits before the reference sigmoid (batch, n_outputs).
        return self.final_layer(x)
