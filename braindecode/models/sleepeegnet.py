# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""SleepEEGNet: dual-scale CNN + BiLSTM + Bahdanau attention sleep stager."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import NonNegativeFloat, PositiveInt
from torch import Tensor, nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Probability, Sizes, check_same_length


class SleepEEGNet(EEGModuleMixin, nn.Module):
    r"""SleepEEGNet from Mousavi et al (2019) [mousavi2019]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent` :bdg-info:`Attention/Transformer`

    :Application: Sleep Staging
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 100 Hz
    :Inputs: n_chans, n_outputs
    :Example: ``SleepEEGNet(n_chans=22, n_outputs=4, n_times=3000, sfreq=100.0)``

    .. versionadded:: 2.2

    SleepEEGNet is a hybrid convolutional and sequence-to-sequence attention
    architecture for automated sleep stage scoring (W, N1, N2, N3, REM) from
    raw 30-s EEG epochs at 100 Hz. This class is an independent clean-room
    PyTorch implementation of the architecture and equations in [mousavi2019]_.

    .. figure:: ../_static/model/sleepeegnet_arch.png
       :align: center
       :alt: SleepEEGNet Architecture
       :width: 720px

       SleepEEGNet architecture: (a) dual-scale 1-D representation CNN with
       TensorFlow-style ``'same'`` padding extracting fine temporal tokens and
       coarse frequency tokens, and (b) two-layer bidirectional LSTM encoder
       paired with a start-of-decoding (``<SOD>``) stacked LSTMCell decoder
       and Bahdanau additive attention.

    .. rubric:: Architecture Overview

    Two parallel 1-D convolutional branches extract multi-resolution temporal
    and spectral tokens from each EEG window, a stacked bidirectional LSTM
    contextualizes the concatenated token sequence in both directions, and a
    stacked LSTM decoder with Bahdanau additive attention aggregates the
    encoder trajectory into sleep-stage logits::

        x (B, C, T)
          -> small_branch (k=50/s=6 -> pool 8 -> drop -> 3x k=8 -> pool 4) -> (B, F, L_s)
          -> large_branch (k=400/s=50 -> pool 4 -> drop -> 3x k=6 -> pool 2) -> (B, F, L_l)
          -> concat along token axis + feature_dropout -> transpose -> (B, S, F)
          -> encoder (n_layers BiLSTM, hidden H per direction) -> e (B, S, 2H), (h_n, c_n)
          -> decoder (<SOD> token -> n_layers LSTMCell + Bahdanau attention) -> h_tilde (B, A)
          -> final_layer Linear(A -> n_outputs) -> (B, n_outputs)

    where ``B`` is the batch size, ``C = n_chans``, ``T = n_times``,
    ``F = small_filters[-1] = large_filters[-1]`` (128 by default),
    ``S = L_s + L_l`` (``16 + 8 = 24`` tokens for ``T = 3000``, preserving all
    ``24 * 128 = 3072`` representation values of ``build_firstPart_model``),
    ``H = bilstm_hidden_size`` (128 by default, ``2H = 256``), and
    ``A = attention_dim`` (64 by default).

    .. rubric:: Macro Components

    - ``SleepEEGNet.small_branch`` **Small-Filter Temporal CNN**
        - *Operations.* TensorFlow-equivalent ``'same'``-padded strided
          1-D convolution (``kernel_size=50``, ``stride=6``, ``64`` filters) +
          activation -> ``'same'``-padded max pooling (``8``, ``stride=8``) ->
          dropout -> three length-preserving ``'same'``-padded 1-D convolutions
          (``kernel_size=8``, ``128`` filters each) + activation ->
          ``'same'``-padded max pooling (``4``, ``stride=4``). Unlike
          :class:`~braindecode.models.DeepSleepNet`, convolutions carry biases
          and omit batch normalization, matching [mousavi2019]_.
        - *Role.* Captures fine-grained transient events (spindles, K-complexes)
          with filter width :math:`\approx F_s / 2` at 100 Hz.

    - ``SleepEEGNet.large_branch`` **Large-Filter Spectral CNN**
        - *Operations.* TensorFlow-equivalent ``'same'``-padded strided
          1-D convolution (``kernel_size=400``, ``stride=50``, ``64`` filters) +
          activation -> ``'same'``-padded max pooling (``4``, ``stride=4``) ->
          dropout -> three length-preserving ``'same'``-padded 1-D convolutions
          (``kernel_size=6``, ``128`` filters each) + activation ->
          ``'same'``-padded max pooling (``2``, ``stride=2``).
        - *Role.* Captures dominant low-frequency rhythms (delta, theta, alpha)
          over 4-s (:math:`4 F_s`) windows.

    - ``SleepEEGNet.feature_dropout`` **Concatenated Representation Dropout**
        - *Operations.* :class:`torch.nn.Dropout` with rate ``drop_prob`` on
          the concatenated multi-scale token sequence ``(B, F, L_s + L_l)``.
        - *Role.* Regularizes the joint time-frequency representation before
          recurrent encoding, matching the post-concatenation dropout in Fig. 2
          of [mousavi2019]_.

    - ``SleepEEGNet.encoder`` **Bidirectional LSTM Sequence Encoder**
        - *Operations.* ``n_layers`` stacked bidirectional :class:`torch.nn.LSTM`
          layers of width ``H = bilstm_hidden_size`` per direction, mapping
          ``(B, S, F) -> (B, S, 2H)`` and returning per-layer forward/backward
          terminal states :math:`(\vec{h}_S^{(\ell)}, \overleftarrow{h}_1^{(\ell)})`
          and :math:`(\vec{c}_S^{(\ell)}, \overleftarrow{c}_1^{(\ell)})` (Eqs. 1--3
          of [mousavi2019]_).
        - *Role.* Contextualizes every fine-temporal and coarse-spectral token
          with both past and future evidence across the representation sequence.

    - ``SleepEEGNet.decoder`` **<SOD>-Seeded LSTMCell + Bahdanau Attention Decoder**
        - *Operations.* Initializes ``n_layers`` stacked :class:`torch.nn.LSTMCell`
          states of width ``2H`` by concatenating each encoder layer's forward
          and backward final states, steps once on a learned start-of-decoding
          vector :math:`u_{\mathrm{SOD}} \in \mathbb{R}^{d_{\mathrm{emb}}}` to
          obtain top decoder hidden state :math:`s_1 \in \mathbb{R}^{2H}`,
          computes Bahdanau additive attention (Eqs. 4--6 of [mousavi2019]_)

          .. math::

              f(s_1, e_i) &= \tanh(W_d s_1 + W_e e_i) \in \mathbb{R}^{A}, \\
              \alpha_i &= \frac{\exp(v^\top f(s_1, e_i))}
                               {\sum_{j=1}^{S} \exp(v^\top f(s_1, e_j))},
              \qquad c_1 = \sum_{i=1}^{S} \alpha_i e_i \in \mathbb{R}^{2H},

          and fuses decoder state and context via
          :math:`\tilde{h}_1 = \tanh(W_c [s_1 ; c_1]) \in \mathbb{R}^{A}`.
        - *Role.* Selects the most informative temporal and spectral regions of
          the encoded window rather than relying solely on the terminal hidden
          state.

    - ``SleepEEGNet.final_layer`` **Linear Classification Head**
        - *Operations.* :class:`torch.nn.Linear` from ``attention_dim`` to
          ``n_outputs`` returning raw unnormalized logits.
        - *Role.* Maps the attentional representation to per-stage scores.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** The small-filter branch (:math:`k = 50`, stride 6) resolves
      sub-second waveform morphology; the bidirectional LSTM and Bahdanau
      attention integrate temporal transitions across all pooled tokens.
    - **Spatial:** Both first-layer 1-D convolutions mix all ``n_chans`` input
      channels jointly (``n_chans = 1`` for single-channel Fpz-Cz or Pz-Oz in
      [mousavi2019]_, and any fixed ``n_chans >= 1`` in Braindecode).
    - **Spectral:** The large-filter branch (:math:`k = 400`, stride 50) acts
      as a learned 4-s filter bank over sleep rhythm bands at 100 Hz.

    .. rubric:: Additional Mechanisms

    - **Single-window scoring in Braindecode:** As in
      :class:`~braindecode.models.DeepSleepNet`, Braindecode estimators pass
      individual windows ``(B, C, T)`` and expect ``(B, n_outputs)``. Rather
      than collapsing an epoch into a single ``3072``-wide vector (which would
      reduce attention to a 1-element softmax with identically zero attention
      gradients), ``SleepEEGNet`` preserves the ``S = L_s + L_l`` multi-scale
      CNN tokens of width ``F = 128`` (the exact ``24 * 128 = 3072`` features
      at ``T = 3000``) as the BiLSTM + Bahdanau attention sequence and decodes
      one stage prediction from ``<SOD>`` without teacher-forced target labels.
    - **TensorFlow-equivalent ``'same'`` padding:** Every strided convolution
      and max pooling pads symmetrically/right to output length
      :math:`\lceil L / s \rceil` (using :math:`-\infty` padding for max
      pooling so boundary maxima never clamp negative activations to zero),
      allowing any window length ``n_times >= max(small_first_kernel_size,
      large_first_kernel_size)`` in closed form without dummy forwards.
    - **Input preprocessing:** [mousavi2019]_ standardizes each 30-s epoch at
      100 Hz to zero mean and unit variance outside the model; no internal
      signal normalization or class-imbalance SMOTE/MFE loss is embedded here.

    Parameters
    ----------
    small_filters : sequence of int, default=(64, 128, 128, 128)
        Output channels of each convolutional layer in the small-filter branch
        (first strided layer followed by ``len(small_filters) - 1`` deep layers).
    small_first_kernel_size : int, default=50
        Kernel size of the first convolution in the small-filter branch
        (0.5 s at 100 Hz in [mousavi2019]_).
    small_first_stride : int, default=6
        Stride of the first convolution in the small-filter branch.
    small_deep_kernel_size : int, default=8
        Kernel size shared by the deeper convolutions of the small-filter branch.
    small_pool_sizes : sequence of int, default=(8, 4)
        Two max-pooling kernel sizes (after the first and last convolutions)
        of the small-filter branch.
    small_pool_strides : sequence of int, default=(8, 4)
        Two max-pooling strides of the small-filter branch.
    large_filters : sequence of int, default=(64, 128, 128, 128)
        Output channels of each convolutional layer in the large-filter branch;
        ``large_filters[-1]`` must equal ``small_filters[-1]``.
    large_first_kernel_size : int, default=400
        Kernel size of the first convolution in the large-filter branch
        (4 s at 100 Hz in [mousavi2019]_).
    large_first_stride : int, default=50
        Stride of the first convolution in the large-filter branch
        (0.5 s at 100 Hz in [mousavi2019]_).
    large_deep_kernel_size : int, default=6
        Kernel size shared by the deeper convolutions of the large-filter branch.
    large_pool_sizes : sequence of int, default=(4, 2)
        Two max-pooling kernel sizes (after the first and last convolutions)
        of the large-filter branch.
    large_pool_strides : sequence of int, default=(4, 2)
        Two max-pooling strides of the large-filter branch.
    bilstm_hidden_size : int, default=128
        Per-direction hidden size of the bidirectional LSTM encoder
        (``num_units`` in the reference); encoder outputs and decoder states
        have width ``2 * bilstm_hidden_size``.
    n_layers : int, default=2
        Number of stacked recurrent layers in the encoder BiLSTM and decoder
        ``LSTMCell`` stack (``lstm_layers`` in the reference).
    attention_dim : int, default=64
        Hidden width of the Bahdanau additive alignment network and attentional
        context projection (``attention_size`` in the reference).
    embed_dim : int, default=10
        Dimension of the learned ``<SOD>`` start-of-decoding vector fed to the
        first decoder layer (``embed_size`` in the reference).
    sod_init_bound : float, default=1.0
        Half-width of the uniform initialization ``[-sod_init_bound,
        sod_init_bound]`` for the ``<SOD>`` token.
    drop_prob : float, default=0.5
        Dropout probability after the first pooling layer of each CNN branch
        and after concatenating the two branches (``1 - keep_prob_`` in the
        reference).
    rnn_drop_prob : float, default=0.0
        Inter-layer dropout probability inside the encoder BiLSTM when
        ``n_layers > 1``.
    activation : type[nn.Module], default=nn.ReLU
        Activation class applied after every convolutional layer in both CNN
        branches.

    References
    ----------
    .. [mousavi2019] Mousavi, S., Afghah, F., & Acharya, U. R. (2019).
       SleepEEGNet: Automated sleep stage scoring with sequence to sequence
       deep learning approach. PLOS ONE, 14(5), e0216456.
       https://doi.org/10.1371/journal.pone.0216456
    """

    _time_axis = "free"
    _channel_axis = "fixed"  # fixed: small_branch.conv1.conv.weight

    def __init__(
        self,
        # braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # model-specific parameters
        small_filters: Sizes = (64, 128, 128, 128),
        small_first_kernel_size: PositiveInt = 50,
        small_first_stride: PositiveInt = 6,
        small_deep_kernel_size: PositiveInt = 8,
        small_pool_sizes: Sizes = (8, 4),
        small_pool_strides: Sizes = (8, 4),
        large_filters: Sizes = (64, 128, 128, 128),
        large_first_kernel_size: PositiveInt = 400,
        large_first_stride: PositiveInt = 50,
        large_deep_kernel_size: PositiveInt = 6,
        large_pool_sizes: Sizes = (4, 2),
        large_pool_strides: Sizes = (4, 2),
        bilstm_hidden_size: PositiveInt = 128,
        n_layers: PositiveInt = 2,
        attention_dim: PositiveInt = 64,
        embed_dim: PositiveInt = 10,
        sod_init_bound: NonNegativeFloat = 1.0,
        drop_prob: Probability = 0.5,
        rnn_drop_prob: Probability = 0.0,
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

        check_same_length(
            small_pool_sizes=small_pool_sizes,
            small_pool_strides=small_pool_strides,
        )
        check_same_length(
            large_pool_sizes=large_pool_sizes,
            large_pool_strides=large_pool_strides,
        )
        if len(small_pool_sizes) != 2:
            raise ValueError(
                "small_pool_sizes must contain 2 pooling stages (after the first "
                f"and last convolutions), got {len(small_pool_sizes)}."
            )
        if len(large_pool_sizes) != 2:
            raise ValueError(
                "large_pool_sizes must contain 2 pooling stages (after the first "
                f"and last convolutions), got {len(large_pool_sizes)}."
            )
        if small_filters[-1] != large_filters[-1]:
            raise ValueError(
                f"small_filters[-1] ({small_filters[-1]}) must equal "
                f"large_filters[-1] ({large_filters[-1]}) so the two CNN "
                "branches share the token feature width."
            )

        self.small_filters = tuple(small_filters)
        self.large_filters = tuple(large_filters)
        self.small_first_kernel_size = small_first_kernel_size
        self.small_first_stride = small_first_stride
        self.small_deep_kernel_size = small_deep_kernel_size
        self.small_pool_sizes = tuple(small_pool_sizes)
        self.small_pool_strides = tuple(small_pool_strides)
        self.large_first_kernel_size = large_first_kernel_size
        self.large_first_stride = large_first_stride
        self.large_deep_kernel_size = large_deep_kernel_size
        self.large_pool_sizes = tuple(large_pool_sizes)
        self.large_pool_strides = tuple(large_pool_strides)
        self.bilstm_hidden_size = bilstm_hidden_size
        self.n_layers = n_layers
        self.attention_dim = attention_dim
        self.embed_dim = embed_dim
        self.sod_init_bound = sod_init_bound
        self.drop_prob = drop_prob
        self.rnn_drop_prob = rnn_drop_prob
        self.activation = activation

        # Require at least one full first-layer kernel span on both branches.
        self._min_n_times = max(small_first_kernel_size, large_first_kernel_size)

        self.small_branch = _CNNBranch(
            in_chans=self.n_chans,
            filters=self.small_filters,
            first_kernel_size=small_first_kernel_size,
            first_stride=small_first_stride,
            deep_kernel_size=small_deep_kernel_size,
            pool_sizes=self.small_pool_sizes,
            pool_strides=self.small_pool_strides,
            drop_prob=drop_prob,
            activation=activation,
        )
        self.large_branch = _CNNBranch(
            in_chans=self.n_chans,
            filters=self.large_filters,
            first_kernel_size=large_first_kernel_size,
            first_stride=large_first_stride,
            deep_kernel_size=large_deep_kernel_size,
            pool_sizes=self.large_pool_sizes,
            pool_strides=self.large_pool_strides,
            drop_prob=drop_prob,
            activation=activation,
        )
        self.feature_dropout = nn.Dropout(drop_prob)

        cnn_out_dim = self.small_filters[-1]
        self.encoder = nn.LSTM(
            input_size=cnn_out_dim,
            hidden_size=bilstm_hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=rnn_drop_prob if n_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.decoder = _BahdanauDecoder(
            hidden_size=bilstm_hidden_size,
            n_layers=n_layers,
            attention_dim=attention_dim,
            embed_dim=embed_dim,
        )
        self.final_layer = nn.Linear(attention_dim, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Initialize the learned ``<SOD>`` decoder token uniformly."""
        nn.init.uniform_(
            self.decoder.sod_embedding,
            -self.sod_init_bound,
            self.sod_init_bound,
        )

    def _cnn_sequence_length(self, n_times: int) -> int:
        """Closed-form token count ``L_small + L_large`` for input length ``n_times``."""
        small_len = _branch_sequence_length(
            n_times,
            self.small_first_stride,
            self.small_pool_strides[0],
            self.small_pool_strides[1],
        )
        large_len = _branch_sequence_length(
            n_times,
            self.large_first_stride,
            self.large_pool_strides[0],
            self.large_pool_strides[1],
        )
        return small_len + large_len

    def forward(self, x: Tensor) -> Tensor:
        """Score a batch of EEG windows.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG windows of shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Unnormalized stage logits of shape ``(batch, n_outputs)``.
        """
        # Fine temporal branch: (batch, n_chans, n_times) -> (batch, F, L_small)
        x_small = self.small_branch(x)
        # Coarse frequency branch: (batch, n_chans, n_times) -> (batch, F, L_large)
        x_large = self.large_branch(x)
        # Concatenate multi-scale tokens along time and apply dropout: (batch, F, S)
        tokens = self.feature_dropout(torch.cat((x_small, x_large), dim=-1))
        # Contiguous token-first layout for the BiLSTM: (batch, S, F)
        tokens = tokens.transpose(1, 2).contiguous()
        # Bidirectional LSTM encoding: (batch, S, 2H) and states (2 * n_layers, batch, H)
        encoder_outputs, (h_n, c_n) = self.encoder(tokens)
        # Single-step <SOD> LSTMCell + Bahdanau additive attention: (batch, attention_dim)
        attn_features = self.decoder(encoder_outputs, h_n, c_n)
        # Classification head: (batch, n_outputs)
        return self.final_layer(attn_features)


def _ceil_div(length: int, stride: int) -> int:
    """Closed-form ``ceil(length / stride)`` output length of TF ``'same'`` striding."""
    return (length + stride - 1) // stride


def _branch_sequence_length(
    n_times: int,
    first_stride: int,
    pool1_stride: int,
    pool2_stride: int,
) -> int:
    """Closed-form output length of one ``_CNNBranch`` (deep convs have stride 1)."""
    return _ceil_div(
        _ceil_div(_ceil_div(n_times, first_stride), pool1_stride), pool2_stride
    )


class _SamePadConv1d(nn.Module):
    """1-D convolution with TensorFlow-equivalent ``'same'`` zero-padding.

    Steps: compute ``out_len = ceil(L / stride)`` and total padding
    ``max((out_len - 1) * stride + kernel_size - L, 0)``, split symmetrically
    with the extra sample on the right (``pad_left = total // 2``,
    ``pad_right = total - pad_left``), pad with zeros, and apply ``nn.Conv1d``.
    Maps ``(batch, in_chans, L)`` to ``(batch, out_chans, ceil(L / stride))``.
    """

    def __init__(
        self,
        in_chans: int,
        out_chans: int,
        kernel_size: int,
        stride: int,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.conv = nn.Conv1d(
            in_channels=in_chans,
            out_channels=out_chans,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            bias=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        length = x.shape[-1]
        out_len = (length + self.stride - 1) // self.stride
        pad_total = max((out_len - 1) * self.stride + self.kernel_size - length, 0)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        # TF 'same' zero-padding: (batch, in_chans, length + pad_total)
        x = F.pad(x, (pad_left, pad_right))
        # Strided convolution: (batch, out_chans, ceil(length / stride))
        return self.conv(x)


class _SamePadMaxPool1d(nn.Module):
    """1-D max pooling with TensorFlow-equivalent ``'same'`` boundary handling.

    Steps: compute ``out_len = ceil(L / stride)`` and symmetric/right padding
    ``(pad_left, pad_right)``, pad with ``-inf`` so padded positions never
    override negative activations, and apply ``nn.MaxPool1d``.
    Maps ``(batch, chans, L)`` to ``(batch, chans, ceil(L / stride))``.
    """

    def __init__(self, kernel_size: int, stride: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.pool = nn.MaxPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        length = x.shape[-1]
        out_len = (length + self.stride - 1) // self.stride
        pad_total = max((out_len - 1) * self.stride + self.kernel_size - length, 0)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        # Pad with -inf so padded slots cannot win the max: (batch, chans, length + pad_total)
        x = F.pad(x, (pad_left, pad_right), value=float("-inf"))
        # Max-pool over time: (batch, chans, ceil(length / stride))
        return self.pool(x)


class _CNNBranch(nn.Module):
    """Single scale branch of SleepEEGNet's representation CNN (Fig. 2 of [mousavi2019]_).

    Steps: strided TF-``'same'`` ``Conv1d`` + activation -> TF-``'same'``
    ``MaxPool1d`` -> ``Dropout`` -> ``len(filters) - 1`` unit-stride
    TF-``'same'`` ``Conv1d`` + activation layers -> TF-``'same'`` ``MaxPool1d``.
    Maps ``(batch, in_chans, n_times)`` to ``(batch, filters[-1], L_branch)``.
    """

    def __init__(
        self,
        in_chans: int,
        filters: tuple[int, ...],
        first_kernel_size: int,
        first_stride: int,
        deep_kernel_size: int,
        pool_sizes: tuple[int, ...],
        pool_strides: tuple[int, ...],
        drop_prob: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            _SamePadConv1d(in_chans, filters[0], first_kernel_size, first_stride),
            activation(),
        )
        self.pool1 = _SamePadMaxPool1d(pool_sizes[0], pool_strides[0])
        self.dropout = nn.Dropout(drop_prob)

        deep_layers: list[nn.Module] = []
        prev_chans = filters[0]
        for out_chans in filters[1:]:
            deep_layers.extend(
                [
                    _SamePadConv1d(prev_chans, out_chans, deep_kernel_size, 1),
                    activation(),
                ]
            )
            prev_chans = out_chans
        self.deep_convs = nn.Sequential(*deep_layers)
        self.pool2 = _SamePadMaxPool1d(pool_sizes[1], pool_strides[1])

    def forward(self, x: Tensor) -> Tensor:
        # First strided conv + activation: (batch, filters[0], ceil(T / first_stride))
        x = self.conv1(x)
        # First max-pool + dropout: (batch, filters[0], L_1)
        x = self.dropout(self.pool1(x))
        # Stack of unit-stride deep convs: (batch, filters[-1], L_1)
        x = self.deep_convs(x)
        # Final max-pool: (batch, filters[-1], L_branch)
        return self.pool2(x)


class _BahdanauDecoder(nn.Module):
    """``<SOD>``-seeded stacked ``LSTMCell`` decoder with Bahdanau additive attention.

    Steps:
    1. Reshape encoder terminal states ``(2 * n_layers, batch, H)`` into
       per-layer bidirectional states ``(n_layers, batch, 2H)`` by concatenating
       forward and backward directions.
    2. Expand the learned ``<SOD>`` embedding to ``(batch, embed_dim)`` and step
       through ``n_layers`` stacked ``nn.LSTMCell`` modules of width ``2H`` to
       produce top decoder hidden state ``s_1`` of shape ``(batch, 2H)``.
    3. Compute Bahdanau additive alignment scores
       ``v^T tanh(W_d s_1 + W_e e_i)`` over encoder states ``e_i``, normalize
       with ``softmax`` along the sequence axis ``S``, and form context vector
       ``c_1 = sum_i alpha_i e_i`` of shape ``(batch, 2H)`` (Eqs. 4--6).
    4. Project concatenated ``[s_1 ; c_1]`` through ``tanh(W_c [s_1 ; c_1])``
       to ``(batch, attention_dim)``.
    """

    def __init__(
        self,
        hidden_size: int,
        n_layers: int,
        attention_dim: int,
        embed_dim: int,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        dec_width = 2 * hidden_size

        self.sod_embedding = nn.Parameter(torch.empty(embed_dim))
        self.cells = nn.ModuleList(
            [
                nn.LSTMCell(embed_dim if idx == 0 else dec_width, dec_width)
                for idx in range(n_layers)
            ]
        )
        self.query_proj = nn.Linear(dec_width, attention_dim, bias=False)
        self.memory_proj = nn.Linear(dec_width, attention_dim, bias=False)
        self.score_proj = nn.Linear(attention_dim, 1, bias=False)
        self.context_proj = nn.Linear(2 * dec_width, attention_dim, bias=False)

    def forward(
        self,
        encoder_outputs: Tensor,
        h_n: Tensor,
        c_n: Tensor,
    ) -> Tensor:
        batch_size = encoder_outputs.shape[0]
        # Concatenate forward/backward terminal states per layer: (n_layers, batch, 2H)
        h_layers = h_n.view(self.n_layers, 2, batch_size, self.hidden_size)
        c_layers = c_n.view(self.n_layers, 2, batch_size, self.hidden_size)
        h_init = torch.cat((h_layers[:, 0], h_layers[:, 1]), dim=-1)
        c_init = torch.cat((c_layers[:, 0], c_layers[:, 1]), dim=-1)

        # Broadcast <SOD> token across the batch: (batch, embed_dim)
        step_input = self.sod_embedding.unsqueeze(0).expand(batch_size, -1)
        dec_h = h_init[0]
        # Step through stacked decoder LSTMCell layers: (batch, 2H)
        for layer_idx, cell in enumerate(self.cells):
            dec_h, _ = cell(step_input, (h_init[layer_idx], c_init[layer_idx]))
            step_input = dec_h

        # Bahdanau additive energy tanh(W_d s_1 + W_e e_i): (batch, S, attention_dim)
        energy = torch.tanh(
            self.query_proj(dec_h).unsqueeze(1) + self.memory_proj(encoder_outputs)
        )
        # Normalized alignment weights alpha_i: (batch, S)
        scores = self.score_proj(energy).squeeze(-1)
        attn_weights = torch.softmax(scores, dim=-1)
        # Weighted sum context vector c_1 = sum_i alpha_i e_i: (batch, 2H)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)
        # Fused attentional state tanh(W_c [s_1 ; c_1]): (batch, attention_dim)
        return torch.tanh(self.context_proj(torch.cat((dec_h, context), dim=-1)))
