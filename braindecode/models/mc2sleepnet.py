# Authors: Younghoon Na <38518648+younghoonNa@users.noreply.github.com>
#
# License: CC-BY-NC-4.0
# Adapted from https://github.com/younghoonNa/MC2SleepNet (CC BY-NC 4.0).
"""MC2SleepNet: a single-channel sleep stager over the raw signal and its spectrogram."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from einops.layers.torch import Rearrange
from torch import nn

from braindecode.functional import scaled_dot_product_attention, spectral_input
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import (
    FeedForwardBlock,
    PostNormResidual,
    PostNormTransformerBlock,
    SinusoidalPositionalEncoding,
    SqueezeAndExcitation,
)


class MC2SleepNet(EEGModuleMixin, nn.Module, license="cc-by-nc-4.0"):
    r"""MC2SleepNet from Na et al. (2025) [mc2sleepnet2025]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    .. figure:: ../_static/model/mc2sleepnet_arch.png
       :align: center
       :alt: MC2SleepNet architecture
       :width: 700px

       MC2SleepNet: a CNN reads the raw signal of each sleep epoch and a
       transformer its spectrogram; cross-attention joins the two over the epochs.
       The contrastive loss and the masking belong to the training and are not part
       of this class. Figure from [mc2sleepnetcode]_ (CC BY-NC 4.0).

    .. versionadded:: 2.2

    .. rubric:: Architecture Overview

    A sequence-to-sequence sleep stager: it reads ``n_epochs`` consecutive sleep
    epochs of one EEG channel and returns one prediction per epoch::

        (batch, 1, n_times) -> split into n_epochs epochs
        raw signal: CNN -> pooling over channels -> (n_tokens, D)
        log-spectrogram: 1x1 convolution -> transformer -> (n_frames, D)
        attention pooling of each -> (batch, n_epochs, D) each
        cross-attention between the two over the epochs -> concatenation, 2 D
        -> hidden layer, D -> linear classifier per epoch
        -> (batch, n_outputs, n_epochs)

    with ``D = conv_widths[-1] // channel_pool_size``, 128 by default.

    .. rubric:: Macro Components

    ``MC2SleepNet.raw_encoder`` and ``MC2SleepNet.channel_pool``
        **Operations.** One stage per entry of ``conv_widths``, five by default:
        ``conv_depths[stage]`` convolutions with batch norm and PReLU, the last one
        with squeeze-and-excitation before the PReLU; max pooling between the
        stages. A max pooling over neighboring feature channels ends the encoder.
        **Role.** Waveform features of one epoch, as in SleePyCo's backbone.

    ``MC2SleepNet.log_spectrogram``
        **Operations.** Hamming-windowed Fourier transform without padding,
        ``20 * log10(max(magnitude, spec_floor))``, then a z-score per frequency
        with the buffers ``mean`` and ``std``. **Role.** Time-frequency view of the
        epoch, computed inside the model from the raw signal.

    ``MC2SleepNet.spec_embedding``, ``MC2SleepNet.frame_position`` and ``MC2SleepNet.spec_encoder``
        **Operations.** A 1x1 convolution over the frequencies with batch norm and
        PReLU, a sinusoidal positional encoding and post-norm transformer layers
        over the frames. **Role.** Spectral features of one epoch.

    ``MC2SleepNet.raw_pooling`` and ``MC2SleepNet.spec_pooling``
        **Operations.** A weighted mean over the time steps of the epoch, the
        weights from a one-hidden-layer network and a softmax. **Role.** One
        ``D``-dimensional vector per epoch and view.

    ``MC2SleepNet.epoch_position``, ``MC2SleepNet.raw_fusion`` and ``MC2SleepNet.spec_fusion``
        **Operations.** A sinusoidal positional encoding over the epochs, then
        post-norm transformer layers with two attentions: over the epochs of one
        view, then from them to the epochs of the other view, always as these
        come from the epoch encoders. **Role.** Context across epochs and views.

    ``MC2SleepNet.hidden`` and ``MC2SleepNet.final_layer``
        **Operations.** A linear layer with GELU and dropout on the concatenated
        views, then a linear classifier, applied to each epoch. **Role.** One row of
        stage logits per epoch.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** convolutions and attention within each epoch, then attention
      over the epochs of the sequence.
    - **Spatial:** none, the model takes one channel.
    - **Spectral:** an explicit log-spectrogram with its own encoder, next to the
      filters that the CNN learns.

    .. rubric:: Additional Mechanisms

    - The input holds the epochs one after the other in time,
      ``n_times = n_epochs * epoch_samples``.
    - The buffers ``log_spectrogram.mean`` and ``log_spectrogram.std`` start at 0
      and 1 and are saved with the weights. The reference sets them, before
      training, to the mean and the standard deviation of each frequency over
      training epochs.
    - The attention layers have no bias, as in the reference.
    - The reference trains in three steps: each epoch encoder alone, then both with a
      contrastive loss and cross-masking, which hides epochs of one view and lets
      the model recover them from the other, then fine-tuning. The projection
      heads, mask tokens and auxiliary classifiers of these steps are left out.

    .. important::

        The reference code [mc2sleepnetcode]_ takes one central EEG channel against
        the opposite mastoid (such as C4-A1) in microvolts, resampled to 100 Hz and
        band-passed at 0.3-40 Hz, cut into sequences of 21 epochs of 30 s, with 5
        classes (W, N1, N2, N3, REM). Its trained weights are CC BY-NC 4.0.

    `License <https://creativecommons.org/licenses/by-nc/4.0/>`_

    Parameters
    ----------
    n_epochs : int, default=21
        Number of sleep epochs in one input sequence; ``n_times`` must be a
        multiple of it. The reference uses 21 epochs of 30 s at 100 Hz.
    conv_widths : sequence of int, default=(64, 128, 192, 256, 256)
        Output channels of each stage of the raw-signal CNN. Its length sets the
        number of stages.
    conv_depths : sequence of int, default=(2, 2, 3, 3, 3)
        Number of convolutions of each stage, one entry per stage.
    conv_kernel_size : int, default=3
        Kernel size of these convolutions. It must be odd, so that the padding
        ``conv_kernel_size // 2`` keeps the length.
    conv_pool_size : int, default=5
        Kernel size and stride of the max pooling between two stages.
    se_reduction : int, default=16
        Reduction rate of the squeeze-and-excitation that ends each stage.
    channel_pool_size : int, default=2
        Kernel size and stride of the max pooling over the feature channels after
        the CNN. It must divide ``conv_widths[-1]``; the quotient is ``D``, the width
        of the epoch vectors and of every transformer layer (128 in the reference).
    spec_win_length : int, default=200
        Window of the spectrogram in samples (2 s at 100 Hz).
    spec_hop_length : int, default=100
        Step between two windows in samples (1 s at 100 Hz).
    spec_n_fft : int, default=256
        Length of the Fourier transform; each window is padded with zeros to it.
        The spectrogram has ``spec_n_fft // 2 + 1`` frequencies.
    spec_floor : float, default=1e-6
        Smallest magnitude, before the logarithm.
    n_spec_layers : int, default=4
        Number of transformer layers over the frames of the spectrogram.
    n_fusion_layers : int, default=4
        Number of transformer layers over the epochs, for each view.
    n_heads : int, default=8
        Attention heads of every transformer layer. They must divide ``D``.
    mlp_dim : int, default=1024
        Width of the feed-forward layer of every transformer layer.
    drop_prob : float, default=0.1
        Dropout rate after each attention, in and after each feed-forward layer, and
        in the hidden layer of the classifier.
    activation : type[nn.Module], default=nn.GELU
        Activation of the feed-forward layers and of the hidden layer of the
        classifier.

    References
    ----------
    .. [mc2sleepnet2025] Na, Y., Ahn, H. K., Lee, H.-K., Lee, Y., Oh, S. H.,
       Kim, H., & Lee, J.-G. (2025). MC2SleepNet: Multi-modal Cross-masking with
       Contrastive Learning for Sleep Stage Classification. arXiv:2502.17470.
       https://arxiv.org/abs/2502.17470
    .. [mc2sleepnetcode] Na, Y. MC2SleepNet source code and trained weights.
       https://github.com/younghoonNa/MC2SleepNet
    """

    _time_axis = "fixed"  # fixed: the positional encodings are sized by the window
    _channel_axis = "fixed"  # fixed: raw_encoder.0.weight

    def __init__(
        self,
        # Signal-related parameters.
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model parameters.
        n_epochs: int = 21,
        conv_widths: Sequence[int] = (64, 128, 192, 256, 256),
        conv_depths: Sequence[int] = (2, 2, 3, 3, 3),
        conv_kernel_size: int = 3,
        conv_pool_size: int = 5,
        se_reduction: int = 16,
        channel_pool_size: int = 2,
        spec_win_length: int = 200,
        spec_hop_length: int = 100,
        spec_n_fft: int = 256,
        spec_floor: float = 1e-6,
        n_spec_layers: int = 4,
        n_fusion_layers: int = 4,
        n_heads: int = 8,
        mlp_dim: int = 1024,
        drop_prob: float = 0.1,
        activation: type[nn.Module] = nn.GELU,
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

        if self.n_chans != 1:
            raise ValueError(
                f"MC2SleepNet takes single-channel input; got n_chans={self.n_chans}."
            )
        if n_epochs < 1:
            raise ValueError(f"n_epochs must be at least 1, got {n_epochs}.")
        if self.n_times % n_epochs:
            raise ValueError(
                f"n_times ({self.n_times}) must be a multiple of n_epochs ({n_epochs})."
            )
        if not conv_widths or len(conv_widths) != len(conv_depths):
            raise ValueError(
                "conv_widths and conv_depths must have one entry per stage and at "
                f"least one stage, got lengths {len(conv_widths)} and {len(conv_depths)}."
            )
        if min(conv_depths) < 1:
            raise ValueError(f"conv_depths must be positive, got {tuple(conv_depths)}.")
        if conv_kernel_size < 1 or conv_kernel_size % 2 == 0:
            raise ValueError(
                f"conv_kernel_size must be a positive odd number, got {conv_kernel_size}."
            )
        if conv_pool_size < 1:
            raise ValueError(
                f"conv_pool_size must be at least 1, got {conv_pool_size}."
            )
        if not 1 <= se_reduction <= min(conv_widths):
            raise ValueError(
                "se_reduction must be between 1 and the smallest entry of conv_widths "
                f"({min(conv_widths)}), got {se_reduction}."
            )
        if channel_pool_size < 1 or conv_widths[-1] % channel_pool_size:
            raise ValueError(
                f"channel_pool_size ({channel_pool_size}) must divide conv_widths[-1] "
                f"({conv_widths[-1]})."
            )
        dim = conv_widths[-1] // channel_pool_size  # D, the width of the epoch vectors
        if n_heads < 1 or dim % n_heads:
            raise ValueError(
                f"n_heads ({n_heads}) must divide conv_widths[-1] // channel_pool_size "
                f"({dim})."
            )
        epoch_samples = self.n_times // n_epochs
        if not 2 <= spec_win_length <= min(epoch_samples, spec_n_fft):
            raise ValueError(
                f"spec_win_length ({spec_win_length}) must be between 2 and both the "
                f"samples of one epoch, n_times // n_epochs ({epoch_samples}), and "
                f"spec_n_fft ({spec_n_fft})."
            )
        if spec_hop_length < 1:
            raise ValueError(
                f"spec_hop_length must be at least 1, got {spec_hop_length}."
            )
        if spec_floor <= 0:
            raise ValueError(f"spec_floor must be positive, got {spec_floor}.")
        self.n_epochs = n_epochs
        n_freqs = spec_n_fft // 2 + 1
        n_frames = (epoch_samples - spec_win_length) // spec_hop_length + 1

        # The epoch encoders see one epoch at a time: fold the epochs into the
        # batch, then unfold their vectors into a sequence of epochs.
        self.epochs_to_batch = Rearrange(
            "batch chans (epoch time) -> (batch epoch) chans time", epoch=n_epochs
        )
        self.batch_to_epochs = Rearrange(
            "(batch epoch) dim -> batch epoch dim", epoch=n_epochs
        )
        self.raw_encoder = _raw_encoder(
            conv_widths, conv_depths, conv_kernel_size, conv_pool_size, se_reduction
        )
        self.channel_pool = nn.MaxPool1d(channel_pool_size)
        self.raw_pooling = _AttentionPooling(dim)

        self.log_spectrogram = _LogSpectrogram(
            spec_win_length, spec_hop_length, spec_n_fft, spec_floor
        )
        self.spec_embedding = nn.Sequential(
            nn.Conv1d(n_freqs, dim, 1), nn.BatchNorm1d(dim), nn.PReLU()
        )
        self.frame_position = SinusoidalPositionalEncoding(n_frames, dim)
        self.spec_encoder = nn.Sequential(
            *(
                PostNormTransformerBlock(
                    dim,
                    _Attention(dim, n_heads),
                    FeedForwardBlock(
                        dim, 1, drop_prob, activation, hidden_features=mlp_dim
                    ),
                    drop_prob,
                )
                for _ in range(n_spec_layers)
            )
        )
        self.spec_pooling = _AttentionPooling(dim)

        self.epoch_position = SinusoidalPositionalEncoding(n_epochs, dim)
        self.raw_fusion, self.spec_fusion = (
            nn.ModuleList(
                _FusionLayer(dim, n_heads, mlp_dim, drop_prob, activation)
                for _ in range(n_fusion_layers)
            )
            for _ in range(2)
        )
        self.hidden = nn.Sequential(
            nn.Linear(2 * dim, dim), activation(), nn.Dropout(drop_prob)
        )
        # The classifier gives one row per epoch; the output has them last.
        self.final_layer = nn.Linear(dim, self.n_outputs)
        self.epochs_last = Rearrange("batch epoch out -> batch out epoch")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict a sleep stage for each epoch of a sequence.

        Parameters
        ----------
        x : torch.Tensor
            ``(batch, 1, n_times)``: the epochs one after the other in time.

        Returns
        -------
        torch.Tensor
            ``(batch, n_outputs, n_epochs)``.
        """
        # One row per epoch: (batch * n_epochs, 1, epoch_samples)
        x = self.epochs_to_batch(x)

        # Raw view, the CNN: (batch * n_epochs, conv_widths[-1], 1, n_tokens)
        raw = self.raw_encoder(x.unsqueeze(2))
        # Largest of each channel_pool_size channels: (batch * n_epochs, n_tokens, D)
        raw = self.channel_pool(raw.squeeze(2).transpose(1, 2))
        # One vector per epoch: (batch, n_epochs, D)
        raw = self.batch_to_epochs(self.raw_pooling(raw))

        # Spectrogram view: (batch * n_epochs, n_freqs, n_frames)
        spec = self.log_spectrogram(x.squeeze(1))
        # One token per frame: (batch * n_epochs, n_frames, D)
        spec = self.spec_embedding(spec).transpose(1, 2)
        # Attention over the frames of the epoch: (batch * n_epochs, n_frames, D)
        spec = self.spec_encoder(self.frame_position(spec))
        # One vector per epoch: (batch, n_epochs, D)
        spec = self.batch_to_epochs(self.spec_pooling(spec))

        # Position of each epoch in the sequence: (batch, n_epochs, D) each
        raw = self.epoch_position(raw)
        spec = self.epoch_position(spec)
        # Each view reads the epochs of the other one: (batch, n_epochs, D) each
        raw_fused = raw
        for layer in self.raw_fusion:
            raw_fused = layer(raw_fused, spec)
        spec_fused = spec
        for layer in self.spec_fusion:
            spec_fused = layer(spec_fused, raw)

        # Both views of an epoch, then its hidden layer: (batch, n_epochs, D)
        x = self.hidden(torch.cat([raw_fused, spec_fused], dim=-1))
        # One row of logits per epoch: (batch, n_epochs, n_outputs)
        x = self.final_layer(x)
        return self.epochs_last(x)  # (batch, n_outputs, n_epochs)


def _raw_encoder(
    widths: Sequence[int],
    depths: Sequence[int],
    kernel_size: int,
    pool_size: int,
    se_reduction: int,
) -> nn.Sequential:
    """CNN over the raw signal of one epoch.

    ``(batch, 1, 1, epoch_samples)`` to ``(batch, widths[-1], 1, n_tokens)``. Each
    stage has ``depths[stage]`` convolutions that keep the length, each with batch
    norm and PReLU; the last one of a stage rescales its channels with
    squeeze-and-excitation before the PReLU. A max pooling between two stages takes
    ``T`` steps to ``ceil(T / pool_size)``. The height of 1 is the layout that
    :class:`~braindecode.modules.SqueezeAndExcitation` takes.
    """
    layers: list[nn.Module] = []
    in_chans = 1
    for stage, (width, depth) in enumerate(zip(widths, depths)):
        if stage > 0:
            layers.append(nn.MaxPool2d((1, pool_size), ceil_mode=True))
        for conv in range(depth):
            layers += [
                nn.Conv2d(
                    in_chans, width, (1, kernel_size), padding=(0, kernel_size // 2)
                ),
                nn.BatchNorm2d(width),
            ]
            if conv == depth - 1:
                layers.append(SqueezeAndExcitation(width, se_reduction, bias=True))
            layers.append(nn.PReLU())
            in_chans = width
    return nn.Sequential(*layers)


class _Attention(nn.Module):
    """Multi-head attention whose four projections have no bias.

    The queries come from ``x`` ``(batch, seq, dim)``, the keys and values from
    ``context`` ``(batch, context_seq, dim)``, or from ``x`` without it; the output has
    the shape of ``x``. The shared :class:`~braindecode.modules.MultiHeadAttention`
    has a bias in its output projection and no context, and
    :class:`torch.nn.MultiheadAttention` without bias does not compile in TorchScript.
    """

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.projection = nn.Linear(dim, dim, bias=False)
        self.split_heads = Rearrange(
            "batch seq (heads head_dim) -> batch heads seq head_dim", heads=n_heads
        )
        self.merge_heads = Rearrange(
            "batch heads seq head_dim -> batch seq (heads head_dim)"
        )

    def forward(
        self, x: torch.Tensor, context: torch.Tensor | None = None
    ) -> torch.Tensor:
        if context is None:
            context = x
        # (batch, heads, seq, head_dim) for the queries, context_seq for the others
        query = self.split_heads(self.query(x))
        key = self.split_heads(self.key(context))
        value = self.split_heads(self.value(context))
        # weighted values of each head: (batch, heads, seq, head_dim)
        out = scaled_dot_product_attention(query, key, value)
        return self.projection(self.merge_heads(out))  # (batch, seq, dim)


class _FusionLayer(nn.Module):
    """Post-norm transformer layer over the epochs of one view that reads the other.

    Steps, each with dropout, a residual and a layer norm: attention over the epochs
    of ``x``; attention from ``x`` to the epochs of ``other``; a feed-forward layer.
    ``(batch, n_epochs, dim)`` for both inputs and the output.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        mlp_dim: int,
        drop_prob: float,
        activation: type[nn.Module],
    ):
        super().__init__()
        self.attention = PostNormResidual(_Attention(dim, n_heads), dim, drop_prob)
        self.cross_attention = _Attention(dim, n_heads)
        self.cross_drop = nn.Dropout(drop_prob)
        self.cross_norm = nn.LayerNorm(dim)
        self.feed_forward = PostNormResidual(
            FeedForwardBlock(dim, 1, drop_prob, activation, hidden_features=mlp_dim),
            dim,
            drop_prob,
        )

    def forward(self, x: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        # context across the epochs of this view: (batch, n_epochs, dim)
        x = self.attention(x)
        # what the other view says about them: (batch, n_epochs, dim)
        x = self.cross_norm(x + self.cross_drop(self.cross_attention(x, other)))
        return self.feed_forward(x)  # (batch, n_epochs, dim)


class _LogSpectrogram(nn.Module):
    """Log-magnitude spectrogram, normalized per frequency.

    Steps: cut ``(batch, time)`` into Hamming windows of ``win_length`` samples every
    ``hop_length`` samples, without padding at the ends; pad each with zeros to
    ``n_fft`` samples and take the magnitude of its one-sided Fourier transform;
    ``20 * log10`` of it, with ``floor`` as the smallest magnitude; subtract ``mean``
    and divide by ``std``. Output: ``(batch, n_fft // 2 + 1, n_frames)``.
    :func:`torch.stft` centers a short window in ``n_fft`` samples, which gives fewer
    frames.
    """

    def __init__(self, win_length: int, hop_length: int, n_fft: int, floor: float):
        super().__init__()
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.floor = floor
        window = torch.hamming_window(win_length, periodic=False)
        self.register_buffer("window", window, persistent=False)
        # One value per frequency: (n_fft // 2 + 1, 1)
        self.register_buffer("mean", torch.zeros(n_fft // 2 + 1, 1))
        self.register_buffer("std", torch.ones(n_fft // 2 + 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # windows: (batch, n_frames, win_length)
        frames = spectral_input(x).unfold(-1, self.win_length, self.hop_length)
        frames = frames * self.window.to(frames)
        # magnitudes: (batch, n_frames, n_fft // 2 + 1)
        magnitude = torch.fft.rfft(frames, n=self.n_fft).abs()
        # decibels, the frequencies first: (batch, n_fft // 2 + 1, n_frames)
        spec = 20 * torch.log10(magnitude.clamp_min(self.floor)).transpose(1, 2)
        return (spec.to(x) - self.mean) / self.std


class _AttentionPooling(nn.Module):
    """Weighted mean over time, the weights from a one-hidden-layer network.

    ``(batch, time, dim)`` to ``(batch, dim)``: ``softmax(score(tanh(hidden(x))))``
    over the time steps weights their sum. ``braindecode.modules`` has no attention
    pooling.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.hidden = nn.Linear(dim, dim)
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # one weight per time step: (batch, time, 1)
        weights = self.score(torch.tanh(self.hidden(x))).softmax(dim=1)
        return (weights * x).sum(dim=1)  # (batch, dim)
