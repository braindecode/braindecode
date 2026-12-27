# Authors: Braindecode contributors
# License: MIT
# Adapted from https://github.com/Dreem-Organization/dreem-learning-open
# Copyright (c) 2019 Dreem (Antoine Guillot), 2019 Dreem (Valentin Thorey).
"""Sleep staging with virtual channels and residual bidirectional GRUs."""

from __future__ import annotations

from numbers import Integral, Real

import torch
from torch import nn

from braindecode.functional import spectral_input
from braindecode.models.base import EEGModuleMixin


class SimpleSleepNet(EEGModuleMixin, nn.Module, license="mit"):
    r"""SimpleSleepNet from Guillot et al. (2020) [simplesleepnet]_.

    :bdg-secondary:`Recurrent` :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2.0

    This is Dreem's signal-only ablation [dreemsignals]_. It omits the
    recording index and cycle features of the full model. Give it consecutive
    30-second epochs sampled at 100 Hz in a consistent channel order. It uses
    future context, so split nights before constructing overlapping windows.

    .. rubric:: Architecture Overview

    For N sequences, C channels and the reference length of 21 epochs::

        Input in microvolts                (N, C, 63000)
        Log power per epoch                (N * 21, C, 28, 129)
        Frequency and channel projections  (N * 21, 28, C * 30)
        Frame GRU and attention pooling    (N, 21, 50)
        Two residual sequence GRUs         (N, 21, 50)
        Class logits                       (N, n_outputs, 21)

    .. rubric:: Macro Components

    ``SimpleSleepNet.filter_reduction`` and ``virtual_channels``
        **Operations.** Apply independent affine maps along the frequency
        and channel axes. **Role.** Share spectral filters across electrodes
        and learn channel combinations shared across filters.
    ``SimpleSleepNet.epoch_encoder`` and ``attention``
        **Operations.** Encode frames with a bidirectional GRU and score them
        with a tanh network. **Role.** Pool a softmax-weighted epoch vector.
    ``SimpleSleepNet.sequence_encoder`` and ``final_layer``
        **Operations.** Average each bidirectional GRU output with a learned
        linear projection of its input. **Role.** Retain local evidence while
        adding context for the shared linear stage classifier.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** recurrent states reset at each input window.
    - **Spatial:** the square channel map depends on the montage and order.
    - **Spectral:** each epoch uses symmetric, unit-sum 256-sample Hann
      windows with a 100-sample hop. No window crosses an epoch boundary.

    .. rubric:: Additional Mechanisms

    Apply modality-specific filtering before inference. Multiply MNE volt
    data by ``1e6``. The model clips and divides by ``clip_value`` and takes
    base-10 log power. For Dreem's standardization, copy training-set log
    power means and nonnegative standard deviations into ``spectral_mean`` and
    ``spectral_std``, both shaped ``(n_chans, 129)``. Their defaults of zero
    and one leave the spectra unchanged. Bins with zero training standard
    deviation or values outside the input dtype’s finite range are set to
    zero. The model never estimates statistics
    on test windows. It returns per-window logits before overlap aggregation.
    The full model's DOD checkpoints require the omitted position features.

    Parameters
    ----------
    n_filters : int, default=30
        Number of spectral projections per channel (``filter_dim``).
    epoch_hidden_size : int, default=25
        Frame GRU units per direction (``hidden_layers``).
    attention_size : int, default=25
        Frame scorer hidden width (``context_size``).
    sequence_hidden_size : int, default=25
        Sequence GRU units per direction (``cells``).
    n_layers : int, default=2
        Number of residual sequence GRUs.
    activation : type[nn.Module], default=nn.Tanh
        Nonlinearity inside the frame scorer.
    drop_prob : float, default=0.5
        Dropout before and after the frame GRU and after each residual.
    clip_value : float, default=500.0
        Symmetric clipping threshold in microvolts.
    power_floor : float, default=1e-20
        Minimum power before the logarithm.
    norm_eps : float, default=1e-15
        Stabilizer added to the standard deviation before division.

    References
    ----------
    .. [simplesleepnet] Guillot, A. et al. (2020). Dreem Open Datasets:
       Multi-Scored Sleep Datasets to Compare Human and Automated Sleep
       Staging. https://doi.org/10.1109/TNSRE.2020.3011181
    .. [dreemsignals] Dreem Learning Open (MIT), no positional embedding.
       https://github.com/Dreem-Organization/dreem-learning-open/tree/39286e2940bb75acf010b0992b69c61c6ccf5d66/scripts/ablation_simple_sleep_net/no_positionnal_embedding
    """

    _time_axis = "fixed"  # Complete 30-second epochs.
    _channel_axis = "fixed"  # The channel projection depends on the montage.

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_filters: int = 30,
        epoch_hidden_size: int = 25,
        attention_size: int = 25,
        sequence_hidden_size: int = 25,
        n_layers: int = 2,
        activation: type[nn.Module] = nn.Tanh,
        drop_prob: float = 0.5,
        clip_value: float = 500.0,
        power_floor: float = 1e-20,
        norm_eps: float = 1e-15,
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
        rate = self._signal_param("sfreq")
        if rate is not None and rate != 100:
            raise ValueError(f"sfreq={rate} must be 100 Hz.")
        for name, value in (
            ("n_chans", self.n_chans),
            ("n_outputs", self.n_outputs),
            ("n_times", self.n_times),
            ("n_filters", n_filters),
            ("epoch_hidden_size", epoch_hidden_size),
            ("attention_size", attention_size),
            ("sequence_hidden_size", sequence_hidden_size),
            ("n_layers", n_layers),
        ):
            if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name}={value!r} must be a positive integer.")
        self.on_non_divisible = "error"
        if self.n_times % 3000:
            raise ValueError(f"n_times={self.n_times} must be a multiple of 3000.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"activation={activation!r} must be an nn.Module class.")
        if not isinstance(drop_prob, Real) or not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob={drop_prob!r} must be in [0, 1).")
        for name, value in (
            ("clip_value", clip_value),
            ("power_floor", power_floor),
            ("norm_eps", norm_eps),
        ):
            if (
                not isinstance(value, Real)
                or not torch.finfo(torch.float32).tiny
                <= value
                <= torch.finfo(torch.float32).max
            ):
                raise ValueError(
                    f"{name}={value!r} must be a positive normal float32 value."
                )

        self.clip_value = float(clip_value)
        self.power_floor = float(power_floor)
        self.norm_eps = float(norm_eps)
        # Dreem rounds two seconds at 100 Hz up to 256, giving 129 bins.
        window = torch.hann_window(256, periodic=False, dtype=torch.float64)
        self.register_buffer("window", (window / window.sum()).float())
        self.register_buffer("spectral_mean", torch.zeros(self.n_chans, 129))
        self.register_buffer("spectral_std", torch.ones(self.n_chans, 129))
        self.filter_reduction = nn.Linear(129, n_filters)
        self.virtual_channels = nn.Linear(self.n_chans, self.n_chans)
        self.dropout = nn.Dropout(float(drop_prob))
        self.epoch_encoder = nn.GRU(
            n_filters * self.n_chans,
            epoch_hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        width = 2 * epoch_hidden_size
        self.attention = nn.Sequential(
            nn.Linear(width, attention_size),
            activation(),
            nn.Linear(attention_size, 1, bias=False),
            nn.Softmax(dim=1),
        )
        self.sequence_encoder = nn.Sequential(
            *(
                _SequenceGRU(
                    width if i == 0 else 2 * sequence_hidden_size,
                    sequence_hidden_size,
                    float(drop_prob),
                )
                for i in range(n_layers)
            )
        )
        self.final_layer = nn.Linear(2 * sequence_hidden_size, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.xavier_uniform_(self.attention[0].weight)
        nn.init.xavier_uniform_(self.attention[0].bias.unsqueeze(0))
        nn.init.xavier_uniform_(self.attention[2].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute standardized spectra (N * E, C, 28, 129).
        spectra = self._spectra(x)
        # Reduce frequency bins (N * E, C, 28, F).
        bands = self.filter_reduction(spectra)
        # Recombine electrodes for each filter (N * E, F, 28, C).
        mixed = self.virtual_channels(bands.transpose(1, 3))
        # Join channels and filters at each frame (N * E, 28, C * F).
        frames = self.dropout(mixed.permute(0, 2, 3, 1).flatten(2))
        # Encode a sequence of frames (N * E, 28, 2 * epoch_hidden_size).
        states, _ = self.epoch_encoder(frames)
        # Drop recurrent features before attention (N * E, 28, 2 * epoch_hidden_size).
        states = self.dropout(states)
        # Pool frames within each epoch (N * E, 2 * epoch_hidden_size).
        pooled = (states * self.attention(states)).sum(1)
        # Contextualize across epochs (N, E, 2 * sequence_hidden_size).
        sequence = self.sequence_encoder(pooled.unflatten(0, (x.size(0), -1)))
        # Place classes before time (N, outputs, E).
        return self.final_layer(sequence).transpose(1, 2)

    def _spectra(self, x: torch.Tensor) -> torch.Tensor:
        """Convert (N, C, samples) to (N * E, C, frames, bins) log power."""
        # Clip and rescale microvolts at FFT precision (N, C, samples).
        scaled = (
            spectral_input(x).clamp(-self.clip_value, self.clip_value) / self.clip_value
        )
        # Keep epochs separate (N * E, C, 3000).
        epochs = scaled.unflatten(-1, (-1, 3000)).transpose(1, 2).flatten(0, 1)
        # Step one second at a time (N * E, C, 28, 256).
        frames = epochs.unfold(-1, 256, 100) * self.window.to(scaled)
        # Take the log of one-sided squared magnitudes (N * E, C, 28, 129).
        power = (
            torch.fft.rfft(frames).abs().square().clamp_min(self.power_floor).log10()
        )
        # Broadcast training statistics over time (N * E, C, 28, 129).
        centered = power - self.spectral_mean.to(power).unsqueeze(1)
        # Constant bins have no scale. Exclude them before the precision cast.
        std = self.spectral_std.to(power).unsqueeze(1)
        normalized = (centered.masked_fill(std == 0, 0) / (std + self.norm_eps)).to(x)
        # Tiny positive scales can also overflow when casting back to half precision.
        return normalized.masked_fill(normalized.isinf(), 0)


class _SequenceGRU(nn.Module):
    """Average projected inputs and GRU states from (N, E, width) to (N, E, 2 * cells)."""

    def __init__(self, width: int, cells: int, drop_prob: float) -> None:
        super().__init__()
        self.projection = nn.Linear(width, 2 * cells)
        self.gru = nn.GRU(width, cells, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encode past and future (N, E, 2 * cells).
        states, _ = self.gru(x)
        # Average both paths before dropout (N, E, 2 * cells).
        return self.dropout((self.projection(x) + states) / 2)
