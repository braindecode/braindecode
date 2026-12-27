# Adapted from https://github.com/tsy935/eeg-gnn-ssl (3e60b231).
# Copyright (c) 2021 Siyi Tang, 2019 xlwang233, 2017 Yaguang Li.
# License: MIT (see NOTICE.txt)

import math
from numbers import Integral, Real

import numpy as np
import torch
from torch import nn

from braindecode.functional import spectral_input
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import extract_channel_locations_from_chs_info
from braindecode.modules import ChebyshevGraphConv


class DCRNN(EEGModuleMixin, nn.Module, license="mit"):
    """Diffusion convolutional recurrent network from Tang et al. (2022) [dcrnn]_.

    :bdg-light:`Graph Neural Network` :bdg-secondary:`Recurrent` :bdg-dark-line:`Channel`

    .. versionadded:: 2.2

    This implements the single distance-graph EEG classifier from the
    `authors' code <https://github.com/tsy935/eeg-gnn-ssl/tree/3e60b231a8801d1da9380f82ffd11faa5fa5cb05>`_.
    The reference uses 19 electrodes at 200 Hz and either a single seizure
    detection logit or four seizure-type logits. The directed dual random
    walk and self-supervised prediction decoder are outside this classifier.

    .. rubric:: Architecture Overview

    For B clips of C electrodes, T samples and S complete frames, the default
    steps are::

        EEG                         (B, C, T)
        Non-overlapping frames      (B, C, S, 200)
        Log FFT amplitudes          (B, C, S, 100)
        Recurrent state per layer   (B, C, 64)
        Electrode logits            (B, C, n_outputs)
        Maximum over electrodes     (B, n_outputs)

    .. rubric:: Macro Components

    - ``DCRNN.cells`` diffuse inputs and hidden states over electrodes
      within each reset gate, update gate and candidate state. This lets
      neighboring sensors influence the memory retained at each electrode.
    - ``DCRNN.final_layer`` scores the last state of every node with the
      same linear map. Each class takes its strongest electrode response.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    Each frame contributes the natural log magnitudes of the first
    ``frame_size // 2`` Fourier bins, including DC. At 200 Hz the default
    spans 0 to 99 Hz. Incomplete trailing frames are dropped. Supply
    fixed windows (12 or 60 seconds in the paper) in the same EEG units
    as the training statistics. For shorter clips, pad on the right and
    pass the number of valid frames per example in ``seq_lengths``.
    The recurrent loop unrolls over the configured window on export.

    Supply the reference distance adjacency in input-channel order to
    reproduce its graph. With only ``chs_info``, Braindecode builds a
    Gaussian graph from Euclidean distances between electrode positions,
    using their median positive distance as the kernel width. The scaled
    normalized Laplacian has spectrum in [-1, 1].

    .. rubric:: Additional Mechanisms

    The authors' loader standardizes log amplitudes with training-set
    statistics per electrode. Supply those statistics here to reproduce
    that preprocessing. The defaults leave log amplitudes unchanged.

    .. rubric:: Pretrained Weights

    The classifier starts with random weights. The authors release
    pretraining checkpoints separately.

    Parameters
    ----------
    adjacency : list of list of float or None, default=None
        Nonnegative symmetric matrix of shape ``(n_chans, n_chans)``.
        Required when electrode coordinates are unavailable.
    frame_size : int, default=200
        Samples per spectral frame.
    hidden_size : int, default=64
        Recurrent units per node (reference ``rnn_units``).
    n_layers : int, default=2
        Stacked recurrent layers (reference ``num_rnn_layers``).
    max_diffusion_step : int, default=2
        Highest Chebyshev polynomial order in each gate.
    activation : type of nn.Module, default=nn.Tanh
        Candidate state activation (reference ``dcgru_activation``).
    drop_prob : float, default=0.0
        Dropout before the final ReLU and classifier.
    feature_mean : list of float or None, default=None
        Training mean of log amplitudes per channel, zero if omitted.
    feature_std : list of float or None, default=None
        Positive training standard deviation per channel, one if omitted.
    log_eps : float, default=1e-8
        Replacement for exactly zero amplitudes before taking the log.
    init_gain : float, default=1.414
        Xavier normal gain for graph projection weights.

    References
    ----------
    .. [dcrnn] Tang, S. et al. (2022). Self-Supervised Graph Neural Networks
       for Improved Electroencephalographic Seizure Analysis. ICLR.
       https://openreview.net/forum?id=k9bx1EfHI_-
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
        adjacency: list[list[float]] | None = None,
        frame_size: int = 200,
        hidden_size: int = 64,
        n_layers: int = 2,
        max_diffusion_step: int = 2,
        activation: type[nn.Module] = nn.Tanh,
        drop_prob: float = 0.0,
        feature_mean: list[float] | None = None,
        feature_std: list[float] | None = None,
        log_eps: float = 1e-8,
        init_gain: float = 1.414,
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
        for name, value, minimum in (
            ("n_chans", self.n_chans, 2),
            ("n_outputs", self.n_outputs, 1),
            ("frame_size", frame_size, 2),
            ("n_times", self.n_times, frame_size),
            ("hidden_size", hidden_size, 1),
            ("n_layers", n_layers, 1),
            ("max_diffusion_step", max_diffusion_step, 1),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(
                    f"{name} must be an integer >= {minimum}, got {value!r}"
                )
        for name, value in (("log_eps", log_eps), ("init_gain", init_gain)):
            if not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        if not isinstance(drop_prob, Real) or not 0 <= drop_prob <= 1:
            raise ValueError(f"{drop_prob=} must lie in [0, 1]")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"{activation=} must be an nn.Module class")
        self.frame_size = self._min_n_times = frame_size
        dtype = torch.get_default_dtype()
        # rFFT uses at least float32, even for low-precision models.
        spectral_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        eps = torch.tensor(log_eps, dtype=spectral_dtype, device="cpu").item()
        if not math.isfinite(eps) or eps == 0:
            raise ValueError(f"log_eps must be representable in {spectral_dtype}.")
        self.log_eps = log_eps
        self.hidden_size = hidden_size
        self.init_gain = init_gain
        laplacian = _scaled_laplacian(
            adjacency, self._signal_param("chs_info"), self.n_chans
        )
        self.register_buffer("laplacian", torch.tensor(laplacian, dtype=dtype))
        for name, values, default in (
            ("feature_mean", feature_mean, 0.0),
            ("feature_std", feature_std, 1.0),
        ):
            # Validate after casting, including when constructing on meta.
            v = torch.tensor(
                [default] * self.n_chans if values is None else values,
                dtype=dtype,
                device="cpu",
            )
            if v.shape != (self.n_chans,) or not torch.isfinite(v).all():
                raise ValueError(
                    f"{name} must contain {self.n_chans} finite values, got {values!r}"
                )
            if name == "feature_std" and (v <= 0).any():
                raise ValueError(f"feature_std must be positive, got {values!r}")
            self.register_buffer("_" + name, v.to(self.laplacian.device).view(-1, 1, 1))

        self.cells = nn.ModuleList(
            _DiffusionGRU(
                frame_size // 2 if i == 0 else hidden_size,
                hidden_size,
                max_diffusion_step,
                activation,
            )
            for i in range(n_layers)
        )
        self.readout = nn.Sequential(nn.Dropout(drop_prob), nn.ReLU())
        self.final_layer = nn.Linear(hidden_size, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        for cell in self.cells:
            nn.init.xavier_normal_(cell.gates.projection.weight, gain=self.init_gain)
            nn.init.xavier_normal_(
                cell.candidate.projection.weight, gain=self.init_gain
            )
            nn.init.zeros_(cell.gate_bias)
            nn.init.zeros_(cell.candidate_bias)

    def forward(
        self, x: torch.Tensor, seq_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return clip logits from EEG of shape (batch, channels, samples).

        ``seq_lengths`` is an optional int64 vector of valid frame counts
        between one and ``n_times // frame_size``, one per example.
        """
        # Split into complete frames (B, C, S, frame_size).
        frames = x.unfold(-1, self.frame_size, self.frame_size)
        if seq_lengths is not None:
            if seq_lengths.shape != (x.shape[0],) or seq_lengths.dtype != torch.long:
                raise ValueError(
                    "seq_lengths must contain one int64 frame count per clip"
                )
            if ((seq_lengths < 1) | (seq_lengths > frames.size(2))).any():
                raise ValueError(
                    "seq_lengths must be between one and the number of complete frames"
                )
            # Padding can be NaN. Exclude it before the FFT and backward pass.
            seq_lengths = seq_lengths.to(x.device)
            steps = torch.arange(frames.size(2), device=x.device)
            frames = frames.masked_fill(
                steps[None, None, :, None] >= seq_lengths[:, None, None, None], 0.0
            )
        # Keep the first half of each spectrum (B, C, S, frame_size // 2).
        amp = torch.fft.rfft(spectral_input(frames), dim=-1)[
            ..., : self.frame_size // 2
        ].abs()
        # The reference substitutes only exact zeros before the log.
        features = torch.where(amp == 0, self.log_eps, amp).log().to(x)
        # Broadcast training statistics over frames and frequencies (B, C, S, F).
        features = (features - self._feature_mean) / self._feature_std
        # Process one frame at a time and update all electrodes (B, C, H).
        sequence = features.unbind(dim=2)
        state = x.new_zeros((x.shape[0], x.shape[1], self.hidden_size))
        for cell in self.cells:
            # Each layer starts with zero memory (B, C, H).
            state = torch.zeros_like(state)
            outputs = []
            for frame in sequence:
                state = cell(frame, state, self.laplacian)
                outputs.append(state)
            # Feed the layer's whole trajectory to the next layer.
            sequence = outputs
        if seq_lengths is not None:
            # Gather the last valid state from the final trajectory (B, S, C, H).
            index = (
                (seq_lengths - 1)
                .view(-1, 1, 1, 1)
                .expand(-1, 1, state.size(1), state.size(2))
            )
            state = torch.stack(sequence, dim=1).gather(1, index).squeeze(1)
        # Classify the last valid frame per electrode (B, C, n_outputs).
        logits = self.final_layer(self.readout(state))
        # Take the strongest electrode for each class (B, n_outputs).
        return logits.max(dim=1).values


class _DiffusionGRU(nn.Module):
    """Update (B, C, H) states from (B, C, F) features and a (C, C) graph.

    Graph convolution supplies both sigmoid gates and the gated candidate.
    """

    def __init__(self, input_size, hidden_size, max_diffusion_step, activation):
        super().__init__()
        # Include order zero, the unchanged node features.
        order = max_diffusion_step + 1
        self.gates = ChebyshevGraphConv(
            input_size + hidden_size, 2 * hidden_size, order
        )
        self.gate_bias = nn.Parameter(torch.empty(2 * hidden_size))
        self.candidate = ChebyshevGraphConv(
            input_size + hidden_size, hidden_size, order
        )
        self.candidate_bias = nn.Parameter(torch.empty(hidden_size))
        self.activation = activation()

    def forward(
        self, x: torch.Tensor, state: torch.Tensor, laplacian: torch.Tensor
    ) -> torch.Tensor:
        # Concatenate current features and memory (B, C, F + H).
        inputs = torch.cat((x, state), dim=-1)
        # Diffuse both gate logits (B, C, 2H).
        gates = self.gates(inputs, laplacian) + self.gate_bias
        # Separate the reset and update gates (B, C, H).
        reset, update = gates.sigmoid().chunk(2, dim=-1)
        # Reset memory before diffusion (B, C, F + H).
        inputs = torch.cat((x, reset * state), dim=-1)
        # Form the candidate state (B, C, H).
        candidate = self.activation(
            self.candidate(inputs, laplacian) + self.candidate_bias
        )
        # Interpolate node memories (B, C, H).
        return update * state + (1 - update) * candidate


def _scaled_laplacian(adjacency, chs_info, n_chans):
    """Scale the normalized electrode Laplacian to the Chebyshev interval."""
    if adjacency is None:
        pos = extract_channel_locations_from_chs_info(chs_info, n_chans)
        if pos is None or pos.shape != (n_chans, 3) or not np.isfinite(pos).all():
            raise ValueError(
                "Supply adjacency or chs_info with finite electrode coordinates"
            )
        distances = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
        positive = distances[distances > 0]
        if not positive.size:
            raise ValueError("chs_info must include distinct electrode coordinates")
        adjacency = np.exp(-0.5 * (distances / np.median(positive)) ** 2)
    a = np.asarray(adjacency, dtype=float)
    if (
        a.shape != (n_chans, n_chans)
        or not np.isfinite(a).all()
        or (a < 0).any()
        or not np.array_equal(a, a.T)
    ):
        raise ValueError(
            f"adjacency must be a finite nonnegative symmetric {n_chans} by {n_chans} matrix, got {a!r}"
        )
    degree = a.sum(1)
    if (degree <= a.diagonal()).any():
        raise ValueError(
            "adjacency must connect every electrode to a different electrode"
        )
    inv = degree**-0.5
    lap = np.eye(n_chans) - inv[:, None] * a * inv[None, :]
    return 2 * lap / np.linalg.eigvalsh(lap)[-1] - np.eye(n_chans)
