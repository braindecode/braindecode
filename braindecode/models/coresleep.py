# Authors: Braindecode contributors
# License: BSD-3-Clause
# Independent implementation of Kontras et al., checked against PhysioEx (MIT).
"""CoRe-Sleep for spectral EEG and EOG sleep staging."""

from __future__ import annotations

from typing import Annotated

import torch
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode._validation import Probability, check_divisible
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import LearnedPositionalEncoding
from braindecode.modules._sleep_spectrum import _SleepSpectrum


class CoReSleep(EEGModuleMixin, nn.Module):
    r"""CoRe-Sleep from Kontras et al. (2024) [coresleep2024]_.

    :bdg-info:`Attention/Transformer`

    :Application: Sleep Staging
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 100 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``CoReSleep(n_chans=2, n_outputs=5, n_times=63000, sfreq=100)``

    .. versionadded:: 2.2

    Predict sleep stages from one EEG channel, optionally paired with one EOG
    channel. Supply consecutive 30-second epochs at 100 Hz, in EEG, EOG order,
    after filtering. The paper uses 0.3–40 Hz for EEG and 0.3–23 Hz for EOG.

    Supply signals in microvolts. Multiply MNE data in volts by ``1e6``
    before calling the model. In volts, typical EEG power densities fall
    below the fixed noise floor used before conversion to decibels.

    .. figure:: ../_static/model/coresleep_arch.png
        :align: center
        :alt: CoReSleep Architecture
        :width: 100%

    .. rubric:: Architecture Overview

    For E = n_times / 3000 epochs, F = n_fft / 2 + 1 and D = d_model::

        (B, C, n_times) -> power spectra (B, E, C, 29, F)
        -> project each signal separately (B * E, 29, D)
        -> within-epoch context and class token (B * E, 1, D)
        -> across-epoch context (B, E, D) per signal
        -> add available streams -> classify (B, n_outputs, E)

    .. rubric:: Macro Components

    ``CoReSleep.spectrum`` and ``CoReSleep.proj_eeg``, ``CoReSleep.proj_eog``
        **Operations.** Two-second Hamming windows with one-second steps,
        detrending and one-sided spectral density in dB, then linear projection.
        **Role.** Map frequency bins into tokens for each modality.

    ``CoReSleep.inner_eeg``, ``CoReSleep.inner_eog``
        **Operations.** Prepend a learned token, add learned positions
        and run a post-norm transformer. Its class token queries the other
        signal's projected frames. **Role.** Summarize one epoch per signal.

    ``CoReSleep.outer_eeg``, ``CoReSleep.outer_eog``
        **Operations.** Apply a second transformer to the ordered epoch tokens.
        Each output queries the other stream's inner summaries. **Role.**
        Incorporate context from preceding and following epochs.

    ``CoReSleep.classifier`` and ``CoReSleep.final_layer``
        **Operations.** Two hidden layers with dropout and a linear readout.
        **Role.** Classify the sum of the available streams at each epoch.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** attention within epochs and across the full input sequence.
    - **Spatial:** independent projections for the two channels.
    - **Spectral:** all one-sided bins, including DC and Nyquist.
    - **Modality:** for query sequence :math:`Q` and peer features :math:`P`,
      the update is :math:`Q + \mathrm{MHA}(\mathrm{LN}(Q), P, P)`.

    .. rubric:: Additional Mechanisms

    This implements the fused prediction variant evaluated against
    [coresleepphysio]_. It uses 129 bins by default and one cross-attention
    after each stack. The paper describes 128 bins and cross-attention within
    each layer. Auxiliary classifiers, alignment losses and projections are
    omitted. Use ``missing`` to bypass a modality and both cross-attention
    stages. A zero channel still contributes spectral features.

    Parameters
    ----------
    n_fft : int, default=256
        Even transform length of at least 200 samples.
    d_model : int, default=128
        Token dimension, at least two and divisible by ``n_heads``.
    n_heads : int, default=8
        Heads in self-attention and cross-attention.
    n_inner_layers : int, default=4
        Transformer depth within each epoch.
    n_outer_layers : int, default=4
        Transformer depth across epochs.
    d_ff : int, default=1024
        Hidden width of each transformer and the classifier.
    drop_prob : float, default=0.3
        Dropout probability for positions, transformer layers and classifier.
    activation : type[nn.Module], default=nn.ReLU
        Hidden activation for the transformers and classifier.
    init_std : float, default=0.02
        Standard deviation of learned positions and class tokens.

    References
    ----------
    .. [coresleep2024] Kontras, K., Chatzichristos, C., Phan, H., Suykens, J.,
       & De Vos, M. (2024). CoRe-Sleep: A Multimodal Fusion Framework for
       Time Series Robust to Imperfect Modalities. IEEE TNSRE.
       https://doi.org/10.1109/TNSRE.2024.3354388
    .. [coresleepphysio] Gagliardi, G. PhysioEx CoRe-Sleep reference (MIT).
       https://github.com/guidogagl/physioex/blob/3ae757acc558b7f7d9aaabd1f3cf699283db0553/physioex/models/coresleep.py
    """

    _time_axis = "fixed"  # Learned position per epoch.
    _channel_axis = "fixed"  # One projection for each declared modality.

    def __init__(
        self,
        # Signal-related parameters.
        n_outputs: PositiveInt | None = None,
        n_chans: Annotated[int, Field(ge=1, le=2)] | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model parameters.
        n_fft: Annotated[int, Field(ge=200, multiple_of=2)] = 256,
        d_model: Annotated[int, Field(ge=2)] = 128,
        n_heads: PositiveInt = 8,
        n_inner_layers: PositiveInt = 4,
        n_outer_layers: PositiveInt = 4,
        d_ff: PositiveInt = 1024,
        drop_prob: Probability = 0.3,
        activation: type[nn.Module] = nn.ReLU,
        init_std: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 0.02,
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
        # Spectral windows require complete epochs without padding or cropping.
        self.on_non_divisible = "error"
        if self.n_chans not in (1, 2):
            raise ValueError(
                f"n_chans={self.n_chans} must be 1 (EEG) or 2 (EEG and EOG)."
            )
        if self._signal_param("sfreq") not in (None, 100):
            raise ValueError(f"sfreq={self.sfreq} must equal 100 Hz.")
        check_divisible(n_times=self.n_times, epoch_samples=3000)
        check_divisible(d_model=d_model, n_heads=n_heads)
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"activation={activation!r} must be an nn.Module class.")

        self.spectrum = _SleepSpectrum(n_fft=n_fft)
        self.n_epochs = self.n_times // 3000
        paired = self.n_chans == 2
        # A 30 s epoch yields 29 two-second frames at one-second steps.
        args = (d_model, n_heads, d_ff, drop_prob, activation, paired)
        self.proj_eeg = nn.Linear(n_fft // 2 + 1, d_model)
        self.inner_eeg = _Context(29, n_inner_layers, True, *args)
        self.outer_eeg = _Context(self.n_epochs, n_outer_layers, False, *args)
        self.proj_eog = nn.Linear(n_fft // 2 + 1, d_model) if paired else None
        self.inner_eog = _Context(29, n_inner_layers, True, *args) if paired else None
        self.outer_eog = (
            _Context(self.n_epochs, n_outer_layers, False, *args) if paired else None
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_ff),
            activation(),
            nn.Dropout(drop_prob),
            nn.Linear(d_ff, d_ff),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.final_layer = nn.Linear(d_ff, self.n_outputs)
        self.init_std = init_std
        self._init_parameters()

    def _init_parameters(self) -> None:
        for stage in self.modules():
            if isinstance(stage, _Context):
                nn.init.normal_(stage.positions.encoding, std=self.init_std)
                if stage.token is not None:
                    nn.init.normal_(stage.token, std=self.init_std)

    def adapt_input(
        self,
        *,
        chs_info: list[dict] | None = None,
        sfreq: float | None = None,
        channel_strategy: str | None = None,
        channel_strategy_kwargs: dict | None = None,
    ) -> EEGModuleMixin:
        out = super().adapt_input(
            chs_info=chs_info,
            sfreq=sfreq,
            channel_strategy=channel_strategy,
            channel_strategy_kwargs=channel_strategy_kwargs,
        )
        if not any(
            h is _mask_missing_nan_channels for h in self._forward_pre_hooks.values()
        ):
            self.register_forward_pre_hook(
                _mask_missing_nan_channels, with_kwargs=True, prepend=True
            )
        return out

    def forward(self, x: torch.Tensor, missing: str | None = None) -> torch.Tensor:
        """Return stage logits of shape ``(batch, n_outputs, n_epochs)``.

        Parameters
        ----------
        x : torch.Tensor
            Continuous recordings of shape ``(batch, n_chans, n_times)``.
        missing : str | None, default=None
            Pass ``"eog"`` or ``"eeg"`` to ignore that channel for the entire
            batch. Keep the input shape unchanged. When adapting the
            montage, use zeros or an entirely NaN row for a missing channel.
            With a single EEG input the EOG stream is already absent.
        """
        omit_eeg = missing is not None and missing == "eeg"
        omit_eog = missing is not None and missing == "eog"
        if missing is not None and not (omit_eeg or omit_eog):
            raise ValueError("missing must be 'eeg', 'eog' or None.")
        # Select channels before spectral estimation, even for NaN placeholders.
        if self.proj_eog is None or omit_eog:
            if omit_eeg:
                raise ValueError("missing='eeg' requires an EOG channel.")
            # Project the EEG frames (B*E, 29, D) and summarize (B, E, D).
            eeg = self.proj_eeg(self.spectrum(x[:, :1]).flatten(0, 2))
            fused = self.outer_eeg(
                self.inner_eeg(eeg).reshape(x.size(0), self.n_epochs, -1)
            )
        else:
            assert self.inner_eog is not None and self.outer_eog is not None
            if omit_eeg:
                # EOG-only frames (B*E, 29, D) and epoch summaries (B, E, D).
                eog = self.proj_eog(self.spectrum(x[:, 1:]).flatten(0, 2))
                fused = self.outer_eog(
                    self.inner_eog(eog).reshape(x.size(0), self.n_epochs, -1)
                )
            else:
                # Both spectra (B*E, 2, 29, F) and projected frames (B*E, 29, D).
                frames = self.spectrum(x).flatten(0, 1)
                eeg = self.proj_eeg(frames[:, 0])
                eog = self.proj_eog(frames[:, 1])
                # Each class token queries the peer's frames, then restore (B, E, D).
                left = self.inner_eeg(eeg, eog).reshape(x.size(0), self.n_epochs, -1)
                right = self.inner_eog(eog, eeg).reshape(x.size(0), self.n_epochs, -1)
                # Exchange epoch summaries in both directions before addition (B, E, D).
                fused = self.outer_eeg(left, right) + self.outer_eog(right, left)
        # Apply the shared stage classifier and put epochs last (B, n_outputs, E).
        return self.final_layer(self.classifier(fused)).transpose(1, 2)


class _Context(nn.Module):
    """Encode (B, L, D) and query the peer with one class token or all L epochs."""

    def __init__(
        self,
        length: int,
        depth: int,
        inner: bool,
        width: int,
        heads: int,
        hidden: int,
        drop: float,
        activation: type[nn.Module],
        paired: bool,
    ) -> None:
        super().__init__()
        self.token = nn.Parameter(torch.empty(1, 1, width)) if inner else None
        self.positions = LearnedPositionalEncoding(length + int(inner), width, drop)
        layer = nn.TransformerEncoderLayer(
            width, heads, hidden, drop, activation=activation(), batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.query_norm = nn.LayerNorm(width) if paired else None
        self.cross = (
            nn.MultiheadAttention(width, heads, dropout=drop, batch_first=True)
            if paired
            else None
        )

    def forward(
        self, x: torch.Tensor, peer: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Prepend the class token only within epochs (B, L+1, D).
        if self.token is not None:
            x = torch.cat((self.token.expand(x.size(0), -1, -1), x), dim=1)
        # Self-attention over ordered frames or epochs (B, sequence, D).
        x = self.encoder(self.positions(x))
        # Keep one summary per epoch or the full epoch sequence (B, Q, D).
        if self.token is not None:
            x = x[:, :1]
        # Normalize only the queries, leaving the residual unchanged (B, Q, D).
        if peer is not None and self.cross is not None and self.query_norm is not None:
            update, _ = self.cross(self.query_norm(x), peer, peer)
            x = x + update
        return x


def _mask_missing_nan_channels(
    _model: nn.Module, args: tuple, kwargs: dict
) -> tuple[tuple, dict]:
    """Keep all-NaN placeholder rows out of channel-adaptation matrix products."""
    missing = args[1] if len(args) > 1 else kwargs.get("missing")
    if missing is None:
        return args, kwargs
    x = args[0] if args else kwargs["x"]
    # A zero mapping coefficient still propagates NaNs (B, C, samples).
    masked = x.masked_fill(x.isnan().all(dim=-1, keepdim=True), 0)
    if args:
        return (masked, *args[1:]), kwargs
    return args, {**kwargs, "x": masked}
