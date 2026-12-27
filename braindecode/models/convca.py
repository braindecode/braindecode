# Copyright (c) 2025 DG4BCI Contributors
# License: MIT (see NOTICE.txt)
"""Convolutional correlation analysis for SSVEP decoding."""

from __future__ import annotations

import math
from functools import partial

import torch
from numpy.typing import ArrayLike
from torch import nn
from torch.nn import functional as F

from braindecode.functional import init_weights_
from braindecode.models.base import EEGModuleMixin


class ConvCA(EEGModuleMixin, nn.Module, license="mit"):
    r"""ConvCA from Li et al. (2020) [li2020convca]_.

    :bdg-success:`Convolution`

    .. versionadded:: 2.2.0

    Classify steady-state visual evoked potentials by comparing an EEG trial
    with class averages. This adaptation of DG4BCI [dgconvca]_ transposes
    its time and electrode axes and stores the references with the network.

    .. rubric:: Architecture Overview

    For C electrodes (Nc), T samples (Nt), K references (Nf) and B trials::

        EEG and training means                  (B, C, T), (K, C, T)
        project each trial                      (B, 1, 1, T)
        project the shared references           (1, 1, K, T)
        expand references and apply dropout     (B, 1, K, T)
        uncentered cosine over time             (B, K)
        linear classifier                       (B, n_outputs)

    .. rubric:: Macro Components

    - ``ConvCA.signal_cnn``. **Operations.** Two padded convolutions and
      one valid spatial convolution. **Role.** Reduce each trial to one trace.
    - ``ConvCA.template_cnn``. **Operations.** Two temporal convolutions
      shared across targets. **Role.** Learn one trace per reference.
    - ``ConvCA.final_layer``. **Operations.** A linear map of the K cosine
      similarities. **Role.** Mix target evidence into logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal. Align all trials to the same stimulus onset and duration.
    - Spatial. Keep electrode order, units and preprocessing identical when
      computing templates and predicting.
    - Spectral. Apply any filtering before fitting. Optional sine references
      use the specified fundamental frequencies and zero starting phase.

    .. rubric:: Additional Mechanisms

    For each fold, split before calling ``model.fit_templates(X_train, y_train)``.
    Use only the training part of any inner split too. Each trial contributes
    to its own class mean. Train the model on that same partition. Forward
    passes never update the bank. Both reset methods invalidate fitted means.
    Checkpoints contain these means, so treat them as derived EEG data.
    Keep the mapping from stimulus to class index with the checkpoint.

    The score is :math:`x^\top t / (\max(\|x\|, \epsilon)
    \max(\|t\|, \epsilon))`. Request ``return_features=True`` for the
    scores before the linear layer. We use Xavier uniform weights and zero
    biases, matching the MetaBCI initialization [metaconvca]_.

    Parameters
    ----------
    n_filters_signal : int, default=16
        Number of filters in the first signal convolution.
    n_filters_template : int, default=40
        Number of filters in the first template convolution.
    kernel_size : int, default=9
        Odd temporal kernel length in samples.
    drop_prob : float, default=0.75
        Dropout on projected trials.
    template_drop_prob : float, default=0.15
        Independent dropout on the projected references of each trial.
    activation : type of nn.Module, default=nn.Identity
        Activation after each branch's last convolution.
    norm_eps : float, default=1e-6
        Lower bound on each projected trace norm, at least the smallest
        normal float32 value.
    identity_init : bool, default=False
        Initialize the trainable classifier to pass through scores in class
        order. Extra rows or columns start at zero for rectangular heads.
    reference_frequencies : tuple of float or None, default=None
        For a synthetic reference bank, supply distinct frequencies in Hz
        and ``sfreq``. Each reference is a sine wave repeated over electrodes.
        The number of frequencies fixes K even when replacing the classifier.
        A checkpoint requires the same frequencies in the same order,
        sampling rate and number of samples.
        Otherwise fit one training mean per output before the first forward.

    References
    ----------
    .. [li2020convca] Li, Y., Xiang, J., & Kesavadas, T. (2020).
       Convolutional Correlation Analysis for Enhancing the Performance of
       SSVEP-Based Brain-Computer Interface. https://doi.org/10.1109/TNSRE.2020.3038718
    .. [dgconvca] DG4BCI, ConvCA.
       https://github.com/wzwvv/DG4BCI/blob/6a0c3b2ee640283f3ce7110593da9e59d4b003f4/Synthetic_Data_Generation/Model_based/SSVEP_AUG/Models/DeepL/ConvCA.py
    .. [metaconvca] MetaBCI, ConvCA.
       https://github.com/TBC-TJU/MetaBCI/blob/83a9fe4e94583e43a5d93274dc3fd041f076523c/metabci/brainda/algorithms/deep_learning/convca.py
    """

    _time_axis = "fixed"  # fixed: templates
    _channel_axis = "fixed"  # fixed: signal_cnn, templates

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_filters_signal: int = 16,
        n_filters_template: int = 40,
        kernel_size: int = 9,
        drop_prob: float = 0.75,
        template_drop_prob: float = 0.15,
        activation: type[nn.Module] = nn.Identity,
        norm_eps: float = 1e-6,
        identity_init: bool = False,
        reference_frequencies: tuple[float, ...] | None = None,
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
        for name, size in (
            ("n_chans", self.n_chans),
            ("n_outputs", self.n_outputs),
            ("n_filters_signal", n_filters_signal),
            ("n_filters_template", n_filters_template),
            ("kernel_size", kernel_size),
        ):
            if not isinstance(size, int) or size < 1:
                raise ValueError(f"{name} must be a positive integer, got {size}.")
        if not isinstance(self.n_times, int) or self.n_times < 2:
            raise ValueError(f"n_times must be at least 2, got {self.n_times}.")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}.")
        for name, prob in (
            ("drop_prob", drop_prob),
            ("template_drop_prob", template_drop_prob),
        ):
            if not 0 <= prob <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {prob}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )
        if (
            not torch.finfo(torch.float32).tiny
            <= norm_eps
            <= torch.finfo(torch.float32).max
        ):
            raise ValueError(
                f"norm_eps must be a positive normal float32, got {norm_eps}."
            )
        if not isinstance(identity_init, bool):
            raise ValueError(f"identity_init must be a bool, got {identity_init!r}.")
        self.norm_eps = float(norm_eps)
        self.identity_init = identity_init
        self.use_sines = reference_frequencies is not None
        c = self.n_chans
        if reference_frequencies is not None:
            freqs = reference_frequencies
            if (
                not isinstance(freqs, (list, tuple))
                or not freqs
                or not math.isfinite(self.sfreq)
                or not all(isinstance(f, (float, int)) for f in freqs)
                or len(set(freqs)) != len(freqs)
                or not all(0 < f < self.sfreq / 2 for f in freqs)
            ):
                raise ValueError(
                    f"reference_frequencies must contain distinct frequencies in (0, sfreq/2), got {freqs}."
                )
            self._sine_spec = (
                float(self.sfreq),
                float(self.n_times),
                *map(float, freqs),
            )
            bank = self._sine_bank()
        else:
            bank = torch.zeros(self.n_outputs, c, self.n_times)
        # Save the bank through get_extra_state so loading validates its mode first.
        self.register_buffer("templates", bank, persistent=False)
        self.templates_fitted = False
        # Same padding splits the C-1 rows with the extra row at the bottom.
        spatial = ((c - 1) // 2, c // 2)
        pad = kernel_size // 2
        self.signal_cnn = nn.Sequential(
            nn.ZeroPad2d((pad, pad, *spatial)),
            nn.Conv2d(1, n_filters_signal, (c, kernel_size)),
            nn.ZeroPad2d((0, 0, *spatial)),
            nn.Conv2d(n_filters_signal, 1, (c, 1)),
            nn.Conv2d(1, 1, (c, 1)),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.template_cnn = nn.Sequential(
            nn.Conv2d(c, n_filters_template, (1, kernel_size), padding=(0, pad)),
            nn.Conv2d(n_filters_template, 1, (1, kernel_size), padding=(0, pad)),
            activation(),
        )
        self.template_dropout = nn.Dropout(template_drop_prob)
        self.final_layer = nn.Linear(bank.size(0), self.n_outputs)
        self._init_parameters()

    def _sine_bank(self) -> torch.Tensor:
        """Construct the configured reference waveforms, including after to_empty."""
        phase = torch.arange(self.n_times) * (2 * math.pi / self.sfreq)
        waves = torch.sin(torch.tensor(self._sine_spec[2:])[:, None] * phase)
        return waves[:, None].repeat(1, self.n_chans, 1)

    def get_extra_state(self) -> torch.Tensor:
        """Store a sine specification or the fitted means as a single tensor."""
        if self.use_sines:
            return torch.tensor(self._sine_spec, dtype=torch.float64)
        # An empty bank denotes an unfitted model.
        if self.templates_fitted:
            return self.templates.detach()
        return self.templates.new_empty(0, self.n_chans, self.n_times)

    def set_extra_state(self, state: torch.Tensor) -> None:
        """Validate the reference geometry before replacing any training means."""
        if state.dtype == torch.bool:
            raise RuntimeError("The legacy ConvCA checkpoint lacks reference metadata.")
        if self.use_sines:
            if not torch.equal(state.cpu(), self.get_extra_state()):
                raise RuntimeError(
                    "Checkpoint and model must match reference_frequencies, sfreq and n_times."
                )
            self.templates.copy_(self._sine_bank())
            return
        if state.ndim != 3 or state.shape[1:] != self.templates.shape[1:]:
            raise RuntimeError(
                "Checkpoint and model disagree on reference_frequencies mode or template shape."
            )
        if state.size(0) == 0:
            self.templates.zero_()
            self.templates_fitted = False
            return
        if state.shape != self.templates.shape:
            raise RuntimeError("Checkpoint template count must match n_outputs.")
        self.templates.copy_(state)
        self.templates_fitted = True

    def _init_parameters(self) -> None:
        self.apply(
            partial(
                init_weights_, weights={(nn.Conv2d, nn.Linear): nn.init.xavier_uniform_}
            )
        )
        if self.identity_init and isinstance(self.final_layer, nn.Linear):
            nn.init.eye_(self.final_layer.weight)
        if not self.use_sines:
            self.templates.zero_()
            self.templates_fitted = False

    def reset_head(self, n_outputs: int) -> None:
        """Replace the readout and invalidate all empirical templates."""
        self._set_n_outputs(n_outputs)
        if not self.use_sines:
            self.templates = self.templates.new_zeros(
                n_outputs, self.n_chans, self.n_times
            )
            self.templates_fitted = False
        self.final_layer = nn.Linear(self.templates.size(0), n_outputs)
        rule = nn.init.eye_ if self.identity_init else nn.init.xavier_uniform_
        init_weights_(self.final_layer, weights={nn.Linear: rule})

    @torch.no_grad()
    def fit_templates(
        self, X: torch.Tensor | ArrayLike, y: torch.Tensor | ArrayLike
    ) -> ConvCA:
        """Compute one class mean from the training portion of a single fold.

        Parameters
        ----------
        X : array-like, shape (trials, channels, samples)
            Finite floating-point training trials with no flat traces.
        y : array-like, shape (trials,)
            Integer labels covering every index from zero through n_outputs-1.

        Returns
        -------
        self : ConvCA
            Model with stored class means. A failed refit invalidates the bank.
        """
        if self.use_sines:
            raise ValueError("Omit reference_frequencies to fit templates.")
        self.templates_fitted = False
        self.templates.zero_()
        x = torch.as_tensor(X)
        labels = torch.as_tensor(y, device=x.device)
        if (
            x.ndim != 3
            or x.shape[1:] != self.templates.shape[1:]
            or not x.is_floating_point()
        ):
            raise ValueError(
                f"Expected floating trials of shape (batch, {self.n_chans}, {self.n_times}), got {x.shape}, {x.dtype}."
            )
        indices = torch.arange(self.templates.size(0), device=x.device)
        if (
            labels.shape != (len(x),)
            or labels.dtype
            not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
            or not torch.equal(labels.unique(), indices)
        ):
            raise ValueError(
                "Integer labels must cover 0 through n_outputs - 1, one per trial."
            )
        _validate_traces(x, "trials")
        means = torch.stack([x[labels == k].mean(dim=0) for k in indices]).to(
            self.templates
        )
        _validate_traces(means, "templates")
        self.templates.copy_(means)
        self.templates_fitted = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != self.templates.shape[1:]:
            raise ValueError(
                "Expected trials with the template channel count and length."
            )
        if not self.use_sines and not self.templates_fitted:
            raise RuntimeError(
                "Call fit_templates on the training fold before prediction."
            )
        # Collapse electrodes to a projected trial (B, 1, 1, T).
        signal = self.signal_cnn(x.unsqueeze(1))
        # Filter the shared bank once per batch (1, 1, K, T).
        refs = self.template_cnn(self.templates.transpose(0, 1).unsqueeze(0))
        # Draw independent dropout masks for each trial (B, 1, K, T).
        refs = self.template_dropout(refs.expand(x.size(0), -1, -1, -1))
        # Use at least float32 so the norm floor survives rounding.
        dtype = torch.promote_types(signal.dtype, torch.float32)
        # Unit-normalize each temporal trace, preserving both shapes.
        signal = F.normalize(signal.to(dtype), dim=-1, eps=self.norm_eps)
        # Normalize each reference independently (B, 1, K, T).
        refs = F.normalize(refs.to(dtype), dim=-1, eps=self.norm_eps)
        # Match each trial to all references (B, K).
        scores = (signal @ refs.transpose(-1, -2)).flatten(1)
        # Learn a linear combination of scores (B, n_outputs).
        return self.final_layer(scores.to(x.dtype))


def _validate_traces(x: torch.Tensor, name: str) -> None:
    if not torch.isfinite(x).all() or (x.amax(-1) == x.amin(-1)).any():
        raise ValueError(f"Expected finite, non-flat electrode traces in {name}.")
