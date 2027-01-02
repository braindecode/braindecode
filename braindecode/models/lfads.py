# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#          Andrew R. Sedler, Mohammad Reza Keshtkaran, Chethan Pandarinath
#          (original LFADS, AutoLFADS and lfads-torch)
#
# License: MIT
# Adapted from https://github.com/arsedler9/lfads-torch at 9ebe3c8 (MIT).
# Copyright (c) 2021 Andrew Sedler
"""LFADS, the sequential variational autoencoder that AutoLFADS tunes."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from pydantic import NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn
from torch.distributions import Independent, Normal, kl_divergence

from braindecode._validation import Probability
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import SubjectLayers


class LFADS(EEGModuleMixin, nn.Module, license="mit"):
    r"""LFADS from Sussillo et al. (2016) and Pandarinath et al. (2018), as tuned by AutoLFADS (Keshtkaran et al. 2022) [sussillo2016]_ [pandarinath2018]_ [keshtkaran2022]_.

    :bdg-secondary:`Recurrent`

    :Application: Neural population dynamics (spikes)
    :Modality: Spikes
    :Task: Prediction
    :Sampling rate: 100 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``LFADS(n_chans=50, n_outputs=50, n_times=100, sfreq=100)``

    .. figure:: ../_static/model/lfads_arch.png
       :align: center
       :alt: LFADS architecture
       :width: 100%

       Overview of LFADS and AutoLFADS: (a) bidirectional IC and CI encoders
       map binned spikes to the generator's initial condition and the
       controller's inferred inputs, unrolling low-dimensional factors and
       Poisson firing rates; (b-e) coordinated dropout prevents single-trial
       spike overfitting during population-based training. Reproduced from
       Fig. 1 of [keshtkaran2022]_ (PMC9825111).

    .. versionadded:: 2.2

    Latent Factor Analysis via Dynamical Systems infers single-trial firing
    rates from binned spike counts with a sequential variational
    autoencoder: an encoder infers the initial condition of a generator RNN
    whose state, read out through low-dimensional factors, gives the log
    firing rates; an optional controller RNN infers time-varying inputs to the
    generator. AutoLFADS is LFADS trained with coordinated dropout and its
    regularization tuned by population-based training; both are training
    procedures, outside this module. The implementation follows lfads-torch
    (Sedler & Pandarinath, 2023; github.com/arsedler9/lfads-torch, commit
    9ebe3c8, MIT), the authors' PyTorch reimplementation of AutoLFADS.

    .. rubric:: Architecture Overview

    .. code-block:: text

        spike counts (batch, n_chans, n_times)
          -> dropout
          [stitching] the session's linear read-in      (batch, fac_dim, n_times)
          -> bidirectional IC encoder GRU               final states (batch, 2 ic_enc_dim)
          -> dropout, linear: IC posterior mean, std    (batch, ic_dim) each
          -> IC sample (or mean), linear                generator state g0 (batch, gen_dim)
          [controller] bidirectional CI encoder GRU     (batch, n_times, 2 ci_enc_dim)
          for each of n_times + n_forward_times steps:
              [controller GRU(CI, previous factor) -> inferred input u_t]
              generator GRU(u_t) -> dropout -> factor f_t (batch, fac_dim)
          -> linear readout [stitching: the session's]  (batch, n_outputs, n_times + n_forward_times)

    .. rubric:: Macro Components

    ``LFADS.read_in``
        **Operations.** One linear map per recording session, from its channels
        to ``fac_dim`` input factors. Present when ``n_sessions`` is positive.
        **Role.** Gives the shared encoders the same input space in every
        session.

    ``LFADS.ic_encoder``
        **Operations.** Bidirectional clipped GRU over the input, its two final
        states concatenated, dropout, and a linear map to the mean and log
        variance of a diagonal Gaussian posterior (variance floored at
        ``ic_post_var_min``).
        **Role.** Infers the generator's initial condition.

    ``LFADS.ci_encoder``, ``LFADS.con_cell``
        **Operations.** A bidirectional GRU encodes the input (forward states
        lagged by ``ci_lag`` bins); at each step the controller GRU reads it
        with the previous factor and gives the mean and log variance of the
        inferred input. Present when ``ci_enc_dim``, ``con_dim`` and ``co_dim``
        are positive.
        **Role.** Infers inputs that perturb the dynamics (non-autonomous
        systems).

    ``LFADS.gen_cell``, ``LFADS.fac_linear``
        **Operations.** Clipped GRU generator, dropout, and a bias-free linear
        map with unit-norm rows to the factors.
        **Role.** Models the population dynamics.

    ``LFADS.final_layer``
        **Operations.** Linear map from the factors to log firing rates, one
        per session when ``n_sessions`` is positive.
        **Role.** Poisson rates of the observed neurons.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** recurrent over the bins; ``n_forward_times`` more bins are
      generated after the input (forward prediction).
    - **Spatial:** the encoders read the whole population at each bin.
    - **Spectral:** none.

    .. rubric:: Additional Mechanisms

    - Every GRU is lfads-torch's ``ClippedGRUCell``: the reset gate scales the
      recurrent product (TensorFlow's convention), the recurrent bias is fixed
      at zero, the state is clipped to ``[-cell_clip, cell_clip]``.
    - The KL penalties (:meth:`kl_ic`, :meth:`kl_co`) use a Gaussian IC prior
      with a learned mean and fixed variance ``ic_prior_var``, and an
      autoregressive (AR(1)) prior on the inferred inputs with learned time
      constants and noise variances (``co_prior_tau``, ``co_prior_var``);
      :meth:`l2_penalty` is lfads-torch's recurrent-kernel L2.
    - :meth:`kl_co` draws new inputs from the posterior, as lfads-torch. The
      2018 code uses the inputs that the generator received, on which the
      posterior of the next bins depends (the controller reads the factors):
      ``forward(x, return_inputs=True)`` returns them, for ``kl_co``.
    - In eval mode the posteriors are not sampled (their means are used)
      unless ``forward(x, sample_posteriors=True)``; the reference averages
      the rates of 50 posterior samples.
    - With ``n_sessions``, the model is stitched over recording sessions with
      different neurons ("dynamic neural stitching" [pandarinath2018]_): each
      session has its own read-in and readout, everything else is shared.
      Pad the trials with zeros to ``n_chans`` channels: a padded channel adds
      nothing to the read-in, and its log rates must be left out of the loss.
      The paper sets each read-in by principal components regression on
      condition-averaged rates, keeps it fixed
      (``model.read_in.requires_grad_(False)``) and starts each readout at its
      transpose; here both start at random.

    Parameters
    ----------
    n_forward_times : int
        Bins generated after the input window (``recon_seq_len -
        encod_seq_len``).
    ic_enc_dim : int
        Width of each direction of the IC encoder (``ic_enc_dim``).
    ci_enc_dim : int
        Width of each direction of the controller-input encoder
        (``ci_enc_dim``); ``0`` without controller.
    con_dim : int
        Width of the controller (``con_dim``); ``0`` without controller.
    co_dim : int
        Dimension of the inferred inputs (``co_dim``); ``0`` without
        controller.
    ic_dim : int
        Dimension of the initial condition (``ic_dim``).
    gen_dim : int
        Width of the generator (``gen_dim``).
    fac_dim : int
        Number of factors (``fac_dim``).
    ci_lag : int
        Lag, in bins, of the forward controller-input encoding (``ci_lag``).
    cell_clip : float
        Clip of every GRU state (``cell_clip``).
    ic_post_var_min : float
        Floor of the IC posterior variance (``ic_post_var_min``).
    ic_prior_var : float
        Variance of the IC prior (its mean is learned, initialized at 0).
    co_prior_tau : float
        Initial time constant, in bins, of the AR(1) prior of the inputs.
    co_prior_var : float
        Initial noise variance of the AR(1) prior of the inputs.
    drop_prob : float
        Dropout rate (``dropout_rate``).
    n_sessions : int
        Recording sessions with their own read-in and readout; ``0`` without
        stitching: every trial has the same channels, read by the encoders
        directly.

    References
    ----------
    .. [sussillo2016] Sussillo, D., Jozefowicz, R., Abbott, L. F., &
       Pandarinath, C. (2016). LFADS - Latent Factor Analysis via Dynamical
       Systems. arXiv:1608.06315.
    .. [pandarinath2018] Pandarinath, C., O'Shea, D. J., Collins, J.,
       Jozefowicz, R., Stavisky, S. D., Kao, J. C., ... & Sussillo, D. (2018).
       Inferring single-trial neural population dynamics using sequential
       auto-encoders. Nature Methods, 15, 805-815.
    .. [keshtkaran2022] Keshtkaran, M. R., Sedler, A. R., Chowdhury, R. H.,
       Tandon, R., Basrai, D., Nguyen, S. L., ... & Pandarinath, C. (2022). A
       large-scale neural network training framework for generalized
       estimation of single-trial population dynamics. Nature Methods, 19,
       1572-1577.
    """

    __constants__ = ["use_con"]  # TorchScript compiles the taken branches only
    _time_axis = "fixed"  # fixed: the generator unrolls n_times + n_forward_times steps
    _channel_axis = "fixed"  # fixed: ic_encoder.fwd.weight_ih

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_forward_times: NonNegativeInt = 0,
        ic_enc_dim: PositiveInt = 100,
        ci_enc_dim: NonNegativeInt = 80,
        con_dim: NonNegativeInt = 80,
        co_dim: NonNegativeInt = 4,
        ic_dim: PositiveInt = 100,
        gen_dim: PositiveInt = 100,
        fac_dim: PositiveInt = 40,
        ci_lag: NonNegativeInt = 1,
        cell_clip: PositiveFloat = 5.0,
        ic_post_var_min: NonNegativeFloat = 1e-4,
        ic_prior_var: PositiveFloat = 0.1,
        co_prior_tau: PositiveFloat = 10.0,
        co_prior_var: PositiveFloat = 0.1,
        drop_prob: Probability = 0.3,
        n_sessions: NonNegativeInt = 0,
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

        controller_dims = (ci_enc_dim, con_dim, co_dim)
        if any(controller_dims) and not all(controller_dims):
            raise ValueError(
                "ci_enc_dim, con_dim and co_dim must all be positive (controller) or "
                f"all 0 (no controller), got {controller_dims}."
            )

        self.use_con = co_dim > 0
        self.n_forward_times = n_forward_times
        self.ic_dim, self.co_dim, self.ci_lag = ic_dim, co_dim, ci_lag
        self.ic_post_var_min = ic_post_var_min
        self.dropout = nn.Dropout(drop_prob)

        # None without stitching, so that TorchScript drops its branches
        self.read_in = (
            _SessionLinear(self.n_chans, fac_dim, n_sessions) if n_sessions else None
        )
        encoder_input_dim = fac_dim if n_sessions else self.n_chans
        self.ic_enc_h0 = nn.Parameter(torch.empty(2, 1, ic_enc_dim))
        self.ic_encoder = _BidirectionalClippedGRU(
            encoder_input_dim, ic_enc_dim, cell_clip
        )
        self.ic_linear = nn.Linear(2 * ic_enc_dim, 2 * ic_dim)
        if self.use_con:
            self.ci_enc_h0 = nn.Parameter(torch.empty(2, 1, ci_enc_dim))
            self.ci_encoder = _BidirectionalClippedGRU(
                encoder_input_dim, ci_enc_dim, cell_clip
            )
            self.con_h0 = nn.Parameter(torch.empty(1, con_dim))
            self.con_cell = _ClippedGRUCell(
                2 * ci_enc_dim + fac_dim, con_dim, cell_clip, scale_dim=None
            )
            self.co_linear = nn.Linear(con_dim, 2 * co_dim)
            # AR(1) prior of the inferred inputs: log time constants, log noise variances
            self.co_prior_logtau = nn.Parameter(torch.empty(co_dim))
            self.co_prior_lognvar = nn.Parameter(torch.empty(co_dim))
        self.ic_to_g0 = nn.Linear(ic_dim, gen_dim)
        self.gen_cell = _ClippedGRUCell(co_dim, gen_dim, cell_clip, scale_dim=None)
        self.fac_linear = _KernelNormalizedLinear(gen_dim, fac_dim, bias=False)
        self.final_layer = (
            _SessionLinear(fac_dim, self.n_outputs, n_sessions)
            if n_sessions
            else nn.Linear(fac_dim, self.n_outputs)
        )
        # IC prior: learned mean, fixed log variance
        self.ic_prior_mean = nn.Parameter(torch.empty(ic_dim))
        self.register_buffer(
            "ic_prior_logvar", torch.full((ic_dim,), math.log(ic_prior_var))
        )
        self.co_prior_tau, self.co_prior_var = co_prior_tau, co_prior_var
        self._init_parameters()

    def _init_parameters(self) -> None:
        """lfads-torch's initialization: N(0, 1 / fan-in) linears with zero
        biases (``init_linear_``, ``FanInLinear``), zero initial hidden states,
        the clipped GRU cells' own, the IC prior mean at 0 and the AR(1) prior
        at its initial values."""
        nn.init.zeros_(self.ic_enc_h0)
        linears = [self.ic_linear, self.ic_to_g0, self.fac_linear]
        if self.read_in is None:  # _SessionLinear starts at N(0, 1 / fan-in) itself
            linears.append(self.final_layer)
        if self.use_con:
            nn.init.zeros_(self.ci_enc_h0)
            nn.init.zeros_(self.con_h0)
            linears.append(self.co_linear)
            nn.init.constant_(self.co_prior_logtau, math.log(self.co_prior_tau))
            nn.init.constant_(self.co_prior_lognvar, math.log(self.co_prior_var))
        for linear in linears:
            nn.init.normal_(linear.weight, std=1 / math.sqrt(linear.in_features))
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)
        nn.init.zeros_(self.ic_prior_mean)

    def forward(
        self,
        x: torch.Tensor,
        sample_posteriors: bool | None = None,
        return_posteriors: bool = False,
        session_ids: torch.Tensor | None = None,
        return_inputs: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ):
        """Log firing rates of the binned spike counts ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Spike counts, shape ``(batch, n_chans, n_times)``.
        sample_posteriors : bool or None
            Sample the IC and input posteriors, or use their means. ``None``
            samples in training mode only; ``False`` gives the deterministic
            model, lfads-torch's ``variational: False``.
        return_posteriors : bool
            Also return the posterior parameters, for :meth:`kl_ic` and
            :meth:`kl_co`.
        session_ids : torch.Tensor or None
            Session of each trial, integers in ``[0, n_sessions)``, shape
            ``(batch,)``. Required with ``n_sessions``, refused without.
        return_inputs : bool
            Also return the posterior parameters and, last, the inferred
            inputs that the generator received: samples of their posterior,
            or its means when it is not sampled.

        Returns
        -------
        torch.Tensor or tuple
            Log firing rates, shape ``(batch, n_outputs, n_times +
            n_forward_times)``; with ``return_posteriors``, also the IC
            posterior mean and std ``(batch, ic_dim)`` and the input posterior
            mean and std ``(batch, n_times + n_forward_times, co_dim)`` (empty
            last axis without controller); with ``return_inputs``, then the
            inferred inputs, of the same shape.
        """
        sample = self.training if sample_posteriors is None else sample_posteriors
        batch_size = x.shape[0]
        # data: (batch, n_chans, n_times), dropped out; its input factors if stitched
        data = self.dropout(x)
        if self.read_in is not None:
            if session_ids is None:
                raise ValueError("session_ids is required with n_sessions > 0.")
            data = self.read_in(data, session_ids)  # (batch, fac_dim, n_times)
        elif session_ids is not None:
            raise ValueError("session_ids needs a model built with n_sessions > 0.")
        data = data.transpose(1, 2)  # (batch, n_times, n_chans or fac_dim)
        # h_n: (batch, 2 ic_enc_dim), final states of both directions
        _, h_n = self.ic_encoder(data, self.ic_enc_h0.expand(-1, batch_size, -1))
        h_n = self.dropout(torch.cat([h_n[0], h_n[1]], dim=1))
        # IC posterior: mean and std, (batch, ic_dim) each
        ic_mean, ic_logvar = self.ic_linear(h_n).split(self.ic_dim, dim=1)
        ic_std = torch.sqrt(torch.exp(ic_logvar) + self.ic_post_var_min)
        ic = ic_mean + ic_std * torch.randn_like(ic_std) if sample else ic_mean
        n_steps = self.n_times + self.n_forward_times
        if self.use_con:
            # ci: (batch, n_steps, 2 ci_enc_dim), forward states lagged, zeros after the input
            ci, _ = self.ci_encoder(data, self.ci_enc_h0.expand(-1, batch_size, -1))
            ci_fwd, ci_bwd = ci.chunk(2, dim=2)
            ci_fwd = F.pad(ci_fwd, (0, 0, self.ci_lag, 0))[:, : self.n_times]
            ci_bwd = F.pad(ci_bwd, (0, 0, 0, self.ci_lag))[:, -self.n_times :]
            ci = F.pad(
                torch.cat([ci_fwd, ci_bwd], dim=2), (0, 0, 0, self.n_forward_times)
            )
            con_state = self.con_h0.expand(batch_size, -1)
        # gen_state: (batch, gen_dim); factor: (batch, fac_dim)
        gen_state = self.ic_to_g0(ic)
        factor = self.fac_linear(self.dropout(gen_state))
        gen_input = x.new_zeros(batch_size, 0)
        factors, co_means, co_stds, gen_inputs = [], [], [], []
        for t in range(n_steps):
            if self.use_con:
                # controller reads the encoded input and the previous factor
                con_input = self.dropout(torch.cat([ci[:, t], factor], dim=1))
                con_state = self.con_cell(con_input, con_state)
                co_mean, co_logvar = self.co_linear(con_state).split(self.co_dim, dim=1)
                co_std = torch.sqrt(torch.exp(co_logvar))
                co_means.append(co_mean)
                co_stds.append(co_std)
                # gen_input: (batch, co_dim), sampled inferred input
                gen_input = (
                    co_mean + co_std * torch.randn_like(co_std) if sample else co_mean
                )
            gen_inputs.append(gen_input)
            gen_state = self.gen_cell(gen_input, gen_state)
            factor = self.fac_linear(self.dropout(gen_state))
            factors.append(factor)
        # log_rates: (batch, n_outputs, n_steps)
        if self.read_in is not None and session_ids is not None:
            log_rates = self.final_layer(torch.stack(factors, dim=2), session_ids)
        else:
            log_rates = self.final_layer(torch.stack(factors, dim=1)).transpose(1, 2)
        if not (return_posteriors or return_inputs):
            return log_rates
        if self.use_con:
            # co_mean, co_std: (batch, n_steps, co_dim)
            co_mean, co_std = torch.stack(co_means, dim=1), torch.stack(co_stds, dim=1)
        else:
            co_mean = co_std = x.new_zeros(batch_size, n_steps, 0)
        if return_inputs:
            inputs = torch.stack(gen_inputs, dim=1)  # (batch, n_steps, co_dim)
            return log_rates, ic_mean, ic_std, co_mean, co_std, inputs
        return log_rates, ic_mean, ic_std, co_mean, co_std

    def kl_ic(self, ic_mean: torch.Tensor, ic_std: torch.Tensor) -> torch.Tensor:
        """Batch mean of the KL divergence from the IC posterior to its prior."""
        posterior = Independent(Normal(ic_mean, ic_std), 1)
        prior = Independent(
            Normal(self.ic_prior_mean, torch.exp(0.5 * self.ic_prior_logvar)), 1
        )
        return kl_divergence(posterior, prior).mean()

    def kl_co(
        self,
        co_mean: torch.Tensor,
        co_std: torch.Tensor,
        inputs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Batch mean of a one-sample estimate of the KL divergence from the
        input posterior ``(batch, n_steps, co_dim)`` to its AR(1) prior: on
        new inputs (lfads-torch), or on ``inputs``, the sampled ones of
        ``forward(x, return_inputs=True)`` (the 2018 code)."""
        posterior = Independent(Normal(co_mean, co_std), 2)
        sample = posterior.rsample() if inputs is None else inputs
        alphas = torch.exp(-1.0 / torch.exp(self.co_prior_logtau))
        # stationary variance at the first step, innovation variance after
        logpvars = self.co_prior_lognvar - torch.log(1 - alphas**2)
        means = torch.cat(
            [torch.zeros_like(sample[:, :1]), alphas * sample[:, :-1]], dim=1
        )
        stds = torch.exp(0.5 * self.co_prior_lognvar).expand_as(sample).clone()
        stds[:, 0] = torch.exp(0.5 * logpvars)
        prior = Independent(Normal(means, stds), 2)
        return (posterior.log_prob(sample) - prior.log_prob(sample)).mean()

    def l2_penalty(self, gen_scale: float, con_scale: float) -> torch.Tensor:
        """lfads-torch's L2 penalty of the generator and controller recurrent
        kernels, weighted and normalized by their number of elements."""
        kernels = [(self.gen_cell.weight_hh, gen_scale)]
        if self.use_con:
            kernels.append((self.con_cell.weight_hh, con_scale))
        penalty = sum(w * 0.5 * k.pow(2).sum() for k, w in kernels if w > 0)
        size = sum(k.numel() for k, w in kernels if w > 0)
        return penalty / (size + 1e-8)


class _SessionLinear(SubjectLayers):
    """``SubjectLayers`` with a bias: one linear map ``(batch, in, time) ->
    (batch, out, time)`` per session, chosen by each trial's id.

    Parameters
    ----------
    in_channels, out_channels, n_sessions : int
        Sizes; the weights start at N(0, 1 / in_channels), the biases at 0.
    """

    def __init__(self, in_channels: int, out_channels: int, n_sessions: int):
        super().__init__(in_channels, out_channels, n_sessions)
        self.bias = nn.Parameter(torch.zeros(n_sessions, out_channels))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        super().reset_parameters()
        if hasattr(self, "bias"):
            self.bias.zero_()

    def forward(self, x: torch.Tensor, subjects: torch.Tensor) -> torch.Tensor:
        # each trial's weights (batch, out, in) and bias (batch, out, 1)
        weights = self.weights.index_select(0, subjects).transpose(1, 2)
        bias = self.bias.index_select(0, subjects).unsqueeze(2)
        return torch.baddbmm(bias, weights, x)


class _KernelNormalizedLinear(nn.Linear):
    """Linear map ``(..., in) -> (..., out)`` whose weight rows are L2-normalized."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, F.normalize(self.weight, dim=1), self.bias)


class _ClippedGRUCell(nn.GRUCell):
    """lfads-torch's clipped GRU cell: ``(batch, input_size)`` and
    ``(batch, hidden_size)`` to the next ``(batch, hidden_size)`` state.

    Steps: the input and recurrent products of the update and reset gates, the
    reset gate applied to the state before its candidate product, the state
    clipped to ``[-clip, clip]``. The recurrent bias stays at zero; weights
    are N(0, 1 / fan) with fan ``scale_dim`` (encoders: input + hidden) or
    the input and hidden sizes, the input bias 1 on both gates and 0 on the
    candidate.

    Parameters
    ----------
    input_size, hidden_size : int
        GRU sizes.
    clip : float
        State clip.
    scale_dim : int or None
        Fan of both weight initializations; None uses the input and hidden
        sizes.
    """

    def __init__(
        self, input_size: int, hidden_size: int, clip: float, scale_dim: int | None
    ):
        super().__init__(input_size, hidden_size, bias=True)
        self.bias_hh.requires_grad_(False)
        self.clip = clip
        self.scale_dim = scale_dim
        self.reset_parameters()

    def reset_parameters(self) -> None:
        scale_dim = getattr(self, "scale_dim", None)
        ih_fan = scale_dim or max(self.input_size, 1)
        hh_fan = scale_dim or self.hidden_size
        nn.init.normal_(self.weight_ih, std=1 / math.sqrt(ih_fan))
        nn.init.normal_(self.weight_hh, std=1 / math.sqrt(hh_fan))
        nn.init.ones_(self.bias_ih)
        with torch.no_grad():
            self.bias_ih[-self.hidden_size :] = 0.0
        nn.init.zeros_(self.bias_hh)

    def forward(
        self, x: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> torch.Tensor:
        if hidden is None:
            hidden = x.new_zeros(x.shape[0], self.hidden_size)
        # x_z, x_r, x_n: (batch, hidden_size) input contributions
        x_z, x_r, x_n = (x @ self.weight_ih.T + self.bias_ih).chunk(3, dim=1)
        weight_zr, weight_n = self.weight_hh.split(
            [2 * self.hidden_size, self.hidden_size]
        )
        bias_zr, bias_n = self.bias_hh.split([2 * self.hidden_size, self.hidden_size])
        h_z, h_r = (hidden @ weight_zr.T + bias_zr).chunk(2, dim=1)
        z = torch.sigmoid(x_z + h_z)
        r = torch.sigmoid(x_r + h_r)
        # candidate: reset gate applied to the state before the product
        n = torch.tanh(x_n + (r * hidden) @ weight_n.T + bias_n)
        hidden = z * hidden + (1 - z) * n
        return hidden.clamp(-self.clip, self.clip)

    def unroll(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """States ``(batch, time, hidden_size)`` over ``(batch, time, input_size)``."""
        states = []
        for step in x.unbind(1):
            hidden = self(step, hidden)
            states.append(hidden)
        return torch.stack(states, dim=1)


class _BidirectionalClippedGRU(nn.Module):
    """Forward and backward clipped GRUs over ``(batch, time, input_size)``:
    outputs ``(batch, time, 2 hidden_size)`` and final states
    ``(2, batch, hidden_size)``.

    Parameters
    ----------
    input_size, hidden_size : int
        GRU sizes.
    clip : float
        State clip.
    """

    def __init__(self, input_size: int, hidden_size: int, clip: float):
        super().__init__()
        self.fwd = _ClippedGRUCell(
            input_size, hidden_size, clip, scale_dim=input_size + hidden_size
        )
        self.bwd = _ClippedGRUCell(
            input_size, hidden_size, clip, scale_dim=input_size + hidden_size
        )

    def forward(
        self, x: torch.Tensor, h_0: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fwd = self.fwd.unroll(x, h_0[0])
        bwd = self.bwd.unroll(x.flip(1), h_0[1])
        finals = torch.stack([fwd[:, -1], bwd[:, -1]])
        # backward outputs flipped back to forward time
        return torch.cat([fwd, bwd.flip(1)], dim=2), finals
