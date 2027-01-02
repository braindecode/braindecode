# Authors: Charlotte Genevier Wyman (original implementation)
#          Bruno Aristimunha <b.aristimunha@gmail.com> (braindecode adaptation)
#
# License: MIT
# Adapted from https://github.com/cgenevier/ERP-XTTN (MIT).
"""ERP-XTTN prototype-guided cross-attention classifier for ERP EEG decoding."""

from __future__ import annotations

import logging
import math
from typing import Annotated

import numpy as np
import torch
import torch.nn.functional as F
from numpy.linalg import eigh
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    check_divisible,
    check_n_chans,
)

_LOGGER = logging.getLogger(__name__)


class ERPXTTN(EEGModuleMixin, nn.Module, license="mit"):
    r"""ERPXTTN from Genevier Wyman et al (2026) [wyman2026erpxttn]_.

    :bdg-info:`Attention/Transformer` :bdg-warning:`Interpretability`

    :Application: ERP
    :Modality: EEG
    :Task: Classification
    :Sampling rate: 256 Hz
    :Inputs: n_chans, n_outputs, n_times, sfreq

    .. figure:: ../_static/model/erpxttn_arch.png
       :align: center
       :alt: ERPXTTN Architecture
       :width: 640px

    .. versionadded:: 2.2

    PyTorch implementation of **ERP-XTTN** (*Interpretable Prototype-Guided
    Cross-Attention for Cross-Subject ERP Classification*, v3 peak-unit /
    grounded-readout architecture) from Genevier Wyman & Hirshfield
    (*Journal of Neural Engineering*, 2026) [wyman2026erpxttn]_, adapted from
    the official MIT-licensed implementation
    (``cgenevier/ERP-XTTN``).

    .. rubric:: Architecture Overview

    ``ERPXTTN`` decomposes each EEG trial into up to ``max_peaks`` detected
    single-trial peak units on a configured detection channel and routes them
    through learned QK-only cross-attention to ``K <= max_k`` training-fold
    difference-wave ERP prototypes. The classification logit is produced by a
    fixed grounded bilinear readout pairing learned routing weights
    :math:`a_{p, k}` with fixed native-width whitened-cosine matches
    :math:`m_{p, k}`::

        (batch, n_chans, n_times)
          ├──> detect_ch Gaussian smoothing + ± peak detection (NMS + prominence)
          │      + inflection-bounded windows -> mask (B, P), center (B, P), bounds (B, P, 2)
          │
          ├──> Routing pathway (width = patch_size):
          │      resample valid peaks -> emb (B, P, C, patch_size)
          │      -> patch_proj + activation + interpolated pos_embed + Dropout
          │      -> optional masked peak_mixer (Pre-LN MHSA + residual) -> z (B, P, D)
          │      -> router QK cross-attention against K prototype keys -> a (B, P, K)
          │
          └──> Grounded match pathway (native prototype width w_k):
                 resample peak window -> joint whitener Σ_k^(-1/2) -> cosine m (B, P, K)
          │
          └──> Grounded bilinear readout:
                 routing_score = Σ_{p,k} (a · m · mask) / max(1, Σ_p mask) -> (B, 1)
                 -> final_layer -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``ERPXTTN.patch_proj``, ``ERPXTTN.activation``, and ``ERPXTTN.pos_embed``
      **(Shared Peak and Prototype Patch Encoder)**

      - *Operations:* Flattens each ``(n_chans, patch_size)`` resampled peak
        segment (or compact prototype key ``proto_seg``) and projects it via
        :class:`torch.nn.Linear` followed by ``activation`` (default
        :class:`torch.nn.Identity`). Adds linearly interpolated entries from
        the learnable positional grid ``pos_embed`` of shape
        ``(max(1, n_times // patch_size), embed_dim)`` at each peak's center
        index (or the prototype window midpoint patch index).
      - *Role:* Encodes variable-width ERP deflections and prototype templates
        into a shared ``embed_dim`` routing space without conflating the
        embedding width (``patch_size``) with the physiological matching width.

    - ``ERPXTTN.peak_mixer`` **(Masked Peak Self-Attention, optional)**

      - *Operations:* Pre-norm multi-head self-attention with residual
        connection over the ``max_peaks`` trial tokens, masking padded slots
        so only detected peaks attend to each other while keeping all-masked
        silent trials finite in both forward and backward passes. Disabled
        when ``use_self_attn=False``.
      - *Role:* Contextualizes each detected peak against other deflections in
        the same trial before prototype routing.

    - ``ERPXTTN.router`` **(QK-Only Prototype Cross-Attention)**

      - *Operations:* Applies separate :class:`torch.nn.LayerNorm` layers to
        peak queries and prototype keys, computes multi-head scaled dot-product
        scores clamped to ``[-score_clamp, score_clamp]`, and averages softmax
        routing probabilities across heads:
        :math:`a_{b,p,k} = \frac{1}{H}\sum_{h=1}^{H}\mathrm{softmax}_k\!\left(\mathrm{clip}\!\left(\frac{q_{b,h,p}\cdot k_{b,h,k}}{\sqrt{d_h}}, -c, c\right)\right)`.
        There is no learned value projection.
      - *Role:* Routes each trial peak to the most relevant ERP component
        prototype while forcing the decision to pass through the fixed
        physiological match :math:`m_{b,p,k}`.

    - ``ERPXTTN.final_layer`` **(Grounded Readout Calibration Head)**

      - *Operations:* Maps the scalar per-trial grounded routing score
        :math:`s_b = \frac{1}{\max(1, \sum_p \text{mask}_{b,p})} \sum_{p,k} a_{b,p,k} m_{b,p,k} \text{mask}_{b,p}`
        through :class:`torch.nn.Linear` ``(1 -> n_outputs)``. For binary
        single-logit decoding (``n_outputs=1``), its weight and bias match the
        reference ``match_scale`` (initialized to ``match_scale_init``) and
        ``match_bias`` (initialized to ``0.0``) exactly.
      - *Role:* Calibrates the logit scale and offset without changing which
        prototype a peak matches.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** On-device Gaussian smoothing of the detection channel
      followed by positive/negative peak detection (minimum spacing
      ``trial_min_distance_ms``, prominence ``peak_prominence``) and
      inflection-bounded segmentation, with continuous linear interpolation
      over ``pos_embed``.
    - **Spatial:** Joint spatiotemporal linear projection across all
      ``n_chans`` electrodes in ``patch_proj``, joint spatiotemporal whitening
      :math:`\Sigma_k^{-1/2}` over ``n_chans * w_k`` in the grounded cosine
      match, and channel-resolved / pairwise bipolar matched-filter projections
      via :meth:`compute_mf_channel`.
    - **Spectral:** Implicitly governed by the input ERP bandpass preprocessing
      (e.g., 1–10 Hz in [wyman2026erpxttn]_) and the Gaussian smoothing kernel
      standard deviations ``trial_smooth_sigma`` and ``proto_smooth_sigma``.

    .. rubric:: Additional Mechanisms

    - **Two-stage prototype fitting (:meth:`set_prototypes`):** Before
      training each cross-validation fold, call
      ``model.set_prototypes(X_train, y_train)`` using training-fold trials
      only to extract up to ``max_k`` difference-wave prototypes, zero-crossing
      windows, shrinkage-regularized joint whiteners, and matched-filter
      templates. Prior to calling :meth:`set_prototypes`, prototype widths are
      zero so the match tensor ``m`` is zero and ``forward`` remains finite.
    - **Grounded amplitude factors (:meth:`compute_mf`,
      :meth:`compute_mf_channel`):** Expose fixed raw projections onto each
      prototype window (scalar, per-channel, and all pairwise bipolar
      contrasts) for external Stage-2 late fusion (e.g., LOSO logistic
      regression); Stage-2 fusion is performed outside this ``nn.Module``.
    - **Static-shape on-device tokenization:** Peak NMS uses a fixed worst-case
      iteration bound and static ``(batch, max_peaks)`` gathers rather than
      dynamic host-synchronized indexing, preserving exact parity with the
      reference while remaining compatible with ``torch.jit.script``,
      ``torch.export``, ``torch.compile``, ONNX export, and ``meta`` tensors.

    Parameters
    ----------
    embed_dim : int, default=64
        Token embedding width (``d_model`` in the reference). Must be divisible
        by ``n_heads``.
    n_heads : int, default=4
        Number of attention heads in peak self-attention and prototype
        cross-attention (``num_heads`` in the reference).
    patch_size : int, default=8
        Width to which every peak and prototype segment is linearly resampled
        for the routing embedding (``patch_width`` in the reference). Does not
        change the native matching window width.
    drop_prob : float, default=0.3
        Dropout probability on peak embeddings and self-attention weights
        (``dropout`` in the reference).
    tmin : float, default=0.0
        Epoch start time in seconds, used to report ``detected_windows_ms`` and
        anchor prototype midpoint patch indices.
    peak_prominence : float, default=0.02
        Minimum topographic prominence threshold for both trial peak detection
        and prototype difference-wave peak detection.
    min_window_ms : float, default=40.0
        Minimum prototype zero-crossing window width in milliseconds.
    max_window_ms : float, default=200.0
        Maximum prototype zero-crossing window width in milliseconds; sets the
        allocated whitener buffer width ``w_max``.
    detection_channel : str or None, default=None
        Channel name used for peak detection (defaults to ``"Cz"`` when
        ``None``). Matched against ``chs_info`` when supplied; otherwise falls
        back to index ``min(1, n_chans - 1)``.
    max_k : int, default=4
        Maximum number of difference-wave prototypes extracted per fold.
    max_peaks : int, default=14
        Maximum number of detected peak tokens per trial.
    use_self_attn : bool, default=True
        Whether to apply masked multi-head self-attention across detected peak
        tokens before prototype cross-attention.
    whiten_shrink : float, default=0.9
        Covariance shrinkage factor for the joint spatiotemporal whitener
        :math:`\Sigma = \alpha \hat{\Sigma} + (1 - \alpha)\frac{\mathrm{tr}(\hat{\Sigma})}{D}I`.
    trial_smooth_sigma : float, default=3.0
        Gaussian smoothing standard deviation (in samples) for single-trial
        peak and inflection detection (``TRIAL_SMOOTH_SIGMA`` in the
        reference).
    proto_smooth_sigma : float, default=2.0
        Gaussian smoothing standard deviation (in samples) for training-fold
        grand-average difference-wave prototype detection.
    min_p1_latency_ms : float, default=50.0
        Minimum latency in milliseconds for prototype peaks on the difference
        wave (``MIN_P1_LATENCY_MS`` in the reference).
    trial_min_distance_ms : float, default=40.0
        Minimum inter-peak distance in milliseconds for single-trial peak
        detection.
    proto_min_distance_ms : float, default=80.0
        Minimum inter-peak distance in milliseconds for prototype peak
        detection.
    score_clamp : float, default=10.0
        Symmetric clamp magnitude applied to prototype cross-attention logits
        before softmax.
    match_scale_init : float, default=10.0
        Initial readout scale for ``final_layer`` weights (``match_scale``
        initialization in the reference).
    pos_init_std : float, default=0.02
        Standard deviation of the Gaussian initialization for ``pos_embed``.
    norm_eps : float, default=1e-5
        Numerical epsilon for :class:`torch.nn.LayerNorm`.
    match_eps : float, default=1e-8
        Numerical floor for whitener eigenvalues and cosine/template norms.
    activation : type[nn.Module], default=nn.Identity
        Activation class applied after ``patch_proj``. Defaults to
        :class:`torch.nn.Identity` to match [wyman2026erpxttn]_.

    References
    ----------
    .. [wyman2026erpxttn] Genevier Wyman, C., & Hirshfield, L. (2026).
       ERP-XTTN: Interpretable Prototype-Guided Cross-Attention for
       Cross-Subject ERP Classification. Journal of Neural Engineering.
       https://doi.org/10.1088/1741-2552/ae9f95
    """

    _time_axis = "fixed"
    _channel_axis = "fixed"
    __jit_ignored_attributes__ = [
        *EEGModuleMixin.__jit_ignored_attributes__,
        "detected_windows_ms",
        "channel_names",
    ]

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
        embed_dim: PositiveInt = 64,
        n_heads: PositiveInt = 4,
        patch_size: PositiveInt = 8,
        drop_prob: Probability = 0.3,
        tmin: Annotated[float, Field(allow_inf_nan=False)] = 0.0,
        peak_prominence: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.02,
        min_window_ms: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 40.0,
        max_window_ms: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 200.0,
        detection_channel: str | None = None,
        max_k: PositiveInt = 4,
        max_peaks: PositiveInt = 14,
        use_self_attn: bool = True,
        whiten_shrink: Probability = 0.9,
        trial_smooth_sigma: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 3.0,
        proto_smooth_sigma: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 2.0,
        min_p1_latency_ms: Annotated[
            NonNegativeFloat, Field(allow_inf_nan=False)
        ] = 50.0,
        trial_min_distance_ms: Annotated[
            PositiveFloat, Field(allow_inf_nan=False)
        ] = 40.0,
        proto_min_distance_ms: Annotated[
            PositiveFloat, Field(allow_inf_nan=False)
        ] = 80.0,
        score_clamp: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 10.0,
        match_scale_init: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 10.0,
        pos_init_std: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.02,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        match_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-8,
        activation: type[nn.Module] = nn.Identity,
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

        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        if min_window_ms > max_window_ms:
            raise ValueError(
                f"min_window_ms ({min_window_ms}) must be <= max_window_ms "
                f"({max_window_ms})."
            )
        if detection_channel is not None and (
            not isinstance(detection_channel, str) or not detection_channel
        ):
            raise ValueError(
                f"detection_channel must be a non-empty string or None, got "
                f"{detection_channel!r}."
            )

        self.embed_dim = int(embed_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.embed_dim // self.n_heads
        self.patch_size = int(patch_size)
        self.drop_prob = float(drop_prob)
        self.tmin = float(tmin)
        self.peak_prominence = float(peak_prominence)
        self.min_window_ms = float(min_window_ms)
        self.max_window_ms = float(max_window_ms)
        self.detection_channel = detection_channel
        self.max_k = int(max_k)
        self.K = self.max_k
        self.max_peaks = int(max_peaks)
        self.use_self_attn = bool(use_self_attn)
        self.whiten_shrink = float(whiten_shrink)
        self.trial_smooth_sigma = float(trial_smooth_sigma)
        self.proto_smooth_sigma = float(proto_smooth_sigma)
        self.min_p1_latency_ms = float(min_p1_latency_ms)
        self.trial_min_distance_ms = float(trial_min_distance_ms)
        self.proto_min_distance_ms = float(proto_min_distance_ms)
        self.score_clamp = float(score_clamp)
        self.match_scale_init = float(match_scale_init)
        self.pos_init_std = float(pos_init_std)
        self.norm_eps = float(norm_eps)
        self.match_eps = float(match_eps)
        self.activation_cls = activation

        # Validate that n_times supports both reflect-padded smoothing and
        # second-derivative inflection detection (requires >= 4 samples and > rad).
        self._smooth_rad = max(1, int(round(3.0 * self.trial_smooth_sigma)))
        min_required_times = max(4, self._smooth_rad + 1)
        if self.n_times < min_required_times:
            raise ValueError(
                f"n_times ({self.n_times}) must be >= {min_required_times} for "
                f"trial_smooth_sigma={self.trial_smooth_sigma} (reflect pad "
                f"radius {self._smooth_rad}) and inflection detection."
            )

        # Read signal geometry through EEGModuleMixin properties.
        n_chans_val = self.n_chans
        n_times_val = self.n_times
        sfreq_val = float(self.sfreq)
        n_outputs_val = self.n_outputs

        self._trial_min_distance = max(
            1, int(round(self.trial_min_distance_ms / 1000.0 * sfreq_val))
        )
        self.w_max = max(1, int(round(self.max_window_ms / 1000.0 * sfreq_val)))
        self.n_grid = max(1, n_times_val // self.patch_size)
        self._n_chans_val = n_chans_val
        self._n_times_val = n_times_val

        # Resolve detection channel from chs_info when available.
        raw_chs_info = self._chs_info
        if raw_chs_info is not None:
            self.channel_names = [
                str(ch.get("ch_name", f"ch{i}")) for i, ch in enumerate(raw_chs_info)
            ]
        else:
            self.channel_names = [f"ch{i}" for i in range(n_chans_val)]

        detect_name = (
            self.detection_channel if self.detection_channel is not None else "Cz"
        )
        self.detect_name = detect_name
        if raw_chs_info is not None and detect_name in self.channel_names:
            self.detect_ch = self.channel_names.index(detect_name)
        else:
            self.detect_ch = min(1, n_chans_val - 1)
            if raw_chs_info is not None:
                _LOGGER.warning(
                    "Detection channel '%s' not found in %s; falling back to index %d.",
                    detect_name,
                    self.channel_names,
                    self.detect_ch,
                )

        self.detected_windows_ms = []

        # Precompute the truncated Gaussian smoothing kernel (3*sigma radius).
        tt = torch.arange(-self._smooth_rad, self._smooth_rad + 1, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (tt / self.trial_smooth_sigma) ** 2)
        kernel = (kernel / kernel.sum()).view(1, 1, -1)
        self.register_buffer("_smooth_kernel", kernel, persistent=False)

        # Shared linear patch projection + optional nonlinearity + learnable grid PE.
        self.patch_proj = nn.Linear(n_chans_val * self.patch_size, self.embed_dim)
        self.activation = activation()
        self.pos_embed = nn.Parameter(torch.empty(self.n_grid, self.embed_dim))
        self.dropout_layer = nn.Dropout(self.drop_prob)

        # Optional masked self-attention over detected peak tokens.
        if self.use_self_attn:
            self.peak_mixer = _PeakSelfMixer(
                embed_dim=self.embed_dim,
                n_heads=self.n_heads,
                drop_prob=self.drop_prob,
                norm_eps=self.norm_eps,
            )
        else:
            self.peak_mixer = None

        # Grounded QK-only cross-attention router from peaks to prototypes.
        self.router = _PrototypeRouter(
            embed_dim=self.embed_dim,
            n_heads=self.n_heads,
            score_clamp=self.score_clamp,
            norm_eps=self.norm_eps,
        )

        # Per-fold grounded prototype buffers (zero-initialized until set_prototypes).
        self._register_proto_buffers(self.K)

        # Calibrated readout head (must remain last child for Braindecode contracts).
        self.final_layer = nn.Linear(1, n_outputs_val)

        self._init_parameters()

    def _register_proto_buffers(self, k: int) -> None:
        """Allocate or resize per-fold grounded prototype and template buffers."""
        c_dim = self._n_chans_val
        pw = self.patch_size
        dm = c_dim * self.w_max
        dev = self.pos_embed.device
        dtype = self.pos_embed.dtype

        self.register_buffer(
            "proto_seg", torch.zeros(k, c_dim, pw, device=dev, dtype=dtype)
        )
        self.register_buffer("proto_center", torch.zeros(k, device=dev, dtype=dtype))
        self.register_buffer(
            "proto_patch_idx", torch.zeros(k, device=dev, dtype=torch.long)
        )
        self.register_buffer("proto_w", torch.zeros(k, device=dev, dtype=torch.long))
        self.register_buffer(
            "whitener", torch.zeros(k, dm, dm, device=dev, dtype=dtype)
        )
        self.register_buffer("proto_white", torch.zeros(k, dm, device=dev, dtype=dtype))
        self.register_buffer("proto_white_norm", torch.ones(k, device=dev, dtype=dtype))
        self.register_buffer(
            "mf_template",
            torch.zeros(k, c_dim, self._n_times_val, device=dev, dtype=dtype),
        )
        self.register_buffer(
            "mf_window", torch.zeros(k, 2, device=dev, dtype=torch.long)
        )
        self.register_buffer("mf_template_norm", torch.ones(k, device=dev, dtype=dtype))

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Initialize learnable weights matching the reference ERP-XTTN defaults."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        nn.init.normal_(self.pos_embed, std=self.pos_init_std)
        if self.final_layer.out_features == 1:
            nn.init.constant_(self.final_layer.weight, self.match_scale_init)
        else:
            scale_vec = torch.linspace(
                -self.match_scale_init,
                self.match_scale_init,
                self.final_layer.out_features,
                device=self.final_layer.weight.device,
                dtype=self.final_layer.weight.dtype,
            )
            self.final_layer.weight.copy_(scale_vec.unsqueeze(1))
        nn.init.zeros_(self.final_layer.bias)

    @torch.jit.unused
    def _resize_k(self, k: int) -> None:
        """Resize prototype buffers when a fold yields fewer than ``max_k`` prototypes."""
        self.K = k
        self._register_proto_buffers(k)

    @torch.jit.unused
    def _auto_detect_peaks(
        self, diff_signal: np.ndarray, sfreq: float
    ) -> list[tuple[int, str]]:
        """Detect up to ``max_k`` sign-consistent difference-wave prototype peaks."""
        min_distance = max(1, int(round(self.proto_min_distance_ms / 1000.0 * sfreq)))
        min_latency = int(round(self.min_p1_latency_ms / 1000.0 * sfreq))
        smoothed = gaussian_filter1d(diff_signal, sigma=self.proto_smooth_sigma)
        pos, pp = find_peaks(
            smoothed, prominence=self.peak_prominence, distance=min_distance
        )
        neg, npp = find_peaks(
            -smoothed, prominence=self.peak_prominence, distance=min_distance
        )
        cand = [
            (int(i), "pos", float(p))
            for i, p in zip(pos, pp["prominences"])
            if i >= min_latency and smoothed[i] > 0
        ]
        cand += [
            (int(i), "neg", float(p))
            for i, p in zip(neg, npp["prominences"])
            if i >= min_latency and smoothed[i] < 0
        ]
        cand.sort(key=lambda t: t[2], reverse=True)
        keep = sorted(cand[: self.max_k], key=lambda t: t[0])
        return [(idx, pol) for idx, pol, _ in keep]

    @torch.jit.unused
    @torch.no_grad()
    def set_prototypes(self, X_train: torch.Tensor, y_train: torch.Tensor) -> None:
        r"""Extract fold-specific ERP prototypes, whiteners, and templates.

        Must be called using training-fold epochs only to prevent subject or
        test leakage. Builds:

        1. Compact ``(K, n_chans, patch_size)`` routing key segments
           (``proto_seg``) and midpoint patch indices (``proto_patch_idx``).
        2. Native-width joint spatiotemporal whiteners :math:`\Sigma_k^{-1/2}`
           and whitened templates (``whitener``, ``proto_white``,
           ``proto_white_norm``) for the grounded cosine match ``m``.
        3. Raw full-window templates and norms (``mf_template``, ``mf_window``,
           ``mf_template_norm``) for :meth:`compute_mf` and
           :meth:`compute_mf_channel`.

        Parameters
        ----------
        X_train : torch.Tensor
            Training EEG epochs of shape ``(n_epochs, n_chans, n_times)``.
        y_train : torch.Tensor
            Binary training labels of shape ``(n_epochs,)`` with positive class
            ``1`` and negative class ``0``.
        """
        if X_train.ndim != 3 or X_train.shape[1:] != (
            self._n_chans_val,
            self._n_times_val,
        ):
            raise ValueError(
                f"X_train must have shape (n_epochs, {self._n_chans_val}, "
                f"{self._n_times_val}), got {tuple(X_train.shape)}."
            )
        if y_train.ndim != 1 or y_train.shape[0] != X_train.shape[0]:
            raise ValueError(
                f"y_train must have shape ({X_train.shape[0]},), got "
                f"{tuple(y_train.shape)}."
            )

        x_np = X_train.detach().cpu().numpy()
        y_np = y_train.detach().cpu().numpy()
        pos_mask = y_np == 1
        neg_mask = y_np == 0
        if not np.any(pos_mask) or not np.any(neg_mask):
            raise ValueError(
                "y_train must contain at least one sample of class 1 and class 0."
            )

        sfreq_val = float(self.sfreq)
        err = x_np[pos_mask].mean(axis=0)
        cor = x_np[neg_mask].mean(axis=0)
        diff = err - cor
        sig = diff[self.detect_ch]
        smoothed = gaussian_filter1d(sig, sigma=self.proto_smooth_sigma)

        peaks = self._auto_detect_peaks(sig, sfreq_val)
        if not peaks:
            raise RuntimeError(
                f"Auto peak detection found no peaks on the grand-average "
                f"difference wave (peak_prominence={self.peak_prominence}). "
                f"Check preprocessing or detection_channel."
            )

        peak_idx = [p[0] for p in peaks]
        raw_windows = _windows_from_zero_crossings(
            peak_idx,
            smoothed,
            self.min_window_ms,
            self.max_window_ms,
            sfreq_val,
        )
        keep = [(p, w) for p, w in zip(peaks, raw_windows) if w[0] <= p[0] <= w[1]]
        windows = [w for _, w in keep]
        if not windows:
            raise RuntimeError(
                "No detected prototype peak fell inside its zero-crossing window."
            )

        if len(windows) != self.K:
            self._resize_k(len(windows))

        self.detected_windows_ms = [
            (
                round(s / sfreq_val * 1000.0 + self.tmin * 1000.0, 1),
                round(e / sfreq_val * 1000.0 + self.tmin * 1000.0, 1),
            )
            for s, e in windows
        ]

        c_dim = self._n_chans_val
        pw = self.patch_size
        dm = c_dim * self.w_max
        proto_seg = np.zeros((self.K, c_dim, pw), dtype=np.float32)
        proto_w = np.zeros(self.K, dtype=np.int64)
        whitener = np.zeros((self.K, dm, dm), dtype=np.float32)
        proto_white = np.zeros((self.K, dm), dtype=np.float32)
        proto_white_norm = np.ones(self.K, dtype=np.float32)
        mf_template = np.zeros((self.K, c_dim, self._n_times_val), dtype=np.float32)
        mf_win = np.zeros((self.K, 2), dtype=np.int64)
        mf_norm = np.ones(self.K, dtype=np.float32)
        centers = np.zeros(self.K, dtype=np.float32)
        patch_indices = np.zeros(self.K, dtype=np.int64)

        for k, (s, e) in enumerate(windows):
            w = min(e - s, self.w_max)
            e_clamped = s + w
            dk = c_dim * w

            proto_seg[k] = _resample_numpy_to_width(diff[:, s:e_clamped], pw)
            win_epochs = x_np[:, :, s:e_clamped].reshape(x_np.shape[0], dk)
            w_mat = _compute_whitener(
                win_epochs, y_np, self.whiten_shrink, self.match_eps
            )
            whitener[k, :dk, :dk] = w_mat
            proto_w[k] = w
            pw_vec = w_mat @ diff[:, s:e_clamped].reshape(-1)
            proto_white[k, :dk] = pw_vec
            proto_white_norm[k] = float(np.linalg.norm(pw_vec) + self.match_eps)

            mf_template[k, :, s:e_clamped] = diff[:, s:e_clamped]
            mf_win[k] = (s, e_clamped)
            mf_norm[k] = float(np.linalg.norm(diff[:, s:e_clamped]) + self.match_eps)
            centers[k] = 0.5 * (s + e_clamped)

            start_ms = round(s / sfreq_val * 1000.0 + self.tmin * 1000.0, 1)
            end_ms = round(e_clamped / sfreq_val * 1000.0 + self.tmin * 1000.0, 1)
            cs = _ms_to_sample((start_ms + end_ms) / 2.0, sfreq_val, self.tmin)
            patch_indices[k] = max(0, min(cs // self.patch_size, self.n_grid - 1))

        dev = self.pos_embed.device
        dtype = self.pos_embed.dtype
        self.proto_seg.copy_(torch.from_numpy(proto_seg).to(device=dev, dtype=dtype))
        self.proto_center.copy_(torch.from_numpy(centers).to(device=dev, dtype=dtype))
        self.proto_patch_idx.copy_(torch.from_numpy(patch_indices).to(device=dev))
        self.proto_w.copy_(torch.from_numpy(proto_w).to(device=dev))
        self.whitener.copy_(torch.from_numpy(whitener).to(device=dev, dtype=dtype))
        self.proto_white.copy_(
            torch.from_numpy(proto_white).to(device=dev, dtype=dtype)
        )
        self.proto_white_norm.copy_(
            torch.from_numpy(proto_white_norm).to(device=dev, dtype=dtype)
        )
        self.mf_template.copy_(
            torch.from_numpy(mf_template).to(device=dev, dtype=dtype)
        )
        self.mf_window.copy_(torch.from_numpy(mf_win).to(device=dev))
        self.mf_template_norm.copy_(
            torch.from_numpy(mf_norm).to(device=dev, dtype=dtype)
        )

    def _interp_pos(self, centers: torch.Tensor) -> torch.Tensor:
        """Linearly interpolate ``pos_embed`` at fractional peak centers."""
        # Map sample centers to grid coordinates in [0, n_grid - 1]: (B, P)
        g = (centers / float(self.patch_size)).clamp(0.0, float(self.n_grid - 1))
        lo = g.floor().long()
        hi = torch.clamp(lo + 1, max=self.n_grid - 1)
        frac = (g - lo.to(centers.dtype)).unsqueeze(-1)
        # Interpolated positional embeddings: (B, P, embed_dim)
        return self.pos_embed[lo] * (1.0 - frac) + self.pos_embed[hi] * frac

    def _tokenize_and_match(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detect single-trial peaks, build routing segments, and compute matches."""
        x_det = x.detach()
        batch_size, n_chans, n_times = x_det.shape
        dev = x_det.device
        dtype = x_det.dtype
        max_p = self.max_peaks

        # Smooth detection channel with truncated Gaussian kernel: (B, T)
        s = _smooth_trials(
            x_det[:, self.detect_ch, :], self._smooth_kernel, self._smooth_rad
        )

        # Positive and negative peaks after 1-D NMS and prominence filter: (B, T)
        kp, pp = _find_peaks_1d(s, self.peak_prominence, self._trial_min_distance)
        kn, pn = _find_peaks_1d(-s, self.peak_prominence, self._trial_min_distance)

        # Pool ± candidates; rank top-max_peaks by exact lexicographic order
        # (prominence desc -> pos-before-neg -> lower index) using pairwise
        # comparisons instead of aten.sort.stable for ONNX compatibility.
        cand_mask = kp | kn
        neg_inf = torch.full_like(pp, float("-inf"))
        cand_prom = torch.where(kp, pp, torch.where(kn, pn, neg_inf))
        cand_prom = torch.where(cand_mask, cand_prom, neg_inf)
        polar = torch.where(
            kp,
            torch.zeros_like(cand_prom),
            torch.where(
                kn, torch.ones_like(cand_prom), torch.full_like(cand_prom, 2.0)
            ),
        )
        p_j = cand_prom.unsqueeze(1)
        p_i = cand_prom.unsqueeze(2)
        pol_j = polar.unsqueeze(1)
        pol_i = polar.unsqueeze(2)
        eq_p = p_j == p_i
        idx_1d = torch.arange(n_times, device=dev)
        earlier = idx_1d.view(1, 1, n_times) < idx_1d.view(1, n_times, 1)
        beats = (
            (p_j > p_i) | (eq_p & (pol_j < pol_i)) | (eq_p & (pol_j == pol_i) & earlier)
        )
        rank = beats.to(torch.long).sum(dim=2)

        # Keep top min(max_peaks, T) peaks and restore temporal order: (B, P)
        n_take = min(max_p, n_times)
        keep_mask = cand_mask & (rank < n_take)
        col_idx = idx_1d.unsqueeze(0).expand(batch_size, n_times)
        key_pos = torch.where(keep_mask, col_idx, torch.full_like(col_idx, n_times + 1))
        pos_sorted, _ = key_pos.sort(dim=1)
        pos_sorted = pos_sorted[:, :n_take]
        if n_take < max_p:
            pad_pos = torch.full(
                (batch_size, max_p - n_take),
                n_times + 1,
                dtype=pos_sorted.dtype,
                device=dev,
            )
            pos_sorted = torch.cat((pos_sorted, pad_pos), dim=1)
        mask = pos_sorted <= (n_times - 1)

        # Inflection-bounded windows (second-derivative sign changes, >= 2 samples):
        # d2: (B, T - 2), is_infl: (B, T)
        d2 = s[:, 2:] - 2.0 * s[:, 1:-1] + s[:, :-2]
        chg = torch.sign(d2)[:, 1:] != torch.sign(d2)[:, :-1]
        left_false = torch.zeros(batch_size, 1, dtype=torch.bool, device=dev)
        right_false = torch.zeros(batch_size, 2, dtype=torch.bool, device=dev)
        is_infl = torch.cat((left_false, chg, right_false), dim=1)
        lo_all = _nearest_index(is_infl, want_left=True)
        hi_all = _nearest_index(is_infl, want_left=False)
        pk = pos_sorted.clamp(0, n_times - 1)
        lo = torch.where(mask, torch.gather(lo_all, 1, pk), torch.zeros_like(pk))
        hi = torch.where(mask, torch.gather(hi_all, 1, pk), torch.zeros_like(pk))
        short = mask & ((hi - lo) < 2)
        hi = torch.where(short, torch.minimum(torch.full_like(hi, n_times), lo + 2), hi)
        valid = mask & (hi > lo)
        # Peak center indices (B, P) and window bounds [lo, hi] (B, P, 2)
        center = torch.where(valid, pos_sorted, torch.zeros_like(pos_sorted)).to(dtype)
        bounds = torch.stack((lo, hi), dim=-1)

        # Static-shape linear resampling for routing embeddings: (B, P, C, patch_size)
        emb = _resample_peaks(x_det, lo, hi, valid, self.patch_size)

        # Native-width whitened-cosine match per prototype: (B, P, K)
        match = _compute_whitened_match(
            x_det,
            lo,
            hi,
            valid,
            self.proto_w,
            self.whitener,
            self.proto_white,
            self.proto_white_norm,
            self.w_max,
            self.K,
            self.match_eps,
        )
        return emb, match, valid, center, bounds

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Forward pass of ``ERPXTTN``.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return a dictionary containing ``"features"`` (the
            ``(batch, 1)`` grounded routing score fed to ``final_layer``),
            ``"embedding"`` (the ``(batch, embed_dim)`` masked-mean peak token
            embedding), ``"cls_token"`` (``None``), and the grounded
            interpretability intermediates ``"attention"``
            ``(batch, max_peaks, K)``, ``"match"`` ``(batch, max_peaks, K)``,
            ``"mask"`` ``(batch, max_peaks)``, ``"center"``
            ``(batch, max_peaks)``, and ``"bounds"``
            ``(batch, max_peaks, 2)``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Class logits of shape ``(batch, n_outputs)``, or the feature and
            interpretability dictionary when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                "ERPXTTN expects 3-D input of shape (batch, n_chans, n_times)."
            )
        check_n_chans(x, self._n_chans_val, "ERPXTTN")
        if x.shape[2] != self._n_times_val:
            raise ValueError(
                f"ERPXTTN expects {self._n_times_val} time samples, got {x.shape[2]}."
            )

        # On-device peak tokenization and fixed whitened-cosine match:
        # emb: (B, P, C, patch_size), match: (B, P, K), mask: (B, P)
        emb, match, mask, center, bounds = self._tokenize_and_match(x)

        # Peak token embeddings + interpolated positional grid, zeroing padded slots:
        # z: (B, P, embed_dim)
        z = self.activation(self.patch_proj(emb.flatten(-2))) + self._interp_pos(center)
        z = self.dropout_layer(z * mask.unsqueeze(-1).to(z.dtype))

        # Optional masked multi-head self-attention across detected peaks: (B, P, D)
        if self.peak_mixer is not None:
            z = self.peak_mixer(z, mask)

        # Compact prototype keys + midpoint patch positional embeddings: (B, K, D)
        proto_tokens = (
            self.activation(self.patch_proj(self.proto_seg.flatten(-2)))
            + self.pos_embed[self.proto_patch_idx]
        )
        proto_keys = proto_tokens.unsqueeze(0).expand(x.shape[0], -1, -1)

        # QK-only cross-attention routing probabilities: attn: (B, P, K)
        attn = self.router(z, proto_keys)

        # Grounded bilinear readout normalized by valid peak count: (B, 1)
        mask_f = mask.to(attn.dtype)
        contrib = (attn * match) * mask_f.unsqueeze(-1)
        n_valid = mask_f.sum(dim=1).clamp_min(1.0)
        routing_score = (contrib.sum(dim=(1, 2)) / n_valid).unsqueeze(-1)

        if return_features:
            peak_embedding = (z * mask_f.unsqueeze(-1)).sum(dim=1) / n_valid.unsqueeze(
                -1
            )
            out: dict[str, torch.Tensor | None] = {
                "features": routing_score,
                "embedding": peak_embedding,
                "cls_token": None,
                "attention": attn,
                "match": match,
                "mask": mask,
                "center": center,
                "bounds": bounds,
            }
            return out

        # Calibrated linear readout head: (B, n_outputs)
        return self.final_layer(routing_score)

    @torch.jit.unused
    @torch.no_grad()
    def compute_mf(self, x: torch.Tensor) -> torch.Tensor:
        r"""Compute grounded scalar amplitude matched-filter projections.

        For each prototype :math:`k` over its native window ``[s_k, e_k)``,
        computes :math:`\mathrm{MF}_{b, k} = \langle x_b[:, s_k:e_k], t_k \rangle / \|t_k\|`.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Scalar matched-filter projections of shape ``(batch, K)``.
        """
        batch_size = x.shape[0]
        mf = torch.zeros(batch_size, self.K, device=x.device, dtype=x.dtype)
        for k in range(self.K):
            s = int(self.mf_window[k, 0].item())
            e = int(self.mf_window[k, 1].item())
            if e <= s:
                continue
            tmpl = self.mf_template[k, :, s:e]
            proj = (x[:, :, s:e] * tmpl.unsqueeze(0)).sum(dim=(1, 2))
            mf[:, k] = proj / self.mf_template_norm[k]
        return mf

    @torch.jit.unused
    @torch.no_grad()
    def compute_mf_channel(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute channel-resolved and pairwise bipolar matched-filter factors.

        Decomposes the scalar matched filter :meth:`compute_mf` across channels
        using the global template norm so that
        ``mf_channel.sum(dim=2) == compute_mf(x)``, and computes all
        ``n_chans * (n_chans - 1) // 2`` pairwise bipolar channel contrasts.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        mf_channel : torch.Tensor
            Per-channel projections of shape ``(batch, K, n_chans)``.
        mf_contrast : torch.Tensor
            Pairwise bipolar contrast projections of shape
            ``(batch, K, n_chans * (n_chans - 1) // 2)``.
        """
        batch_size = x.shape[0]
        c_dim = self._n_chans_val
        pairs = _channel_pairs(c_dim)
        mfc = torch.zeros(batch_size, self.K, c_dim, device=x.device, dtype=x.dtype)
        ctr = torch.zeros(
            batch_size, self.K, len(pairs), device=x.device, dtype=x.dtype
        )
        for k in range(self.K):
            s = int(self.mf_window[k, 0].item())
            e = int(self.mf_window[k, 1].item())
            if e <= s:
                continue
            tk = self.mf_template[k, :, s:e]
            seg = x[:, :, s:e]
            gn = self.mf_template_norm[k]
            mfc[:, k, :] = (seg * tk.unsqueeze(0)).sum(dim=2) / gn
            for pi, (i, j) in enumerate(pairs):
                tc = tk[i] - tk[j]
                ctr[:, k, pi] = ((seg[:, i] - seg[:, j]) * tc.unsqueeze(0)).sum(
                    dim=1
                ) / gn
        return mfc, ctr


class _PeakSelfMixer(nn.Module):
    """Masked pre-norm multi-head self-attention with residual over peak tokens.

    Shared ``TimmAttention`` and ``MultiHeadAttention`` do not accept a
    per-sample boolean key-padding mask with all-masked silent-trial safety.

    Steps: LayerNorm -> Q, K, V linear projections -> split heads -> scaled dot
    product -> silent-safe key-masked softmax + dropout -> weighted value sum
    -> output linear projection -> residual addition.
    Input shapes: ``z`` ``(batch, max_peaks, embed_dim)``, ``mask``
    ``(batch, max_peaks)`` bool.
    Output shape: ``(batch, max_peaks, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        drop_prob: float,
        norm_eps: float,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.w_q = nn.Linear(embed_dim, embed_dim)
        self.w_k = nn.Linear(embed_dim, embed_dim)
        self.w_v = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, n_peaks, dim = z.shape
        # Pre-norm and Q, K, V projections: each (B, H, P, d_h)
        z_ln = self.norm(z)
        q = (
            self.w_q(z_ln)
            .view(batch_size, n_peaks, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        k = (
            self.w_k(z_ln)
            .view(batch_size, n_peaks, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        v = (
            self.w_v(z_ln)
            .view(batch_size, n_peaks, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        # Scaled attention scores: (B, H, P, P)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        # Silent-safe masking: keep finite scores when a trial has zero valid peaks,
        # then zero out the attention weights so backward never sees -inf -> NaN.
        key_mask = mask.view(batch_size, 1, 1, n_peaks)
        has_valid = mask.any(dim=1).view(batch_size, 1, 1, 1)
        eff_mask = key_mask | (~has_valid)
        scores = scores.masked_fill(~eff_mask, float("-inf"))
        attn = self.dropout(F.softmax(scores, dim=-1) * has_valid.to(scores.dtype))
        # Aggregate values across heads and add residual: (B, P, D)
        out = (
            torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(batch_size, n_peaks, dim)
        )
        return z + self.out_proj(out)


class _PrototypeRouter(nn.Module):
    """QK-only multi-head cross-attention routing peak tokens to prototypes.

    Contains no value projection so downstream classification must pass through
    the fixed grounded whitened-cosine match.

    Steps: LayerNorm(queries) + W_q, LayerNorm(keys) + W_k -> split heads ->
    scaled dot-product -> clamp to ``[-score_clamp, score_clamp]`` -> softmax
    over prototypes -> average across heads.
    Input shapes: ``queries`` ``(batch, max_peaks, embed_dim)``, ``keys``
    ``(batch, K, embed_dim)``.
    Output shape: ``(batch, max_peaks, K)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        score_clamp: float,
        norm_eps: float,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.score_clamp = score_clamp
        self.ln_q = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.ln_kv = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.w_q = nn.Linear(embed_dim, embed_dim)
        self.w_k = nn.Linear(embed_dim, embed_dim)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        batch_size, n_peaks, _ = queries.shape
        n_proto = keys.shape[1]
        # Normalized Q (B, H, P, d_h) and K (B, H, K, d_h)
        q = (
            self.w_q(self.ln_q(queries))
            .view(batch_size, n_peaks, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        k = (
            self.w_k(self.ln_kv(keys))
            .view(batch_size, n_proto, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        # Clamped cross-attention scores averaged across heads: (B, P, K)
        scores = (torch.matmul(q, k.transpose(-2, -1)) * self.scale).clamp(
            -self.score_clamp, self.score_clamp
        )
        return F.softmax(scores, dim=-1).mean(dim=1)


def _smooth_trials(
    signal: torch.Tensor, kernel: torch.Tensor, radius: int
) -> torch.Tensor:
    """Reflect-padded 1-D Gaussian smoothing matching the reference trial path."""
    # signal: (B, T) -> reflect pad (B, 1, T + 2*radius) -> conv1d -> (B, T)
    padded = F.pad(signal.unsqueeze(1), (radius, radius), mode="reflect")
    return F.conv1d(
        padded, kernel.to(dtype=signal.dtype, device=signal.device)
    ).squeeze(1)


def _local_maxima(signal: torch.Tensor) -> torch.Tensor:
    """Strict interior local maxima of ``(B, T)`` as a boolean mask."""
    interior = (signal[:, 1:-1] > signal[:, :-2]) & (signal[:, 1:-1] > signal[:, 2:])
    edge = torch.zeros(signal.shape[0], 1, dtype=torch.bool, device=signal.device)
    return torch.cat((edge, interior, edge), dim=1)


def _peak_prominences(signal: torch.Tensor) -> torch.Tensor:
    """Vectorized topographic prominence matching ``scipy.signal.peak_prominences``."""
    batch_size, n_times = signal.shape
    dev = signal.device
    idx = torch.arange(n_times, device=dev)
    ig = idx.view(1, 1, n_times).expand(batch_size, n_times, n_times)
    higher = signal.unsqueeze(1) > signal.unsqueeze(2)
    il = idx.view(1, 1, n_times) < idx.view(1, n_times, 1)
    ir = idx.view(1, 1, n_times) > idx.view(1, n_times, 1)
    ngl = torch.where(higher & il, ig, torch.full_like(ig, -1)).amax(dim=2)
    ngr = torch.where(higher & ir, ig, torch.full_like(ig, n_times)).amin(dim=2)
    si = signal.unsqueeze(1).expand(batch_size, n_times, n_times)
    inf_val = torch.full_like(si, float("inf"))
    lb = (ig > ngl.unsqueeze(2)) & (idx.view(1, 1, n_times) <= idx.view(1, n_times, 1))
    rb = (ig < ngr.unsqueeze(2)) & (idx.view(1, 1, n_times) >= idx.view(1, n_times, 1))
    left_base = torch.where(lb, si, inf_val).amin(dim=2)
    right_base = torch.where(rb, si, inf_val).amin(dim=2)
    return signal - torch.maximum(left_base, right_base)


def _nms_1d(
    peak_mask: torch.Tensor, height: torch.Tensor, distance: int
) -> torch.Tensor:
    """Static-iteration 1-D height NMS matching ``scipy.signal.find_peaks`` distance."""
    _, n_times = peak_mask.shape
    if distance <= 2:
        return peak_mask
    idx = torch.arange(n_times, device=peak_mask.device)
    within = (idx.view(1, n_times, 1) - idx.view(1, 1, n_times)).abs() < distance
    h = height.unsqueeze(1)
    hp = height.unsqueeze(2)
    taller = (h > hp) | (
        (h == hp) & (idx.view(1, 1, n_times) < idx.view(1, n_times, 1))
    )
    can_kill = within & taller & peak_mask.unsqueeze(1) & peak_mask.unsqueeze(2)
    keep = peak_mask
    # Each odd/even cascade pair resolves at least one mutually >=distance-spaced
    # kept peak among the T-2 interior samples, so 2*ceil((T-2)/distance) reaches
    # the exact fixpoint without data-dependent host-synced early exit.
    n_iters = 2 * ((n_times - 2 + distance - 1) // distance)
    for _ in range(n_iters):
        killed = (can_kill & keep.unsqueeze(1)).any(dim=2)
        keep = peak_mask & ~killed
    return keep


def _find_peaks_1d(
    signal: torch.Tensor, prominence: float, distance: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(peak_mask, prominence_values)`` after distance NMS and threshold."""
    kept = _nms_1d(_local_maxima(signal), signal, distance)
    prom = _peak_prominences(signal)
    return kept & (prom >= prominence), prom


def _nearest_index(mask_bt: torch.Tensor, want_left: bool) -> torch.Tensor:
    """Nearest set index strictly left (else 0) or strictly right (else T) of each t."""
    batch_size, n_times = mask_bt.shape
    idx = torch.arange(n_times, device=mask_bt.device)
    ig = idx.view(1, 1, n_times).expand(batch_size, n_times, n_times)
    if want_left:
        sel = (idx.view(1, 1, n_times) < idx.view(1, n_times, 1)) & mask_bt.unsqueeze(1)
        return torch.where(sel, ig, torch.full_like(ig, -1)).amax(dim=2).clamp_min(0)
    sel = (idx.view(1, 1, n_times) > idx.view(1, n_times, 1)) & mask_bt.unsqueeze(1)
    return torch.where(sel, ig, torch.full_like(ig, n_times)).amin(dim=2)


def _resample_peaks(
    x: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    valid: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Static-shape linear resampling of all ``(B, P)`` peak windows to ``width``."""
    batch_size, n_chans, n_times = x.shape
    n_peaks = lo.shape[1]
    dev = x.device
    dtype = x.dtype
    w_peak = torch.where(valid, hi - lo, torch.ones_like(hi)).to(dtype)
    lo_f = torch.where(valid, lo, torch.zeros_like(lo)).to(dtype)
    if width > 1:
        tgrid = torch.arange(width, device=dev, dtype=dtype) / float(width - 1)
    else:
        tgrid = torch.zeros(1, device=dev, dtype=dtype)
    # Fractional sample indices: (B, P, width)
    abs_pos = lo_f.unsqueeze(-1) + tgrid.view(1, 1, width) * (
        w_peak.unsqueeze(-1) - 1.0
    )
    fl_f = torch.floor(abs_pos)
    fr = abs_pos - fl_f
    fl = fl_f.long().clamp(0, n_times - 1)
    ce = (fl + 1).clamp(0, n_times - 1)
    # Gather across all channels: (B, P, C, width)
    fl_exp = fl.reshape(batch_size, 1, n_peaks * width).expand(
        batch_size, n_chans, n_peaks * width
    )
    ce_exp = ce.reshape(batch_size, 1, n_peaks * width).expand(
        batch_size, n_chans, n_peaks * width
    )
    lo_v = (
        x.gather(2, fl_exp)
        .reshape(batch_size, n_chans, n_peaks, width)
        .permute(0, 2, 1, 3)
    )
    hi_v = (
        x.gather(2, ce_exp)
        .reshape(batch_size, n_chans, n_peaks, width)
        .permute(0, 2, 1, 3)
    )
    seg = lo_v * (1.0 - fr.unsqueeze(2)) + hi_v * fr.unsqueeze(2)
    return seg * valid.to(dtype).unsqueeze(-1).unsqueeze(-1)


def _compute_whitened_match(
    x: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    valid: torch.Tensor,
    proto_w: torch.Tensor,
    whitener: torch.Tensor,
    proto_white: torch.Tensor,
    proto_white_norm: torch.Tensor,
    w_max: int,
    n_proto: int,
    match_eps: float,
) -> torch.Tensor:
    """Compute native-width whitened-cosine match ``(B, P, K)`` with static shapes."""
    batch_size, n_chans, n_times = x.shape
    n_peaks = lo.shape[1]
    dev = x.device
    dtype = x.dtype
    dm = n_chans * w_max

    w_peak = torch.where(valid, hi - lo, torch.ones_like(hi)).to(dtype)
    lo_f = torch.where(valid, lo, torch.zeros_like(lo)).to(dtype)
    valid_f = valid.to(dtype)
    idx_d = torch.arange(dm, device=dev)
    x_flat = x.reshape(batch_size, n_chans * n_times)

    matches: list[torch.Tensor] = []
    for k in range(n_proto):
        wk = proto_w[k]
        wk_safe = torch.clamp(wk, min=1)
        active_d = idx_d < (n_chans * wk)
        d_clamped = torch.minimum(idx_d, n_chans * wk_safe - 1)
        c_idx = torch.div(d_clamped, wk_safe, rounding_mode="floor")
        t_idx = d_clamped - c_idx * wk_safe
        denom = torch.clamp(wk_safe - 1, min=1).to(dtype)
        tgrid_k = t_idx.to(dtype) / denom

        # Fractional positions for native width wk packed into Dm: (B, P, Dm)
        abs_pos = lo_f.unsqueeze(-1) + tgrid_k.view(1, 1, dm) * (
            w_peak.unsqueeze(-1) - 1.0
        )
        fl_f = torch.floor(abs_pos)
        fr = abs_pos - fl_f
        fl = fl_f.long().clamp(0, n_times - 1)
        ce = (fl + 1).clamp(0, n_times - 1)

        c_off = (c_idx * n_times).view(1, 1, dm)
        lo_v = x_flat.gather(1, (c_off + fl).reshape(batch_size, n_peaks * dm)).reshape(
            batch_size, n_peaks, dm
        )
        hi_v = x_flat.gather(1, (c_off + ce).reshape(batch_size, n_peaks * dm)).reshape(
            batch_size, n_peaks, dm
        )
        seg = (lo_v * (1.0 - fr) + hi_v * fr) * active_d.to(dtype).view(1, 1, dm)

        # Whitened projection and cosine similarity against frozen prototype: (B, P)
        whitened = torch.matmul(seg, whitener[k].transpose(0, 1))
        vn = (torch.sqrt((whitened * whitened).sum(dim=-1)) + match_eps).clamp_min(
            match_eps
        )
        dot = torch.matmul(whitened, proto_white[k])
        # Keep denominator non-zero for empty (wk == 0) or padded peak slots so
        # ONNX optimizers cannot fold `0 + match_eps` into 0/0.
        active_slot = valid_f * (wk > 0).to(dtype)
        denom_v = (vn * proto_white_norm[k]) * active_slot + (1.0 - active_slot)
        mk = (dot / denom_v) * active_slot
        matches.append(mk)

    return torch.stack(matches, dim=-1)


def _channel_pairs(n_channels: int) -> list[tuple[int, int]]:
    """Stable all-pairs channel contrasts ``(i, j)`` with ``i < j``."""
    return [(i, j) for i in range(n_channels) for j in range(i + 1, n_channels)]


def _ms_to_sample(ms: float, sfreq: float, tmin: float) -> int:
    """Convert milliseconds to an integer sample index."""
    return int(round((ms / 1000.0 - tmin) * sfreq))


def _find_zero_crossings(signal: np.ndarray) -> np.ndarray:
    """Return last sample index before each sign change in a 1-D array."""
    signs = np.sign(signal)
    for i in range(len(signs)):
        if signs[i] == 0:
            signs[i] = signs[i - 1] if i > 0 else 1
    return np.where(np.diff(signs) != 0)[0]


def _resample_numpy_to_width(seg: np.ndarray, width: int) -> np.ndarray:
    """Linearly resample a ``(C, w)`` NumPy array to ``(C, width)``."""
    n_chans, w = seg.shape
    if w == width:
        return seg.astype(np.float32, copy=False)
    x_old = np.linspace(0.0, 1.0, num=w)
    x_new = np.linspace(0.0, 1.0, num=width)
    out = np.empty((n_chans, width), dtype=np.float32)
    for c in range(n_chans):
        out[c] = np.interp(x_new, x_old, seg[c])
    return out


def _windows_from_zero_crossings(
    peak_indices: list[int],
    smoothed_signal: np.ndarray,
    min_window_ms: float,
    max_window_ms: float,
    sfreq: float,
) -> list[tuple[int, int]]:
    """Expand prototype peaks to non-overlapping zero-crossing windows clamped in width."""
    n_times = len(smoothed_signal)
    min_w = int(round(min_window_ms / 1000.0 * sfreq))
    max_w = int(round(max_window_ms / 1000.0 * sfreq))
    boundaries = _find_zero_crossings(smoothed_signal)
    windows: list[tuple[int, int]] = []
    for i, peak in enumerate(peak_indices):
        before = boundaries[boundaries < peak]
        left = int(before[-1]) + 1 if len(before) > 0 else 0
        after = boundaries[boundaries >= peak]
        right = int(after[0]) + 1 if len(after) > 0 else n_times

        if i > 0:
            left = max(left, windows[-1][1])

        if right - left < min_w:
            deficit = min_w - (right - left)
            el = deficit // 2
            left = max(left - el, 0 if i == 0 else windows[-1][1])
            right = min(right + (deficit - el), n_times)
        if right - left > max_w:
            excess = (right - left - max_w) // 2
            left += excess
            right = left + max_w

        windows.append((max(left, 0), min(right, n_times)))
    return windows


def _compute_whitener(
    win_flat: np.ndarray, y: np.ndarray, shrink: float, eig_floor: float
) -> np.ndarray:
    r"""Compute symmetric joint spatiotemporal whitener :math:`\Sigma^{-1/2}`."""
    n_epochs, d_dim = win_flat.shape
    classes = np.unique(y)
    resid = win_flat.copy()
    for cls in classes:
        cls_mask = y == cls
        resid[cls_mask] -= win_flat[cls_mask].mean(axis=0, keepdims=True)
    dof = max(1, n_epochs - len(classes))
    cov = resid.T @ resid / dof
    cov = shrink * cov + (1.0 - shrink) * (np.trace(cov) / d_dim) * np.eye(d_dim)
    eigvals, eigvecs = eigh(cov)
    eigvals = np.clip(eigvals, eig_floor, None)
    return (eigvecs * (eigvals**-0.5)) @ eigvecs.T
