# Authors: Hanwen Liu, Yifeng Gong, Zuwei Yan, Zeheng Zhuang, Jiaxuan Lu
#          (original MSGM implementation)
#          Bruno Aristimunha <b.aristimunha@gmail.com> (braindecode adaptation)
#
# License: MIT
# Adapted from the MIT-licensed MSGM reference implementation
# (Liu et al., Front. Neurosci. 2026, doi:10.3389/fnins.2026.1665145).
"""MSGM multi-scale spatiotemporal graph Mamba network for EEG decoding."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Annotated

import torch
from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn
from torch.nn import functional as F

from braindecode.functional import check_n_chans
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Fraction, Probability
from braindecode.modules import ChebyshevGraphConv


class MSGM(EEGModuleMixin, nn.Module, license="mit"):
    r"""MSGM from Liu et al (2026) [liu2026msgm]_.

    :bdg-light:`Graph Neural Network` :bdg-secondary:`Recurrent` :bdg-dark-line:`Channel`

    :Application: Emotion Recognition
    :Modality: EEG
    :Task: Classification
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs, n_times, sfreq
    :Example: ``MSGM(n_chans=62, n_outputs=2, n_times=4000, sfreq=200.0)``

    .. figure:: ../_static/model/msgm_arch.png
       :align: center
       :alt: MSGM Architecture
       :width: 720px

    .. versionadded:: 2.2

    PyTorch implementation of **MSGM** (*Multi-Scale Spatiotemporal Graph
    Mamba for EEG Emotion Recognition*) from Liu et al. (*Frontiers in
    Neuroscience*, 2026) [liu2026msgm]_, adapted from the MIT-licensed
    reference implementation with a pure-PyTorch selective state-space scan
    (no external ``mamba_ssm`` dependency).

    .. rubric:: Architecture Overview

    ``MSGM`` extracts multi-scale relative Power Spectral Density (rPSD)
    sequences across ``len(sub_window_seconds)`` temporal scales, builds
    data-driven global and region-constrained local spatial graphs per scale,
    fuses shallow and deep Chebyshev graph encodings with a linear base
    embedding, models temporal dynamics with a shared MSST-Mamba selective
    state-space encoder, and averages L2-normalized scale embeddings before
    classification::

        (batch, n_chans, n_times)
          ├──> feature_extractor (multi-scale Welch rPSD over sub_window_seconds)
          │      -> list of scale_x: (batch, L_s, n_chans, n_bands)
          ├──> for each scale s:
          │      ├──> scale_priors[s] (learned projection -> PCC & MD quantile
          │      │      masking + Gaussian kernel -> global_adj, region-masked local_adj)
          │      │      -> global_adj, local_adj: (batch, n_chans, n_chans)
          │      ├──> base_embedding + {global,local}_{shallow,deep}_encoder (ChebyNet)
          │      │      -> global_tokens, local_tokens: (batch, L_s, embed_dim)
          │      └──> msst_mamba (RMSNorm + selective SSM scan + RMSNorm) -> mean over L_s
          │             -> L2 normalize -> mean(global_emb, local_emb): (batch, embed_dim)
          └──> mean across scales -> dropout -> final_layer -> (batch, n_outputs)

    .. rubric:: Macro Components

    - ``MSGM.feature_extractor`` **(Temporal Multi-Scale rPSD Extraction)**

      - *Operations:* For each window duration in ``sub_window_seconds``,
        slices overlapping sub-windows (with overlap ``sub_overlap`` and
        strict right-endpoint exclusion ``end < n_times`` matching the
        reference preprocessing, yielding ``(16, 23, 36, 76)`` steps for
        ``(4, 3, 2, 1)`` s windows inside a 20 s trial), computes Hann-windowed
        real-valued Welch PSD estimates, and integrates relative band power
        across ``freq_bands`` via trapezoidal quadrature.
      - *Role:* Converts raw EEG trials into multi-resolution spectral node
        feature sequences without complex-valued device ops.

    - ``MSGM.scale_priors`` **(Spatial Multi-Scale Prior Initialization)**

      - *Operations:* Projects each scale's flattened rPSD features through
        scale-specific ``(L_s * n_bands, L_s)`` weights and ``(n_chans, L_s)``
        biases, computes pairwise Pearson correlation (PCC), Manhattan distance
        (MD), and Euclidean distance across channels, builds Gaussian kernel
        weights :math:`\exp(-d_{ij}^2 / (2\sigma^2))` masked by
        ``(pcc >= Q_{pcc}) & (md <= Q_{md})`` for ``global_adj``, and masks
        cross-region edges via ``region_ids`` for ``local_adj``.
      - *Role:* Infers adaptive global functional connectivity and
        anatomically localized regional graphs for every temporal scale.

    - ``MSGM.base_embedding``, ``MSGM.global_shallow_encoder``,
      ``MSGM.global_deep_encoder``, ``MSGM.local_shallow_encoder``, and
      ``MSGM.local_deep_encoder`` **(Multi-Depth ChebyNet Graph Fusion)**

      - *Operations:* Four multi-layer Chebyshev spectral graph encoders
        (using :class:`~braindecode.modules.ChebyshevGraphConv` on the
        normalized Laplacian :math:`-\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}`,
        subtracted learnable bias, ``graph_activation``, and a linear
        graph-to-token projection) with ``graph_layers = (shallow, deep)``
        depths, averaged with the linear ``base_embedding`` into global and
        local token streams of width ``embed_dim``.
      - *Role:* Combines direct spectral features with multi-hop local and
        global spatial propagation.

    - ``MSGM.msst_mamba`` **(MSST-Mamba Selective State-Space Encoder)**

      - *Operations:* ``n_layers`` pre-:class:`torch.nn.RMSNorm` residual
        selective state-space layers (gated input projection, causal depthwise
        1-D convolution, input-dependent step size :math:`\Delta` and state
        matrices :math:`\mathbf{B}, \mathbf{C}`, pure-PyTorch sequential scan
        with decay :math:`\mathbf{A}` and skip :math:`\mathbf{D}`, and gated
        output projection) followed by a final :class:`torch.nn.RMSNorm`.
      - *Role:* Captures long-range temporal dependencies across every
        multi-scale sequence in linear time.

    - ``MSGM.dropout`` and ``MSGM.final_layer`` **(Classification Readout)**

      - *Operations:* Averages L2-normalized global and local temporal means
        per scale, averages across scales, applies dropout, and maps
        ``embed_dim`` to ``n_outputs`` logits via :class:`torch.nn.Linear`.
      - *Role:* Produces task logits and exposes ``embed_dim`` features via
        ``return_features=True``.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Overlapping sub-windows at multiple durations
      (``sub_window_seconds``) modeled sequentially by the shared
      ``MSST-Mamba`` selective state-space stack.
    - **Spatial:** Dual global and region-constrained local graphs per scale
      filtered by shallow and deep Chebyshev spectral graph convolutions.
    - **Spectral:** Welch relative bandpower (rPSD) over ``freq_bands`` (7
      bands spanning 1--45 Hz by default).

    .. rubric:: Additional Mechanisms

    - **Batch-independent spatial priors:** In the reference repository,
      ``build_spatial_priors`` averages across the minibatch before computing
      the adjacency matrix, which ties sample predictions to other samples in
      the batch. This implementation computes spatial priors independently per
      sample; for ``batch_size == 1`` (or sample-by-sample evaluation) outputs
      and gradients match the reference ``MSGM`` to float64 precision.
    - **Precomputed rPSD entry point:** :meth:`forward_scales` accepts
      precomputed multi-scale rPSD tensors
      ``[(batch, L_s, n_chans, n_bands), ...]`` directly, matching the
      reference ``MSGM.forward`` interface.
    - **Default region layouts:** When ``region_ids=None``, 62-channel inputs
      use the 10-region SEED mapping and 32-channel inputs use the 10-region
      THU-EP/FACED mapping from [liu2026msgm]_; other channel counts treat each
      channel as its own region unless ``region_ids`` is provided.
    - **Pure-PyTorch selective scan:** Runs identically on CPU and accelerators
      without ``mamba_ssm`` or CUDA-only kernels, and exports cleanly to
      TorchScript, ``torch.export``, and ONNX.

    Parameters
    ----------
    embed_dim : int, default=32
        Token and hidden representation width (``hidden_dim=32`` in
        [liu2026msgm]_).
    graph_layers : tuple of (int, int), default=(1, 2)
        ``(shallow_layers, deep_layers)`` depths of the shallow and deep
        ChebyNet encoders for both global and local graphs.
    chebyshev_order : int, default=4
        Chebyshev polynomial order :math:`K` in every graph convolution layer.
    sub_window_seconds : sequence of float, default=(4.0, 3.0, 2.0, 1.0)
        Sub-window durations in seconds defining the temporal scales for rPSD
        extraction (``(4, 3, 2, 1)`` s in a 20 s trial yield sequence lengths
        ``(16, 23, 36, 76)``).
    sub_overlap : float, default=0.75
        Fractional overlap in ``[0, 1)`` between consecutive sub-windows.
    welch_window_seconds : float, default=2.0
        Maximum Welch segment length in seconds for rPSD estimation (clamped to
        each sub-window's length).
    freq_bands : sequence of tuple of (float, float), default=((1.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 20.0), (20.0, 28.0), (30.0, 45.0))
        Frequency bands ``(low_hz, high_hz)`` integrated for rPSD node
        features.
    region_ids : sequence of int or None, default=None
        Region label per channel (length ``n_chans``) defining the local graph
        mask. ``None`` selects the predefined 10-region map for 62-channel SEED
        or 32-channel THU-EP/FACED montages, or singleton regions otherwise.
    n_layers : int, default=1
        Number of MSST-Mamba layers (``mamba_layers=1`` in [liu2026msgm]_).
    d_state : int, default=16
        State dimension of each selective state-space layer
        (``mamba_state_dim=16`` in [liu2026msgm]_).
    d_conv : int, default=4
        Kernel size of the causal depthwise 1-D convolution in each Mamba layer
        (``mamba_conv_kernel=4`` in [liu2026msgm]_).
    expand : int, default=2
        Inner channel expansion multiplier of each Mamba layer
        (``mamba_expand=2`` in [liu2026msgm]_).
    dt_rank : int or None, default=None
        Rank of the step-size projection ``dt_proj``. ``None`` uses
        ``math.ceil(embed_dim / 16)`` (``"auto"`` in [liu2026msgm]_).
    conv_bias : bool, default=True
        Whether the causal depthwise convolution in each Mamba layer has a bias.
    mamba_bias : bool, default=True
        Whether ``in_proj`` and ``out_proj`` in each Mamba layer have biases.
    pcc_quantile : float, default=0.75
        Quantile threshold applied to the pairwise PCC matrix when masking
        spatial prior edges.
    md_quantile : float, default=0.25
        Quantile threshold applied to the pairwise Manhattan distance matrix
        when masking spatial prior edges.
    prior_eps : float, default=1e-6
        Lower clamp for channel standard deviation and Gaussian bandwidth
        :math:`\sigma` in spatial prior construction.
    laplacian_eps : float, default=1e-5
        Diagonal stabilization added to node degree before inverse square-root
        normalization in the Chebyshev Laplacian.
    rpsd_eps : float, default=1e-12
        Lower clamp for total spectral power in relative bandpower ratios.
    norm_eps : float, default=1e-5
        Epsilon for :class:`torch.nn.RMSNorm` layers in MSST-Mamba.
    graph_init_std : float, default=0.1
        Normal initialization standard deviation for Chebyshev graph filter
        weights and biases.
    drop_prob : float, default=0.25
        Dropout probability before ``final_layer`` (``dropout=0.25`` in
        [liu2026msgm]_).
    activation : type[nn.Module], default=nn.SiLU
        Activation class used inside the Mamba selective state-space layers.
    graph_activation : type[nn.Module], default=nn.ReLU
        Activation class used after each Chebyshev graph convolution layer.

    References
    ----------
    .. [liu2026msgm] Liu, H., Gong, Y., Yan, Z., Zhuang, Z., & Lu, J. (2026).
       MSGM: a multi-scale spatiotemporal graph Mamba for EEG emotion
       recognition. Frontiers in Neuroscience, 20, 1665145.
       https://doi.org/10.3389/fnins.2026.1665145
    """

    _time_axis = "fixed"
    _channel_axis = "fixed"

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
        embed_dim: PositiveInt = 32,
        graph_layers: tuple[PositiveInt, PositiveInt] = (1, 2),
        chebyshev_order: PositiveInt = 4,
        sub_window_seconds: Annotated[
            Sequence[Annotated[PositiveFloat, Field(allow_inf_nan=False)]],
            Field(min_length=1),
        ] = (4.0, 3.0, 2.0, 1.0),
        sub_overlap: Fraction = 0.75,
        welch_window_seconds: Annotated[
            PositiveFloat, Field(allow_inf_nan=False)
        ] = 2.0,
        freq_bands: Annotated[
            Sequence[
                tuple[
                    Annotated[NonNegativeFloat, Field(allow_inf_nan=False)],
                    Annotated[PositiveFloat, Field(allow_inf_nan=False)],
                ]
            ],
            Field(min_length=1),
        ] = (
            (1.0, 4.0),
            (4.0, 8.0),
            (8.0, 12.0),
            (12.0, 16.0),
            (16.0, 20.0),
            (20.0, 28.0),
            (30.0, 45.0),
        ),
        region_ids: Sequence[NonNegativeInt] | None = None,
        n_layers: PositiveInt = 1,
        d_state: PositiveInt = 16,
        d_conv: PositiveInt = 4,
        expand: PositiveInt = 2,
        dt_rank: PositiveInt | None = None,
        conv_bias: bool = True,
        mamba_bias: bool = True,
        pcc_quantile: Probability = 0.75,
        md_quantile: Probability = 0.25,
        prior_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        laplacian_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        rpsd_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-12,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        graph_init_std: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.1,
        drop_prob: Probability = 0.25,
        activation: type[nn.Module] = nn.SiLU,
        graph_activation: type[nn.Module] = nn.ReLU,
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

        if self.n_chans < 2:
            raise ValueError(
                f"MSGM requires at least 2 channels to build a channel graph, "
                f"got n_chans={self.n_chans}."
            )
        for name, act_cls in (
            ("activation", activation),
            ("graph_activation", graph_activation),
        ):
            if not isinstance(act_cls, type) or not issubclass(act_cls, nn.Module):
                raise ValueError(
                    f"{name} must be an nn.Module subclass, got {act_cls!r}."
                )

        nyquist = 0.5 * float(self.sfreq)
        bands = tuple((float(lo), float(hi)) for lo, hi in freq_bands)
        for lo, hi in bands:
            if lo >= hi:
                raise ValueError(
                    f"Each band in freq_bands must satisfy low < high, got ({lo}, {hi})."
                )
            if hi > nyquist:
                raise ValueError(
                    f"Frequency band ({lo}, {hi}) Hz exceeds Nyquist "
                    f"sfreq / 2 = {nyquist} Hz."
                )

        sub_windows = tuple(float(sec) for sec in sub_window_seconds)
        overlap = float(sub_overlap)
        welch_sec = float(welch_window_seconds)
        scale_specs: list[tuple[int, int, int, int, int]] = []
        for sec in sub_windows:
            win_samples = int(round(sec * float(self.sfreq)))
            if win_samples < 2:
                raise ValueError(
                    f"Sub-window {sec} s at sfreq={self.sfreq} Hz yields "
                    f"{win_samples} samples; at least 2 are required."
                )
            if win_samples >= self.n_times:
                raise ValueError(
                    f"Sub-window {sec} s ({win_samples} samples) must be shorter "
                    f"than n_times={self.n_times}."
                )
            step_samples = max(1, int(win_samples * (1.0 - overlap)))
            # Matches reference sliding_window condition ``while end < n_times``.
            seq_len = (self.n_times - 1 - win_samples) // step_samples + 1
            if seq_len < 2:
                raise ValueError(
                    f"Sub-window {sec} s with sub_overlap={overlap} yields only "
                    f"{seq_len} step(s) for n_times={self.n_times} at "
                    f"sfreq={self.sfreq} Hz; at least 2 steps are required."
                )
            nperseg = min(
                win_samples, max(2, int(round(welch_sec * float(self.sfreq))))
            )
            nstep = max(1, nperseg - nperseg // 2)
            scale_specs.append((win_samples, step_samples, seq_len, nperseg, nstep))

        regions = (
            tuple(int(r) for r in region_ids)
            if region_ids is not None
            else _default_region_ids(self.n_chans)
        )
        if len(regions) != self.n_chans:
            raise ValueError(
                f"region_ids length ({len(regions)}) must match n_chans ({self.n_chans})."
            )

        self.embed_dim = int(embed_dim)
        self.graph_layers = (int(graph_layers[0]), int(graph_layers[1]))
        self.chebyshev_order = int(chebyshev_order)
        self.sub_window_seconds = sub_windows
        self.sub_overlap = overlap
        self.welch_window_seconds = welch_sec
        self.freq_bands = bands
        self.n_bands = len(bands)
        self.scale_lengths = tuple(spec[2] for spec in scale_specs)
        self.n_layers = int(n_layers)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.dt_rank = (
            int(dt_rank) if dt_rank is not None else math.ceil(self.embed_dim / 16)
        )
        self.conv_bias = bool(conv_bias)
        self.mamba_bias = bool(mamba_bias)
        self.pcc_quantile = float(pcc_quantile)
        self.md_quantile = float(md_quantile)
        self.prior_eps = float(prior_eps)
        self.laplacian_eps = float(laplacian_eps)
        self.rpsd_eps = float(rpsd_eps)
        self.norm_eps = float(norm_eps)
        self.graph_init_std = float(graph_init_std)
        self.drop_prob = float(drop_prob)
        self.activation = activation
        self.graph_activation = graph_activation

        # Precompute binary (n_chans, n_chans) region mask on the active device.
        local_mask_rows = [
            [1.0 if r_i == r_j else 0.0 for r_j in regions] for r_i in regions
        ]
        self.register_buffer(
            "local_region_mask",
            torch.tensor(local_mask_rows, dtype=torch.get_default_dtype()),
            persistent=False,
        )

        self.feature_extractor = _MultiScaleRPSDExtractor(
            n_times=self.n_times,
            sfreq=float(self.sfreq),
            scale_specs=scale_specs,
            freq_bands=self.freq_bands,
            rpsd_eps=self.rpsd_eps,
        )
        self.scale_priors = nn.ModuleList(
            [
                _SpatialPriorBuilder(
                    n_chans=self.n_chans,
                    seq_len=seq_len,
                    n_bands=self.n_bands,
                    pcc_quantile=self.pcc_quantile,
                    md_quantile=self.md_quantile,
                    prior_eps=self.prior_eps,
                )
                for seq_len in self.scale_lengths
            ]
        )

        self.global_shallow_encoder = _ChebyshevGraphEncoder(
            num_layers=self.graph_layers[0],
            num_nodes=self.n_chans,
            in_features=self.n_bands,
            hidden_features=self.embed_dim,
            chebyshev_order=self.chebyshev_order,
            laplacian_eps=self.laplacian_eps,
            activation=self.graph_activation,
        )
        self.global_deep_encoder = _ChebyshevGraphEncoder(
            num_layers=self.graph_layers[1],
            num_nodes=self.n_chans,
            in_features=self.n_bands,
            hidden_features=self.embed_dim,
            chebyshev_order=self.chebyshev_order,
            laplacian_eps=self.laplacian_eps,
            activation=self.graph_activation,
        )
        self.local_shallow_encoder = _ChebyshevGraphEncoder(
            num_layers=self.graph_layers[0],
            num_nodes=self.n_chans,
            in_features=self.n_bands,
            hidden_features=self.embed_dim,
            chebyshev_order=self.chebyshev_order,
            laplacian_eps=self.laplacian_eps,
            activation=self.graph_activation,
        )
        self.local_deep_encoder = _ChebyshevGraphEncoder(
            num_layers=self.graph_layers[1],
            num_nodes=self.n_chans,
            in_features=self.n_bands,
            hidden_features=self.embed_dim,
            chebyshev_order=self.chebyshev_order,
            laplacian_eps=self.laplacian_eps,
            activation=self.graph_activation,
        )

        self.base_embedding = nn.Linear(
            self.n_chans * self.n_bands, self.embed_dim, bias=False
        )
        self.msst_mamba = _MSSTMambaStack(
            embed_dim=self.embed_dim,
            n_layers=self.n_layers,
            d_state=self.d_state,
            d_conv=self.d_conv,
            expand=self.expand,
            dt_rank=self.dt_rank,
            conv_bias=self.conv_bias,
            mamba_bias=self.mamba_bias,
            norm_eps=self.norm_eps,
            activation=self.activation,
        )
        self.dropout = nn.Dropout(self.drop_prob)
        self.final_layer = nn.Linear(self.embed_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Apply reference MSGM weight initialization across all submodules."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        for encoder in (
            self.global_shallow_encoder,
            self.global_deep_encoder,
            self.local_shallow_encoder,
            self.local_deep_encoder,
        ):
            for conv, bias in zip(encoder.convs, encoder.biases):
                nn.init.normal_(
                    conv.projection.weight, mean=0.0, std=self.graph_init_std
                )
                nn.init.normal_(bias, mean=0.0, std=self.graph_init_std)
        for prior in self.scale_priors:
            nn.init.xavier_uniform_(prior.projection)
            nn.init.zeros_(prior.bias)
        for layer in self.msst_mamba.layers:
            mixer = layer.mixer
            # Initialize A_log = log(1 .. d_state) and skip D = 1 as in Mamba.
            state_range = torch.arange(
                1,
                self.d_state + 1,
                device=mixer.A_log.device,
                dtype=mixer.A_log.dtype,
            )
            mixer.A_log.copy_(
                torch.log(state_range).unsqueeze(0).expand_as(mixer.A_log)
            )
            nn.init.ones_(mixer.D)

    def forward_scales(self, scale_tensors: list[torch.Tensor]) -> torch.Tensor:
        """Encode precomputed multi-scale rPSD tensors and classify.

        Parameters
        ----------
        scale_tensors : list of torch.Tensor
            One tensor per temporal scale, each of shape
            ``(batch, seq_len, n_chans, n_bands)``.

        Returns
        -------
        torch.Tensor
            Class logits of shape ``(batch, n_outputs)``.
        """
        if len(scale_tensors) != len(self.scale_priors):
            raise ValueError(
                f"Expected {len(self.scale_priors)} scale tensors, "
                f"got {len(scale_tensors)}."
            )
        scale_embeddings: list[torch.Tensor] = []
        for idx, prior_builder in enumerate(self.scale_priors):
            scale_x = scale_tensors[idx]
            # Per-sample global and region-masked local adjacencies: (batch, C, C)
            global_adj, local_adj = prior_builder(scale_x, self.local_region_mask)
            batch_size, seq_len, n_chans, n_bands = scale_x.shape
            # Base linear embedding of node features per step: (batch, L, embed_dim)
            base = self.base_embedding(
                scale_x.reshape(batch_size, seq_len, n_chans * n_bands)
            )
            # Fuse base, shallow ChebyNet, and deep ChebyNet encodings: (batch, L, embed_dim)
            global_tokens = torch.stack(
                (
                    base,
                    self.global_shallow_encoder(scale_x, global_adj),
                    self.global_deep_encoder(scale_x, global_adj),
                ),
                dim=1,
            ).mean(dim=1)
            local_tokens = torch.stack(
                (
                    base,
                    self.local_shallow_encoder(scale_x, local_adj),
                    self.local_deep_encoder(scale_x, local_adj),
                ),
                dim=1,
            ).mean(dim=1)
            # Batch global & local streams through shared MSST-Mamba: (2 * batch, L, embed_dim)
            paired = torch.cat((global_tokens, local_tokens), dim=0)
            # Temporal mean and L2 normalization per stream: (2 * batch, embed_dim)
            pooled = F.normalize(self.msst_mamba(paired).mean(dim=1), p=2.0, dim=1)
            global_emb, local_emb = pooled.split(batch_size, dim=0)
            # Average global and local embeddings for this scale: (batch, embed_dim)
            scale_embeddings.append(
                torch.stack((global_emb, local_emb), dim=1).mean(dim=1)
            )
        # Average representations across temporal scales: (batch, embed_dim)
        fused = torch.stack(scale_embeddings, dim=1).mean(dim=1)
        # Dropout and linear classification head: (batch, n_outputs)
        return self.final_layer(self.dropout(fused))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decode raw multi-channel EEG windows with ``MSGM``.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(batch, n_outputs)``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"MSGM expects 3-D input (batch, n_chans, n_times), got {x.ndim}-D."
            )
        check_n_chans(x, self.n_chans, "MSGM")
        if x.shape[2] != self.n_times:
            raise ValueError(f"MSGM expects n_times={self.n_times}, got {x.shape[2]}.")
        # Extract multi-scale Welch rPSD sequences: list of (batch, L_s, n_chans, n_bands)
        scale_tensors = self.feature_extractor(x)
        # Run spatial priors, ChebyNet encoders, MSST-Mamba, and classifier: (batch, n_outputs)
        return self.forward_scales(scale_tensors)


def _build_welch_rpsd_tables(
    nperseg: int,
    sfreq: float,
    freq_bands: tuple[tuple[float, float], ...],
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """Build Hann-windowed real-DFT and trapezoidal bandpower tables in pure Python."""
    lo_all = min(lo for lo, _ in freq_bands)
    hi_all = max(hi for _, hi in freq_bands)
    n_freqs = nperseg // 2 + 1
    df = sfreq / nperseg
    keep = [k for k in range(n_freqs) if lo_all <= k * df <= hi_all]
    if len(keep) < 2:
        raise ValueError(
            f"Welch segment length nperseg={nperseg} at sfreq={sfreq} Hz yields "
            f"fewer than 2 frequency bins in [{lo_all}, {hi_all}] Hz."
        )
    kept_freqs = [k * df for k in keep]
    two_pi_over_n = 2.0 * math.pi / nperseg
    # Periodic Hann window matching scipy.signal.welch(..., window="hann").
    hann = [0.5 - 0.5 * math.cos(two_pi_over_n * n) for n in range(nperseg)]
    hann_energy = sum(w * w for w in hann)
    cos_table: list[list[float]] = []
    sin_table: list[list[float]] = []
    for n in range(nperseg):
        w_n = hann[n]
        cos_table.append([w_n * math.cos(two_pi_over_n * n * k) for k in keep])
        sin_table.append([-w_n * math.sin(two_pi_over_n * n * k) for k in keep])

    one_sided = [
        1.0 if (k == 0 or (nperseg % 2 == 0 and k == nperseg // 2)) else 2.0
        for k in keep
    ]
    welch_scale = [s / (sfreq * hann_energy) for s in one_sided]
    n_kept = len(keep)
    band_specs = [*freq_bands, (lo_all, hi_all)]
    band_weights = [[0.0] * len(band_specs) for _ in range(n_kept)]
    for col_idx, (lo, hi) in enumerate(band_specs):
        idxs = [i for i, f in enumerate(kept_freqs) if lo <= f <= hi]
        if len(idxs) >= 2:
            for pos in range(len(idxs) - 1):
                i0, i1 = idxs[pos], idxs[pos + 1]
                half_step = 0.5 * (kept_freqs[i1] - kept_freqs[i0])
                band_weights[i0][col_idx] += half_step
                band_weights[i1][col_idx] += half_step
        for i in range(n_kept):
            band_weights[i][col_idx] *= welch_scale[i]
    return cos_table, sin_table, band_weights


class _ScaleRPSDExtractor(nn.Module):
    """Single-scale Welch relative bandpower (rPSD) extractor in real arithmetic.

    Steps: slice sub-windows (``end < n_times``) -> unfold Welch segments ->
    mean-detrend -> Hann-windowed real DFT power -> average across segments ->
    trapezoidal bandpower / clamped total power -> transpose to
    ``(batch, seq_len, n_chans, n_bands)``.
    Input shape: ``(batch, n_chans, n_times)``.
    Output shape: ``(batch, seq_len, n_chans, n_bands)``.
    """

    def __init__(
        self,
        n_times: int,
        sfreq: float,
        window_samples: int,
        step_samples: int,
        nperseg: int,
        nstep: int,
        freq_bands: tuple[tuple[float, float], ...],
        rpsd_eps: float,
    ) -> None:
        super().__init__()
        self.trim_end = n_times - 1
        self.window_samples = window_samples
        self.step_samples = step_samples
        self.nperseg = nperseg
        self.nstep = nstep
        self.rpsd_eps = rpsd_eps

        cos_table, sin_table, band_weights = _build_welch_rpsd_tables(
            nperseg=nperseg, sfreq=sfreq, freq_bands=freq_bands
        )
        dtype = torch.get_default_dtype()
        self.register_buffer(
            "cos_basis", torch.tensor(cos_table, dtype=dtype), persistent=False
        )
        self.register_buffer(
            "sin_basis", torch.tensor(sin_table, dtype=dtype), persistent=False
        )
        self.register_buffer(
            "band_weights", torch.tensor(band_weights, dtype=dtype), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Slice sub-windows excluding exact right endpoint: (batch, C, L, window_samples)
        sub_windows = x[:, :, : self.trim_end].unfold(
            -1, self.window_samples, self.step_samples
        )
        # Split each sub-window into overlapping Welch segments: (batch, C, L, S, nperseg)
        segments = sub_windows.unfold(-1, self.nperseg, self.nstep)
        # Constant detrend matching scipy.signal.welch: (batch, C, L, S, nperseg)
        segments = segments - segments.mean(dim=-1, keepdim=True)
        # Real-valued one-sided DFT power averaged across segments: (batch, C, L, n_kept)
        real = segments @ self.cos_basis
        imag = segments @ self.sin_basis
        psd = (real.square() + imag.square()).mean(dim=-2)
        # Trapezoidal bandpower and total power: (batch, C, L, n_bands + 1)
        powers = psd @ self.band_weights
        band_power = powers[..., :-1]
        total_power = powers[..., -1:].clamp_min(self.rpsd_eps)
        # Normalize to relative PSD and reorder to (batch, L, C, n_bands)
        return (band_power / total_power).transpose(1, 2)


class _MultiScaleRPSDExtractor(nn.Module):
    """Multi-scale Welch rPSD extractor applying one extractor per temporal scale.

    Steps: run each scale's :class:`_ScaleRPSDExtractor` on ``x`` and collect
    the resulting 4-D scale tensors into a list.
    Input shape: ``(batch, n_chans, n_times)``.
    Output shape: list of ``(batch, L_s, n_chans, n_bands)`` tensors.
    """

    def __init__(
        self,
        n_times: int,
        sfreq: float,
        scale_specs: list[tuple[int, int, int, int, int]],
        freq_bands: tuple[tuple[float, float], ...],
        rpsd_eps: float,
    ) -> None:
        super().__init__()
        self.scales = nn.ModuleList(
            [
                _ScaleRPSDExtractor(
                    n_times=n_times,
                    sfreq=sfreq,
                    window_samples=win_samples,
                    step_samples=step_samples,
                    nperseg=nperseg,
                    nstep=nstep,
                    freq_bands=freq_bands,
                    rpsd_eps=rpsd_eps,
                )
                for win_samples, step_samples, _, nperseg, nstep in scale_specs
            ]
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # Compute rPSD tensor for each configured temporal scale
        outputs: list[torch.Tensor] = []
        for scale_extractor in self.scales:
            outputs.append(scale_extractor(x))
        return outputs


class _SpatialPriorBuilder(nn.Module):
    """Construct per-sample global and region-masked local spatial adjacency matrices.

    Steps: reshape ``(B, L, C, F)`` to ``(B, C, L * F)`` -> linear projection +
    bias to ``(B, C, L)`` -> pairwise PCC, Manhattan distance, and safe
    Euclidean distance -> sorted linear-interpolated quantile thresholds ->
    Gaussian kernel masked by ``(PCC >= Q_pcc) & (MD <= Q_md)`` -> apply
    ``local_region_mask`` for the local graph.
    Input shape: ``scale_x`` of ``(batch, seq_len, n_chans, n_bands)``,
    ``local_region_mask`` of ``(n_chans, n_chans)``.
    Output shape: pair of ``(batch, n_chans, n_chans)`` tensors.
    """

    def __init__(
        self,
        n_chans: int,
        seq_len: int,
        n_bands: int,
        pcc_quantile: float,
        md_quantile: float,
        prior_eps: float,
    ) -> None:
        super().__init__()
        self.n_chans = n_chans
        self.seq_len = seq_len
        self.n_bands = n_bands
        self.prior_eps = prior_eps
        self.projection = nn.Parameter(torch.empty(seq_len * n_bands, seq_len))
        self.bias = nn.Parameter(torch.zeros(n_chans, seq_len))

        n_pairs = n_chans * n_chans
        pcc_pos = pcc_quantile * (n_pairs - 1)
        self.pcc_lo = int(math.floor(pcc_pos))
        self.pcc_hi = int(math.ceil(pcc_pos))
        self.pcc_frac = pcc_pos - self.pcc_lo

        md_pos = md_quantile * (n_pairs - 1)
        self.md_lo = int(math.floor(md_pos))
        self.md_hi = int(math.ceil(md_pos))
        self.md_frac = md_pos - self.md_lo

    def forward(
        self, scale_x: torch.Tensor, local_region_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = scale_x.shape[0]
        # Flatten per-sample temporal-spectral features per channel: (batch, C, L * F)
        flattened = scale_x.reshape(
            batch_size, self.n_chans, self.seq_len * self.n_bands
        )
        # Learnable scale projection and channel bias: (batch, C, L)
        transformed = flattened @ self.projection + self.bias

        # Pairwise Pearson correlation matrix: (batch, C, C)
        centered = transformed - transformed.mean(dim=-1, keepdim=True)
        std = transformed.std(dim=-1, keepdim=True).clamp_min(self.prior_eps)
        normalized = centered / std
        pcc_matrix = (normalized @ normalized.transpose(-1, -2)) / self.seq_len

        # Pairwise Manhattan and safe Euclidean distances (no cdist): (batch, C, C)
        diff = transformed.unsqueeze(-2) - transformed.unsqueeze(-3)
        md_matrix = diff.abs().sum(dim=-1)
        sq_dist = diff.square().sum(dim=-1)
        nonzero = sq_dist > 0
        safe_sq = torch.where(nonzero, sq_dist, torch.ones_like(sq_dist))
        euclidean = torch.where(nonzero, torch.sqrt(safe_sq), torch.zeros_like(sq_dist))

        # Per-sample linear-interpolated quantiles via sort: (batch, 1, 1)
        pcc_sorted = torch.sort(pcc_matrix.reshape(batch_size, -1), dim=-1).values
        pcc_thresh = (
            pcc_sorted[:, self.pcc_lo]
            + self.pcc_frac * (pcc_sorted[:, self.pcc_hi] - pcc_sorted[:, self.pcc_lo])
        ).view(batch_size, 1, 1)
        md_sorted = torch.sort(md_matrix.reshape(batch_size, -1), dim=-1).values
        md_thresh = (
            md_sorted[:, self.md_lo]
            + self.md_frac * (md_sorted[:, self.md_hi] - md_sorted[:, self.md_lo])
        ).view(batch_size, 1, 1)

        # Adaptive Gaussian bandwidth and thresholded global adjacency: (batch, C, C)
        sigma = (
            (
                euclidean.mean(dim=(-2, -1), keepdim=True)
                + euclidean.std(dim=(-2, -1), keepdim=True)
            )
            * 0.5
        ).clamp_min(self.prior_eps)
        gaussian = torch.exp(-sq_dist / (2.0 * sigma.square()))
        edge_mask = ((pcc_matrix >= pcc_thresh) & (md_matrix <= md_thresh)).to(
            scale_x.dtype
        )
        global_graph = gaussian * edge_mask
        # Restrict global graph to intra-region edges: (batch, C, C)
        local_graph = global_graph * local_region_mask.to(scale_x.dtype).unsqueeze(0)
        return global_graph, local_graph


class _ChebyshevGraphEncoder(nn.Module):
    """Multi-layer ChebyNet encoder with graph-to-token linear projection.

    Steps: compute normalized Laplacian ``-D^{-1/2} A D^{-1/2}`` -> apply
    ``num_layers`` :class:`~braindecode.modules.ChebyshevGraphConv` layers with
    subtracted bias and ``activation`` -> flatten nodes and project to
    ``hidden_features``.
    Input shape: ``x`` of ``(batch, seq_len, num_nodes, in_features)``,
    ``adjacency`` of ``(batch, num_nodes, num_nodes)``.
    Output shape: ``(batch, seq_len, hidden_features)``.
    """

    def __init__(
        self,
        num_layers: int,
        num_nodes: int,
        in_features: int,
        hidden_features: int,
        chebyshev_order: int,
        laplacian_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.laplacian_eps = laplacian_eps
        self.convs = nn.ModuleList(
            [
                ChebyshevGraphConv(
                    in_features=in_features if idx == 0 else hidden_features,
                    out_features=hidden_features,
                    cheb_order=chebyshev_order,
                )
                for idx in range(num_layers)
            ]
        )
        self.biases = nn.ParameterList(
            [
                nn.Parameter(torch.empty(1, 1, hidden_features))
                for _ in range(num_layers)
            ]
        )
        self.act = activation()
        self.tokenizer = nn.Linear(num_nodes * hidden_features, hidden_features)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        # Normalized Laplacian -D^{-1/2} A D^{-1/2}: (batch, 1, C, C)
        degree = adjacency.sum(dim=-1)
        deg_inv_sqrt = torch.rsqrt(degree + self.laplacian_eps)
        laplacian = -(
            deg_inv_sqrt.unsqueeze(-1) * adjacency * deg_inv_sqrt.unsqueeze(-2)
        ).unsqueeze(1)
        # Sequential Chebyshev spectral filtering: (batch, seq_len, C, hidden_features)
        h = x
        for conv, bias in zip(self.convs, self.biases):
            h = self.act(conv(h, laplacian) - bias.unsqueeze(0))
        # Flatten node features per time step and project: (batch, seq_len, hidden_features)
        batch_size, seq_len, _, _ = h.shape
        return self.tokenizer(h.reshape(batch_size, seq_len, -1))


class _SelectiveStateSpaceMixer(nn.Module):
    """Pure-PyTorch Mamba selective state-space layer (no ``mamba_ssm``).

    Steps: ``in_proj`` -> split into value & gate -> causal depthwise
    ``conv1d`` + activation -> input-dependent ``(delta, B, C)`` via
    ``x_proj`` & ``dt_proj`` -> sequential selective scan with ``A_log`` and
    skip ``D`` -> multiply by activated gate -> ``out_proj``.
    Input and output shapes: ``(batch, seq_len, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dt_rank: int,
        conv_bias: bool,
        mamba_bias: bool,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.d_state = d_state
        self.d_inner = expand * embed_dim
        self.dt_rank = dt_rank

        self.in_proj = nn.Linear(embed_dim, self.d_inner * 2, bias=mamba_bias)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=conv_bias,
        )
        self.x_proj = nn.Linear(self.d_inner, dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(dt_rank, self.d_inner, bias=True)
        self.A_log = nn.Parameter(torch.empty(self.d_inner, d_state))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, embed_dim, bias=mamba_bias)
        self.act = activation()

    def _selective_scan(
        self,
        u: torch.Tensor,
        delta: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, length, d_inner = u.shape
        # Discretize continuous state transition and input terms: (batch, L, d_inner, d_state)
        delta_a = torch.exp(delta.unsqueeze(-1) * a)
        delta_b_u = (delta * u).unsqueeze(-1) * b.unsqueeze(2)
        # Sequential state-space recurrence across steps: (batch, L, d_inner)
        state = torch.zeros(
            batch_size, d_inner, self.d_state, device=u.device, dtype=u.dtype
        )
        outputs: list[torch.Tensor] = []
        for step in range(length):
            state = delta_a[:, step] * state + delta_b_u[:, step]
            outputs.append((state * c[:, step].unsqueeze(1)).sum(dim=-1))
        y = torch.stack(outputs, dim=1)
        # Add direct skip term u * D: (batch, L, d_inner)
        return y + u * d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, length, _ = x.shape
        # Input projection split into state stream and multiplicative gate: 2 x (batch, L, d_inner)
        x_branch, gate = self.in_proj(x).split(self.d_inner, dim=-1)
        # Causal depthwise temporal convolution and activation: (batch, L, d_inner)
        x_branch = self.conv1d(x_branch.transpose(1, 2))[:, :, :length].transpose(1, 2)
        x_branch = self.act(x_branch)

        # Input-dependent SSM parameters (delta, B, C) and negative decay A
        a = -torch.exp(self.A_log.to(x.dtype))
        d = self.D.to(x.dtype)
        x_dbl = self.x_proj(x_branch)
        delta, b_mat, c_mat = x_dbl.split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(delta))
        # Selective state-space scan, gated activation, and output projection: (batch, L, embed_dim)
        y = self._selective_scan(x_branch, delta, a, b_mat, c_mat, d)
        y = y * self.act(gate)
        return self.out_proj(y.reshape(batch_size, length, self.d_inner))


class _MSSTMambaLayer(nn.Module):
    """Pre-RMSNorm residual selective state-space layer of MSST-Mamba.

    Steps: :class:`torch.nn.RMSNorm` -> :class:`_SelectiveStateSpaceMixer` ->
    add input skip connection.
    Input and output shapes: ``(batch, seq_len, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dt_rank: int,
        conv_bias: bool,
        mamba_bias: bool,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(embed_dim, eps=norm_eps)
        self.mixer = _SelectiveStateSpaceMixer(
            embed_dim=embed_dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dt_rank=dt_rank,
            conv_bias=conv_bias,
            mamba_bias=mamba_bias,
            activation=activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm selective state-space mixing with residual skip: (batch, L, embed_dim)
        return self.mixer(self.norm(x)) + x


class _MSSTMambaStack(nn.Module):
    """Stack of MSST-Mamba selective state-space layers with final RMSNorm.

    Steps: apply ``n_layers`` :class:`_MSSTMambaLayer` stages sequentially ->
    final :class:`torch.nn.RMSNorm`.
    Input and output shapes: ``(batch, seq_len, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_layers: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dt_rank: int,
        conv_bias: bool,
        mamba_bias: bool,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                _MSSTMambaLayer(
                    embed_dim=embed_dim,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dt_rank=dt_rank,
                    conv_bias=conv_bias,
                    mamba_bias=mamba_bias,
                    norm_eps=norm_eps,
                    activation=activation,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.RMSNorm(embed_dim, eps=norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Run MSST-Mamba stack and final RMS normalization: (batch, L, embed_dim)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


# 10-region anatomical partition for the 62-channel SEED montage, from
# Liu et al. (Front. Neurosci., 2026) reference ``REGION_MAP_62_10``.
_REGION_MAP_62_10: tuple[int, ...] = (
    0,
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    2,
    2,
    2,
    3,
    3,
    3,
    1,
    1,
    1,
    2,
    2,
    2,
    3,
    3,
    3,
    4,
    4,
    4,
    5,
    5,
    5,
    6,
    6,
    6,
    4,
    4,
    4,
    5,
    5,
    5,
    6,
    6,
    6,
    7,
    7,
    7,
    5,
    5,
    5,
    8,
    8,
    8,
    7,
    7,
    9,
    9,
    9,
    8,
    8,
    7,
    9,
    9,
    9,
    8,
)

# 10-region anatomical partition for the 32-channel THU-EP/FACED montage
# (Fp1, Fp2, Fz, F3, F4, F7, F8, FC1, FC2, FC5, FC6, Cz, C3, C4, T7, T8,
# A1, A2, CP1, CP2, CP5, CP6, Pz, P3, P4, P7, P8, PO3, PO4, Oz, O1, O2),
# from Liu et al. (Front. Neurosci., 2026) reference ``REGION_MAP_32_10``.
_REGION_MAP_32_10: tuple[int, ...] = (
    0,
    0,
    0,
    1,
    2,
    1,
    2,
    1,
    2,
    1,
    2,
    3,
    3,
    3,
    4,
    5,
    4,
    5,
    6,
    7,
    6,
    7,
    8,
    6,
    7,
    6,
    7,
    9,
    9,
    8,
    9,
    9,
)


def _default_region_ids(n_chans: int) -> tuple[int, ...]:
    """Return the predefined anatomical region map for 62/32 channels, else singletons."""
    if n_chans == 62:
        return _REGION_MAP_62_10
    if n_chans == 32:
        return _REGION_MAP_32_10
    return tuple(range(n_chans))
