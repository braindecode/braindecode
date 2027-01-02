# Authors: Yifan Wang and the NeurDuo-EEG authors (original model)
#          Braindecode developers (PyTorch adaptation)
#
# License: MIT
# Adapted from https://github.com/YifaNNW/NeurDuo-EEG (commit 8a3fa839, MIT),
# with the Mamba-1 selective SSM block (Gu & Dao, 2023) implemented in pure PyTorch.

from __future__ import annotations

import functools
import math
from typing import Annotated

import mne
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import check_n_chans
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    check_bounds,
    check_divisible,
)
from braindecode.util import resolve_montage_name


class NeurDuoEEG(EEGModuleMixin, nn.Module, license="mit"):
    r"""NeurDuo-EEG from Wang et al. (2026) [neurduo]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent` :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel` :bdg-danger:`Foundation Model`

    :Application: General
    :Modality: EEG
    :Task: Classification, Embedding
    :Sampling rate: 256 Hz
    :Inputs: chs_info, n_outputs
    :Example: ``NeurDuoEEG(n_chans=19, chs_info=eeg_chs_info, n_outputs=4, n_times=1024, sfreq=256.0)``

    .. figure:: ../_static/model/neurduo_eeg_arch.png
       :align: center
       :alt: NeurDuo-EEG architecture
       :width: 100%

       Overview of NeurDuo-EEG: multi-kernel signal patch encoding with
       electrode-position metadata, a per-channel fast causal Mamba stream with
       interleaved cross-channel attention, periodic attention-weighted memory
       consolidation, a slow causal Mamba stream, and gated retrieval from a
       fixed-capacity explicit memory bank. Reproduced from ``figure/framework.png``
       of [neurduo]_ (MIT License).

    .. versionadded:: 2.2

    A causal long-sequence EEG foundation model with channel-resolved
    persistent state and explicit multi-timescale memory, adapted from the
    official implementation [neurduo]_. Pre-training expects EEG band-pass
    filtered to 0.5–75 Hz (plus notch filtering) and resampled to 256 Hz, split
    into 0.5 s chunks (``patch_size=128``). The selective state-space layers
    use a pure-PyTorch Mamba-1 [mamba]_ recurrence with no custom kernel
    dependency.

    .. rubric:: Architecture Overview

    With ``B`` windows, ``C`` electrodes, ``T`` samples, chunk length ``L``
    (``patch_size``), stride ``R`` (``patch_stride``),
    ``S = 1 + (T - L) // R`` chunks, fast width ``D_f`` (``embed_dim``), slow
    width ``D_s`` (``slow_dim``), and ``K = S // write_every_n_steps`` memory
    tokens:

    .. code-block:: text

       EEG (B, C, T)
       -> chunk & window-normalize      (B, S, C, L)
       -> signal_patch_encoder          (B, S, C, D_f)
       -> + metadata_encoder            (B, S, C, D_f)
       -> spatial_norm                  (B * C, S, D_f)
       -> fast_backbone (Mamba-1 + periodic cross-channel attention)
                                        (B * C, S, D_f)
       -> memory_writer (every N steps) (B * C, K, D_s)
       -> slow_backbone (Mamba-1)       (B * C, K, D_s) -> hold per step (B * C, S, D_s)
       -> + memory_context (gated causal bank retrieval)
                                        (B * C, S, D_s)
       -> concat [fast, slow]           (B, C, S, D_f + D_s)
       -> mean over (C, S)              (B, D_f + D_s)
       -> final_layer                   (B, n_outputs)

    .. rubric:: Macro Components

    - ``NeurDuoEEG.signal_patch_encoder`` **Multi-kernel chunk encoder**

      *Operations.* Applies parallel two-layer 1D convolution branches with
      kernel sizes ``patch_kernel_sizes`` (3, 7, and 15 by default) followed by
      ``patch_refine_kernel_size`` (3), merges them with a pointwise
      convolution, pools each chunk across time via learned attention weights
      :math:`w_t = \mathrm{softmax}(W_g h_t)`, and projects to ``embed_dim``.
      *Role.* Extracts multi-scale waveform representations for every channel
      and 0.5 s chunk independently.

    - ``NeurDuoEEG.metadata_encoder`` **Electrode position and reference encoder**

      *Operations.* Encodes each channel's unit-normalized 3D coordinate with a
      two-layer MLP (``3 -> metadata_hidden_dim -> embed_dim``) and adds a
      learned reference-type embedding from ``max_reference_types`` slots.
      *Role.* Identifies electrodes by their scalp geometry and reference
      convention without fixing a channel ordering.

    - ``NeurDuoEEG.spatial_norm`` **Pre-backbone channel normalization**

      *Operations.* ``LayerNorm(embed_dim)`` applied to summed signal and
      metadata tokens (``LightweightSpatialMixer.norm`` in the reference code).
      *Role.* Stabilizes token magnitudes entering the fast recurrent stream.

    - ``NeurDuoEEG.fast_backbone`` **Fast causal Mamba stream with channel attention**

      *Operations.* ``n_layers`` pre-LayerNorm residual Mamba-1 selective
      state-space blocks [mamba]_ operating causally along the chunk axis of
      each channel, interleaved every ``channel_attn_every`` layers with
      pre-LayerNorm multi-head self-attention across channels at each chunk
      step, followed by a final ``LayerNorm``. *Role.* Tracks rapid
      chunk-to-chunk dynamics per channel while exchanging spatial context
      across electrodes.

    - ``NeurDuoEEG.memory_writer`` **Periodic memory consolidator**

      *Operations.* Every ``write_every_n_steps`` chunks (4 chunks / 2 s by
      default), takes up to ``min(queue_size, writer_window)`` trailing fast
      states, pools them with learned scalar attention scores, and projects
      ``LayerNorm(D_f) -> Linear(D_f, D_s)``. *Role.* Compresses recent fast
      dynamics into compact memory tokens.

    - ``NeurDuoEEG.slow_backbone`` **Slow causal Mamba stream**

      *Operations.* ``slow_n_layers`` pre-LayerNorm residual Mamba-1 blocks
      over each channel's consolidated memory tokens, zero-order held between
      write steps (zero before the first write step). *Role.* Maintains
      long-timescale persistent state across minutes to hours.

    - ``NeurDuoEEG.memory_context`` **Explicit memory bank retrieval**

      *Operations.* Causal dot-product attention from each fast state
      :math:`h^{\text{fast}}_t` (query) to the most recent
      ``memory_bank_size`` consolidated memory tokens available at step
      :math:`t`, modulated by a learned sigmoid gate
      :math:`g_t = \sigma(W_g [h^{\text{fast}}_t; c_t])`, then added to the
      held slow state:

      .. math::

         \tilde{h}^{\text{slow}}_t = h^{\text{slow}}_t + g_t \odot c_t.

      *Role.* Enables selective explicit retrieval of past episodes without
      relying solely on implicit recurrent compression.

    - ``NeurDuoEEG.final_layer`` **Classification head**

      *Operations.* ``LayerNorm -> Dropout -> Linear`` over the mean-pooled
      concatenation ``[fast, slow]`` of width ``embed_dim + slow_dim``.
      *Role.* Maps arbitrary-length windows to task logits; replaceable via
      :meth:`reset_head`.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Multi-scale causal dynamics at two timescales: chunk-level
      fast Mamba-1 recurrence (every 0.5 s) coupled with periodic consolidation
      (every 2 s) into a slow Mamba-1 recurrence and sliding explicit memory
      bank.
    - **Spatial.** Standard 10-05 electrode names (including legacy aliases
      ``T3/T4/T5/T6`` and optional reference suffixes such as ``-LE`` or
      ``-A1``) map to unit-normalized 3D coordinates from MNE's
      ``standard_1005`` montage; unrecognized names fall back to unit-normalized
      ``chs_info[i]["loc"][:3]``. Cross-channel self-attention mixes electrodes
      every ``channel_attn_every`` fast layers.
    - **Spectral.** No explicit Fourier transform in the backbone; multi-kernel
      1D convolutions learn local spectral filters from raw EEG chunks (the
      paper's discrete VQ spectral tokenizer is used only as a pre-training
      target).

    .. rubric:: Additional Mechanisms

    - **Window normalization.** When ``normalize_window=True`` (default, as in
      ``eeg_fm/finetune/net_eegfm.py``), each window is centered per channel
      across all chunks and divided by a single shared scale equal to the lower
      median of the positive per-channel standard deviations (clamped below at
      ``norm_eps``), preserving relative inter-channel amplitudes while
      handling silent channels safely.
    - **Model scales.** Defaults match **NeurDuo-Small** (4.70M backbone
      parameters: ``patch_hidden_dim=128``, ``embed_dim=256``, ``slow_dim=192``,
      ``n_layers=6``, ``slow_n_layers=3``). **NeurDuo-Base** (24.31M) uses
      ``(192, 480, 320, 10, 5)`` and **NeurDuo-Large** (67.83M) uses
      ``(256, 672, 448, 15, 7)``.
    - **Feature extraction.** ``model(x, return_features=True)`` returns
      ``{"features": (B, C, S, D_f + D_s), "embedding": (B, D_f + D_s),
      "cls_token": None}``. Build with ``n_outputs=None`` for a headless
      encoder and call :meth:`reset_head` to attach a task head.
    - **Equivalence notes.** The backbone matches ``EEGFM`` in
      ``YifaNNW/NeurDuo-EEG`` (commit ``8a3fa839``) layer for layer and matches
      exact parameter counts for Small, Base, and Large. The pure-PyTorch
      Mamba-1 selective scan matches ``mamba_ssm.Mamba`` mathematically (exact
      float64 parity against the reference scan; minor floating-point
      differences vs. fused GPU kernels). This class omits the pre-training-only
      ``VQTokenizer`` and ``FutureTokenPredictor``, the stateful single-step
      ``StreamRunner``, and replaces the task-specific fixed-length ``STHead``
      / ``StreamContextHead`` with a length-agnostic pooled linear head so
      arbitrary window lengths work natively. Unlike ``eeg_fm/electrodes.py``
      (which drops bare ``A1``/``A2``/``M1``/``M2`` channels during manifest
      building), every channel in ``chs_info`` is kept and placed via
      ``standard_1005`` or finite ``loc[:3]``, while ``-A1``/``-A2``/``-M1``/``-M2``
      suffixes still map to their reference-type IDs.

    Parameters
    ----------
    patch_size : int, default=128
        Number of time samples per chunk (upstream ``chunk_samples``; 0.5 s at
        256 Hz).
    patch_stride : int or None, default=None
        Stride in samples between consecutive chunks (upstream
        ``chunk_stride_samples``). Defaults to ``patch_size`` (non-overlapping).
    embed_dim : int, default=256
        Channel token and fast-stream feature dimension (upstream ``token_dim``
        and ``fast_dim``). Must be divisible by ``n_heads`` when
        ``channel_attn_every > 0``.
    slow_dim : int, default=192
        Slow-stream and memory-token feature dimension (upstream ``slow_dim``).
    patch_hidden_dim : int, default=128
        Hidden channel width of the multi-kernel signal patch encoder (upstream
        ``patch_hidden_dim`` / ``H``).
    patch_kernel_sizes : tuple of int, default=(3, 7, 15)
        Odd kernel sizes of the parallel temporal convolution branches in
        ``signal_patch_encoder`` (upstream ``patch_kernel_sizes``).
    patch_refine_kernel_size : int, default=3
        Odd kernel size of the second convolution layer in each patch branch.
    metadata_hidden_dim : int, default=64
        Hidden width of the 3D electrode-coordinate MLP (upstream
        ``metadata_hidden_dim``).
    max_reference_types : int, default=64
        Number of reference-type slots in the metadata embedding table
        (upstream ``max_reference_types``).
    n_layers : int, default=6
        Number of Mamba-1 layers in the fast stream (upstream
        ``fast_num_layers``).
    slow_n_layers : int, default=3
        Number of Mamba-1 layers in the slow stream (upstream
        ``slow_num_layers``).
    fast_d_state : int, default=16
        SSM state dimension of each fast Mamba-1 layer (upstream
        ``fast_d_state``).
    slow_d_state : int, default=16
        SSM state dimension of each slow Mamba-1 layer (upstream
        ``slow_d_state``).
    fast_expand : int, default=2
        Inner channel expansion factor of fast Mamba-1 layers (upstream
        ``fast_expand_factor``).
    slow_expand : int, default=2
        Inner channel expansion factor of slow Mamba-1 layers (upstream
        ``slow_expand_factor``).
    fast_conv_kernel_size : int, default=4
        Causal depthwise convolution kernel size of fast Mamba-1 layers
        (upstream ``fast_conv_kernel_size``).
    slow_conv_kernel_size : int, default=3
        Causal depthwise convolution kernel size of slow Mamba-1 layers
        (upstream ``slow_conv_kernel_size``).
    n_heads : int, default=4
        Number of heads in each interleaved cross-channel self-attention layer
        (upstream ``channel_attn_heads``).
    channel_attn_every : int, default=2
        Insert a cross-channel self-attention layer after every this many fast
        Mamba-1 layers (upstream ``channel_attn_every``). ``0`` disables
        cross-channel attention.
    queue_size : int, default=16
        Maximum short-queue length bounding the memory writer window (upstream
        ``queue_size``).
    writer_window : int, default=8
        Number of trailing fast states pooled per memory consolidation step
        (upstream ``writer_window``).
    memory_bank_size : int, default=8
        Maximum number of recent consolidated memory tokens attended by
        ``memory_context`` (upstream ``memory_bank_size``).
    write_every_n_steps : int, default=4
        Consolidation period in chunks (upstream ``write_every_n_steps``; 4
        chunks = 2 s at 0.5 s/chunk).
    dt_rank_divisor : int, default=16
        Divisor for the Mamba-1 step-size projection rank
        ``ceil(d_model / dt_rank_divisor)``.
    dt_min : float, default=1e-3
        Lower bound of the log-uniform initial Mamba-1 step sizes.
    dt_max : float, default=1e-1
        Upper bound of the log-uniform initial Mamba-1 step sizes.
    dt_init_floor : float, default=1e-4
        Minimum floor applied to initial Mamba-1 step sizes.
    dt_scale : float, default=1.0
        Scale factor for the uniform initialization of ``dt_proj.weight``.
    normalize_window : bool, default=True
        Whether to apply per-channel centering and shared median-std window
        normalization before patch encoding.
    norm_eps : float, default=1e-12
        Lower clamp on the shared window-normalization scale.
    drop_prob : float, default=0.1
        Dropout probability in ``final_layer``.
    activation : type of nn.Module, default=nn.GELU
        Activation class used in the signal patch encoder and metadata encoder.
    channel_strategy : str, default="native"
        How another montage reaches the backbone; see
        :class:`~braindecode.models.base.EEGModuleMixin`.
    channel_strategy_kwargs : dict or None, default=None
        Options for ``channel_strategy``.

    References
    ----------
    .. [neurduo] Wang, Y., Liu, H., Cui, Y., Cai, W., Li, S., Huang, X.,
       Liu, X., Sun, J., Sun, Y., Fan, C., Du, T., Yang, J., Li, Z., Zhang, Y.,
       Zhou, H., & Sun, J. (2026). NeurDuo-EEG: A Long-Sequence EEG Foundation
       Model with Persistent State and Explicit Memory. arXiv:2609.38587.
       https://github.com/YifaNNW/NeurDuo-EEG
    .. [mamba] Gu, A., & Dao, T. (2023). Mamba: Linear-Time Sequence Modeling
       with Selective State Spaces. arXiv:2312.00752.
    """

    _time_axis = "free"
    _channel_axis = "fixed"

    def __init__(
        self,
        # Braindecode signal parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model-specific parameters (defaults: NeurDuo-Small)
        patch_size: PositiveInt = 128,
        patch_stride: PositiveInt | None = None,
        embed_dim: PositiveInt = 256,
        slow_dim: PositiveInt = 192,
        patch_hidden_dim: PositiveInt = 128,
        patch_kernel_sizes: Annotated[tuple[OddInt, ...], Field(min_length=1)] = (
            3,
            7,
            15,
        ),
        patch_refine_kernel_size: OddInt = 3,
        metadata_hidden_dim: PositiveInt = 64,
        max_reference_types: PositiveInt = 64,
        n_layers: PositiveInt = 6,
        slow_n_layers: PositiveInt = 3,
        fast_d_state: PositiveInt = 16,
        slow_d_state: PositiveInt = 16,
        fast_expand: PositiveInt = 2,
        slow_expand: PositiveInt = 2,
        fast_conv_kernel_size: PositiveInt = 4,
        slow_conv_kernel_size: PositiveInt = 3,
        n_heads: PositiveInt = 4,
        channel_attn_every: NonNegativeInt = 2,
        queue_size: PositiveInt = 16,
        writer_window: PositiveInt = 8,
        memory_bank_size: PositiveInt = 8,
        write_every_n_steps: PositiveInt = 4,
        dt_rank_divisor: PositiveInt = 16,
        dt_min: PositiveFloat = 1e-3,
        dt_max: PositiveFloat = 1e-1,
        dt_init_floor: PositiveFloat = 1e-4,
        dt_scale: PositiveFloat = 1.0,
        normalize_window: bool = True,
        norm_eps: PositiveFloat = 1e-12,
        drop_prob: Probability = 0.1,
        activation: type[nn.Module] = nn.GELU,
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
    ) -> None:
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
            channel_strategy=channel_strategy,
            channel_strategy_kwargs=channel_strategy_kwargs,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq

        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )
        if channel_attn_every > 0:
            check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        check_bounds(dt_min=dt_min, dt_max=dt_max)
        if self._n_times is not None:
            check_bounds(patch_size=patch_size, n_times=self.n_times)

        resolved_stride = patch_size if patch_stride is None else patch_stride
        kernel_sizes = tuple(patch_kernel_sizes)

        # Resolve unit-normalized 3D coordinates and reference IDs from chs_info
        # on CPU first, then move to the active default device (supports meta).
        target_device = torch.get_default_device()
        positions_np, ref_ids_np = _resolve_channel_metadata(
            self.chs_info, max_reference_types
        )
        positions = torch.tensor(
            positions_np, dtype=torch.get_default_dtype(), device="cpu"
        ).to(target_device)
        ref_ids = torch.tensor(ref_ids_np, dtype=torch.long, device="cpu").to(
            target_device
        )

        self.patch_size = patch_size
        self.patch_stride = resolved_stride
        self.embed_dim = embed_dim
        self.slow_dim = slow_dim
        self.effective_writer_window = min(queue_size, writer_window)
        self.memory_bank_size = memory_bank_size
        self.write_every_n_steps = write_every_n_steps
        self.normalize_window = normalize_window
        self.norm_eps = norm_eps
        self._min_n_times = patch_size
        self._n_chans_resolved = positions.shape[0]

        # Derived from chs_info, so non-persistent buffers
        self.register_buffer("channel_positions", positions, persistent=False)
        self.register_buffer("reference_ids", ref_ids, persistent=False)

        self.signal_patch_encoder = _SignalPatchEncoder(
            patch_hidden_dim=patch_hidden_dim,
            token_dim=embed_dim,
            kernel_sizes=kernel_sizes,
            refine_kernel_size=patch_refine_kernel_size,
            activation=activation,
        )
        self.metadata_encoder = _MetadataEncoder(
            metadata_hidden_dim=metadata_hidden_dim,
            token_dim=embed_dim,
            max_reference_types=max_reference_types,
            activation=activation,
        )
        self.spatial_norm = nn.LayerNorm(embed_dim)
        self.fast_backbone = _MambaStack(
            model_dim=embed_dim,
            d_state=fast_d_state,
            n_layers=n_layers,
            expand=fast_expand,
            conv_kernel_size=fast_conv_kernel_size,
            channel_attn_every=channel_attn_every,
            n_heads=n_heads,
            dt_rank_divisor=dt_rank_divisor,
            dt_min=dt_min,
            dt_max=dt_max,
            dt_init_floor=dt_init_floor,
            dt_scale=dt_scale,
        )
        self.memory_writer = _MemoryWriter(
            fast_dim=embed_dim,
            slow_dim=slow_dim,
        )
        self.slow_backbone = _MambaStack(
            model_dim=slow_dim,
            d_state=slow_d_state,
            n_layers=slow_n_layers,
            expand=slow_expand,
            conv_kernel_size=slow_conv_kernel_size,
            channel_attn_every=0,
            n_heads=n_heads,
            dt_rank_divisor=dt_rank_divisor,
            dt_min=dt_min,
            dt_max=dt_max,
            dt_init_floor=dt_init_floor,
            dt_scale=dt_scale,
        )
        self.memory_context = _MemoryContext(
            fast_dim=embed_dim,
            slow_dim=slow_dim,
        )

        readout_dim = embed_dim + slow_dim
        self.final_layer = nn.Sequential(
            nn.LayerNorm(readout_dim),
            nn.Dropout(drop_prob),
            nn.Linear(readout_dim, self.n_outputs),
        )

    def _chunk_and_normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Split ``(B, C, T)`` into ``(B, S, C, L)`` chunks and optionally normalize."""
        batch_size, n_chans, n_times = x.shape
        if self.patch_stride == self.patch_size:
            # Non-overlapping reshape: (B, C, T) -> (B, C, S, L)
            n_steps = n_times // self.patch_size
            chunks = (
                x.narrow(-1, 0, n_steps * self.patch_size)
                .contiguous()
                .view(batch_size, n_chans, n_steps, self.patch_size)
            )
        else:
            # Overlapping sliding chunks: (B, C, T) -> (B, C, S, L)
            chunks = x.unfold(-1, self.patch_size, self.patch_stride)
        # Reorder to time-major chunks: (B, S, C, L)
        chunks = chunks.permute(0, 2, 1, 3).contiguous()
        if not self.normalize_window:
            return chunks
        # Window normalization in >= float32: center per channel, divide by lower
        # median of positive per-channel standard deviations (silent-safe).
        norm_dtype = torch.promote_types(chunks.dtype, torch.float32)
        c_f = chunks.to(norm_dtype)
        centered = c_f - c_f.mean(dim=(1, 3), keepdim=True)  # (B, S, C, L)
        if chunks.shape[1] * chunks.shape[3] <= 1:
            return centered.to(chunks.dtype)
        var = centered.var(dim=(1, 3))  # (B, C)
        positive = var > 0  # (B, C)
        safe_var = torch.where(positive, var, torch.ones_like(var))  # (B, C)
        std = torch.where(positive, safe_var.sqrt(), torch.zeros_like(var))  # (B, C)
        n_pos = positive.sum(dim=1)  # (B,)
        # Finite sentinel strictly above every positive std keeps backward finite
        # even when an entire window is silent (n_pos == 0).
        sentinel = std.detach().max(dim=1, keepdim=True).values + 1.0  # (B, 1)
        ordered, _ = torch.sort(torch.where(positive, std, sentinel), dim=1)  # (B, C)
        median_idx = torch.div(n_pos - 1, 2, rounding_mode="floor").clamp_min(0)  # (B,)
        scale = (
            ordered.gather(1, median_idx.unsqueeze(1))
            .squeeze(1)
            .clamp_min(self.norm_eps)
        )  # (B,)
        scale = torch.where(n_pos > 0, scale, torch.ones_like(scale))  # (B,)
        return (centered / scale.view(-1, 1, 1, 1)).to(chunks.dtype)

    def _consolidate_memory(self, fast_states: torch.Tensor) -> torch.Tensor:
        """Pool trailing fast-state windows every ``write_every_n_steps`` chunks.

        Maps ``(B * C, S, D_f)`` -> ``(B * C, K, D_s)`` where
        ``K = S // write_every_n_steps``.
        """
        bc, n_steps, fast_dim = fast_states.shape
        n_every = self.write_every_n_steps
        k_total = n_steps // n_every
        if k_total == 0:
            return fast_states.new_empty(bc, 0, self.slow_dim)

        win = self.effective_writer_window
        # Partial windows at the start where (m + 1) * write_every_n_steps < win
        n_partial = min(k_total, (win - 1) // n_every)
        parts: list[torch.Tensor] = []
        for idx in range(n_partial):
            size = (idx + 1) * n_every
            # (B * C, size, D_f) -> (B * C, 1, D_s)
            parts.append(self.memory_writer(fast_states[:, :size]).unsqueeze(1))

        # Vectorize all full windows of length win in a single batched pass
        n_full = k_total - n_partial
        if n_full > 0:
            ends = (
                torch.arange(n_partial, k_total, device=fast_states.device) + 1
            ) * n_every  # (n_full,)
            offsets = torch.arange(-win, 0, device=fast_states.device)  # (win,)
            indices = ends.unsqueeze(1) + offsets.unsqueeze(0)  # (n_full, win)
            windows = fast_states[:, indices.reshape(-1)].reshape(
                bc * n_full, win, fast_dim
            )  # (B * C * n_full, win, D_f)
            full_tokens = self.memory_writer(windows).reshape(
                bc, n_full, self.slow_dim
            )  # (B * C, n_full, D_s)
            parts.append(full_tokens)

        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Encode continuous EEG windows and return logits or fused states.

        Parameters
        ----------
        x : torch.Tensor
            EEG of shape ``(batch, n_chans, n_times)`` in the channel order of
            ``chs_info``, with ``n_times >= patch_size``.
        return_features : bool, default=False
            When ``True``, return ``{"features", "embedding", "cls_token"}``
            instead of classification logits.

        Returns
        -------
        torch.Tensor or dict
            Logits of shape ``(batch, n_outputs)``, or a dictionary with
            ``features`` of shape ``(batch, n_chans, n_steps, embed_dim + slow_dim)``,
            ``embedding`` of shape ``(batch, embed_dim + slow_dim)``, and
            ``cls_token=None``.
        """
        check_n_chans(x, self._n_chans_resolved, "NeurDuoEEG")
        if x.shape[-1] < self.patch_size:
            raise ValueError(
                f"NeurDuoEEG needs at least {self.patch_size} time samples "
                f"(one chunk); got {x.shape[-1]}."
            )

        # 1. Chunk input and apply window normalization: (B, C, T) -> (B, S, C, L)
        chunks = self._chunk_and_normalize(x)
        batch_size, n_steps, n_chans, patch_len = chunks.shape

        # 2. Multi-kernel signal patch encoding per chunk: (B * S, C, L) -> (B, S, C, D_f)
        signal_tokens = self.signal_patch_encoder(
            chunks.reshape(batch_size * n_steps, n_chans, patch_len)
        ).view(batch_size, n_steps, n_chans, self.embed_dim)

        # 3. Electrode 3D coordinate + reference metadata: (C, 3), (C,) -> (C, D_f)
        meta_tokens = self.metadata_encoder(
            self.channel_positions.to(dtype=x.dtype), self.reference_ids
        )
        # Sum signal and metadata tokens and normalize: (B, S, C, D_f)
        tokens = self.spatial_norm(
            signal_tokens + meta_tokens.unsqueeze(0).unsqueeze(0)
        )
        # Reorder to per-channel chunk sequences: (B * C, S, D_f)
        chunk_tokens = tokens.permute(0, 2, 1, 3).reshape(
            batch_size * n_chans, n_steps, self.embed_dim
        )

        # 4. Fast causal Mamba-1 stream with periodic cross-channel attention: (B * C, S, D_f)
        fast_states = self.fast_backbone(chunk_tokens, n_chans=n_chans)

        # 5. Periodic memory consolidation into slow tokens: (B * C, K, D_s)
        memory_tokens = self._consolidate_memory(fast_states)
        slot_index = (
            torch.arange(n_steps, device=x.device) + 1
        ) // self.write_every_n_steps - 1  # (S,)

        # 6. Slow causal Mamba-1 stream held across steps + explicit memory retrieval
        if memory_tokens.shape[1] == 0:
            slow_states = fast_states.new_zeros(
                batch_size * n_chans, n_steps, self.slow_dim
            )
        else:
            # Scan consolidated memory tokens: (B * C, K, D_s)
            slow_seq = self.slow_backbone(memory_tokens, n_chans=n_chans)
            # Zero-order hold latest slow state for each fast step: (B * C, S, D_s)
            gather_idx = (
                slot_index.clamp(min=0)
                .view(1, n_steps, 1)
                .expand(batch_size * n_chans, n_steps, self.slow_dim)
            )
            available = (slot_index >= 0).view(1, n_steps, 1).to(slow_seq.dtype)
            slow_states = torch.gather(slow_seq, 1, gather_idx) * available
            # Add gated causal attention over the explicit memory bank: (B * C, S, D_s)
            slow_states = slow_states + self.memory_context(
                fast_states, memory_tokens, slot_index, self.memory_bank_size
            )

        # 7. Splice fast and slow states and reshape to (B, C, S, D_f + D_s)
        fused = torch.cat([fast_states, slow_states], dim=-1).view(
            batch_size, n_chans, n_steps, self.embed_dim + self.slow_dim
        )
        # Global mean pooling over channels and chunks: (B, D_f + D_s)
        embedding = fused.mean(dim=(1, 2))
        if return_features:
            return {"features": fused, "embedding": embedding, "cls_token": None}

        # 8. Task head: (B, D_f + D_s) -> (B, n_outputs)
        return self.final_layer(embedding)


# -----------------------------------------------------------------------------
# Private blocks and electrode-metadata helpers, below the public model class
# -----------------------------------------------------------------------------


class _SignalPatchEncoder(nn.Module):
    """Multi-kernel 1D convolutional encoder with attention-gated pooling.

    Maps a batch of per-channel EEG chunks ``(batch, n_chans, patch_size)`` to
    channel tokens ``(batch, n_chans, token_dim)``:

    1. parallel 2-layer 1D convolutions (one per entry in ``kernel_sizes``)
       over each single-channel chunk, ``(batch * n_chans, patch_hidden_dim, patch_size)``;
    2. channel concatenation and pointwise fusion to ``patch_hidden_dim``;
    3. learned scalar temporal attention pooling across ``patch_size`` samples,
       ``(batch * n_chans, patch_hidden_dim)``;
    4. linear projection to ``(batch, n_chans, token_dim)``.

    Parameters
    ----------
    patch_hidden_dim : int
        Feature width of each convolutional branch and the fused map.
    token_dim : int
        Output token width.
    kernel_sizes : tuple of int
        Odd kernel sizes for the first convolution of each parallel branch.
    refine_kernel_size : int
        Odd kernel size for the second convolution of each branch.
    activation : type of nn.Module
        Activation class applied after each convolution.
    """

    def __init__(
        self,
        patch_hidden_dim: int,
        token_dim: int,
        kernel_sizes: tuple[int, ...],
        refine_kernel_size: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.token_dim = token_dim
        refine_pad = refine_kernel_size // 2
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(1, patch_hidden_dim, kernel_size=ks, padding=ks // 2),
                    activation(),
                    nn.Conv1d(
                        patch_hidden_dim,
                        patch_hidden_dim,
                        kernel_size=refine_kernel_size,
                        padding=refine_pad,
                    ),
                    activation(),
                )
                for ks in kernel_sizes
            ]
        )
        self.merge = nn.Sequential(
            nn.Conv1d(
                patch_hidden_dim * len(kernel_sizes),
                patch_hidden_dim,
                kernel_size=1,
            ),
            activation(),
        )
        self.temporal_gate = nn.Linear(patch_hidden_dim, 1)
        self.proj = nn.Linear(patch_hidden_dim, token_dim)

    def forward(self, chunk: torch.Tensor) -> torch.Tensor:
        """``(batch, n_chans, patch_size)`` -> ``(batch, n_chans, token_dim)``."""
        batch_size, n_chans, n_samples = chunk.shape
        # Flatten batch and channels for per-channel 1D convs: (B * C, 1, L)
        x = chunk.reshape(batch_size * n_chans, 1, n_samples)
        # Multi-scale branches and pointwise fusion: (B * C, H, L)
        branch_outputs = [branch(x) for branch in self.branches]
        x = self.merge(torch.cat(branch_outputs, dim=1))
        # Attention-gated temporal pooling: (B * C, L, H) -> (B * C, H)
        x = x.transpose(1, 2)
        weights = self.temporal_gate(x).squeeze(-1).softmax(dim=-1).unsqueeze(-1)
        pooled = torch.sum(x * weights, dim=1)
        # Project to token_dim and restore (B, C, D_f)
        return self.proj(pooled).reshape(batch_size, n_chans, self.token_dim)


class _MetadataEncoder(nn.Module):
    """Encode 3D unit electrode coordinates and reference-type IDs.

    Maps ``positions`` of shape ``(n_chans, 3)`` and ``reference_ids`` of shape
    ``(n_chans,)`` to per-channel metadata tokens ``(n_chans, token_dim)`` by
    summing a two-layer coordinate projection with a learned reference
    embedding.

    Parameters
    ----------
    metadata_hidden_dim : int
        Hidden width of the 3D coordinate projection.
    token_dim : int
        Output token width.
    max_reference_types : int
        Number of entries in the reference-type embedding table.
    activation : type of nn.Module
        Activation class inside ``coord_proj``.
    """

    def __init__(
        self,
        metadata_hidden_dim: int,
        token_dim: int,
        max_reference_types: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.coord_proj = nn.Sequential(
            nn.Linear(3, metadata_hidden_dim),
            activation(),
            nn.Linear(metadata_hidden_dim, token_dim),
        )
        self.reference_embed = nn.Embedding(max_reference_types, token_dim)

    def forward(
        self, positions: torch.Tensor, reference_ids: torch.Tensor
    ) -> torch.Tensor:
        """``(n_chans, 3), (n_chans,)`` -> ``(n_chans, token_dim)``."""
        # Sum 3D coordinate projection and reference embedding: (C, D_f)
        return self.coord_proj(positions) + self.reference_embed(reference_ids)


class _Mamba1(nn.Module):
    """Pure-PyTorch Mamba-1 selective state-space layer [mamba]_.

    Maps ``u`` of shape ``(batch, n_steps, d_model)`` to
    ``(batch, n_steps, d_model)``:

    1. ``in_proj`` splits the input into signal path ``x`` and gate ``z``, each
       ``(batch, n_steps, d_inner)`` where ``d_inner = expand * d_model``;
    2. causal depthwise ``Conv1d`` of kernel ``d_conv`` and SiLU on ``x``;
    3. ``x_proj`` produces input-dependent step-size features ``dt_raw`` and
       state projections ``B`` and ``C``, and ``dt_proj`` expands ``dt_raw`` to
       ``d_inner``;
    4. :func:`_mamba1_scan` runs the diagonal selective SSM recurrence in at
       least float32, followed by ``SiLU(z)`` gating and ``out_proj``.

    Parameters
    ----------
    d_model : int
        Input and output feature width.
    d_state : int
        SSM hidden state size per inner channel.
    d_conv : int
        Kernel size of the causal depthwise convolution.
    expand : int
        Expansion ratio ``d_inner = expand * d_model``.
    dt_rank_divisor : int
        Divisor computing ``dt_rank = ceil(d_model / dt_rank_divisor)``.
    dt_min, dt_max : float
        Log-uniform bounds for initial step sizes.
    dt_init_floor : float
        Lower clamp for initial step sizes.
    dt_scale : float
        Scale factor for uniform initialization of ``dt_proj.weight``.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dt_rank_divisor: int,
        dt_min: float,
        dt_max: float,
        dt_init_floor: float,
        dt_scale: float,
    ) -> None:
        super().__init__()
        d_inner = expand * d_model
        dt_rank = math.ceil(d_model / dt_rank_divisor)
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.dt_init_floor = dt_init_floor
        self.dt_scale = dt_scale

        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            d_inner,
            d_inner,
            kernel_size=d_conv,
            groups=d_inner,
            padding=d_conv - 1,
            bias=True,
        )
        self.x_proj = nn.Linear(d_inner, dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        self.A_log = nn.Parameter(torch.empty(d_inner, d_state))
        self.D = nn.Parameter(torch.empty(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize ``dt_proj``, ``A_log`` (S4D-Real), and ``D`` as in Mamba-1."""
        with torch.no_grad():
            dt_init_std = self.dt_rank**-0.5 * self.dt_scale
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
            log_dt = torch.empty_like(self.dt_proj.bias)
            log_dt.uniform_(math.log(self.dt_min), math.log(self.dt_max))
            dt = log_dt.exp().clamp(min=self.dt_init_floor)
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            a_vals = torch.arange(
                1,
                self.d_state + 1,
                device=self.A_log.device,
                dtype=self.A_log.dtype,
            )
            self.A_log.copy_(a_vals.log().unsqueeze(0).expand_as(self.A_log))
            self.D.fill_(1.0)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """``(batch, n_steps, d_model)`` -> ``(batch, n_steps, d_model)``."""
        n_steps = u.shape[1]
        # Split input projection into signal path x and gate z: 2 x (batch, n_steps, d_inner)
        x, z = self.in_proj(u).chunk(2, dim=-1)
        # Causal depthwise convolution and SiLU: (batch, n_steps, d_inner)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :n_steps].transpose(1, 2))
        # Input-dependent step size raw features and state projections B, C
        dt_raw, b, c = self.x_proj(x).split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        # Expand step size to d_inner: (batch, n_steps, d_inner)
        dt = self.dt_proj(dt_raw)
        # Run selective scan in at least float32 for recurrence stability
        scan_dtype = torch.promote_types(u.dtype, torch.float32)
        y = _mamba1_scan(
            x.to(scan_dtype),
            F.softplus(dt.to(scan_dtype)),
            -self.A_log.to(scan_dtype).exp(),
            b.to(scan_dtype),
            c.to(scan_dtype),
            self.D.to(scan_dtype),
        )
        # Gate with SiLU(z), restore input dtype, and project back: (batch, n_steps, d_model)
        y = (y * F.silu(z.to(scan_dtype))).to(u.dtype)
        return self.out_proj(y)


class _MambaStack(nn.Module):
    """Residual stack of pre-LayerNorm Mamba-1 layers with optional channel attention.

    Maps ``(batch * n_chans, n_steps, model_dim)`` to the same shape:

    1. for each layer ``i``: pre-LayerNorm + ``_Mamba1`` residual update along
       ``n_steps``;
    2. when ``channel_attn_every > 0`` and ``(i + 1) % channel_attn_every == 0``:
       reshape to ``(batch * n_steps, n_chans, model_dim)``, apply pre-LayerNorm
       and PyTorch ``nn.MultiheadAttention`` across channels, and add the
       residual;
    3. apply ``final_norm``.

    Parameters
    ----------
    model_dim : int
        Feature dimension of each token.
    d_state, n_layers, expand, conv_kernel_size : int
        Mamba-1 layer hyperparameters.
    channel_attn_every : int
        Period for inserting cross-channel self-attention (``0`` disables it).
    n_heads : int
        Number of heads for cross-channel ``nn.MultiheadAttention``.
    dt_rank_divisor, dt_min, dt_max, dt_init_floor, dt_scale : int or float
        Mamba-1 step-size initialization parameters.
    """

    def __init__(
        self,
        model_dim: int,
        d_state: int,
        n_layers: int,
        expand: int,
        conv_kernel_size: int,
        channel_attn_every: int,
        n_heads: int,
        dt_rank_divisor: int,
        dt_min: float,
        dt_max: float,
        dt_init_floor: float,
        dt_scale: float,
    ) -> None:
        super().__init__()
        self.model_dim = model_dim
        self.channel_attn_every = channel_attn_every

        self.norms = nn.ModuleList([nn.LayerNorm(model_dim) for _ in range(n_layers)])
        self.blocks = nn.ModuleList(
            [
                _Mamba1(
                    d_model=model_dim,
                    d_state=d_state,
                    d_conv=conv_kernel_size,
                    expand=expand,
                    dt_rank_divisor=dt_rank_divisor,
                    dt_min=dt_min,
                    dt_max=dt_max,
                    dt_init_floor=dt_init_floor,
                    dt_scale=dt_scale,
                )
                for _ in range(n_layers)
            ]
        )
        n_channel_attns = (
            n_layers // channel_attn_every if channel_attn_every > 0 else 0
        )
        self.channel_norms = nn.ModuleList(
            [nn.LayerNorm(model_dim) for _ in range(n_channel_attns)]
        )
        self.channel_attns = nn.ModuleList(
            [
                nn.MultiheadAttention(model_dim, n_heads, batch_first=True)
                for _ in range(n_channel_attns)
            ]
        )
        self.final_norm = nn.LayerNorm(model_dim)

    def forward(self, x: torch.Tensor, n_chans: int) -> torch.Tensor:
        """``(batch * n_chans, n_steps, model_dim)`` -> same shape."""
        hidden = x
        n_steps = hidden.shape[1]
        batch_size = hidden.shape[0] // n_chans
        for idx, (norm, block) in enumerate(zip(self.norms, self.blocks)):
            # Pre-norm causal Mamba-1 residual update: (B * C, S, D)
            hidden = hidden + block(norm(hidden))
            if self.channel_attn_every > 0 and (idx + 1) % self.channel_attn_every == 0:
                target = (idx + 1) // self.channel_attn_every - 1
                # Reshape to per-step channel sequences: (B * S, C, D)
                ch_in = (
                    hidden.view(batch_size, n_chans, n_steps, self.model_dim)
                    .permute(0, 2, 1, 3)
                    .reshape(batch_size * n_steps, n_chans, self.model_dim)
                )
                # Loop over ModuleLists for TorchScript compatibility
                for attn_idx, (ch_norm, ch_attn) in enumerate(
                    zip(self.channel_norms, self.channel_attns)
                ):
                    if attn_idx == target:
                        ch_normed = ch_norm(ch_in)
                        ch_out, _ = ch_attn(
                            ch_normed, ch_normed, ch_normed, need_weights=False
                        )
                        # Restore (B * C, S, D) and add cross-channel residual
                        ch_out = (
                            ch_out.view(batch_size, n_steps, n_chans, self.model_dim)
                            .permute(0, 2, 1, 3)
                            .reshape(batch_size * n_chans, n_steps, self.model_dim)
                        )
                        hidden = hidden + ch_out
        # Final layer normalization: (B * C, S, D)
        return self.final_norm(hidden)


class _MemoryWriter(nn.Module):
    """Attention-weighted pooling of recent fast states into one slow memory token.

    Maps ``recent_fast_states`` of shape ``(batch, window, fast_dim)`` to a
    consolidated memory token ``(batch, slow_dim)`` via learned scalar softmax
    attention followed by ``LayerNorm(fast_dim) -> Linear(fast_dim, slow_dim)``.

    Parameters
    ----------
    fast_dim : int
        Feature width of incoming fast states.
    slow_dim : int
        Feature width of output memory tokens.
    """

    def __init__(self, fast_dim: int, slow_dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(fast_dim, 1)
        self.proj = nn.Sequential(
            nn.LayerNorm(fast_dim),
            nn.Linear(fast_dim, slow_dim),
        )

    def forward(self, recent_fast_states: torch.Tensor) -> torch.Tensor:
        """``(batch, window, fast_dim)`` -> ``(batch, slow_dim)``."""
        # Attention weights across the recent window: (batch, window, 1)
        weights = (
            self.score(recent_fast_states).squeeze(-1).softmax(dim=-1).unsqueeze(-1)
        )
        # Weighted sum and projection to slow_dim: (batch, slow_dim)
        summary = torch.sum(recent_fast_states * weights, dim=1)
        return self.proj(summary)


class _MemoryContext(nn.Module):
    """Gated causal sliding-window retrieval from the explicit memory bank.

    Maps ``fast_states`` ``(batch, n_steps, fast_dim)`` and ``memory_tokens``
    ``(batch, k_total, slow_dim)`` with ``slot_index`` ``(n_steps,)`` and
    sliding-window ``capacity`` to retrieved context ``(batch, n_steps, slow_dim)``:

    1. project fast queries to ``slow_dim`` and memory tokens to keys/values;
    2. mask scores to the causal bank ``(slot - capacity, slot]`` and zero out
       steps with ``slot_index < 0``;
    3. compute weighted sum ``context`` and modulate with
       ``sigmoid(Linear(fast_dim + slow_dim, slow_dim)([fast_states, context]))``.

    Parameters
    ----------
    fast_dim : int
        Feature width of fast query states.
    slow_dim : int
        Feature width of memory tokens and retrieved context.
    """

    def __init__(self, fast_dim: int, slow_dim: int) -> None:
        super().__init__()
        self.query = nn.Linear(fast_dim, slow_dim)
        self.key = nn.Linear(slow_dim, slow_dim)
        self.value = nn.Linear(slow_dim, slow_dim)
        self.gate = nn.Sequential(
            nn.Linear(fast_dim + slow_dim, slow_dim),
            nn.Sigmoid(),
        )
        self.scale = slow_dim**-0.5

    def forward(
        self,
        fast_states: torch.Tensor,
        memory_tokens: torch.Tensor,
        slot_index: torch.Tensor,
        capacity: int,
    ) -> torch.Tensor:
        """``(B*C, S, D_f), (B*C, K, D_s), (S,), int`` -> ``(B*C, S, D_s)``."""
        n_steps = fast_states.shape[1]
        k_total = memory_tokens.shape[1]
        # Query from fast stream; keys and values from explicit memory tokens
        q = self.query(fast_states)  # (B * C, S, D_s)
        k = self.key(memory_tokens)  # (B * C, K, D_s)
        v = self.value(memory_tokens)  # (B * C, K, D_s)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.scale  # (B * C, S, K)

        # Causal fixed-capacity bank mask: (slot - capacity) < k <= slot
        slot = slot_index.view(1, n_steps, 1)  # (1, S, 1)
        arange = torch.arange(k_total, device=fast_states.device).view(1, 1, k_total)
        valid = (arange <= slot) & (arange > slot - capacity)  # (1, S, K)
        has_memory = (slot_index >= 0).view(1, n_steps, 1)  # (1, S, 1)

        # Mask out-of-window slots; replace pre-write steps with zeros before softmax
        scores = scores.masked_fill(~valid, float("-inf"))
        scores = torch.where(has_memory, scores, torch.zeros_like(scores))
        weights = torch.softmax(scores, dim=-1)  # (B * C, S, K)
        context = torch.matmul(weights, v) * has_memory.to(
            dtype=v.dtype
        )  # (B * C, S, D_s)

        # Learned sigmoid gate conditioned on current fast state and retrieved context
        gate = self.gate(torch.cat([fast_states, context], dim=-1))  # (B * C, S, D_s)
        return gate * context


def _mamba1_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
) -> torch.Tensor:
    """Selective state-space recurrence of Mamba-1 over ``n_steps``.

    For each step ``t`` with state ``h`` of shape ``(batch, d_inner, d_state)``::

        h_t = exp(dt_t * a) * h_{t-1} + dt_t * b_t * x_t
        y_t = sum_n (h_t * c_t) + d * x_t
    """
    batch_size, n_steps, d_inner = x.shape
    d_state = a.shape[1]
    if n_steps == 0:
        return x.new_empty(batch_size, 0, d_inner)
    # Recurrent SSM hidden state: (batch, d_inner, d_state)
    state = x.new_zeros(batch_size, d_inner, d_state)
    outputs: list[torch.Tensor] = []
    for t in range(n_steps):
        dt_t = dt[:, t].unsqueeze(-1)  # (batch, d_inner, 1)
        d_a = torch.exp(dt_t * a.unsqueeze(0))  # (batch, d_inner, d_state)
        d_b_x = (
            dt_t * b[:, t].unsqueeze(1) * x[:, t].unsqueeze(-1)
        )  # (batch, d_inner, d_state)
        state = d_a * state + d_b_x  # (batch, d_inner, d_state)
        y_t = (state * c[:, t].unsqueeze(1)).sum(dim=-1)  # (batch, d_inner)
        outputs.append(y_t)
    # Stack outputs across time and add skip connection: (batch, n_steps, d_inner)
    return torch.stack(outputs, dim=1) + x * d.unsqueeze(0).unsqueeze(0)


# Standard 10-20 legacy-to-modern electrode aliases from eeg_fm/electrodes.py
_OLD_TO_NEW = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}

# Reference-tag vocabulary from eeg_fm/electrodes.py (YifaNNW/NeurDuo-EEG)
_REFERENCE_TAG_IDS = {
    "": 0,
    "REF": 0,
    "LE": 1,
    "LER": 1,
    "A1": 10,
    "A2": 11,
    "M1": 12,
    "M2": 13,
    "AVG": 14,
    "AV": 14,
    "AR": 14,
    "CZ": 15,
}
_REF_SUFFIXES = frozenset(_REFERENCE_TAG_IDS) - {""}


@functools.lru_cache(maxsize=1)
def _standard_1005_unit_coords() -> dict[str, tuple[float, float, float]]:
    """Unit-normalized 3D coordinates of MNE's ``standard_1005`` montage.

    Matches ``eeg_fm/electrodes.py::build_coord_dict`` in YifaNNW/NeurDuo-EEG.
    """
    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    pos = montage.get_positions()["ch_pos"]
    coords: dict[str, tuple[float, float, float]] = {}
    for name, xyz in pos.items():
        if xyz is None or np.any(np.isnan(xyz)):
            continue
        vec = np.asarray(xyz, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        unit = vec / norm if norm > 0 else vec
        coords[name.upper()] = (float(unit[0]), float(unit[1]), float(unit[2]))
    for old, new in _OLD_TO_NEW.items():
        if old not in coords and new in coords:
            coords[old] = coords[new]
        if new not in coords and old in coords:
            coords[new] = coords[old]
    return coords


def _parse_channel_name(raw_name: str) -> tuple[str, int]:
    """Strip EEG prefix and reference suffix; return ``(canonical_site, ref_id)``."""
    text = raw_name.strip().upper()
    text = text.replace("EEG ", "").replace("EEG", "").strip()
    ref_tag = ""
    if "-" in text:
        head, tail = text.split("-", 1)
        head = head.strip()
        tail = tail.strip()
        if tail in _REF_SUFFIXES:
            ref_tag = tail
        text = head
    ref_id = _REFERENCE_TAG_IDS.get(ref_tag, 0)
    return text, ref_id


def _resolve_channel_metadata(
    chs_info: list[dict], max_reference_types: int
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve unit 3D coordinates ``(C, 3)`` and reference IDs ``(C,)`` from ``chs_info``.

    Uses MNE ``standard_1005`` unit-normalized coordinates whenever a channel
    name matches (matching ``eeg_fm/electrodes.py``), and falls back to
    unit-normalized ``loc[:3]`` for custom channel names with finite non-zero
    coordinates.
    """
    if not chs_info:
        raise ValueError("chs_info must contain at least one channel.")
    coords_bank = _standard_1005_unit_coords()
    positions = np.empty((len(chs_info), 3), dtype=np.float64)
    ref_ids = np.empty(len(chs_info), dtype=np.int64)
    missing: list[str] = []

    for idx, ch in enumerate(chs_info):
        name = str(ch.get("ch_name", ""))
        site, ref_id = _parse_channel_name(name)
        if ref_id >= max_reference_types:
            raise ValueError(
                f"Channel {name!r} resolved to reference_id={ref_id}, which "
                f"exceeds max_reference_types={max_reference_types}."
            )
        ref_ids[idx] = ref_id

        if site in coords_bank:
            positions[idx] = coords_bank[site]
            continue

        loc = ch.get("loc")
        if loc is not None:
            xyz = np.asarray(loc, dtype=np.float64)[:3]
            if xyz.shape == (3,) and np.isfinite(xyz).all():
                norm = float(np.linalg.norm(xyz))
                if norm > 0.0:
                    positions[idx] = xyz / norm
                    continue
        missing.append(name)

    if missing:
        raise ValueError(
            "NeurDuoEEG requires standard 10-05 electrode names or finite "
            f"non-zero 3D loc[:3] positions in chs_info; unresolved channels: {missing}."
        )
    return positions, ref_ids
