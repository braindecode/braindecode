# Authors: Abhilash Durgam, Nyle Siddiqui, Jeffrey A. Chan-Santiago,
#          Qiushi Fu, Elakkat D. Gireesh, Mubarak Shah
#
# License: MIT
# Implemented from Durgam et al. (2026), "CaMBRAIN: Real-time, Continuous EEG
# Inference with Causal State Space Models" (arXiv:2605.28792, MIT) and the
# Mamba-3 SISO equations of Lahoti et al. (2026) (ICLR 2026).

from __future__ import annotations

import math
from typing import Annotated

import torch
import torch.nn.functional as F
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import check_ch_mask, scaled_dot_product_attention
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    check_divisible,
    chs_info_positions,
)
from braindecode.modules import GatedLinearUnit


class CaMBRAIN(EEGModuleMixin, nn.Module, license="mit"):
    r"""CaMBRAIN from Durgam et al (2026) [cambrain]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent` :bdg-dark-line:`Channel` :bdg-danger:`Foundation Model`

    .. figure:: ../_static/model/cambrain_arch.png
       :align: center
       :alt: CaMBRAIN architecture
       :width: 1000px

       CaMBRAIN causal streaming EEG encoder: per-channel temporal patching with
       3D Fourier electrode positional encoding, cross-attention channel
       unification, cyclic temporal positional embedding, causal Mamba-3 and
       SwiGLU blocks, and a final-state linear head.

    .. versionadded:: 2.2

    CaMBRAIN is a causal state space foundation model for continuous, real-time
    EEG inference [cambrain]_. Unlike sliding-window or bidirectional
    transformer EEG models, CaMBRAIN processes multichannel EEG strictly
    forward in time in non-overlapping patches (62.5 ms at 256 Hz), updating a
    fixed-size hidden state across arbitrarily long recordings. This class
    implements the downstream encoder and linear classification head in pure
    PyTorch without external ``mamba_ssm`` kernels; the Stage 1/2 pretraining
    predictors (ARM, JEPA) and EMA teacher are not part of this class.

    .. rubric:: Architecture Overview

    Given multichannel EEG :math:`X \in \mathbb{R}^{B \times C \times T}` and
    3D electrode coordinates :math:`P_{\mathrm{ch}} \in \mathbb{R}^{C \times 3}`
    with :math:`G_T = \lfloor (T - P) / S \rfloor + 1` patches
    (:math:`P` = ``patch_size``, :math:`S` = ``patch_stride``),
    :math:`Q` = ``n_queries``, :math:`d_q = D / Q` and :math:`D` =
    ``embed_dim``::

        x (B, C, T)
        1. patch_embed + embed_norm         -> (B, G_T, C, d_q)
        2. 3D Fourier pos_mlp + sum         -> (B, G_T, C, d_q)
        3. cross-attention with Q queries   -> (B, G_T, Q, d_q)
        4. adapter FFN + flatten + out_norm -> (B, G_T, D)
        5. + cyclic pos_embed (tau mod M)   -> (B, G_T, D)
        6. n_layers x [pre-LN Mamba-3 SISO
                       + pre-LN SwiGLU]     -> (B, G_T, D)
        7. final_norm                       -> (B, G_T, D)   features
        8. last token h[:, -1, :]           -> (B, D)        embedding
        9. final_layer                      -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``CaMBRAIN.adapter`` **Topology-agnostic cross-attention channel adapter**

      *Operations.* A strided 1D convolution (``kernel_size=patch_size``,
      ``stride=patch_stride``) embeds each channel's temporal patches into
      :math:`d_q = D / Q` features followed by :class:`~torch.nn.LayerNorm`.
      Each electrode's 3D coordinates are encoded across ``n_freq_bands``
      octave Fourier frequencies :math:`\omega_k = \pi \cdot 2^k`
      (:math:`\sin` and :math:`\cos` per axis and band), projected by a
      two-stage MLP with ``LayerNorm``, and added to the patch embeddings.
      :math:`Q` learnable queries cross-attend over the :math:`C` channels with
      ``n_heads`` heads, pass through a residual two-layer FFN, flatten to
      :math:`D = Q d_q`, and pass through ``out_norm``.

      *Role.* Compresses arbitrary channel counts and montages into a single
      fixed-width token :math:`x_t \in \mathbb{R}^{D}` per temporal patch,
      inspired by LUNA [luna]_.

    - ``CaMBRAIN.pos_embed`` **Cyclic temporal positional embedding**

      *Operations.* A learnable table of shape ``(1, max_pos_patches, D)``
      indexed cyclically by :math:`\tau \bmod M` (default :math:`M = 80`,
      matching 5 s pretraining windows at 62.5 ms per patch) and added to the
      token sequence.

      *Role.* Provides local phase/position cues while supporting arbitrarily
      long continuous recordings without extrapolating beyond training length.

    - ``CaMBRAIN.mamba_norms`` and ``CaMBRAIN.mamba_blocks`` **Causal Mamba-3
      SISO encoder**

      *Operations.* Each layer applies pre-``LayerNorm`` followed by a causal
      Mamba-3 single-input single-output (SISO) state space block [mamba3]_
      with residual connection. The block projects :math:`u_t` into gate
      :math:`z_t`, value :math:`v_t`, state projections :math:`B_t, C_t`
      (RMS-normalized with learned per-head biases), data-dependent step size
      :math:`\Delta_t = \mathrm{softplus}(\delta_t + b_\Delta)`, data-dependent
      decay :math:`A_t = -\max(f_{\mathrm{ht}}(a_t), a_{\mathrm{floor}})`,
      trapezoidal weight :math:`\lambda_t = \sigma(\gamma_t)`, and rotary
      angular increments :math:`\theta_t = \pi \tanh(\omega_t)`. Complex-valued
      state transitions are realized via cumulative data-dependent rotations
      :math:`\Theta_t = (\Theta_{t-1} + \Delta_t \theta_t) \bmod 2\pi` applied
      to pairwise slices of :math:`B_t` and :math:`C_t`, and the state evolves
      under the exponential-trapezoidal recurrence

      .. math::

          h_t = e^{\Delta_t A_t} h_{t-1}
              + (1 - \lambda_t)\Delta_t e^{\Delta_t A_t} (v_{t-1} \otimes k_{t-1})
              + \lambda_t \Delta_t (v_t \otimes k_t),
          \qquad
          y_t = (h_t q_t + D_{\mathrm{skip}} v_t) \odot \mathrm{SiLU}(z_t),

      evaluated in vectorized causal duality form for exact parity with
      step-by-step recurrence.

      *Role.* Captures multi-band oscillatory phase and long-range temporal
      history under strict causality.

    - ``CaMBRAIN.swiglu_norms`` and ``CaMBRAIN.swiglu_blocks`` **Pre-norm
      SwiGLU feed-forward blocks**

      *Operations.* Pre-``LayerNorm`` followed by a bias-free gated linear unit
      :math:`W_2(\mathrm{SiLU}(W_1 x) \odot W_3 x)` (implemented via
      :class:`~braindecode.modules.GatedLinearUnit`) and residual connection.

      *Role.* Nonlinear channel-mixing capacity between causal SSM layers.

    - ``CaMBRAIN.final_norm`` and ``CaMBRAIN.final_layer`` **Final-state head**

      *Operations.* Final :class:`~torch.nn.LayerNorm` over all patch states;
      classification reads the last causal state :math:`h_{G_T} \in \mathbb{R}^D`
      through a single :class:`~torch.nn.Linear` layer.

      *Role.* Produces task logits directly from the streaming summary state
      without pooling over past tokens.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Strictly causal non-overlapping temporal patching (16
      samples = 62.5 ms at 256 Hz), cyclic positional embeddings, and forward-
      only Mamba-3 state space dynamics with exponential-trapezoidal
      discretization.
    - **Spatial:** Channels are unified per patch via 3D Fourier electrode
      coordinate embeddings and cross-attention with ``n_queries`` learned
      queries, supporting variable montages and ``ch_mask`` padding.
    - **Spectral:** No explicit FFT/STFT front-end; oscillatory phase and
      frequency structure are modeled by data-dependent complex rotary state
      transitions in the Mamba-3 blocks.

    .. rubric:: Additional Mechanisms

    - **Strict causality.** Every stage (patch convolution, per-patch channel
      cross-attention, cyclic positional embedding, Mamba-3 scan, SwiGLU, and
      LayerNorm) operates causally: modifying samples after patch :math:`t_0`
      cannot alter latent states at patches :math:`t \le t_0`.
    - **Input preprocessing and coordinates.** The model does not normalize
      inputs internally. The paper resamples EEG to 256 Hz, applies a 4th-order
      zero-phase Butterworth bandpass (0.1–75 Hz) and 60 Hz notch filter, and
      applies causal sliding Robust Quartile Normalization (RQN) over a 5 s
      window (1280 samples). Electrode coordinates in the authors' released
      weights lie on the unit sphere (approximately ``[-1, 1]``). When
      ``chs_info`` provides no valid 3D locations, evenly spaced fallback
      coordinates along ``[-1, 1]`` are used.
    - **Equivalence notes with the reference.** Inspection of the authors'
      released Stage 2 checkpoint (``ema_jepa_swiglu_full``, 36.74M encoder
      parameters) establishes three details that clarify the paper appendix:
      (1) block norms (``mamba_norms``, ``swiglu_norms``, ``final_norm``) carry
      both scale and bias parameters (``LayerNorm``), whereas Mamba-3 internal
      ``B_norm`` and ``C_norm`` are bias-free ``RMSNorm``; (2) ``ssm_expand=2``
      yields ``d_inner=1408`` and ``22`` SISO heads of ``head_dim=64`` (the
      appendix prose notes 11 for ``d_model/head_dim``); and (3) each SwiGLU
      block fuses ``w3`` and ``w1`` into one bias-free projection feeding
      :class:`~braindecode.modules.GatedLinearUnit`, mathematically identical
      to separate ``w1``/``w3`` projections.
    - **Pure PyTorch scan.** The causal Mamba-3 SISO scan uses a vectorized
      causal duality formulation in pure PyTorch with no external kernel
      dependencies, matching the step-by-step recurrence to machine precision.

    Parameters
    ----------
    embed_dim : int, default=704
        Model hidden dimension (``d_model`` in [cambrain]_). Must be divisible
        by ``n_queries``, and ``embed_dim * ssm_expand`` must be divisible by
        ``head_dim``.
    n_layers : int, default=4
        Number of stacked Mamba-3 + SwiGLU encoder layers.
    patch_size : int, default=16
        Number of temporal samples per patch (62.5 ms at 256 Hz).
    patch_stride : int, default=16
        Stride between consecutive patches in samples.
    n_queries : int, default=4
        Number of learnable channel-unification queries :math:`Q` in the
        cross-attention adapter. Must divide ``embed_dim``.
    n_heads : int, default=4
        Number of attention heads :math:`H` in the channel adapter. Must divide
        ``embed_dim // n_queries``.
    n_freq_bands : int, default=6
        Number of octave Fourier frequency bands (:math:`\pi \cdot 2^k`) for
        encoding 3D electrode coordinates.
    adapter_mlp_ratio : float, default=4.0
        Hidden expansion ratio of the channel adapter feed-forward network.
    max_pos_patches : int, default=80
        Period :math:`M` of the learned cyclic temporal positional embedding
        (80 patches = 5 s at 256 Hz).
    d_state : int, default=64
        Hidden state dimension per Mamba-3 head. Must be an even integer >= 2
        so that ``rope_fraction`` yields at least one rotary pair.
    head_dim : int, default=64
        Channel dimension per Mamba-3 head (``headdim`` in Mamba-3). Must
        divide ``embed_dim * ssm_expand``.
    ssm_expand : int, default=2
        Inner channel expansion factor of each Mamba-3 block
        (``d_inner = embed_dim * ssm_expand``).
    n_ssm_groups : int, default=1
        Number of shared :math:`B, C` projection groups (``ngroups`` in
        Mamba-3). Must divide ``(embed_dim * ssm_expand) // head_dim``.
    rope_fraction : {0.5, 1.0}, default=0.5
        Fraction of ``d_state`` rotated by data-dependent complex angles in
        each Mamba-3 block.
    mlp_ratio : float, default=4.0
        Hidden expansion ratio of each SwiGLU block.
    drop_prob : float, default=0.0
        Dropout probability in the channel adapter and SwiGLU blocks.
    activation : type of torch.nn.Module, default=torch.nn.GELU
        Activation class used in the channel adapter coordinate MLP and FFN.
    ffn_activation : type of torch.nn.Module, default=torch.nn.SiLU
        Gate activation class used in the SwiGLU blocks.
    dt_min : float, default=1e-3
        Lower bound of the log-uniform initial SSM step size range.
    dt_max : float, default=1e-1
        Upper bound of the log-uniform initial SSM step size range.
    dt_init_floor : float, default=1e-4
        Minimum clamp applied to initial SSM step sizes.
    a_floor : float, default=1e-4
        Positive lower bound on the decay magnitude ``-A`` in Mamba-3.
    norm_eps : float, default=1e-5
        Epsilon used in all ``LayerNorm`` and ``RMSNorm`` layers.
    init_std : float, default=0.02
        Standard deviation for initializing learned queries and cyclic
        positional embeddings.
    channel_strategy : str, default="native"
        How another montage reaches the encoder; see
        :class:`~braindecode.models.base.EEGModuleMixin`.
    channel_strategy_kwargs : dict or None, default=None
        Keyword arguments forwarded to ``channel_strategy``.

    References
    ----------
    .. [cambrain] Durgam, A., Siddiqui, N., Chan-Santiago, J. A., Fu, Q.,
       Gireesh, E. D., & Shah, M. (2026). CaMBRAIN: Real-time, Continuous EEG
       Inference with Causal State Space Models. arXiv:2605.28792.
    .. [mamba3] Lahoti, A., Li, K., Chen, B., Wang, C., Bick, A., Kolter,
       J. Z., Dao, T., & Gu, A. (2026). Mamba-3: Improved Sequence Modeling
       using State Space Principles. ICLR 2026.
    .. [luna] Döner, B., Ingolfsson, T. M., Benini, L., & Li, Y. (2025).
       LUNA: Efficient and Topology-Agnostic Foundation Model for EEG Signal
       Analysis. NeurIPS 2025.
    """

    _time_axis = "free"
    _channel_axis = "free"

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
        # Model-specific parameters
        embed_dim: PositiveInt = 704,
        n_layers: PositiveInt = 4,
        patch_size: PositiveInt = 16,
        patch_stride: PositiveInt = 16,
        n_queries: PositiveInt = 4,
        n_heads: PositiveInt = 4,
        n_freq_bands: PositiveInt = 6,
        adapter_mlp_ratio: PositiveFloat = 4.0,
        max_pos_patches: PositiveInt = 80,
        d_state: Annotated[int, Field(ge=2, multiple_of=2)] = 64,
        head_dim: PositiveInt = 64,
        ssm_expand: PositiveInt = 2,
        n_ssm_groups: PositiveInt = 1,
        rope_fraction: Annotated[float, Field(gt=0.0, le=1.0)] = 0.5,
        mlp_ratio: PositiveFloat = 4.0,
        drop_prob: Probability = 0.0,
        activation: type[nn.Module] = nn.GELU,
        ffn_activation: type[nn.Module] = nn.SiLU,
        dt_min: PositiveFloat = 1e-3,
        dt_max: PositiveFloat = 1e-1,
        dt_init_floor: NonNegativeFloat = 1e-4,
        a_floor: PositiveFloat = 1e-4,
        norm_eps: PositiveFloat = 1e-5,
        init_std: PositiveFloat = 0.02,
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

        # Validate inter-parameter divisibility and bounds at construction.
        check_divisible(embed_dim=embed_dim, n_queries=n_queries)
        query_dim = embed_dim // n_queries
        check_divisible(query_dim=query_dim, n_heads=n_heads)

        d_inner = embed_dim * ssm_expand
        check_divisible(d_inner=d_inner, head_dim=head_dim)
        n_ssm_heads = d_inner // head_dim
        check_divisible(n_ssm_heads=n_ssm_heads, n_ssm_groups=n_ssm_groups)

        if rope_fraction not in (0.5, 1.0):
            raise ValueError(f"rope_fraction must be 0.5 or 1.0, got {rope_fraction}.")
        split_size = int(d_state * rope_fraction)
        if split_size % 2 != 0:
            split_size -= 1
        num_rope_angles = split_size // 2
        if num_rope_angles < 1:
            raise ValueError(
                f"d_state={d_state} with rope_fraction={rope_fraction} yields "
                "fewer than 1 rotary pair; increase d_state."
            )
        if dt_max < dt_min:
            raise ValueError(
                f"dt_max ({dt_max}) must be greater than or equal to dt_min ({dt_min})."
            )
        adapter_ffn_dim = int(query_dim * adapter_mlp_ratio)
        if adapter_ffn_dim < 1:
            raise ValueError(
                f"adapter_ffn_dim=int(query_dim * adapter_mlp_ratio) must be >= 1, "
                f"got {adapter_ffn_dim}."
            )
        ffn_hidden_dim = int(embed_dim * mlp_ratio)
        if ffn_hidden_dim < 1:
            raise ValueError(
                f"ffn_hidden_dim=int(embed_dim * mlp_ratio) must be >= 1, "
                f"got {ffn_hidden_dim}."
            )

        self.embed_dim = embed_dim
        self.n_layers = n_layers
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.max_pos_patches = max_pos_patches
        self.init_std = init_std
        self._min_n_times = patch_size

        if self._chs_info is not None and len(self._chs_info) == 0:
            raise ValueError("chs_info must contain at least one channel.")

        # Extract 3D electrode coordinates from chs_info on CPU (safe under meta
        # device construction) and store as an immutable Python tuple so
        # meta -> to_empty("cpu") -> load_state_dict(strict=True) never leaves
        # uninitialized non-persistent buffer memory.
        with torch.device("cpu"):
            measured_pos = chs_info_positions(self._chs_info, "CaMBRAIN")
        self._measured_positions: tuple[tuple[float, float, float], ...] | None = (
            tuple(
                (float(row[0]), float(row[1]), float(row[2]))
                for row in measured_pos.tolist()
            )
            if measured_pos is not None
            else None
        )

        # Stage 1: Topology-agnostic cross-attention channel adapter.
        self.adapter = _ChannelAdapter(
            patch_size=patch_size,
            patch_stride=patch_stride,
            n_queries=n_queries,
            query_dim=query_dim,
            n_heads=n_heads,
            n_freq_bands=n_freq_bands,
            ffn_hidden_dim=adapter_ffn_dim,
            drop_prob=drop_prob,
            activation=activation,
            norm_eps=norm_eps,
            init_std=init_std,
        )

        # Stage 2: Learned cyclic temporal positional embedding (tau mod M).
        self.pos_embed = nn.Parameter(torch.empty(1, max_pos_patches, embed_dim))

        # Stage 3: Pre-norm causal Mamba-3 SISO + pre-norm SwiGLU encoder stack.
        self.mamba_norms = nn.ModuleList(
            [nn.LayerNorm(embed_dim, eps=norm_eps) for _ in range(n_layers)]
        )
        self.mamba_blocks = nn.ModuleList(
            [
                _Mamba3SSM(
                    embed_dim=embed_dim,
                    d_state=d_state,
                    head_dim=head_dim,
                    ssm_expand=ssm_expand,
                    n_ssm_groups=n_ssm_groups,
                    num_rope_angles=num_rope_angles,
                    dt_min=dt_min,
                    dt_max=dt_max,
                    dt_init_floor=dt_init_floor,
                    a_floor=a_floor,
                    norm_eps=norm_eps,
                )
                for _ in range(n_layers)
            ]
        )
        self.swiglu_norms = nn.ModuleList(
            [nn.LayerNorm(embed_dim, eps=norm_eps) for _ in range(n_layers)]
        )
        self.swiglu_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim, 2 * ffn_hidden_dim, bias=False),
                    GatedLinearUnit(ffn_activation),
                    nn.Dropout(drop_prob),
                    nn.Linear(ffn_hidden_dim, embed_dim, bias=False),
                    nn.Dropout(drop_prob),
                )
                for _ in range(n_layers)
            ]
        )

        # Stage 4: Final normalization and last-token linear classification head.
        self.final_norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)

        self._init_parameters()

    def _init_parameters(self) -> None:
        """Initialize the learned cyclic positional embedding."""
        nn.init.normal_(self.pos_embed, std=self.init_std)

    def _resolve_positions(
        self,
        batch: int,
        n_chans: int,
        channel_positions: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return 3D electrode coordinates of shape ``(n_chans, 3)`` or ``(B, n_chans, 3)``."""
        if channel_positions is not None:
            if (
                channel_positions.ndim not in (2, 3)
                or channel_positions.shape[-2] != n_chans
                or channel_positions.shape[-1] != 3
                or (
                    channel_positions.ndim == 3
                    and channel_positions.shape[0] not in (1, batch)
                )
            ):
                raise ValueError(
                    f"channel_positions must have shape ({n_chans}, 3), "
                    f"(1, {n_chans}, 3), or ({batch}, {n_chans}, 3), got "
                    f"{tuple(channel_positions.shape)}."
                )
            return channel_positions.to(device=device, dtype=dtype)
        if self._measured_positions is not None and n_chans <= len(
            self._measured_positions
        ):
            return torch.tensor(
                self._measured_positions[:n_chans], device=device, dtype=dtype
            )
        if self._n_chans is not None and n_chans <= self._n_chans:
            return _default_channel_positions(self._n_chans, device, dtype)[:n_chans]
        return _default_channel_positions(n_chans, device, dtype)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        ch_mask: torch.Tensor | None = None,
        channel_positions: torch.Tensor | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Run the causal CaMBRAIN encoder and optional linear head.

        Parameters
        ----------
        x : torch.Tensor
            EEG input of shape ``(batch, n_chans, n_times)`` with
            ``n_times >= patch_size``.
        return_features : bool, default=False
            If ``True``, return ``{"features": (batch, n_patches, embed_dim),
            "embedding": (batch, embed_dim), "cls_token": None}`` instead of
            logits.
        ch_mask : torch.Tensor or None, default=None
            Optional boolean mask of shape ``(batch, n_chans)`` where ``True``
            marks real channels and ``False`` marks padded channels.
        channel_positions : torch.Tensor or None, default=None
            Optional 3D electrode coordinates of shape ``(n_chans, 3)`` or
            ``(batch, n_chans, 3)``, overriding coordinates from ``chs_info``.

        Returns
        -------
        torch.Tensor or dict
            Logits of shape ``(batch, n_outputs)``, or a feature dictionary
            when ``return_features=True``.
        """
        if x.shape[-1] < self.patch_size:
            raise ValueError(
                f"CaMBRAIN needs at least patch_size={self.patch_size} time "
                f"samples, got {x.shape[-1]}."
            )
        mask = check_ch_mask(ch_mask, x)
        # Resolve 3D electrode coordinates: (C, 3) or (B, C, 3)
        positions = self._resolve_positions(
            x.shape[0], x.shape[1], channel_positions, x.device, x.dtype
        )

        # Stage 1: Temporal patching + 3D Fourier position + cross-attention unification
        # (batch, n_chans, n_times) -> (batch, n_patches, embed_dim)
        tokens = self.adapter(x, positions, mask)

        # Stage 2: Cyclic temporal positional embedding indexed by tau mod M
        # (batch, n_patches, embed_dim)
        n_patches = tokens.shape[1]
        pos_idx = torch.arange(n_patches, device=tokens.device) % self.max_pos_patches
        tokens = tokens + self.pos_embed[:, pos_idx, :]

        # Stage 3: Stacked pre-norm causal Mamba-3 SISO and pre-norm SwiGLU layers
        # (batch, n_patches, embed_dim) -> (batch, n_patches, embed_dim)
        for mamba_norm, mamba_block, swiglu_norm, swiglu_block in zip(
            self.mamba_norms,
            self.mamba_blocks,
            self.swiglu_norms,
            self.swiglu_blocks,
        ):
            tokens = tokens + mamba_block(mamba_norm(tokens))
            tokens = tokens + swiglu_block(swiglu_norm(tokens))

        # Stage 4: Final normalization and last causal state readout
        # (batch, n_patches, embed_dim)
        hidden = self.final_norm(tokens)
        # Last causal patch state: (batch, embed_dim)
        embedding = hidden[:, -1, :]

        if return_features:
            return {
                "features": hidden,
                "embedding": embedding,
                "cls_token": None,
            }

        # Linear classification head: (batch, embed_dim) -> (batch, n_outputs)
        return self.final_layer(embedding)


# -----------------------------------------------------------------------------
# Private blocks and pure-PyTorch Mamba-3 helpers, below the public model class
# -----------------------------------------------------------------------------


class _ChannelAdapter(nn.Module):
    """Cross-attention channel-unification patch adapter of CaMBRAIN.

    Unifies an arbitrary number of EEG channels per temporal patch into one
    fixed-width token via 3D Fourier electrode coordinate encoding and
    multi-head cross-attention with learned queries. Reuses
    :func:`braindecode.functional.scaled_dot_product_attention` rather than a
    custom attention kernel; a private module is needed because the shared
    :class:`~braindecode.modules.MultiHeadAttention` implements fused-QKV
    self-attention rather than separate bias-free Q/K/V cross-attention over
    3D-encoded channel tokens.

    Steps for ``x`` of shape ``(batch, n_chans, n_times)`` and ``positions``
    of shape ``(n_chans, 3)`` or ``(batch, n_chans, 3)``:

    1. Strided 1D temporal convolution per channel + LayerNorm:
       ``(batch, n_patches, n_chans, query_dim)``;
    2. 3D octave Fourier encoding (``sin``, ``cos``) + ``pos_mlp``, added to
       patch embeddings: ``(batch, n_patches, n_chans, query_dim)``;
    3. Multi-head cross-attention where ``n_queries`` learned queries attend
       over the ``n_chans`` channel keys/values (respecting ``ch_mask``):
       ``(batch, n_patches, n_queries, query_dim)``;
    4. Residual two-layer FFN, flatten queries to ``embed_dim``, and
       ``out_norm``: ``(batch, n_patches, embed_dim)``.

    Parameters
    ----------
    patch_size : int
        Temporal patch length (samples).
    patch_stride : int
        Temporal stride between patches (samples).
    n_queries : int
        Number of learnable unification queries.
    query_dim : int
        Feature dimension per query (``embed_dim // n_queries``).
    n_heads : int
        Number of cross-attention heads (divides ``query_dim``).
    n_freq_bands : int
        Number of octave Fourier frequency bands per spatial axis.
    ffn_hidden_dim : int
        Hidden width of the post-attention feed-forward network.
    drop_prob : float
        Dropout probability applied to attention and FFN outputs.
    activation : type of torch.nn.Module
        Activation class used in ``pos_mlp`` and ``ffn``.
    norm_eps : float
        Epsilon for all ``LayerNorm`` layers.
    init_std : float
        Standard deviation for initializing ``queries``.
    """

    def __init__(
        self,
        patch_size: int,
        patch_stride: int,
        n_queries: int,
        query_dim: int,
        n_heads: int,
        n_freq_bands: int,
        ffn_hidden_dim: int,
        drop_prob: float,
        activation: type[nn.Module],
        norm_eps: float,
        init_std: float,
    ) -> None:
        super().__init__()
        self.n_queries = n_queries
        self.query_dim = query_dim
        self.n_heads = n_heads
        self.head_dim = query_dim // n_heads
        self.init_std = init_std

        # Per-channel temporal patch convolution: (B*C, 1, T) -> (B*C, d_q, G_T)
        self.patch_embed = nn.Conv1d(
            in_channels=1,
            out_channels=query_dim,
            kernel_size=patch_size,
            stride=patch_stride,
        )
        self.embed_norm = nn.LayerNorm(query_dim, eps=norm_eps)

        # Octave Fourier frequency bands [pi, 2*pi, ..., 2^(F-1)*pi]
        freq_bands = math.pi * (
            2.0 ** torch.arange(n_freq_bands, dtype=torch.get_default_dtype())
        )
        self.register_buffer("freq_bands", freq_bands)

        # 3 axes x n_freq_bands x 2 (sin, cos) -> query_dim
        fourier_dim = 3 * n_freq_bands * 2
        self.pos_mlp = nn.Sequential(
            nn.Linear(fourier_dim, query_dim),
            activation(),
            nn.LayerNorm(query_dim, eps=norm_eps),
        )

        # Learnable cross-attention queries and projections
        self.queries = nn.Parameter(torch.empty(n_queries, query_dim))
        self.attn_norm = nn.LayerNorm(query_dim, eps=norm_eps)
        self.q_proj = nn.Linear(query_dim, query_dim, bias=False)
        self.k_proj = nn.Linear(query_dim, query_dim, bias=False)
        self.v_proj = nn.Linear(query_dim, query_dim, bias=False)
        self.o_proj = nn.Linear(query_dim, query_dim, bias=True)
        self.attn_drop = nn.Dropout(drop_prob)

        # Post-attention residual FFN and flattened output norm
        self.ffn_norm = nn.LayerNorm(query_dim, eps=norm_eps)
        self.ffn = nn.Sequential(
            nn.Linear(query_dim, ffn_hidden_dim),
            activation(),
            nn.Linear(ffn_hidden_dim, query_dim),
        )
        self.ffn_drop = nn.Dropout(drop_prob)
        self.out_norm = nn.LayerNorm(n_queries * query_dim, eps=norm_eps)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the learnable unification queries."""
        nn.init.normal_(self.queries, std=self.init_std)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        ch_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``(batch, n_chans, n_times)`` -> ``(batch, n_patches, embed_dim)``."""
        batch, n_chans, _ = x.shape

        # Zero padded channels and padded channel coordinates before any ops so
        # NaN padding never enters forward or backward graphs.
        if ch_mask is not None:
            x = torch.where(ch_mask.unsqueeze(-1), x, torch.zeros_like(x))
            positions = torch.where(
                ch_mask.unsqueeze(-1), positions, positions.new_zeros(())
            )

        # Per-channel strided patch embedding
        # (B, C, T) -> (B * C, 1, T) -> (B * C, d_q, G_T)
        patches = self.patch_embed(x.flatten(0, 1).unsqueeze(1))
        n_patches = patches.shape[-1]
        # Rearrange to patch-major order and normalize: (B, G_T, C, d_q)
        patches = self.embed_norm(
            patches.unflatten(0, (batch, n_chans)).permute(0, 3, 1, 2)
        )

        # 3D Fourier positional features per electrode:
        # positions: (C, 3) or (B, C, 3) -> angles: (..., C, 3, F)
        angles = positions.unsqueeze(-1) * self.freq_bands.to(dtype=positions.dtype)
        # Interleave (sin, cos) per (axis, freq_band): (..., C, 3 * F * 2)
        fourier = torch.stack((torch.sin(angles), torch.cos(angles)), dim=-1).flatten(
            -3
        )
        # Project positional features: (..., C, d_q)
        pos_emb = self.pos_mlp(fourier)
        if pos_emb.ndim == 2:
            # Broadcast shared montage across batch and patches: (1, 1, C, d_q)
            pos_emb = pos_emb.unsqueeze(0).unsqueeze(0)
        else:
            # Per-sample montage broadcast across patches: (B, 1, C, d_q)
            pos_emb = pos_emb.unsqueeze(1)

        # Combine normalized patch features and electrode embeddings: (B, G_T, C, d_q)
        kv = patches + pos_emb

        # Flatten (B, G_T) into one batch axis so SDPA receives 4D tensors
        # (required by ONNX lowering): (B * G_T, H, seq, head_dim)
        bt = batch * n_patches
        q = (
            self.q_proj(self.attn_norm(self.queries))
            .unflatten(-1, (self.n_heads, self.head_dim))
            .transpose(0, 1)
            .unsqueeze(0)
            .expand(bt, -1, -1, -1)
        )
        kv_flat = kv.flatten(0, 1)
        k = (
            self.k_proj(kv_flat)
            .unflatten(-1, (self.n_heads, self.head_dim))
            .transpose(1, 2)
        )
        v = (
            self.v_proj(kv_flat)
            .unflatten(-1, (self.n_heads, self.head_dim))
            .transpose(1, 2)
        )

        # Key-padding mask over channels when ch_mask is supplied: (B * G_T, 1, 1, C)
        attn_mask: torch.Tensor | None = None
        if ch_mask is not None:
            attn_mask = (
                ch_mask.unsqueeze(1)
                .expand(batch, n_patches, n_chans)
                .reshape(bt, 1, 1, n_chans)
            )

        # Multi-head cross-attention: (B * G_T, H, Q, head_dim) -> (B, G_T, Q, d_q)
        attn_out = scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).flatten(-2).unflatten(0, (batch, n_patches))
        # Output projection + residual on queries: (B, G_T, Q, d_q)
        q_out = self.queries.unsqueeze(0).unsqueeze(0) + self.attn_drop(
            self.o_proj(attn_out)
        )

        # Pre-norm residual FFN: (B, G_T, Q, d_q)
        q_out = q_out + self.ffn_drop(self.ffn(self.ffn_norm(q_out)))

        # Concatenate Q queries per patch and normalize: (B, G_T, Q * d_q = embed_dim)
        tokens = q_out.flatten(-2)
        return self.out_norm(tokens)


class _Mamba3SSM(nn.Module):
    """Causal Mamba-3 SISO selective state space layer in pure PyTorch.

    Implements the single-input single-output (SISO) Mamba-3 formulation of
    Lahoti et al. (2026) [mamba3]_ with exponential-trapezoidal discretization,
    data-dependent complex rotary state transitions on :math:`B` and :math:`C`,
    bias-free RMSNorm on :math:`B` and :math:`C`, data-dependent heavy-tail
    decay :math:`A`, skip parameter :math:`D`, and SiLU gating :math:`z`.

    Steps for ``u`` of shape ``(batch, n_steps, embed_dim)``:

    1. ``in_proj`` produces ``[z, x, B, C, dd_dt, dd_A, trap, angles]``;
    2. Compute data-dependent decay ``A <= -a_floor``, step size
       ``dt = softplus(dd_dt + dt_bias)``, and ``ADT = A * dt``;
    3. Apply ``B_norm`` / ``C_norm`` (:class:`~torch.nn.RMSNorm`) and expand
       groups to ``n_ssm_heads``;
    4. Run the strictly causal vectorized Mamba-3 SISO scan with cumulative
       rotary angles, exponential-trapezoidal weights, ``D`` skip, and SiLU
       gating: ``(batch, n_steps, d_inner)``;
    5. ``out_proj`` projects back to ``(batch, n_steps, embed_dim)``.

    Parameters
    ----------
    embed_dim : int
        Input and output feature dimension.
    d_state : int
        State dimension per head.
    head_dim : int
        Value/output dimension per head.
    ssm_expand : int
        Inner expansion factor (``d_inner = embed_dim * ssm_expand``).
    n_ssm_groups : int
        Number of shared :math:`B, C` projection groups.
    num_rope_angles : int
        Number of complex rotary angle pairs per step.
    dt_min, dt_max : float
        Log-uniform initialization range for ``dt_bias``.
    dt_init_floor : float
        Minimum floor for initial step size before inverse-softplus.
    a_floor : float
        Positive lower bound on decay magnitude ``-A``.
    norm_eps : float
        Epsilon for ``B_norm`` and ``C_norm``.
    """

    def __init__(
        self,
        embed_dim: int,
        d_state: int,
        head_dim: int,
        ssm_expand: int,
        n_ssm_groups: int,
        num_rope_angles: int,
        dt_min: float,
        dt_max: float,
        dt_init_floor: float,
        a_floor: float,
        norm_eps: float,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.d_state = d_state
        self.head_dim = head_dim
        self.d_inner = embed_dim * ssm_expand
        self.n_ssm_heads = self.d_inner // head_dim
        self.n_ssm_groups = n_ssm_groups
        self.num_rope_angles = num_rope_angles
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.dt_init_floor = dt_init_floor
        self.a_floor = a_floor

        # Input projection splits into [z, x, B, C, dd_dt, dd_A, trap, angles]
        bc_dim = d_state * n_ssm_groups
        d_in_proj = (
            2 * self.d_inner + 2 * bc_dim + 3 * self.n_ssm_heads + num_rope_angles
        )
        self.in_proj = nn.Linear(embed_dim, d_in_proj, bias=False)

        # Log-uniform step-size bias (inverse softplus) and per-head biases
        self.dt_bias = nn.Parameter(torch.empty(self.n_ssm_heads))
        self.B_bias = nn.Parameter(torch.empty(self.n_ssm_heads, 1, d_state))
        self.C_bias = nn.Parameter(torch.empty(self.n_ssm_heads, 1, d_state))

        # Bias-free RMSNorm on B and C projections
        self.B_norm = nn.RMSNorm(d_state, eps=norm_eps)
        self.C_norm = nn.RMSNorm(d_state, eps=norm_eps)

        # Per-head skip connection and output projection
        self.D = nn.Parameter(torch.empty(self.n_ssm_heads))
        self.out_proj = nn.Linear(self.d_inner, embed_dim, bias=False)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize SSM step-size bias, B/C biases, and skip connection D."""
        with torch.no_grad():
            dt = torch.exp(
                torch.rand(
                    self.n_ssm_heads,
                    device=self.dt_bias.device,
                    dtype=self.dt_bias.dtype,
                )
                * (math.log(self.dt_max) - math.log(self.dt_min))
                + math.log(self.dt_min)
            ).clamp(min=self.dt_init_floor)
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            nn.init.ones_(self.B_bias)
            nn.init.ones_(self.C_bias)
            nn.init.ones_(self.D)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """``(batch, n_steps, embed_dim)`` -> ``(batch, n_steps, embed_dim)``."""
        batch, n_steps, _ = u.shape
        bc_dim = self.d_state * self.n_ssm_groups

        # Single fused input projection: (B, L, d_in_proj)
        projected = self.in_proj(u)
        z, x, b_raw, c_raw, dd_dt, dd_a, trap, angles = torch.split(
            projected,
            [
                self.d_inner,
                self.d_inner,
                bc_dim,
                bc_dim,
                self.n_ssm_heads,
                self.n_ssm_heads,
                self.n_ssm_heads,
                self.num_rope_angles,
            ],
            dim=-1,
        )

        # Reshape per-head tensors without touching dynamic sequence length L
        # z, x: (B, L, H, P); b_raw, c_raw: (B, L, G, N)
        z = z.unflatten(-1, (self.n_ssm_heads, self.head_dim))
        x = x.unflatten(-1, (self.n_ssm_heads, self.head_dim))
        b_raw = b_raw.unflatten(-1, (self.n_ssm_groups, self.d_state))
        c_raw = c_raw.unflatten(-1, (self.n_ssm_groups, self.d_state))

        # RMS-normalize B and C and expand across head groups -> (B, L, H, N)
        b_norm = self.B_norm(b_raw)
        c_norm = self.C_norm(c_raw)
        if self.n_ssm_groups != self.n_ssm_heads:
            repeats = self.n_ssm_heads // self.n_ssm_groups
            b_norm = b_norm.repeat_interleave(repeats, dim=2)
            c_norm = c_norm.repeat_interleave(repeats, dim=2)

        # Compute data-dependent decay A <= -a_floor and step size dt > 0
        # Promote only low-precision floats (fp16/bf16) to fp32; preserve fp64.
        scan_dtype = (
            torch.float32
            if (u.dtype == torch.float16 or u.dtype == torch.bfloat16)
            else u.dtype
        )
        decay_rate = -_heavy_tail_activation(dd_a.to(scan_dtype)).clamp(
            min=self.a_floor
        )
        dt = F.softplus(dd_dt.to(scan_dtype) + self.dt_bias.to(scan_dtype))
        # adt, dt, trap: (B, H, L)
        adt = (decay_rate * dt).transpose(1, 2)
        dt_h = dt.transpose(1, 2)
        trap_h = trap.to(scan_dtype).transpose(1, 2)

        # Expand shared rotary angle projection across heads: (B, L, H, S)
        angles_h = (
            angles.to(scan_dtype)
            .unsqueeze(2)
            .expand(batch, n_steps, self.n_ssm_heads, self.num_rope_angles)
        )

        # Strictly causal exponential-trapezoidal scan with complex rotations
        # (B, L, H, P) -> (B, L, d_inner)
        y = _mamba3_siso_scan(
            q=c_norm.to(scan_dtype),
            k=b_norm.to(scan_dtype),
            v=x.to(scan_dtype),
            adt=adt,
            dt=dt_h,
            trap=trap_h,
            q_bias=self.C_bias.squeeze(1).to(scan_dtype),
            k_bias=self.B_bias.squeeze(1).to(scan_dtype),
            angles=angles_h,
            d_skip=self.D.to(scan_dtype),
            z_gate=z.to(scan_dtype),
        )
        y = y.to(u.dtype).flatten(-2)

        # Output linear projection: (B, L, d_inner) -> (B, L, embed_dim)
        return self.out_proj(y)


def _default_channel_positions(
    n_chans: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Linearly spaced fallback 3D coordinates along ``[-1, 1]`` on the x-axis."""
    x_coords = torch.linspace(-1.0, 1.0, steps=n_chans, device=device, dtype=dtype)
    zeros = torch.zeros_like(x_coords)
    return torch.stack((x_coords, zeros, zeros), dim=-1)


def _heavy_tail_activation(x: torch.Tensor) -> torch.Tensor:
    """Positive smooth heavy-tail activation: ``1 + x`` for ``x >= 0``, ``1 / (1 - x)`` for ``x < 0``."""
    return x.clamp(min=0.0) + torch.reciprocal(1.0 - x.clamp(max=0.0))


def _apply_rotary_ssm(
    tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply pairwise 2x2 rotations to the leading ``2 * S`` coordinates of ``tensor``."""
    rot_dim = 2 * cos.shape[-1]
    # Split leading rotated pairs: (B, L, H, S, 2)
    pair_shape = tensor.shape[:-1] + (cos.shape[-1], 2)
    rotated = tensor[..., :rot_dim].reshape(pair_shape)
    t0 = rotated[..., 0]
    t1 = rotated[..., 1]
    out_rot = torch.stack((t0 * cos - t1 * sin, t0 * sin + t1 * cos), dim=-1).flatten(
        -2
    )
    if rot_dim < tensor.shape[-1]:
        return torch.cat((out_rot, tensor[..., rot_dim:]), dim=-1)
    return out_rot


def _mamba3_siso_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    adt: torch.Tensor,
    dt: torch.Tensor,
    trap: torch.Tensor,
    q_bias: torch.Tensor,
    k_bias: torch.Tensor,
    angles: torch.Tensor,
    d_skip: torch.Tensor,
    z_gate: torch.Tensor,
) -> torch.Tensor:
    """Vectorized strictly causal Mamba-3 SISO scan (exponential-trapezoidal + RoPE).

    Equivalent to the step-by-step recurrence
    ``h_t = alpha_t h_{t-1} + beta_t (v_{t-1} x k_{t-1}) + gamma_t (v_t x k_t)``,
    ``y_t = (h_t q_t + d_skip * v_t) * silu(z_t)``.
    """
    n_steps = q.shape[1]
    device = q.device

    # Trapezoidal blend lambda_t in (0, 1): (B, H, L)
    trap_sig = torch.sigmoid(trap)

    # Cumulative data-dependent rotary angles wrapped mod 2*pi: (B, L, H, S)
    angles_rad = torch.tanh(angles) * math.pi
    angles_cs = torch.cumsum(angles_rad * dt.transpose(1, 2).unsqueeze(-1), dim=1)
    two_pi = 2.0 * math.pi
    angles_cs = angles_cs - two_pi * torch.floor(angles_cs / two_pi)
    cos_a = torch.cos(angles_cs)
    sin_a = torch.sin(angles_cs)

    # Add per-head B/C biases and rotate pairwise state coordinates: (B, L, H, N)
    q_rot = _apply_rotary_ssm(q + q_bias.unsqueeze(0).unsqueeze(0), cos_a, sin_a)
    k_rot = _apply_rotary_ssm(k + k_bias.unsqueeze(0).unsqueeze(0), cos_a, sin_a)

    # Trapezoidal weights: gamma_t on diagonal (t == s), scale_s for s < t
    # (B, H, L)
    dt_next = F.pad(dt[:, :, 1:], (0, 1))
    trap_next = F.pad(trap_sig[:, :, 1:], (0, 1))
    gamma = dt * trap_sig
    scale = gamma + dt_next * (1.0 - trap_next)

    # Strictly causal masks constructed via arange (no float32/tril/eye overhead)
    idx = torch.arange(n_steps, device=device)
    strict_lower = idx.unsqueeze(1) > idx.unsqueeze(0)  # (L, L): t > s
    diag_mask = idx.unsqueeze(1) == idx.unsqueeze(0)  # (L, L): t == s

    # Segment-sum log-decay: segsum[t, s] = sum_{r=s+1}^t adt[r] <= 0 for t > s
    # Avoids catastrophic cancellation and exp(-inf) backward NaNs.
    # (B, H, L, L)
    adt_grid = adt.unsqueeze(-1).expand(-1, -1, -1, n_steps)
    adt_strict = torch.where(strict_lower, adt_grid, torch.zeros_like(adt_grid))
    decay = torch.exp(torch.cumsum(adt_strict, dim=-2))

    # Combine causal trapezoidal weights (0 for t < s) with exponential decay
    zeros_mat = torch.zeros_like(decay)
    weights = torch.where(strict_lower, scale.unsqueeze(-2), zeros_mat)
    weights = torch.where(diag_mask, gamma.unsqueeze(-2), weights)

    # Causal state readout: (B, L, H, N) x (B, L, H, N) -> (B, H, L, L) -> (B, L, H, P)
    qk = torch.einsum("bthn,bshn->bhts", q_rot, k_rot)
    out = torch.einsum("bhts,bshp->bthp", qk * decay * weights, v)

    # Per-head skip connection and SiLU output gate: (B, L, H, P)
    out = out + d_skip[None, None, :, None] * v
    return out * F.silu(z_gate)
