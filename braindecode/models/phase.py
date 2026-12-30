# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""PHASE: A Physiology-Guided Hierarchical Foundation Model for Intracranial EEG."""

from __future__ import annotations

from functools import partial
from typing import Dict, Literal, Optional, Union

import torch
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from pydantic import NonNegativeInt, PositiveFloat, PositiveInt
from torch import Tensor, nn

from braindecode.functional import (
    apply_rotary,
    check_ch_mask,
    init_weights_,
    masked_mean,
    rotary_angles,
    rotary_frequencies,
    scaled_dot_product_attention,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Fraction, Probability, check_bounds, check_divisible
from braindecode.modules import FeedForwardBlock, PreNormTransformerBlock


class PHASE(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""PHASE from Zhang et al. (2026) [Zhang2026]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer`

    .. figure:: ../_static/model/phase_arch.png
        :align: center
        :alt: PHASE hierarchical temporal and spatiotemporal architecture
        :width: 1000px

        Overview of PHASE: the shared per-channel hierarchical temporal encoder
        (PHASE-T) followed by the optional permutation-equivariant cross-channel
        spatial residual module (PHASE-ST) and downstream readout.

    .. versionadded:: 2.2

    PHASE (**P**\ hysiology-guided **H**\ ierarchical **A**\ rchitecture for
    intracranial **S**\ ignal **E**\ ncoding) is a two-stage foundation model
    for intracranial EEG (iEEG) that separates shared per-channel multi-scale
    temporal encoding (**PHASE-T**) from permutation-equivariant cross-channel
    composition (**PHASE-ST**) [Zhang2026]_. This is a clean-room PyTorch
    implementation from the published paper.

    .. rubric:: Architecture Overview

    PHASE processes arbitrary numbers of synchronized iEEG channels without
    electrode coordinates or fixed channel identities. With ``B`` the batch
    size, ``C = n_chans``, ``T = n_times``, ``N`` the fine temporal token
    count (``(T + 2 * patch_padding - patch_size) // patch_stride + 1``,
    giving ``N = 1,875`` for 60 s at 1 kHz and ``N = 156`` for 5 s at 1 kHz),
    ``N_c = ceil(N / pool_stride)`` the coarse token count (``469`` for 60 s),
    ``D_f = fine_embed_dim`` (384), ``D = embed_dim`` (768), and
    ``D_s = spatial_embed_dim`` (256)::

        x (B, C, T)
        -> reshape per channel               (B * C, 1, T)
        -> tokenizer (Conv1d + act + Linear + RMSNorm)
                                             (B * C, N, D_f)
        -> fine_blocks (shifted local RoPE)  H_fine (B * C, N, D_f)
        -> reflect pad + pool (Conv1d)       (B * C, N_c, D)
        -> coarse_blocks (full global RoPE)  H_coarse (B * C, N_c, D)
        -> upsample (ConvTranspose1d) + crop (B * C, N, D)
        -> + skip_proj(H_fine)               (B * C, N, D)
        -> refinement_blocks + temporal_norm Z (B, C, N, D)     [PHASE-T]
        -> [optional spatial residual]       H = Z + Delta      [PHASE-ST]
           U^(0) = spatial_down(Z)           (B * N, C, D_s)
           U^(L) = spatial_blocks(U^(0))     (B * N, C, D_s)
           Delta = spatial_up(U^(L) - U^(0)) (B, C, N, D)
        -> masked mean over (C, N)           (B, D)
        -> final_layer                       (B, n_outputs)

    The refinement decoder combines upsampled coarse context with local
    fine-scale features through a skip connection (Eq. 1 of [Zhang2026]_):

    .. math::

        Z_c = \operatorname{Decoder}\!\left(
            \operatorname{Upsample}(H_{\mathrm{coarse}})
            + \operatorname{Proj}(H_{\mathrm{fine}})
        \right) \in \mathbb{R}^{N \times D}.

    When ``stage="spatiotemporal"``, the spatial residual module updates each
    time position independently across the ``C`` synchronized channels
    (Eq. 4 of [Zhang2026]_):

    .. math::

        U^{(0)}_{:,t} = W_\downarrow Z_{:,t}, \qquad
        U^{(\ell)}_{:,t} = F_\ell(U^{(\ell-1)}_{:,t}), \qquad
        H_{:,t} = Z_{:,t} + W_\uparrow\!\left(U^{(L_s)}_{:,t} - U^{(0)}_{:,t}\right).

    .. rubric:: Macro Components

    - **Convolutional tokenizer** (``PHASE.tokenizer``). *Operations:*
      1-D convolution over overlapping patches of ``patch_size`` samples (128)
      at ``patch_stride`` (32) with symmetric zero padding
      ``(patch_size - patch_stride) // 2`` (48), followed by
      ``tokenizer_activation`` (GELU), a linear projection, and
      :class:`~torch.nn.RMSNorm`. *Role:* produces dense 32 ms tokens at width
      ``fine_embed_dim`` shared across all channels.
    - **Fine-scale temporal encoder** (``PHASE.fine_blocks``). *Operations:*
      ``fine_depth`` (8) pre-norm RMSNorm Transformer blocks with bias-free
      multi-head rotary self-attention restricted to ``window_size`` (256)
      tokens, shifted by ``window_shift`` (128) on odd blocks, and bias-free
      SwiGLU feed-forward layers (hidden width ``round(fine_embed_dim * mlp_ratio)``
      = 1,024). *Role:* captures brief waveform morphology such as high-frequency
      oscillations (HFOs) and spikes.
    - **Coarse-scale temporal encoder** (``PHASE.pool``, ``PHASE.coarse_blocks``).
      *Operations:* symmetric/asymmetric reflection padding followed by a
      strided 1-D convolution (``pool_kernel_size=8``, ``pool_stride=4``) to
      width ``embed_dim`` (768), and ``coarse_depth`` (10) full bidirectional
      rotary Transformer blocks with SwiGLU hidden width 2,048. *Role:*
      aggregates long-range context spanning up to 60 s.
    - **Refinement decoder** (``PHASE.upsample``, ``PHASE.skip_proj``,
      ``PHASE.refinement_blocks``, ``PHASE.temporal_norm``). *Operations:*
      learned transposed convolution (``pool_kernel_size=8``, ``pool_stride=4``)
      cropped back to ``N`` tokens, summed with a linear projection of
      ``H_fine``, refined by ``refinement_depth`` (2) shifted-window rotary
      blocks, and normalized with :class:`~torch.nn.RMSNorm`. *Role:* restores
      fine temporal resolution while injecting minute-scale context.
    - **Cross-channel spatial residual module** (``PHASE.spatial_down``,
      ``PHASE.spatial_blocks``, ``PHASE.spatial_up``; built when
      ``stage="spatiotemporal"``). *Operations:* bias-free projection from
      ``embed_dim`` (768) to ``spatial_embed_dim`` (256), ``spatial_depth`` (4)
      pre-norm RMSNorm Transformer blocks applying self-attention across
      channels independently at each time step (without RoPE, dropout 0, SwiGLU
      width 512), and bias-free up-projection of ``U^(L_s) - U^(0)`` back to
      ``embed_dim``. Output weights of attention and FFN start at zero so
      ``H = Z`` at initialization. *Role:* models synchronized inter-channel
      interactions while preserving permutation equivariance and variable
      montage sizes.
    - **Read-out** (``PHASE.final_layer``). *Operations:* masked mean over
      channels and temporal tokens, followed by a linear projection to
      ``n_outputs``. *Role:* produces segment-level logits (for linear
      readouts, averaging channel features before ``final_layer`` is identical
      to averaging per-channel logits across the window).

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** multi-scale fine–coarse–fine hierarchy with 1-D rotary
      position embeddings (RoPE) at all temporal stages, combining 256-token
      shifted local attention (32 ms grid) with full global attention on the
      4x-downsampled sequence.
    - **Spatial:** in ``stage="spatiotemporal"`` (PHASE-ST), self-attention
      across simultaneously recorded channels at each time step with shared
      parameters and no channel IDs or coordinates, making representations
      permutation equivariant across arbitrary channel counts. In
      ``stage="temporal"`` (PHASE-T), channels are encoded independently.
    - **Spectral:** during pretraining in [Zhang2026]_, dense states are
      anchored via auxiliary physiological decoders predicting 64-band Morlet
      wavelet power (2–450 Hz), 4 waveform amplitude/line-length descriptors,
      and 16 short-window high-frequency Fourier bands (80–450 Hz), plus
      pairwise cross-channel phase-locking, envelope correlation, and signed
      lag targets in PHASE-ST. Those pretraining heads are omitted here.

    .. rubric:: Additional Mechanisms

    - **Input preprocessing contract:** [Zhang2026]_ operates on iEEG waveforms
      in microvolts resampled to 1 kHz, zero-phase filtered with a 2nd-order
      2 Hz Butterworth high-pass and 50/60 Hz mains notches (``Q=30``), and
      amplitude-compressed via :math:`u_t = \operatorname{asinh}(x_t / s_0)`
      with :math:`s_0 = 20\,\mu\mathrm{V}`. Apply this preprocessing outside
      the model before calling ``forward``.
    - **Spatial centering template:** in [Zhang2026]_, pretrained PHASE-ST
      subtracts a duration-matched training-corpus mean template
      :math:`\mu^{(L)} \in \mathbb{R}^{N \times 768}` before ``spatial_down``.
      Because no pretrained checkpoint or corpus template is shipped and
      ``_time_axis="free"`` supports variable durations, this implementation
      uses zero centering (:math:`\mu^{(L)} = 0`).
    - **Channel padding:** ``ch_mask`` masks padded channels out of
      cross-channel attention and readout pooling and zeroes their output
      tokens, so each recording in a mixed-montage batch matches running alone.
    - **Parameter counts:** at default hyperparameters, the PHASE-T encoder
      comprises 106.7M parameters (matching 106.7M reported in [Zhang2026]_)
      and the PHASE-ST spatial module comprises exactly 3,016,704 parameters
      (matching 3,016,704 reported in Appendix B.1 of [Zhang2026]_).

    Parameters
    ----------
    stage : {"temporal", "spatiotemporal"}, default="spatiotemporal"
        Architectural stage to construct: ``"temporal"`` builds PHASE-T alone
        (independent per-channel temporal encoder), while ``"spatiotemporal"``
        builds full PHASE-ST (PHASE-T followed by the cross-channel spatial
        residual module).
    patch_size : int, default=128
        Number of time samples per overlapping tokenizer patch (128 ms at 1 kHz).
    patch_stride : int, default=32
        Stride between consecutive tokenizer patches (32 ms at 1 kHz). Must be
        less than or equal to ``patch_size``.
    fine_embed_dim : int, default=384
        Token dimension of the tokenizer and fine-scale encoder.
    embed_dim : int, default=768
        Token dimension of the coarse-scale encoder, refinement decoder, and
        output representations.
    fine_depth : int, default=8
        Number of shifted-window Transformer blocks in the fine-scale encoder.
    coarse_depth : int, default=10
        Number of full-attention Transformer blocks in the coarse-scale encoder.
    refinement_depth : int, default=2
        Number of shifted-window Transformer blocks in the refinement decoder.
    fine_num_heads : int, default=6
        Number of attention heads in the fine-scale encoder (``fine_embed_dim``
        must be divisible by ``2 * fine_num_heads`` for RoPE).
    num_heads : int, default=12
        Number of attention heads in the coarse-scale encoder and refinement
        decoder (``embed_dim`` must be divisible by ``2 * num_heads`` for RoPE).
    window_size : int, default=256
        Local attention window length (in fine-grid tokens) for the fine-scale
        encoder and refinement decoder.
    window_shift : int, default=128
        Shift (in tokens) applied on alternating (odd-indexed) local-attention
        blocks. Must be strictly less than ``window_size``.
    pool_kernel_size : int, default=8
        Kernel size of the fine-to-coarse convolutional pooling and
        coarse-to-fine transposed convolution.
    pool_stride : int, default=4
        Downsampling / upsampling factor between the fine and coarse temporal
        grids. Must be less than or equal to ``pool_kernel_size``.
    mlp_ratio : float, default=8/3
        SwiGLU hidden-dimension multiplier for the fine, coarse, and refinement
        blocks (gives 1,024 for width 384 and 2,048 for width 768).
    spatial_embed_dim : int, default=256
        Bottleneck width of the cross-channel spatial residual module
        (PHASE-ST).
    spatial_depth : int, default=4
        Number of cross-channel Transformer blocks in PHASE-ST.
    spatial_num_heads : int, default=4
        Number of attention heads per cross-channel block in PHASE-ST.
    spatial_mlp_ratio : float, default=2.0
        SwiGLU hidden-dimension multiplier for the spatial blocks (gives 512
        for width 256).
    rotary_base : float, default=10000.0
        Base frequency period (theta) of the 1-D rotary position embeddings.
    norm_eps : float, default=1e-6
        Epsilon of all :class:`~torch.nn.RMSNorm` layers.
    drop_prob : float, default=0.0
        Dropout rate applied in temporal attention and feed-forward layers.
        Spatial blocks keep zero dropout as in [Zhang2026]_.
    drop_path_prob : float, default=0.0
        Maximum stochastic depth rate linearly ramped across the temporal
        encoder blocks.
    activation : type[nn.Module], default=nn.SiLU
        Gate activation class for the SwiGLU feed-forward layers in all
        Transformer blocks.
    tokenizer_activation : type[nn.Module], default=nn.GELU
        Activation class applied after the tokenizer convolution.
    init_std : float, default=0.02
        Standard deviation for truncated-normal weight initialization.
    channel_strategy : str, default="native"
        ``"native"`` reads the input as it is. Another strategy maps each
        input montage onto ``chs_info`` first, see :ref:`channel-strategies`.
    channel_strategy_kwargs : dict | None, default=None
        Arguments of the channel strategy.

    References
    ----------
    .. [Zhang2026] Zhang, Y., Duan, C., Ding, Y., Wang, T., Daida, A.,
       Izumi, M., Tanoue, Y., Kuroda, N., Hussain, S. A., Sinha, N.,
       Asano, E., Nariai, H., & Roychowdhury, V. (2026). PHASE: A
       Physiology-Guided Hierarchical Foundation Model for Intracranial EEG.
       arXiv preprint arXiv:2609.36087. https://arxiv.org/abs/2609.36087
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
        # Stage selection
        stage: Literal["temporal", "spatiotemporal"] = "spatiotemporal",
        # Tokenizer parameters
        patch_size: PositiveInt = 128,
        patch_stride: PositiveInt = 32,
        # PHASE-T hierarchical temporal encoder parameters
        fine_embed_dim: PositiveInt = 384,
        embed_dim: PositiveInt = 768,
        fine_depth: PositiveInt = 8,
        coarse_depth: PositiveInt = 10,
        refinement_depth: PositiveInt = 2,
        fine_num_heads: PositiveInt = 6,
        num_heads: PositiveInt = 12,
        window_size: PositiveInt = 256,
        window_shift: NonNegativeInt = 128,
        pool_kernel_size: PositiveInt = 8,
        pool_stride: PositiveInt = 4,
        mlp_ratio: PositiveFloat = 8.0 / 3.0,
        # PHASE-ST spatial residual parameters
        spatial_embed_dim: PositiveInt = 256,
        spatial_depth: PositiveInt = 4,
        spatial_num_heads: PositiveInt = 4,
        spatial_mlp_ratio: PositiveFloat = 2.0,
        # Shared Transformer & initialization parameters
        rotary_base: PositiveFloat = 10000.0,
        norm_eps: PositiveFloat = 1e-6,
        drop_prob: Probability = 0.0,
        drop_path_prob: Fraction = 0.0,
        activation: type[nn.Module] = nn.SiLU,
        tokenizer_activation: type[nn.Module] = nn.GELU,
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

        # Validate relational constraints before building modules.
        check_bounds(patch_stride=patch_stride, patch_size=patch_size)
        check_bounds(pool_stride=pool_stride, pool_kernel_size=pool_kernel_size)
        check_bounds(window_shift=window_shift, max_window_shift=window_size - 1)
        # RoPE rotates features in pairs, so temporal head_dim must be even.
        check_divisible(
            fine_embed_dim=fine_embed_dim, fine_num_heads=fine_num_heads, factor=2
        )
        check_divisible(embed_dim=embed_dim, num_heads=num_heads, factor=2)
        check_divisible(
            spatial_embed_dim=spatial_embed_dim, spatial_num_heads=spatial_num_heads
        )

        # Derived tokenizer padding: (128 - 32) // 2 = 48 samples per side.
        patch_padding = (patch_size - patch_stride) // 2
        # Reflect padding before pooling needs pad_right <= pool_kernel_size // 2
        # to stay strictly smaller than the fine token count N.
        min_tokens = pool_kernel_size // 2 + 1
        min_n_times = (
            max(1, patch_size - 2 * patch_padding) + (min_tokens - 1) * patch_stride
        )
        if self._signal_param("n_times") is not None:
            check_bounds(min_n_times=min_n_times, n_times=self.n_times)

        self.stage = stage
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.patch_padding = patch_padding
        self.fine_embed_dim = fine_embed_dim
        self.embed_dim = embed_dim
        self.pool_kernel_size = pool_kernel_size
        self.pool_stride = pool_stride
        self.init_std = init_std
        self._min_n_times = min_n_times

        # Stage 1 (PHASE-T): Convolutional tokenizer -> (B * C, N, fine_embed_dim)
        self.tokenizer = nn.Sequential(
            nn.Conv1d(
                1,
                fine_embed_dim,
                kernel_size=patch_size,
                stride=patch_stride,
                padding=patch_padding,
            ),
            tokenizer_activation(),
            Rearrange("bc d n -> bc n d"),
            nn.Linear(fine_embed_dim, fine_embed_dim),
            nn.RMSNorm(fine_embed_dim, eps=norm_eps),
        )

        # Linearly ramped stochastic-depth schedule over temporal blocks.
        total_temporal = fine_depth + coarse_depth + refinement_depth
        dpr = (
            torch.linspace(0.0, drop_path_prob, total_temporal, device="cpu").tolist()
            if total_temporal > 1
            else [float(drop_path_prob)]
        )
        fine_ffn_dim = max(1, round(fine_embed_dim * mlp_ratio))
        coarse_ffn_dim = max(1, round(embed_dim * mlp_ratio))

        # Fine-scale encoder: alternating unshifted / shifted local RoPE windows.
        self.fine_blocks = nn.ModuleList(
            PreNormTransformerBlock(
                fine_embed_dim,
                _PhaseAttention(
                    fine_embed_dim,
                    fine_num_heads,
                    drop_prob,
                    True,
                    rotary_base,
                    window_size,
                    0 if i % 2 == 0 else window_shift,
                ),
                FeedForwardBlock(
                    fine_embed_dim,
                    1,
                    drop_prob,
                    activation=activation,
                    hidden_features=fine_ffn_dim,
                    gated=True,
                    bias=False,
                ),
                drop_prob,
                eps=norm_eps,
                drop_path=dpr[i],
                norm_layer=nn.RMSNorm,
            )
            for i in range(fine_depth)
        )

        # Fine-to-coarse convolutional pooling (reflect padding applied in forward).
        self.pool = nn.Conv1d(
            fine_embed_dim,
            embed_dim,
            kernel_size=pool_kernel_size,
            stride=pool_stride,
        )

        # Coarse-scale encoder: full bidirectional RoPE attention.
        self.coarse_blocks = nn.ModuleList(
            PreNormTransformerBlock(
                embed_dim,
                _PhaseAttention(
                    embed_dim,
                    num_heads,
                    drop_prob,
                    True,
                    rotary_base,
                    None,
                    0,
                ),
                FeedForwardBlock(
                    embed_dim,
                    1,
                    drop_prob,
                    activation=activation,
                    hidden_features=coarse_ffn_dim,
                    gated=True,
                    bias=False,
                ),
                drop_prob,
                eps=norm_eps,
                drop_path=dpr[fine_depth + i],
                norm_layer=nn.RMSNorm,
            )
            for i in range(coarse_depth)
        )

        # Coarse-to-fine upsampling, fine skip projection, and refinement decoder.
        self.upsample = nn.ConvTranspose1d(
            embed_dim,
            embed_dim,
            kernel_size=pool_kernel_size,
            stride=pool_stride,
        )
        self.skip_proj = nn.Linear(fine_embed_dim, embed_dim)
        self.refinement_blocks = nn.ModuleList(
            PreNormTransformerBlock(
                embed_dim,
                _PhaseAttention(
                    embed_dim,
                    num_heads,
                    drop_prob,
                    True,
                    rotary_base,
                    window_size,
                    0 if i % 2 == 0 else window_shift,
                ),
                FeedForwardBlock(
                    embed_dim,
                    1,
                    drop_prob,
                    activation=activation,
                    hidden_features=coarse_ffn_dim,
                    gated=True,
                    bias=False,
                ),
                drop_prob,
                eps=norm_eps,
                drop_path=dpr[fine_depth + coarse_depth + i],
                norm_layer=nn.RMSNorm,
            )
            for i in range(refinement_depth)
        )
        self.temporal_norm = nn.RMSNorm(embed_dim, eps=norm_eps)

        # Stage 2 (PHASE-ST): Cross-channel spatial residual module (optional).
        self.spatial_down: Optional[nn.Linear]
        self.spatial_blocks: Optional[nn.ModuleList]
        self.spatial_up: Optional[nn.Linear]
        if stage == "spatiotemporal":
            spatial_ffn_dim = max(1, round(spatial_embed_dim * spatial_mlp_ratio))
            self.spatial_down = nn.Linear(embed_dim, spatial_embed_dim, bias=False)
            self.spatial_blocks = nn.ModuleList(
                PreNormTransformerBlock(
                    spatial_embed_dim,
                    _PhaseAttention(
                        spatial_embed_dim,
                        spatial_num_heads,
                        0.0,
                        False,
                        rotary_base,
                        None,
                        0,
                    ),
                    FeedForwardBlock(
                        spatial_embed_dim,
                        1,
                        0.0,
                        activation=activation,
                        hidden_features=spatial_ffn_dim,
                        gated=True,
                        bias=False,
                    ),
                    0.0,
                    eps=norm_eps,
                    drop_path=0.0,
                    norm_layer=nn.RMSNorm,
                )
                for _ in range(spatial_depth)
            )
            self.spatial_up = nn.Linear(spatial_embed_dim, embed_dim, bias=False)
        else:
            self.spatial_down = None
            self.spatial_blocks = None
            self.spatial_up = None

        self.final_layer = nn.Linear(embed_dim, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Truncated-normal weights, unit RMSNorms, and zero-initialized
        spatial residual outputs so PHASE-ST starts as the identity ``H = Z``."""
        trunc_normal = partial(nn.init.trunc_normal_, std=self.init_std)
        self.apply(
            partial(
                init_weights_,
                weights={(nn.Linear, nn.Conv1d, nn.ConvTranspose1d): trunc_normal},
                norms=(nn.RMSNorm,),
            )
        )
        if self.spatial_blocks is not None:
            for block in self.spatial_blocks:
                # Attention output projection and SwiGLU down-projection start at 0
                # so U^(L_s) == U^(0) and H == Z at initialization (Appendix B.1).
                nn.init.zeros_(block[0].fn[1].proj.weight)
                nn.init.zeros_(block[1].fn[1].fc2.weight)

    def _init_head(self, head: nn.Module) -> None:
        init_weights_(
            head,
            weights={nn.Linear: partial(nn.init.trunc_normal_, std=self.init_std)},
            norms=(),
        )

    def forward(
        self,
        x: Tensor,
        return_features: bool = False,
        ch_mask: Optional[Tensor] = None,
    ) -> Union[Tensor, Dict[str, Optional[Tensor]]]:
        """Forward pass of PHASE.

        Parameters
        ----------
        x : torch.Tensor
            Input iEEG tensor of shape ``(batch_size, n_chans, n_times)``.
        return_features : bool, default=False
            If ``True``, return a dictionary with ``"features"`` of shape
            ``(batch_size, embed_dim)``, ``"tokens"`` of shape
            ``(batch_size, n_chans, n_tokens, embed_dim)``, and
            ``"cls_token": None``.
        ch_mask : torch.Tensor | None, default=None
            Optional ``(batch_size, n_chans)`` boolean mask with ``True`` for
            real channels and ``False`` for padded channels. Padded channels
            are excluded from cross-channel attention and readout pooling.

        Returns
        -------
        torch.Tensor or dict
            Class logits of shape ``(batch_size, n_outputs)``, or the feature
            dictionary when ``return_features=True``.
        """
        # Shapes: B batch, C channels, T samples, N fine tokens, N_c coarse
        # tokens, D_f fine_embed_dim, D embed_dim, D_s spatial_embed_dim.
        batch_size, n_chans, n_times = x.shape
        mask = check_ch_mask(ch_mask, x)  # (B, C) or None
        if mask is not None:
            # Zero padded channels so non-finite padding cannot propagate: (B, C, T)
            x = x.masked_fill(~mask[:, :, None], 0.0)

        # Stage 1 (PHASE-T): shared per-channel hierarchical temporal encoder.
        # Fold channels into batch and tokenize: (B * C, 1, T) -> (B * C, N, D_f)
        h_fine = self.tokenizer(x.reshape(batch_size * n_chans, 1, n_times))
        n_tokens = h_fine.shape[1]

        # Fine-scale shifted-window rotary Transformer blocks: (B * C, N, D_f)
        for block in self.fine_blocks:
            h_fine = block(h_fine)

        # Reflect-pad fine tokens to align strided pooling and upsampling:
        # (B * C, D_f, N) -> (B * C, D_f, N + pad_left + pad_right)
        n_coarse = (n_tokens + self.pool_stride - 1) // self.pool_stride
        padded_len = (n_coarse - 1) * self.pool_stride + self.pool_kernel_size
        pad_total = padded_len - n_tokens
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        h_padded = F.pad(h_fine.transpose(1, 2), (pad_left, pad_right), mode="reflect")
        # Convolutional pooling to coarse grid: (B * C, N_c, D)
        h_coarse = self.pool(h_padded).transpose(1, 2)

        # Coarse-scale full-attention rotary Transformer blocks: (B * C, N_c, D)
        for block in self.coarse_blocks:
            h_coarse = block(h_coarse)

        # Upsample back to fine grid and crop asymmetric padding: (B * C, N, D)
        h_up = self.upsample(h_coarse.transpose(1, 2))[
            :, :, pad_left : pad_left + n_tokens
        ].transpose(1, 2)
        # Skip-fuse fine features with upsampled coarse context: (B * C, N, D)
        h_ref = h_up + self.skip_proj(h_fine)

        # Refinement shifted-window rotary blocks + RMSNorm: (B * C, N, D)
        for block in self.refinement_blocks:
            h_ref = block(h_ref)
        z = self.temporal_norm(h_ref).reshape(
            batch_size, n_chans, n_tokens, self.embed_dim
        )  # (B, C, N, D)
        if mask is not None:
            z = z.masked_fill(~mask[:, :, None, None], 0.0)

        # Stage 2 (PHASE-ST): permutation-equivariant cross-channel residual.
        h = z
        if (
            self.spatial_down is not None
            and self.spatial_blocks is not None
            and self.spatial_up is not None
        ):
            # Time steps fold into batch so attention runs across C channels:
            # (B, C, N, D) -> (B * N, C, D) -> (B * N, C, D_s)
            u0 = self.spatial_down(
                z.transpose(1, 2).reshape(
                    batch_size * n_tokens, n_chans, self.embed_dim
                )
            )
            spatial_mask: Optional[Tensor] = None
            if mask is not None:
                # Key mask over channels per (batch, time): (B * N, 1, 1, C)
                spatial_mask = (
                    mask.unsqueeze(1)
                    .expand(batch_size, n_tokens, n_chans)
                    .reshape(batch_size * n_tokens, 1, 1, n_chans)
                )
            u = u0
            for block in self.spatial_blocks:
                # Cross-channel self-attention + SwiGLU: (B * N, C, D_s)
                u = (
                    block(u)
                    if spatial_mask is None
                    else block.forward_masked(u, spatial_mask)
                )
            # Residual delta projected back to temporal feature space: (B, C, N, D)
            delta = (
                self.spatial_up(u - u0)
                .reshape(batch_size, n_tokens, n_chans, self.embed_dim)
                .transpose(1, 2)
            )
            h = z + delta  # (B, C, N, D)
            if mask is not None:
                h = h.masked_fill(~mask[:, :, None, None], 0.0)

        # Masked mean over valid channels and temporal tokens: (B, D)
        pooled = masked_mean(h, mask, [1, 2])
        if return_features:
            return {
                "features": pooled,
                "tokens": h,
                "cls_token": None,  # nosec B105
            }
        # Linear classification/regression head: (B, n_outputs)
        return self.final_layer(pooled)


# Private helper below the public model class.


class _PhaseAttention(nn.Module):
    """Bias-free multi-head self-attention with optional RoPE and shifted windows.

    Shared ``MultiHeadAttention`` and ``TimmAttention`` always include an output
    projection bias and lack 1-D shifted local window partitioning with rotary
    embeddings.

    Steps:

    1. Project ``(batch, seq, dim)`` into bias-free query, key, value heads
       ``(batch, heads, seq, head_dim)``.
    2. When ``use_rotary`` is ``True``, rotate queries and keys at positions
       ``0 .. seq - 1`` using :func:`~braindecode.functional.apply_rotary`.
    3. When ``window_size`` is set and ``seq > window_size``, pad by
       ``(shift_size, pad_right)``, partition into windows of width
       ``window_size``, compute masked scaled dot-product attention per window,
       and slice back to ``seq``; otherwise run full attention with optional
       ``attn_mask``.
    4. Merge heads and apply a bias-free output projection to ``(batch, seq, dim)``.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        drop_prob: float,
        use_rotary: bool,
        rotary_base: float,
        window_size: Optional[int],
        shift_size: int,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_rotary = use_rotary
        self.rotary_base = rotary_base
        self.window_size = window_size
        self.shift_size = shift_size
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_drop = nn.Dropout(drop_prob)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:
        batch_size, seq_len, dim = x.shape
        # Fused bias-free QKV projection -> (B, H, S, d_h) each
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        if self.use_rotary:
            # Compute RoPE in at least float32 while preserving float64
            rotary_dtype = torch.promote_types(q.dtype, torch.float32)
            positions = torch.arange(seq_len, device=q.device, dtype=rotary_dtype)
            inv_freq = rotary_frequencies(
                self.head_dim,
                base=self.rotary_base,
                device=q.device,
                dtype=rotary_dtype,
            )
            angles = rotary_angles(positions, inv_freq, interleaved=False)
            cos, sin = angles.cos(), angles.sin()
            q = apply_rotary(q.to(rotary_dtype), cos, sin, interleaved=False).to(
                q.dtype
            )
            k = apply_rotary(k.to(rotary_dtype), cos, sin, interleaved=False).to(
                k.dtype
            )

        dropout_p = self.attn_drop.p if self.training else 0.0
        window_size = self.window_size
        if window_size is not None and seq_len > window_size:
            if attn_mask is not None:
                raise ValueError(
                    "attn_mask is not supported with windowed attention "
                    f"(window_size={window_size})."
                )
            # Shifted 1-D windows via left/right padding and key masking
            pad_left = self.shift_size
            n_windows = (pad_left + seq_len + window_size - 1) // window_size
            pad_right = n_windows * window_size - pad_left - seq_len
            # Partition (B, H, S, d_h) -> (B * n_windows, H, W, d_h)
            q_w = (
                F.pad(q, (0, 0, pad_left, pad_right))
                .reshape(
                    batch_size, self.num_heads, n_windows, window_size, self.head_dim
                )
                .permute(0, 2, 1, 3, 4)
                .reshape(
                    batch_size * n_windows, self.num_heads, window_size, self.head_dim
                )
            )
            k_w = (
                F.pad(k, (0, 0, pad_left, pad_right))
                .reshape(
                    batch_size, self.num_heads, n_windows, window_size, self.head_dim
                )
                .permute(0, 2, 1, 3, 4)
                .reshape(
                    batch_size * n_windows, self.num_heads, window_size, self.head_dim
                )
            )
            v_w = (
                F.pad(v, (0, 0, pad_left, pad_right))
                .reshape(
                    batch_size, self.num_heads, n_windows, window_size, self.head_dim
                )
                .permute(0, 2, 1, 3, 4)
                .reshape(
                    batch_size * n_windows, self.num_heads, window_size, self.head_dim
                )
            )
            win_mask: Optional[Tensor] = None
            if pad_left > 0 or pad_right > 0:
                idx = torch.arange(n_windows * window_size, device=q.device)
                valid = (idx >= pad_left) & (idx < pad_left + seq_len)
                win_mask = (
                    valid.reshape(1, n_windows, 1, 1, window_size)
                    .expand(batch_size, n_windows, 1, 1, window_size)
                    .reshape(batch_size * n_windows, 1, 1, window_size)
                )
            out_w = scaled_dot_product_attention(
                q_w, k_w, v_w, attn_mask=win_mask, dropout_p=dropout_p
            )  # (B * n_windows, H, W, d_h)
            # Unpartition windows and slice off padding: (B, H, S, d_h)
            out = (
                out_w.reshape(
                    batch_size, n_windows, self.num_heads, window_size, self.head_dim
                )
                .permute(0, 2, 1, 3, 4)
                .reshape(
                    batch_size, self.num_heads, n_windows * window_size, self.head_dim
                )
            )[:, :, pad_left : pad_left + seq_len, :]
        else:
            out = scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p
            )  # (B, H, S, d_h)

        # Merge heads and project back: (B, S, D)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, dim)
        return self.proj(out)
