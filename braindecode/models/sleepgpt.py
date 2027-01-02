# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""SleepGPT unified time-frequency multiway foundation model for sleep decoding."""

from __future__ import annotations

import math
import re
from typing import Annotated

import torch
import torch.nn.functional as F
from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    check_bounds,
    check_divisible,
    check_n_chans,
)
from braindecode.modules import DropPath


class SleepGPT(EEGModuleMixin, nn.Module):
    r"""SleepGPT from Huang et al (2026) [huang2026sleepgpt]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer` :bdg-success:`Convolution` :bdg-dark-line:`Channel`

    :Application: Sleep Staging, Sleep Decoding
    :Modality: EEG
    :Task: Classification, Embedding
    :Sampling rate: 100 Hz
    :Inputs: n_chans, n_outputs

    .. figure:: ../_static/model/sleepgpt_arch.png
       :align: center
       :alt: SleepGPT Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of **SleepGPT**, the unified
    time-frequency polysomnography (PSG) foundation model pretrained on
    >86,000 hours of recordings across 8,377 subjects by Huang et al.
    (*Nature Communications*, 2026) [huang2026sleepgpt]_.

    .. rubric:: Architecture Overview

    ``SleepGPT`` maps an input PSG recording onto the canonical 8-channel sleep
    montage ``("C3", "C4", "EMG", "EOG", "F3", "FPZ", "O1", "PZ")``, segments
    it into non-overlapping ``epoch_samples`` windows (30 s at 100 Hz by
    default), extracts paired temporal waveform patches and log-magnitude STFT
    spectrogram patches per channel, and encodes both streams jointly with a
    multiway Vision Transformer::

        (batch, n_chans, n_times)
          -> slot_map (canonical PSG channel routing + presence mask)
          -> unfold into n_epochs windows of length epoch_samples
          ├──> time_tokenizer (grouped 1-D patch Conv1d) + cls_token
          │      + pos_embed + channel_embed + token_type[0]
          └──> _compute_stft_log_mag (reflect-padded Hann STFT log10-dB + z-score)
                 -> fft_tokenizer (grouped 2-D patch Conv2d) + fft_cls_token
                 + pos_embed + channel_embed + token_type[1]
          -> concat [time tokens | spectral tokens]
          -> n_layers _MultiWayStage blocks:
               * layers < tfffn_start_layer: shared masked self-attention +
                 separate time FFN and spectral FFN experts
               * layers >= tfffn_start_layer: shared masked self-attention +
                 joint time-frequency FFN expert
          -> norm -> concat [time_cls, fft_cls] -> mean over n_epochs
          -> head_norm -> head_drop -> final_layer -> (batch, n_outputs)

    .. rubric:: Macro Components

    - ``SleepGPT.tokenizer`` **(Dual-Domain Grouped Patch Tokenizer)**

      - *Operations:* A channel-grouped 1-D convolution (``patch_size`` kernel
        and stride) produces ``P = epoch_samples // patch_size`` temporal
        tokens per PSG slot, while a channel-grouped 2-D convolution of kernel
        and stride ``(2, n_freq_bins)`` compresses ``2 * P`` STFT time-frequency
        frames into ``P`` spectral tokens per PSG slot.
      - *Role:* Aligns time-domain and frequency-domain patch lattices at the
        same temporal resolution (2 s patches for 30 s / 100 Hz epochs).

    - ``SleepGPT.blocks`` **(Layer-Scaled Multiway Transformer Backbone)**

      - *Operations:* Pre-norm self-attention with BEiT-style bias-free keys
        (``q_bias``, zero ``k_bias``, ``v_bias``), boolean key masking over
        absent PSG channels, per-feature layer scale ``gamma_1``/``gamma_2``,
        stochastic depth (:class:`~braindecode.modules.DropPath`), and
        center-biased FFNs (:math:`0.5 x + 0.5 \bar{x}`). Early blocks
        (``idx < tfffn_start_layer``) route temporal and spectral tokens to
        dedicated modality FFNs; deep blocks route all tokens through a shared
        time-frequency FFN.
      - *Role:* Learns intramodal waveform/spectral representations before deep
        cross-domain fusion.

    - ``SleepGPT.head_norm``, ``SleepGPT.head_drop``, and ``SleepGPT.final_layer``
      **(Dual-CLS Readout Head)**

      - *Operations:* Concatenates the normalized temporal ``[CLS]`` and
        spectral ``[CLS]`` vectors (width ``2 * embed_dim``), averages across
        all epochs in the input window, applies :class:`torch.nn.LayerNorm` and
        dropout, and projects linearly to ``n_outputs``.
      - *Role:* Task classification or regression readout over single-epoch or
        multi-epoch PSG recordings.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Non-overlapping ``patch_size`` waveform tokenization,
      learned patch positional embeddings ``pos_embed`` shared across channels
      and domains, and multi-epoch mean pooling for recordings longer than one
      30 s sleep epoch.
    - **Spatial:** ``chs_info`` names matching ``C3``, ``C4``, ``EMG``, ``EOG``,
      ``F3``, ``FPZ``, ``O1``, or ``PZ`` (including auricular/mastoid reference
      suffixes such as ``C3-M2`` or ``C3-A2``) are routed to their canonical
      slots with absent slots masked out of attention keys; unnamed montages map
      deterministically across the ``n_psg_channels`` slots. Learned
      ``channel_embed`` vectors identify each PSG modality/electrode slot.
    - **Spectral:** Exact real-valued Hann-windowed STFT basis convolution
      (``n_fft=256``, ``hop_length = patch_size // 2``, ``win_length =
      patch_size``), :math:`10 \log_{10}(|\text{STFT}| + \varepsilon)` scaling
      over the lowest ``n_freq_bins`` bins, per-frame frequency z-scoring, and
      learned ``token_type_embeddings`` separating waveform and spectral tokens.

    .. rubric:: Additional Mechanisms

    - **Architecture presets in the paper:** The *Large* checkpoint configuration
      [sleepgptfigshare]_ uses ``embed_dim=768, n_layers=12, n_heads=16,
      tfffn_start_layer=10, patch_size=200`` (the defaults here); *Base* uses
      ``embed_dim=384, n_layers=8, n_heads=12, tfffn_start_layer=6``; *Huge*
      uses ``embed_dim=1024, n_layers=16, n_heads=16, tfffn_start_layer=12,
      patch_size=100, layer_scale_init=None``.
    - **Portable real-valued STFT:** Computing the centered Hann STFT via a
      precomputed real cosine/sine ``F.conv1d`` basis reproduces ``torch.stft``
      in float64 to machine precision while running natively in ``bfloat16``,
      TorchScript, ``torch.export``, and ONNX without complex tensor ops.

    Parameters
    ----------
    n_psg_channels : int, default=8
        Number of canonical PSG channel slots (``8`` for ``C3, C4, EMG, EOG,
        F3, FPZ, O1, PZ`` in [huang2026sleepgpt]_).
    epoch_samples : int, default=3000
        Samples per sleep epoch (30 s at 100 Hz = ``3000``); must be divisible
        by ``patch_size`` and strictly greater than ``n_fft // 2``. Sets the
        minimum input length ``_min_n_times``.
    patch_size : int, default=200
        Even temporal patch size in samples (2 s at 100 Hz = ``200``); STFT hop
        length is ``patch_size // 2`` and window length is ``patch_size``.
    n_fft : int, default=256
        Even FFT length for the STFT front-end; must satisfy
        ``n_fft >= patch_size``.
    n_freq_bins : int, default=100
        Number of lowest STFT frequency bins retained per frame (``100`` in
        [huang2026sleepgpt]_, must satisfy ``n_freq_bins <= n_fft // 2 + 1``).
    embed_dim : int, default=768
        Token embedding dimension (``768`` for SleepGPT-Large, ``384`` for
        Base, ``1024`` for Huge).
    n_layers : int, default=12
        Total number of multiway transformer stages (``12`` for Large).
    n_heads : int, default=16
        Number of self-attention heads; must divide ``embed_dim``.
    mlp_ratio : float, default=4.0
        Expansion factor of the FFN hidden width relative to ``embed_dim``.
    tfffn_start_layer : int, default=10
        Zero-based layer index at which blocks switch from separate time/FFT
        FFNs to a shared time-frequency FFN (``10`` for Large, ``6`` for Base,
        ``12`` for Huge). Use ``n_layers`` to keep split FFNs in all blocks or
        ``0`` to use shared TF-FFNs in all blocks.
    qkv_bias : bool, default=True
        Learn ``q_bias`` and ``v_bias`` (with zero ``k_bias``) in attention.
    patch_embed_bias : bool, default=True
        Include bias terms in the grouped 1-D and 2-D patch tokenizers.
    use_abs_pos_emb : bool, default=True
        Include learned patch and ``[CLS]`` positional embeddings.
    use_center_bias : bool, default=True
        Apply SleepGPT's sequence center-bias :math:`0.5 x + 0.5 \bar{x}` at
        the output of each FFN expert (``use_cb=True`` in the reference).
    layer_scale_init : float or None, default=0.1
        Initial value for per-channel residual scales ``gamma_1`` and
        ``gamma_2``; ``None`` disables layer scaling (as in SleepGPT-Huge).
    attn_drop_prob : float, default=0.0
        Dropout probability on attention weights.
    proj_drop_prob : float, default=0.0
        Dropout probability on patch embeddings, attention output projections,
        and FFN layers.
    drop_path_prob : float, default=0.0
        Maximum stochastic-depth rate linearly scheduled from ``0`` to
        ``drop_path_prob`` across the ``n_layers`` blocks.
    drop_prob : float, default=0.1
        Dropout probability in the downstream classification head
        (``classifier_dropout=0.1``).
    norm_eps : float, default=1e-6
        Epsilon for backbone :class:`torch.nn.LayerNorm` layers (``1e-6`` in
        ``MultiWayTransformer``).
    head_norm_eps : float, default=1e-5
        Epsilon for the readout ``head_norm`` :class:`torch.nn.LayerNorm`.
    stft_log_eps : float, default=1e-8
        Additive floor inside :math:`10 \log_{10}(|\text{STFT}| + \varepsilon)`.
    init_std : float, default=0.02
        Truncated-normal standard deviation for linear layers and token/position
        embeddings.
    activation : type[nn.Module], default=nn.GELU
        Activation class used inside all FFN experts.

    References
    ----------
    .. [huang2026sleepgpt] Huang, W., Wang, Y., Cheng, H., Xu, W., Li, T.,
       Wu, X., et al. (2026). A unified time-frequency foundation model for
       sleep decoding. Nature Communications, 17.
       https://doi.org/10.1038/s41467-025-67970-4
    .. [sleepgptfigshare] Huang, W., et al. (2026). SleepGPT Official
       Pretrained Checkpoint (CC BY 4.0). Figshare.
       https://doi.org/10.6084/m9.figshare.30626870
    """

    _time_axis = "free"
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
        n_psg_channels: PositiveInt = 8,
        epoch_samples: PositiveInt = 3000,
        patch_size: Annotated[int, Field(gt=0, multiple_of=2)] = 200,
        n_fft: Annotated[int, Field(gt=0, multiple_of=2)] = 256,
        n_freq_bins: PositiveInt = 100,
        embed_dim: PositiveInt = 768,
        n_layers: PositiveInt = 12,
        n_heads: PositiveInt = 16,
        mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 4.0,
        tfffn_start_layer: NonNegativeInt = 10,
        qkv_bias: bool = True,
        patch_embed_bias: bool = True,
        use_abs_pos_emb: bool = True,
        use_center_bias: bool = True,
        layer_scale_init: Annotated[PositiveFloat, Field(allow_inf_nan=False)]
        | None = 0.1,
        attn_drop_prob: Probability = 0.0,
        proj_drop_prob: Probability = 0.0,
        drop_path_prob: Probability = 0.0,
        drop_prob: Probability = 0.1,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        head_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        stft_log_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-8,
        init_std: Annotated[NonNegativeFloat, Field(allow_inf_nan=False)] = 0.02,
        activation: type[nn.Module] = nn.GELU,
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
        check_divisible(epoch_samples=epoch_samples, patch_size=patch_size)
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        check_bounds(patch_size=patch_size, n_fft=n_fft)
        if n_freq_bins > n_fft // 2 + 1:
            raise ValueError(
                f"n_freq_bins={n_freq_bins} cannot exceed n_fft // 2 + 1 = "
                f"{n_fft // 2 + 1}."
            )
        if epoch_samples <= n_fft // 2:
            raise ValueError(
                f"epoch_samples={epoch_samples} must exceed n_fft // 2 = {n_fft // 2} "
                "for reflect-padded STFT."
            )

        self.n_psg_channels = int(n_psg_channels)
        self.epoch_samples = int(epoch_samples)
        self.patch_size = int(patch_size)
        self.hop_length = self.patch_size // 2
        self.num_patches = self.epoch_samples // self.patch_size
        self.n_fft = int(n_fft)
        self.n_freq_bins = int(n_freq_bins)
        self.embed_dim = int(embed_dim)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.tfffn_start_layer = int(tfffn_start_layer)
        self.qkv_bias = bool(qkv_bias)
        self.patch_embed_bias = bool(patch_embed_bias)
        self.use_abs_pos_emb = bool(use_abs_pos_emb)
        self.use_center_bias = bool(use_center_bias)
        self.layer_scale_init = (
            float(layer_scale_init) if layer_scale_init is not None else None
        )
        self.attn_drop_prob = float(attn_drop_prob)
        self.proj_drop_prob = float(proj_drop_prob)
        self.drop_path_prob = float(drop_path_prob)
        self.drop_prob = float(drop_prob)
        self.norm_eps = float(norm_eps)
        self.head_norm_eps = float(head_norm_eps)
        self.stft_log_eps = float(stft_log_eps)
        self.init_std = float(init_std)
        self.activation = activation

        self._min_n_times = self.epoch_samples
        if self._signal_param("n_times") is not None:
            check_bounds(epoch_samples=self.epoch_samples, n_times=self.n_times)

        slot_map, slot_present = _build_psg_slot_routing(
            n_chans=self.n_chans,
            chs_info=self._signal_param("chs_info"),
            n_psg_channels=self.n_psg_channels,
        )
        self.register_buffer("slot_map", slot_map, persistent=False)
        self.register_buffer("slot_present", slot_present, persistent=False)

        # Precompute token-level valid-key mask: [CLS_t, patches_t, CLS_f, patches_f]
        patch_valid = slot_present.repeat_interleave(self.num_patches)
        cls_valid = torch.ones(1, dtype=torch.bool)
        token_valid = torch.cat((cls_valid, patch_valid, cls_valid, patch_valid), dim=0)
        self.register_buffer(
            "token_valid_mask",
            token_valid.view(1, 1, 1, -1),
            persistent=False,
        )

        # Real-valued centered-Hann STFT basis (2 * n_freq_bins, 1, n_fft)
        self.register_buffer(
            "stft_basis",
            _build_real_stft_basis(
                n_fft=self.n_fft,
                win_length=self.patch_size,
                n_freq_bins=self.n_freq_bins,
            ),
            persistent=False,
        )

        self.tokenizer = _DualDomainTokenizer(
            n_channels=self.n_psg_channels,
            patch_size=self.patch_size,
            n_freq_bins=self.n_freq_bins,
            embed_dim=self.embed_dim,
            bias=self.patch_embed_bias,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.fft_cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        if self.use_abs_pos_emb:
            self.pos_embed: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, self.num_patches, self.embed_dim)
            )
            self.cls_token_pos_embed: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, 1, self.embed_dim)
            )
        else:
            self.register_parameter("pos_embed", None)
            self.register_parameter("cls_token_pos_embed", None)

        self.channel_embed = nn.Parameter(
            torch.zeros(1, self.n_psg_channels, self.embed_dim)
        )
        self.token_type_embeddings = nn.Embedding(2, self.embed_dim)
        self.pos_drop = nn.Dropout(self.proj_drop_prob)

        self.time_token_count = 1 + self.n_psg_channels * self.num_patches
        mlp_hidden_dim = max(1, int(round(self.embed_dim * self.mlp_ratio)))
        dpr = [
            self.drop_path_prob * idx / max(self.n_layers - 1, 1)
            for idx in range(self.n_layers)
        ]
        self.blocks = nn.ModuleList(
            [
                _MultiWayStage(
                    dim=self.embed_dim,
                    n_heads=self.n_heads,
                    mlp_hidden_dim=mlp_hidden_dim,
                    time_token_count=self.time_token_count,
                    shared_tf_ffn=(idx >= self.tfffn_start_layer),
                    qkv_bias=self.qkv_bias,
                    use_center_bias=self.use_center_bias,
                    layer_scale_init=self.layer_scale_init,
                    attn_drop=self.attn_drop_prob,
                    proj_drop=self.proj_drop_prob,
                    drop_path=dpr[idx],
                    norm_eps=self.norm_eps,
                    activation=self.activation,
                )
                for idx in range(self.n_layers)
            ]
        )
        self.norm = nn.LayerNorm(self.embed_dim, eps=self.norm_eps)
        self.head_norm = nn.LayerNorm(2 * self.embed_dim, eps=self.head_norm_eps)
        self.head_drop = nn.Dropout(self.drop_prob)
        self.final_layer = nn.Linear(2 * self.embed_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Initialize weights matching ``MultiWayTransformer`` (Xavier conv, trunc_normal)."""
        self.tokenizer.reset_parameters()
        nn.init.trunc_normal_(self.cls_token, std=self.init_std)
        nn.init.trunc_normal_(self.fft_cls_token, std=self.init_std)
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=self.init_std)
        if self.cls_token_pos_embed is not None:
            nn.init.trunc_normal_(self.cls_token_pos_embed, std=self.init_std)
        nn.init.normal_(self.channel_embed, mean=0.0, std=self.init_std)
        nn.init.normal_(self.token_type_embeddings.weight, mean=0.0, std=self.init_std)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=self.init_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for block in self.blocks:
            if block.attn.q_bias is not None:
                nn.init.zeros_(block.attn.q_bias)
            if block.attn.v_bias is not None:
                nn.init.zeros_(block.attn.v_bias)
            block.reset_layer_scale()

    def _compute_stft_log_mag(self, epochs: torch.Tensor) -> torch.Tensor:
        """Compute standardized dB STFT spectrograms ``(N, C_psg, 2 * P, n_freq_bins)``."""
        n_ep, n_ch, n_samples = epochs.shape
        # Center-STFT reflect padding on every epoch/channel: (N * C_psg, 1, L + n_fft)
        half_fft = self.n_fft // 2
        padded = F.pad(
            epochs.reshape(n_ep * n_ch, 1, n_samples),
            (half_fft, half_fft),
            mode="reflect",
        )
        # Real/imag STFT projection via centered-Hann Fourier basis: (N * C_psg, 2 * F, 2 * P + 1)
        basis = self.stft_basis.to(dtype=epochs.dtype, device=epochs.device)
        spec = F.conv1d(padded, basis, stride=self.hop_length)
        # Drop frame 0 (matching spec[:, :F, 1:]) and compute magnitude: (N, C_psg, F, 2 * P)
        spec = spec[..., 1:].reshape(n_ep, n_ch, 2, self.n_freq_bins, -1)
        mag_sq = spec[:, :, 0].square() + spec[:, :, 1].square()
        # Tiny 1e-30 guard inside sqrt avoids 0/0 grad on silent channels while preserving magnitude
        magnitude = torch.sqrt(mag_sq + 1e-30)
        # Convert to decibels and transpose frames before bins: (N, C_psg, 2 * P, F)
        log_mag = (10.0 * torch.log10(magnitude + self.stft_log_eps)).transpose(-2, -1)
        # Per-frame z-score across frequency bins with zero-variance guard on absent channels
        mean = log_mag.mean(dim=-1, keepdim=True)
        centered = log_mag - mean
        var = centered.square().sum(dim=-1, keepdim=True) / max(self.n_freq_bins - 1, 1)
        std = torch.sqrt(var + 1e-30)
        active = var > 1e-20
        safe_std = torch.where(active, std, torch.ones_like(std))
        return torch.where(active, centered / safe_std, torch.zeros_like(log_mag))

    def _encode_epochs(self, epochs: torch.Tensor) -> torch.Tensor:
        """Encode ``(N, C_psg, epoch_samples)`` epochs to ``(N, 2 * embed_dim)``."""
        n_ep = epochs.size(0)
        # Compute standardized STFT log-magnitude spectrograms: (N, C_psg, 2 * P, F)
        fft_in = self._compute_stft_log_mag(epochs)
        # Grouped 1-D waveform and 2-D spectral patch tokens: each (N, C_psg * P, D)
        x_time, x_fft = self.tokenizer(epochs, fft_in)

        # Prepend domain-specific [CLS] tokens: each (N, 1 + C_psg * P, D)
        x_time = torch.cat((self.cls_token.expand(n_ep, -1, -1), x_time), dim=1)
        x_fft = torch.cat((self.fft_cls_token.expand(n_ep, -1, -1), x_fft), dim=1)

        # Add shared patch positional, [CLS] positional, and PSG channel embeddings
        ch_emb = self.channel_embed.repeat_interleave(self.num_patches, dim=1)
        if self.pos_embed is not None and self.cls_token_pos_embed is not None:
            patch_offset = self.pos_embed.repeat(1, self.n_psg_channels, 1) + ch_emb
            x_time = torch.cat(
                (
                    x_time[:, :1] + self.cls_token_pos_embed,
                    x_time[:, 1:] + patch_offset,
                ),
                dim=1,
            )
            x_fft = torch.cat(
                (
                    x_fft[:, :1] + self.cls_token_pos_embed,
                    x_fft[:, 1:] + patch_offset,
                ),
                dim=1,
            )
        else:
            x_time = torch.cat((x_time[:, :1], x_time[:, 1:] + ch_emb), dim=1)
            x_fft = torch.cat((x_fft[:, :1], x_fft[:, 1:] + ch_emb), dim=1)

        # Concatenate streams, apply embedding dropout, and add modality type embeddings
        tokens = self.pos_drop(torch.cat((x_time, x_fft), dim=1))
        type_w = self.token_type_embeddings.weight
        tokens = torch.cat(
            (
                tokens[:, : self.time_token_count] + type_w[0].view(1, 1, -1),
                tokens[:, self.time_token_count :] + type_w[1].view(1, 1, -1),
            ),
            dim=1,
        )

        # Pass through multiway transformer stages with absent-channel key mask
        for block in self.blocks:
            tokens = block(tokens, self.token_valid_mask)
        tokens = self.norm(tokens)

        # Concatenate temporal [CLS] (index 0) and spectral [CLS] (index time_token_count)
        return torch.cat((tokens[:, 0], tokens[:, self.time_token_count]), dim=-1)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Decode single-epoch or multi-epoch PSG recordings with ``SleepGPT``.

        Parameters
        ----------
        x : torch.Tensor
            Input signal of shape ``(batch, n_chans, n_times)`` with
            ``n_times >= epoch_samples``.
        return_features : bool, default=False
            When ``True``, return ``{"features": dual_cls, "cls_token": dual_cls}``
            of width ``2 * embed_dim``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits ``(batch, n_outputs)``, or the dual-``[CLS]`` feature dict
            when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"SleepGPT expects 3-D input (batch, n_chans, n_times), got {x.shape}."
            )
        check_n_chans(x, self.n_chans, "SleepGPT")
        batch_size = x.size(0)
        # Route input channels onto canonical PSG slots: (batch, n_psg_channels, n_times)
        mapped = torch.matmul(self.slot_map.to(dtype=x.dtype, device=x.device), x)
        # Segment into non-overlapping sleep epochs: (batch * n_epochs, n_psg_channels, epoch_samples)
        windows = mapped.unfold(-1, self.epoch_samples, self.epoch_samples)
        n_epochs = windows.size(2)
        epochs = windows.permute(0, 2, 1, 3).reshape(
            batch_size * n_epochs, self.n_psg_channels, self.epoch_samples
        )
        # Encode each epoch into dual [CLS] features and average across epochs: (batch, 2 * D)
        epoch_feats = self._encode_epochs(epochs)
        pooled = epoch_feats.reshape(batch_size, n_epochs, 2 * self.embed_dim).mean(
            dim=1
        )
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": pooled,
                "cls_token": pooled,
            }
            return out
        # Normalized classification readout: (batch, n_outputs)
        return self.final_layer(self.head_drop(self.head_norm(pooled)))


class _DualDomainTokenizer(nn.Module):
    """Channel-grouped 1-D waveform and 2-D STFT patch tokenizers of ``SleepGPT``.

    Shared ``PatchTokenizer`` handles single-stream 1-D waveforms only, whereas
    ``SleepGPT`` pairs per-channel 1-D waveform patches with per-channel
    ``(2, n_freq_bins)`` 2-D spectrogram patches.

    Steps: grouped ``Conv1d`` over ``(N, C, L)`` -> ``(N, C * P, D)`` and grouped
    ``Conv2d`` over ``(N, C, 2 * P, F)`` -> ``(N, C * P, D)``.
    Input shapes: ``time_x (N, C, L)``, ``fft_x (N, C, 2 * P, F)``.
    Output shapes: two tensors of shape ``(N, C * P, embed_dim)``.
    """

    def __init__(
        self,
        n_channels: int,
        patch_size: int,
        n_freq_bins: int,
        embed_dim: int,
        bias: bool,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.embed_dim = embed_dim
        self.proj = nn.Conv1d(
            in_channels=n_channels,
            out_channels=n_channels * embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            groups=n_channels,
            bias=bias,
        )
        self.fft_proj = nn.Conv2d(
            in_channels=n_channels,
            out_channels=n_channels * embed_dim,
            kernel_size=(2, n_freq_bins),
            stride=(2, n_freq_bins),
            groups=n_channels,
            bias=bias,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Xavier-uniform patch-projection init matching ``PatchEmbed``."""
        w_t = self.proj.weight
        nn.init.xavier_uniform_(w_t.view(w_t.size(0), -1))
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)
        w_f = self.fft_proj.weight
        nn.init.xavier_uniform_(w_f.view(w_f.size(0), -1))
        if self.fft_proj.bias is not None:
            nn.init.zeros_(self.fft_proj.bias)

    def forward(
        self, time_x: torch.Tensor, fft_x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_ep = time_x.size(0)
        # Grouped 1-D waveform patches reshaped to (N, C * P, D)
        t_raw = self.proj(time_x)
        n_patches = t_raw.size(-1)
        time_tokens = (
            t_raw.reshape(n_ep, self.n_channels, self.embed_dim, n_patches)
            .permute(0, 1, 3, 2)
            .reshape(n_ep, self.n_channels * n_patches, self.embed_dim)
        )
        # Grouped 2-D spectrogram patches reshaped to (N, C * P, D)
        f_raw = self.fft_proj(fft_x).squeeze(-1)
        fft_tokens = (
            f_raw.reshape(n_ep, self.n_channels, self.embed_dim, n_patches)
            .permute(0, 1, 3, 2)
            .reshape(n_ep, self.n_channels * n_patches, self.embed_dim)
        )
        return time_tokens, fft_tokens


class _MaskedQKVProjector(nn.Module):
    """BEiT-style multi-head self-mixing with zero ``k_bias`` and boolean key mask.

    Shared ``TimmAttention`` neither freezes ``k_bias = 0`` independently of
    ``q_bias``/``v_bias`` nor accepts a boolean absent-channel key mask.

    Steps: ``qkv`` linear with ``[q_bias, 0, v_bias]`` -> split heads ->
    scaled dot-product scores masked on absent PSG keys -> softmax + dropout ->
    value weighted sum -> ``proj`` linear + dropout.
    Input and output shapes: ``(N, seq_len, dim)``.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        qkv_bias: bool,
        attn_drop: float,
        proj_drop: float,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        if qkv_bias:
            self.q_bias: nn.Parameter | None = nn.Parameter(torch.zeros(dim))
            self.v_bias: nn.Parameter | None = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("q_bias", None)
            self.register_parameter("v_bias", None)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape
        # BEiT QKV projection with zero key bias: (N, seq_len, 3 * dim)
        if self.q_bias is not None and self.v_bias is not None:
            k_zero = torch.zeros_like(self.v_bias)
            qkv_bias = torch.cat((self.q_bias, k_zero, self.v_bias), dim=0)
            qkv = F.linear(x, self.qkv.weight, qkv_bias)
        else:
            qkv = self.qkv(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.n_heads, self.head_dim).permute(
            2, 0, 3, 1, 4
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Scaled dot-product scores with absent-channel keys masked out: (N, H, L, L)
        scores = (q * self.scale) @ k.transpose(-2, -1)
        scores = scores.masked_fill(~key_valid_mask, float("-inf"))
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        # Aggregate values and project back to token width: (N, seq_len, dim)
        mixed = (attn @ v).transpose(1, 2).reshape(batch_size, seq_len, dim)
        return self.proj_drop(self.proj(mixed))


class _CenterBiasedExpert(nn.Module):
    """Two-layer token expert with SleepGPT's sequence center-bias ``0.5*x + 0.5*mean(x)``.

    Shared ``TimmMlp`` omits the post-projection sequence-mean mixing term.

    Steps: ``fc1 -> act -> drop -> fc2 -> drop``, followed by
    ``0.5 * x + 0.5 * x.mean(dim=1, keepdim=True)`` when ``use_center_bias``.
    Input and output shapes: ``(N, seq_len, dim)``.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        drop: float,
        use_center_bias: bool,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = activation()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)
        self.use_center_bias = use_center_bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Two-layer non-linear projection with dropout: (N, seq_len, dim)
        x = self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))
        if self.use_center_bias:
            # Mix each token equally with the sequence mean: (N, seq_len, dim)
            x = 0.5 * x + 0.5 * x.mean(dim=1, keepdim=True)
        return x


class _MultiWayStage(nn.Module):
    """Multiway layer-scaled transformer stage routing time, spectral, or joint experts.

    Shared ``PreNormBlock`` has a single unmasked FFN, whereas ``SleepGPT``
    splits tokens across ``mlp_time`` and ``mlp_fft`` before ``tfffn_start_layer``
    and merges them into ``mlp_tf`` thereafter.

    Steps: ``x + drop_path(gamma_1 * attn(norm1(x), mask))`` followed either by
    split ``mlp_time(norm2_time(x_t))`` / ``mlp_fft(norm2_fft(x_f))`` or by
    joint ``mlp_tf(norm2_tf(x))``.
    Input and output shapes: ``(N, 2 * (1 + C_psg * P), dim)``.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        mlp_hidden_dim: int,
        time_token_count: int,
        shared_tf_ffn: bool,
        qkv_bias: bool,
        use_center_bias: bool,
        layer_scale_init: float | None,
        attn_drop: float,
        proj_drop: float,
        drop_path: float,
        norm_eps: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.time_token_count = time_token_count
        self.shared_tf_ffn = shared_tf_ffn
        self.layer_scale_init = layer_scale_init

        self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
        self.attn = _MaskedQKVProjector(
            dim=dim,
            n_heads=n_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        if shared_tf_ffn:
            self.norm2_tf: nn.Module | None = nn.LayerNorm(dim, eps=norm_eps)
            self.mlp_tf: nn.Module | None = _CenterBiasedExpert(
                dim=dim,
                hidden_dim=mlp_hidden_dim,
                drop=proj_drop,
                use_center_bias=use_center_bias,
                activation=activation,
            )
            self.norm2_time: nn.Module | None = None
            self.mlp_time: nn.Module | None = None
            self.norm2_fft: nn.Module | None = None
            self.mlp_fft: nn.Module | None = None
        else:
            self.norm2_tf = None
            self.mlp_tf = None
            self.norm2_time = nn.LayerNorm(dim, eps=norm_eps)
            self.mlp_time = _CenterBiasedExpert(
                dim=dim,
                hidden_dim=mlp_hidden_dim,
                drop=proj_drop,
                use_center_bias=use_center_bias,
                activation=activation,
            )
            self.norm2_fft = nn.LayerNorm(dim, eps=norm_eps)
            self.mlp_fft = _CenterBiasedExpert(
                dim=dim,
                hidden_dim=mlp_hidden_dim,
                drop=proj_drop,
                use_center_bias=use_center_bias,
                activation=activation,
            )

        if layer_scale_init is not None:
            self.gamma_1: nn.Parameter | None = nn.Parameter(
                layer_scale_init * torch.ones(dim)
            )
            self.gamma_2: nn.Parameter | None = nn.Parameter(
                layer_scale_init * torch.ones(dim)
            )
        else:
            self.register_parameter("gamma_1", None)
            self.register_parameter("gamma_2", None)

    def reset_layer_scale(self) -> None:
        """Reset optional layer-scale parameters to ``layer_scale_init``."""
        if self.layer_scale_init is not None:
            if self.gamma_1 is not None:
                nn.init.constant_(self.gamma_1, self.layer_scale_init)
            if self.gamma_2 is not None:
                nn.init.constant_(self.gamma_2, self.layer_scale_init)

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        # Masked multi-head self-attention across joint time + spectral tokens
        attn_out = self.attn(self.norm1(x), key_valid_mask)
        if self.gamma_1 is not None:
            attn_out = self.gamma_1 * attn_out
        x = x + self.drop_path(attn_out)

        # Route through joint TF expert or separate time / spectral experts
        if self.shared_tf_ffn and self.norm2_tf is not None and self.mlp_tf is not None:
            ffn_out = self.mlp_tf(self.norm2_tf(x))
            if self.gamma_2 is not None:
                ffn_out = self.gamma_2 * ffn_out
            return x + self.drop_path(ffn_out)

        assert (
            self.norm2_time is not None
            and self.mlp_time is not None
            and self.norm2_fft is not None
            and self.mlp_fft is not None
        )
        x_time = x[:, : self.time_token_count]
        x_fft = x[:, self.time_token_count :]
        t_out = self.mlp_time(self.norm2_time(x_time))
        f_out = self.mlp_fft(self.norm2_fft(x_fft))
        if self.gamma_2 is not None:
            t_out = self.gamma_2 * t_out
            f_out = self.gamma_2 * f_out
        x_time = x_time + self.drop_path(t_out)
        x_fft = x_fft + self.drop_path(f_out)
        return torch.cat((x_time, x_fft), dim=1)


# Canonical 8-channel PSG montage order of SleepGPT (Huang et al., 2026).
_SLEEPGPT_PSG_CHANNELS: tuple[str, ...] = (
    "C3",
    "C4",
    "EMG",
    "EOG",
    "F3",
    "FPZ",
    "O1",
    "PZ",
)


def _normalize_psg_name(name: str) -> str:
    """Normalize PSG channel labels (e.g. ``'EEG Fpz-Cz'`` -> ``'FPZCZ'``)."""
    cleaned = str(name).upper().replace("EEG:", "").replace("EEG ", "")
    return re.sub(r"[^A-Z0-9]", "", cleaned)


def _build_psg_slot_routing(
    n_chans: int,
    chs_info: list[dict] | None,
    n_psg_channels: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(n_psg_channels, n_chans)`` routing matrix and ``(n_psg_channels,)`` mask."""
    slot_map = torch.zeros(n_psg_channels, n_chans, dtype=torch.float32)
    slot_present = torch.zeros(n_psg_channels, dtype=torch.bool)

    if (
        n_psg_channels == len(_SLEEPGPT_PSG_CHANNELS)
        and isinstance(chs_info, (list, tuple))
        and len(chs_info) >= n_chans
    ):
        norm_names = [
            _normalize_psg_name(ch.get("ch_name", "")) if isinstance(ch, dict) else ""
            for ch in chs_info[:n_chans]
        ]
        matched_any = False
        for slot_idx, target in enumerate(_SLEEPGPT_PSG_CHANNELS):
            matches: list[int] = []
            for src_idx, cand in enumerate(norm_names):
                if not cand:
                    continue
                if target in {"EMG", "EOG"}:
                    if target in cand:
                        matches.append(src_idx)
                elif (
                    cand == target
                    or cand.startswith(target + "A")
                    or cand.startswith(target + "M")
                    or cand.startswith(target + "CZ")
                ):
                    matches.append(src_idx)
            if matches:
                slot_map[slot_idx, matches[0]] = 1.0
                slot_present[slot_idx] = True
                matched_any = True
        if matched_any:
            return slot_map, slot_present

    # Deterministic fallback when chs_info lacks canonical PSG names
    if n_chans <= n_psg_channels:
        for idx in range(n_chans):
            slot_map[idx, idx] = 1.0
            slot_present[idx] = True
    else:
        for src_idx in range(n_chans):
            slot_idx = (src_idx * n_psg_channels) // n_chans
            slot_map[slot_idx, src_idx] += 1.0
        counts = slot_map.sum(dim=1, keepdim=True).clamp_min(1.0)
        slot_map = slot_map / counts
        slot_present.fill_(True)
    return slot_map, slot_present


def _build_real_stft_basis(
    n_fft: int,
    win_length: int,
    n_freq_bins: int,
) -> torch.Tensor:
    """Build ``(2 * n_freq_bins, 1, n_fft)`` centered-Hann real/imag STFT basis.

    Matches ``torch.stft(..., n_fft=n_fft, win_length=win_length,
    window=torch.hann_window(win_length), center=True, return_complex=False)``
    over the first ``n_freq_bins`` frequencies without complex ops.
    """
    window = torch.hann_window(win_length, periodic=True, dtype=torch.float64)
    pad_left = (n_fft - win_length) // 2
    pad_right = n_fft - win_length - pad_left
    centered_win = F.pad(window, (pad_left, pad_right))

    n = torch.arange(n_fft, dtype=torch.float64).unsqueeze(0)
    k = torch.arange(n_freq_bins, dtype=torch.float64).unsqueeze(1)
    angles = 2.0 * math.pi * k * n / float(n_fft)
    real_kernels = centered_win.unsqueeze(0) * torch.cos(angles)
    imag_kernels = -centered_win.unsqueeze(0) * torch.sin(angles)
    basis = torch.cat((real_kernels, imag_kernels), dim=0).unsqueeze(1)
    return basis.to(dtype=torch.float32)
