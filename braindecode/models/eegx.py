# Authors: Navid Mohammadi Foumani and the EEG-X authors (original model)
#          Braindecode developers (independent implementation)
# License: BSD-3-Clause
# Reference architecture: Emotiv/EEG-X v2 (eegx_hybrid_v2, NeurIPS 2026);
# upstream checkpoints are research and academic use only.
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from mne.channels import make_standard_montage
from torch import nn

from braindecode.functional import (
    check_n_chans,
    scaled_dot_product_attention,
    sinusoidal_positional_encoding,
    spectral_input,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import resolve_channel_indices
from braindecode.modules import FeedForwardBlock
from braindecode.modules.channels import _ALIASES
from braindecode.modules.layers import RMSNorm
from braindecode.util import resolve_montage_name


class EEGX(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""EEG-X from Mohammadi Foumani et al. (2025/2026) [eegx]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer`

    .. figure:: ../_static/model/eegx_arch.png
       :align: center
       :alt: EEG-X architecture
       :width: 1000px

       Overview of EEG-X: location-based channel and time-spectral patch
       embeddings, masked-token Transformer pretraining on artifact-cleaned
       EEG, and the Dictionary-based Convolution Transformation (DiCT)
       feature-space objective (this class implements the downstream encoder
       and classifier). Reproduced from Fig. 1 of [eegx]_ (CC BY-NC-SA 4.0).

    .. versionadded:: 2.2

    The downstream hybrid encoder and classifier from the NeurIPS 2026 EEG-X
    architecture (``eegx_hybrid_v2``, default ``d8w64``) [eegx]_ [eegx_v2]_.
    Inputs are expected at 128 Hz after a 0.5–45 Hz zero-phase Hamming FIR
    bandpass filter, per-recording per-channel z-score normalization clipped to
    ``[-15, 15]``, and no per-window normalization.

    .. rubric:: Architecture Overview

    With ``C`` electrodes, ``T`` samples, patch length ``L``, hop ``S``
    and embedding width ``D``, each channel is segmented into
    ``P = 1 + (T - L) // S`` patches
    :math:`t_{c,i} = x_c[(i-1)S : (i-1)S + L]` arranged in time-major,
    channel-minor order ``(B, P * C, D)``:

    .. code-block:: text

       EEG (B, C, T) -> patches (B, P, C, L)
       -> raw linear + Hann-windowed ortho rFFT linear + 3D spatial + temporal
       -> RMSNorm -> tokens (B, P * C, D)
       -> 8x RMSNorm + Q/K-RMSNorm transformer blocks -> mean (B, D)
       -> RMSNorm -> Dropout -> Linear -> logits (B, n_outputs)

    .. rubric:: Macro Components

    - ``EEGX.tokenizer`` **Hybrid time-spectral and positional embedding**

      *Operations.* Projects each raw patch :math:`t_{c,i}` and its
      Hann-windowed orthonormal one-sided magnitude spectrum
      :math:`|\mathrm{rFFT}(t_{c,i} \odot h_L, \mathrm{ortho})|`, sums both
      with 3D spatial and sinusoidal temporal embeddings, and applies
      :class:`~braindecode.modules.RMSNorm`:

      .. math::

         e_{c,i} = \mathrm{RMSNorm}\!\left(
             W_{\mathrm{raw}}\,t_{c,i}
             + W_{\mathrm{freq}}\,\big|\mathrm{rFFT}(t_{c,i} \odot h_L, \mathrm{ortho})\big|
             + p^{\mathrm{spatial}}_c + p^{\mathrm{temp}}_i
         \right).

      *Role.* Combines time-domain waveform structure and frequency-domain
      energy in one device-agnostic token per electrode and patch.

    - ``EEGX.encoder`` **Context encoder**

      *Operations.* Stacks ``n_layers`` post-residual transformer blocks using
      parameter-free per-head RMSNorm on queries and keys before scaled
      dot-product attention, a GELU feed-forward network, and
      :class:`~braindecode.modules.RMSNorm` after each scaled residual update
      (learned scalar :math:`a` initialized to ``residual_scale``,
      :math:`10^{-8}`):

      .. math::

         h \leftarrow \mathrm{RMSNorm}\!\left(
             h + \mathrm{Dropout}\!\left(a \cdot f(h)\right)
         \right).

      *Role.* Contextualizes every token across all electrodes and patches in
      the window.

    - ``EEGX.final_layer`` **Classification head**

      *Operations.* Applies ``RMSNorm -> Dropout -> Linear`` to the
      mean-pooled encoder representation ``(B, D)``. *Role.* Predicts class
      logits per EEG window.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Vaswani sinusoidal positional encoding
      (base ``temporal_freq_base=10000.0``) indexing patches from zero.
    - **Spatial.** Uses normalized 3D scalp coordinates from MNE's
      ``standard_1005`` montage (centered and divided by maximum head radius
      in float64). With :math:`K = \lfloor D / 6 \rfloor` log-spaced
      frequencies :math:`\omega_k = b^{-k / (K - 1)}`
      (``spatial_freq_base=5.0``), each site :math:`\tilde{\mathbf{r}}_c` is
      encoded as frequency-major ``(x, y, z)`` sine/cosine pairs scaled by
      :math:`1 / \sqrt{3 K}` and zero-padded by ``D % 6``. Named ``chs_info``
      inputs resolve any distinct subset or permutation of standard 10-05
      electrodes (including legacy aliases ``T3/T4/T5/T6``).
    - **Spectral.** Periodic Hann-windowed orthonormal one-sided Fourier
      magnitudes (``L // 2 + 1`` bins) of each patch, summed with the raw
      patch projection. Trailing samples outside a full patch are unused.

    .. rubric:: Additional Mechanisms

    - **Feature extraction.** ``model(x, return_features=True)`` exposes the
      time-major contextualized tokens in ``features`` and their mean in
      ``embedding`` for a downstream linear probe. Build with
      ``n_outputs=None`` to use the encoder alone, and attach a classifier
      with ``reset_head(n_outputs)``.
    - **Pretraining objective (paper / v2).** In [eegx]_ and [eegx_v2]_, EEG-X
      is pretrained without an EMA teacher via asymmetric masked autoencoding
      (75% token masking, visible-only encoder, 1-layer cross-attention
      predictor, and 4-layer decoder) using masked-patch MSE plus the
      SoftDiCT random dilated-convolution dictionary loss (kernel sizes
      ``{9, 15}``, dilations ``{1, 2, 4, 8, 16}``, ``G = 8`` groups,
      ``K = 32`` unit-L2 zero-mean kernels per group, temperature
      :math:`\tau = 1.0`):

      .. math::

         \mathcal{L} = \mathcal{L}_{\mathrm{raw\_mse}} + \mathcal{L}_{\mathrm{SoftDiCT}},
         \qquad
         \mathcal{L}_{\mathrm{SoftDiCT}} = \mathrm{MSE}\!\left(
             \mathbf{F}(\hat{\mathbf{X}}),\,
             \mathrm{stopgrad}(\mathbf{F}(\mathbf{X}_{\mathrm{target}}))
         \right).

      The paper describes rASR-cleaned targets, whereas the released v2 code
      reconstructs the processed input directly. Scaling configurations in
      [eegx_v2]_ are ``d8w64`` (default), ``d8w128``, ``d8w256``, and
      ``d8w512`` (``embed_dim`` 64 to 512 with ``hidden_dim = 4 * embed_dim``).
      This class implements the downstream encoder and classifier only (not
      the pretraining predictor, decoder, or SoftDiCT loss).
    - **Equivalence notes.** Matches ``Emotiv/EEG-X`` v2 ``EEGXEncoder`` and
      ``Classifier`` [eegx_v2]_; the spatial coordinate bank uses MNE's
      ``standard_1005`` montage (343 sites) rather than the repository's
      bundled 400-site ``senloc.json`` file (which adds BioSemi/EGI sites and
      shifts the normalization center/radius slightly).

    .. rubric:: Pretrained Weights

    Open **BSD-3-Clause** pretrained ``d8w64`` encoder weights (independently
    retrained from scratch on the TUH Abnormal ``train`` split with ``eval``
    strictly held out) are hosted on the Hugging Face Hub [eegx_hub]_ and can
    be loaded directly via ``EEGX.from_pretrained("braindecode/EEGX")``.
    Emotiv's upstream checkpoints [eegx_v2]_ remain governed by Emotiv's
    research-and-academic-use terms.

    Parameters
    ----------
    patch_size : int, default=32
        Samples in each time/spectral patch (0.25 s at 128 Hz; upstream
        ``patch_size=32``).
    patch_stride : int or None, default=None
        Samples between successive patches. Defaults to ``patch_size``
        (non-overlapping patches, matching [eegx_v2]_).
    embed_dim : int, default=64
        Token width (upstream ``width``; 64, 128, 256 or 512 in [eegx_v2]_),
        at least 6, even, and divisible by ``n_heads``.
    n_layers : int, default=8
        Context encoder depth (upstream ``depth``).
    n_heads : int, default=8
        Attention heads per layer (upstream ``heads``).
    hidden_dim : int or None, default=None
        Feed-forward hidden width (upstream ``width * 4``). Defaults to
        ``4 * embed_dim``.
    drop_prob : float, default=0.1
        Dropout on attention weights, feed-forward outputs, residual updates
        and the classification head (upstream ``dropout``).
    activation : type of nn.Module, default=nn.GELU
        Feed-forward activation.
    residual_scale : float, default=1e-8
        Initial value of each learned residual multiplier (upstream
        ``SublayerConnection.a``).
    rms_norm_eps : float, default=1e-6
        Epsilon for every :class:`~braindecode.modules.RMSNorm` and Q/K
        RMSNorm (upstream ``1e-6``).
    spatial_freq_base : float, default=5.0
        Base of the log-spaced 3D spatial positional frequencies.
    temporal_freq_base : float, default=10000.0
        Base of the sinusoidal temporal positional encoding.
    montage : {'epoc', 'tuh', 'bci'} or None, default=None
        Default electrode ordering when ``chs_info`` is not provided. By
        default, 19 channels select TUH, 22 select BCI IV-2a, and other
        counts select EPOC (``AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4``).
        Pass ``chs_info`` for any other 10-05 montage, subset or permutation.
    channel_strategy : str, default="native"
        How to map another input montage onto the selected calibration.
    channel_strategy_kwargs : dict or None, default=None
        Options for :class:`~braindecode.modules.ChannelLayer`.

    References
    ----------
    .. [eegx] N. Mohammadi Foumani, S. Ghane, N. Nguyen, M. Salehi, G. I. Webb
       and G. Mackellar. EEG-X: Toward Device-Agnostic and Noise-Robust
       Foundation Models for EEG. https://arxiv.org/abs/2511.08861
    .. [eegx_hub] Braindecode. EEG-X Hugging Face Hub repository.
       https://huggingface.co/braindecode/EEGX
    .. [eegx_v2] Emotiv. EEG-X v2 hybrid reference implementation (NeurIPS 2026).
       https://github.com/Emotiv/EEG-X
    """

    #: Acquisition order of the 14-channel Emotiv EPOC headset.
    EPOC_CHANNELS = tuple("AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4".split())
    __jit_ignored_attributes__ = [
        *EEGModuleMixin.__jit_ignored_attributes__,
        "_channel_target",
    ]
    _time_axis = "free"
    _channel_axis = "fixed"

    def __init__(
        self,
        # Braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model-specific parameters
        patch_size: int = 32,
        patch_stride: int | None = None,
        embed_dim: int = 64,
        n_layers: int = 8,
        n_heads: int = 8,
        hidden_dim: int | None = None,
        drop_prob: float = 0.1,
        activation: type[nn.Module] = nn.GELU,
        residual_scale: float = 1e-8,
        rms_norm_eps: float = 1e-6,
        spatial_freq_base: float = 5.0,
        temporal_freq_base: float = 10000.0,
        montage: str | None = None,
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
    ) -> None:
        count = len(chs_info) if chs_info is not None else n_chans
        if montage is None:
            montage = {19: "tuh", 22: "bci"}.get(count, "epoc")
        if montage not in _MONTAGES:
            raise ValueError(
                f"montage must be one of {tuple(_MONTAGES)}, got {montage!r}"
            )
        self._channel_target = _MONTAGES[montage]
        if count is None:
            n_chans = len(self._channel_target)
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
        self._update_init_kwargs(montage=montage)

        resolved_stride = patch_size if patch_stride is None else patch_stride
        resolved_hidden_dim = 4 * embed_dim if hidden_dim is None else hidden_dim
        for name, value in (
            ("patch_size", patch_size),
            ("patch_stride", resolved_stride),
            ("n_layers", n_layers),
            ("embed_dim", embed_dim),
            ("hidden_dim", resolved_hidden_dim),
            ("n_heads", n_heads),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if embed_dim < 6 or embed_dim % 2 or embed_dim % n_heads:
            raise ValueError(
                f"embed_dim={embed_dim} must be >= 6, even, and divisible by n_heads={n_heads}"
            )
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}"
            )
        if not 0 <= drop_prob <= 1:
            raise ValueError(f"drop_prob must be between 0 and 1, got {drop_prob}")
        if not math.isfinite(residual_scale):
            raise ValueError(f"residual_scale must be finite, got {residual_scale}")
        for name, value in (
            ("rms_norm_eps", rms_norm_eps),
            ("spatial_freq_base", spatial_freq_base),
            ("temporal_freq_base", temporal_freq_base),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}")
        self._min_n_times = patch_size
        self._check_declared_n_times()

        self.tokenizer = _HybridTokenizer(
            patch_size,
            resolved_stride,
            embed_dim,
            _calibration_indices(montage, self._chs_info, self.n_chans),
            rms_norm_eps,
            spatial_freq_base,
            temporal_freq_base,
        )
        self.encoder = nn.Sequential(
            *[
                _ContextLayer(
                    embed_dim,
                    n_heads,
                    resolved_hidden_dim,
                    drop_prob,
                    activation,
                    residual_scale,
                    rms_norm_eps,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_layer = nn.Sequential(
            RMSNorm(embed_dim, eps=rms_norm_eps),
            nn.Dropout(drop_prob),
            nn.Linear(embed_dim, self.n_outputs),
        )

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Return class logits or time-major tokens and their pooled embedding."""
        tokens = self.tokenizer(x)  # (batch, patches * channels, embed_dim)
        tokens = self.encoder(tokens)  # (batch, patches * channels, embed_dim)
        embedding = tokens.mean(dim=1)  # (batch, embed_dim)
        if return_features:
            return {"features": tokens, "embedding": embedding, "cls_token": None}
        return self.final_layer(embedding)  # (batch, n_outputs)


class _HybridTokenizer(nn.Module):
    """Embed raw + Hann-windowed rFFT patches of (B, C, T) as (B, P*C, D) tokens."""

    __constants__ = ["channel_indices"]

    def __init__(
        self,
        patch_size: int,
        stride: int,
        dim: int,
        channel_indices: tuple[int, ...],
        rms_norm_eps: float,
        spatial_freq_base: float,
        temporal_freq_base: float,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.embed_dim = dim
        self.channel_indices = channel_indices
        self.temporal_freq_base = temporal_freq_base
        self.register_buffer("stft_window", torch.hann_window(patch_size).clone())
        self.register_buffer(
            "spatial_encoding", _spatial_encoding(dim, spatial_freq_base)
        )
        self.raw_projection = nn.Linear(patch_size, dim)
        self.spectral_projection = nn.Linear(patch_size // 2 + 1, dim)
        self.norm = RMSNorm(dim, eps=rms_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("EEGX expects (batch, channels, time)")
        check_n_chans(x, len(self.channel_indices), "EEGX")
        # Extract sliding patches: (batch, channels, patches, patch_size).
        # Use reshape for the default non-overlapping case (avoids HPU lazy-mode
        # aten::unfold view-fallback warnings while staying bit-identical).
        if self.stride == self.patch_size:
            n_patches = x.size(-1) // self.patch_size
            patches = (
                x.narrow(-1, 0, n_patches * self.patch_size)
                .contiguous()
                .view(x.size(0), x.size(1), n_patches, self.patch_size)
            )
        else:
            patches = x.unfold(-1, self.patch_size, self.stride)
        # unfold/view yields at least one patch. Keep this bound visible to torch.export.
        patches = patches.narrow(2, 0, max(1, patches.size(2)))
        # Reorder to time-major, channel-minor: (batch, patches, channels, patch_size).
        patches = patches.permute(0, 2, 1, 3)
        batch, n_patches, n_chans, _ = patches.shape
        # Raw time-domain patch projection: (batch, patches, channels, embed_dim).
        raw_tokens = self.raw_projection(patches)
        # Periodic Hann-windowed ortho FFT (spectral_input handles HPU/bf16; 2D fft exports on torch 2.6).
        spec_in = spectral_input(patches)
        window = self.stft_window.to(device=spec_in.device, dtype=spec_in.dtype)
        rows = (spec_in * window).contiguous().flatten().view(-1, self.patch_size)
        spectrum = torch.fft.fft(
            rows.to(torch.promote_types(rows.dtype, torch.complex64)),
            norm="ortho",
        )
        magnitude = (
            spectrum[:, : self.patch_size // 2 + 1]
            .abs()
            .to(x)
            .view(batch, n_patches, n_chans, self.patch_size // 2 + 1)
        )
        # Spectral magnitude projection: (batch, patches, channels, embed_dim).
        spec_tokens = self.spectral_projection(magnitude)
        # Broadcast 3D spatial (C, D) and sinusoidal temporal (P, D) positions.
        spatial = self.spatial_encoding[list(self.channel_indices)].to(x.dtype)
        temporal = sinusoidal_positional_encoding(
            n_patches,
            self.embed_dim,
            base=self.temporal_freq_base,
            device=x.device,
            dtype=x.dtype,
        )
        # Sum raw, spectral and positional embeddings: (batch, patches * channels, D).
        tokens = (
            raw_tokens
            + spec_tokens
            + spatial.unsqueeze(0).unsqueeze(0)
            + temporal.unsqueeze(0).unsqueeze(2)
        ).reshape(batch, n_patches * n_chans, self.embed_dim)
        return self.norm(tokens)  # (batch, patches * channels, embed_dim)


class _ContextLayer(nn.Module):
    """Post-RMSNorm block with Q/K RMSNorm and learned residual scalars.

    Maps ``(batch, tokens, embed_dim)`` to ``(batch, tokens, embed_dim)``.
    Shared ``PostNormTransformerBlock`` has neither Q/K RMSNorm nor the
    per-sublayer learned scalar multiplier initialized to ``1e-8``.
    """

    residual_scale = 1e-8  # for models pickled before the attribute existed

    def __init__(
        self,
        dim: int,
        n_heads: int,
        hidden_dim: int,
        drop_prob: float,
        activation: type[nn.Module],
        residual_scale: float,
        rms_norm_eps: float,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.rms_norm_eps = rms_norm_eps
        self.qkv = nn.Linear(dim, 3 * dim)
        self.projection = nn.Linear(dim, dim)
        self.ffn = FeedForwardBlock(
            dim,
            expansion=1,
            hidden_features=hidden_dim,
            activation=activation,
            drop_p=0.0,
            output_drop_p=drop_prob,
        )
        self.attn_norm = RMSNorm(dim, eps=rms_norm_eps)
        self.ffn_norm = RMSNorm(dim, eps=rms_norm_eps)
        self.attn_drop = nn.Dropout(drop_prob)
        self.residual_drop = nn.Dropout(drop_prob)
        self.attn_scale = nn.Parameter(torch.tensor(float(residual_scale)))
        self.ffn_scale = nn.Parameter(torch.tensor(float(residual_scale)))
        self.residual_scale = float(residual_scale)

    def reset_parameters(self) -> None:
        """Set both residual scales to ``residual_scale``."""
        nn.init.constant_(self.attn_scale, self.residual_scale)
        nn.init.constant_(self.ffn_scale, self.residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        # Project and split Q, K, V: each (batch, n_heads, tokens, head_dim).
        q, k, v = (
            self.qkv(x)
            .reshape(batch, tokens, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        # Parameter-free Q/K RMSNorm per head in at least float32 before SDPA.
        norm_dtype = torch.promote_types(q.dtype, torch.float32)
        q = F.rms_norm(q.to(norm_dtype), (self.head_dim,), None, self.rms_norm_eps).to(
            q.dtype
        )
        k = F.rms_norm(k.to(norm_dtype), (self.head_dim,), None, self.rms_norm_eps).to(
            k.dtype
        )
        # Scaled dot-product attention: (batch, n_heads, tokens, head_dim).
        attended = scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop.p if self.training else 0.0,
        )
        # Merge heads and project: (batch, tokens, embed_dim).
        attn_out = self.projection(attended.transpose(1, 2).reshape(batch, tokens, dim))
        # Scaled post-RMSNorm attention residual: (batch, tokens, embed_dim).
        x = self.attn_norm(x + self.residual_drop(self.attn_scale * attn_out))
        # Scaled post-RMSNorm feed-forward residual: (batch, tokens, embed_dim).
        return self.ffn_norm(x + self.residual_drop(self.ffn_scale * self.ffn(x)))


@lru_cache(maxsize=1)
def _standard_1005_bank() -> tuple[tuple[str, ...], np.ndarray]:
    """Load MNE standard_1005 names and unit-sphere-normalized 3D coordinates."""
    ch_pos = make_standard_montage(
        resolve_montage_name("standard_1005")
    ).get_positions()["ch_pos"]
    names = tuple(ch_pos.keys())
    positions = np.asarray([ch_pos[name] for name in names], dtype=np.float64)
    center = positions.mean(axis=0)
    radius = float(np.linalg.norm(positions - center, axis=-1).max())
    return names, (positions - center) / radius


def _calibration_indices(
    montage: str, chs_info: list[dict] | None, n_chans: int
) -> tuple[int, ...]:
    """Map input channels to indices in the 3D standard_1005 coordinate bank."""
    bank_names, _ = _standard_1005_bank()
    if chs_info is None:
        names = _MONTAGES[montage]
        if n_chans != len(names):
            raise ValueError(
                f"Got {n_chans} channels for the {len(names)}-channel {montage} "
                "montage. Provide chs_info for a subset."
            )
        channels = [{"ch_name": n} for n in names]
    else:
        input_names = (ch.get("ch_name", "") for ch in chs_info)
        channels = [{"ch_name": _ALIASES.get(n.lower(), n)} for n in input_names]
    indices = resolve_channel_indices(channels, bank_names)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError(
            "Each channel name must identify a distinct standard_1005 electrode."
        )
    return tuple(indices)


def _spatial_encoding(dim: int, freq_base: float) -> torch.Tensor:
    """Encode normalized 3D XYZ coordinates with frequency-major sin/cos pairs."""
    _, normalized = _standard_1005_bank()
    k = dim // 6
    frequencies = freq_base ** (-torch.linspace(0.0, 1.0, k, dtype=torch.float64))
    coords = torch.as_tensor(normalized, dtype=torch.float64)
    phases = coords.unsqueeze(-2) * frequencies[:, None]  # (N, K, 3)
    features = torch.stack((phases.sin(), phases.cos()), dim=-1).flatten(-3)
    encoded = F.pad(features / math.sqrt(3 * k), (0, dim - 6 * k))
    return encoded.to(torch.float32)


# Signals in each default unnamed montage are supplied in acquisition order.
_MONTAGES = {
    "epoc": EEGX.EPOC_CHANNELS,
    "tuh": "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fz Cz Pz".split(),
    "bci": "Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 P1 Pz P2 POz".split(),
}
