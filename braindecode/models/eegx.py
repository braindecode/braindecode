# Authors: Navid Mohammadi Foumani and the EEG-X authors (original model)
#          Braindecode developers (independent implementation)
# License: BSD-3-Clause
# Upstream checkpoints: Emotiv/EEG-X at be72d069, research and academic use.
from __future__ import annotations

import math

import numpy as np
import torch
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


class EEGX(EEGModuleMixin, nn.Module, license="other"):
    r"""EEG-X from Mohammadi Foumani et al. (2026) [eegx]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2

    The downstream encoder and classifier from Emotiv's four-layer checkpoint
    release [eegx_code]_. For its STEW classifier, apply Emotiv's
    ``emotiv_clean`` filter [eegx_filter]_ to each continuous 128 Hz recording
    in microvolts, then take 256-sample windows every 64 samples.

    .. rubric:: Architecture Overview

    With ``C`` electrodes, ``T`` samples, patch length ``L``, hop ``S``
    and embedding width ``D``, the number of full patches per electrode is
    ``P = 1 + (T - L) // S``.

    .. code-block:: text

       EEG (B, C, T) -> FFT magnitudes (B, C, P, L // 2 + 1)
       -> projected, positioned patches (B, C, P, D)
       -> encoder tokens (B, C * P, D) -> mean (B, D) -> logits (B, n_outputs)

    .. rubric:: Macro Components

    - ``EEGX.tokenizer`` **Spectral and positional embedding**

      *Operations.* A linear projection and layer normalization map each
      one-sided magnitude spectrum to a token. Add scalp and time embeddings
      and normalize the sum. *Role.* The same spectral filters serve every
      electrode and patch, whose positions distinguish them.

    - ``EEGX.encoder`` **Context encoder**

      *Operations.* Apply self-attention and a feed-forward network, each
      with a learned scalar, dropout and post-residual normalization. *Role.* A token
      can draw on any electrode at any patch position in the window.

    - ``EEGX.final_layer`` **Classification head**

      *Operations.* Average the contextualized tokens and apply a linear
      layer. *Role.* Predict one set of class logits per EEG window.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Positions count patches from zero within each electrode.
    - **Spatial.** The release pairs coordinate rows with electrodes in acquisition
      order. For TUH the table includes the P5 and P6 sites. Named inputs keep
      the trained pairing when electrodes are reordered or selected.
    - **Spectral.** Inputs are unnormalized one-sided Fourier magnitudes of
      rectangular patches. Trailing samples outside a full patch are unused.

    .. rubric:: Additional Mechanisms

    ``model(x, return_features=True)`` exposes the contextualized tokens in
    ``features`` and their mean in ``embedding`` for a downstream probe.
    Build with ``n_outputs=None`` to use the encoder alone. Attach a classifier
    with ``reset_head(n_outputs)``.

    .. rubric:: Pretrained Weights

    Emotiv releases trained classifiers for STEW, DREAMER and TUEV, and a
    TUAB encoder for transfer learning [eegx_code]_. The Braindecode converter
    is on the Hugging Face Hub [eegx_hub]_. Emotiv specifies research and
    academic use for the weights.
    This implementation covers supervised fine-tuning and feature extraction.
    The subsequent eight-layer release has a different tokenizer and encoder.

    Parameters
    ----------
    patch_size : int, default=128
        Samples in each Fourier transform (upstream ``patch_size``).
    patch_stride : int, default=32
        Samples between successive patches (upstream ``patch_stride``).
    embed_dim : int, default=16
        Token width (upstream ``emb_size``), divisible by four and by ``n_heads``.
    n_layers : int, default=4
        Context encoder depth (upstream ``layers``).
    n_heads : int, default=8
        Attention heads per layer (upstream ``num_heads``).
    hidden_dim : int, default=256
        Feed-forward hidden width (upstream ``dim_ff``).
    drop_prob : float, default=0.1
        Dropout on attention weights, feed-forward outputs and residual updates.
    activation : type of nn.Module, default=nn.GELU
        Feed-forward activation.
    residual_scale : float, default=1e-8
        Initial value of each learned residual multiplier.
    montage : {'epoc', 'tuh', 'bci'} or None, default=None
        Electrode calibration. By default, 19 channels select TUH, 22 select
        BCI IV-2a, and other counts select EPOC. An unnamed input must contain
        the full montage in acquisition order. For EPOC this is
        ``AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4``.
        Pass ``chs_info`` for a permutation or subset and select its montage
        explicitly when the channel count would select a different one.
    channel_strategy : str, default="native"
        How to map another input montage onto the selected calibration.
    channel_strategy_kwargs : dict or None, default=None
        Options for :class:`~braindecode.modules.ChannelLayer`.

    References
    ----------
    .. [eegx] N. Mohammadi Foumani, S. Ghane, N. Nguyen, M. Salehi, G. I. Webb
       and G. Mackellar. EEG-X: Toward Device-Agnostic and Noise-Robust
       Foundation Models for EEG. https://arxiv.org/abs/2511.08861
    .. [eegx_hub] Braindecode. EEG-X checkpoint converter.
       https://huggingface.co/braindecode/EEGX
    .. [eegx_filter] Emotiv. Preprocessing used in the STEW replay.
       https://github.com/Emotiv/EEG-X/blob/7d00629/datasets/data_preparation/filtering.py
    .. [eegx_code] Emotiv. EEG-X reference implementation and checkpoints.
       https://github.com/Emotiv/EEG-X/tree/be72d069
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
        n_outputs=None,
        n_chans=None,
        chs_info=None,
        n_times=None,
        input_window_seconds=None,
        sfreq=None,
        *,
        # Model-specific parameters
        patch_size: int = 128,
        patch_stride: int = 32,
        embed_dim: int = 16,
        n_layers: int = 4,
        n_heads: int = 8,
        hidden_dim: int = 256,
        drop_prob: float = 0.1,
        activation: type[nn.Module] = nn.GELU,
        residual_scale: float = 1e-8,
        montage: str | None = None,
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
    ):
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

        for name, value in (
            ("patch_size", patch_size),
            ("patch_stride", patch_stride),
            ("n_layers", n_layers),
            ("hidden_dim", hidden_dim),
            ("embed_dim", embed_dim),
            ("n_heads", n_heads),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if embed_dim % 4 or embed_dim % n_heads:
            raise ValueError(
                f"embed_dim={embed_dim} must be divisible by four and n_heads={n_heads}"
            )
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}"
            )
        if not 0 <= drop_prob <= 1:
            raise ValueError(f"drop_prob must be between 0 and 1, got {drop_prob}")
        if not math.isfinite(residual_scale):
            raise ValueError(f"residual_scale must be finite, got {residual_scale}")
        self._min_n_times = patch_size
        self._check_declared_n_times()

        self.tokenizer = _SpectralTokenizer(
            patch_size,
            patch_stride,
            embed_dim,
            _calibration_indices(montage, self._chs_info, self.n_chans),
        )
        self.encoder = nn.Sequential(
            *[
                _ContextLayer(
                    embed_dim,
                    n_heads,
                    hidden_dim,
                    drop_prob,
                    activation,
                    residual_scale,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Return class logits or channel-major tokens and their pooled embedding."""
        tokens = self.tokenizer(x)  # (batch, channels * patches, embed_dim)
        tokens = self.encoder(tokens)
        embedding = tokens.mean(dim=1)
        if return_features:
            return {"features": tokens, "embedding": embedding, "cls_token": None}
        return self.final_layer(embedding)


class _SpectralTokenizer(nn.Module):
    """Embed overlapping spectra of (B, C, T) as positioned (B, C*P, D) tokens."""

    __constants__ = ["channel_indices"]

    def __init__(self, patch_size, stride, dim, channel_indices):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.channel_indices = channel_indices
        self.register_buffer("spatial_encoding", _spatial_encoding(dim))
        self.projection = nn.Linear(patch_size // 2 + 1, dim)
        self.patch_norm = nn.LayerNorm(dim)
        self.position_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("EEGX expects (batch, channels, time)")
        check_n_chans(x, len(self.channel_indices), "EEGX")
        patches = spectral_input(x).unfold(-1, self.patch_size, self.stride)
        # unfold yields at least one patch. Keep this bound visible to torch.export.
        patches = patches.narrow(2, 0, max(1, patches.size(2)))
        rows = patches.contiguous().flatten().view(-1, self.patch_size)
        # PyTorch 2.6 can export a batched complex FFT with a variable number of rows.
        spectrum = torch.fft.fft(
            rows.to(torch.promote_types(rows.dtype, torch.complex64))
        )
        magnitude = spectrum[:, : self.patch_size // 2 + 1].abs().to(x)
        # Restore (batch, channels, patches, dim) to broadcast the two positions.
        tokens = self.patch_norm(self.projection(magnitude)).unflatten(
            0, patches.shape[:-1]
        )
        spatial = self.spatial_encoding[list(self.channel_indices)]
        temporal = sinusoidal_positional_encoding(
            tokens.size(2),
            tokens.size(3),
            tokens.device,
            torch.promote_types(tokens.dtype, torch.float32),
        )
        tokens = self.position_norm(
            tokens + spatial[:, None].to(tokens) + temporal.to(tokens)
        )
        rows = tokens.flatten().view(-1, tokens.size(-1))
        return rows.unflatten(0, (x.size(0), -1))


class _ContextLayer(nn.Module):
    """EEG-X post-norm residuals with one learned scalar per branch.

    Input and output are (B, N, D). Only attention mixes tokens within
    each recording. Linear projections run on rows for variable-length export.
    """

    def __init__(self, dim, n_heads, hidden_dim, drop_prob, activation, residual_scale):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.projection = nn.Linear(dim, dim)
        self.ffn = FeedForwardBlock(
            dim,
            expansion=1,
            drop_p=0.0,
            activation=activation,
            hidden_features=hidden_dim,
            output_drop_p=drop_prob,
        )
        self.dropout = nn.Dropout(drop_prob)
        self.attn_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.residual_scale = residual_scale
        self.attn_scale = nn.Parameter(torch.empty(()))
        self.ffn_scale = nn.Parameter(torch.empty(()))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.attn_scale, self.residual_scale)
        nn.init.constant_(self.ffn_scale, self.residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, dim = x.shape
        rows = x.flatten().view(-1, dim)
        # Group Q, K and V by recording and head: each is (B, heads, N, head_dim).
        qkv = self.qkv(rows).unflatten(1, (3, self.n_heads, self.head_dim))
        q, k, v = qkv.unflatten(0, (batch_size, -1)).permute(2, 0, 3, 1, 4).unbind(0)
        mixed = scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout.p if self.training else 0.0
        )
        # Rejoin heads into token rows for the two scaled residual updates.
        mixed = mixed.transpose(1, 2).contiguous().flatten().view(-1, rows.size(1))
        rows = self.attn_norm(
            rows + self.dropout(self.attn_scale * self.projection(mixed))
        )
        rows = self.ffn_norm(rows + self.dropout(self.ffn_scale * self.ffn(rows)))
        return rows.unflatten(0, (batch_size, -1))


def _calibration_indices(montage, chs_info, n_chans):
    """Pair acquisition channels with the coordinate rows used in training."""
    names = _MONTAGES[montage]
    sites = set(names)
    if montage == "tuh":
        sites = (sites - {"P7", "P8"}) | {"P5", "P6"}
    rows = [i for i, name in enumerate(_COORDINATE_ORDER) if name in sites]
    if chs_info is None:
        if n_chans != len(names):
            raise ValueError(
                f"Got {n_chans} channels for the {len(names)}-channel {montage} "
                "montage. Provide chs_info for a subset."
            )
        return tuple(rows)

    input_names = (ch.get("ch_name", "") for ch in chs_info)
    channels = [{"ch_name": _ALIASES.get(n.lower(), n)} for n in input_names]
    indices = resolve_channel_indices(channels, names)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError(
            f"Each channel name must identify a distinct {montage} electrode: {names}"
        )
    return tuple(rows[i] for i in indices)


def _spatial_encoding(dim):
    """Encode the stereographic (x, y) of each site in the checkpoint table."""
    xyz_by_name = make_standard_montage(
        "spherical_1005", head_size=None
    ).get_positions()["ch_pos"]
    xyz = np.asarray([xyz_by_name[name] for name in _COORDINATE_ORDER])
    xy = xyz[:, :2] / (1 + xyz[:, 2:])
    # The release offsets and scales the projected coordinates before encoding them.
    xy = (xy + [0.8, 1.0]) * 5
    phase = xy[:, None, :] / (5 ** (np.arange(0, dim, 4) / dim))[:, None]
    pairs = np.stack((np.sin(phase), np.cos(phase)), axis=-1)
    return torch.as_tensor(pairs.reshape(len(xy), dim), dtype=torch.float32)


# Emotiv selected these sites in the row order of its electrode_positions.csv.
_COORDINATE_ORDER = (
    "Fp1 AF3 F3 F7 Fp2 AF4 F4 F8 FC5 FC3 FC1 C1 C3 C5 T7 CP3 CP1 "
    "FC6 FC4 FC2 C2 C4 C6 T8 CP4 CP2 P1 P3 P5 P7 O1 P2 P4 P6 P8 O2 "
    "POz Pz Fz CPz Cz FCz"
).split()

# Signals in each released montage are supplied in acquisition order.
_MONTAGES = {
    "epoc": EEGX.EPOC_CHANNELS,
    "tuh": "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fz Cz Pz".split(),
    "bci": "Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 P1 Pz P2 POz".split(),
}
