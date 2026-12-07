# Authors: Braindecode developers
# License: BSD-3-Clause
# Reference: Emotiv/EEG-X, revision be72d069 (research and academic use).
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from braindecode.functional import sinusoidal_positional_encoding, spectral_input
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import resolve_channel_indices
from braindecode.modules import (
    FeedForwardBlock,
    MultiHeadAttention,
    PostNormTransformerBlock,
)
from braindecode.modules.channels import _ALIASES


class EEGX(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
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

    - ``EEGX.patch_projection`` linearly embeds each patch's spectrum.
    - ``EEGX.encoder`` mixes channel and patch tokens by self-attention and a
      feed-forward network. Each residual branch has its own learned scalar,
      dropout and post-residual layer normalization.
    - ``EEGX.final_layer`` maps the mean token embedding to class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal positions count patches from zero within each electrode.
    - Spatial positions encode two scalp coordinates. The released models pair
      the rows of a coordinate table with signals in acquisition order. The
      calibration below preserves this pairing even for reordered inputs.
    - Spectral inputs are unnormalized one-sided Fourier magnitudes of
      rectangular patches. Trailing samples outside a full patch are unused.

    .. rubric:: Additional Mechanisms

    ``model(x, return_features=True)`` exposes the contextualized tokens in
    ``features`` and their mean in ``embedding`` for a downstream probe.

    .. rubric:: Pretrained Weights

    The authors distribute STEW, DREAMER, TUEV and TUAB weights in their historical
    repository [eegx_code]_. Emotiv specifies research and academic use.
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
    .. [eegx_filter] Emotiv. Preprocessing used in the STEW replay.
       https://github.com/Emotiv/EEG-X/blob/7d00629/datasets/data_preparation/filtering.py
    .. [eegx_code] Emotiv. EEG-X reference implementation and checkpoints.
       https://github.com/Emotiv/EEG-X/tree/be72d069
    """

    __jit_ignored_attributes__ = [
        *EEGModuleMixin.__jit_ignored_attributes__,
        "_channel_target",
    ]
    __constants__ = ["channel_indices"]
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
        names, calibration = _MONTAGES[montage]
        self._channel_target = names
        if count is None:
            n_chans = len(names)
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
        if not 0 <= drop_prob <= 1:
            raise ValueError(f"drop_prob must be between 0 and 1, got {drop_prob}")
        if not math.isfinite(residual_scale):
            raise ValueError(f"residual_scale must be finite, got {residual_scale}")
        self.patch_size = self._min_n_times = patch_size
        self.patch_stride = patch_stride
        self._check_declared_n_times()

        if self._chs_info is None:
            if self.n_chans != len(calibration):
                raise ValueError(
                    f"Provide chs_info for a subset of the {montage} montage ({len(calibration)} channels)"
                )
            indices = list(range(self.n_chans))
        else:
            channels = [
                {"ch_name": _ALIASES.get(ch["ch_name"].lower(), ch["ch_name"])}
                for ch in self.chs_info
            ]
            indices = resolve_channel_indices(channels, names)
            if not indices or len(set(indices)) != len(indices):
                raise ValueError(
                    f"Each input channel name must identify a distinct {montage} electrode: {self._channel_target}"
                )
        # Share one checkpoint across montages; only the lookup depends on the input.
        bank = list(_XY)
        self.channel_indices = tuple(bank.index(calibration[i]) for i in indices)
        self.register_buffer(
            "spatial_encoding", _spatial_encoding(list(_XY.values()), embed_dim)
        )

        self.patch_projection = nn.Linear(patch_size // 2 + 1, embed_dim)
        self.patch_norm = nn.LayerNorm(embed_dim)
        self.position_norm = nn.LayerNorm(embed_dim)
        self.encoder = nn.Sequential(
            *(
                PostNormTransformerBlock(
                    embed_dim,
                    nn.Sequential(
                        MultiHeadAttention(embed_dim, n_heads, drop_prob),
                        _Scale(residual_scale),
                    ),
                    nn.Sequential(
                        FeedForwardBlock(
                            embed_dim,
                            1,
                            0.0,
                            activation,
                            hidden_features=hidden_dim,
                            output_drop_p=drop_prob,
                        ),
                        _Scale(residual_scale),
                    ),
                    drop_prob,
                )
                for _ in range(n_layers)
            )
        )
        # Keep the shared blocks and their parameters. Export their projections
        # as 2D matrix products so the number of tokens can vary.
        for name, layer in self.encoder.named_modules():
            if isinstance(layer, nn.Linear):
                projection = _TokenLinear(
                    layer.in_features, layer.out_features, device="meta"
                )
                projection.weight, projection.bias = layer.weight, layer.bias
                self.encoder.set_submodule(name, projection)
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Return class logits or channel-major tokens and their pooled embedding."""
        if x.ndim != 3 or x.size(1) != len(self.channel_indices):
            raise ValueError(
                f"Expected (batch, {len(self.channel_indices)} channels, time)"
            )
        # Rectangular overlapping spectra (batch, channels, patches, frequencies).
        patches = spectral_input(x).unfold(-1, self.patch_size, self.patch_stride)
        # A batched complex FFT supports a symbolic patch count on PyTorch 2.6.
        rows = patches.contiguous().flatten().view(-1, self.patch_size)
        spectrum = torch.fft.fft(
            rows.to(torch.promote_types(rows.dtype, torch.complex64))
        )
        magnitude = spectrum[:, : self.patch_size // 2 + 1].abs().to(x)
        # Normalize each projected spectrum (batch, channels, patches, embed_dim).
        tokens = self.patch_norm(self.patch_projection(magnitude)).unflatten(
            0, patches.shape[:-1]
        )
        # Broadcast scalp coordinates across patches and patch indices across channels.
        spatial = self.spatial_encoding[list(self.channel_indices)]
        temporal = sinusoidal_positional_encoding(
            tokens.size(2),
            tokens.size(3),
            tokens.device,
            torch.promote_types(tokens.dtype, torch.float32),
        )
        tokens = self.position_norm(
            tokens + spatial[:, None, :].to(tokens) + temporal.to(tokens)
        )
        # Mix channel-major tokens (batch, channels * patches, embed_dim).
        tokens = (
            tokens.flatten().view(-1, tokens.size(-1)).unflatten(0, (x.size(0), -1))
        )
        tokens = self.encoder(tokens)
        # Average across channels and patches (batch, embed_dim).
        embedding = tokens.mean(dim=1)
        if return_features:
            features: dict[str, torch.Tensor | None] = {
                "features": tokens,
                "embedding": embedding,
                "cls_token": None,
            }
            return features
        return self.final_layer(embedding)


class _TokenLinear(nn.Linear):
    """A projection over the last dimension, keeping the token count symbolic."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.flatten().view(-1, self.in_features)
        return nn.functional.linear(rows, self.weight, self.bias).unflatten(
            0, x.shape[:-1]
        )


class _Scale(nn.Module):
    """Multiply a residual update of any shape by one learned scalar."""

    def __init__(self, initial: float):
        super().__init__()
        self.initial = initial
        self.weight = nn.Parameter(torch.empty(()))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.weight, self.initial)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


def _spatial_encoding(positions, dim):
    """Encode each calibrated (x, y) as interleaved sine/cosine pairs."""
    # The original projected scalp coordinates use a fixed offset and wavelength base.
    xy = (np.asarray(positions) + [0.8, 1.0]) * 5
    phase = xy[:, None, :] / (5 ** (np.arange(0, dim, 4) / dim))[:, None]
    pairs = np.stack((np.sin(phase), np.cos(phase)), axis=-1)
    return torch.as_tensor(pairs.reshape(len(xy), dim), dtype=torch.float32)


# Stereographic scalp coordinates from eeg_positions 2.1.2 (MIT).
_XY = {
    "Fp1": (-0.2245225362872422, 0.6909854851031322),
    "AF3": (-0.20670981376304318, 0.5274072117289658),
    "F3": (-0.2744172145845786, 0.346682606096832),
    "F7": (-0.5878533231474408, 0.42704354469060357),
    "Fp2": (0.2245225362872422, 0.6909854851031322),
    "AF4": (0.20670981376304318, 0.5274072117289658),
    "F4": (0.2744172145845786, 0.346682606096832),
    "F8": (0.5878533231474408, 0.42704354469060357),
    "FC5": (-0.4881438041815401, 0.19122896481387047),
    "FC3": (-0.31264795400743994, 0.17179573892458574),
    "FC1": (-0.15274425438136216, 0.16155945009969566),
    "C1": (-0.1583722002972682, 0.0),
    "C3": (-0.324930901050304, 0.0),
    "C5": (-0.5095100138556493, 0.0),
    "T7": (-0.726585179526356, 0.0),
    "CP3": (-0.31264795400743994, -0.17179573892458574),
    "CP1": (-0.15274425438136216, -0.16155945009969566),
    "FC6": (0.4881438041815401, 0.19122896481387047),
    "FC4": (0.31264795400743994, 0.17179573892458574),
    "FC2": (0.15274425438136216, 0.16155945009969566),
    "C2": (0.1583722002972682, 0.0),
    "C4": (0.324930901050304, 0.0),
    "C6": (0.5095100138556493, 0.0),
    "T8": (0.726585179526356, 0.0),
    "CP4": (0.31264795400743994, -0.17179573892458574),
    "CP2": (0.15274425438136216, -0.16155945009969566),
    "P1": (-0.13492644986755342, -0.3301583723158429),
    "P3": (-0.2744172145845786, -0.346682606096832),
    "P5": (-0.42338949454905844, -0.3771390815989428),
    "P7": (-0.5878533231474408, -0.42704354469060357),
    "O1": (-0.2245225362872422, -0.6909854851031322),
    "P2": (0.13492644986755342, -0.3301583723158429),
    "P4": (0.2744172145845786, -0.346682606096832),
    "P6": (0.42338949454905844, -0.3771390815989428),
    "P8": (0.5878533231474408, -0.42704354469060357),
    "O2": (0.2245225362872422, -0.6909854851031322),
    "POz": (0.0, -0.5095100138556493),
    "Pz": (0.0, -0.324930901050304),
    "Fz": (0.0, 0.324930901050304),
    "CPz": (0.0, -0.1583722002972682),
    "Cz": (0.0, 0.0),
    "FCz": (0.0, 0.1583722002972682),
}

# Acquisition channel order and corresponding spatial calibration rows at be72d069.
# The release selected coordinates in CSV order, including P5/P6 for TUH.
_MONTAGES = {
    "epoc": (
        "AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4".split(),
        "AF3 F3 F7 AF4 F4 F8 FC5 T7 FC6 T8 P7 O1 P8 O2".split(),
    ),
    "tuh": (
        "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fz Cz Pz".split(),
        "Fp1 F3 F7 Fp2 F4 F8 C3 T7 C4 T8 P3 P5 O1 P4 P6 O2 Pz Fz Cz".split(),
    ),
    "bci": (
        "Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 P1 Pz P2 POz".split(),
        "FC3 FC1 C1 C3 C5 CP3 CP1 FC4 FC2 C2 C4 C6 CP4 CP2 P1 P2 POz Pz Fz CPz Cz FCz".split(),
    ),
}
