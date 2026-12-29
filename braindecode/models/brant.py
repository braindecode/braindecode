# Authors: Daoze Zhang <zhangdz@zju.edu.cn>
#          Adam Mounir <am91ris@gmail.com> (braindecode adaptation)
#
# License: Apache-2.0
# Adapted from https://huggingface.co/Daoze/Brant (Apache-2.0).

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from pydantic import PositiveFloat, PositiveInt

from braindecode.functional import (
    check_ch_mask,
    masked_mean,
    pack_channels,
    patch_count,
    spectral_input,
    unpack_channels,
)
from braindecode.functional.patches import _check_on_non_divisible
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Probability
from braindecode.modules import PatchTokenizer

# Standard rhythmic-activity bands (Hz) used by Brant's frequency encoding,
# from the paper (§ Frequency encoding): theta, alpha, beta, gamma1-5.
BRANT_FREQ_BANDS: tuple[tuple[float, float], ...] = (
    (4.0, 8.0),  # theta
    (8.0, 13.0),  # alpha
    (13.0, 30.0),  # beta
    (30.0, 50.0),  # gamma1
    (50.0, 70.0),  # gamma2
    (70.0, 90.0),  # gamma3
    (90.0, 110.0),  # gamma4
    (110.0, 128.0),  # gamma5
)


class Brant(EEGModuleMixin, nn.Module, license="apache-2.0"):
    r"""Brant from Zhang et al. (2023) [Brant2023]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer`

    .. figure:: ../_static/model/brant_arch.png
       :align: center
       :alt: Brant pre-training framework
       :width: 1000px

       The pre-training framework of Brant: each channel goes through the temporal
       encoder, then the spatial encoder mixes channels, and masked patches are
       reconstructed. Reproduced from Fig. 2 of [Brant2023]_ (copyright of the authors).

    .. rubric:: Architecture Overview

    Brant models intracranial neural signals (sEEG/iEEG) in four stages
    [Brant2023]_:

    1. Split every channel into non-overlapping temporal patches.
    2. Combine a linear patch projection with learned temporal positions and a
       spectral-power embedding.
    3. Apply a temporal Transformer within each channel, followed by a spatial
       Transformer across channels at each patch index.
    4. Mean-pool the channel-patch representation and classify it with a
       Braindecode downstream head.

    .. rubric:: Macro Components

    ``Brant.patch_tokenizer``
        **Operations.** Crops an incomplete tail and reshapes the signal into
        non-overlapping patches of ``patch_size`` samples.

        **Role.** Preserves the raw samples consumed by both the linear patch
        projection and the spectral-power calculation.

    ``Brant.band_power`` and ``Brant.temporal_encoder``
        **Operations.** A periodogram is summed over the eight rhythmic bands in
        :data:`BRANT_FREQ_BANDS`. Their log powers softmax-weight learned band
        embeddings, which are added to projected patches and temporal positions
        before self-attention within each channel.

        **Role.** Fuse time- and frequency-domain information while capturing
        long-range dependencies between consecutive patches.

    ``Brant.spatial_encoder``
        **Operations.** Self-attention is applied across all channels sharing a
        patch index.

        **Role.** Capture spatial correlations without a fixed channel
        vocabulary or channel-specific parameters.

    ``Brant.final_layer``
        **Operations.** Mean-pool the encoded channel-patch grid, then apply a
        single linear layer.

        **Role.** Adapt the upstream encoder to Braindecode classification. This
        pooling and head are not part of the masked-reconstruction pretraining
        objective.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** learned patch positions and the temporal Transformer preserve
      patch order and model long-range activity within each channel.
    - **Spatial:** the spatial Transformer attends across the channels at every
      temporal patch index.
    - **Spectral:** log power in theta, alpha, beta, and five gamma bands weights
      eight learned frequency embeddings.

    .. rubric:: Additional Mechanisms

    The upstream reconstruction projection is retained in
    ``Brant.spatial_encoder`` as part of the source architecture, although
    classification does not consume its output. Brant has no class token, so
    ``return_features=True`` returns ``cls_token=None``. The learned temporal
    positions require the runtime signal length to equal the configured
    ``n_times``. As no parameter is channel-specific, the number of channels may
    differ from the configured ``n_chans``, between batches and within one
    batch when the recordings are padded to a common count and ``ch_mask``
    (see :meth:`forward`) flags the real ones.
    A window that is not a multiple of ``patch_size`` is right zero-padded to
    ``ceil(n_times / patch_size)`` patches by default (``on_non_divisible``).

    The upstream model operates on signals down-sampled to **250 Hz**, but its
    band-power features are computed at a fixed 256 Hz (upstream
    ``pre_utils.py:54`` and ``utils.py:36``), whatever the true rate; see
    ``band_power_sfreq`` below. At a different rate the band edges shift and
    the pretrained embeddings change (by up to 0.55 in our checks).

    The defaults are a modest, ready-to-run configuration. The paper's large
    architecture uses ``patch_size=1500`` (6 s), ``embed_dim=2048``,
    ``ffn_dim=3072``, ``temporal_n_layers=12``, ``spatial_n_layers=5``,
    ``n_heads=16``, and ``n_times=22500`` (15 patches, 90 s).

    .. important::
       **Pretrained weights.** ``braindecode/brant-pretrained`` holds the
       official weights converted to this implementation. All 210 shared
       tensors of the official checkpoint load unchanged; the encoder outputs
       of the port match the official code within 1e-5 on identical inputs.
       It uses the large configuration above; the classification head is
       braindecode's and is not pretrained::

           model = Brant.from_pretrained(
               "braindecode/brant-pretrained", n_outputs=2
           )

       A shorter ``n_times`` keeps the checkpoint's leading temporal
       positions.

    .. versionadded:: 2.0

    Parameters
    ----------
    patch_size : int, optional
        Number of time samples per patch fed to the encoders. Default 250
        (1 s at 250 Hz). The paper's large architecture uses 1500 (see above).
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How :class:`~braindecode.modules.PatchTokenizer` treats a time axis that
        is not a multiple of ``patch_size`` (right zero-pad, crop, or raise).
        The reference implementation crops (``"crop"``); both give the same
        model and output when ``n_times`` is a multiple of ``patch_size``.
    embed_dim : int, optional
        Model width ``D`` (patch embedding size). Default 256.
    ffn_dim : int, optional
        Inner dimension of the Transformer feed-forward blocks. Default 384.
    temporal_n_layers : int, optional
        Number of layers in the temporal Transformer encoder. Default 4.
    spatial_n_layers : int, optional
        Number of layers in the spatial Transformer encoder. Default 2.
    n_heads : int, optional
        Number of attention heads in both encoders. Default 8.
    n_freq_bands : int, optional
        Number of frequency bands used by the frequency encoding. Default 8
        (must match ``len(BRANT_FREQ_BANDS)``).
    band_power_sfreq : float, optional
        Sampling rate the upstream code assumes when it computes the eight band
        powers: 256 Hz, although the data are 250 Hz (``Brant_src/utils.py:36``).
        Keep the default to load the released weights faithfully; ``sfreq``
        describes the data and is not used by the band-power features.
    drop_prob : float, optional
        Dropout probability. Default 0.1.

    References
    ----------
    .. [Brant2023] Zhang, D., Yuan, Z., Yang, Y., Chen, J., Wang, J. and Li, Y.,
       2023. Brant: Foundation Model for Intracranial Neural Signal. In
       Thirty-seventh Conference on Neural Information Processing Systems,
       NeurIPS. Code: https://github.com/yzz673/Brant (Apache-2.0).
    """

    _time_axis = "fixed"  # fixed: temporal_encoder.input_embedding.positional_encoding
    _channel_axis = "free"

    # Configs and checkpoints saved before ``on_non_divisible`` existed cropped.
    _legacy_on_non_divisible = "crop"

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
        patch_size: PositiveInt = 250,
        on_non_divisible: str = "pad",
        embed_dim: PositiveInt = 256,
        ffn_dim: PositiveInt = 384,
        temporal_n_layers: PositiveInt = 4,
        spatial_n_layers: PositiveInt = 2,
        n_heads: PositiveInt = 8,
        n_freq_bands: PositiveInt = 8,
        band_power_sfreq: PositiveFloat = 256.0,
        drop_prob: Probability = 0.1,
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

        self.patch_size = patch_size
        self.on_non_divisible = on_non_divisible
        self.embed_dim = embed_dim
        self.ffn_dim = ffn_dim
        self.temporal_n_layers = temporal_n_layers
        self.spatial_n_layers = spatial_n_layers
        self.n_heads = n_heads
        self.n_freq_bands = n_freq_bands
        self.drop_prob = drop_prob

        if self.n_freq_bands != len(BRANT_FREQ_BANDS):
            raise ValueError(
                f"n_freq_bands ({self.n_freq_bands}) must equal "
                f"len(BRANT_FREQ_BANDS) ({len(BRANT_FREQ_BANDS)})."
            )
        # Number of patches per channel, fixed by the input length. The learnable
        # temporal positional encoding is sized to it, hence n_times is required.
        # ceil for "pad", floor for "crop" (raises below one patch), exact for
        # "error" (raises otherwise): the count the tokenizer produces.
        _check_on_non_divisible(on_non_divisible)
        self.seq_len = patch_count(self.n_times, self.patch_size, on_non_divisible)

        # Shared non-overlapping patching (same tokenizer as the other
        # transformer foundation models); non-learnable, so it is a pure reshape
        # that keeps the raw samples the band-power and the temporal input
        # embedding both consume, and adds no parameters.
        self.patch_tokenizer = PatchTokenizer(
            patch_size=self.patch_size,
            n_times=self.n_times,
            learnable=False,
            on_non_divisible=on_non_divisible,
        )
        # braindecode-native: band-power computed inside forward (see module).
        self.band_power = _BandPowerFeatures(
            band_power_sfreq, BRANT_FREQ_BANDS, self.patch_size
        )
        self.temporal_encoder = _BrantTemporalEncoder(
            patch_size=self.patch_size,
            d_model=self.embed_dim,
            seq_len=self.seq_len,
            n_bands=self.n_freq_bands,
            dim_feedforward=self.ffn_dim,
            n_layers=self.temporal_n_layers,
            n_heads=self.n_heads,
            drop_prob=self.drop_prob,
        )
        self.spatial_encoder = _BrantSpatialEncoder(
            d_model=self.embed_dim,
            out_dim=self.patch_size,
            dim_feedforward=self.ffn_dim,
            n_layers=self.spatial_n_layers,
            n_heads=self.n_heads,
            drop_prob=self.drop_prob,
        )
        # The spatial encoder sees the channel tokens of each patch as one sequence.
        self.split_time = Rearrange(
            "batch chans patches dim -> (batch patches) chans dim"
        )
        self.merge_time = Rearrange(
            "(batch patches) chans dim -> batch chans patches dim",
            patches=self.seq_len,
        )
        # Upstream's seizure head is an MLP trained on private data; braindecode
        # ships a bare linear layer, as for BrainBERT.
        self.final_layer = nn.Linear(self.embed_dim, self.n_outputs)
        self._n_times_step = self.patch_size

    def reset_head(self, n_outputs: int) -> None:
        """Swap the classification head for a new number of outputs."""
        self._set_n_outputs(n_outputs)
        head = nn.Linear(self.final_layer.in_features, n_outputs)
        self.final_layer = head.to(self.final_layer.weight)

    def load_state_dict(
        self, state_dict: Mapping[str, Any], *args: Any, **kwargs: Any
    ) -> torch.nn.modules.module._IncompatibleKeys:
        """Also accept a checkpoint saved at a longer ``n_times``.

        Its learned temporal positions are cropped to this model's
        ``seq_len`` leading ones.
        """
        key = "temporal_encoder.input_embedding.positional_encoding"
        positions = state_dict.get(key)
        if positions is not None and len(positions) < self.seq_len:
            raise ValueError(
                f"The checkpoint holds {len(positions)} temporal positions, but "
                f"n_times={self.n_times} spans {self.seq_len} patches of "
                f"{self.patch_size} samples; use n_times <= "
                f"{len(positions) * self.patch_size}."
            )
        if positions is not None:
            state_dict = {**state_dict, key: positions[: self.seq_len]}
        return super().load_state_dict(state_dict, *args, **kwargs)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        ch_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Decode a batch of signals.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, n_chans, n_times)``; ``n_chans`` may differ
            from the construction one.
        return_features : bool
            If ``True``, return the pooled encoder embedding instead of the
            class logits, as ``{"features": pooled, "cls_token": None,
            "tokens": tokens}`` (braindecode foundation-model convention). Brant
            pools over channels and patches and has no class token, hence
            ``cls_token`` is ``None``. ``tokens`` is the spatial encoder output,
            ``(batch, n_chans, seq_len, embed_dim)``, zero for padded channels.
            A TorchScript-compiled model returns the logits instead.
        ch_mask : torch.Tensor, optional
            ``(batch, n_chans)`` mask of real channels, see
            :func:`~braindecode.functional.check_ch_mask`. Padded channels affect no output.

        Returns
        -------
        torch.Tensor or dict
            Class logits of shape ``(batch, n_outputs)``, or the feature
            dict ``{"features", "cls_token", "tokens"}`` when ``return_features``
            is set.
        """
        mask = check_ch_mask(ch_mask, x)
        n_chans = x.shape[1]
        key_padding_mask: torch.Tensor | None = None
        if mask is not None:
            # True for padding, one row per (sample, patch) as split_time lays out.
            key_padding_mask = (~mask).repeat_interleave(self.seq_len, dim=0)

        # 1. patch: (batch, n_chans, n_times) -> (batch, n_chans, seq_len, patch_size)
        patches = self.patch_tokenizer(x)
        # Each real channel is its own sequence for the temporal encoder.
        tokens = pack_channels(patches, mask)  # (n_real, seq_len, patch_size)
        # 2. log band-power features per patch: (n_real, seq_len, n_bands)
        power = self.band_power(tokens)
        # 3. temporal encoder over the patches of each channel
        time_z = self.temporal_encoder(tokens, power)  # (n_real, seq_len, embed_dim)
        # 4. spatial encoder over the channels of each patch
        time_z = unpack_channels(time_z, mask, n_chans)  # padded channels are zeros
        time_z = self.split_time(time_z)  # (batch * seq_len, n_chans, embed_dim)
        ch_z = self.spatial_encoder(time_z, key_padding_mask)  # same shape
        emb = self.merge_time(ch_z)  # (batch, n_chans, seq_len, embed_dim)
        # 5. pool over the real channels and patches, then classify
        pooled = masked_mean(emb, mask, [1, 2])  # (batch, embed_dim)
        logits = self.final_layer(pooled)
        if return_features:
            if torch.jit.is_scripting():
                return logits
            if mask is not None:
                emb = emb.masked_fill(~mask[:, :, None, None], 0.0)
            return {"features": pooled, "cls_token": None, "tokens": emb}
        return logits


class _BandPowerFeatures(nn.Module):
    """Per-patch log spectral power in a set of frequency bands.

    This is the in-model counterpart of the upstream ``compute_power`` routine:
    a SciPy-compatible periodogram followed by a log-sum within each band.

    Parameters
    ----------
    sfreq : float
        Sampling frequency of the input signal, in Hz.
    bands : tuple of (float, float)
        Frequency band edges ``(low, high)`` in Hz. A frequency ``f`` belongs to
        a band when ``low < f <= high``.
    patch_size : int
        Number of samples per patch; fixes the periodogram frequency grid.
    """

    def __init__(
        self,
        sfreq: float,
        bands: tuple[tuple[float, float], ...],
        patch_size: int,
    ):
        super().__init__()
        self.sfreq = float(sfreq)
        self.bands = tuple(bands)
        self.patch_size = int(patch_size)
        # 0/1 membership of every periodogram bin in every band: (n_freqs, n_bands)
        freqs = torch.fft.rfftfreq(self.patch_size, d=1.0 / self.sfreq)
        matrix = torch.stack(
            [((freqs > lo) & (freqs <= hi)).float() for lo, hi in self.bands], dim=1
        )
        self.register_buffer("band_matrix", matrix, persistent=False)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Compute log band-power of every patch.

        Parameters
        ----------
        patches : torch.Tensor
            Shape ``(..., seq_len, patch_size)``, e.g.
            ``(batch, n_chans, seq_len, patch_size)``.

        Returns
        -------
        torch.Tensor
            Shape ``(..., seq_len, n_bands)``.
        """
        if patches.shape[-1] != self.patch_size:
            raise ValueError(
                f"Expected patches of {self.patch_size} samples, "
                f"got {patches.shape[-1]}."
            )
        # CUDA float16 FFT is also restricted to power-of-two lengths (the
        # released patch size is 1500).
        x = spectral_input(patches)
        n = x.shape[-1]
        # scipy periodogram default: detrend='constant' (remove the mean).
        x = x - x.mean(dim=-1, keepdim=True)
        spectrum = torch.fft.rfft(x, dim=-1)
        # one-sided power spectral density, density scaling (boxcar window).
        psd = spectrum.abs().pow(2) / (self.sfreq * n)
        psd[..., 1:] = psd[..., 1:] * 2
        if n % 2 == 0:  # do not double the Nyquist bin
            psd[..., -1] = psd[..., -1] / 2

        # Sum the PSD bins of each band: (..., seq_len, n_bands).
        # Elementwise ops keep float32 under autocast; a matmul would be cast
        # down to float16.
        band = (psd.unsqueeze(-1) * self.band_matrix.to(psd)).sum(dim=-2)
        return torch.log10(band + 1.0).to(patches)


class _BrantInputEmbedding(nn.Module):
    """Input encoding of Brant: linear patch projection + frequency + position."""

    def __init__(self, patch_size: int, d_model: int, seq_len: int, n_bands: int):
        super().__init__()
        self.band_encoding = nn.Parameter(torch.empty(n_bands, d_model))
        self.positional_encoding = nn.Parameter(torch.empty(seq_len, d_model))
        self.reset_parameters()
        self.proj = nn.Sequential(nn.Linear(patch_size, d_model))
        self.softmax = nn.Softmax(dim=-1)

    def reset_parameters(self) -> None:
        """Draw both encodings from ``N(0, 1)``."""
        nn.init.normal_(self.band_encoding)
        nn.init.normal_(self.positional_encoding)

    def forward(self, data: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
        """Embed raw patches together with frequency and position information.

        ``data`` is ``(n_real, seq_len, patch_size)`` and ``power`` is
        ``(n_real, seq_len, n_bands)``, one row per real channel.
        """
        weights = self.softmax(power)  # (n_real, seq_len, n_bands)
        power_emb = torch.einsum("bsk,kd->bsd", weights, self.band_encoding)
        input_emb = self.proj(data)  # (n_real, seq_len, d_model)
        input_emb = input_emb + power_emb
        return input_emb + self.positional_encoding


class _BrantTemporalEncoder(nn.Module):
    """Temporal Transformer encoder (upstream ``TimeEncoder``)."""

    def __init__(
        self,
        patch_size: int,
        d_model: int,
        seq_len: int,
        n_bands: int,
        dim_feedforward: int,
        n_layers: int,
        n_heads: int,
        drop_prob: float,
    ):
        super().__init__()
        self.input_embedding = _BrantInputEmbedding(
            patch_size=patch_size,
            d_model=d_model,
            seq_len=seq_len,
            n_bands=n_bands,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=drop_prob,
            batch_first=True,
        )
        self.trans_enc = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, data: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
        h = self.input_embedding(data, power)  # (n_real, seq_len, embed_dim)
        return self.trans_enc(h)


class _BrantSpatialEncoder(nn.Module):
    """Spatial Transformer encoder (upstream ``ChannelEncoder``)."""

    def __init__(
        self,
        d_model: int,
        out_dim: int,
        dim_feedforward: int,
        n_layers: int,
        n_heads: int,
        drop_prob: float,
    ):
        super().__init__()
        self.proj_out = nn.Sequential(nn.Linear(d_model, out_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=drop_prob,
            batch_first=True,
        )
        self.trans_enc = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(
        self, time_z: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # proj_out (the reconstruction head) is kept for checkpoints, not run:
        # classification does not use its output.
        # key_padding_mask (True for padding) hides the padded channels as keys.
        return self.trans_enc(time_z, src_key_padding_mask=key_padding_mask)
