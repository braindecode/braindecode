# Authors: Yanlong Chen et al., Braindecode developers
# Adapted from ForeverBlue816/PhysioWave, revision 6f7bec79.
# License: MIT (see NOTICE.txt)

from __future__ import annotations

import math
from functools import partial
from numbers import Integral

import torch
import torch.nn.functional as F
from torch import nn

from braindecode.functional import (
    init_weights_,
    rotary_frequencies,
    scaled_dot_product_attention,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import PreNormTransformerBlock, TimmAttention, TimmMlp


class PhysioWave(EEGModuleMixin, nn.Module, license="mit"):
    r"""PhysioWave from Chen et al. (2025) [chen2025physiowave]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2.0

    Classify multichannel biosignal windows with the original
    `PhysioWave classifier <https://github.com/ForeverBlue816/PhysioWave/blob/6f7bec7996254e1a03ae929bbbf728fadd942c13/model.py>`_.
    Use the same electrode order, units, sampling rate and preprocessing
    as during training. The example configuration targets eight-channel
    surface EMG sampled at 2000 Hz with 64-sample patches.

    .. rubric:: Architecture Overview

    With C channels, T samples, L levels and P = floor(T / patch_size),
    the classifier uses N = (L + 1) × C × P tokens::

        waveform (B, C, T)
        -> detail bands and final approximation (B, (L+1)*C, T)
        -> patch projection and encoder (B, N, embed_dim)
        -> mean and hidden projection (B, embed_dim)
        -> final_layer (B, n_outputs)

    .. rubric:: Macro Components

    - ``filters``, ``selector`` and ``gate``. **Operations** mix the
      outputs of four trainable low/high filter pairs and gate the result
      with channel statistics. **Role** is to choose a decomposition per
      window and level while sharing filters across levels.
    - ``levels``. **Operations** subtract a learned common component and
      attend to earlier scales. **Role** is to refine the approximation
      and detail streams before the next decomposition.
    - ``patches`` and ``encoder``. **Operations** project non-overlapping
      patches and apply rotary self-attention and feed-forward layers.
      **Role** is to exchange information across time, scales and channels.
    - ``readout`` and ``final_layer``. **Operations** normalize and project
      the mean token, then classify. **Role** is to give one score per class.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time**. Each filter decimates by two. Nearest-neighbor upsampling
      restores T samples before gating. Patch extraction omits incomplete
      patches after the full window has contributed to the decomposition.
    - **Space**. Channels have separate filters. Gates and scale updates
      mix channels before the encoder.
    - **Frequency**. The db4, db6, sym4 and coif3 coefficients initialize
      the filters. Each level contributes a detail band. The last band
      contains the remaining approximation.

    .. rubric:: Additional Mechanisms

    The encoder combines two-dimensional sine and cosine positions with
    rotary positions along the flattened token axis. The first scale has
    no earlier scales to attend to. The classifier omits the reference's
    unused first attention, mask token and reconstruction head. It uses the
    2025 scale expansion, before the PhysioWave-T extension.

    Parameters
    ----------
    n_levels : int, default=3
        Number of decomposition levels (``max_level``).
    wave_kernel_size : int, default=16
        Number of resampled filter taps, at least two.
    selector_width : int, default=128
        Hidden units in the filter selector.
    gate_heads : int, default=4
        Heads over pooled channel statistics. Must divide the channel count.
        With one head, the attention weight is always one. Only the value
        projection runs. The frozen query and key keep their checkpoint keys.
    scale_heads : int, default=4
        Heads attending to earlier levels. Must divide twice the channel count.
    scale_expansion : int, default=4
        Channel expansion inside a level.
    scale_kernel : int, default=3
        Odd depthwise kernel width at each level.
    sigma_init : float, default=1e-5
        Initial gain on each centered channel.
    scale_init : float, default=0.1
        Initial cross-scale attention multiplier.
    patch_size : int, default=64
        Samples per token. Set to 20 for the reference constructor's
        default ``patch_size=(1, 20)``.
    embed_dim : int, default=128
        Token width, divisible by four with an even width per head.
    depth : int, default=6
        Number of rotary encoder layers.
    n_heads : int, default=8
        Encoder attention heads (``num_heads``).
    mlp_ratio : int, default=4
        Expansion of the encoder hidden dimension.
    drop_prob : float, default=0.1
        Dropout probability for level updates, encoder and readout, in [0, 1).
    activation : type[nn.Module], default=nn.GELU
        Activation in level updates, patch projection, encoder and readout.
    norm_eps : float, default=1e-5
        Layer normalization epsilon.
    init_std : float, default=0.02
        Standard deviation for truncated normal linear weights.

    References
    ----------
    .. [chen2025physiowave] Chen, Y. et al. (2025). PhysioWave: A Multi-Scale
       Wavelet-Transformer for Physiological Signal Representation.
       NeurIPS. https://arxiv.org/abs/2506.10351
    """

    _time_axis = "free"
    _channel_axis = "fixed"  # Separate filter banks per input channel.

    def __init__(
        self,
        # Signal parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model parameters
        n_levels: int = 3,
        wave_kernel_size: int = 16,
        selector_width: int = 128,
        gate_heads: int = 4,
        scale_heads: int = 4,
        scale_expansion: int = 4,
        scale_kernel: int = 3,
        sigma_init: float = 1e-5,
        scale_init: float = 0.1,
        patch_size: int = 64,
        embed_dim: int = 128,
        depth: int = 6,
        n_heads: int = 8,
        mlp_ratio: int = 4,
        drop_prob: float = 0.1,
        activation: type[nn.Module] = nn.GELU,
        norm_eps: float = 1e-5,
        init_std: float = 0.02,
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
        channels = self.n_chans
        for name, size in (
            ("n_chans", channels),
            ("n_outputs", self.n_outputs),
            ("n_levels", n_levels),
            ("wave_kernel_size", wave_kernel_size),
            ("selector_width", selector_width),
            ("gate_heads", gate_heads),
            ("scale_heads", scale_heads),
            ("scale_kernel", scale_kernel),
            ("scale_expansion", scale_expansion),
            ("patch_size", patch_size),
            ("embed_dim", embed_dim),
            ("depth", depth),
            ("n_heads", n_heads),
            ("mlp_ratio", mlp_ratio),
        ):
            minimum = 2 if name == "wave_kernel_size" else 1
            if not isinstance(size, Integral) or size < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}, got {size}.")
        if channels % gate_heads:
            raise ValueError(f"gate_heads={gate_heads} must divide n_chans={channels}.")
        if 2 * channels % scale_heads:
            raise ValueError(
                f"scale_heads={scale_heads} must divide twice n_chans={channels}."
            )
        if embed_dim % 4 or embed_dim % (2 * n_heads):
            raise ValueError(
                f"embed_dim={embed_dim} must be divisible by 4 and twice n_heads={n_heads}."
            )
        if scale_kernel % 2 == 0:
            raise ValueError(f"scale_kernel must be odd, got {scale_kernel}.")
        for name, value in (
            ("sigma_init", sigma_init),
            ("scale_init", scale_init),
            ("norm_eps", norm_eps),
            ("init_std", init_std),
        ):
            if not math.isfinite(value) or (
                name in ("norm_eps", "init_std") and value <= 0
            ):
                raise ValueError(
                    f"{name} must be finite and epsilons and deviations positive, got {value}."
                )
        if not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation}."
            )

        self._min_n_times = patch_size
        self._check_declared_n_times()
        self.gate_heads = gate_heads
        self.init_std = init_std
        self.n_bases = len(_LOW_PASS)
        # One approximation/detail pair per basis and channel.
        self.filters = nn.Conv1d(
            channels,
            channels * self.n_bases * 2,
            wave_kernel_size,
            stride=2,
            padding=wave_kernel_size // 2,
            groups=channels,
            bias=False,
        )
        self.selector = nn.Sequential(
            nn.Linear(channels, selector_width),
            nn.ReLU(),
            nn.Linear(selector_width, self.n_bases),
            nn.Softmax(dim=-1),
        )
        self.gate = nn.ModuleList(nn.Linear(channels, channels) for _ in range(3))
        if gate_heads == 1:
            self.gate[:2].requires_grad_(False)
        self.levels = nn.ModuleList(
            _ScaleUpdate(
                2 * channels,
                scale_expansion,
                scale_kernel,
                scale_heads,
                drop_prob,
                activation,
                i > 0,
                sigma_init,
                scale_init,
            )
            for i in range(n_levels)
        )
        self.patches = nn.Conv2d(1, embed_dim, (1, patch_size), stride=(1, patch_size))
        self.patch_activation = nn.Sequential(
            nn.LayerNorm(embed_dim, eps=norm_eps), activation()
        )
        self.encoder = nn.Sequential(
            *(
                PreNormTransformerBlock(
                    embed_dim,
                    TimmAttention(embed_dim, n_heads, qkv_bias=True, rotary_runs=1),
                    TimmMlp(
                        embed_dim,
                        embed_dim * mlp_ratio,
                        embed_dim,
                        act_layer=activation,
                        drop=drop_prob,
                    ),
                    drop_prob,
                    eps=norm_eps,
                )
                for _ in range(depth)
            ),
            nn.LayerNorm(embed_dim, eps=norm_eps),
        )
        # Linear flattens batch and sequence, which makes torch.export
        # specialize the number of patches for a dynamic window. Keep the
        # same biased projections and use batched multiplication instead.
        for module in list(self.encoder.modules()):
            for key, layer in module.named_children():
                if isinstance(layer, nn.Linear):
                    setattr(
                        module, key, _TokenLinear(layer.in_features, layer.out_features)
                    )
        self.readout = nn.Sequential(
            nn.LayerNorm(embed_dim, eps=norm_eps),
            nn.Linear(embed_dim, embed_dim),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)
        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Resample the orthogonal filter pairs and initialize linear maps."""
        pairs = []
        for taps in _LOW_PASS:
            low = torch.tensor(
                taps, dtype=torch.float32, device=self.filters.weight.device
            )
            # Quadrature mirror with the decomposition high-pass sign convention.
            high = low.flip(0)
            high[::2].neg_()
            size = self.filters.kernel_size[0]
            for band in (low, high):
                resized = F.interpolate(
                    band[None, None], size=size, mode="linear", align_corners=True
                ).flatten()
                # Preserve low-pass DC gain and high-pass absolute coefficient sum.
                norm = torch.sum if band is low else lambda x: x.abs().sum()
                pairs.append(resized * (norm(band) / norm(resized)))
        self.filters.weight.copy_(
            torch.stack(pairs).repeat(self.n_chans, 1).unsqueeze(1)
        )
        weights = {nn.Linear: partial(nn.init.trunc_normal_, std=self.init_std)}
        for module in self.modules():
            init_weights_(module, weights=weights, norms=())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify a window of shape (batch, channels, time)."""
        batch, channels, times = x.shape
        # Start with the waveform and no accumulated detail (B, C, T).
        detail = torch.zeros_like(x)
        bands = []
        previous = []
        for level in self.levels:
            # Pool channels over time (B, C).
            stats = x.mean(-1)
            # Select bases independently per example (B, 1, bases, 1, 1).
            weights = self.selector(stats)[:, None, :, None, None]
            # Split grouped outputs into low/high pairs (B, C, bases, 2, samples).
            responses = self.filters(x).reshape(batch, channels, self.n_bases, 2, -1)
            # Combine and restore the time axis (B, C, 2, T).
            mixed = F.interpolate(
                (responses * weights).sum(2), size=(2, times), mode="nearest"
            )
            if self.gate_heads == 1:
                # Singleton attention passes the values through (B, C).
                gated = self.gate[2](stats)
            else:
                # Attend over groups of channel statistics (B, heads, channels/heads).
                q, k, v = [
                    proj(stats).reshape(batch, self.gate_heads, -1)
                    for proj in self.gate
                ]
                # Merge the groups (B, C).
                gated = scaled_dot_product_attention(q, k, v, exact=True).reshape(
                    batch, channels
                )
            # Convert attention output to per-channel retention (B, C, 1).
            keep = gated.sigmoid().unsqueeze(-1)
            # Blend both streams before refinement (B, 2*C, T).
            pair = torch.cat(
                (
                    keep * x + (1 - keep) * mixed[:, :, 0],
                    keep * detail + (1 - keep) * mixed[:, :, 1],
                ),
                dim=1,
            )
            # Update the approximation and detail streams (B, C, T).
            x, detail = level(pair, previous).chunk(2, dim=1)
            # Subsequent levels attend to the pre-update pair (B, T, 2*C).
            previous.append(pair.transpose(1, 2))
            # Retain this level's detail (B, C, T).
            bands.append(detail)
        # Append the last approximation (B, 1, rows, T).
        spectrum = torch.cat(bands + [x], dim=1).unsqueeze(1)
        # Project temporal patches (B, embed_dim, rows, patches).
        projected = self.patches(spectrum)
        # Preserve row-major patch order (B, tokens, embed_dim).
        sequence = torch.cat(projected.unbind(2), dim=2)
        tokens = self.patch_activation(sequence.transpose(1, 2))
        # Encode row and patch coordinates (tokens, embed_dim).
        positions = _positions(projected)
        # Relate all tokens before averaging (B, embed_dim).
        pooled = self.encoder(tokens + positions).mean(1)
        # Project and score windows (B, n_outputs).
        return self.final_layer(self.readout(pooled))


def _positions(projected: torch.Tensor) -> torch.Tensor:
    """Sine/cosine grid for the band-channel and temporal axes of a patch map."""
    _, dim, rows, patches = projected.shape
    frequencies = rotary_frequencies(
        dim // 2,
        device=projected.device,
        dtype=torch.promote_types(projected.dtype, torch.float32),
    )
    indices = torch.arange(rows * patches, device=projected.device)
    row = (indices // patches)[:, None] * frequencies
    time = (indices % patches)[:, None] * frequencies
    return torch.cat((row.sin(), row.cos(), time.sin(), time.cos()), dim=1).to(
        projected
    )


class _TokenLinear(nn.Linear):
    """Apply a linear map without merging batch and dynamic token axes."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.t().expand(x.size(0), -1, -1)
        return torch.baddbmm(self.bias, x, weight)


class _ScaleUpdate(nn.Module):
    """Refine a (B, 2*C, T) band pair with learned centering and earlier pairs.

    The shared Transformer processes patch tokens separately. This update
    operates on full-length waveforms and preserves their shape.
    """

    def __init__(
        self,
        width,
        expansion,
        kernel,
        heads,
        drop_prob,
        activation,
        has_previous,
        sigma_init,
        scale_init,
    ) -> None:
        super().__init__()
        hidden = width * expansion
        self.expand = nn.Sequential(
            nn.Conv2d(width, hidden, 1),
            nn.Conv2d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.common = nn.Sequential(nn.Conv2d(hidden, 1, 1), activation())
        self.compress = nn.Sequential(
            nn.Conv2d(hidden, width, 1), nn.Dropout(drop_prob)
        )
        self.sigma_init = sigma_init
        self.scale_init = scale_init
        self.sigma = nn.Parameter(torch.empty(1, hidden, 1, 1))
        self.residual = nn.Parameter(torch.empty(1))
        self.attn = (
            nn.MultiheadAttention(width, heads, batch_first=True)
            if has_previous
            else None
        )
        self.scale = nn.Parameter(torch.empty(())) if has_previous else None
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.sigma.fill_(self.sigma_init)
        self.residual.zero_()
        if self.scale is not None:
            self.scale.fill_(self.scale_init)

    def forward(self, pair: torch.Tensor, previous: list[torch.Tensor]) -> torch.Tensor:
        # Mix and filter the approximation/detail channels (B, hidden, 1, T).
        expanded = self.expand(pair.unsqueeze(2))
        # Subtract the shared component and scale each channel (B, hidden, 1, T).
        centered = expanded - self.common(expanded)
        # Restore both streams (B, 2*C, T).
        update = self.compress(centered + self.sigma * centered).squeeze(2)
        if self.attn is not None and self.scale is not None:
            # Concatenate earlier streams along time (B, level*T, 2*C).
            keys = torch.cat(previous, dim=1)
            # Attend to the accumulated history (B, T, 2*C).
            attended, _ = self.attn(
                update.transpose(1, 2), keys, keys, need_weights=False
            )
            # Add the scaled cross-level contribution (B, 2*C, T).
            update = update + self.scale * attended.transpose(1, 2)
        # The zero-initialized residual starts each level at the gated pair.
        return pair + self.residual * update


# Orthogonal low-pass decomposition taps from PyWavelets 1.9.0, in the
# original selector order (db4, db6, sym4, coif3). No runtime dependency.
_LOW_PASS = (
    (
        -0.010597401785069032,
        0.0328830116668852,
        0.030841381835560764,
        -0.18703481171909309,
        -0.027983769416859854,
        0.6308807679298589,
        0.7148465705529157,
        0.2303778133088965,
    ),
    (
        -0.0010773010853084796,
        0.004777257510945511,
        0.0005538422011614961,
        -0.03158203931748603,
        0.027522865530305727,
        0.09750160558732304,
        -0.12976686756726194,
        -0.22626469396543983,
        0.31525035170919763,
        0.7511339080210954,
        0.49462389039845306,
        0.11154074335010947,
    ),
    (
        -0.07576571478927333,
        -0.02963552764599851,
        0.49761866763201545,
        0.8037387518059161,
        0.29785779560527736,
        -0.09921954357684722,
        -0.012603967262037833,
        0.0322231006040427,
    ),
    (
        -3.459977319727278e-05,
        -7.0983302506379e-05,
        0.0004662169598204029,
        0.0011175187708306303,
        -0.0025745176881367972,
        -0.009007976136730624,
        0.015880544863669452,
        0.03455502757329774,
        -0.08230192710629983,
        -0.07179982161915484,
        0.42848347637737,
        0.7937772226260872,
        0.40517690240911824,
        -0.06112339000297255,
        -0.06577191128146936,
        0.023452696142077168,
        0.007782596425672746,
        -0.003793512864380802,
    ),
)
