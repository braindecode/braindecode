# Authors: Yihe Wang
#          Nan Huang
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: CC-BY-NC-SA-4.0
# Adapted from https://github.com/DL4mHealth/LEAD (commit 834753f) and
# https://github.com/OrangeP0P/eeg-arena (models/LEAD), released under
# Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International.

from __future__ import annotations

import math
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import check_n_chans, scaled_dot_product_attention
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Probability, check_divisible
from braindecode.modules.channels import _resolve, _standard_positions


class LEAD(EEGModuleMixin, nn.Module, license="cc-by-nc-sa-4.0"):
    r"""LEAD from Wang et al. (2026) [wang2026lead]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    :Application: General
    :Modality: EEG
    :Task: Classification,Embedding
    :Sampling rate: 200, 100, 50 Hz
    :Inputs: n_chans, n_outputs

    .. figure:: ../_static/model/lead_arch.png
       :align: center
       :alt: LEAD architecture diagram
       :width: 920px

       LEAD univariate patch tokenization with learnable temporal positions,
       sinusoidal 3D electrode embeddings, multi-rate sampling-frequency
       tokens, parallel temporal-spatial gated transformer layers, and last-patch
       channel readout.

    .. versionadded:: 2.2

    **LEAD** (Large Foundation Model for EEG-Based Alzheimer's Disease
    Detection) is a gated temporal-spatial transformer pretrained with
    sample-level and subject-level contrastive objectives across multi-rate
    scalp EEG cohorts [wang2026lead]_. This implementation ports the
    architecture from ``DL4mHealth/LEAD`` (commit ``834753f``) and the
    unified downstream backbone in ``OrangeP0P/eeg-arena`` (``models/LEAD``).

    .. rubric:: Architecture Overview

    Each channel waveform is replicate-padded to the patch stride grid and
    sliced into univariate patches of length :math:`L` (``patch_size``) with
    step :math:`S` (``patch_stride``). Every patch token receives a bias-free
    linear projection, a learnable temporal positional vector, a 3D sinusoidal
    electrode coordinate encoding, and an optional sampling-rate embedding. A
    stack of ``depth`` transformer blocks runs temporal self-attention (within
    each channel across :math:`N` patches) and spatial self-attention (within
    each patch step across :math:`C` channels) in parallel, combines them
    through a learnable sigmoid gate, and applies a pointwise convolutional
    SwiGLU feed-forward sublayer. The final temporal patch of every channel is
    activated, flattened, and scored by ``final_layer``::

        x: (batch, n_chans, n_times)
        -> transpose to reference layout          (batch, n_times, n_chans)
        -> replicate pad & unfold patches         (batch, n_chans, n_patches, patch_size)
        -> patch + temporal + 3D + sfreq embed    (batch, n_chans * n_patches, embed_dim)
        -> depth x _LEADLayer + LayerNorm         (batch, n_chans * n_patches, embed_dim)
        -> last temporal patch per channel        (batch, n_chans, embed_dim)
        -> activation -> dropout -> flatten       (batch, n_chans * embed_dim)
        -> final_layer                            (batch, n_outputs)

    .. rubric:: Macro Components

    ``LEAD.enc_embedding`` **Univariate Patch & Metadata Embedding**
        *Operations.* Replicate-pads the time axis so ``unfold`` covers the
        recording with :math:`N = 1 + \lceil \max(0, T - L) / S \rceil`
        patches, projects each patch with bias-free
        ``Linear(patch_size, embed_dim)``, and adds learnable temporal
        positions :math:`\mathbf{W}_{\text{pos}}[:, :N]`, 3D sinusoidal
        electrode coordinates :math:`\text{PE}_{\text{3D}}(x_c, y_c, z_c)`,
        and optional sampling-rate token :math:`\mathbf{e}_{\text{sr}}`,
        followed by dropout:

        .. math::

            \mathbf{h}_{c,n}^{(0)} = \mathrm{Dropout}\!\left(
                \mathbf{W}_{\text{val}}\mathbf{p}_{c,n}
                + \mathbf{W}_{\text{pos}}[n]
                + \mathrm{PE}_{\text{3D}}(\mathbf{r}_c)
                + \mathbf{e}_{\text{sr}}
            \right).

        *Role.* Maps arbitrary recording lengths, 3D sensor coordinates, and
        multi-rate recordings into a channel-major :math:`(C \cdot N)` token
        sequence of width :math:`D = \text{embed\_dim}`.

    ``LEAD.encoder`` **Gated Temporal-Spatial Transformer Stack**
        *Operations.* Applies ``depth`` layers (``attn_layers``) followed by
        ``LayerNorm(embed_dim)``. In each layer, pre-normalized temporal
        self-attention :math:`\mathbf{h}_t` over :math:`N` patches per channel
        and pre-normalized spatial self-attention :math:`\mathbf{h}_c` over
        :math:`C` channels per patch run in parallel and merge via a tokenwise
        sigmoid gate:

        .. math::

            \mathbf{g} = \sigma\!\left(\mathbf{W}_{\text{fuse}}
                [\mathbf{h}_t \,\|\, \mathbf{h}_c] + \mathbf{b}_{\text{fuse}}\right),
            \qquad
            \tilde{\mathbf{h}} = \mathbf{h} + \mathrm{Dropout}\!\left(
                \mathbf{g} \odot \mathbf{h}_t + (1 - \mathbf{g}) \odot \mathbf{h}_c
            \right).

        A pointwise ``Conv1d(D, 2 * mlp_dim, 1)`` followed by
        :math:`\mathrm{SwiGLU}(\mathbf{u}, \mathbf{v}) = \mathbf{u} \odot \mathrm{SiLU}(\mathbf{v})`,
        ``Conv1d(mlp_dim, D, 1)``, residual addition, and post-``LayerNorm``
        completes each block.

        *Role.* Factorizes full :math:`O((CN)^2)` attention into
        :math:`O(CN^2 + NC^2)` while adaptively weighting temporal dynamics
        against cross-channel synchrony at every token.

    ``LEAD.act`` and ``LEAD.dropout`` **Channel Readout**
        *Operations.* Extracts the last temporal token ``[:, :, -1, :]`` of
        every channel, applies ``activation`` (:class:`~torch.nn.GELU` by
        default) and ``Dropout(drop_prob)``, and flattens to
        ``(batch, n_chans * embed_dim)``.

        *Role.* Summarizes each electrode's contextualized trajectory into a
        fixed-width vector independent of window duration ``n_times``.

    ``LEAD.final_layer`` **Classification Head**
        *Operations.* ``Linear(n_chans * embed_dim, n_outputs)``.

        *Role.* Produces task logits; replaceable via :meth:`reset_head` while
        preserving encoder weights.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Univariate patches of ``patch_size`` samples spaced by
      ``patch_stride`` samples, indexed by learnable positional vectors up to
      ``max_patches`` patches and mixed within each channel by multi-head
      temporal self-attention.
    - **Spatial:** Each channel's 3D Cartesian coordinate :math:`(x, y, z)` in
      metres is split into three axis sub-vectors of widths
      :math:`(\lfloor D/3 \rfloor, \lfloor D/3 \rfloor, D - 2\lfloor D/3 \rfloor)`
      encoded with geometric frequencies up to ``coord_wavelength``, then
      mixed across electrodes at matching patch indices by spatial attention.
    - **Spectral:** No explicit Fourier transform; multi-scale temporal rhythms
      are represented by raw time-domain patches together with a discrete
      sampling-rate embedding over ``sampling_rates`` (200, 100, and 50 Hz in
      the authors' multi-rate pretraining recipe).

    .. rubric:: Additional Mechanisms

    - **Channel coordinates:** Electrode 3D coordinates are read from
      ``chs_info[i]["loc"][:3]`` (in metres) when finite and non-zero, falling
      back by channel name to MNE's ``colin27_1005`` (``standard_1005``)
      template in head coordinates, and to ``(0, 0, 0)`` when ``chs_info`` is
      absent or a label is unknown (matching ``build_ordered_channel_positions``
      in the reference).
    - **Non-divisible window lengths:** Windows with ``n_times >= patch_size``
      whose tail does not land on ``patch_stride`` are right-padded using
      ``mode="replicate"`` inside ``enc_embedding``, matching the reference
      implementation.
    - **Expected preprocessing and omitted pretraining modules:** The authors'
      pipeline band-pass filters scalp EEG to 0.5--45 Hz, applies average
      re-referencing, and z-scores each channel per segment during data
      loading; ``LEAD`` does not normalize inputs internally. The contrastive
      pretraining projection head and training-time random waveform
      augmentations from the reference training loop are not part of this
      class (use :mod:`braindecode.augmentation` during training).

    Parameters
    ----------
    patch_size : int, default=50
        Length of each univariate temporal patch in samples (``patch_len`` in
        the reference; 50 samples = 0.25 s at 200 Hz).
    patch_stride : int, default=50
        Step between consecutive temporal patches in samples (``stride`` in the
        reference).
    embed_dim : int, default=128
        Token embedding width :math:`D \ge 3`, divisible by ``n_heads``
        (``d_model`` in the reference).
    n_heads : int, default=8
        Number of attention heads in both temporal and spatial self-attention
        (``n_heads`` in the reference).
    depth : int, default=12
        Number of gated temporal-spatial encoder layers (``e_layers`` in the
        reference).
    mlp_dim : int, default=256
        Hidden width after the SwiGLU gate in each encoder block; ``conv1``
        projects to ``2 * mlp_dim`` before gating (``d_ff`` in the reference).
    max_patches : int, default=1024
        Number of learnable temporal patch positions allocated in
        ``enc_embedding.pos_embedding`` (``max_patch_positions`` in the
        reference).
    pos_init_std : float, default=0.02
        Standard deviation of the normal initialization for
        ``enc_embedding.pos_embedding``.
    coord_wavelength : float, default=10000.0
        Base wavelength of the sinusoidal 3D electrode coordinate encoding.
    sampling_rates : tuple of int, default=(200, 100, 50)
        Ordered sampling-rate vocabulary (in Hz) of
        ``enc_embedding.sr_embedding`` (``SAMPLING_RATE_TO_ID`` in the
        reference). When ``sfreq`` is given and differs from every entry, a
        warning is emitted and the nearest rate token is selected.
    use_sr_embedding : bool, default=True
        Whether to add the learnable sampling-rate token in ``enc_embedding``
        (``use_sampling_embedding`` in the reference).
    drop_prob : float, default=0.1
        Dropout probability applied in the patch embedding, residual branches,
        and channel readout (``dropout`` in the reference).
    att_drop_prob : float or None, default=None
        Attention-weight dropout probability. ``None`` uses ``drop_prob``, as
        in the reference ``FullAttention``.
    activation : type[nn.Module], default=nn.GELU
        Activation class applied to the final-patch channel features before
        ``dropout`` and ``final_layer``.
    channel_strategy : str, default="native"
        How another montage reaches the encoder; see
        :class:`~braindecode.models.base.EEGModuleMixin`.
    channel_strategy_kwargs : dict or None, default=None
        Options forwarded to :class:`~braindecode.modules.ChannelLayer` when
        ``channel_strategy != "native"``.

    References
    ----------
    .. [wang2026lead] Wang, Y., Huang, N., Mammone, N., Cecchi, M., & Zhang, X.
       (2026). LEAD: Large Foundation Model for EEG-Based Alzheimer's Disease
       Detection. Transactions on Machine Learning Research (TMLR).
       arXiv:2502.01678. https://github.com/DL4mHealth/LEAD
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
        patch_size: PositiveInt = 50,
        patch_stride: PositiveInt = 50,
        embed_dim: PositiveInt = 128,
        n_heads: PositiveInt = 8,
        depth: NonNegativeInt = 12,
        mlp_dim: PositiveInt = 256,
        max_patches: PositiveInt = 1024,
        pos_init_std: PositiveFloat = 0.02,
        coord_wavelength: PositiveFloat = 10000.0,
        sampling_rates: tuple[PositiveInt, ...] = (200, 100, 50),
        use_sr_embedding: bool = True,
        drop_prob: Probability = 0.1,
        att_drop_prob: Probability | None = None,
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

        if embed_dim < 3:
            raise ValueError(
                f"embed_dim must be >= 3 for 3D electrode embedding, got {embed_dim}."
            )
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)

        rates = tuple(int(r) for r in sampling_rates)
        if use_sr_embedding and len(rates) == 0:
            raise ValueError(
                "sampling_rates must not be empty when use_sr_embedding=True."
            )
        if len(set(rates)) != len(rates):
            raise ValueError(
                f"sampling_rates must contain distinct rates in Hz, got {rates}."
            )

        self._min_n_times = patch_size
        declared_n_times = self._signal_param("n_times")
        if declared_n_times is not None:
            n_patches = _lead_patch_count(declared_n_times, patch_size, patch_stride)
            if n_patches > max_patches:
                raise ValueError(
                    f"n_times={declared_n_times} produces {n_patches} patches with "
                    f"patch_size={patch_size} and patch_stride={patch_stride}, "
                    f"exceeding max_patches={max_patches}."
                )

        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.depth = depth
        self.mlp_dim = mlp_dim
        self.max_patches = max_patches
        self.pos_init_std = pos_init_std
        self.coord_wavelength = coord_wavelength
        self.sampling_rates = rates
        self.use_sr_embedding = use_sr_embedding
        self.drop_prob = drop_prob
        self.att_drop_prob = att_drop_prob
        self.activation = activation

        effective_att_drop = drop_prob if att_drop_prob is None else att_drop_prob
        channel_positions = _channel_positions_from_chs_info(
            self._chs_info, self.n_chans
        )
        sr_id = _resolve_sr_index(self._signal_param("sfreq"), rates, use_sr_embedding)

        self.enc_embedding = _LEADEmbedding(
            embed_dim=embed_dim,
            patch_size=patch_size,
            patch_stride=patch_stride,
            max_patches=max_patches,
            coord_wavelength=coord_wavelength,
            n_sampling_rates=len(rates),
            use_sr_embedding=use_sr_embedding,
            sr_id=sr_id,
            drop_prob=drop_prob,
            channel_positions=channel_positions,
        )
        self.encoder = _LEADEncoder(
            n_chans=self.n_chans,
            embed_dim=embed_dim,
            n_heads=n_heads,
            mlp_dim=mlp_dim,
            depth=depth,
            drop_prob=drop_prob,
            att_drop_prob=effective_att_drop,
        )
        self.act = activation()
        self.dropout = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(self.n_chans * embed_dim, self.n_outputs)

        self._init_parameters()

    def _init_parameters(self) -> None:
        """Initialize weights following the reference LEADv2 scheme."""
        nn.init.xavier_uniform_(self.enc_embedding.value_embedding.weight)
        nn.init.normal_(
            self.enc_embedding.pos_embedding, mean=0.0, std=self.pos_init_std
        )
        if self.enc_embedding.sr_embedding is not None:
            nn.init.zeros_(self.enc_embedding.sr_embedding.weight)
        for layer in self.encoder.attn_layers:
            nn.init.xavier_uniform_(layer.attention.fuse_proj.weight)
            nn.init.zeros_(layer.attention.fuse_proj.bias)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Encode a batch of EEG windows and compute task logits.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)`` with
            ``n_times >= patch_size``.
        return_features : bool, default=False
            If ``True``, return a dictionary with ``"features"`` of shape
            ``(batch, n_chans * embed_dim)``, ``"tokens"`` of shape
            ``(batch, n_chans, n_patches, embed_dim)``, and
            ``"cls_token": None`` instead of ``final_layer`` logits.

        Returns
        -------
        torch.Tensor or dict of str to torch.Tensor or None
            Logits of shape ``(batch, n_outputs)``, or the feature dictionary
            when ``return_features=True``.
        """
        if torch.jit.is_scripting():
            check_n_chans(x, self.n_chans, "LEAD")
            if x.shape[-1] < self.patch_size:
                raise ValueError(
                    f"LEAD needs at least {self.patch_size} time samples "
                    f"and got {x.shape[-1]}."
                )

        # Transpose Braindecode (batch, n_chans, n_times) to reference (batch, n_times, n_chans)
        x_btc = x.transpose(1, 2).contiguous()
        # Tokenize patches and add temporal, 3D spatial, and rate embeddings: (batch, n_chans * n_patches, embed_dim)
        tokens = self.enc_embedding(x_btc)
        # Apply gated temporal-spatial encoder stack: (batch, n_chans * n_patches, embed_dim)
        encoded = self.encoder(tokens)
        # Unflatten channel-major token grid: (batch, n_chans, n_patches, embed_dim)
        batch_size = encoded.shape[0]
        n_patches = encoded.shape[1] // self.n_chans
        token_grid = encoded.reshape(
            batch_size, self.n_chans, n_patches, self.embed_dim
        )
        # Take final temporal patch representation of each channel: (batch, n_chans, embed_dim)
        last_patch = token_grid[:, :, -1, :]
        # Apply readout activation, dropout, and flatten across channels: (batch, n_chans * embed_dim)
        features = self.dropout(self.act(last_patch)).reshape(
            batch_size, self.n_chans * self.embed_dim
        )
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": features,
                "tokens": token_grid,
                "cls_token": None,
            }
            return out
        # Project flattened channel features to logits: (batch, n_outputs)
        return self.final_layer(features)


# -----------------------------------------------------------------------------
# Private helpers and LEAD building blocks
# -----------------------------------------------------------------------------


def _lead_patch_count(n_times: int, patch_size: int, patch_stride: int) -> int:
    """Exact patch count produced by replicate right-padding and ``unfold``."""
    if n_times < patch_size:
        return 1
    remainder = (n_times - patch_size) % patch_stride
    pad_right = 0 if remainder == 0 else (patch_stride - remainder)
    return (n_times + pad_right - patch_size) // patch_stride + 1


def _channel_positions_from_chs_info(
    chs_info: list[dict] | None, n_chans: int
) -> torch.Tensor:
    """Extract ``(n_chans, 3)`` electrode coordinates in metres from ``chs_info``.

    Uses ``ch["loc"][:3]`` when finite and non-zero, else looks up the channel
    name (with optional ``EEG:``/``EEG `` prefix stripped) in MNE's
    ``colin27_1005`` template, and falls back to ``(0.0, 0.0, 0.0)`` when no
    position is known.
    """
    if not chs_info:
        return torch.zeros((n_chans, 3), dtype=torch.float32)

    names, pos, *_ = _resolve(chs_info)
    if np.isnan(pos).any():
        table = _standard_positions()
        for idx, name in enumerate(names):
            if np.isnan(pos[idx]).any():
                stripped = name.strip()
                if stripped.lower().startswith("eeg:"):
                    stripped = stripped[4:].strip()
                elif stripped.lower().startswith("eeg "):
                    stripped = stripped[4:].strip()
                hit = table.get(stripped.lower())
                if hit is not None:
                    pos[idx] = hit
    coords = np.nan_to_num(pos, nan=0.0)
    return torch.tensor(coords.tolist(), dtype=torch.float32)


def _resolve_sr_index(
    sfreq: float | None,
    sampling_rates: tuple[int, ...],
    use_sr_embedding: bool,
) -> int:
    """Map ``sfreq`` onto its index in ``sampling_rates``, warning on mismatch."""
    if not use_sr_embedding or not sampling_rates or sfreq is None:
        return 0
    for idx, rate in enumerate(sampling_rates):
        if abs(float(sfreq) - float(rate)) <= 1e-6:
            return idx
    nearest_idx = min(
        range(len(sampling_rates)),
        key=lambda i: abs(float(sfreq) - float(sampling_rates[i])),
    )
    warnings.warn(
        f"LEAD was pretrained at sampling rates {sampling_rates} Hz, got "
        f"sfreq={sfreq}. Using nearest sampling-rate token "
        f"{sampling_rates[nearest_idx]} Hz; resample beforehand for "
        "pretrained weights.",
        UserWarning,
        stacklevel=3,
    )
    return nearest_idx


class _Electrode3DEmbedding(nn.Module):
    """Parameter-free 3D sinusoidal electrode coordinate encoder.

    Splits ``embed_dim`` into ``(d_x, d_y, d_z) = (D // 3, D // 3, D - 2*(D // 3))``
    sinusoidal encodings of the Cartesian ``(x, y, z)`` coordinates and
    concatenates them: ``(n_chans, 3) -> (n_chans, embed_dim)``.
    """

    def __init__(self, embed_dim: int, wavelength: float) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.wavelength = wavelength
        self.d_x = embed_dim // 3
        self.d_y = embed_dim // 3
        self.d_z = embed_dim - self.d_x - self.d_y

    def _encode_axis(self, pos: torch.Tensor, dim: int) -> torch.Tensor:
        # Column vector of 1D coordinates along one spatial axis: (n_chans, 1)
        pos_col = pos.unsqueeze(1)
        # Geometric frequency indices: ((dim + 1) // 2,)
        n_freqs = (dim + 1) // 2
        freq_idx = torch.arange(n_freqs, device=pos.device, dtype=pos.dtype)
        div_term = torch.exp(-math.log(self.wavelength) * (2.0 * freq_idx) / float(dim))
        # Phase angles for sin/cos pairs: (n_chans, n_freqs)
        angles = pos_col * div_term
        # Interleave sin on even columns and cos on odd columns: (n_chans, dim)
        emb = torch.zeros((pos.shape[0], dim), device=pos.device, dtype=pos.dtype)
        emb[:, 0::2] = torch.sin(angles[:, : emb[:, 0::2].shape[1]])
        emb[:, 1::2] = torch.cos(angles[:, : emb[:, 1::2].shape[1]])
        return emb

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        # Encode x, y, z coordinates separately and concatenate: (n_chans, embed_dim)
        pe_x = self._encode_axis(coords[:, 0], self.d_x)
        pe_y = self._encode_axis(coords[:, 1], self.d_y)
        pe_z = self._encode_axis(coords[:, 2], self.d_z)
        return torch.cat([pe_x, pe_y, pe_z], dim=-1)


class _LEADEmbedding(nn.Module):
    """Univariate patch tokenizer and positional/rate embedding of LEAD.

    Steps and shapes for ``x`` of shape ``(batch, n_times, n_chans)``:

    1. Permute to ``(batch, n_chans, n_times)`` and right replicate-pad to the
       ``patch_stride`` grid.
    2. ``unfold`` patches of ``patch_size`` with step ``patch_stride``:
       ``(batch, n_chans, n_patches, patch_size)``.
    3. Bias-free ``value_embedding`` + ``pos_embedding[:, :n_patches]`` +
       3D ``channel_embedding(coords)`` + optional ``sr_embedding`` + dropout:
       ``(batch, n_chans * n_patches, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        patch_size: int,
        patch_stride: int,
        max_patches: int,
        coord_wavelength: float,
        n_sampling_rates: int,
        use_sr_embedding: bool,
        sr_id: int,
        drop_prob: float,
        channel_positions: torch.Tensor,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.max_patches = max_patches

        self.register_buffer("coords", channel_positions, persistent=False)
        self.register_buffer(
            "sr_index", torch.tensor(sr_id, dtype=torch.long), persistent=False
        )
        self.value_embedding = nn.Linear(patch_size, embed_dim, bias=False)
        self.pos_embedding = nn.Parameter(torch.empty(1, max_patches, embed_dim))
        self.channel_embedding = _Electrode3DEmbedding(embed_dim, coord_wavelength)
        self.sr_embedding = (
            nn.Embedding(n_sampling_rates, embed_dim) if use_sr_embedding else None
        )
        self.dropout = nn.Dropout(drop_prob)

    def _pad_to_stride(self, x: torch.Tensor) -> torch.Tensor:
        time_len = x.size(-1)
        if time_len < self.patch_size:
            pad_right = self.patch_size - time_len
        else:
            remainder = (time_len - self.patch_size) % self.patch_stride
            pad_right = 0 if remainder == 0 else (self.patch_stride - remainder)
        # Replicate-pad trailing boundary samples: (batch, n_chans, n_times + pad_right)
        return F.pad(x, (0, pad_right), mode="replicate")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Permute (batch, n_times, n_chans) -> (batch, n_chans, n_times)
        x = x.permute(0, 2, 1).contiguous()
        # Pad right to cover full stride steps: (batch, n_chans, padded_times)
        x = self._pad_to_stride(x)
        # Slice univariate temporal patches: (batch, n_chans, n_patches, patch_size)
        patches = x.unfold(-1, self.patch_size, self.patch_stride)
        batch_size, n_chans, n_patches, _ = patches.shape
        if n_patches > self.max_patches:
            raise ValueError(
                f"Input produces {n_patches} patches, exceeding "
                f"max_patches={self.max_patches}."
            )
        # Fold batch and channels for patch value projection: (batch * n_chans, n_patches, embed_dim)
        tokens = self.value_embedding(
            patches.reshape(batch_size * n_chans, n_patches, self.patch_size)
        )
        # Add learnable temporal patch positions: (batch * n_chans, n_patches, embed_dim)
        tokens = tokens + self.pos_embedding[:, :n_patches, :]
        # Restore channel axis: (batch, n_chans, n_patches, embed_dim)
        tokens = tokens.reshape(batch_size, n_chans, n_patches, self.embed_dim)
        # Compute 3D sinusoidal electrode embedding and broadcast over patches: (1, n_chans, 1, embed_dim)
        ch_embed = self.channel_embedding(
            self.coords.to(device=tokens.device, dtype=tokens.dtype)
        ).view(1, n_chans, 1, self.embed_dim)
        # Add spatial coordinate embedding and flatten to channel-major tokens: (batch, n_chans * n_patches, embed_dim)
        tokens = (tokens + ch_embed).reshape(
            batch_size, n_chans * n_patches, self.embed_dim
        )
        if self.sr_embedding is not None:
            # Broadcast sampling-rate token across all patch tokens: (1, 1, embed_dim)
            sr_embed = self.sr_embedding(self.sr_index).view(1, 1, self.embed_dim)
            tokens = tokens + sr_embed
        # Apply embedding dropout: (batch, n_chans * n_patches, embed_dim)
        return self.dropout(tokens)


class _QKVProjection(nn.Module):
    """Multi-head Q/K/V projection with LEAD's checkpoint parameter names.

    Keeps ``query_projection``, ``key_projection``, ``value_projection``, and
    ``out_projection`` matching the released ``P-Base`` checkpoint keys (unlike
    :class:`~braindecode.modules.MultiHeadAttention`, which names them
    ``queries``/``keys``/``values``/``projection``) while delegating attention
    to :func:`~braindecode.functional.scaled_dot_product_attention`.

    Input and output shape: ``(batch, seq_len, embed_dim)``.
    """

    def __init__(self, embed_dim: int, n_heads: int, att_drop_prob: float) -> None:
        super().__init__()
        head_dim = embed_dim // n_heads
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.query_projection = nn.Linear(embed_dim, head_dim * n_heads)
        self.key_projection = nn.Linear(embed_dim, head_dim * n_heads)
        self.value_projection = nn.Linear(embed_dim, head_dim * n_heads)
        self.attn_drop = nn.Dropout(att_drop_prob)
        self.out_projection = nn.Linear(head_dim * n_heads, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        # Project queries, keys, values and split heads: (batch, n_heads, seq_len, head_dim)
        q = (
            self.query_projection(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.key_projection(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.value_projection(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        # Scaled dot-product attention across sequence axis: (batch, n_heads, seq_len, head_dim)
        dp = self.attn_drop.p if self.training else 0.0
        out = scaled_dot_product_attention(q, k, v, dropout_p=dp)
        # Merge heads and project back to embed_dim: (batch, seq_len, embed_dim)
        merged = (
            out.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.n_heads * self.head_dim)
        )
        return self.out_projection(merged)


class _GatedTemporalSpatial(nn.Module):
    """Parallel temporal and spatial self-attention with sigmoid gated fusion.

    Unlike :class:`~braindecode.modules.CrissCrossTransformerEncoderLayer`
    (which splits channels of the feature vector in half), LEAD runs full-width
    temporal attention and full-width spatial attention in parallel and fuses
    them with a learned per-token sigmoid gate ``fuse_proj``.

    Input and output shape: ``(batch, n_chans * n_patches, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_chans: int,
        n_heads: int,
        att_drop_prob: float,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.n_chans = n_chans
        self.temporal_attention = _QKVProjection(embed_dim, n_heads, att_drop_prob)
        self.spatial_attention = _QKVProjection(embed_dim, n_heads, att_drop_prob)
        self.t_norm = nn.LayerNorm(embed_dim)
        self.c_norm = nn.LayerNorm(embed_dim)
        self.fuse_proj = nn.Linear(2 * embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, total_tokens, _ = x.shape
        n_patches = total_tokens // self.n_chans

        # Temporal path across patches within each channel: (batch * n_chans, n_patches, embed_dim)
        x_t = self.t_norm(
            x.reshape(batch_size * self.n_chans, n_patches, self.embed_dim)
        )
        x_t_out = self.temporal_attention(x_t).reshape(
            batch_size, total_tokens, self.embed_dim
        )

        # Spatial path across channels at each patch index: (batch * n_patches, n_chans, embed_dim)
        x_c = (
            x.reshape(batch_size, self.n_chans, n_patches, self.embed_dim)
            .transpose(1, 2)
            .reshape(batch_size * n_patches, self.n_chans, self.embed_dim)
        )
        x_c_out = (
            self.spatial_attention(self.c_norm(x_c))
            .reshape(batch_size, n_patches, self.n_chans, self.embed_dim)
            .transpose(1, 2)
            .reshape(batch_size, total_tokens, self.embed_dim)
        )

        # Tokenwise sigmoid gate over concatenated [temporal || spatial] outputs: (batch, n_chans * n_patches, embed_dim)
        gate = torch.sigmoid(self.fuse_proj(torch.cat([x_t_out, x_c_out], dim=-1)))
        return gate * x_t_out + (1.0 - gate) * x_c_out


class _LEADLayer(nn.Module):
    """Single LEAD encoder block with gated attention and Conv1d SwiGLU FFN.

    Uses LEAD's hybrid normalization and ``1x1`` ``Conv1d`` SwiGLU feed-forward
    layout (``norm1`` before ``conv1 -> SwiGLU -> conv2``, post-norm ``norm2``
    on ``x + y``), matching ``EncoderLayerV2`` and the ``P-Base`` checkpoint.

    Input and output shape: ``(batch, n_chans * n_patches, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_chans: int,
        n_heads: int,
        mlp_dim: int,
        drop_prob: float,
        att_drop_prob: float,
    ) -> None:
        super().__init__()
        self.attention = _GatedTemporalSpatial(
            embed_dim=embed_dim,
            n_chans=n_chans,
            n_heads=n_heads,
            att_drop_prob=att_drop_prob,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(drop_prob)
        self.conv1 = nn.Conv1d(embed_dim, 2 * mlp_dim, kernel_size=1)
        self.conv2 = nn.Conv1d(mlp_dim, embed_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gated temporal-spatial attention with residual connection: (batch, tokens, embed_dim)
        x = x + self.dropout(self.attention(x))
        # Pre-FFN LayerNorm and pointwise expansion: (batch, 2 * mlp_dim, tokens)
        y = self.conv1(self.norm1(x).transpose(-1, 1))
        # SwiGLU gate over expanded channels: (batch, mlp_dim, tokens)
        y_val, y_gate = y.chunk(2, dim=1)
        y = y_val * F.silu(y_gate)
        # Pointwise projection back to embed_dim with dropout: (batch, tokens, embed_dim)
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        # Post-FFN residual LayerNorm: (batch, tokens, embed_dim)
        return self.norm2(x + y)


class _LEADEncoder(nn.Module):
    """Stack of ``depth`` :class:`_LEADLayer` modules followed by ``LayerNorm``.

    Input and output shape: ``(batch, n_chans * n_patches, embed_dim)``.
    """

    def __init__(
        self,
        n_chans: int,
        embed_dim: int,
        n_heads: int,
        mlp_dim: int,
        depth: int,
        drop_prob: float,
        att_drop_prob: float,
    ) -> None:
        super().__init__()
        self.attn_layers = nn.ModuleList(
            [
                _LEADLayer(
                    embed_dim=embed_dim,
                    n_chans=n_chans,
                    n_heads=n_heads,
                    mlp_dim=mlp_dim,
                    drop_prob=drop_prob,
                    att_drop_prob=att_drop_prob,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Sequentially refine token representations: (batch, tokens, embed_dim)
        for attn_layer in self.attn_layers:
            x = attn_layer(x)
        # Final encoder LayerNorm: (batch, tokens, embed_dim)
        return self.norm(x)
