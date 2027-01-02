# Authors: Danaé Broustail
#          Thorir Mar Ingolfsson
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: Apache-2.0
# Adapted from https://github.com/pulp-bio/BioFoundation
# (models/LuMamba.py, models/LUNA.py, models/FEMBA.py), with the Mamba
# selective state space layer of https://github.com/state-spaces/mamba
# (Apache-2.0) rewritten in pure PyTorch.

from __future__ import annotations

import math
from typing import Annotated, Literal

import torch
import torch.fft as fft
import torch.nn as nn
import torch.nn.functional as F
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt

from braindecode.functional import (
    check_ch_mask,
    init_weights_,
    masked_group_norm,
    spectral_input,
)
from braindecode.functional.functions import _is_onnx_export
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    check_bounds,
    check_divisible,
    chs_info_positions,
)
from braindecode.modules import TimmMlp
from braindecode.modules.blocks import PatchTokenizer


class LuMamba(EEGModuleMixin, nn.Module, license="apache-2.0"):
    r"""LuMamba from Broustail et al. (2026) [lumamba]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent` :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel` :bdg-danger:`Foundation Model`

    :Application: General
    :Modality: EEG
    :Task: Classification,Embedding
    :Sampling rate: 256 Hz
    :Inputs: n_chans, n_times, n_outputs

    .. figure:: ../_static/model/lumamba_arch.png
        :align: center
        :alt: LuMamba architecture
        :width: 1000px

        LuMamba combines LUNA's temporal-spectral patch embedding and learned-query
        channel unification with a bidirectional Mamba temporal backbone.

    .. versionadded:: 2.2

    LuMamba is an electrode topology-invariant EEG foundation model adapted from
    ETH Zurich's BioFoundation repository (``models/LuMamba.py``) [lumamba]_.
    It pairs the channel-unification front-end of LUNA [luna]_ with a
    pure-PyTorch bidirectional Mamba selective state space backbone [mamba]_,
    eliminating quadratic temporal self-attention while accepting arbitrary
    channel layouts and recording lengths. The pretraining masked-reconstruction
    decoder is not part of this class.

    .. rubric:: Architecture Overview

    Each recording ``x`` of shape ``(B, C, T)`` is split into ``S`` temporal
    patches of length ``P = patch_size`` per channel (``S = ceil(T / P)`` when
    ``on_non_divisible="pad"``, ``T // P`` otherwise). Temporal and spectral
    patch embeddings are summed with 3-D sinusoidal channel-coordinate
    embeddings, unified across channels into ``Q = num_queries`` latent slots
    per patch, processed along time by ``L = n_layers`` pre-norm bidirectional
    Mamba layers of width ``D_m = Q * D`` (``D = embed_dim``), and aggregated
    by a learned-query attention head::

        x (B, C, T)
        -> temporal CNN + FFT spectral patch embedding   (B, C * S, D)
        -> + 3-D NeRF coordinate MLP embedding           (B * S, C, D)
        -> learned-query channel unification             (B * S, Q, D)
        -> reshape across queries                        (B, S, Q * D)
        -> n_layers x PreNorm + Bidirectional Mamba      (B, S, Q * D)
        -> final_layer (query attention + MLP head)      (B, n_outputs)

    .. rubric:: Macro Components

    ``LuMamba.patch_embed``
        **Operations.** Three 2-D convolutions over patches of width ``P`` with
        ``GroupNorm`` (``patch_norm_groups`` groups, masked when ``ch_mask`` is
        given) and ``activation``; the first convolution strides each patch down
        to 4 temporal bins across ``embed_dim // 4`` channels, flattened to
        ``embed_dim``.
        **Role.** Local time-domain morphological features per channel patch.

    ``LuMamba.freq_embed``
        **Operations.** Real FFT (``rfft``) of each temporal patch via
        :func:`~braindecode.functional.spectral_input`, concatenating magnitude
        and phase into ``2 * (P // 2 + 1)`` bins mapped to ``embed_dim`` by a
        two-layer MLP.
        **Role.** Explicit per-patch spectral magnitude and phase features.

    ``LuMamba.channel_location_embedder``
        **Operations.** Per-recording min-max normalization of 3-D electrode
        coordinates to ``[0, 1]``, sinusoidal positional encoding across powers
        of two, and a two-layer :class:`~braindecode.modules.TimmMlp` with
        ``norm_layer`` and ``drop_prob_chan``.
        **Role.** Injects continuous 3-D sensor geometry so the same weights
        generalize across electrode montages.

    ``LuMamba.cross_attn``
        **Operations.** Pre-normalized multi-head cross-attention from
        ``num_queries`` orthogonally initialized learned queries to the ``C``
        channel tokens of each patch, followed by a residual MLP and
        ``num_query_layers`` pre-norm transformer self-attention layers over the
        ``Q`` queries.
        **Role.** Projects any number of EEG channels ``C`` into a fixed-size
        ``Q * embed_dim`` latent representation per time step.

    ``LuMamba.mamba_blocks``, ``LuMamba.norm_layers``
        **Operations.** ``n_layers`` pre-norm residual layers, each running a
        forward and (when ``bidirectional=True``) sequence-flipped reverse
        pure-PyTorch Mamba-1 selective state space layer combined by addition or
        elementwise multiplication. For each inner channel :math:`d` and state
        index :math:`n`:

        .. math::

            h_t = \exp(\Delta_t A) \, h_{t-1} + (\Delta_t B_t) \, x_t, \qquad
            y_t = \langle h_t, C_t \rangle + D \, x_t

        **Role.** Linear-time bidirectional temporal modeling across patches
        with no external CUDA/``mamba_ssm`` dependency.

    ``LuMamba.final_layer``
        **Operations.** Single learned aggregation query attending across the
        ``S`` temporal latent tokens via multi-head attention, followed by a
        two-layer MLP to ``n_outputs``.
        **Role.** Task classification or regression readout; :meth:`reset_head`
        replaces it.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Non-overlapping temporal patches of ``patch_size`` samples
      (typically 40 samples at 256 Hz) modeled globally in linear time by
      bidirectional selective state space scans.
    - **Spatial:** Channels enter only through their 3-D coordinates and the
      permutation-invariant learned-query cross-attention unifier, supporting
      variable channel counts and montages.
    - **Spectral:** Explicit per-patch ``rfft`` magnitude and phase features
      added to the time-domain convolutional patch embeddings before channel
      unification.

    .. rubric:: Additional Mechanisms

    - **Electrode coordinates:** 3-D sensor positions are read from
      ``chs_info[i]["loc"][:3]`` when present (raising if only a subset of
      channels carry positions); otherwise linear positions along the x-axis in
      ``[-1, 1]`` are used. Explicit per-batch coordinates can also be passed
      via ``pos`` in :meth:`forward`.
    - **Channel padding mask:** ``ch_mask`` (``(B, C)`` boolean) excludes padded
      channels from ``GroupNorm`` statistics, coordinate normalization bounds,
      and cross-attention keys, matching the single-recording output on real
      channels alone.
    - **Variable window lengths:** ``on_non_divisible`` controls how
      :class:`~braindecode.modules.PatchTokenizer` handles windows whose length
      is not divisible by ``patch_size`` (``"pad"``, ``"crop"``, or ``"error"``).
    - **Pure-PyTorch selective scan:** The Mamba-1 recurrence is computed in
      pure PyTorch (promoted to at least float32 for numerical stability) and
      matches ``selective_scan_ref`` in float64 without requiring ``mamba_ssm``.
      The model does not normalize input signals internally.

    Parameters
    ----------
    patch_size : int, default=40
        Number of time samples per patch. Must be a positive multiple of 4.
    num_queries : int, default=6
        Number of learned queries for channel unification (6 in
        ``LuMamba_tiny.yaml``, 4 in the reference constructor default).
    embed_dim : int, default=64
        Per-query patch embedding dimension. Must be a positive multiple of 16
        and divisible by ``num_heads`` and ``4 * patch_norm_groups``.
    n_layers : int, default=2
        Number of bidirectional Mamba layers (``num_blocks`` in the reference).
    num_heads : int, default=2
        Number of attention heads in channel unification and the classification
        readout. Must divide ``embed_dim``.
    mlp_ratio : float, default=4.0
        Hidden-dimension expansion ratio of the channel-unifier and readout MLPs.
    expand : int, default=2
        Inner channel expansion factor of each Mamba selective state space layer
        (``exp`` in the reference).
    d_state : int, default=16
        Latent state dimension of each Mamba selective state space layer.
    d_conv : int, default=4
        Kernel size of the causal depthwise 1-D convolution inside each Mamba
        layer.
    dt_rank : int or None, default=None
        Rank of the input-dependent step-size projection in each Mamba layer.
        ``None`` uses ``ceil((num_queries * embed_dim) / 16)`` (``"auto"`` in
        the reference Mamba implementation).
    bidirectional : bool, default=True
        Whether each Mamba layer runs both forward and reverse temporal scans.
    bidirectional_strategy : {"add", "ew_multiply"}, default="add"
        How forward and reverse Mamba branch outputs are combined when
        ``bidirectional=True``.
    num_query_layers : int, default=3
        Number of query self-attention layers inside the channel unifier.
    patch_norm_groups : int, default=4
        Number of groups in the patch-stem ``GroupNorm`` layers. Must divide
        ``embed_dim // 4``.
    dt_min : float, default=1e-3
        Lower bound of the log-uniform initial Mamba step-size distribution.
    dt_max : float, default=1e-1
        Upper bound of the log-uniform initial Mamba step-size distribution.
    dt_init_floor : float, default=1e-4
        Minimum clamp applied to initial Mamba step sizes before inverse
        softplus.
    coord_norm_eps : float, default=1e-8
        Numerical floor in the denominator of per-recording 3-D coordinate
        min-max normalization.
    drop_prob : float, default=0.1
        Dropout probability in the channel-unification cross-attention, FFN,
        and query self-attention layers (``dropout_p`` in the reference).
    drop_prob_head : float, default=0.15
        Dropout probability in the classification head attention and MLP.
    drop_prob_chan : float, default=0.0
        Dropout probability in the channel-location MLP.
    activation : type of torch.nn.Module, default=nn.GELU
        Activation class used in the patch stem, spectral encoder, channel
        location MLP, channel unifier, and classification head.
    norm_layer : type of torch.nn.Module, default=nn.LayerNorm
        Normalization layer class used for pre-norm layers and MLPs.
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How :class:`~braindecode.modules.PatchTokenizer` handles a window whose
        length is not divisible by ``patch_size``.
    channel_strategy : str, default="native"
        How another montage reaches the backbone; see
        :class:`~braindecode.models.base.EEGModuleMixin`. Because LuMamba
        accepts arbitrary channel topologies natively, ``"native"`` is usually
        preferred.
    channel_strategy_kwargs : dict or None, default=None
        Optional keyword arguments for ``channel_strategy``.

    References
    ----------
    .. [lumamba] Broustail, D., Ingolfsson, T. M., Döner, B., Li, Y., &
       Benini, L. (2026). LuMamba: Latent Unified Mamba for Electrode
       Topology-Invariant and Efficient EEG Modeling. arXiv:2603.19100.
    .. [luna] Döner, B., Ingolfsson, T. M., Benini, L., & Li, Y. (2025).
       LUNA: Efficient and Topology-Agnostic Foundation Model for EEG Signal
       Analysis. Advances in Neural Information Processing Systems (NeurIPS).
    .. [mamba] Gu, A., & Dao, T. (2024). Mamba: Linear-Time Sequence Modeling
       with Selective State Spaces. Conference on Language Modeling (COLM).
       arXiv:2312.00752.
    """

    _time_axis = "free"
    _channel_axis = "free"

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
        patch_size: Annotated[int, Field(gt=0, multiple_of=4)] = 40,
        num_queries: PositiveInt = 6,
        embed_dim: Annotated[int, Field(gt=0, multiple_of=16)] = 64,
        n_layers: PositiveInt = 2,
        num_heads: PositiveInt = 2,
        mlp_ratio: PositiveFloat = 4.0,
        expand: PositiveInt = 2,
        d_state: PositiveInt = 16,
        d_conv: PositiveInt = 4,
        dt_rank: PositiveInt | None = None,
        bidirectional: bool = True,
        bidirectional_strategy: Literal["add", "ew_multiply"] = "add",
        num_query_layers: PositiveInt = 3,
        patch_norm_groups: PositiveInt = 4,
        dt_min: PositiveFloat = 1e-3,
        dt_max: PositiveFloat = 1e-1,
        dt_init_floor: NonNegativeFloat = 1e-4,
        coord_norm_eps: PositiveFloat = 1e-8,
        drop_prob: Probability = 0.1,
        drop_prob_head: Probability = 0.15,
        drop_prob_chan: Probability = 0.0,
        activation: type[nn.Module] = nn.GELU,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        on_non_divisible: Literal["pad", "crop", "error"] = "pad",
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

        check_divisible(embed_dim=embed_dim, num_heads=num_heads)
        check_divisible(
            factor=4, embed_dim=embed_dim, patch_norm_groups=patch_norm_groups
        )
        check_bounds(dt_min=dt_min, dt_max=dt_max)

        self.patch_size = patch_size
        self.num_queries = num_queries
        self.embed_dim = embed_dim
        self.d_model = num_queries * embed_dim
        self.n_layers = n_layers
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.expand = expand
        self.d_state = d_state
        self.d_conv = d_conv
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank is None else dt_rank
        self.bidirectional = bidirectional
        self.bidirectional_strategy = bidirectional_strategy
        self.coord_norm_eps = coord_norm_eps
        self.drop_prob = drop_prob
        self.drop_prob_head = drop_prob_head
        self.drop_prob_chan = drop_prob_chan
        self.activation = activation
        self.on_non_divisible = on_non_divisible

        self.tokenizer = PatchTokenizer(
            patch_size=patch_size,
            n_times=self._n_times if self._n_times is not None else patch_size,
            on_non_divisible=on_non_divisible,
        )
        self.patch_embed = _PatchConvStem(
            embed_dim=embed_dim,
            patch_size=patch_size,
            norm_groups=patch_norm_groups,
            activation=activation,
            on_non_divisible=on_non_divisible,
        )
        self.freq_embed = _SpectralPatchEncoder(
            patch_size=patch_size,
            embed_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            activation=activation,
        )
        self.channel_location_embedder = TimmMlp(
            in_features=embed_dim,
            hidden_features=embed_dim * 2,
            out_features=embed_dim,
            act_layer=activation,
            drop=drop_prob_chan,
            norm_layer=norm_layer,
        )
        self.cross_attn = _ChannelUnifier(
            num_queries=num_queries,
            embed_dim=embed_dim,
            num_heads=num_heads,
            ff_dim=int(mlp_ratio * embed_dim),
            num_query_layers=num_query_layers,
            drop_prob=drop_prob,
            activation=activation,
            norm_layer=norm_layer,
        )
        self.mamba_blocks = nn.ModuleList(
            [
                _BidirectionalMamba(
                    d_model=self.d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dt_rank=self.dt_rank,
                    bidirectional=bidirectional,
                    bidirectional_strategy=bidirectional_strategy,
                    dt_min=dt_min,
                    dt_max=dt_max,
                    dt_init_floor=dt_init_floor,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_layers = nn.ModuleList(
            [norm_layer(self.d_model) for _ in range(n_layers)]
        )
        self.final_layer = _QueryClassifier(
            embed_dim=self.d_model,
            num_heads=num_heads,
            num_classes=self.n_outputs,
            mlp_ratio=mlp_ratio,
            drop_prob=drop_prob_head,
            activation=activation,
        )

        # Register 3-D channel positions as a non-persistent buffer so device
        # and dtype transfers follow the model while checkpoints stay montage-free.
        target_device = torch.get_default_device()
        with torch.device("cpu"):
            positions = chs_info_positions(self._chs_info, "LuMamba")
        self._has_measured_positions = positions is not None
        if positions is None:
            positions = _linear_channel_locations(
                self._n_chans_for_jit or 0,
                device=torch.device("cpu"),
                dtype=torch.get_default_dtype(),
            )
        self.register_buffer(
            "_default_channel_locations",
            positions.to(device=target_device, dtype=torch.get_default_dtype()),
            persistent=False,
        )

        self._n_times_step = patch_size
        self._snaps_in_prepare_inputs = False
        self._min_n_times = 1 if on_non_divisible == "pad" else patch_size
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Apply LUNA front-end and readout initialization while preserving Mamba SSM init."""
        nn.init.orthogonal_(self.cross_attn.query_embed, gain=1.0)
        for module in (
            self.patch_embed,
            self.freq_embed,
            self.channel_location_embedder,
            self.cross_attn,
            self.final_layer,
        ):
            module.apply(_init_linear_and_norm)
        if isinstance(self.final_layer, _QueryClassifier):
            self.final_layer.reset_agg_query()

    def reset_head(self, n_outputs: int) -> None:
        """Replace the query-attention classification head for ``n_outputs`` targets.

        Parameters
        ----------
        n_outputs : int
            New number of output classes or regression targets. Must be positive.
        """
        self.final_layer = _QueryClassifier(
            embed_dim=self.d_model,
            num_heads=self.num_heads,
            num_classes=n_outputs,
            mlp_ratio=self.mlp_ratio,
            drop_prob=self.drop_prob_head,
            activation=self.activation,
        )
        self.final_layer.apply(_init_linear_and_norm)
        self.final_layer.reset_agg_query()

    def _channel_location_template(
        self, num_channels: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Return ``(num_channels, 3)`` electrode positions on ``device`` and ``dtype``."""
        template = self._default_channel_locations
        if num_channels == template.shape[0]:
            return template.to(device=device, dtype=dtype)
        if self._has_measured_positions and num_channels < template.shape[0]:
            return template[:num_channels].to(device=device, dtype=dtype)
        return _linear_channel_locations(num_channels, device=device, dtype=dtype)

    def _prepare_tokens(
        self,
        x_signal: torch.Tensor,
        channel_locations: torch.Tensor,
        ch_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Extract temporal-spectral patch tokens and add 3-D coordinate embeddings.

        ``(B, C, T)`` and ``(B, C, 3)`` -> ``(B * S, C, embed_dim)``.
        """
        n_chans = channel_locations.shape[1]
        n_valid_times = x_signal.shape[-1]
        # Pad or crop time axis to an exact multiple of patch_size: (B, C, S * P)
        x_signal = self.tokenizer.prepare_input(x_signal)
        n_patches = x_signal.shape[-1] // self.patch_size

        # Combine convolutional temporal and rfft spectral patch embeddings: (B, C * S, D)
        x_patched = self.patch_embed(x_signal, ch_mask) + self.freq_embed(
            x_signal, n_valid_times
        )

        # Normalize 3-D coordinates per recording in at least float32 so coord_norm_eps does not underflow
        orig_dtype = channel_locations.dtype
        coords = channel_locations.to(torch.promote_types(orig_dtype, torch.float32))
        lows, highs = coords, coords
        if ch_mask is not None:
            # Exclude padded channel coordinates from per-recording min/max bounds
            padded = ~ch_mask[:, :, None]
            coords = coords.masked_fill(padded, 0.0)
            lows = coords.masked_fill(padded, float("inf"))
            highs = coords.masked_fill(padded, float("-inf"))
        coord_min = torch.min(lows, dim=1, keepdim=True)[0]
        coord_max = torch.max(highs, dim=1, keepdim=True)[0]
        coords = (coords - coord_min) / (coord_max - coord_min + self.coord_norm_eps)

        # Sinusoidal encoding + MLP projection of 3-D positions: (B, C, 3) -> (B, C, D)
        loc_encoded = _nerf_positional_encoding(coords, self.embed_dim).to(orig_dtype)
        loc_emb = self.channel_location_embedder(loc_encoded)

        # Rearrange patches to group channels per patch: (B, C * S, D) -> (B * S, C, D)
        x_tokens = x_patched.unflatten(1, (n_chans, -1)).transpose(1, 2).flatten(0, 1)
        # Repeat per-channel coordinate embeddings across the S patches of each recording: (B * S, C, D)
        loc_emb = loc_emb.repeat_interleave(n_patches, dim=0)
        return x_tokens + loc_emb

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor | None = None,
        ch_mask: torch.Tensor | None = None,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Encode EEG windows and return task predictions or latent sequence features.

        Parameters
        ----------
        x : torch.Tensor
            EEG tensor of shape ``(batch, n_chans, n_times)``.
        pos : torch.Tensor or None, default=None
            Optional 3-D electrode coordinates of shape ``(batch, n_chans, 3)``.
            When ``None``, uses the coordinates derived from ``chs_info`` (or
            the linear fallback).
        ch_mask : torch.Tensor or None, default=None
            Optional boolean mask of shape ``(batch, n_chans)`` marking real
            channels (``True``) versus padded channels (``False``).
        return_features : bool, default=False
            If ``True``, return ``{"features": Tensor, "cls_token": None}`` with
            the ``(batch, n_patches, num_queries * embed_dim)`` latent sequence
            before ``final_layer``.

        Returns
        -------
        torch.Tensor or dict
            Predictions of shape ``(batch, n_outputs)``, or a feature dictionary
            when ``return_features=True``.
        """
        batch_size, n_chans, _ = x.shape
        ch_mask = check_ch_mask(ch_mask, x)
        if ch_mask is not None:
            # Zero padded channels so NaN padding cannot contaminate patch embeddings
            x = x.masked_fill(~ch_mask[:, :, None], 0.0)

        if pos is None:
            # Broadcast default electrode coordinates across the batch: (B, C, 3)
            pos = (
                self._channel_location_template(n_chans, x.device, x.dtype)
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )

        # Patch tokenization + 3-D spatial coordinate embedding: (B * S, C, D)
        tokens = self._prepare_tokens(x, pos, ch_mask=ch_mask)

        # Channel unification via learned-query cross-attention: (B * S, C, D) -> (B * S, Q, D)
        key_padding_mask: torch.Tensor | None = None
        if ch_mask is not None:
            key_padding_mask = ~ch_mask.repeat_interleave(
                tokens.shape[0] // batch_size, dim=0
            )
        unified = self.cross_attn(tokens, key_padding_mask=key_padding_mask)

        # Concatenate queries per temporal patch: (B * S, Q, D) -> (B, S, Q * D)
        latent = unified.unflatten(0, (batch_size, -1)).flatten(2)

        # Pre-norm residual bidirectional Mamba stack along time: (B, S, Q * D) -> (B, S, Q * D)
        for mamba_layer, norm_layer in zip(self.mamba_blocks, self.norm_layers):
            latent = latent + mamba_layer(norm_layer(latent))

        if return_features:
            features: dict[str, torch.Tensor | None] = {
                "features": latent,
                "cls_token": None,
            }
            return features

        # Query-attention classification / regression readout: (B, S, Q * D) -> (B, n_outputs)
        return self.final_layer(latent)


# -----------------------------------------------------------------------------
# Private helpers and components of LuMamba, below the model class
# -----------------------------------------------------------------------------


def _init_linear_and_norm(module: nn.Module) -> None:
    """Apply LUNA's Xavier-normal linear and unit LayerNorm initialization."""
    init_weights_(module, weights={nn.Linear: nn.init.xavier_normal_})


def _linear_channel_locations(
    num_channels: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Fallback 3-D coordinates spaced linearly on ``[-1, 1]`` along the x-axis.

    Returns a tensor of shape ``(num_channels, 3)``.
    """
    positions = torch.linspace(
        -1.0, 1.0, steps=num_channels, device=device, dtype=dtype
    )
    zeros = torch.zeros_like(positions)
    return torch.stack((positions, zeros, zeros), dim=-1)


def _nerf_positional_encoding(coords: torch.Tensor, embed_size: int) -> torch.Tensor:
    """Sinusoidal multi-frequency encoding of 3-D electrode coordinates.

    ``(B, C, 3)`` -> ``(B, C, embed_size)``.
    """
    batch_size, n_chans, dim = coords.shape
    n_freqs = embed_size // (2 * dim)
    leftover = embed_size - n_freqs * 2 * dim
    work_dtype = torch.promote_types(coords.dtype, torch.float32)
    # Frequency bands 2**0 .. 2**(n_freqs - 1): (n_freqs,)
    freq_bands = 2.0 ** torch.arange(n_freqs, device=coords.device, dtype=work_dtype)
    # Scale coordinates by each frequency band: (B, C, 3, n_freqs)
    scaled = coords.to(work_dtype).unsqueeze(-1) * freq_bands.view(1, 1, 1, -1)
    # Interleave sin and cos per coordinate and frequency: (B, C, n_freqs * 6)
    encoded = (
        torch.stack((torch.sin(scaled), torch.cos(scaled)), dim=-1)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch_size, n_chans, n_freqs * dim * 2)
    )
    if leftover > 0:
        # Zero-pad remaining channels when embed_size is not divisible by 6: (B, C, embed_size)
        pad = torch.zeros(
            batch_size, n_chans, leftover, device=coords.device, dtype=work_dtype
        )
        encoded = torch.cat((encoded, pad), dim=-1)
    return encoded.to(coords.dtype)


class _PatchConvStem(nn.Module):
    """Three-stage temporal convolutional stem over channel patches.

    For ``x`` of shape ``(B, C, T)`` and optional ``ch_mask`` ``(B, C)``:

    1. tokenize along time into ``S`` patches of length ``P``: ``(B, 1, C * S, P)``;
    2. apply three ``Conv2d -> GroupNorm -> activation`` stages striding each
       patch to 4 temporal bins of ``embed_dim // 4`` channels:
       ``(B, embed_dim // 4, C * S, 4)``;
    3. flatten the 4 bins and feature channels into ``(B, C * S, embed_dim)``.

    Parameters
    ----------
    embed_dim : int
        Output token embedding width (divisible by ``4 * norm_groups``).
    patch_size : int
        Time samples per patch (positive multiple of 4).
    norm_groups : int
        Number of groups for each ``GroupNorm`` layer.
    activation : type of torch.nn.Module
        Activation module class.
    on_non_divisible : {"pad", "crop", "error"}
        Patch tokenizer policy for non-divisible window lengths.
    """

    def __init__(
        self,
        embed_dim: int,
        patch_size: int,
        norm_groups: int,
        activation: type[nn.Module],
        on_non_divisible: str,
    ) -> None:
        super().__init__()
        out_channels = embed_dim // 4
        half_patch = patch_size // 2
        self.tokenizer = PatchTokenizer(
            patch_size=patch_size,
            n_times=patch_size,
            on_non_divisible=on_non_divisible,
        )
        self.proj_in = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=out_channels,
                kernel_size=(1, half_patch - 1),
                stride=(1, half_patch // 2),
                padding=(0, half_patch // 2 - 1),
            ),
            nn.GroupNorm(norm_groups, out_channels),
            activation(),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=(1, 3),
                stride=(1, 1),
                padding=(0, 1),
            ),
            nn.GroupNorm(norm_groups, out_channels),
            activation(),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=(1, 3),
                stride=(1, 1),
                padding=(0, 1),
            ),
            nn.GroupNorm(norm_groups, out_channels),
            activation(),
        )

    def forward(
        self, x: torch.Tensor, ch_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``(B, C, T)`` -> ``(B, C * S, embed_dim)``."""
        # Tokenize into patches: (B, C, T) -> (B, C, S, P)
        x = self.tokenizer(x)
        n_patches = x.shape[2]
        # Stack channel and patch axes as the 2-D height: (B, 1, C * S, P)
        x = x.flatten(1, 2).unsqueeze(1)
        if ch_mask is None:
            # Three Conv2d + GroupNorm + activation stages: (B, D // 4, C * S, 4)
            x = self.proj_in(x)
        else:
            # Exclude padded channel rows from GroupNorm statistics: (B, C * S)
            row_mask = ch_mask.repeat_interleave(n_patches, dim=1)
            for layer in self.proj_in:
                if hasattr(layer, "num_groups"):
                    x = masked_group_norm(
                        x,
                        layer.num_groups,
                        row_mask,
                        layer.weight,
                        layer.bias,
                        layer.eps,
                    )
                else:
                    x = layer(x)
        # Flatten temporal bins and feature channels: (B, C * S, 4, D // 4) -> (B, C * S, D)
        return x.permute(0, 2, 3, 1).flatten(2)


class _SpectralPatchEncoder(nn.Module):
    """Per-patch real-FFT magnitude and phase encoder.

    For ``x`` of shape ``(B, C, T)`` (already padded/cropped to ``S * P``):

    1. reshape into patches ``(B, C, S, P)`` and compute ``rfft`` via
       :func:`~braindecode.functional.spectral_input`;
    2. extract magnitude and stabilized phase ``(B, C, S, 2 * (P // 2 + 1))``
       with device-agnostic ``atan2`` so silent patches yield finite zero
       gradients and real negative bins map consistently to ``+pi``;
    3. project spectral features with a two-layer MLP and flatten to
       ``(B, C * S, embed_dim)``.

    Parameters
    ----------
    patch_size : int
        Number of samples per temporal patch.
    embed_dim : int
        Output embedding width.
    mlp_ratio : float
        Hidden expansion ratio of the spectral MLP.
    activation : type of torch.nn.Module
        Activation module class.
    """

    def __init__(
        self,
        patch_size: int,
        embed_dim: int,
        mlp_ratio: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        in_features = 2 * (patch_size // 2 + 1)
        self.frequency_to_embed = TimmMlp(
            in_features=in_features,
            hidden_features=int(mlp_ratio * in_features),
            out_features=embed_dim,
            act_layer=activation,
        )

    def forward(
        self, x: torch.Tensor, n_valid_times: int | None = None
    ) -> torch.Tensor:
        """``(B, C, T)`` -> ``(B, C * S, embed_dim)``."""
        batch_size, n_chans, n_times = x.shape
        if n_valid_times is None:
            n_valid_times = n_times
        if n_times % self.patch_size != 0:
            pad_size = self.patch_size - (n_times % self.patch_size)
            x = F.pad(x, (0, pad_size))
            n_times = x.shape[-1]
        n_patches = n_times // self.patch_size
        # Reshape into non-overlapping patches: (B, C, S, P)
        patches = x.reshape(batch_size, n_chans, n_patches, self.patch_size)

        # Real FFT along each patch: (B, C, S, P // 2 + 1) complex
        x_in = spectral_input(patches)
        spectrum = fft.rfft(x_in, dim=-1)

        # Zero exact-real DC / Nyquist imaginary roundoff and normalize -0.0 to +0.0
        imag = spectrum.imag.clone()
        imag[..., 0] = 0.0
        if self.patch_size % 2 == 0:
            imag[..., -1] = 0.0
        if n_times - n_valid_times == self.patch_size - 1:
            imag[..., -1, :] = 0.0
        imag = imag + 0.0
        real = spectrum.real

        # Magnitude and safe atan2 phase (zero gradient at exact silence): (B, C, S, F)
        sq_mag = real * real + imag * imag
        silent = sq_mag == 0
        magnitude = torch.where(
            silent,
            torch.zeros_like(real),
            torch.sqrt(torch.where(silent, torch.ones_like(real), sq_mag)),
        )
        phase = torch.atan2(
            torch.where(silent, imag.detach(), imag),
            torch.where(silent, torch.ones_like(real), real),
        )

        # Stabilize phase near the negative real branch cut and below machine roundoff
        epsilon = 2.0**-52 if x_in.dtype == torch.float64 else 2.0**-23
        roundoff = 32 * epsilon * x_in.abs().sum(dim=-1, keepdim=True)
        near_cut = (real < 0) & (imag.abs() <= roundoff)
        if not _is_onnx_export(x):
            near_cut = near_cut & (imag != 0)
        phase = phase.masked_fill(near_cut, torch.pi)
        phase = phase.masked_fill(magnitude <= roundoff, 0.0)

        # Concatenate magnitude and phase and map to embed_dim: (B, C * S, D)
        freq_features = torch.cat((magnitude, phase), dim=-1).to(x)
        return self.frequency_to_embed(freq_features).flatten(1, 2)


class _ChannelUnifier(nn.Module):
    """Topology-invariant learned-query channel unification module.

    For channel tokens ``x`` of shape ``(B * S, C, D)`` and optional
    ``key_padding_mask`` ``(B * S, C)``:

    1. normalize learned queries ``(B * S, Q, D)``, keys, and values;
    2. run multi-head cross-attention from queries to channels: ``(B * S, Q, D)``;
    3. apply a residual MLP and ``num_query_layers`` pre-norm self-attention
       layers across the ``Q`` queries: ``(B * S, Q, D)``.

    Parameters
    ----------
    num_queries : int
        Number of learned latent queries ``Q``.
    embed_dim : int
        Token and query width ``D``.
    num_heads : int
        Number of attention heads.
    ff_dim : int
        Hidden width of the FFN and query self-attention layers.
    num_query_layers : int
        Number of query self-attention encoder layers.
    drop_prob : float
        Dropout probability.
    activation : type of torch.nn.Module
        Activation module class.
    norm_layer : type of torch.nn.Module
        Normalization module class.
    """

    def __init__(
        self,
        num_queries: int,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        num_query_layers: int,
        drop_prob: float,
        activation: type[nn.Module],
        norm_layer: type[nn.Module],
    ) -> None:
        super().__init__()
        self.query_embed = nn.Parameter(torch.empty(1, num_queries, embed_dim))
        self.queries_norm = norm_layer(embed_dim)
        self.keys_norm = norm_layer(embed_dim)
        self.values_norm = norm_layer(embed_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=drop_prob,
            batch_first=True,
        )
        self.ffn = TimmMlp(
            in_features=embed_dim,
            hidden_features=ff_dim,
            out_features=embed_dim,
            act_layer=activation,
            drop=drop_prob,
            norm_layer=norm_layer,
        )
        layer_act = "gelu" if activation is nn.GELU else activation()
        self.query_self_attn = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=ff_dim,
                dropout=drop_prob,
                activation=layer_act,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=num_query_layers,
            enable_nested_tensor=False,
        )

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``(B * S, C, D)`` -> ``(B * S, Q, D)``."""
        batch_patches = x.shape[0]
        # Broadcast and normalize learned queries, keys, and values
        queries = self.queries_norm(self.query_embed.expand(batch_patches, -1, -1))
        keys = self.keys_norm(x)
        values = self.values_norm(x)
        # Cross-attend from Q queries to C channel tokens: (B * S, Q, D)
        out = self.cross_attention(
            query=queries,
            key=keys,
            value=values,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        # Residual feed-forward refinement: (B * S, Q, D)
        out = out + self.ffn(out)
        # Self-attention across the Q unified queries: (B * S, Q, D)
        return self.query_self_attn(out)


class _BidirectionalMamba(nn.Module):
    """Bidirectional (or unidirectional) Mamba-1 temporal mixer.

    For ``x`` of shape ``(B, S, d_model)``:

    1. run the forward selective state space scan ``mamba_fwd(x)``:
       ``(B, S, d_model)``;
    2. when ``bidirectional=True``, flip along the time axis, run
       ``mamba_rev``, flip back, and combine with the forward output via
       ``"add"`` or ``"ew_multiply"``: ``(B, S, d_model)``.

    Parameters
    ----------
    d_model : int
        Sequence feature width ``Q * embed_dim``.
    d_state : int
        SSM state dimension.
    d_conv : int
        Causal depthwise convolution kernel size.
    expand : int
        Inner width expansion factor.
    dt_rank : int
        Rank of the step-size projection.
    bidirectional : bool
        Whether to run both forward and reverse Mamba scans.
    bidirectional_strategy : {"add", "ew_multiply"}
        Combination operator for forward and reverse outputs.
    dt_min, dt_max, dt_init_floor : float
        Step-size initialization bounds and floor.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dt_rank: int,
        bidirectional: bool,
        bidirectional_strategy: str,
        dt_min: float,
        dt_max: float,
        dt_init_floor: float,
    ) -> None:
        super().__init__()
        self.bidirectional_strategy = bidirectional_strategy
        self.mamba_fwd = _SelectiveStateSpace(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dt_rank=dt_rank,
            dt_min=dt_min,
            dt_max=dt_max,
            dt_init_floor=dt_init_floor,
        )
        self.mamba_rev: _SelectiveStateSpace | None = (
            _SelectiveStateSpace(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dt_rank=dt_rank,
                dt_min=dt_min,
                dt_max=dt_max,
                dt_init_floor=dt_init_floor,
            )
            if bidirectional
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, S, d_model)`` -> ``(B, S, d_model)``."""
        # Forward temporal selective scan: (B, S, d_model)
        out = self.mamba_fwd(x)
        if self.mamba_rev is not None:
            # Reverse scan on time-flipped sequence, flipped back: (B, S, d_model)
            out_rev = self.mamba_rev(x.flip(dims=(1,))).flip(dims=(1,))
            if self.bidirectional_strategy == "add":
                out = out + out_rev
            else:
                out = out * out_rev
        return out


class _SelectiveStateSpace(nn.Module):
    """Pure-PyTorch Mamba-1 selective state space layer.

    For ``u`` of shape ``(B, S, d_model)`` with ``d_inner = expand * d_model``:

    1. ``in_proj`` maps ``u`` to signal branch ``x`` and gate ``z``, each
       ``(B, S, d_inner)``;
    2. causal depthwise ``conv1d`` and ``SiLU`` transform ``x``:
       ``(B, S, d_inner)``;
    3. ``x_proj`` produces low-rank step-size input ``dt_in``, input projection
       ``B``, and output projection ``C``; ``dt_proj`` + ``softplus`` yields
       positive step sizes ``dt`` of shape ``(B, S, d_inner)``;
    4. ``_selective_scan`` integrates the diagonal state recurrence with
       ``A = -exp(A_log)`` and skip ``D`` in at least float32, multiplies by
       ``SiLU(z)``, and ``out_proj`` maps back to ``(B, S, d_model)``.

    Parameters
    ----------
    d_model : int
        Input and output feature width.
    d_state : int
        SSM latent state size per channel.
    d_conv : int
        Causal depthwise convolution kernel size.
    expand : int
        Inner width expansion factor.
    dt_rank : int
        Rank of the step-size projection.
    dt_min, dt_max, dt_init_floor : float
        Step-size initialization bounds and floor.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dt_rank: int,
        dt_min: float,
        dt_max: float,
        dt_init_floor: float,
    ) -> None:
        super().__init__()
        d_inner = expand * d_model
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.dt_init_floor = dt_init_floor

        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=d_conv,
            groups=d_inner,
            padding=d_conv - 1,
            bias=True,
        )
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        self.A_log = nn.Parameter(torch.empty(d_inner, d_state))
        self.D = nn.Parameter(torch.empty(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize ``dt_proj``, ``A_log``, and ``D`` following Mamba-1."""
        dt_init_std = self.dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        with torch.no_grad():
            dt = torch.exp(
                torch.rand(
                    self.d_inner,
                    device=self.dt_proj.bias.device,
                    dtype=torch.float32,
                )
                * (math.log(self.dt_max) - math.log(self.dt_min))
                + math.log(self.dt_min)
            ).clamp(min=self.dt_init_floor)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_proj.bias.copy_(inv_dt.to(dtype=self.dt_proj.bias.dtype))
            a_vals = torch.arange(
                1,
                self.d_state + 1,
                device=self.A_log.device,
                dtype=self.A_log.dtype,
            )
            self.A_log.copy_(torch.log(a_vals).unsqueeze(0).expand(self.d_inner, -1))
            self.D.fill_(1.0)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """``(B, S, d_model)`` -> ``(B, S, d_model)``."""
        n_steps = u.shape[1]
        # Project input into SSM branch x and multiplicative gate z: 2 x (B, S, d_inner)
        x, z = self.in_proj(u).split((self.d_inner, self.d_inner), dim=-1)

        # Causal depthwise Conv1d + SiLU along time: (B, S, d_inner)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :n_steps].transpose(1, 2))

        # Input-dependent step size dt and state projections B, C
        # dt_in: (B, S, dt_rank), b_ssm & c_ssm: (B, S, d_state)
        dt_in, b_ssm, c_ssm = self.x_proj(x).split(
            (self.dt_rank, self.d_state, self.d_state), dim=-1
        )
        # Positive discretization step sizes: (B, S, d_inner)
        dt = self.dt_proj(dt_in)

        # Run selective scan in at least float32 for numerical stability
        scan_dtype = torch.promote_types(u.dtype, torch.float32)
        dt_scan = F.softplus(dt.to(scan_dtype))
        a_neg = -torch.exp(self.A_log.to(scan_dtype))
        y = _selective_scan(
            x.to(scan_dtype),
            dt_scan,
            a_neg,
            b_ssm.to(scan_dtype),
            c_ssm.to(scan_dtype),
            self.D.to(scan_dtype),
        )

        # Gate with SiLU(z) and project back to d_model: (B, S, d_model)
        y = (y * F.silu(z.to(scan_dtype))).to(u.dtype)
        return self.out_proj(y)


def _selective_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    a_neg: torch.Tensor,
    b_ssm: torch.Tensor,
    c_ssm: torch.Tensor,
    d_skip: torch.Tensor,
) -> torch.Tensor:
    """Selective state space scan of Mamba-1 along the time axis.

    For ``x`` and ``dt`` of shape ``(B, S, d_inner)``, ``a_neg`` of shape
    ``(d_inner, d_state)``, ``b_ssm`` and ``c_ssm`` of shape ``(B, S, d_state)``,
    and ``d_skip`` of shape ``(d_inner,)``:

    ``h_t = exp(dt_t * a_neg) * h_{t-1} + dt_t * x_t * b_t``,
    ``y_t = sum_n(h_{t, n} * c_{t, n}) + d_skip * x_t``.

    Returns ``(B, S, d_inner)``.
    """
    batch_size, n_steps, d_inner = x.shape
    d_state = a_neg.shape[1]

    # Precompute discretized transition and input drive across all steps: (B, S, d_inner, d_state)
    d_a = torch.exp(dt.unsqueeze(-1) * a_neg)
    d_b_x = (dt * x).unsqueeze(-1) * b_ssm.unsqueeze(2)

    # Recurrent state integration over the S patches: state (B, d_inner, d_state)
    state = x.new_zeros(batch_size, d_inner, d_state)
    outputs: list[torch.Tensor] = []
    for step in range(n_steps):
        state = d_a[:, step] * state + d_b_x[:, step]
        # Readout inner product with C_t: (B, d_inner)
        outputs.append((state * c_ssm[:, step].unsqueeze(1)).sum(dim=-1))

    # Stack across time and add direct skip connection: (B, S, d_inner)
    return torch.stack(outputs, dim=1) + x * d_skip


class _QueryClassifier(nn.Module):
    """Learned-query temporal aggregation and MLP classification head.

    For ``x`` of shape ``(B, S, embed_dim)``:

    1. attend from a single learned query ``(B, 1, embed_dim)`` to all ``S``
       temporal latent tokens: ``(B, embed_dim)``;
    2. map the pooled representation to ``num_classes`` logits via a two-layer
       MLP: ``(B, num_classes)``.

    Parameters
    ----------
    embed_dim : int
        Width of the temporal latent tokens (``num_queries * embed_dim``).
    num_heads : int
        Number of attention heads.
    num_classes : int
        Number of output logits or regression targets.
    mlp_ratio : float
        Hidden expansion ratio of the readout MLP.
    drop_prob : float
        Dropout probability in the attention and MLP layers.
    activation : type of torch.nn.Module
        Activation module class.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_classes: int,
        mlp_ratio: float,
        drop_prob: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.decoder_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=drop_prob,
            batch_first=True,
        )
        self.decoder_ffn = TimmMlp(
            in_features=embed_dim,
            hidden_features=int(embed_dim * mlp_ratio),
            out_features=num_classes,
            act_layer=activation,
            drop=drop_prob,
        )
        self.learned_agg = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.reset_agg_query()

    def reset_agg_query(self) -> None:
        """Draw the learned temporal aggregation query from ``N(0, 1)``."""
        nn.init.normal_(self.learned_agg)

    def reset_parameters(self) -> None:
        """Reset the aggregation query during model-wide ``reset_parameters()``."""
        self.reset_agg_query()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, S, embed_dim)`` -> ``(B, num_classes)``."""
        # Expand learned query across the batch: (B, 1, embed_dim)
        query = self.learned_agg.expand(x.shape[0], -1, -1)
        # Cross-attend across the S temporal tokens: (B, 1, embed_dim) -> (B, embed_dim)
        pooled = self.decoder_attn(query=query, key=x, value=x, need_weights=False)[0][
            :, 0, :
        ]
        # Map pooled latent representation to output logits: (B, num_classes)
        return self.decoder_ffn(pooled)
