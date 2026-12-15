# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
# License: USC academic, non-commercial; see NOTICE.txt.
"""BaRISTA, adapted from https://github.com/ShanechiLab/BaRISTA."""

from __future__ import annotations

from functools import partial
from typing import Optional

import torch
from einops.layers.torch import Rearrange
from torch import nn

from braindecode.functional import (
    apply_rotary,
    check_ch_mask,
    init_weights_,
    masked_mean,
    patch_count,
    rotary_angles,
    rotary_frequencies,
    scaled_dot_product_attention,
)
from braindecode.functional.patches import _check_on_non_divisible
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import extract_channel_locations_from_chs_info
from braindecode.modules import GatedLinearUnit, PatchTokenizer

# Weight initialization of the reference implementation.
_init_weights = partial(
    init_weights_, weights={nn.Conv2d: nn.init.kaiming_normal_}, norms=()
)


class BaRISTA(EEGModuleMixin, nn.Module, license="other"):
    r"""BaRISTA from Oganesian et al (2025) [Oganesian2025]_.

    :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model`
    :bdg-dark-line:`Channel`

    .. versionadded:: 2.0

    BaRISTA encodes intracranial EEG with a shared temporal CNN and joint
    space-time attention. Its spatial embeddings use electrode coordinates,
    atlas parcels or lobes. This class provides the encoder and a classification
    head; it does not implement the masked pretraining objective.

    .. figure:: ../_static/model/barista.jpeg
       :align: center
       :alt: BaRISTA pretraining with coordinate, parcel or lobe embeddings,
             followed by fine-tuning on a new subject.
       :width: 90%

       Overview from the `authors' repository
       <https://github.com/ShanechiLab/BaRISTA/tree/83b27375eba60e9eba9da4e7dd8fb283baace376>`_.
       The figure includes pretraining, which is outside this implementation.

    .. rubric:: Architecture Overview

    For patch :math:`i` of channel :math:`j`, the temporal CNN and projection
    :math:`\mathcal{F}` produce a token. The spatial embedding is added before
    attention:

    .. math::
        \mathbf{S}_{ij} = \mathcal{F}(\mathbf{P}_{ij}) + \mathbf{E}_{sp(j)}.

    Tokens are ordered by patch, then channel:

    .. math::
        \mathbf{S} = [\mathbf{S}_{11}, \ldots, \mathbf{S}_{1C}, \mathbf{S}_{21},
        \ldots, \mathbf{S}_{nC}].

    Each attention layer therefore connects all electrodes and time patches.

    .. rubric:: Macro Components

    - ``patch_tokenizer``, ``temporal_encoder`` and ``temporal_pooler`` split
      each channel into patches, apply ``cnn_depth + 1`` residual CNN blocks,
      then project each patch to ``d_model`` features. Each block has two
      dilated convolutions with parameter-free temporal LayerNorm and GELU.
      Dilation doubles between blocks; channels are encoded independently.
    - ``spatial_emb`` adds a learned vector to each electrode's tokens.
      Coordinate mode sums three embedding lookups. Parcel and lobe modes use
      one table, so electrodes assigned to the same region share an embedding.
    - ``backbone`` applies ``n_layers`` pre-norm blocks with RMSNorm, rotary
      self-attention and a GELU-gated feed-forward network by default. All
      channels in a patch share its rotary position.
    - ``token_pooling`` reduces the sequence by a learned linear combination
      or a mean. ``final_layer`` maps the resulting vector to class logits.
      Learned pooling fixes the number of tokens; mean pooling permits it to
      vary between recordings.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal encoding uses non-overlapping patches and patch-index rotary
      embeddings. By default a trailing partial patch is right zero-padded;
      ``on_non_divisible="crop"`` drops it, as the reference does.
    - Spatial encoding uses dataset-provided coordinate or region indices.
      ``spatial_scale="none"`` disables it.
    - The CNN operates on waveforms. There is no explicit spectral transform.

    .. rubric:: Additional Mechanisms

    Supply ``spatial_indices`` in input-channel order. NEMAR dataset
    ``nm000253`` provides Brain Treebank's indices in ``electrodes.tsv``:
    ``x, y, z`` for coordinates, ``barista_parcel_index`` for parcels and
    ``barista_lobe_index`` for lobes. Region index 0 denotes an unknown region
    and contributes no spatial embedding. The coordinate fallback bins finite,
    same-frame MNE positions onto a centred 1 mm grid. Use the dataset's indices
    with the released weights: the MNE fallback does not recover Brain
    Treebank's coordinate convention.

    With ``pooling="mean"``, channel counts and window lengths can vary between
    batches (with ``on_non_divisible="crop"``, provided each window contains a
    full patch). Pass each recording's
    indices to :meth:`forward`; otherwise it uses the constructor's indices
    or MNE positions. To mix montages in one batch, zero-pad the channels to
    the largest montage (e.g. with :func:`~braindecode.datasets.pad_channels_collate`)
    and pass per-sample indices with the ``ch_mask`` of real channels (with
    ``pooling="mean"``); padded tokens are masked out of attention and pooling.
    The encoder uses PyTorch
    attention on separate batch items, corresponding to the reference's
    block-diagonal attention mask.

    **Pre-trained weights**

    The three released encoders are published as ``braindecode/BaRISTA-coords``,
    ``braindecode/BaRISTA-parcels`` and ``braindecode/BaRISTA-lobes``. Each
    repository also holds ``convert_barista_weights.py``, the script that
    produced it: it downloads the release from a pinned source revision, checks
    the SHA-256 hash, renames tensors, combines the gated projections and checks
    encoder tokens against the released forward equations on float32 CPU inputs
    (explicit PyTorch attention in place of xformers; downstream accuracy and
    mixed precision are not tested). Load one and supply the montage indices of
    the batch:

    .. code-block:: python

        model = BaRISTA.from_pretrained("braindecode/BaRISTA-parcels", n_chans=64)
        logits = model(x, spatial_indices=parcel_indices)

    They pool by mean, so one encoder serves any montage and window length.
    The releases contain no downstream head: pooling and classifier weights in
    the converted models are newly initialized and require fine-tuning.

    `License <https://github.com/ShanechiLab/BaRISTA/blob/master/LICENSE.md>`_
    (non-commercial).

    Parameters
    ----------
    spatial_scale : {"coords", "parcels", "lobes", "none"}
        Spatial embedding scale, which sets the embedding tables. Coordinate
        mode falls back to ``chs_info`` when ``spatial_indices`` is omitted.
    spatial_indices : list of int or list of list of int, optional
        Dataset-provided embedding indices in input-channel order, used for
        batches whose :meth:`forward` does not pass its own. Shape
        ``(n_chans, 3)`` for coordinates, with values in ``[0, coord_bins)``;
        shape ``(n_chans,)`` for parcels or lobes, with values in ``[0, 121)``
        or ``[0, 21)`` respectively. Region index 0 denotes unknown. Use the
        dataset's BaRISTA index mapping, not arbitrary atlas label numbers.
    coord_bins : int
        Number of slots per coordinate axis, default 200. Also the grid width
        in millimetres when deriving indices from ``chs_info``.
    patch_size : int
        Number of samples per temporal patch, default 512 (250 ms at the
        paper's 2048 Hz).
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How :class:`~braindecode.modules.PatchTokenizer` treats a time axis that
        is not a multiple of ``patch_size`` (right zero-pad, crop, or raise).
        The reference implementation crops (``"crop"``: the trailing samples
        are lost); both give the same model and output when ``n_times`` is a
        multiple of ``patch_size``.
    d_model : int
        Token embedding dimension.
    n_layers : int
        Number of transformer encoder blocks.
    num_heads : int
        Number of attention heads.
    mlp_ratio : int
        Hidden dimension of the feed-forward blocks, as a multiple of
        ``d_model``.
    cnn_depth : int
        Number of hidden blocks of the dilated CNN temporal encoder; the
        encoder has ``cnn_depth + 1`` blocks in total, the last one mapping
        back to a univariate signal.
    cnn_channels : int
        Number of feature maps of the hidden blocks of the dilated CNN.
    cnn_kernel_size : int
        Convolution width of the dilated CNN.
    pooling : {"learned", "mean"}
        Token aggregation before the head. ``"learned"`` reproduces the paper's
        finetuning protocol, a bias-free linear combination of the tokens, and
        requires the same total token count as at construction. ``"mean"``
        averages tokens and accepts different montages and window lengths.
    drop_prob : float
        Dropout rate used in the encoder.
    activation : type[nn.Module]
        Activation layer class of the feed-forward blocks, default
        :class:`~torch.nn.GELU`.

    References
    ----------
    .. [Oganesian2025] Oganesian, L. L., Hashemi, S. & Shanechi, M. M. (2025).
       BaRISTA: Brain scale informed spatiotemporal representation of human
       intracranial neural activity. Advances in Neural Information Processing
       Systems 38. https://arxiv.org/abs/2512.12135
    """

    _time_axis = "fixed"  # fixed: token_pooling.weight
    _channel_axis = "fixed"  # fixed: token_pooling.weight

    # Configs and checkpoints saved before ``on_non_divisible`` existed cropped.
    _legacy_on_non_divisible = "crop"

    def __init__(
        self,
        # --- signal-related (handled by EEGModuleMixin) ---
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        # --- model hyperparameters (defaults: the published BaRISTA) ---
        *,
        spatial_scale: str = "coords",
        spatial_indices: list[int] | list[list[int]] | None = None,
        coord_bins: int = 200,
        patch_size: int = 512,
        on_non_divisible: str = "pad",
        d_model: int = 64,
        n_layers: int = 12,
        num_heads: int = 4,
        mlp_ratio: int = 4,
        cnn_depth: int = 4,
        cnn_channels: int = 5,
        cnn_kernel_size: int = 3,
        pooling: str = "learned",
        drop_prob: float = 0.1,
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

        if spatial_scale not in ("coords", "parcels", "lobes", "none"):
            raise ValueError(
                f"spatial_scale must be one of 'coords', 'parcels', 'lobes' or "
                f"'none', got {spatial_scale!r}."
            )
        if pooling not in ("learned", "mean"):
            raise ValueError(f"pooling must be 'learned' or 'mean', got {pooling!r}.")
        for name, value in {
            "patch_size": patch_size,
            "d_model": d_model,
            "num_heads": num_heads,
            "n_layers": n_layers,
            "mlp_ratio": mlp_ratio,
            "cnn_channels": cnn_channels,
            "cnn_kernel_size": cnn_kernel_size,
            "coord_bins": coord_bins,
            "n_chans": self.n_chans,
            "n_outputs": self.n_outputs,
        }.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if cnn_depth < 0:
            raise ValueError(f"cnn_depth must be non-negative, got {cnn_depth}.")
        _check_on_non_divisible(on_non_divisible)
        if d_model % num_heads:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})."
            )
        if (d_model // num_heads) % 2:
            raise ValueError(
                f"The attention head dimension (d_model // num_heads = "
                f"{d_model // num_heads}) must be even for the rotary embedding."
            )

        self.spatial_scale = spatial_scale
        self.coord_bins = coord_bins
        self.patch_size = patch_size
        self.on_non_divisible = on_non_divisible
        self.d_model = d_model
        self.n_layers = n_layers
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.pooling = pooling
        self.drop_prob = drop_prob
        self.activation = activation

        # ceil(n_times / patch_size) with "pad"; floor with "crop" (the
        # reference: trailing samples dropped, raises below one patch); exact
        # with "error" (raises otherwise). The learned pooling is sized to it.
        self.n_patches = patch_count(self.n_times, patch_size, on_non_divisible)

        self.patch_tokenizer = PatchTokenizer(
            patch_size=patch_size,
            n_times=self.n_times,
            on_non_divisible=on_non_divisible,
            output_order="patch_channel",
        )
        # Every (patch, channel) pair is encoded independently, so the grid is
        # folded into the height axis of a single-channel 2D convolution, which
        # only ever slides along time. Folding patches before channels is what
        # makes the sequence time-space interleaved, as in Eq. 1 of the paper.
        self.fold_grid = Rearrange("batch patch chan time -> batch 1 (patch chan) time")
        channels = [1] + [cnn_channels] * cnn_depth + [1]
        self.temporal_encoder = nn.Sequential(
            *[
                _DilatedConvBlock(
                    in_channels=before,
                    out_channels=after,
                    kernel_size=cnn_kernel_size,
                    dilation=2**i,
                    norm_size=patch_size,
                    final=i == cnn_depth,
                )
                for i, (before, after) in enumerate(zip(channels, channels[1:]))
            ]
        )
        self.unfold_grid = Rearrange("batch 1 seq time -> batch seq time")
        self.temporal_pooler = nn.Linear(patch_size, d_model, bias=False)

        self.spatial_emb = self._build_spatial_embedding(spatial_scale, spatial_indices)

        self.backbone = _Transformer(
            d_model=d_model,
            n_layers=n_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_prob=drop_prob,
            activation=activation,
        )

        self.n_tokens = self.n_patches * self.n_chans
        self.token_pooling = (
            nn.Linear(self.n_tokens, 1, bias=False) if pooling == "learned" else None
        )
        self.final_layer = nn.Linear(d_model, self.n_outputs)
        self._n_times_step = patch_size
        if pooling == "mean":
            self._time_axis = "free"
            self._min_n_times = 1 if on_non_divisible == "pad" else patch_size
        self._init_parameters()

    def _accepts_any_n_chans(self, args: tuple, kwargs: dict) -> bool:
        if super()._accepts_any_n_chans(args, kwargs):
            return True
        if self.token_pooling is not None:
            return False
        spatial = self._call_arg(args, kwargs, "spatial_indices")
        ch_mask = self._call_arg(args, kwargs, "ch_mask")
        return spatial is not None or (ch_mask is not None and self.spatial_emb is None)

    def _init_parameters(self) -> None:
        """Model-specific initialization (see ``reset_parameters``)."""
        self.apply(_init_weights)

    def _build_spatial_embedding(
        self,
        spatial_scale: str,
        spatial_indices: list[int] | list[list[int]] | None,
    ) -> _SpatialEmbedding | None:
        """Build spatial tables with optional dataset or MNE-derived indices."""
        if spatial_scale == "none":
            return None
        is_coords = spatial_scale == "coords"
        n_slots = {"coords": self.coord_bins, "parcels": 121, "lobes": 21}[
            spatial_scale
        ]
        indices = (
            torch.as_tensor(spatial_indices) if spatial_indices is not None else None
        )
        if indices is None and is_coords:
            locations = extract_channel_locations_from_chs_info(
                self._chs_info, num_channels=self.n_chans
            )
            if locations is not None and len(locations) == self.n_chans:
                positions = torch.as_tensor(locations, dtype=torch.float32)
                if not positions.isfinite().all():
                    raise ValueError("chs_info positions must be finite.")
                if len({ch.get("coord_frame") for ch in self.chs_info}) > 1:
                    raise ValueError(
                        "chs_info must use the same coordinate frame for all channels."
                    )
                # MNE positions are RAS metres; negated they are (left, posterior,
                # inferior). Reorder to the (left, inferior, posterior) columns of
                # the released coordinate tables (upstream
                # braintreebank_data_helpers.py:365, NEMAR nm000253 electrodes).
                positions = positions[:, [0, 2, 1]]
                indices = (-1000 * positions).round() + self.coord_bins // 2
                indices = indices.clamp(0, self.coord_bins - 1)
        if indices is not None:
            expected = (self.n_chans, 3) if is_coords else (self.n_chans,)
            if tuple(indices.shape) != expected:
                raise ValueError(f"spatial_indices must have shape {expected}.")
            if (
                indices.is_complex()
                or indices.dtype == torch.bool
                or (indices < 0).any()
                or (indices >= n_slots).any()
                or (indices != indices.long()).any()
            ):
                raise ValueError(
                    f"spatial_indices must contain integers in [0, {n_slots})."
                )
            indices = indices.long()
        return _SpatialEmbedding(
            d_model=self.d_model,
            n_slots=n_slots,
            n_dims=3 if is_coords else 1,
            padding_idx=None if is_coords else 0,
            default_indices=indices,
        )

    def reset_head(self, n_outputs: int) -> None:
        """Replace the linear classification head for a new ``n_outputs``."""
        self._set_n_outputs(n_outputs)
        self.final_layer = nn.Linear(
            self.d_model,
            n_outputs,
            device=self.final_layer.weight.device,
            dtype=self.final_layer.weight.dtype,
        ).train(self.training)

    def forward(
        self,
        x: torch.Tensor,
        spatial_indices: Optional[torch.Tensor] = None,
        return_features: bool = False,
        ch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Encode an iEEG batch into class logits.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, n_chans, n_times)``.
        spatial_indices : torch.Tensor, optional
            Embedding indices of this batch's montage, of shape ``(n_chans, 3)``
            for ``spatial_scale="coords"`` and ``(n_chans,)`` otherwise, shared
            by every sample, or with one montage per sample, of shape
            ``(batch, n_chans, 3)`` and ``(batch, n_chans)`` respectively.
            Defaults to the montage resolved at construction, which only fits
            the construction-time channel count.
        return_features : bool
            Return the pooled embedding instead of logits.
        ch_mask : torch.Tensor, optional
            ``(batch, n_chans)`` mask of real channels, see
            :func:`~braindecode.functional.check_ch_mask`. Padded channels affect no output; their
            spatial indices only need to be valid (e.g. 0). Needs ``pooling="mean"``.

        Returns
        -------
        torch.Tensor or dict
            Logits of shape ``(batch, n_outputs)``, or a dictionary containing
            ``features`` of shape ``(batch, d_model)``, ``cls_token=None`` and
            ``tokens``, the backbone output ``(batch, n_chans, n_patches,
            d_model)``, zero for padded channels.
        """
        if x.ndim != 3:
            raise ValueError("Expected input of shape (batch, n_chans, n_times).")
        mask = check_ch_mask(ch_mask, x)
        if mask is not None and self.token_pooling is not None:
            raise ValueError(
                "ch_mask needs pooling='mean': the learned pooling is tied to the "
                "token grid."
            )
        n_chans = x.shape[1]

        patches = self.patch_tokenizer(x)
        n_patches = patches.shape[1]
        token_mask: Optional[torch.Tensor] = None
        if mask is not None:
            # The CNN runs on the padding: zeros keep NaN out of the attention.
            patches = patches.masked_fill(~mask[:, None, :, None], 0.0)
            token_mask = mask.repeat(1, n_patches)  # Patch-major, like the tokens.
        patches = self.fold_grid(patches)
        patches = self.temporal_encoder(patches)
        patches = self.unfold_grid(patches)
        tokens = self.temporal_pooler(patches)

        if self.spatial_emb is not None:
            spatial = self.spatial_emb(spatial_indices)
            if spatial.shape[-2] != n_chans:
                raise ValueError(
                    f"Got spatial indices for {spatial.shape[-2]} channels but "
                    f"input with {n_chans}; pass the spatial_indices of this "
                    f"recording to forward."
                )
            # Shared or per-sample montage, tiled over the patch-major tokens.
            if spatial.dim() == 2:
                tokens = tokens + spatial.repeat(n_patches, 1)[None]
            else:
                if spatial.shape[0] != x.shape[0]:
                    raise ValueError(
                        f"Got spatial indices for batch size {spatial.shape[0]} "
                        f"but input with batch size {x.shape[0]}."
                    )
                tokens = tokens + spatial.repeat(1, n_patches, 1)

        latents = self.backbone(tokens, n_chans, token_mask)

        if self.token_pooling is not None:
            if latents.shape[1] != self.n_tokens:
                raise ValueError(
                    f"pooling='learned' reads out a fixed grid of "
                    f"{self.n_tokens} tokens but got {latents.shape[1]}; use "
                    f"pooling='mean' to accept other channel counts and window "
                    f"lengths."
                )
            features = self.token_pooling(latents.transpose(1, 2)).squeeze(dim=-1)
        else:
            features = masked_mean(latents, token_mask, [1])
        if not torch.jit.is_scripting() and return_features:
            # Patch-major tokens -> (batch, n_chans, n_patches, d_model).
            tokens = latents.unflatten(1, (n_patches, n_chans)).transpose(1, 2)
            if mask is not None:
                tokens = tokens.masked_fill(~mask[:, :, None, None], 0.0)
            return {"features": features, "cls_token": None, "tokens": tokens}
        return self.final_layer(features)


class _SpatialEmbedding(nn.Module):
    """Sum of one learned embedding table per spatial dimension.

    The tables are indexed at call time, so one model encodes the montage of
    whichever recording the batch comes from.
    """

    def __init__(
        self,
        d_model: int,
        n_slots: int,
        n_dims: int,
        padding_idx: int | None,
        default_indices: torch.Tensor | None,
    ):
        super().__init__()
        self.n_dims = n_dims
        self.default_indices: Optional[torch.Tensor]
        self.register_buffer("default_indices", default_indices, persistent=False)
        self.tables = nn.ModuleList(
            [
                nn.Embedding(n_slots, d_model, padding_idx=padding_idx)
                for _ in range(n_dims)
            ]
        )

    def forward(self, indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return the ``(n_chans, d_model)`` spatial encoding of a montage.

        Per-sample indices give ``(batch, n_chans, d_model)``, one montage per sample.
        """
        # The default indices were range-checked at construction.
        given = indices is not None
        if indices is None:
            default = self.default_indices
            if default is None:
                raise ValueError(
                    "No spatial indices available: pass spatial_indices to "
                    "forward, or build the model with spatial_indices or with "
                    "chs_info positions."
                )
            indices = default
        if indices.dtype != torch.long and indices.dtype != torch.int:
            raise ValueError("spatial_indices must be an integer tensor.")
        # One trailing column per spatial dimension; region scales omit it.
        grid = indices.unsqueeze(-1) if self.n_dims == 1 else indices
        if (grid.dim() != 2 and grid.dim() != 3) or grid.shape[-1] != self.n_dims:
            raise ValueError(
                "spatial_indices must have shape (n_chans, 3) or "
                "(batch, n_chans, 3) for coordinates and (n_chans,) or "
                "(batch, n_chans) for region scales."
            )
        # Value check only in eager mode: it branches on tensor data, which
        # TorchScript, torch.export and torch.compile graphs cannot express.
        # Before the move, so indices passed on the CPU are read on the CPU.
        if not torch.jit.is_scripting():
            if given and not torch.compiler.is_compiling():
                n_slots = self.tables[0].num_embeddings
                if bool((grid < 0).any()) or bool((grid >= n_slots).any()):
                    raise ValueError(
                        f"spatial_indices must contain integers in [0, {n_slots})."
                    )
        grid = grid.to(self.tables[0].weight.device)
        return torch.stack(
            [table(grid[..., dim]) for dim, table in enumerate(self.tables)]
        ).sum(dim=0)


class _DilatedConvBlock(nn.Module):
    """Two dilated convolutions over time with a residual stream."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        norm_size: int,
        final: bool,
    ):
        super().__init__()
        self.conv1 = _SamePadConv(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = _SamePadConv(out_channels, out_channels, kernel_size, dilation)
        # Parameter-free, so one instance is shared by both halves of the block.
        self.norm = nn.LayerNorm(norm_size, elementwise_affine=False)
        self.activation = nn.GELU()
        self.projector: nn.Module
        if in_channels != out_channels or final:
            self.projector = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.projector = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.projector(x)
        x = self.activation(self.norm(self.conv1(x)))
        return self.activation(self.norm(self.conv2(x))) + residual


class _SamePadConv(nn.Module):
    """Dilated convolution along time that preserves the input length."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, dilation: int
    ):
        super().__init__()
        receptive_field = (kernel_size - 1) * dilation + 1
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(1, kernel_size),
            padding=(0, receptive_field // 2),
            dilation=(1, dilation),
        )
        # For even kernels, the reference crops the rightmost sample. Native
        # padding="same" pads on the opposite side and changes alignment.
        self.remove = 1 - receptive_field % 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.remove > 0:
            x = x[..., : -self.remove]
        return x


class _Transformer(nn.Module):
    """Stack of pre-norm transformer blocks over the interleaved token sequence."""

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        num_heads: int,
        mlp_ratio: int,
        drop_prob: float,
        activation: type[nn.Module],
    ):
        super().__init__()
        head_dim = d_model // num_heads
        inv_freq = rotary_frequencies(head_dim)
        self.inv_freq: torch.Tensor
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.layers = nn.ModuleList(
            [
                _TransformerEncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    drop_prob=drop_prob,
                    activation=activation,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.RMSNorm(d_model, eps=1e-8)

    def forward(
        self, x: torch.Tensor, n_chans: int, key_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # All channels of a patch share the patch index as their position, and
        # the grid is only known here, so the angles are built per call.
        n_patches = x.shape[1] // n_chans
        positions = torch.arange(
            n_patches, device=self.inv_freq.device, dtype=self.inv_freq.dtype
        )
        angles = rotary_angles(positions, self.inv_freq, interleaved=False)
        angles = angles.repeat_interleave(n_chans, dim=0)
        cos = angles.cos()[None, None]
        sin = angles.sin()[None, None]
        # Padded tokens still attend, but no token attends to them.
        attn_mask: Optional[torch.Tensor] = None
        if key_mask is not None:
            attn_mask = key_mask[:, None, None, :]
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask)
        return self.norm(x)


class _TransformerEncoderLayer(nn.Module):
    """Pre-norm block: rotary self-attention then a gated feed-forward."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mlp_ratio: int,
        drop_prob: float,
        activation: type[nn.Module],
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model, eps=1e-8)
        self.self_attn = _RotarySelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            drop_prob=drop_prob,
        )
        self.dropout = nn.Dropout(drop_prob)
        self.norm2 = nn.RMSNorm(d_model, eps=1e-8)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * mlp_ratio * d_model),
            GatedLinearUnit(activation),
            nn.Dropout(drop_prob),
            nn.Linear(mlp_ratio * d_model, d_model),
            nn.Dropout(drop_prob),
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.dropout(self.self_attn(self.norm1(x), cos, sin, attn_mask))
        return x + self.mlp(self.norm2(x))


class _RotarySelfAttention(nn.Module):
    """Multi-head self-attention with rotary embeddings on the patch index."""

    def __init__(self, d_model: int, num_heads: int, drop_prob: float):
        super().__init__()
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=True)
        self.dropout = nn.Dropout(drop_prob)
        self.split_heads = Rearrange(
            "batch seq (heads dim) -> batch heads seq dim", heads=num_heads
        )
        self.merge_heads = Rearrange("batch heads seq dim -> batch seq (heads dim)")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        query, key, value = self.qkv_proj(x).chunk(3, dim=-1)
        query = self.split_heads(query)
        key = self.split_heads(key)
        value = self.split_heads(value)

        cos, sin = cos.to(query.dtype), sin.to(query.dtype)
        query = apply_rotary(query, cos, sin, interleaved=False)
        key = apply_rotary(key, cos, sin, interleaved=False)

        # Dropout falls on the attention output rather than on the weights,
        # through dropout_p, because the reference disables the latter outright.
        attention = scaled_dot_product_attention(query, key, value, attn_mask=attn_mask)
        attention = self.dropout(attention)
        attention = self.merge_heads(attention)
        return self.o_proj(attention)
