# Reference: facebookresearch/neuroai, NeuralTrain ConvStackPatchCnn (MIT).
# Copyright Meta Platforms, Inc. and affiliates.
"""Universal Brain Model encoders for five recording modalities."""

import math
from pathlib import Path
from typing import Optional

import mne
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from braindecode.functional import check_ch_mask, check_n_chans
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    extract_channel_locations_from_chs_info,
    warn_if_sfreq_differs,
)
from braindecode.modules import FeedForwardBlock, MultiHeadAttention
from braindecode.modules.layers import PreNormTransformerBlock, RMSNorm


class _EEGPatchProjection(nn.Module):
    """Project each half-second EEG, MEG or iEEG patch into the transformer embedding space.

    Each channel is right-padded to a whole half-second patch. Four convolution,
    GroupNorm and GELU stages encode each patch independently before projection.
    """

    def __init__(self, samples_per_patch: int, width: int):
        super().__init__()
        self.samples_per_patch = samples_per_patch
        layers = []
        in_channels = 1
        for kernel, stride in ((9, 5), (7, 4), (3, 2), (3, 2)):
            layers.extend(
                [
                    nn.Conv1d(in_channels, 128, kernel, stride, padding=kernel // 2),
                    nn.GroupNorm(8, 128),
                    nn.GELU(),
                ]
            )
            in_channels = 128
        self.layers = nn.Sequential(*layers)
        self.proj = nn.Linear(128 * math.ceil(samples_per_patch / 80), width)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, samples = x.shape
        if samples == 0:
            raise ValueError("An EEG window needs at least one sample.")
        width = self.samples_per_patch
        count = (samples + width - 1) // width
        padded = F.pad(x, (0, count * width - samples)).contiguous()
        # Keep non-overlapping patches contiguous for the convolution.
        patches = padded.as_strided(
            (batch * channels * count, 1, width), (width, width, 1)
        )
        features = self.layers(patches).flatten(1)
        return self.proj(features).reshape(batch, channels, count, -1)


class _UniversalBrainModelEncoder(nn.Module):
    """Shared transformer, position embeddings and register tokens."""

    def __init__(
        self,
        n_layers: int,
        activation: type[nn.Module],
        projection: nn.Module,
        width: int,
    ):
        super().__init__()
        self.patch_projection = projection
        self.modality = nn.Parameter(torch.randn(width) * 0.02)
        self.unknown = nn.Parameter(torch.randn(width) * 0.02)
        self.register_tokens = nn.Parameter(torch.randn(4, width) * 0.02)
        self.register_buffer(
            "frequencies", torch.logspace(0, math.log10(32), math.ceil(width / 6))
        )
        self.register_buffer(
            "omega", 2 * math.pi * 10 / 640 ** (torch.arange(width // 2) / (width // 2))
        )
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            attention = MultiHeadAttention(width, width // 64, qkv_bias=False)
            attention.projection.bias = None
            ffn = FeedForwardBlock(
                width,
                1,
                0.0,
                activation,
                hidden_features=256 * math.ceil(8 * width / (3 * 256)),
                gated=True,
                bias=False,
            )
            self.layers.append(
                PreNormTransformerBlock(width, attention, ffn, 0.0, norm_layer=RMSNorm)
            )
        self.norm = RMSNorm(width, eps=1e-5)

    def spatial_embedding(
        self, positions: Tensor, valid_channels: Tensor, scale: float
    ) -> Tensor:
        positions = positions.to(dtype=self.frequencies.dtype)
        angles = 2 * math.pi * scale * positions.unsqueeze(-1) * self.frequencies
        spatial = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(2)
        spatial = spatial[..., : self.unknown.numel()]
        spatial = torch.where(
            (positions == 0).all(-1, keepdim=True), self.unknown, spatial
        )
        spatial = spatial.masked_fill(~valid_channels.unsqueeze(-1), 0)
        return spatial

    def contextualize(
        self,
        patches: Tensor,
        spatial: Tensor,
        valid_channels: Tensor,
        centers: Tensor,
        valid_times: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        angles = centers.unsqueeze(-1) * self.omega
        temporal = torch.cat((angles.sin(), angles.cos()), dim=-1)
        tokens = (
            patches
            + spatial.unsqueeze(2).to(patches)
            + temporal.to(patches)
            + self.modality.to(patches)
        )
        registers = self.register_tokens.to(patches).expand(patches.size(0), -1, -1)
        sequence = torch.cat((torch.cat(tokens.unbind(1), dim=1), registers), dim=1)
        valid = torch.cat(
            [v.expand(-1, patches.size(2)) for v in valid_channels.split(1, dim=1)],
            dim=1,
        )
        if valid_times is not None:
            valid = valid & valid_times.repeat(1, patches.size(1))
        mask = F.pad(valid, (0, registers.size(1)), value=True)[:, None, None, :]
        for layer in self.layers:
            sequence = layer.forward_masked(sequence, mask)
        sequence = self.norm(sequence)
        return sequence[:, : valid.size(1)].masked_fill(
            ~valid.unsqueeze(-1), 0
        ), sequence[:, valid.size(1) :]


class _EEGEncoder(_UniversalBrainModelEncoder):
    def forward(
        self,
        x: Tensor,
        positions: Optional[Tensor],
        sample_times: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        if sample_times is not None:
            raise ValueError("Only fMRI accepts sample_times.")
        if (
            positions is None
            or x.ndim != 3
            or list(positions.shape) != [x.size(0), x.size(1), 3]
        ):
            raise ValueError(
                "Expected EEG (batch, channels, samples) and positions (batch, channels, 3)."
            )
        if not positions.is_floating_point():
            raise ValueError("EEG positions must contain floating-point coordinates.")
        valid_channels = ~(positions == -0.1).all(-1)
        valid_channels = valid_channels.to(x.device)
        patches = self.patch_projection(x.masked_fill(~valid_channels.unsqueeze(-1), 0))
        spatial = self.spatial_embedding(positions.to(x.device), valid_channels, 5.0)
        centers = (
            torch.arange(patches.size(2), device=x.device, dtype=self.omega.dtype) / 2
            + 99 / 400
        )
        valid_channels = valid_channels & x.ne(0).flatten(1).any(1, keepdim=True)
        return self.contextualize(patches, spatial, valid_channels, centers)


class UniversalBrainModel(EEGModuleMixin, nn.Module, license="cc-by-nc-4.0"):
    """Universal Brain Model for EEG, MEG, iEEG, fNIRS and fMRI [banville2026]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer`

    A modality-specific tokenizer embeds sensor, hemoglobin-pair or parcel patches.
    Fourier spatial coordinates and time embeddings precede bidirectional
    attention over the patches and four learned registers. A task-specific
    linear head classifies the concatenated contextual registers.

    Parameters
    ----------
    modality : {"eeg", "meg", "ieeg", "fnirs", "fmri"}, default="eeg"
        Recording modality and tokenizer for this instance.
    size : {"xtiny", "tiny", "small", "base"}, default="base"
        Release architecture with token widths 128, 192, 384 and 768 respectively.
    n_layers : int or None, default=None
        Override the release depth. XTiny has six layers; the other sizes have twelve.
    activation : type of nn.Module, default=nn.SiLU
        Gate activation for the transformer feed-forward layers.
    drop_prob : float, default=0
        Dropout before the task-specific classification head.

    Notes
    -----
    Supply EEG already filtered, resampled and robust-scaled as in the tutorial.
    MNE head-frame positions in ``chs_info`` are mapped to fsaverage MNI305
    meters. Missing locations use the encoder's learned unknown-position vector.
    For MEG, iEEG and fNIRS, supply the processor's ``channel_positions`` on
    each forward. fMRI accepts ordered grayordinates and optional ``sample_times``.

    .. rubric:: Pretrained weights

    Load a converted checkpoint with :meth:`from_pretrained`. Each
    checkpoint includes one tokenizer and the shared transformer. Set
    ``n_outputs`` to initialize a classification head. See
    :doc:`/universal_brain_modalities` for the size and modality revisions.

    References
    ----------
    .. [banville2026] Banville H. et al. (2026). Universal Brain Model: A unified
       architecture to scale with human brain activity.
       https://aidemos.atmeta.com/universal-brain/
    """

    _time_axis = "free"
    _channel_axis = "fixed"

    def __init__(
        self,
        n_chans: int | None = None,
        n_outputs: int | None = None,
        n_times: int | None = None,
        chs_info: list[dict] | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        modality: str = "eeg",
        size: str = "base",
        n_layers: int | None = None,
        activation: type[nn.Module] = nn.SiLU,
        drop_prob: float = 0.0,
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
    ):
        super().__init__(
            n_chans=n_chans,
            n_outputs=n_outputs,
            n_times=n_times,
            chs_info=chs_info,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
            channel_strategy=channel_strategy,
            channel_strategy_kwargs=channel_strategy_kwargs,
        )
        if n_outputs is not None and n_outputs < 0:
            raise ValueError("n_outputs must be non-negative or None.")
        widths = {"xtiny": 128, "tiny": 192, "small": 384, "base": 768}
        if size not in widths:
            raise ValueError(f"Unknown size {size!r}; choose one of {tuple(widths)}.")
        width = widths[size]
        self.size = size
        if n_layers is None:
            n_layers = 6 if size == "xtiny" else 12
        if n_layers < 1:
            raise ValueError("n_layers must be positive.")
        rates = {"eeg": 200, "meg": 200, "ieeg": 500, "fnirs": 5, "fmri": 1}
        if modality not in rates:
            raise ValueError(
                f"Unknown modality {modality!r}; choose one of {tuple(rates)}."
            )
        warn_if_sfreq_differs(type(self).__name__, self._sfreq, rates[modality])
        self.modality = modality
        if modality == "eeg":
            xyz = np.zeros((n_chans or len(chs_info or []), 3), dtype=np.float32)
            loc = extract_channel_locations_from_chs_info(
                self._chs_info, fill_missing=True
            )
            if loc is not None:
                known = np.isfinite(loc).all(axis=1) & np.any(loc != 0, axis=1)
                if known.any():
                    trans = mne.read_trans(
                        Path(mne.__file__).parent / "data/fsaverage/fsaverage-trans.fif"
                    )
                    xyz[known] = mne.transforms.apply_trans(trans, loc[known])
            self.encoder = _EEGEncoder(
                n_layers, activation, _EEGPatchProjection(100, width), width
            )
        else:
            xyz = np.empty((0, 3), dtype=np.float32)
            self.encoder = _DeviceEncoder(modality, n_layers, activation, width)
        self.register_buffer("positions", torch.as_tensor(xyz), persistent=False)
        self.dropout = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(4 * width, self.n_outputs)
        self._min_n_times = 1

    def set_atlas(self, atlas: dict[str, Tensor]) -> None:
        """Set the iEEG DKT or fMRI fsLR tables when initializing from scratch.

        Native pretrained checkpoints already include these buffers.
        """
        if self.modality not in ("ieeg", "fmri"):
            raise ValueError("Only iEEG and fMRI use anatomical tables.")
        if isinstance(self.encoder, _DeviceEncoder):
            self.encoder.set_atlas(atlas)

    def get_output_shape(self) -> tuple[int, ...]:
        """Return the readout shape without requiring a recording's sensor metadata."""
        if isinstance(self.final_layer, nn.Identity):
            return (1, self.encoder.register_tokens.numel())
        return (1, self.final_layer.out_features)

    def _accepts_any_n_chans(self, args: tuple, kwargs: dict) -> bool:
        return (
            super()._accepts_any_n_chans(args, kwargs)
            or self._call_arg(args, kwargs, "channel_positions") is not None
            or self.modality == "fmri"
        )

    @staticmethod
    def _metadata_column(
        positions: Tensor, codes: Optional[Tensor], width: int
    ) -> Tensor:
        result = positions.new_full((positions.size(0), positions.size(1), width), -0.1)
        if codes is not None:
            if width == 1 and codes.ndim == 2:
                codes = codes.unsqueeze(-1)
            if (
                codes.ndim != 3
                or codes.size(0) != positions.size(0)
                or codes.size(1) > positions.size(1)
                or codes.size(2) != width
            ):
                raise ValueError(
                    "Expected one type or two region codes per supplied channel."
                )
            values = codes.to(positions)
            result[:, : values.size(1)] = values.masked_fill(values == -1, -0.1)
        return result

    def encode(
        self,
        x: Tensor,
        channel_positions: Optional[Tensor] = None,
        sample_times: Optional[Tensor] = None,
        ch_mask: Optional[Tensor] = None,
        channel_regions: Optional[Tensor] = None,
        channel_types: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Return channel-major patch and register tokens for preprocessed windows.

        For EEG, pass per-example MNI305 positions shaped (batch, channels, 3)
        for a different montage. Other sensor modalities take processor metadata.
        iEEG and fNIRS accept packed metadata or xyz plus optional
        channel_regions and channel_types. An all-minus-0.1 row is padding. A boolean ch_mask may also identify padded channels.
        """
        positions = channel_positions
        if channel_regions is not None or channel_types is not None:
            if (
                self.modality not in ("ieeg", "fnirs")
                or positions is None
                or positions.ndim != 3
                or positions.size(-1) != 3
            ):
                raise ValueError(
                    "Separate channel_regions and channel_types require iEEG or fNIRS xyz positions."
                )
            positions = torch.cat(
                (
                    positions,
                    self._metadata_column(positions, channel_regions, 2),
                    self._metadata_column(positions, channel_types, 1),
                ),
                dim=-1,
            )
        if self.modality == "eeg" and positions is None:
            if self.positions.size(0) == 0:
                positions = x.new_zeros((x.size(0), x.size(1), 3))
            else:
                check_n_chans(
                    x,
                    self.positions.size(0),
                    "UniversalBrainModel",
                    "supply per-example MNI305 positions for another montage.",
                )
                positions = self.positions.expand(x.size(0), -1, -1)
        elif (
            positions is not None
            and not torch.jit.is_scripting()
            and not torch.compiler.is_compiling()
        ):
            if not torch.isfinite(positions).all():
                raise ValueError("Use finite channel_positions and -0.1 for padding.")
        if positions is not None:
            positions = positions.to(x.device)
        mask = check_ch_mask(ch_mask, x)
        if mask is not None:
            if positions is None:
                if self.modality != "fmri":
                    raise ValueError(
                        "Sensor channel masking requires channel_positions."
                    )
                x = x.masked_fill(~mask.unsqueeze(-1), 0)
            else:
                positions = positions.masked_fill(~mask.unsqueeze(-1), -0.1)
        return self.encoder(x, positions, sample_times)

    def forward(
        self,
        x: Tensor,
        return_features: bool = False,
        ch_mask: Optional[Tensor] = None,
        channel_positions: Optional[Tensor] = None,
        sample_times: Optional[Tensor] = None,
        channel_regions: Optional[Tensor] = None,
        channel_types: Optional[Tensor] = None,
    ) -> Tensor | dict[str, Optional[Tensor]]:
        """Return logits or the register features used by the classification head."""
        # Encode each window into patch tokens and four (batch, 4, width) registers.
        _, registers = self.encode(
            x, channel_positions, sample_times, ch_mask, channel_regions, channel_types
        )
        features = registers.flatten(1)  # (batch, 4 * width)
        if return_features:
            result: dict[str, Optional[Tensor]] = {
                "features": features,
                "cls_token": None,
            }
            return result
        return self.final_layer(self.dropout(features))  # (batch, n_outputs)


class _ParcelProjection(nn.Module):
    """The fMRI tokenizer projects each Glasser or subcortical parcel independently."""

    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(407, 1678, 64))
        self.bias = nn.Parameter(torch.zeros(407, 64))
        self.up = nn.Linear(64, width, bias=False)
        nn.init.normal_(self.weight, std=1678**-0.5)

    def forward(self, parcels: Tensor) -> Tensor:
        return self.up(
            torch.einsum("bptd,pdh->bpth", parcels, self.weight) + self.bias[:, None]
        )


class _DeviceEncoder(_UniversalBrainModelEncoder):
    def __init__(
        self,
        modality: str,
        n_layers: int,
        activation: type[nn.Module],
        embed_width: int,
    ):
        widths = {"eeg": 100, "meg": 100, "ieeg": 250, "fnirs": 10, "fmri": 2}
        width = widths[modality]
        if modality == "fmri":
            projection = _ParcelProjection(embed_width)
        elif modality == "fnirs":
            projection = nn.Linear(20, embed_width)
        else:
            projection = _EEGPatchProjection(width, embed_width)
        super().__init__(n_layers, activation, projection, embed_width)
        self.device_name = modality
        self.width = width
        self.rate = {"eeg": 200, "meg": 200, "ieeg": 500, "fnirs": 5, "fmri": 1}[
            modality
        ]
        if modality == "meg":
            self.sensor_proj = nn.Linear(5, embed_width, bias=False)
        if modality in ("fnirs", "ieeg"):
            self.region_embed = nn.Embedding(106, embed_width)
            self.type_embed = nn.Embedding(11, embed_width)
        if modality == "ieeg":
            self.register_buffer("region_centroids", torch.zeros(105, 3))
        if modality == "fmri":
            self.register_buffer("indices", torch.zeros(407, 839, dtype=torch.long))
            self.register_buffer("centroids", torch.zeros(407, 3))
        if modality in ("ieeg", "fmri"):
            self.register_buffer("atlas_ready", torch.tensor(False))

    def set_atlas(self, atlas: dict[str, Tensor]) -> None:
        modality = self.device_name
        if modality == "ieeg":
            centroids = atlas["region_centroids"]
            if (
                centroids.shape != (105, 3)
                or not centroids.is_floating_point()
                or centroids.isinf().any()
            ):
                raise ValueError("Expected 105 DKT centroids.")
            self.region_centroids.copy_(centroids)
        if modality == "fmri":
            indices, centroids = atlas["indices"], atlas["centroids"]
            if (
                indices.shape != (407, 839)
                or indices.dtype != torch.long
                or indices.min() < 0
                or indices.max() > 91282
                or centroids.shape != (407, 3)
                or not centroids.is_floating_point()
                or not centroids.isfinite().all()
            ):
                raise ValueError(
                    "Expected the 407-parcel fsLR index and centroid tables."
                )
            self.indices.copy_(indices)
            self.centroids.copy_(centroids)
        self.atlas_ready.fill_(True)

    @staticmethod
    def _codes(codes: Tensor, embedding: nn.Embedding) -> tuple[Tensor, Tensor]:
        known = codes != -0.1
        unknown = embedding.num_embeddings - 1
        if (
            ((codes != codes.trunc()) & known).any()
            or ((codes < 0) & known).any()
            or (codes >= unknown).any()
        ):
            raise ValueError("Invalid atlas region or channel type ID.")
        return codes.long().masked_fill(~known, unknown), known

    def _feature_position(self, rows: Tensor) -> tuple[Tensor, Tensor]:
        xyz = rows[..., :3]
        regions, known = self._codes(rows[..., 3:5], self.region_embed)
        types, _ = self._codes(rows[..., 5], self.type_embed)
        missing = (xyz == -0.1).all(-1) | (xyz == 0).all(-1)
        xyz = xyz.masked_fill(missing.unsqueeze(-1), 0)
        if self.device_name == "ieeg":
            if not self.atlas_ready and (missing & known.any(-1)).any():
                raise ValueError(
                    "Region-only contacts require DKT centroids from the checkpoint or set_atlas()."
                )
            centers = self.region_centroids[regions.clamp_max(104)]
            located = known & centers.isfinite().all(-1)
            mean = (centers.nan_to_num() * located.unsqueeze(-1)).sum(-2) / located.sum(
                -1, keepdim=True
            ).clamp_min(1)
            xyz = torch.where(missing.unsqueeze(-1), mean, xyz)
        weights = known.to(xyz.dtype)
        weights[..., 0] += ~known.any(-1)
        embeddings = (
            self.region_embed(regions)
            * (weights / weights.sum(-1, keepdim=True)).unsqueeze(-1)
        ).sum(-2)
        return xyz, embeddings + self.type_embed(types)

    def _fmri_patches(self, x: Tensor, sample_times: Tensor | None):
        batch, channels, samples = x.shape
        width = self.width
        pad = -samples % width
        if channels not in (59412, 91282):
            raise ValueError(
                "fMRI requires 59,412 cortical or 91,282 ordered grayordinates and no sensor positions."
            )
        data = F.pad(x, (0, pad, 0, 1))[:, self.indices.clamp_max(channels)]
        valid = data.ne(0).any(dim=(-1, -2))
        valid[:, :360] = True
        xyz = self.centroids.expand(batch, -1, -1)
        members = data.unflatten(-1, (-1, width)).transpose(2, 3).flatten(3)
        patches = self.patch_projection(members)
        if sample_times is None:
            seconds = torch.arange(
                samples, device=x.device, dtype=self.omega.dtype
            ).expand(batch, -1)
        else:
            if sample_times.shape != (batch, samples, 2):
                raise ValueError("sample_times must have shape (batch, samples, 2).")
            seconds = sample_times[..., 0].to(self.omega)
        real = (
            torch.ones_like(seconds)
            if sample_times is None
            else sample_times[..., 1].to(self.omega)
        )
        if not seconds.isfinite().all() or not ((real == 0) | (real == 1)).all():
            raise ValueError(
                "sample_times requires finite seconds and binary validity."
            )
        counts = F.pad(real, (0, pad)).unflatten(-1, (-1, width)).sum(-1)
        centers = (
            F.pad(seconds * real, (0, pad)).unflatten(-1, (-1, width)).sum(-1)
            / counts.clamp_min(1)
        ).unsqueeze(1)
        valid_times = counts > 0
        return patches, xyz, valid, centers, valid_times

    def _sensor_patches(self, x: Tensor, channel_positions: Tensor | None):
        batch, channels, samples = x.shape
        width = self.width
        pad = -samples % width
        extra = None
        if (
            channel_positions is None
            or channel_positions.ndim != 3
            or channel_positions.shape[:2] != (batch, channels)
        ):
            raise ValueError(
                "Supply channel_positions for every recording and channel."
            )
        rows = channel_positions.to(device=x.device, dtype=self.frequencies.dtype)
        if not channel_positions.is_floating_point() or not rows.isfinite().all():
            raise ValueError(
                "Channel metadata must be finite; use the release's unknown or padding code."
            )
        valid = ~(rows == -0.1).all(-1)
        x = x.masked_fill(~valid.unsqueeze(-1), 0)
        if self.device_name in ("fnirs", "ieeg") and rows.size(-1) == 3:
            rows = F.pad(rows, (0, 3), value=-0.1)
        expected = {"meg": 8, "eeg": 3, "fnirs": 6, "ieeg": 6}[self.device_name]
        if rows.size(-1) != expected:
            raise ValueError(
                f"{self.device_name} requires {expected} metadata columns."
            )
        if self.device_name == "fnirs":
            if (
                channels % 2
                or (valid[:, ::2] != valid[:, 1::2]).any()
                or (
                    (rows[:, ::2] - rows[:, 1::2]).abs().amax(-1).gt(1e-6)
                    & valid[:, ::2]
                    & valid[:, 1::2]
                ).any()
            ):
                raise ValueError(
                    "Consecutive HbO and HbR channels must share pair metadata."
                )
            valid = valid[:, ::2]
            rows = rows[:, ::2]
            members = (
                F.pad(x, (0, pad))
                .reshape(batch, channels // 2, 2, -1, width)
                .transpose(2, 3)
                .flatten(3)
            )
            patches = self.patch_projection(members)
        else:
            patches = self.patch_projection(x)
        xyz = rows[..., :3]
        if self.device_name == "meg":
            extra = self.sensor_proj(rows[..., 3:])
        elif self.device_name in ("fnirs", "ieeg"):
            xyz, extra = self._feature_position(rows)
        centers = torch.arange(
            patches.size(2), dtype=self.omega.dtype, device=x.device
        ) * (width / self.rate) + (width - 1) / (2 * self.rate)
        return patches, xyz, valid, centers, extra

    def forward(
        self,
        x: Tensor,
        channel_positions: Tensor | None = None,
        sample_times: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if x.ndim != 3 or min(x.shape) == 0 or not x.is_floating_point():
            raise ValueError(
                "Expected floating windows (batch, channels, samples) with nonempty axes."
            )
        if self.device_name == "fmri" and not self.atlas_ready:
            raise ValueError(
                "Load pretrained weights or supply anatomical tables with set_atlas() before encoding."
            )
        extra = None
        valid_times = None
        if self.device_name == "fmri":
            if channel_positions is not None:
                raise ValueError(
                    "fMRI uses atlas parcels in place of sensor positions."
                )
            patches, xyz, valid, centers, valid_times = self._fmri_patches(
                x, sample_times
            )
        else:
            if sample_times is not None:
                raise ValueError("Only fMRI accepts sample_times.")
            patches, xyz, valid, centers, extra = self._sensor_patches(
                x, channel_positions
            )
        scale = 5 / 4.348 if self.device_name == "ieeg" else 5.0
        spatial = self.spatial_embedding(xyz, valid & ~(xyz == -0.1).all(-1), scale)
        if extra is not None:
            # Upstream adds feature embeddings to already positioned patch tokens.
            patches = patches + spatial.unsqueeze(2).to(patches)
            spatial = extra
        valid = valid & x.ne(0).any(dim=(-1, -2)).unsqueeze(1)
        return self.contextualize(patches, spatial, valid, centers, valid_times)
