# Reference: facebookresearch/neuroai, NeuralTrain ConvStackPatchCnn (MIT).
# Copyright Meta Platforms, Inc. and affiliates.
"""Universal Brain Model Base EEG encoder."""

import math
from pathlib import Path
from typing import Any, Optional

import mne
import numpy as np
import torch
from safetensors import safe_open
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
    """Project 200 Hz EEG windows (B, C, T) to (B, C, ceil(T/100), 768).

    Each channel is right-padded to a whole half-second patch. Four convolution,
    GroupNorm and GELU stages encode each patch independently before projection.
    """

    def __init__(self):
        super().__init__()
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
        self.proj = nn.Linear(128 * 2, 768)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, samples = x.shape
        if samples == 0:
            raise ValueError("An EEG window needs at least one sample.")
        count = (samples + 99) // 100
        padded = F.pad(x, (0, count * 100 - samples)).contiguous()
        # Non-overlapping rows of 100 samples, including the padded final patch.
        patches = padded.as_strided((batch * channels * count, 1, 100), (100, 100, 1))
        features = self.layers(patches).flatten(1)  # (B * C * patches, 256)
        return self.proj(features).reshape(batch, channels, count, 768)


class _UniversalBrainBaseEEGEncoder(nn.Module):
    """Encode preprocessed 200 Hz EEG with the released Base architecture.

    Input is (batch, channels, samples) and MNI305 xyz coordinates in meters
    are (batch, channels, 3). An all-zero position denotes an unknown location.
    A position of (-0.1, -0.1, -0.1) masks a padded channel. Returns contextual
    patch tokens in channel-major order and the four contextual register tokens.
    """

    def __init__(self, n_layers: int, activation: type[nn.Module]):
        super().__init__()
        self.patch_projection = _EEGPatchProjection()
        self.modality = nn.Parameter(torch.randn(768) * 0.02)
        self.unknown = nn.Parameter(torch.randn(768) * 0.02)
        self.register_tokens = nn.Parameter(torch.randn(4, 768) * 0.02)
        self.register_buffer("frequencies", torch.logspace(0, math.log10(32), 128))
        self.register_buffer(
            "omega", 2 * math.pi * 10 / 640 ** (torch.arange(384) / 384)
        )
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            attention = MultiHeadAttention(768, 12, qkv_bias=False)
            attention.projection.bias = None
            ffn = FeedForwardBlock(
                768, 1, 0.0, activation, hidden_features=2048, gated=True, bias=False
            )
            self.layers.append(
                PreNormTransformerBlock(768, attention, ffn, 0.0, norm_layer=RMSNorm)
            )
        self.norm = RMSNorm(768, eps=1e-5)

    def forward(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        if x.ndim != 3 or list(positions.shape) != [x.size(0), x.size(1), 3]:
            raise ValueError(
                "Expected EEG (batch, channels, samples) and positions (batch, channels, 3)."
            )
        if not positions.is_floating_point():
            raise ValueError("EEG positions must contain floating-point coordinates.")
        valid_channels = ~(positions == -0.1).all(-1)
        valid_channels = valid_channels.to(x.device)
        patches = self.patch_projection(x.masked_fill(~valid_channels.unsqueeze(-1), 0))
        positions = positions.to(device=x.device, dtype=self.frequencies.dtype)
        angles = 2 * math.pi * 5 * positions.unsqueeze(-1) * self.frequencies
        spatial = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(2)
        spatial = torch.where(
            (positions == 0).all(-1, keepdim=True), self.unknown, spatial
        )
        spatial = spatial.masked_fill(~valid_channels.unsqueeze(-1), 0)
        centers = (
            torch.arange(patches.size(2), device=x.device, dtype=self.omega.dtype) / 2
            + 99 / 400
        )
        angles = centers.unsqueeze(-1) * self.omega
        temporal = torch.cat((angles.sin(), angles.cos()), dim=-1)
        tokens = (
            patches
            + spatial.unsqueeze(2).to(patches)
            + temporal.to(patches)
            + self.modality.to(patches)
        )
        registers = self.register_tokens.to(patches).expand(x.size(0), -1, -1)
        sequence = torch.cat((torch.cat(tokens.unbind(1), dim=1), registers), dim=1)
        valid = torch.cat(
            [v.expand(-1, patches.size(2)) for v in valid_channels.split(1, dim=1)],
            dim=1,
        )
        mask = F.pad(valid, (0, registers.size(1)), value=True)[:, None, None, :]
        for layer in self.layers:
            sequence = layer.forward_masked(sequence, mask)
        sequence = self.norm(sequence)
        return sequence[:, : valid.size(1)].masked_fill(
            ~valid.unsqueeze(-1), 0
        ), sequence[:, valid.size(1) :]


class UniversalBrainBaseEEG(EEGModuleMixin, nn.Module, license="cc-by-nc-4.0"):
    """Universal Brain Base encoder for 200 Hz EEG.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer`

    Four convolutional stages embed each electrode's half-second patches.
    Fourier electrode positions and time embeddings precede bidirectional
    attention over the patches and four learned registers. A task-specific
    linear head classifies the concatenated contextual registers.

    Parameters
    ----------
    n_layers : int, default=12
        Number of transformer layers. The original Base checkpoint uses twelve.
    activation : type of nn.Module, default=nn.SiLU
        Gate activation for the transformer feed-forward layers.
    drop_prob : float, default=0
        Dropout before the task-specific classification head.

    Notes
    -----
    Supply EEG already filtered, resampled and robust-scaled as in the tutorial.
    MNE head-frame positions in ``chs_info`` are mapped to fsaverage MNI305
    meters. Missing locations use the encoder's learned unknown-position vector.
    :meth:`from_base_checkpoint` loads the original
    `Base weights <https://huggingface.co/facebook/universal-brain-base>`_.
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
        n_layers: int = 12,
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
        if n_layers < 1:
            raise ValueError("n_layers must be positive.")
        warn_if_sfreq_differs("UniversalBrainBaseEEG", self._sfreq, 200.0)
        xyz = np.zeros((self.n_chans, 3), dtype=np.float32)
        loc = extract_channel_locations_from_chs_info(self._chs_info, fill_missing=True)
        if loc is not None:
            known = np.isfinite(loc).all(axis=1) & np.any(loc != 0, axis=1)
            if known.any():
                trans = mne.read_trans(
                    Path(mne.__file__).parent / "data/fsaverage/fsaverage-trans.fif"
                )
                xyz[known] = mne.transforms.apply_trans(trans, loc[known])
        self.register_buffer("positions", torch.as_tensor(xyz), persistent=False)
        self.encoder = _UniversalBrainBaseEEGEncoder(n_layers, activation)
        self.dropout = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(4 * 768, self.n_outputs)
        self._min_n_times = 1

    @classmethod
    def from_base_checkpoint(
        cls, checkpoint: str | Path, **kwargs: Any
    ) -> "UniversalBrainBaseEEG":
        """Build the model from Meta's Base safetensors with a fresh task head."""
        if (
            kwargs.get("n_layers", 12) != 12
            or kwargs.get("activation", nn.SiLU) is not nn.SiLU
        ):
            raise ValueError("Base weights require n_layers=12 and activation=nn.SiLU.")
        model = cls(**kwargs)
        _load_base_weights(model.encoder, checkpoint)
        return model.eval()

    def _accepts_any_n_chans(self, args: tuple, kwargs: dict) -> bool:
        return (
            super()._accepts_any_n_chans(args, kwargs)
            or self._call_arg(args, kwargs, "positions") is not None
        )

    def encode(
        self,
        x: Tensor,
        positions: Optional[Tensor] = None,
        ch_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Return channel-major patch and register tokens for preprocessed EEG.

        Pass per-example MNI305 positions of shape (batch, channels, 3)
        for a different montage. An all-zero row is unknown and an all-minus-0.1
        row is padding. A boolean ch_mask may also identify padded channels.
        """
        if positions is None:
            check_n_chans(
                x,
                self.positions.size(0),
                "UniversalBrainBaseEEG",
                "supply per-example MNI305 positions for another montage.",
            )
            positions = self.positions.expand(x.size(0), -1, -1)
        elif not torch.jit.is_scripting() and not torch.compiler.is_compiling():
            if not torch.isfinite(positions).all():
                raise ValueError(
                    "Use zero for unknown EEG positions and -0.1 for padding."
                )
        positions = positions.to(x.device)
        mask = check_ch_mask(ch_mask, x)
        if mask is not None:
            positions = positions.masked_fill(~mask.unsqueeze(-1), -0.1)
        return self.encoder(x, positions)

    def forward(
        self,
        x: Tensor,
        return_features: bool = False,
        ch_mask: Optional[Tensor] = None,
        positions: Optional[Tensor] = None,
    ) -> Tensor | dict[str, Optional[Tensor]]:
        """Return logits or the register features used by the classification head."""
        _, registers = self.encode(x, positions, ch_mask)
        features = registers.flatten(1)
        if return_features:
            result: dict[str, Optional[Tensor]] = {
                "features": features,
                "cls_token": None,
            }
            return result
        return self.final_layer(self.dropout(features))


def _load_base_weights(
    model: _UniversalBrainBaseEEGEncoder, checkpoint: str | Path
) -> None:
    eeg = "tokenizers.eeg."
    names = {
        "frequencies": eeg + "encoder_pos_embeds.space.frequencies",
        "unknown": eeg + "encoder_pos_embeds.space.unknown",
        "omega": eeg + "encoder_pos_embeds.time.omega",
        "modality": eeg + "encoder_modality_embed",
        "register_tokens": "register_tokens",
        "norm.weight": "encoder.norm.weight",
    }
    for key in model.patch_projection.state_dict():
        names["patch_projection." + key] = eeg + "input_proj.module." + key
    projections = {
        "0.fn.0": "attention_norm",
        "0.fn.1.queries": "attention.wq",
        "0.fn.1.keys": "attention.wk",
        "0.fn.1.values": "attention.wv",
        "0.fn.1.projection": "attention.wo",
        "1.fn.0": "ffn_norm",
        "1.fn.1.fc_gate": "feed_forward.w1",
        "1.fn.1.fc2": "feed_forward.w2",
        "1.fn.1.fc1": "feed_forward.w3",
    }
    for i in range(len(model.layers)):
        for target, source in projections.items():
            names[f"layers.{i}.{target}.weight"] = f"encoder.layers.{i}.{source}.weight"
    with safe_open(checkpoint, framework="pt") as release:
        model.load_state_dict(
            {k: release.get_tensor(v) for k, v in names.items()}, strict=True
        )
