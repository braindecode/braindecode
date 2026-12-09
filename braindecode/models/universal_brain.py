# Reference: facebookresearch/neuroai, NeuralTrain ConvStackPatchCnn (MIT).
# Copyright Meta Platforms, Inc. and affiliates.
"""Universal Brain Model Base EEG encoder."""

import math
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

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
        patches = F.pad(x, (0, -samples % 100)).reshape(-1, 1, 100)
        features = self.layers(patches).flatten(1)  # (B * C * patches, 256)
        return self.proj(features).reshape(batch, channels, -1, 768)


class _UniversalBrainBaseEEGEncoder(nn.Module):
    """Encode preprocessed 200 Hz EEG with the released Base architecture.

    Input is (batch, channels, samples) and MNI305 xyz coordinates in meters
    are (batch, channels, 3). An all-zero position denotes an unknown location.
    A position of (-0.1, -0.1, -0.1) masks a padded channel. Returns contextual
    patch tokens in channel-major order and the four contextual register tokens.
    """

    def __init__(self):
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
        for _ in range(12):
            attention = MultiHeadAttention(768, 12, qkv_bias=False)
            attention.projection.bias = None
            ffn = FeedForwardBlock(
                768, 1, 0.0, nn.SiLU, hidden_features=2048, gated=True, bias=False
            )
            self.layers.append(
                PreNormTransformerBlock(768, attention, ffn, 0.0, norm_layer=RMSNorm)
            )
        self.norm = RMSNorm(768, eps=1e-5)

    def forward(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        if x.ndim != 3 or positions.shape != (*x.shape[:2], 3):
            raise ValueError(
                "Expected EEG (batch, channels, samples) and positions (batch, channels, 3)."
            )
        if not positions.is_floating_point() or not torch.isfinite(positions).all():
            raise ValueError(
                "EEG positions must contain finite floating-point coordinates."
            )
        valid_channels = ~(positions == -0.1).all(-1)
        valid_channels = valid_channels.to(x.device)
        patches = self.patch_projection(x.masked_fill(~valid_channels.unsqueeze(-1), 0))
        positions = positions.to(device=x.device, dtype=torch.float32)
        angles = 2 * math.pi * 5 * positions.unsqueeze(-1) * self.frequencies
        spatial = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(2)
        spatial = torch.where(
            (positions == 0).all(-1, keepdim=True), self.unknown, spatial
        )
        spatial = spatial.masked_fill(~valid_channels.unsqueeze(-1), 0)
        centers = (
            torch.arange(patches.size(2), device=x.device, dtype=torch.float32) / 2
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
        sequence = torch.cat((tokens.flatten(1, 2), registers), dim=1)
        valid = valid_channels.repeat_interleave(patches.size(2), dim=1)
        mask = F.pad(valid, (0, registers.size(1)), value=True)[:, None, None, :]
        for layer in self.layers:
            sequence = layer.forward_masked(sequence, mask)
        sequence = self.norm(sequence)
        return sequence[:, : valid.size(1)].masked_fill(
            ~valid.unsqueeze(-1), 0
        ), sequence[:, valid.size(1) :]


def load_universal_brain_eeg_encoder(
    checkpoint: str | Path,
) -> _UniversalBrainBaseEEGEncoder:
    """Load the EEG encoder from the official Base model.safetensors file in eval mode.

    Call it with preprocessed 200 Hz EEG and MNI305 electrode coordinates in meters.
    Returns (patch tokens, register tokens), shaped (batch, channels * patches, 768)
    and (batch, 4, 768). Only tensors used for EEG feature extraction are read.
    """
    model = _UniversalBrainBaseEEGEncoder()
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
    return model.eval()
