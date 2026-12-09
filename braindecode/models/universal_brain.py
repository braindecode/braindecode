# Reference: facebookresearch/neuroai, NeuralTrain ConvStackPatchCnn (MIT).
# Copyright Meta Platforms, Inc. and affiliates.
"""EEG input projection for the Universal Brain Model Base encoder."""

from torch import Tensor, nn
from torch.nn import functional as F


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
