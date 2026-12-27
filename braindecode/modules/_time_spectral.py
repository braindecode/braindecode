# Authors: Pierre Guetschel, Braindecode developers
# Adapted from https://github.com/wjq-learning/CBraMod
# License: BSD (3-clause)

from typing import Optional

import torch
from torch import Tensor, nn

from braindecode.functional import masked_group_norm, spectral_input


class _PatchEmbedding(nn.Module):
    """Time convolution, magnitude spectrum and depthwise positional convolution.

    (batch, channels, patches, samples) -> (batch, channels, patches, d_model).
    CBraMod and CSBrain use biased projections and a 19 by 7 positional
    kernel. EEGMamba uses bias-free projections and a 7 by 7 kernel.
    """

    def __init__(
        self,
        patch_size,
        channels_kernel_stride_padding_norm,
        drop_prob,
        *,
        pos_kernel,
        bias,
        activation,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.channels_kernel_stride_padding_norm = channels_kernel_stride_padding_norm
        self.positional_encoding = nn.Sequential(
            nn.Conv2d(
                in_channels=self.d_model,
                out_channels=self.d_model,
                kernel_size=pos_kernel,
                stride=(1, 1),
                padding=(pos_kernel[0] // 2, pos_kernel[1] // 2),
                bias=bias,
                groups=self.d_model,
            ),
        )
        self.mask_encoding = nn.Parameter(torch.zeros(patch_size), requires_grad=False)

        last_channels = 1
        proj_in_layers = []
        for (
            channels,
            kernel,
            stride,
            padding,
            norm,
        ) in channels_kernel_stride_padding_norm:
            proj_in_layers.extend(
                [
                    nn.Conv2d(
                        in_channels=last_channels,
                        out_channels=channels,
                        kernel_size=(1, kernel),
                        stride=(1, stride),
                        padding=(0, padding),
                        bias=bias,
                    ),
                    nn.GroupNorm(*norm),
                    activation(),
                ]
            )
            last_channels = channels
        self.proj_in = nn.Sequential(*proj_in_layers)
        self.spectral_proj = nn.Sequential(
            nn.Linear(patch_size // 2 + 1, self.d_model, bias=bias),
            nn.Dropout(drop_prob),
        )

    @property
    def d_model(self):
        last_channels = self.channels_kernel_stride_padding_norm[-1][0]
        patch_size = self.patch_size
        for _, kernel, stride, padding, _ in self.channels_kernel_stride_padding_norm:
            patch_size = int((patch_size + 2 * padding - kernel) / stride + 1)
        return last_channels * patch_size

    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        ch_mask: Optional[Tensor] = None,
    ) -> Tensor:
        bz, ch_num, patch_num, patch_size = x.shape
        if mask is None:
            mask_x = x
        else:
            mask_x = x.clone()
            mask_x[mask == 1] = self.mask_encoding

        mask_x = mask_x.reshape(bz, 1, ch_num * patch_num, patch_size)
        if ch_mask is None:
            patch_emb = self.proj_in(mask_x)  # (b, d, c * n, p2)
        else:
            # GroupNorm statistics over real rows only; rows are (c n).
            row_mask = ch_mask.repeat_interleave(patch_num, dim=1)
            patch_emb = mask_x
            for layer in self.proj_in:
                # Not isinstance: TorchScript misses renamed (mangled) module types.
                if hasattr(layer, "num_groups"):
                    patch_emb = masked_group_norm(
                        patch_emb,
                        layer.num_groups,
                        row_mask,
                        layer.weight,
                        layer.bias,
                        layer.eps,
                    )
                else:
                    patch_emb = layer(patch_emb)
        d, p2 = patch_emb.shape[1], patch_emb.shape[3]
        patch_emb = (
            patch_emb.reshape(bz, d, ch_num, patch_num, p2)
            .permute(0, 2, 3, 1, 4)
            .reshape(bz, ch_num, patch_num, d * p2)
        )

        mask_x = mask_x.reshape(-1, patch_size)
        spectral = torch.fft.rfft(spectral_input(mask_x), dim=-1, norm="forward")
        spectral = torch.abs(spectral).to(mask_x).reshape(bz, ch_num, patch_num, -1)
        spectral_emb = self.spectral_proj(spectral)

        patch_emb = patch_emb + spectral_emb
        if ch_mask is not None:
            # Zero rows, as the convolution's own padding past the last channel.
            patch_emb = patch_emb.masked_fill(~ch_mask[:, :, None, None], 0.0)

        positional_embedding = self.positional_encoding(patch_emb.permute(0, 3, 1, 2))
        positional_embedding = positional_embedding.permute(0, 2, 3, 1)

        patch_emb = patch_emb + positional_embedding

        return patch_emb
