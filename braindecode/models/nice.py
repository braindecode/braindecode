# Authors: Yonghao Song <eeyhsong@gmail.com> (original implementation)
#          Bruno Aristimunha <b.aristimunha@gmail.com> (braindecode adaptation)
#
# License: MIT
# Adapted from https://github.com/eeyhsong/NICE-EEG (MIT).
from __future__ import annotations

from typing import Dict, Optional, Union

import torch
from einops.layers.torch import Rearrange
from pydantic import PositiveInt
from torch import Tensor, nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Probability
from braindecode.modules import PostNormResidual


class NICE(EEGModuleMixin, nn.Module, license="mit"):
    r"""NICE EEG/MEG encoder from Song et al. (2024) [song2024nice]_.

    :bdg-success:`Convolution`

    .. figure:: ../_static/model/nice_arch.png
       :align: center
       :alt: NICE architecture
       :width: 1000px

       (A) The NICE contrastive EEG-image framework and (B) its EEG encoder,
       whose optional self/graph attention this class does not include,
       reproduced from [song2024nice]_ (MIT, ``draw_pic/Fig1.png`` of the
       authors' NICE-EEG repository).

    .. versionadded:: 2.1

    .. rubric:: Architecture Overview

    NICE (Natural Image Contrast EEG) learns an EEG/MEG embedding aligned with
    the image embedding of a frozen CLIP ViT-L/14 by contrastive learning, and
    decodes seen images zero-shot by nearest-neighbour search in that space.
    This class is the brain branch, the TSConv encoder (``Enc_eeg``) and its
    projector (``Proj_eeg``), plus a linear head::

        (batch, n_chans, n_times) -> TSConv -> 1x1 convolution -> flatten ->
        projector -> (batch, embed_dim) -> (batch, n_outputs)

    .. rubric:: Macro Components

    ``NICE.tsconv`` and ``NICE.projection``
        **Operations.** A temporal convolution with ``n_filters`` kernels of
        size ``(1, filter_time_length)``, average pooling of size
        ``(1, pool_time_length)`` and stride ``(1, pool_time_stride)``, batch
        norm + activation, a spatial convolution over all ``n_chans``, batch
        norm + activation, dropout and a 1x1 convolution. Unlike
        :class:`EEGConformer`'s patch embedding, the pooling comes before the
        spatial convolution. **Role.** Temporal and spatial features,
        ``(batch, n_filters, 1, n_steps)``.

    ``NICE.projector``
        **Operations.** The flattened ``(time, filters)`` map goes through a
        linear layer to ``embed_dim``, then
        ``LayerNorm(x + Dropout(Linear(GELU(x))))``. **Role.** Its output is
        the aligned embedding, returned as ``"features"`` by
        ``return_features=True``; the contrastive loss L2-normalises it.

    ``NICE.final_layer``
        **Operations.** Linear classifier on the embedding. **Role.** Not in
        the original, which only does retrieval.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** the convolution and the pooling give ``n_steps`` tokens,
      each reading ``filter_time_length + pool_time_length - 1`` samples (75
      with defaults).
    - **Spatial:** one convolution over all ``n_chans`` mixes the montage, which
      is fixed at construction.
    - **Spectral:** no explicit transform; the ``n_filters`` temporal kernels
      learn the bands.

    .. rubric:: Additional Mechanisms

    - The paper uses THINGS-EEG2 (63 channels, 250 Hz, 0-1 s, so
      ``n_chans=63, n_times=250``) and, in its appendix A.6, THINGS-MEG (271
      channels, 200 Hz, 0-1 s, so ``n_chans=271, n_times=200``), with the same
      TSConv hyperparameters. The plug-in spatial modules of the paper (NICE-SA,
      NICE-GA) are not included.
    - ``mask`` hides raw samples before the temporal convolution, and
      ``return_features`` adds the temporal ``"tokens"`` (see :meth:`forward`).
    - No pretrained weights: the authors' checkpoint (``eeyhsong/NICE``,
      CC-BY-NC-ND-4.0, 10 subjects of THINGS-EEG2) is not supported; at its
      revision ``7f98b08`` the encoder file is truncated.

    `License <https://github.com/eeyhsong/NICE-EEG/blob/main/LICENSE>`_

    Parameters
    ----------
    n_filters : int, default=40
        Number of temporal and spatial filters (``k`` in the paper).
    filter_time_length : int, default=25
        Temporal kernel length (``m1``).
    pool_time_length : int, default=51
        Average-pooling length (``m2``).
    pool_time_stride : int, default=5
        Average-pooling stride (``s``).
    embed_dim : int, default=768
        Size of the aligned embedding, the CLIP ViT-L/14 image feature size.
    activation : type[nn.Module], default=nn.ELU
        Activation of the convolutional encoder.
    drop_prob : float, default=0.5
        Dropout of the convolutional encoder.
    drop_prob_proj : float, default=0.5
        Dropout in the projector's residual branch.

    References
    ----------
    .. [song2024nice] Song, Y., Liu, B., Li, X., Shi, N., Wang, Y., & Gao, X.
        (2024). Decoding Natural Images from EEG for Object Recognition.
        International Conference on Learning Representations (ICLR).
        https://arxiv.org/abs/2308.13234
    """

    _time_axis = "fixed"  # fixed: projector.0.weight
    _channel_axis = "fixed"  # fixed: tsconv.4.weight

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
        n_filters: PositiveInt = 40,
        filter_time_length: PositiveInt = 25,
        pool_time_length: PositiveInt = 51,
        pool_time_stride: PositiveInt = 5,
        embed_dim: PositiveInt = 768,
        activation: type[nn.Module] = nn.ELU,
        drop_prob: Probability = 0.5,
        drop_prob_proj: Probability = 0.5,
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

        self.embed_dim = embed_dim
        # Paper: k * ((T - m1 - m2 + 1) / s + 1) features enter the projector;
        # n_steps is the pooled time length the shape comments below use.
        n_steps = (
            self.n_times - filter_time_length - pool_time_length + 1
        ) // pool_time_stride + 1

        self.add_kernel_dim = Rearrange("batch chans time -> batch 1 chans time")
        self.tsconv = nn.Sequential(
            # (batch, 1, n_chans, n_times)
            # -> (batch, n_filters, n_chans, n_times - filter_time_length + 1)
            nn.Conv2d(1, n_filters, (1, filter_time_length)),
            # -> (batch, n_filters, n_chans, n_steps)
            nn.AvgPool2d((1, pool_time_length), (1, pool_time_stride)),
            nn.BatchNorm2d(n_filters),  # (batch, n_filters, n_chans, n_steps)
            activation(),  # (batch, n_filters, n_chans, n_steps)
            # (batch, n_filters, n_chans, n_steps) -> (batch, n_filters, 1, n_steps)
            nn.Conv2d(n_filters, n_filters, (self.n_chans, 1)),
            nn.BatchNorm2d(n_filters),  # (batch, n_filters, 1, n_steps)
            activation(),  # (batch, n_filters, 1, n_steps)
            nn.Dropout(drop_prob),  # (batch, n_filters, 1, n_steps)
        )
        # (batch, n_filters, 1, n_steps) -> (batch, n_filters, 1, n_steps)
        self.projection = nn.Conv2d(n_filters, n_filters, 1)
        # The original flattens time-major: (h w) e, then view(batch, -1).
        self.flatten = Rearrange("batch filters 1 time -> batch (time filters)")
        self.projector = nn.Sequential(
            # (batch, n_steps * n_filters) -> (batch, embed_dim)
            nn.Linear(n_filters * n_steps, embed_dim),
            # (batch, embed_dim) -> (batch, embed_dim)
            PostNormResidual(
                nn.Sequential(
                    nn.GELU(),  # (batch, embed_dim)
                    nn.Linear(embed_dim, embed_dim),  # (batch, embed_dim)
                ),
                embed_dim,
                drop_prob_proj,
            ),
        )
        # (batch, embed_dim) -> (batch, n_outputs)
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)

    def reset_head(self, n_outputs: int) -> None:
        """Replace the classification head; the encoder is kept."""
        self._set_n_outputs(n_outputs)
        self.final_layer = nn.Linear(self.embed_dim, n_outputs)

    def forward(
        self,
        x: Tensor,
        return_features: bool = False,
        mask: Optional[Tensor] = None,
    ) -> Union[Tensor, Dict[str, Optional[Tensor]]]:
        """Encode ``x`` of shape (batch, n_chans, n_times).

        Returns logits ``(batch, n_outputs)``. ``return_features=True`` returns
        ``"features"`` (the aligned embedding, ``(batch, embed_dim)``),
        ``"cls_token"`` (None), and ``"tokens"``
        ``(batch, n_steps, n_filters)``: the projected temporal convolution map
        before flattening and the global projector, not per-channel tokens.
        ``n_steps = (n_times - filter_time_length - pool_time_length + 1)
        // pool_time_stride + 1``.

        ``mask`` is an optional boolean ``(batch, n_chans, n_times)`` tensor:
        True replaces the raw sample with zero before the temporal convolution.
        Hidden samples may contain NaN; their input gradients are zero. Mask
        sampling and the SSL loss are downstream, with no reconstruction head.
        Tokens are not forced to zero: each reads all montage channels and
        ``filter_time_length + pool_time_length - 1`` input samples (75 with
        defaults), starting at ``j * pool_time_stride`` for token ``j``.
        Receptive fields overlap and are noncausal; BatchNorm during training
        also shares statistics across time, channels and recordings. Account
        for this when choosing masked spans and reconstruction targets.

        There is no ``ch_mask``: the spatial convolution has one weight per
        channel of the ``n_chans`` montage, so a recording cannot run on fewer
        channels.
        """
        if mask is not None:
            if mask.shape != x.shape or mask.dtype != torch.bool:
                raise ValueError(
                    "mask must be boolean with shape (batch, n_chans, n_times), "
                    "matching x; True hides an input sample."
                )
            mask = mask.to(device=x.device)  # (batch, n_chans, n_times)
            x = x.masked_fill(mask, 0.0)  # (batch, n_chans, n_times)
        # (batch, n_chans, n_times) -> (batch, 1, n_chans, n_times)
        x = self.add_kernel_dim(x)
        # (batch, 1, n_chans, n_times) -> (batch, n_filters, 1, n_steps)
        x = self.tsconv(x)
        # (batch, n_filters, 1, n_steps) -> (batch, n_filters, 1, n_steps)
        x = self.projection(x)
        # Keep the actual map for the optional token output, without a copy.
        temporal_map = x  # (batch, n_filters, 1, n_steps)
        # (batch, n_filters, 1, n_steps) -> (batch, n_steps * n_filters)
        x = self.flatten(x)
        # (batch, n_steps * n_filters) -> (batch, embed_dim)
        features = self.projector(x)
        if return_features:
            # (batch, n_filters, 1, n_steps) -> (batch, n_steps, n_filters)
            tokens = temporal_map.squeeze(2).transpose(1, 2)
            out: Dict[str, Optional[Tensor]] = {
                "features": features,
                "cls_token": None,
                "tokens": tokens,
            }
            return out
        # (batch, embed_dim) -> (batch, n_outputs)
        return self.final_layer(features)
