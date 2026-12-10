# Authors: Hui Zheng (original implementation)
#          Adam Mounir <am91ris@gmail.com> (braindecode adaptation)
#
# License: MIT
# Adapted from https://github.com/liulab-repository/Du-IN (MIT).
"""Du-IN (Zheng et al., NeurIPS 2024).

* paper: https://arxiv.org/abs/2405.11459
* code: https://github.com/liulab-repository/Du-IN
* weights: https://huggingface.co/braindecode/duin-pretrained (converted from
  https://huggingface.co/datasets/liulab-repository/Du-IN)
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from functools import partial
from typing import Any

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

from braindecode.functional import (
    init_weights_,
    patch_count,
    sinusoidal_positional_encoding,
)
from braindecode.functional.patches import _check_on_non_divisible
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import warn_if_sfreq_differs
from braindecode.modules import FeedForwardBlock, MultiHeadAttention, PatchTokenizer


class DuIN(EEGModuleMixin, nn.Module, license="mit"):
    r"""Du-IN from Zheng et al. (2024) [DuIN2024]_.

    :bdg-danger:`Foundation Model` :bdg-success:`Convolution`
    :bdg-info:`Attention/Transformer`

    .. figure:: ../_static/model/duin_arch.png
       :align: center
       :alt: Du-IN architecture
       :width: 1000px

       Du-IN VQ-VAE training (a) and Du-IN MAE training (b), reproduced from
       Fig. 3 of [DuIN2024]_ as shipped in the authors' code repository (MIT).

    .. rubric:: Architecture Overview

    Du-IN decodes speech from intracranial (sEEG) signals with **region-level**
    tokens: instead of one token per channel, the few channels recorded in a
    language-related region (ventral sensorimotor cortex, superior temporal
    gyrus) are fused into a single token per 100 ms patch [DuIN2024]_.

    1. Project the channels linearly into a small hidden "neural" space.
    2. Cut the signal into non-overlapping patches and encode each patch with a
       stack of strided 1D convolutions into one patch embedding.
    3. Add fixed sinusoidal temporal embeddings and run a Transformer encoder
       over the patch sequence.
    4. Flatten the encoded sequence and classify it with a one-hidden-layer MLP.

    .. rubric:: Macro Components

    ``DuIN.spatial_projection``
        **Operations.** A linear layer from the ``n_chans`` input channels to
        ``n_neural`` hidden channels, applied at every time sample.

        **Role.** Fuses the channels of the region into a common neural space.
        Its weights give the per-channel contribution scores used by the
        authors to select about 10 channels per subject.

    ``DuIN.spatial_encoder``
        **Operations.** Each patch of ``patch_size`` samples goes through
        ``Conv1d`` + ``BatchNorm1d`` blocks (``n_filters``, ``kernel_sizes``,
        ``strides``); the output, time-major, is flattened into one
        ``embed_dim``-dimensional patch embedding.

        **Role.** Turns a patch of raw signal into a region-level token.

    ``DuIN.encoder``
        **Operations.** Post-norm Transformer layers whose attention applies
        layer normalisation to the queries and keys of each head (as LaBraM),
        followed by a ReLU feed-forward block.

        **Role.** Models the dynamics across the patch sequence.

    ``DuIN.head_hidden`` and ``DuIN.final_layer``
        **Operations.** The encoded ``(n_patches, embed_dim)`` sequence is
        flattened, mapped to ``head_hidden_dim`` units with a ReLU, then to
        ``n_outputs`` by a linear layer.

        **Role.** The upstream "label prediction head" of the Du-IN CLS model.

    .. rubric:: Pretraining

    Du-IN is pretrained per subject in two stages: a VQ-VAE learns a discrete
    codebook of patch embeddings, then a masked model (Du-IN MAE) predicts the
    codebook indices of 50% masked patches. Fine-tuning ("Du-IN (mae)", 62.70%
    top-1 accuracy over the 61 words, averaged over 12 subjects) loads the
    encoder of the MAE and trains it with the head above. Only the
    classification model is ported here: the VQ-VAE, the codebook and the MAE
    token head are not.

    .. rubric:: Differences from the reference

    - The upstream head ends with a sigmoid and is trained with
      ``F.cross_entropy(torch.sigmoid(logits), target)``. The port returns
      the logits, as every braindecode classifier. Train with that loss to
      reproduce the paper: fine-tuning the released MAE checkpoints on the
      61-word task (12 subjects x 6 seeds) gives 60.2% top-1 with it and 55.6%
      with the cross-entropy on the logits.
    - The upstream subject layer maps a one-hot subject id to a
      channel-to-neural matrix. The released checkpoints are single-subject,
      so it is a plain linear layer (``spatial_projection``) here; the
      multi-subject variant ("Du-IN (poms)") is not ported.
    - The paper describes the patch convolutions as depthwise; the released
      code and checkpoints use full ``Conv1d`` layers, which the port follows.
    - The temporal embedding table is rebuilt from ``n_times`` and not stored
      in the state dict (it has no parameters).

    .. important::
       **Pre-trained weights.** The authors release one Du-IN checkpoint per
       subject (001 to 012) and pretraining stage (``mae``, the paper's
       Du-IN, and ``vqvae``) of their 61-word dataset (CC BY 4.0). They are
       converted to this class on the Hugging Face Hub at
       ``braindecode/duin-pretrained`` (``subj-<subject>/<stage>/
       model.safetensors``; the root ``model.safetensors`` is
       ``subj-001/mae``). Each was trained on that subject's 10 selected
       channels at 1000 Hz, so it only fits that subject's montage. The head
       is not pretrained, and it is the only part sized by ``n_times``: at
       another ``n_times``, ``from_pretrained`` loads the encoder and the head
       keeps its initialization::

           model = DuIN.from_pretrained(
               "braindecode/duin-pretrained",
               filename="subj-002/mae/model.safetensors",
           )

       The encoder matches the upstream ``duin_cls`` model to float precision
       on identical inputs. ``load_state_dict`` also accepts the original
       upstream checkpoints (``liulab-repository/Du-IN``, ``pretrains/duin/
       <subject>/<stage>/model/checkpoint-399.pth``) with ``strict=False``.

    .. versionadded:: 2.0

    Parameters
    ----------
    patch_size : int, optional
        Number of time samples per patch. Default 100 (100 ms at 1000 Hz), as
        the released model.
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How :class:`~braindecode.modules.PatchTokenizer` treats a time axis that
        is not a multiple of ``patch_size`` (right zero-pad, crop, or raise).
        The input window is padded or cropped before the spatial projection.
        The reference implementation requires a multiple (``"error"``); all
        three give the same model and output when ``n_times`` is a multiple of
        ``patch_size``.
    n_neural : int, optional
        Number of hidden channels of ``spatial_projection``. Default 16.
    n_filters : tuple of int, optional
        Output channels of each patch convolution. Default ``(128, 128, 16)``.
    kernel_sizes : tuple of int, optional
        Kernel size of each patch convolution. Default ``(19, 3, 3)``.
    strides : tuple of int, optional
        Stride of each patch convolution. Default ``(10, 1, 1)``. Their product
        must divide ``patch_size``.
    n_layers : int, optional
        Number of Transformer layers. Default 8.
    n_heads : int, optional
        Number of attention heads. Default 8.
    head_dim : int, optional
        Dimension of each attention head. Default 64 (so the attention width,
        512, is larger than ``embed_dim``, as upstream).
    ffn_dim : int, optional
        Inner dimension of the feed-forward blocks. Default 320.
    head_hidden_dim : int, optional
        Hidden units of the classification head. Default 128. ``0`` gives a
        single linear layer on the flattened sequence.
    activation : type[nn.Module], optional
        Activation of the feed-forward blocks and of the head. Default
        :class:`~torch.nn.ReLU`, as upstream.
    attn_drop_prob : float, optional
        Dropout on the attention weights. Default 0.2.
    drop_prob : float, optional
        Dropout after the first feed-forward layer. Default 0.2.

    References
    ----------
    .. [DuIN2024] Zheng, H., Wang, H.-T., Jiang, W.-B., Chen, Z.-T., He, L.,
       Lin, P.-Y., Wei, P.-H., Zhao, G.-G., & Liu, Y.-Z. (2024). Du-IN:
       Discrete units-guided mask modeling for decoding speech from
       intracranial neural signals. Advances in Neural Information Processing
       Systems 37 (NeurIPS 2024). arXiv:2405.11459. Code:
       https://github.com/liulab-repository/Du-IN (MIT).
    """

    _time_axis = "fixed"  # fixed: head_hidden.0.weight
    _channel_axis = "fixed"  # fixed: spatial_projection.weight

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
        patch_size: int = 100,
        on_non_divisible: str = "pad",
        n_neural: int = 16,
        n_filters: tuple[int, ...] = (128, 128, 16),
        kernel_sizes: tuple[int, ...] = (19, 3, 3),
        strides: tuple[int, ...] = (10, 1, 1),
        n_layers: int = 8,
        n_heads: int = 8,
        head_dim: int = 64,
        ffn_dim: int = 320,
        head_hidden_dim: int = 128,
        activation: type[nn.Module] = nn.ReLU,
        attn_drop_prob: float = 0.2,
        drop_prob: float = 0.2,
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

        if patch_size < 1 or any(s < 1 for s in strides):
            raise ValueError(
                f"patch_size ({patch_size}) and strides ({strides}) must be positive."
            )
        if patch_size % math.prod(strides):
            raise ValueError(
                f"patch_size ({patch_size}) must be divisible by the product of "
                f"strides ({math.prod(strides)})."
            )
        _check_on_non_divisible(on_non_divisible)
        warn_if_sfreq_differs("DuIN", self._sfreq, 1000)

        # ceil for "pad", floor for "crop" (raises below one patch), exact for
        # "error" (raises otherwise): the count the tokenizer produces.
        self.n_patches = patch_count(self.n_times, patch_size, on_non_divisible)
        self.on_non_divisible = on_non_divisible
        self.patch_tokenizer = PatchTokenizer(
            patch_size, self.n_times, on_non_divisible=on_non_divisible
        )
        self._n_times_step = patch_size
        # Time-major flattening of the last convolution: (frames, filters).
        self.embed_dim = n_filters[-1] * (patch_size // math.prod(strides))

        self.spatial_projection = nn.Linear(self.n_chans, n_neural)
        self.to_patches = Rearrange(
            "batch neural (patches time) -> (batch patches) neural time",
            time=patch_size,
        )
        # Conv1d + BatchNorm1d per block, no activation, as upstream
        # PatchTokenizer: strided convolutions pad (kernel_size - 1) // 2.
        blocks = []
        in_channels = n_neural
        for out_channels, kernel_size, stride in zip(
            n_filters, kernel_sizes, strides, strict=True
        ):
            padding = "same" if stride == 1 else (kernel_size - 1) // 2
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding),
                    nn.BatchNorm1d(out_channels),
                )
            )
            in_channels = out_channels
        self.spatial_encoder = nn.Sequential(*blocks)
        self.to_tokens = Rearrange(
            "(batch patches) filters frames -> batch patches (frames filters)",
            patches=self.n_patches,
        )
        self.register_buffer(
            "time_embedding",
            sinusoidal_positional_encoding(self.n_patches, self.embed_dim),
            persistent=False,
        )
        self.encoder = nn.Sequential(
            *[
                _DuINTransformerLayer(
                    self.embed_dim,
                    n_heads,
                    head_dim,
                    ffn_dim,
                    activation,
                    attn_drop_prob,
                    drop_prob,
                )
                for _ in range(n_layers)
            ]
        )
        self.flatten = nn.Flatten(start_dim=1)
        n_features = self.n_patches * self.embed_dim
        if head_hidden_dim:
            self.head_hidden = nn.Sequential(
                nn.Linear(n_features, head_hidden_dim), activation()
            )
            n_features = head_hidden_dim
        else:
            self.head_hidden = nn.Identity()
        self.final_layer = nn.Linear(n_features, self.n_outputs)

        # Upstream initialisation: truncated normal for the linear layers, and
        # the Transformer ones scaled by 1 / sqrt(2 * depth).
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Model-specific initialization (see ``reset_parameters``)."""
        trunc = partial(nn.init.trunc_normal_, std=0.02)
        linear_init = partial(init_weights_, weights={nn.Linear: trunc}, norms=())
        linear_init(self.spatial_projection)
        for depth, layer in enumerate(self.encoder, start=1):

            def scaled(weight, depth=depth):
                trunc(weight)
                weight.data.div_(math.sqrt(2.0 * depth))

            layer.apply(partial(init_weights_, weights={nn.Linear: scaled}, norms=()))
        self.head_hidden.apply(linear_init)
        linear_init(self.final_layer)

    def load_state_dict(
        self, state_dict: Mapping[str, Any], *args: Any, **kwargs: Any
    ) -> torch.nn.modules.module._IncompatibleKeys:
        """Also accept an upstream Du-IN checkpoint (``duin_mae``/``duin_cls``)
        and a checkpoint saved at another ``n_times``.

        Upstream keys are renamed to this implementation. The pretraining
        parts (``mask_emb``, the VQ codebook, the MAE token head), the fixed
        temporal table and the upstream classification head are dropped, so
        load such a checkpoint with ``strict=False``. A head that reads
        another number of patches keeps this model's weights, with a warning.
        """
        if "subj_block.subj_layer.W.weight" in state_dict:
            state_dict = _convert_upstream_state_dict(
                state_dict, self.spatial_projection.out_features
            )
        first_head_key = next(
            (
                k
                for k in ("head_hidden.0.weight", "final_layer.weight")
                if k in state_dict
            ),
            None,
        )
        n_features = self.n_patches * self.embed_dim
        own_head = {}
        if (
            first_head_key is not None
            and state_dict[first_head_key].shape[1] != n_features
        ):
            warnings.warn(
                f"The checkpoint's head reads {state_dict[first_head_key].shape[1]} "
                f"features and this model's {n_features} (n_patches * embed_dim): "
                "the head keeps its initialization.",
                UserWarning,
                stacklevel=2,
            )
            own_head = {
                k: v
                for k, v in self.state_dict().items()
                if k.startswith(("head_hidden.", "final_layer."))
            }
            state_dict = {**state_dict, **own_head}
        result = super().load_state_dict(state_dict, *args, **kwargs)
        provenance = self.__dict__.get("_pretrained_provenance")
        if provenance is not None:
            # These entries were supplied by this model, not the checkpoint.
            provenance["loaded"].difference_update(own_head)
        return result

    def reset_head(self, n_outputs: int) -> None:
        """Swap the classification head for a new number of outputs."""
        self._set_n_outputs(n_outputs)
        head = nn.Linear(self.final_layer.in_features, n_outputs)
        self.final_layer = head.to(self.final_layer.weight)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Decode a batch of signals.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, n_chans, n_times)``.
        return_features : bool
            If ``True``, return the flattened encoded sequence the head
            consumes, ``(batch, n_patches * embed_dim)``, as
            ``{"features": features, "cls_token": None}`` (braindecode
            foundation-model convention; Du-IN has no class token). A
            TorchScript-compiled model returns the logits instead.

        Returns
        -------
        torch.Tensor or dict
            Class logits of shape ``(batch, n_outputs)``, or the feature dict
            when ``return_features`` is set.
        """
        # 0. pad, crop or reject a window that is not a multiple of patch_size
        x = self.patch_tokenizer.prepare_input(x)
        # 1. channels -> neural space: (batch, n_neural, n_patches * patch_size)
        h = self.spatial_projection(x.transpose(1, 2)).transpose(1, 2)
        # 2. one token per patch: (batch, n_patches, embed_dim)
        tokens = self.to_tokens(self.spatial_encoder(self.to_patches(h)))
        # 3. temporal embedding and Transformer encoder
        z = self.encoder(tokens + self.time_embedding.to(tokens.dtype))
        # 4. flatten and classify
        features = self.flatten(z)
        logits = self.final_layer(self.head_hidden(features))
        if return_features:
            if torch.jit.is_scripting():
                return logits
            return {"features": features, "cls_token": None}  # nosec B105
        return logits


class _DuINTransformerLayer(nn.Module):
    """Post-norm Transformer layer (upstream ``TransformerBlock``)."""

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        head_dim: int,
        ffn_dim: int,
        activation: type[nn.Module],
        attn_drop_prob: float,
        drop_prob: float,
    ):
        super().__init__()
        self.attn = MultiHeadAttention(
            embed_dim, n_heads, attn_drop_prob, head_dim=head_dim, qk_norm=True
        )
        self.norm_attn = nn.LayerNorm(embed_dim)
        self.ffn = FeedForwardBlock(
            embed_dim, 1, drop_prob, activation, hidden_features=ffn_dim
        )
        self.norm_ffn = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm_attn(x + self.attn(x))
        return self.norm_ffn(x + self.ffn(x))


# Upstream encoder-layer prefixes -> DuIN keys.
_UPSTREAM_LAYER_KEYS = {
    "mha.W_q.W.": "attn.queries.",
    "mha.W_k.W.": "attn.keys.",
    "mha.W_v.W.": "attn.values.",
    "mha.norm_q.": "attn.q_norm.",
    "mha.norm_k.": "attn.k_norm.",
    "mha.proj.0.": "attn.projection.",
    "norm_mha.": "norm_attn.",
    "ffn.fc1.0.": "ffn.0.",
    "ffn.fc2.0.": "ffn.3.",
    "norm_ffn.": "norm_ffn.",
}


def _convert_upstream_state_dict(state_dict, n_neural: int) -> dict:
    """Rename an upstream Du-IN state dict to :class:`DuIN` keys.

    Keys without a counterpart (``mask_emb``, the fixed ``emb_time`` table, the
    attention scale constants, ``vq_block``, ``contra_block``, the upstream
    heads) are dropped.
    """
    converted = {}
    for key, value in state_dict.items():
        if key == "subj_block.subj_layer.W.weight":
            # The subject layer of an n-subject model holds one matrix per
            # subject; keeping column 0 of a multi-subject one would be wrong.
            if value.shape[1] != 1:
                raise ValueError(
                    "Only single-subject Du-IN checkpoints can be loaded; this "
                    f"one has {value.shape[1]} subjects."
                )
            # (n_chans * n_neural, 1) -> nn.Linear weight (n_neural, n_chans)
            converted["spatial_projection.weight"] = (
                value[:, 0].reshape(-1, n_neural).T.contiguous()
            )
        elif key == "subj_block.subj_layer.B.weight":
            converted["spatial_projection.bias"] = value[:, 0]
        elif key.startswith("tokenizer.conv_blocks."):
            # tokenizer.conv_blocks.<block>.<0: conv | 1: batch norm>.1.<param>
            _, _, block, part, _, param = key.split(".", 5)
            converted[f"spatial_encoder.{block}.{part}.{param}"] = value
        elif key.startswith("encoder.1.xfmr_blocks."):
            _, _, _, layer, rest = key.split(".", 4)
            for src, dst in _UPSTREAM_LAYER_KEYS.items():
                if rest.startswith(src):
                    converted[f"encoder.{layer}.{dst}{rest[len(src) :]}"] = value
    return converted
