# Authors: Runkai Zhang <271013216@qq.com>
#          Julien Gadonneix (braindecode adaptation)
#
# License: MIT
# Adapted from https://github.com/RunKZhang/EpiNT (MIT).

from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange

from braindecode.functional import (
    apply_rotary,
    check_ch_mask,
    init_weights_,
    masked_mean,
    pack_channels,
    rotary_angles,
    rotary_frequencies,
    unpack_channels,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import FeedForwardBlock

# Upstream head init: Kaiming-uniform weight, zero bias.
_init_head = partial(
    init_weights_, weights={nn.Linear: nn.init.kaiming_uniform_}, norms=()
)


class EpiNT(EEGModuleMixin, nn.Module, license="mit"):
    r"""EpiNT from Zhang et al. (2025) [EpiNT2025]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer`

    .. figure:: https://raw.githubusercontent.com/RunKZhang/EpiNT/master/assets/ModelStructure.png
       :align: center
       :alt: EpiNT architecture

    .. versionadded:: 2.0

    EpiNT (Epilepsy Neurophysiological Transformer) is pretrained on 2,700 hours
    of scalp EEG and intracranial EEG (ECoG, sEEG) from 1,199 patients. It is
    **channel independent**: every channel is encoded alone, so one checkpoint
    serves any montage and modality.

    .. rubric:: Architecture Overview

    1. ``instance_norm`` z-scores each channel over the whole window (affine,
       one scale and one offset shared by all channels).
    2. ``patch_embedding`` projects non-overlapping patches of ``patch_size``
       samples to ``embed_dim`` (the samples after the last full patch are
       dropped), and a learned ``cls_token`` is prepended.
    3. ``encoder`` is a stack of post-norm Transformer layers with rotary
       position embeddings (RoPE) in the self-attention. As upstream, each
       ``LayerNorm`` spans the token **and** feature axes, so the number of
       patches (``n_times // patch_size``) is fixed at construction.
    4. The class token of each channel is averaged over channels and
       ``final_layer`` (dropout and one linear layer) classifies it.

    As channels are encoded independently, the number of channels may differ
    between batches, and within one batch when the recordings are padded to a
    common count and ``ch_mask`` (see :meth:`forward`) flags the real ones.

    The pretraining mask token and frequency-domain mapping quantizer are not
    used downstream, so they are not part of this module.

    Parameters
    ----------
    patch_size : int, optional
        Samples per patch. Default 256.
    embed_dim : int, optional
        Transformer width. Default 512.
    n_layers : int, optional
        Number of Transformer layers. Default 6.
    n_heads : int, optional
        Number of attention heads; ``embed_dim // n_heads`` must be even for
        RoPE. Default 8.
    ffn_dim : int, optional
        Inner dimension of the feed-forward blocks. Default 2048.
    drop_prob : float, optional
        Dropout in the Transformer layers. Default 0.1.
    head_drop_prob : float, optional
        Dropout before ``final_layer``. Default 0.1.
    rope_theta : float, optional
        RoPE base frequency. Default 10000.
    activation : type[nn.Module], optional
        Feed-forward activation. Default ``nn.ReLU``, as pretrained.

    Notes
    -----
    **Input.** The pretrained weights expect ``n_times=3072``: 12 s at 256 Hz
    (scalp EEG) or 3 s at 1024 Hz (iEEG), in microvolts as the authors prepare
    them (``instance_norm`` has ``eps=1e-5``, so signals in volts are not scaled
    to unit variance). The authors classify single-channel samples
    (``n_chans=1``).

    **Weights.** The authors' weights are plain files in their repository, not
    a release (`License <https://github.com/RunKZhang/EpiNT/blob/master/LICENSE>`_):
    ``weights/representations.bin`` (the pretrained backbone) and
    ``weights/finetune_on_MAYO.bin`` (a linear probe of it on MAYO). Both load
    through :attr:`mapping`, the probe with ``strict=True``::

        state = torch.load("representations.bin", map_location="cpu")
        model = EpiNT(n_chans=1, n_outputs=2, n_times=3072)
        model.load_state_dict(state, strict=False)  # no head, mask token unused

    The authors' fine-tuning code at the time of the paper applies the
    cross-entropy to softmax outputs (changed upstream in August 2025); with it
    and seed 0 their code trains a MAYO probe with the scores of
    ``finetune_on_MAYO.bin`` (F1 0.916, accuracy 0.851).

    **Replication.** With the released weights, the port matches the authors'
    code within float rounding (logits within 1.4e-6 in float32). Fine-tuned
    with the authors' protocol, the three MAYO cells of Table 3 (the authors'
    test patients) are within 3 % of the paper. Linear probing on CHB-MIT and
    FNUSA gives 0.73-0.76 with both the port and the authors' code (paper: 0.857
    and 0.805); the paper does not publish its test patients for these two
    datasets or the runs behind its mean ± std.

    References
    ----------
    .. [EpiNT2025] Zhang, R., Yu, H., Gan, J. Q. and Wang, H., 2025.
       Cross-modal epileptic signal harmonization: Frequency domain mapping
       quantization for pre-training a unified neurophysiological transformer.
       arXiv:2506.17068.
       Code: https://github.com/RunKZhang/EpiNT
    """

    _time_axis = "fixed"  # fixed: encoder.0.norm1.bias
    _channel_axis = "free"

    def __init__(
        self,
        patch_size: int = 256,
        embed_dim: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        ffn_dim: int = 2048,
        drop_prob: float = 0.1,
        head_drop_prob: float = 0.1,
        rope_theta: float = 10000.0,
        activation: type[nn.Module] = nn.ReLU,
        # braindecode signal parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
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

        if embed_dim % n_heads or (embed_dim // n_heads) % 2:
            raise ValueError(
                f"embed_dim={embed_dim} must split into n_heads={n_heads} heads "
                "of even width for RoPE."
            )
        self.patch_size = patch_size
        self.n_patches = self.n_times // patch_size
        if self.n_patches < 1:
            raise ValueError(
                f"n_times={self.n_times} is shorter than one patch "
                f"(patch_size={patch_size})."
            )
        n_tokens = self.n_patches + 1

        self.add_channel_axis = Rearrange("rows times -> rows 1 times")
        self.instance_norm = nn.InstanceNorm1d(1, affine=True)
        self.patchify = Rearrange(
            "batch 1 (patches size) -> batch patches size", size=patch_size
        )
        self.patch_embedding = nn.Linear(patch_size, embed_dim)
        self.cls_token = nn.Parameter(torch.empty(embed_dim))
        nn.init.normal_(self.cls_token, std=0.1)
        # Interleaved-pair RoPE angles, as ``precompute_freqs_cis`` upstream.
        head_dim = embed_dim // n_heads
        angles = rotary_angles(
            torch.arange(n_tokens).float(), rotary_frequencies(head_dim, rope_theta)
        )  # (tokens, head_dim)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)
        self.encoder = nn.ModuleList(
            [
                _EpiNTLayer(
                    n_tokens, embed_dim, n_heads, ffn_dim, drop_prob, activation
                )
                for _ in range(n_layers)
            ]
        )
        self.final_layer = nn.Sequential(
            nn.Dropout(head_drop_prob), nn.Linear(embed_dim, self.n_outputs)
        )
        _init_head(self.final_layer[1])

        self.mapping = {
            "norm.weight": "instance_norm.weight",
            "norm.bias": "instance_norm.bias",
            "embed.proj.weight": "patch_embedding.weight",
            "embed.proj.bias": "patch_embedding.bias",
            "embed.cls_embed": "cls_token",
            "head.weight": "final_layer.1.weight",
            "head.bias": "final_layer.1.bias",
        }
        # Upstream calls the encoder ``transformer_encoder`` and the FFN linears
        # ``linear1``/``linear2`` (here ``FeedForwardBlock`` children 0 and 3).
        for key in self.encoder.state_dict():
            upstream = key.replace("ffn.0.", "ffn.linear1.")
            upstream = upstream.replace("ffn.3.", "ffn.linear2.")
            self.mapping[f"transformer_encoder.{upstream}"] = f"encoder.{key}"

    def _init_parameters(self) -> None:
        """Model-specific initialization (see ``reset_parameters``); the
        constructor initializes the token and head as it builds them."""
        nn.init.normal_(self.cls_token, std=0.1)
        _init_head(self.final_layer[1])

    def reset_head(self, n_outputs: int) -> None:
        self._set_n_outputs(n_outputs)
        old = self.final_layer[1]
        head = nn.Linear(old.in_features, n_outputs).to(old.weight)
        _init_head(head)
        self.final_layer[1] = head

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        ch_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Classify a batch of signals.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, n_chans, n_times)``; ``n_chans`` may differ
            from the construction one.
        return_features : bool
            If ``True``, return ``{"features": pooled, "cls_token": cls,
            "tokens": tokens}``: ``cls`` holds the class token of every channel,
            shape ``(batch, n_chans, embed_dim)``, ``pooled`` is its mean over
            channels and ``tokens`` the patch tokens, ``(batch, n_chans,
            n_patches, embed_dim)``. A scripted model ignores this flag.
        ch_mask : torch.Tensor, optional
            ``(batch, n_chans)`` mask of real channels, see
            :func:`~braindecode.functional.check_ch_mask`. Padded channels are dropped first; their
            rows of ``cls`` and ``tokens`` are zero.

        Returns
        -------
        torch.Tensor or dict
            Logits of shape ``(batch, n_outputs)``, or the feature dict.
        """
        mask = check_ch_mask(ch_mask, x)
        n_chans = x.shape[1]
        # Each real channel is its own sequence; padding is dropped here.
        x = pack_channels(x, mask)
        z = self.instance_norm(self.add_channel_axis(x))  # (n_real, 1, times)
        z = z[..., : self.n_patches * self.patch_size]
        z = self.patch_embedding(self.patchify(z))  # (n_real, patches, dim)
        cls = self.cls_token.expand(z.shape[0], 1, -1).to(z)
        z = torch.cat([cls, z], dim=1)  # (n_real, tokens, dim)
        cos, sin = self.rope_cos.to(z), self.rope_sin.to(z)
        for layer in self.encoder:
            z = layer(z, cos, sin)
        cls_token = unpack_channels(z[:, 0], mask, n_chans)  # (batch, chans, dim)
        pooled = masked_mean(cls_token, mask, [1])  # (batch, dim)
        if not torch.jit.is_scripting() and return_features:
            tokens = unpack_channels(z[:, 1:], mask, n_chans)
            return {"features": pooled, "cls_token": cls_token, "tokens": tokens}
        return self.final_layer(pooled)


class _RoPEAttention(nn.Module):
    """Multi-head self-attention with RoPE on queries and keys."""

    def __init__(self, embed_dim: int, n_heads: int):
        super().__init__()
        self.w_q = nn.Linear(embed_dim, embed_dim)
        self.w_k = nn.Linear(embed_dim, embed_dim)
        self.w_v = nn.Linear(embed_dim, embed_dim)
        self.w_concat = nn.Linear(embed_dim, embed_dim)
        self.split_heads = Rearrange(
            "batch tokens (heads dim) -> batch heads tokens dim", heads=n_heads
        )
        self.merge_heads = Rearrange(
            "batch heads tokens dim -> batch tokens (heads dim)"
        )

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        q = self.split_heads(self.w_q(x))
        k = self.split_heads(self.w_k(x))
        v = self.split_heads(self.w_v(x))
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.w_concat(self.merge_heads(out))


class _EpiNTLayer(nn.Module):
    """Post-norm Transformer layer; the LayerNorms span tokens and features."""

    def __init__(
        self,
        n_tokens: int,
        embed_dim: int,
        n_heads: int,
        ffn_dim: int,
        drop_prob: float,
        activation: type[nn.Module],
    ):
        super().__init__()
        self.attention = _RoPEAttention(embed_dim, n_heads)
        self.norm1 = nn.LayerNorm([n_tokens, embed_dim])
        self.dropout1 = nn.Dropout(drop_prob)
        self.ffn = FeedForwardBlock(
            emb_size=embed_dim,
            expansion=1,
            drop_p=drop_prob,
            activation=activation,
            hidden_features=ffn_dim,
            output_drop_p=drop_prob,
        )
        self.norm2 = nn.LayerNorm([n_tokens, embed_dim])
        self.dropout2 = nn.Dropout(drop_prob)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = self.norm1(x + self.dropout1(self.attention(x, cos, sin)))
        return self.norm2(x + self.dropout2(self.ffn(x)))
