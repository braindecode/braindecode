# License: Apache-2.0
"""This implementation is adapted from ETH Zurich's BioFoundation repository.

Döner, B., Ingolfsson, T. M., Benini, L., & Li, Y. (2025).
LUNA: Efficient and Topology-Agnostic Foundation Model for EEG Signal Analysis.
The Thirty-Ninth Annual Conference on Neural Information Processing Systems, NeurIPS.
Retrieved from https://openreview.net/forum?id=uazfjnFL0G

Original Authors: Berkay Döner, Thorir Mar Ingolfsson
Braindecode Adaptation: Bruno Aristimunha
Contributions: Sarthak Tayal <sarthaktayal2@gmail.com>

the LICENSE Of this file is APACHE-2.0.
"""

import math
import warnings
from functools import partial
from typing import Any, Dict, Optional, Tuple, Type, Union

import torch
import torch.fft as fft
import torch.nn as nn
import torch.nn.functional as F

from braindecode.functional import (
    apply_rotary,
    check_ch_mask,
    init_weights_,
    masked_group_norm,
    rotary_angles,
    rotary_frequencies,
    spectral_input,
)
from braindecode.models.base import EEGModuleMixin, deprecated_forward_kwargs
from braindecode.models.util import chs_info_positions
from braindecode.modules import PreNormBlock, TimmMlp
from braindecode.modules.blocks import PatchTokenizer

# Weight initialization of the reference implementation.
_init_weights = partial(init_weights_, weights={nn.Linear: nn.init.xavier_normal_})


class LUNA(EEGModuleMixin, nn.Module, license="apache-2.0"):
    r"""LUNA from Döner et al [LUNA]_.

    :bdg-success:`Convolution` :bdg-danger:`Foundation Model` :bdg-dark-line:`Channel`

    .. figure:: https://arxiv.org/html/2510.22257v1/x1.png
        :align: center
        :alt: LUNA Architecture.

    LUNA is a topology-invariant EEG model that processes signals from varying
    numbers of channels using a channel-unification mechanism with learned queries.

    The architecture consists of:
    1. Patch Feature Extraction (temporal CNN + FFT-based features)
    2. Channel-Unification Module (cross-attention with learned queries)
    3. Patch-wise Temporal Encoder (RoPE-based transformer)
    4. Decoder Heads (classification or reconstruction)

    .. important::
       **Pre-trained Weights Available**

       This model has pre-trained weights available on the Hugging Face Hub
       at `PulpBio/LUNA <https://huggingface.co/PulpBio/LUNA>`_.

       Available model variants:

       - **LUNA_base.safetensors** - Base model (embed_dim=64, num_queries=4, depth=8)
       - **LUNA_large.safetensors** - Large model (embed_dim=96, num_queries=6, depth=10)
       - **LUNA_huge.safetensors** - Huge model (embed_dim=128, num_queries=8, depth=24)

       Example loading for fine-tuning:

       .. code-block:: python

           from braindecode.models import LUNA

           # Load pre-trained base model from Hugging Face Hub
           model = LUNA.from_pretrained(
               "PulpBio/LUNA",
               filename="LUNA_base.safetensors",
               n_outputs=2,
               n_chans=22,
               n_times=1000,
               embed_dim=64,
               num_queries=4,
               depth=8,
           )

       To push your own trained model to the Hub:

       .. code-block:: python

           # After training your model
           model.push_to_hub(
               repo_id="username/my-luna-model", commit_message="Upload trained LUNA model"
           )

       Requires installing ``braindecode[hub]`` for Hub integration.

    Parameters
    ----------
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How :class:`~braindecode.modules.PatchTokenizer` treats a time axis that
        is not a multiple of ``patch_size`` (right zero-pad, crop, or raise).
    patch_size : int
        Number of time samples per patch. Must be a positive multiple of 4.
        Default: 40.
    num_queries : int
        Number of learned queries for channel unification.
        Paper uses: 4 (Base), 6 (Large), 8 (Huge). Default: 4.
    embed_dim : int
        Embedding dimension for patch features. Must be a positive multiple of 16.
        Paper uses: 64 (Base), 96 (Large), 128 (Huge). Default: 64.
    depth : int
        Number of transformer encoder blocks.
        Paper uses: 8 (Base), 10 (Large), 24 (Huge). Default: 8.
    num_heads : int
        Number of attention heads in channel unification.
        Default: 2.
    mlp_ratio : float
        Ratio of MLP hidden dimension to embedding dimension. Default: 4.0.
    norm_layer : nn.Module
        Normalization layer class. Default: nn.LayerNorm.
    activation : type of torch.nn.Module, default=nn.GELU
        Activation class of the MLP that embeds the channel locations.
    drop_prob_chan : float, default=0.0
        Dropout probability of the MLP that embeds the channel locations.
    drop_path : float
        Stochastic depth rate. Default: 0.0.
    attn_drop : float
        Dropout rate on the attention weights of the transformer encoder
        blocks (the original LUNA uses 0). Default: 0.0.

    References
    ----------
    .. [LUNA] Döner, B., Ingolfsson, T. M., Benini, L., & Li, Y. (2025).
        LUNA: Efficient and Topology-Agnostic Foundation Model for EEG Signal Analysis.
        The Thirty-Ninth Annual Conference on Neural Information Processing Systems - NeurIPS.
        Retrieved from https://openreview.net/forum?id=uazfjnFL0G
    """

    _time_axis = "free"
    _channel_axis = "free"

    def __init__(
        self,
        # Braindecode EEGModuleMixin parameters
        n_outputs: Optional[int] = None,
        n_chans: Optional[int] = None,
        n_times: Optional[int] = None,
        sfreq: Optional[float] = None,
        chs_info: Optional[Any] = None,
        input_window_seconds: Optional[float] = None,
        # Model-specific parameters
        patch_size: int = 40,
        num_queries: int = 4,
        embed_dim: int = 64,
        depth: int = 8,
        num_heads: int = 2,
        mlp_ratio: float = 4.0,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        drop_path: float = 0.0,
        drop_prob_chan: float = 0.0,
        attn_drop: float = 0.0,
        activation: Type[nn.Module] = nn.GELU,
        on_non_divisible: str = "pad",
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
    ) -> None:
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            n_times=n_times,
            sfreq=sfreq,
            chs_info=chs_info,
            input_window_seconds=input_window_seconds,
            channel_strategy=channel_strategy,
            channel_strategy_kwargs=channel_strategy_kwargs,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq

        # Mapping for loading pretrained weights
        self.mapping = {
            "channel_location_embedder.0.fc1.weight": "channel_location_embedder.fc1.weight",
            "channel_location_embedder.0.fc1.bias": "channel_location_embedder.fc1.bias",
            "channel_location_embedder.0.fc2.weight": "channel_location_embedder.fc2.weight",
            "channel_location_embedder.0.fc2.bias": "channel_location_embedder.fc2.bias",
            "channel_location_embedder.0.norm.weight": "channel_location_embedder.norm.weight",
            "channel_location_embedder.0.norm.bias": "channel_location_embedder.norm.bias",
            "cross_attn.temparature": "cross_attn.temperature",  # typo in pretrained weights
        }

        # The temporal stem flattens four positions per output channel and
        # splits its embed_dim // 4 channels into four normalization groups.
        if patch_size < 4 or patch_size % 4:
            raise ValueError(
                f"patch_size must be a positive multiple of 4, got {patch_size}."
            )
        if embed_dim < 16 or embed_dim % 16:
            raise ValueError(
                f"embed_dim must be a positive multiple of 16, got {embed_dim}."
            )

        # Model parameters
        self.num_classes = self.n_outputs if self.n_outputs else 0
        self.embed_dim = embed_dim
        self.num_queries = num_queries
        self.patch_size = patch_size
        self.tokenizer = PatchTokenizer(
            patch_size=patch_size,
            n_times=self.n_times if self._n_times is not None else patch_size,
            on_non_divisible=on_non_divisible,
        )
        self.patch_embed_size = embed_dim
        self.num_heads = num_heads
        self.depth = depth
        self.drop_path = drop_path
        self.attn_drop = attn_drop
        self.drop_prob_chan = drop_prob_chan
        self.mlp_ratio = mlp_ratio
        self.activation = activation

        # Layers
        self.patch_embed = _PatchEmbedNetwork(
            embed_dim=self.embed_dim,
            patch_size=self.patch_size,
            on_non_divisible=on_non_divisible,
        )
        self.freq_embed = _FrequencyFeatureEmbedder(
            embed_dim=self.embed_dim, patch_size=self.patch_size
        )
        self.channel_location_embedder = TimmMlp(
            in_features=int(self.patch_embed_size),
            out_features=int(self.patch_embed_size),
            hidden_features=int(self.patch_embed_size * 2),
            act_layer=self.activation,
            drop=self.drop_prob_chan,
            norm_layer=norm_layer,
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.cross_attn = _CrossAttentionBlock(
            num_queries=self.num_queries,
            input_embed_dim=self.embed_dim,
            output_embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            ff_dim=int(self.mlp_ratio * self.embed_dim),
            norm_layer=norm_layer,
        )
        self.blocks = nn.ModuleList(
            [
                PreNormBlock(
                    int(self.embed_dim * self.num_queries),
                    _RotarySelfAttentionBlock(
                        dim=int(self.embed_dim * self.num_queries),
                        num_heads=int(self.num_heads * self.num_queries),
                        qkv_bias=True,
                        qk_scale=None,
                        attn_drop=self.attn_drop,
                        proj_drop=0.0,
                    ),
                    _FeedForwardBlock(
                        dim=int(self.embed_dim * self.num_queries),
                        hidden_dim=int(
                            int(self.embed_dim * self.num_queries) * self.mlp_ratio
                        ),
                        dropout=0.0,
                    ),
                    norm_layer=norm_layer,
                    drop_path=self.drop_path,
                )
                for i in range(depth)
            ]
        )
        self.norm = norm_layer(int(self.embed_dim * self.num_queries))

        self._register_channel_locations()

        if self.num_classes == 0:
            self.decoder_head = _PatchReconstructionHeadWithQueries(
                input_dim=self.patch_size,
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                num_queries=self.num_queries,
            )
            self.channel_emb = _ChannelEmbeddings(self.embed_dim)
        else:
            self.final_layer = _ClassificationHeadWithQueries(
                input_dim=self.patch_size,
                num_queries=self.num_queries,
                embed_dim=self.embed_dim,
                num_classes=self.num_classes,
                num_heads=self.num_heads,
            )
            self.mask_token.requires_grad = (
                False  # no use of mask token for classification
            )

        self._init_parameters()
        self.on_non_divisible = on_non_divisible
        self._n_times_step = self.patch_size
        self._snaps_in_prepare_inputs = False
        self._min_n_times = 1 if on_non_divisible == "pad" else self.patch_size

    def _init_parameters(self) -> None:
        self.cross_attn.initialize_weights()
        trunc_normal_(self.mask_token, std=0.02)
        self.apply(_init_weights)
        self.fix_init_weight()

    def reset_head(self, n_outputs: int) -> None:
        """Replace the classification head for ``n_outputs`` classes.

        A reconstruction model (``n_outputs=0``) becomes a classifier: its
        decoder and channel embedding are removed.
        """
        self._set_n_outputs(n_outputs)
        self.num_classes = n_outputs
        self.final_layer = _ClassificationHeadWithQueries(
            input_dim=self.patch_size,
            num_queries=self.num_queries,
            embed_dim=self.embed_dim,
            num_classes=n_outputs,
            num_heads=self.num_heads,
        )
        self.final_layer.apply(_init_weights)
        if hasattr(self, "decoder_head"):
            del self.decoder_head
            del self.channel_emb
            self.mask_token.requires_grad = False

    def initialize_weights(self) -> None:
        """Re-run LUNA's own weight initialization.

        .. deprecated:: 2.0
            ``initialize_weights`` was renamed to the private
            ``_init_parameters`` and will be removed in a future release.
            Use :meth:`reset_parameters`, which first resets every layer to
            its PyTorch default and then applies this initialization.
        """
        warnings.warn(
            "LUNA.initialize_weights() is deprecated and will be removed in a "
            "future release; use LUNA.reset_parameters() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._init_parameters()

    def fix_init_weight(self) -> None:
        def rescale(param: torch.Tensor, layer_id: int) -> None:
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def prepare_tokens(
        self,
        x_signal: torch.Tensor,
        channel_locations: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        ch_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_channels = channel_locations.shape[1]
        n_valid_times = x_signal.shape[-1]
        x_signal = self.tokenizer.prepare_input(x_signal)
        if mask is not None:
            mask = self.tokenizer.prepare_input(mask)
        num_patches_per_channel = x_signal.shape[-1] // self.patch_size
        x_patched = self.patch_embed(x_signal, ch_mask)
        freq_embed = self.freq_embed(x_signal, n_valid_times)
        x_patched = x_patched + freq_embed
        x_masked = x_patched.clone()  # (B, N, D), N = C * num_patches_per_channel

        if mask is not None:
            mask_tokens = self.mask_token.repeat(
                x_masked.shape[0], x_masked.shape[1], 1
            )  # (B, N, D) N = C * num_patches_per_channel
            # (B, C, T) -> (B, N, P)
            mask = mask.unflatten(-1, (-1, self.patch_size)).flatten(1, 2)
            mask = (
                (mask.sum(dim=-1) > 0).unsqueeze(-1).float()
            )  # (B, N, 1), since a patch is either fully masked or not
            x_masked = torch.where(mask.to(torch.bool), mask_tokens, x_masked)

        dtype = channel_locations.dtype
        # Normalise in at least float32: the 1e-8 below underflows float16.
        channel_locations = channel_locations.to(
            torch.promote_types(dtype, torch.float32)
        )
        lows, highs = channel_locations, channel_locations
        if ch_mask is not None:
            # Padded rows may hold anything; the range spans the real ones.
            padded = ~ch_mask[:, :, None]
            channel_locations = channel_locations.masked_fill(padded, 0.0)
            lows = channel_locations.masked_fill(padded, float("inf"))
            highs = channel_locations.masked_fill(padded, float("-inf"))
        channel_min = torch.min(lows, dim=1, keepdim=True)[0]
        channel_max = torch.max(highs, dim=1, keepdim=True)[0]
        channel_locations = (channel_locations - channel_min) / (
            channel_max - channel_min + 1e-8
        )

        if mask is not None:
            channel_locations = (
                channel_locations + torch.randn_like(channel_locations) * 0.02
            )

        channel_locations = nerf_positional_encoding(
            channel_locations, self.patch_embed_size
        ).to(dtype)
        channel_locations_emb = self.channel_location_embedder(channel_locations)

        # (B, C * t, D) -> (B * t, C, D)
        x_tokenized = (
            x_masked.unflatten(1, (num_channels, -1)).transpose(1, 2).flatten(0, 1)
        )
        channel_locations_emb = (
            channel_locations_emb.repeat_interleave(  # was repeat(), wrong dim ordering
                num_patches_per_channel, dim=0
            )
        )
        x_tokenized = x_tokenized + channel_locations_emb

        return x_tokenized, channel_locations_emb

    @deprecated_forward_kwargs(X="x", channel_locations="pos")
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None,
        channel_names: Optional[torch.Tensor] = None,
        ch_mask: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> Union[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """Forward pass.

        ``ch_mask`` is an optional ``(batch, n_chans)`` mask of real channels,
        see :func:`~braindecode.functional.check_ch_mask`: padded channels take
        no part in the patch-embedding norms, the location range and the
        channel cross-attention, so each recording gets its output alone.
        Reconstruction (``n_outputs=0``) refuses it.

        With ``return_features=True``, returns ``{"features": Tensor,
        "cls_token": None}``: the normed encoder output before the head,
        ``(batch, n_patches, num_queries * embed_dim)``.
        """
        x_signal = x
        B, C, _ = x_signal.shape
        ch_mask = check_ch_mask(ch_mask, x)
        if ch_mask is not None and self.num_classes == 0:
            raise ValueError(
                "ch_mask needs n_outputs > 0: the reconstruction decoder attends "
                "across all channels."
            )
        key_padding_mask: Optional[torch.Tensor] = None
        if ch_mask is not None:
            # Padding may hold NaN, which the patch embedding would spread.
            x_signal = x_signal.masked_fill(~ch_mask[:, :, None], 0.0)

        if pos is None:
            pos = self.get_default_channel_locations(
                batch_size=B,
                num_channels=C,
                device=x_signal.device,
                dtype=x_signal.dtype,
            )

        x, channel_locations_emb = self.prepare_tokens(
            x_signal, pos, mask=mask, ch_mask=ch_mask
        )
        if ch_mask is not None:
            # Cross-attention rows are (batch, patch), batch outermost.
            key_padding_mask = ~ch_mask.repeat_interleave(x.shape[0] // B, dim=0)
        x, _ = self.cross_attn(x, key_padding_mask)
        x = x.unflatten(0, (B, -1)).flatten(2)  # (B * t, Q, D) -> (B, t, Q * D)
        for blk in self.blocks:
            x = blk(x)
        x_latent = self.norm(x)

        if return_features:
            features: Dict[str, Optional[torch.Tensor]] = {
                "features": x_latent,
                "cls_token": None,
            }
            return features
        if self.num_classes > 0:
            return self.final_layer(x_latent)
        return self._reconstruct(x_latent, channel_locations_emb, channel_names)

    @torch.jit.unused
    def _reconstruct(
        self,
        x_latent: torch.Tensor,
        channel_locations_emb: torch.Tensor,
        channel_names: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # Reconstruction head (num_classes == 0): eager only, so the classifier scripts.
        if channel_names is None:
            raise ValueError("channel_names must be provided for reconstruction tasks.")
        # (C,) ids are shared by the batch; query rows are (B t), batch outermost.
        channel_emb = self.channel_emb(channel_names).expand(x_latent.shape[0], -1, -1)
        channel_emb = channel_emb.repeat_interleave(x_latent.shape[1], dim=0)
        decoder_queries = channel_locations_emb + channel_emb
        return self.decoder_head(x_latent, decoder_queries)

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        if "_channel_location_cache" in self.__dict__:
            # Full models saved before the coordinates became a module buffer.
            del self.__dict__["_channel_location_cache"]
            self._register_channel_locations()

    def _register_channel_locations(self):
        self.register_buffer(
            "_default_channel_locations", torch.empty(0, 3), persistent=False
        )
        self._reset_channel_locations()
        # The function, not the bound method: a model that holds a reference to
        # itself is freed only by the cyclic garbage collector.
        self.register_load_state_dict_post_hook(type(self)._reset_channel_locations)

    def _reset_channel_locations(self, _incompatible_keys=None):
        """Rebuild the nonpersistent coordinates after initialization or checkpoint load."""
        # MNE metadata holds real coordinates, including while constructing on meta.
        with torch.device("cpu"):
            positions = chs_info_positions(self._chs_info, "LUNA")
        anchor = next(self.parameters())
        self._has_measured_positions = positions is not None
        if positions is None:
            self._default_channel_locations = anchor.new_empty(0, 3)
            positions = self.build_channel_location_template(self._n_chans_for_jit or 0)
        self._default_channel_locations = positions.to(anchor)

    def get_default_channel_locations(
        self,
        batch_size: int,
        num_channels: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        template = self.build_channel_location_template(num_channels)
        template = template.to(device=device, dtype=dtype)
        return template.unsqueeze(0).repeat(batch_size, 1, 1)

    def build_channel_location_template(self, num_channels: int) -> torch.Tensor:
        """Build channel location template for the model.

        Attempts to extract channel locations from chs_info. Falls back to a default
        linear spacing along the x-axis if real locations are unavailable.

        Parameters
        ----------
        num_channels : int
            Number of channels to generate locations for.

        Returns
        -------
        torch.Tensor
            Tensor of shape (num_channels, 3) with channel locations in 3D space.
        """
        template = self._default_channel_locations
        if num_channels == template.shape[0]:
            return template
        if self._has_measured_positions and num_channels < template.shape[0]:
            return template[:num_channels]

        positions = torch.linspace(
            -1.0, 1.0, steps=num_channels, dtype=torch.float32, device=template.device
        )
        zeros = torch.zeros_like(positions)
        return torch.stack([positions, zeros, zeros], dim=-1)

    def _get_default_channel_locations(
        self,
        batch_size: int,
        num_channels: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return self.get_default_channel_locations(
            batch_size=batch_size,
            num_channels=num_channels,
            device=device,
            dtype=dtype,
        )

    def _build_channel_location_template(self, num_channels: int) -> torch.Tensor:
        return self.build_channel_location_template(num_channels)


def trunc_normal_(tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0) -> None:
    nn.init.trunc_normal_(tensor, mean=mean, std=std, a=-std, b=std)


def nerf_positional_encoding(coords: torch.Tensor, embed_size: int) -> torch.Tensor:
    """
    coords: (N, C, 3)
    Returns: (N, C, embed_size)
    """
    N, C, dim = coords.shape
    device = coords.device
    freqs = embed_size // (2 * dim)
    leftover = embed_size - freqs * 2 * dim
    work = torch.promote_types(coords.dtype, torch.float32)
    freq_bands = 2.0 ** torch.arange(freqs, device=device, dtype=work)
    scaled_coords = coords.unsqueeze(-1) * freq_bands.view(
        1, 1, 1, -1
    )  # (N, C, dim, freqs)
    sin_enc = torch.sin(scaled_coords)  # (N, C, dim, freqs)
    cos_enc = torch.cos(scaled_coords)  # (N, C, dim, freqs)
    encoded = (
        torch.stack([sin_enc, cos_enc], dim=-1)
        .permute(0, 1, 3, 2, 4)
        .reshape(N, C, freqs * dim * 2)
    )
    if leftover > 0:
        pad = torch.zeros(N, C, leftover, device=device, dtype=coords.dtype)
        encoded = torch.cat([encoded, pad], dim=-1)
    # Sin/cos run in float32 at least (float32 frequency bands); return coords' dtype.
    return encoded.to(coords.dtype)


class _ChannelEmbeddings(nn.Module):
    r"""
    This class creates embeddings for each EEG channel based on a predefined
    mapping of channel names to indices.

    The number of unique channels is determined by the union of channels
    from SEED Pretraining, TUEG, and Siena datasets.

    Parameters
    ----------
    embed_dim : int
        Dimension of the channel embeddings.
    number_channels : int
        Number of unique EEG channels. Default is 90.

    """

    def __init__(self, embed_dim: int, number_channels=90) -> None:
        super().__init__()
        self.embeddings = nn.Embedding(number_channels, embed_dim)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return self.embeddings(indices)


class _FrequencyFeatureEmbedder(nn.Module):
    r"""
    This class takes data that is of the form (B, C, T) and patches it
    along the time dimension (T) into patches of size P (patch_size).
    The output is of the form (B, C * S, embed_dim) where S = ceil(T / P).

    ``forward`` takes an optional ``n_valid_times``: the number of measured
    samples before any zero padding. When the last patch holds a single
    measured sample, its spectrum is set to be exactly real.
    """

    def __init__(self, patch_size: int, embed_dim: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        in_features = 2 * (patch_size // 2 + 1)
        self.frequency_to_embed = TimmMlp(
            in_features=in_features,
            hidden_features=int(4 * in_features),
            out_features=embed_dim,
        )

    def forward(
        self, x: torch.Tensor, n_valid_times: Optional[int] = None
    ) -> torch.Tensor:
        B, C, T = x.size()
        if n_valid_times is None:
            n_valid_times = T
        S = T // self.patch_size
        # There is a chance that the input tensor is not divisible by the patch size
        # In this case we need to pad the tensor with zeros
        if T % self.patch_size != 0:
            # Pad last dimension with zeros to make it divisible by patch size
            pad_size = self.patch_size - (T % self.patch_size)
            x = F.pad(x, (0, pad_size))
            T = x.size(-1)
            S = T // self.patch_size
        x = x.view(B, C, S, self.patch_size)

        x_in = spectral_input(x)
        exporting = (
            False if torch.jit.is_scripting() else torch.onnx.is_in_onnx_export()
        )
        if exporting:
            # Remove DC and Nyquist patterns before DFT to avoid arbitrary phases
            # from roundoff in otherwise silent bins of constant or alternating data.
            if self.patch_size % 2 == 0:
                even = torch.arange(self.patch_size, device=x.device) % 2 == 0
                offset = torch.where(even, x_in[..., -2:-1], x_in[..., -1:])
            else:
                offset = x_in[..., -1:]
            freq_representation = fft.rfft(x_in - offset, dim=-1)
            real = freq_representation.real.clone()
            real[..., 0] = x_in.sum(dim=-1)
            if self.patch_size % 2 == 0:
                real[..., -1] = x_in[..., ::2].sum(dim=-1) - x_in[..., 1::2].sum(dim=-1)
            freq_representation = torch.complex(real, freq_representation.imag)
        else:
            freq_representation = fft.rfft(
                x_in, dim=-1
            )  # (B, C, S, patch_size // 2 + 1)
        # DC and Nyquist bins are real: drop GPU rounding noise that flips
        # their phase between pi and -pi.
        imag = freq_representation.imag.clone()
        imag[..., 0] = 0.0
        if self.patch_size % 2 == 0:
            imag[..., -1] = 0.0
        # An impulse at the first sample has the same real value at every frequency.
        if T - n_valid_times == self.patch_size - 1:
            imag[..., -1, :] = 0.0
        # FFT backends disagree on the sign of exact imaginary zeros, which
        # flips the phase of a negative real bin between pi and -pi. Adding
        # +0 maps -0 to +0 and keeps the gradient.
        imag = imag + 0.0
        freq_representation = torch.complex(freq_representation.real, imag)
        magnitude = torch.abs(freq_representation)
        if freq_representation.device.type == "mps":
            # PyTorch 2.6 lacks complex angle on MPS. At zero, retain the
            # signed phase and its zero gradient without differentiating atan2(0, 0).
            real = freq_representation.real
            silent = magnitude == 0
            signed_one = torch.copysign(torch.ones_like(real), real)
            phase = torch.atan2(
                torch.where(silent, imag.detach(), imag),
                torch.where(silent, signed_one, real),
            )
        else:
            phase = torch.angle(freq_representation)
        if exporting:
            # ONNX atan2 can choose -pi on the negative real axis.
            phase = torch.where(imag == 0, freq_representation.real.angle(), phase)

        # Concatenate magnitude and phase along the frequency axis (last dimension)
        freq_features = torch.cat((magnitude, phase), dim=-1).to(x)
        # Map frequency features to embedding dimension
        embedded = self.frequency_to_embed(
            freq_features
        )  # (B, C, num_patches, embed_dim)
        embedded = embedded.flatten(1, 2)  # (B, C * num_patches, embed_dim)
        return embedded


class _RotarySelfAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.rotary_emb = _RotaryEmbedding(head_dim)

        self.scale = qk_scale or head_dim**-0.5

        self.qkv_proj = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _rotary_tables(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build RoPE tables for one forward; no cache, the frequencies may train."""
        seq_len = tensor.shape[-2]
        positions = torch.arange(seq_len, device=tensor.device, dtype=tensor.dtype)
        freqs = self.rotary_emb(positions)

        # Keep the full-head reshape (including its empty-input boundary).
        tensor.reshape(list(tensor.shape[:-1]) + [-1, 2])
        return freqs.cos(), freqs.sin()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv_proj(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )  # (K, B, H, N, D)
        # unbind, not qkv[0..2]: the backward of three selects writes three
        # zero-filled copies of the whole qkv tensor and sums them.
        q, k, v = qkv.unbind(0)
        cos, sin = self._rotary_tables(q)  # k has the shape of q
        q = apply_rotary(q, cos, sin).to(q.dtype)
        k = apply_rotary(k, cos, sin).to(k.dtype)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop.p if self.training else 0.0,
            scale=self.scale,
        )  # (B, H, N, D)
        attn = attn.transpose(1, 2).flatten(2)  # (B, N, H * D)
        return self.proj_drop(self.proj(attn))


class _RotaryEmbedding(nn.Module):
    """Minimal language RoPE frequency generator used by LUNA."""

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.freqs = nn.Parameter(rotary_frequencies(dim, theta), requires_grad=False)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return rotary_angles(positions.to(self.freqs.dtype), self.freqs)


class _FeedForwardBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.activation = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.dropout2(x)
        return x


class _PatchReconstructionHeadWithQueries(nn.Module):
    def __init__(
        self,
        input_dim: int = 8,
        embed_dim: int = 768,
        num_heads: int = 8,
        num_queries: int = 4,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.reconstruction_shape = self.input_dim
        self.num_queries = num_queries
        # Projection from embed space to pixel space, according to type of input
        self.decoder_pred = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                embed_dim,
                num_heads,
                dropout=0.0,
                batch_first=True,
                activation="gelu",
                dim_feedforward=int(embed_dim * 4),
                norm_first=True,
            ),
            num_layers=1,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.decoder_linear = TimmMlp(
            embed_dim, int(embed_dim * 4), input_dim, act_layer=nn.GELU, drop=0.0
        )  # nn.Linear(embed_dim, input_dim, bias=True)

    def forward(self, enc: torch.Tensor, decoder_queries: torch.Tensor) -> torch.Tensor:
        """
        enc: [B, num_patches, embed_dim], embed_dim = Q*D
        decoder_queries: [B*num_patches, num_channels, embed_dim]
        """

        B, num_patches, embed_dim = enc.shape
        enc = enc.unflatten(-1, (self.num_queries, -1)).flatten(0, 1)  # (B * t, Q, D)
        out = self.decoder_pred(decoder_queries, enc)  # (B*t, C, D)
        out = self.norm(out)
        out = self.decoder_linear(out)  # (B*t, C, patch_size)
        # (B * t, C, P) -> (B, C, t * P)
        out = out.unflatten(0, (B, -1)).permute(0, 2, 1, 3).flatten(2)
        return out


class _ClassificationHeadWithQueries(nn.Module):
    def __init__(
        self,
        input_dim: int = 8,
        embed_dim: int = 768,
        num_queries: int = 8,
        num_heads: int = 8,
        num_classes: int = 2,
        drop_decoder: float = 0.15,
        drop_ffn: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = int(embed_dim * num_queries)
        self.reconstruction_shape = self.input_dim
        self.decoder_attn = nn.MultiheadAttention(
            self.embed_dim, num_heads, batch_first=True, dropout=drop_decoder
        )
        self.decoder_ffn = TimmMlp(
            in_features=self.embed_dim,
            hidden_features=int(self.embed_dim * 4),
            out_features=num_classes,
            act_layer=nn.GELU,
            drop=drop_ffn,
        )

        self.learned_agg = nn.Parameter(
            torch.empty(1, 1, self.embed_dim), requires_grad=True
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Draw the aggregation query from ``N(0, 1)``."""
        nn.init.normal_(self.learned_agg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Output shape:
            [B, num_classes]
        Args:
            x: [B, num_patches, embed_dim * num_queries]
        """
        B, num_patches, embed_dim = x.shape
        decoder_queries = self.learned_agg.repeat(x.shape[0], 1, 1)

        x = self.decoder_attn(
            query=decoder_queries, key=x, value=x, need_weights=False
        )[0]
        x = x[:, 0, :]
        x = self.decoder_ffn(x)
        return x


class _CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        num_queries: int,
        input_embed_dim: int,
        output_embed_dim: int,
        num_heads: int,
        dropout_p: float = 0.1,
        ff_dim: int = 2048,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.dropout_p = dropout_p
        self.query_embed = nn.Parameter(
            torch.randn(1, num_queries, input_embed_dim), requires_grad=True
        )  # Learnable queries
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=input_embed_dim,
            num_heads=num_heads,
            dropout=dropout_p,
            batch_first=True,
        )
        self.temperature = nn.Parameter(torch.tensor(1.0), requires_grad=False)

        self.ffn = TimmMlp(
            input_embed_dim,
            ff_dim,
            output_embed_dim,
            act_layer=nn.GELU,
            drop=dropout_p,
            norm_layer=norm_layer,
        )
        self.keys_norm = nn.LayerNorm(input_embed_dim)
        self.values_norm = nn.LayerNorm(input_embed_dim)
        self.queries_norm = nn.LayerNorm(input_embed_dim)
        self.query_self_attn = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                input_embed_dim,
                nhead=num_heads,
                activation="gelu",
                dim_feedforward=ff_dim,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=3,
        )

    def initialize_weights(self) -> None:
        torch.nn.init.orthogonal_(self.query_embed, gain=1.0)
        self.apply(_init_weights)

    def forward(
        self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x is the input with shape (batch_size*num_patches, num_channels, embed_dim)
        batch_size, _, _ = x.size()
        queries = self.query_embed.repeat(batch_size, 1, 1)
        queries = self.queries_norm(queries)
        keys = self.keys_norm(x)
        values = self.values_norm(x)

        attention_out, attention_scores = self.cross_attention(
            query=queries,
            key=keys,
            value=values,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )  # Shape: (batch_size*num_patches, num_queries, embed_dim)
        attention_out = self.ffn(attention_out) + attention_out

        attention_out = self.query_self_attn(attention_out)
        return (
            attention_out,
            attention_scores,
        )  # Shape: (batch_size*num_patches, num_queries, embed_dim)


class _PatchEmbedNetwork(nn.Module):
    """Embed each patch of every channel with three convolution stages.

    ``tokenizer`` cuts ``(batch, n_chans, n_times)`` into patches
    ``(batch, n_chans, n_patches, patch_size)``, stacked as
    ``(batch, 1, n_chans * n_patches, patch_size)``. ``proj_in`` applies three times
    a 2D convolution, a GroupNorm with ``groups`` groups and a GELU. The first
    convolution strides each patch down to 4 steps, giving
    ``(batch, embed_dim // 4, n_chans * n_patches, 4)``, which ``forward`` flattens
    to ``(batch, n_chans * n_patches, embed_dim)``.
    """

    def __init__(
        self, embed_dim: int = 64, patch_size: int = 40, on_non_divisible: str = "pad"
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.tokenizer = PatchTokenizer(
            patch_size=patch_size, n_times=patch_size, on_non_divisible=on_non_divisible
        )
        self.in_channels = 1
        self.out_channels = int(embed_dim // 4)
        self.groups = 4
        self.kernel_size = int(patch_size // 2)
        self.proj_in = nn.Sequential(
            nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                kernel_size=(1, self.kernel_size - 1),
                stride=(1, self.kernel_size // 2),
                padding=(0, self.kernel_size // 2 - 1),
            ),
            nn.GroupNorm(self.groups, self.out_channels),
            nn.GELU(),
            nn.Conv2d(
                in_channels=self.out_channels,
                out_channels=self.out_channels,
                kernel_size=(1, 3),
                stride=(1, 1),
                padding=(0, 1),
            ),
            nn.GroupNorm(self.groups, self.out_channels),
            nn.GELU(),
            nn.Conv2d(
                in_channels=self.out_channels,
                out_channels=self.out_channels,
                kernel_size=(1, 3),
                stride=(1, 1),
                padding=(0, 1),
            ),
            nn.GroupNorm(self.groups, self.out_channels),
            nn.GELU(),
        )

    def forward(
        self, x: torch.Tensor, ch_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        x: (B, C, T)
        ch_mask: optional (B, C) boolean mask of real channels; padded ones
        then take no part in the GroupNorm statistics.
        output: (B, C*S, D) where D = embed_dim and S = ceil(T / patch_size)
        for ``on_non_divisible="pad"``, T // patch_size otherwise
        """
        x = self.tokenizer(x)  # (B, C, S, P)
        n_patches = x.shape[2]
        x = x.flatten(1, 2).unsqueeze(1)  # (B, 1, C * S, P)
        if ch_mask is None:
            x = self.proj_in(x)
        else:
            # Rows are (C S), channel outermost.
            row_mask = ch_mask.repeat_interleave(n_patches, dim=1)
            for layer in self.proj_in:
                # Not isinstance: TorchScript misses renamed (mangled) module types.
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
        x = x.permute(0, 2, 3, 1).flatten(2)  # (B, CS, D * E)
        return x
