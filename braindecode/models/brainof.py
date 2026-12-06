# Authors: Hanning Guo and the Brain-OF contributors
#          Bruno Aristimunha <b.aristimunha@gmail.com> (braindecode adaptation)
#
# License: Apache-2.0
#
# Adapted from https://github.com/HanningGuo/BrainOF (Apache-2.0), ``models/`` and
# ``datasets/transform.py`` at commit 4b6f4e1.
from __future__ import annotations

import math
import warnings
from functools import partial
from typing import Dict, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from braindecode.functional import (
    apply_rotary,
    check_ch_mask,
    init_weights_,
    rescale_parameter,
    rotary_angles,
    rotary_frequencies,
    scaled_dot_product_attention,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import DropPath, GatedLinearUnit, PreNormBlock


class BrainOF(EEGModuleMixin, nn.Module, license="apache-2.0"):
    r"""BrainOF from Guo et al (2026) [brainof]_.

    :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model`

    .. versionadded:: 2.2

    Brain-OF is an encoder pretrained jointly on fMRI, EEG and MEG, 37 public
    datasets in all, by reconstructing masked signals in time and in frequency
    [brainof]_. This class is the encoder of the authors' code
    (``HanningGuo/BrainOF`` at commit ``4b6f4e1``: ``DintTransformer`` and the
    ``DataTransform`` that feeds it) with a linear head. The pretraining decoder,
    the paired fMRI-EEG/MEG model and the LoRA layers are not part of it. Where
    the figure of the paper and the code differ, the class follows the code:
    pre-norm blocks with layer scale, and an RMS norm of each attention head.

    .. rubric:: Architecture Overview

    A window of any number of channels (or fMRI regions) and samples is cut
    into patches, one token per channel and patch. A fixed set of learned
    latents reads the tokens by cross-attention (ARNESS), so that every window
    becomes the same number of latents, and a Transformer of DINT attention
    and sparse mixture-of-experts blocks encodes them. With :math:`B` the
    batch size, :math:`C` channels, :math:`Q` = ``patch_size``, :math:`P` =
    ``ceil(n_times / Q)`` patches, :math:`N = C P` tokens, :math:`L` =
    ``n_latents`` and :math:`D` = ``embed_dim``::

        x (B, C, n_times)
        1. z-score of each channel over the window  -> (B, C, n_times)
        2. zero-padding to whole patches, centred   -> (B, C, P*Q)
        3. patches, channel after channel           -> (B, N, Q)
        4. patch_embed                              -> (B, N, D)
        5. arness: the latents read the tokens      -> (B, L, D)
        6. encoder, norm                            -> (B, L, D)   features
        7. mean over the latents, final_layer       -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``BrainOF.patch_embed`` **Temporal patch embedding**

      *Operations.* ``patch_embed_depth`` convolutions along the :math:`Q`
      samples of a patch, each followed by an :class:`~torch.nn.RMSNorm` over
      these samples, the activation and dropout, with :math:`D / Q` filters.
      The token of a patch holds the :math:`D / Q` filter outputs of each of
      its samples (``TemporalConv`` in the reference).

      *Role.* The same filters for every channel and patch: nothing in a token
      depends on the montage.

    - ``BrainOF.latents`` and ``BrainOF.arness`` **Any-Resolution Neural Signal
      Sampler**

      *Operations.* ``sampler_depth`` pre-norm blocks. In each, the :math:`L`
      latents are the queries of a DINT cross-attention whose keys and values
      are the tokens followed by the latents, then go through a sparse mixture
      of experts. Token :math:`i` has rotary position :math:`i` and latent
      :math:`j` position ``latent_position_offset`` :math:`+ j`. The tokens
      are not updated.

      *Role.* A window of any size becomes :math:`L` latents, so the cost of
      the encoder does not depend on the montage or on the window length.

    - ``BrainOF.encoder`` **DINT Transformer**

      *Operations.* ``depth`` pre-norm blocks over the latents: DINT
      self-attention [dint]_, then a sparse mixture of experts, each scaled
      per feature (layer scale) and added to its input. A head of the
      attention holds two softmax maps :math:`A_1` and :math:`A_2`, over half
      of its features each, and combines their outputs as

      .. math::

          \lambda\,\overline{A_1 V} + A_1 V - \lambda\,A_2 V, \qquad
          \lambda = e^{\lambda_{q1}\cdot\lambda_{k1}}
                    - e^{\lambda_{q2}\cdot\lambda_{k2}} + \lambda_{init},

      where the bar is the mean over the queries and :math:`\lambda_{init} =
      0.8 - 0.6\,e^{-0.3\,l}` in layer :math:`l`, counted from 0 in each stack. In the mixture, a linear
      gate scores the ``n_experts`` experts for each latent; the
      ``n_active_experts`` best ones (sigmoid score plus a balancing bias) are
      summed with the softmax of their log-sigmoid scores, and a shared expert
      that every latent goes through is added. The experts are bias-free
      SwiGLU layers, :math:`W_2(\mathrm{SiLU}(g) \odot h)` with
      :math:`[h, g] = W_1 x`.

      *Role.* The difference of the two maps suppresses irrelevant context
      and the mean brings in the context of all the latents. The shared
      expert is for what the modalities have in common, the routed ones for
      what is specific to each.

    - ``BrainOF.final_layer`` **Head**

      One :class:`~torch.nn.Linear` on the mean of the normalized latents
      (``head`` in the reference). It is not pretrained.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Patches of :math:`Q` samples, filtered along time by
      ``patch_embed``; the order of the patches of a channel is in the rotary
      position of their tokens.
    - **Spatial.** No channel name or position is read. A channel is known
      only by where its tokens sit in the sequence, channel after channel, so
      the channels must keep the order used when the head was trained.
    - **Spectral.** No frequency decomposition in the encoder; the pretraining
      targets include the spectrum, which this class does not compute.

    .. rubric:: Additional Mechanisms

    - **Standardization.** The model z-scores each channel over the window
      itself, :math:`(x - \mu) / (\sigma + \epsilon)` with
      :math:`\epsilon` = ``standardize_eps``, as the ``DataTransform`` of
      the reference. The floor :math:`\epsilon` is absolute: it
      is negligible for EEG in µV and MEG in fT, the authors' units, shrinks
      EEG in volts a little (:math:`\sigma \approx 10^{-5}`) and flattens
      MEG in teslas (:math:`\sigma \approx 10^{-13}`). Scale such
      recordings first, or lower ``standardize_eps``. The reference
      standardizes the stored window and then cuts it to its configured
      length (2001 to 2000 samples for TUAB); this class standardizes the
      window it is given.
    - **Window length.** ``n_times`` need not be a multiple of ``patch_size``:
      the standardized window is zero-padded on both sides, the odd sample on
      the left, as in the reference.
    - **Number of tokens.** The latents take the positions from
      ``latent_position_offset`` on, and the released weights never saw more
      tokens than that: keep :math:`C P` at 2048 or below with them. A
      model built for more warns; the reference refuses such a window.
    - **Padded batches.** ``ch_mask`` hides the tokens of padded channels as
      attention keys, so a recording padded in a batch
      (:func:`~braindecode.datasets.pad_channels_collate`) gives the output
      it gives alone. The reference pads the token sequence up to a fixed
      length and masks the padding, which gives the same features.
    - **Mixture of experts.** The reference runs each expert on the latents
      routed to it; this class runs every expert on every latent and gives the
      unselected ones a zero weight, which gives the same output up to float32
      rounding and a graph that does not depend on the data. An expert that
      no latent of a batch selects therefore gets a zero gradient, where the
      reference gives it none: weight decay still reaches it. The balancing
      bias (``probs_correction_bias``) keeps its released value: the update
      that the reference's training loops apply to it at every step, in
      pretraining and in fine-tuning, is not part of the class.

    .. rubric:: Pretrained Weights

    The encoder of Brain-OF Base (``han-ning/Brain-OF-Base``, CC BY-NC 4.0),
    converted to these parameter names, is on the Hugging Face Hub at
    ``braindecode/brainof-base-pretrained``; the head is not pretrained. With
    these weights the features are those of the authors' model up to float32
    rounding (relative difference below 1e-5).

    .. code-block:: python

        from braindecode.models import BrainOF

        model = BrainOF.from_pretrained(
            "braindecode/brainof-base-pretrained", n_chans=19, n_times=2000, n_outputs=2
        )

    The authors' preparation scripts band-pass EEG (TUAB, SEED-V) and MEG
    (Cam-CAN) at 1-80 Hz and resample them to 200 Hz (resting-state Cam-CAN:
    190 Hz). Their TUAB windows, 10 s of 19 channels in µV, are also
    notch-filtered at 60 Hz and re-referenced to the average; MEG is in fT
    (magnetometers) and fT/cm (gradiometers); fMRI (HCP) is the mean signal
    of the 246 regions of the Brainnetome atlas. The order of their channels
    is in these scripts (``dataset_maker/``). Their fine-tuning configurations
    (``configs/BrainOF_Base_*.yaml``) set ``head_init_scale=0.1`` and
    ``drop_path_prob=0.1`` for most datasets.

    Parameters
    ----------
    patch_size : int, default=64
        Samples per patch.
    embed_dim : int, default=256
        Width of the tokens and latents, a multiple of ``patch_size`` and of
        ``4 * num_heads``. The larger models of the reference use 512
        (``brainof_large_331M_A150M``, with ``depth=24``, ``num_heads=8``,
        ``n_experts=16`` and ``n_active_experts=4``) and more.
    depth : int, default=12
        Blocks of the encoder (``num_layers`` in the reference).
    sampler_depth : int, default=4
        Blocks of ARNESS (``num_layers_pr`` in the reference).
    n_latents : int, default=128
        Number of latents (``num_latents`` in the reference).
    num_heads : int, default=4
        DINT heads per attention, each made of two attention maps.
    n_experts : int, default=8
        Routed experts per block (``num_experts`` in the reference).
    n_active_experts : int, default=2
        Experts each latent is routed to, at least 2
        (``num_activated_experts`` in the reference).
    mlp_ratio : float, default=4.0
        Width of a dense feed-forward layer over ``embed_dim``. The shared
        expert and the active experts together are each sized from it.
    ffn_multiple_of : int, default=32
        The hidden width of an expert, two thirds of its nominal width, is
        rounded up to a multiple of it (``multiple_of`` in the reference).
    patch_embed_depth : int, default=3
        Convolutions of ``patch_embed``.
    patch_embed_kernel_size : int, default=3
        Their kernel size along time, odd.
    latent_position_offset : int, default=2048
        Rotary position of the first latent, and the largest number of tokens
        seen in pretraining (``latent_pos_offset`` in the reference).
    sampler_rotary_base : float, default=10000.0
        Base period of the rotary positions in ARNESS (``theta``).
    encoder_rotary_base : float, default=1000.0
        Base period of the rotary positions in the encoder (``theta``).
    drop_prob : float, default=0.0
        Dropout of the patch embedding, the experts and the attention outputs
        (``ffn_dropout_rate`` in the reference). The attention weights have
        no dropout (``attn_dropout_rate``, 0 in every configuration of the
        reference).
    drop_path_prob : float, default=0.0
        Drop path of the last block of each stack, from 0 in the first one
        (``drop_path_rate`` with ``drop_path_type="progressive"``).
    activation : type[nn.Module], default=nn.GELU
        Activation of the patch embedding.
    norm_eps : float, default=1e-6
        Epsilon of the :class:`~torch.nn.RMSNorm` layers of the blocks.
    standardize_eps : float, default=1e-8
        Added to the standard deviation of a channel in the z-score.
    layer_scale_init_value : float, default=1e-4
        Initial value of the layer scales.
    init_std : float, default=0.02
        Standard deviation of the truncated-normal initial weights.
    lambda_init_std : float, default=0.1
        Standard deviation of the initial :math:`\lambda_q` and
        :math:`\lambda_k`.
    head_init_scale : float, default=0.001
        Factor applied to the ``final_layer`` that the constructor builds
        (``classifier_head_init_scale`` in the reference). A head attached by
        ``reset_head`` has PyTorch's default initialization.
    channel_strategy : str, default="native"
        ``"native"`` reads the input as it is. Another strategy maps each
        input montage onto ``chs_info`` first, see :ref:`channel-strategies`.
    channel_strategy_kwargs : dict | None, default=None
        Arguments of the channel strategy.

    References
    ----------
    .. [brainof] Guo, H., Bi, H., Abdellatif, F., Galbenus, A., Shah, J. N.,
       Morrison, A., Dammers, J. (2026). Brain-OF: An Omnifunctional Foundation
       Model for fMRI, EEG and MEG. NeurIPS 2026. https://arxiv.org/abs/2602.23410
    .. [dint] Cang, Y., Liu, Y., Zhang, X., Zhao, E., Shi, L. (2025). DINT
       Transformer. https://arxiv.org/abs/2501.17486
    """

    _time_axis = "free"
    _channel_axis = "free"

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
        patch_size: int = 64,
        embed_dim: int = 256,
        depth: int = 12,
        sampler_depth: int = 4,
        n_latents: int = 128,
        num_heads: int = 4,
        n_experts: int = 8,
        n_active_experts: int = 2,
        mlp_ratio: float = 4.0,
        ffn_multiple_of: int = 32,
        patch_embed_depth: int = 3,
        patch_embed_kernel_size: int = 3,
        latent_position_offset: int = 2048,
        sampler_rotary_base: float = 10000.0,
        encoder_rotary_base: float = 1000.0,
        drop_prob: float = 0.0,
        drop_path_prob: float = 0.0,
        activation: type[nn.Module] = nn.GELU,
        norm_eps: float = 1e-6,
        standardize_eps: float = 1e-8,
        layer_scale_init_value: float = 1e-4,
        init_std: float = 0.02,
        lambda_init_std: float = 0.1,
        head_init_scale: float = 0.001,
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

        # Checkers
        for name, value in (
            ("patch_size", patch_size),
            ("depth", depth),
            ("sampler_depth", sampler_depth),
            ("n_latents", n_latents),
            ("num_heads", num_heads),
            ("n_experts", n_experts),
            ("ffn_multiple_of", ffn_multiple_of),
            ("patch_embed_depth", patch_embed_depth),
        ):
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}.")
        for name, value in (
            ("mlp_ratio", mlp_ratio),
            ("sampler_rotary_base", sampler_rotary_base),
            ("encoder_rotary_base", encoder_rotary_base),
            ("init_std", init_std),
            ("norm_eps", norm_eps),
            ("standardize_eps", standardize_eps),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        for name, value in (
            ("lambda_init_std", lambda_init_std),
            ("latent_position_offset", latent_position_offset),
        ):
            if value < 0:
                raise ValueError(f"{name} must not be negative, got {value}.")
        if not 0 <= drop_path_prob < 1:
            raise ValueError(f"drop_path_prob must be in [0, 1), got {drop_path_prob}.")
        # A token is the patch_size samples of each of embed_dim // patch_size filters
        if embed_dim < patch_size or embed_dim % patch_size != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be a positive multiple of patch_size "
                f"({patch_size}): a token holds the patch of each temporal filter."
            )
        # A head holds two attention maps, each rotated by pairs of features
        if embed_dim % (4 * num_heads) != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be a multiple of 4 * num_heads "
                f"({4 * num_heads}): a head holds two attention maps of even width."
            )
        # The weights of the active experts are normalized among them
        if not 2 <= n_active_experts <= n_experts:
            raise ValueError(
                f"n_active_experts must be between 2 and n_experts ({n_experts}), "
                f"got {n_active_experts}."
            )
        # An even kernel with padding k // 2 lengthens the patch by one sample
        if patch_embed_kernel_size < 1 or patch_embed_kernel_size % 2 == 0:
            raise ValueError(
                "patch_embed_kernel_size must be a positive odd number, got "
                f"{patch_embed_kernel_size}: the convolutions keep the patch length."
            )

        # The tokens take the positions below latent_position_offset and the
        # latents those from it on, as in pretraining; the reference refuses
        # a window with more tokens than its budget
        n_tokens = self.n_chans * -(-self.n_times // patch_size)
        if n_tokens > latent_position_offset:
            warnings.warn(
                f"BrainOF: {self.n_chans} channels x {-(-self.n_times // patch_size)} "
                f"patches = {n_tokens} tokens, more than latent_position_offset "
                f"({latent_position_offset}): the positions of the last tokens "
                "overlap those of the latents, which pretraining never saw.",
                UserWarning,
                stacklevel=2,
            )

        # Parameters
        # Q in the docstring: samples of one patch
        self.patch_size = patch_size
        # Floor added to the standard deviation of a channel
        self.standardize_eps = standardize_eps
        # Initialization, read by _init_parameters
        self.init_std = init_std
        self.lambda_init_std = lambda_init_std
        self.layer_scale_init_value = layer_scale_init_value
        self.head_init_scale = head_init_scale

        # Width of the dense feed-forward layer the experts are sized from
        ffn_dim = int(mlp_ratio * embed_dim)
        # An expert keeps two thirds of its share, rounded down before the
        # rounding up to ffn_multiple_of: below 2 it would have no hidden unit
        if ffn_dim // n_active_experts < 2:
            raise ValueError(
                f"mlp_ratio ({mlp_ratio}) * embed_dim ({embed_dim}) must be at least "
                f"2 * n_active_experts ({2 * n_active_experts})."
            )
        # Arguments shared by the attention of the sampler and of the encoder
        attn_kwargs = dict(
            dim=embed_dim,
            num_heads=num_heads,
            norm_eps=norm_eps,
            drop_prob=drop_prob,
        )
        # and by their mixtures of experts
        moe_kwargs = dict(
            dim=embed_dim,
            n_experts=n_experts,
            n_active_experts=n_active_experts,
            # The active experts together are as wide as one dense layer
            expert_dim=ffn_dim // n_active_experts,
            shared_dim=ffn_dim,
            ffn_multiple_of=ffn_multiple_of,
            drop_prob=drop_prob,
        )

        # Drop path of each block: linear from 0 to drop_path_prob in each stack
        sampler_drop_paths = [
            drop_path_prob * i / max(sampler_depth - 1, 1) for i in range(sampler_depth)
        ]
        encoder_drop_paths = [
            drop_path_prob * i / max(depth - 1, 1) for i in range(depth)
        ]

        # Layers
        # Following the nomenclature of the reference implementation

        # Patch embedding: temporal convolutions along each patch, the same for
        # every token; padding k // 2 keeps the Q samples of the patch
        n_filters = embed_dim // patch_size
        layers: list[nn.Module] = []
        for i in range(patch_embed_depth):
            layers += [
                nn.Conv2d(
                    in_channels=1 if i == 0 else n_filters,
                    out_channels=n_filters,
                    kernel_size=(1, patch_embed_kernel_size),
                    padding=(0, patch_embed_kernel_size // 2),
                ),
                # Over the Q samples of the patch, torch's default epsilon
                nn.RMSNorm(patch_size),
                activation(),
                nn.Dropout(drop_prob),
            ]
        self.patch_embed = nn.Sequential(*layers)

        # ARNESS, the Any-Resolution Neural Signal Sampler: L learned latents
        # read the tokens of a window of any size by cross-attention
        self.latents = nn.Parameter(torch.empty(n_latents, embed_dim))
        self.arness = nn.ModuleList(
            _ARNESSBlock(
                dim=embed_dim,
                attn=_ARNESSAttention(
                    **attn_kwargs,
                    lambda_init=_lambda_init(i),
                    rotary_base=sampler_rotary_base,
                    latent_position_offset=latent_position_offset,
                ),
                mlp=_SparseMoE(**moe_kwargs),
                norm_eps=norm_eps,
                drop_path_prob=sampler_drop_paths[i],
            )
            for i in range(sampler_depth)
        )

        # Encoder: pre-norm blocks of DINT self-attention and a sparse mixture
        # of experts over the latents, each scaled per feature (layer scale)
        self.encoder = nn.ModuleList(
            PreNormBlock(
                dim=embed_dim,
                attn=_SelfDintAttention(
                    **attn_kwargs,
                    lambda_init=_lambda_init(i),
                    rotary_base=encoder_rotary_base,
                ),
                mlp=_SparseMoE(**moe_kwargs),
                norm_layer=partial(nn.RMSNorm, eps=norm_eps),
                drop_path=encoder_drop_paths[i],
                layer_scale=layer_scale_init_value,
            )
            for i in range(depth)
        )
        self.norm = nn.RMSNorm(embed_dim, eps=norm_eps)

        # Head: a linear layer on the mean of the latents, not pretrained
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)

        # Initialization of the reference
        self._init_parameters()
        self._min_n_times = 1

    def _init_parameters(self) -> None:
        """Truncated-normal Linear and Conv2d weights with zero biases, unit
        RMSNorm weights, normal latents and lambdas, constant layer scales, a
        zero balancing bias; the
        residual outputs of encoder block ``i`` are divided by
        ``sqrt(2 * (i + 1))`` and the head is scaled by ``head_init_scale``, as
        the reference does."""
        trunc_normal = partial(nn.init.trunc_normal_, std=self.init_std)
        self.apply(
            partial(
                init_weights_,
                weights={(nn.Linear, nn.Conv2d): trunc_normal},
                norms=(nn.RMSNorm,),
            )
        )
        nn.init.normal_(self.latents)
        for block in [*self.arness, *self.encoder]:
            nn.init.normal_(block.attn.lambda_qk, std=self.lambda_init_std)
            nn.init.constant_(block.gamma_1, self.layer_scale_init_value)
            nn.init.constant_(block.gamma_2, self.layer_scale_init_value)
            nn.init.zeros_(block.mlp.probs_correction_bias)
        with torch.no_grad():
            for i, block in enumerate(self.encoder):
                rescale_parameter(block.attn.proj.weight, i + 1)
                for expert in [*block.mlp.experts, block.mlp.shared_expert]:
                    rescale_parameter(expert[-2].weight, i + 1)  # output projection
        if isinstance(self.final_layer, nn.Linear):
            with torch.no_grad():
                self.final_layer.weight.mul_(self.head_init_scale)
                self.final_layer.bias.mul_(self.head_init_scale)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        ch_mask: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """Forward pass of the BrainOF model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape (batch_size, n_chans, n_times).
        return_features : bool, default=False
            If True, return the latents instead of the output of
            ``final_layer``.
        ch_mask : torch.Tensor | None, default=None
            Pass by keyword. ``(batch_size, n_chans)`` mask with ``True`` for
            real channels, see :func:`~braindecode.functional.check_ch_mask`.
            The tokens of padded channels are not attended.

        Returns
        -------
        torch.Tensor or dict
            Output tensor with shape (batch_size, n_outputs), or
            ``{"features": (batch_size, n_latents, embed_dim),
            "cls_token": None}`` with ``return_features=True``.
        """
        # Shapes use the symbols of the class docstring: C channels, P patches
        # of Q samples, N = C * P tokens, L latents of width D.
        ch_mask = check_ch_mask(ch_mask, x)
        batch_size, n_chans, n_times = x.shape
        if ch_mask is not None:
            # Padded channels, whatever they hold, become zeros: (batch, C, n_times)
            x = x.masked_fill(~ch_mask.unsqueeze(-1), 0.0)

        # Each channel standardized over the window, in float32 at least: half
        # precision cannot hold the floor of the standard deviation. Its first
        # sample is subtracted first, so that a flat channel is exactly zero
        # and not the rounding error of its mean: (batch, C, n_times)
        dtype = x.dtype
        x = x.to(torch.promote_types(dtype, torch.float32))
        x = x - x[..., :1]
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, correction=0)
        x = ((x - mean) / (std + self.standardize_eps)).to(dtype)
        # Zeros on both sides up to P whole patches, the odd one on the left:
        # (batch, C, P * Q)
        n_patches = (n_times + self.patch_size - 1) // self.patch_size
        n_pad = n_patches * self.patch_size - n_times
        n_left = (n_pad + 1) // 2
        x = F.pad(x, (n_left, n_pad - n_left))
        # Patches, channel after channel in one sequence. The channels are
        # concatenated: a reshape that merges C and P fixes the window length
        # of an exported graph, where this fixes its channel count: (batch, N, Q)
        x = torch.cat(
            [
                channel.reshape(batch_size, n_patches, self.patch_size)
                for channel in x.unbind(1)
            ],
            dim=1,
        )

        # Temporal filters of each patch: (batch, 1, N, Q) -> (batch, D / Q, N, Q)
        x = self.patch_embed(x.unsqueeze(1))
        # One token per patch, the filters interleaved sample by sample:
        # (batch, N, D)
        x = x.permute(0, 2, 3, 1).flatten(2)

        # Tokens of real channels, every patch of a channel alike: (batch, N)
        token_mask: Optional[torch.Tensor] = None
        if ch_mask is not None:
            token_mask = ch_mask.repeat_interleave(n_patches, dim=1)

        # The same latents for every window: (batch, L, D)
        latents = self.latents.expand(batch_size, -1, -1)
        # The latents read the tokens: (batch, L, D)
        for sampler_block in self.arness:
            latents = sampler_block(x, latents, token_mask)
        # Context across the latents: (batch, L, D)
        for block in self.encoder:
            latents = block(latents)
        # Final RMS norm: (batch, L, D)
        latents = self.norm(latents)
        if return_features:
            return {"features": latents, "cls_token": None}

        # Mean over the latents, then the linear head: (batch, n_outputs)
        return self.final_layer(latents.mean(dim=1))


def _lambda_init(layer: int) -> float:
    """Constant part of the differential weight of layer ``layer`` (0-based),
    ``0.8 - 0.6 * exp(-0.3 * layer)`` (``get_lambda_init`` in the reference).
    The count restarts in each stack."""
    return 0.8 - 0.6 * math.exp(-0.3 * layer)


class _DintAttention(nn.Module):
    r"""Differential attention with an integral term (DINT), from projected
    queries, keys and values. Private: braindecode.modules has no attention
    with two maps per head.

    Each of the ``num_heads`` heads holds two attention maps,
    :math:`A_1` and :math:`A_2`, over half of its features each. Their
    outputs are combined as

    .. math::

        \lambda\,\overline{A_1 V} + A_1 V - \lambda\,A_2 V, \qquad
        \lambda = e^{\lambda_{q1}\cdot\lambda_{k1}}
                  - e^{\lambda_{q2}\cdot\lambda_{k2}} + \lambda_{init},

    where the bar is the mean over the queries: the difference removes the
    attention the two maps share, and the mean adds back what every query
    attends. Steps of :meth:`_attend`, with ``H = num_heads`` and
    ``d = dim / (2 H)``::

        q (batch, H, n_q, 2d), k and v (batch, H, n_k, 2d)
        1. split q and k in two maps, rotary positions  -> (batch, 2H, n, d)
        2. attention of each map over the values        -> (batch, 2H, n_q, 2d)
        3. combination of the two maps of a head        -> (batch, H, n_q, 2d)
        4. head_norm, heads concatenated, proj          -> (batch, n_q, dim)
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        lambda_init: float,
        rotary_base: float,
        norm_eps: float,
        drop_prob: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        # d: width of one attention map
        self.head_dim = dim // (2 * num_heads)
        self.lambda_init = lambda_init
        self.rotary_base = rotary_base
        # lambda_q1, lambda_q2, lambda_k1, lambda_k2, each of width d
        self.lambda_qk = nn.Parameter(torch.empty(4 * self.head_dim))
        # Over the 2d features of each head
        self.head_norm = nn.RMSNorm(2 * self.head_dim, eps=norm_eps)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop_prob)

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_pos: torch.Tensor,
        k_pos: torch.Tensor,
        key_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # The two maps of each head: (batch, H, n, 2d) -> (batch, 2H, n, d)
        q = q.unflatten(-1, (2, self.head_dim)).transpose(2, 3).flatten(1, 2)
        k = k.unflatten(-1, (2, self.head_dim)).transpose(2, 3).flatten(1, 2)
        # Rotary angles in float32 at least: half precision cannot hold the
        # positions above 256
        dtype = torch.promote_types(q.dtype, torch.float32)
        inv_freq = rotary_frequencies(
            self.head_dim, self.rotary_base, device=q.device, dtype=dtype
        )
        # One angle per position and pair of features, the same for every
        # map: (n, d) -> (1, n, d), or (batch, n, d) -> (batch, 1, n, d)
        q_angles = rotary_angles(q_pos.to(dtype), inv_freq).unsqueeze(-3)
        k_angles = rotary_angles(k_pos.to(dtype), inv_freq).unsqueeze(-3)
        q = apply_rotary(q, q_angles.cos(), q_angles.sin()).to(v.dtype)
        k = apply_rotary(k, k_angles.cos(), k_angles.sin()).to(v.dtype)
        # Both maps of a head read the same values: (batch, 2H, n_k, 2d)
        v = v.repeat_interleave(2, dim=1)

        # Keys that take part, the same for every map and query:
        # (batch, 1, 1, n_k)
        attn_mask: Optional[torch.Tensor] = None
        if key_mask is not None:
            attn_mask = key_mask[:, None, None, :]
        # Attention of every map: (batch, 2H, n_q, 2d)
        x = scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            scale=self.head_dim**-0.5,
            # Values twice as wide as the queries: torch's kernels do not all
            # take them (the output is cut to the query width on some devices)
            exact=True,
        )
        # The two maps of each head: (batch, H, 2, n_q, 2d)
        x = x.unflatten(1, (self.num_heads, 2))
        first, second = x[:, :, 0], x[:, :, 1]

        # lambda = exp(lambda_q1 . lambda_k1) - exp(lambda_q2 . lambda_k2) + init
        lambda_qk = self.lambda_qk.view(2, 2, self.head_dim)
        lambda_value = (lambda_qk[0] * lambda_qk[1]).sum(dim=-1).exp()
        lambda_full = lambda_value[0] - lambda_value[1] + self.lambda_init
        # Integral term (mean over the queries) plus the differential
        # attention: (batch, H, n_q, 2d)
        x = (
            lambda_full * first.mean(dim=-2, keepdim=True)
            + first
            - lambda_full * second
        )
        # Heads normalized one by one, then concatenated: (batch, n_q, dim)
        x = self.head_norm(x).transpose(1, 2).flatten(2)
        # Output projection and its dropout: (batch, n_q, dim)
        return self.proj_drop(self.proj(x))


class _SelfDintAttention(_DintAttention):
    """DINT self-attention over a sequence (private: see
    :class:`_DintAttention`).

    One bias-free projection gives the queries, keys and values; the
    positions are the indices of the sequence. Input and output
    ``(batch, n, dim)``.
    """

    def __init__(self, dim: int, **kwargs) -> None:
        super().__init__(dim=dim, **kwargs)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_tokens, _ = x.shape
        # Queries, keys and values per head: 3 x (batch, H, n, 2d)
        qkv = self.qkv(x).reshape(
            batch_size, n_tokens, 3, self.num_heads, 2 * self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Positions of the sequence: (n,)
        pos = torch.arange(n_tokens, device=x.device)
        return self._attend(q, k, v, pos, pos, None)


class _ARNESSAttention(_DintAttention):
    """DINT cross-attention from the latents to the tokens and the latents
    (private: see :class:`_DintAttention`).

    The queries come from the latents; the keys and values from the tokens
    followed by the latents. Token ``i`` has position ``i`` and latent ``j``
    position ``latent_position_offset + j``, so the latents sit after the
    tokens of any window with up to ``latent_position_offset`` tokens. Tokens
    ``(batch, n_tokens, dim)`` and latents ``(batch, n_latents, dim)`` give
    ``(batch, n_latents, dim)``.
    """

    def __init__(self, dim: int, latent_position_offset: int, **kwargs) -> None:
        super().__init__(dim=dim, **kwargs)
        self.latent_position_offset = latent_position_offset
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, 2 * dim, bias=False)

    def forward(
        self,
        tokens: torch.Tensor,
        latents: torch.Tensor,
        token_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        batch_size, n_tokens, _ = tokens.shape
        n_latents = latents.shape[1]
        # Queries of the latents: (batch, H, L, 2d)
        q = self.to_q(latents).reshape(
            batch_size, n_latents, self.num_heads, 2 * self.head_dim
        )
        q = q.transpose(1, 2)
        # Keys and values of the tokens, then of the latents:
        # 2 x (batch, H, N + L, 2d)
        kv = self.to_kv(torch.cat((tokens, latents), dim=1))
        kv = kv.reshape(
            batch_size, n_tokens + n_latents, 2, self.num_heads, 2 * self.head_dim
        )
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        # Positions: the tokens first, the latents from the offset on
        token_pos = torch.arange(n_tokens, device=tokens.device)
        latent_pos = self.latent_position_offset + torch.arange(
            n_latents, device=tokens.device
        )
        key_mask: Optional[torch.Tensor] = None
        if token_mask is None:
            k_pos = torch.cat((token_pos, latent_pos))  # (N + L,)
        else:
            # Padded tokens are hidden as keys, and the real ones are numbered
            # as if they were alone, as the reference packs them; the latents
            # are always attended
            key_mask = torch.cat(
                (token_mask, token_mask.new_ones(batch_size, n_latents)), dim=1
            )
            k_pos = torch.cat(
                (token_mask.cumsum(dim=1) - 1, latent_pos.expand(batch_size, -1)),
                dim=1,
            )  # (batch, N + L)
        return self._attend(q, k, v, latent_pos, k_pos, key_mask)


def _swiglu(
    dim: int, hidden_dim: int, multiple_of: int, drop_prob: float
) -> nn.Sequential:
    """Bias-free gated feed-forward layer, ``w2(hidden * silu(gate))``, where
    one projection gives the hidden features and their gate. The hidden width
    is two thirds of ``hidden_dim``, rounded up to a multiple of
    ``multiple_of``: the gated layer has three matrices where a dense one has
    two. Input and output ``(..., dim)``."""
    hidden_dim = int(2 * hidden_dim / 3)
    hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
    return nn.Sequential(
        nn.Linear(dim, 2 * hidden_dim, bias=False),
        GatedLinearUnit(nn.SiLU),
        nn.Dropout(drop_prob),
        nn.Linear(hidden_dim, dim, bias=False),
        nn.Dropout(drop_prob),
    )


class _SparseMoE(nn.Module):
    """Sparse mixture of experts with a shared expert.

    Steps, for tokens ``(batch, n, dim)`` and ``E = n_experts``::

        1. gate: a score per expert, sigmoid, plus the balancing bias -> (batch, n, E)
        2. the n_active_experts (at least 2) best experts of each
           token, weighted by the softmax of their log-sigmoid
           scores, zero elsewhere                                     -> (batch, n, E)
        3. sum of the experts' outputs with these weights             -> (batch, n, dim)
        4. plus the shared expert, which every token goes through     -> (batch, n, dim)

    Every expert runs on every token and the unselected ones get a zero
    weight, so that the graph does not depend on the data.
    """

    def __init__(
        self,
        dim: int,
        n_experts: int,
        n_active_experts: int,
        expert_dim: int,
        shared_dim: int,
        ffn_multiple_of: int,
        drop_prob: float,
    ) -> None:
        super().__init__()
        self.n_active_experts = n_active_experts
        # Router: one score per expert
        self.gate = nn.Linear(dim, n_experts, bias=False)
        # Load-balancing bias of the selection, learned in pretraining
        self.register_buffer("probs_correction_bias", torch.zeros(n_experts))
        self.experts = nn.ModuleList(
            _swiglu(dim, expert_dim, ffn_multiple_of, drop_prob)
            for _ in range(n_experts)
        )
        self.shared_expert = _swiglu(dim, shared_dim, ffn_multiple_of, drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Scores in float32 at least, as the reference: half precision would
        # select other experts. A sum of products and not a matrix product,
        # which autocast would run in half precision: (batch, n, E)
        dtype = torch.promote_types(x.dtype, torch.float32)
        logits = (x.to(dtype).unsqueeze(-2) * self.gate.weight.to(dtype)).sum(dim=-1)
        # The bias only moves the selection, not the weights: (batch, n, k)
        probs = logits.sigmoid() + self.probs_correction_bias
        indices = probs.topk(self.n_active_experts, dim=-1).indices
        weights = F.logsigmoid(logits).gather(-1, indices).softmax(dim=-1)
        # Weight of each expert, zero for those not selected: (batch, n, E)
        gates = torch.zeros_like(logits).scatter(-1, indices, weights).to(x.dtype)

        # Weighted sum of the experts: (batch, n, dim)
        out = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            out = out + expert(x) * gates[..., i : i + 1]
        # Plus the expert every token goes through: (batch, n, dim)
        return out + self.shared_expert(x)


class _ARNESSBlock(nn.Module):
    """Pre-norm sampler block, :class:`~braindecode.modules.PreNormBlock` with
    two inputs: the latents cross-attend the tokens and themselves, then go
    through a sparse mixture of experts, each scaled per feature (layer scale)
    and added to the latents with drop path. Tokens ``(batch, n_tokens, dim)``
    and latents ``(batch, n_latents, dim)`` give the new latents; the tokens
    are not updated. Private: the shared block takes one input."""

    def __init__(
        self,
        dim: int,
        attn: nn.Module,
        mlp: nn.Module,
        norm_eps: float,
        drop_path_prob: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=norm_eps)
        self.norm_latents = nn.RMSNorm(dim, eps=norm_eps)
        self.attn = attn
        # Layer scales, set by the model's _init_parameters
        self.gamma_1 = nn.Parameter(torch.empty(dim))
        self.drop_path = DropPath(drop_path_prob)
        self.norm2 = nn.RMSNorm(dim, eps=norm_eps)
        self.mlp = mlp
        self.gamma_2 = nn.Parameter(torch.empty(dim))

    def forward(
        self,
        tokens: torch.Tensor,
        latents: torch.Tensor,
        token_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # Cross-attention from the latents: (batch, n_latents, dim)
        attended = self.attn(self.norm1(tokens), self.norm_latents(latents), token_mask)
        latents = latents + self.drop_path(self.gamma_1 * attended)
        # Mixture of experts: (batch, n_latents, dim)
        return latents + self.drop_path(self.gamma_2 * self.mlp(self.norm2(latents)))
