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
from einops.layers.torch import Rearrange
from torch import nn

from braindecode.functional import (
    apply_rotary,
    check_ch_mask,
    init_weights_,
    rescale_parameter,
    rotary_angles,
    rotary_frequencies,
    scaled_dot_product_attention,
    zscore,
)
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import (
    ChannelScaler,
    DropPath,
    FeedForwardBlock,
    PatchTokenizer,
    PreNormBlock,
)


class BrainOF(EEGModuleMixin, nn.Module, license="apache-2.0"):
    r"""BrainOF from Guo et al (2026) [brainof]_.

    :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model`

    .. figure:: https://raw.githubusercontent.com/HanningGuo/BrainOF/4b6f4e11f928ea9659c66d0b77871d8c2f0e624c/docs/assets/architecture.png
        :align: center
        :alt: Brain-OF architecture
        :width: 1000px

        Brain-OF pretraining, from Guo et al. (2026) [brainof]_. This class is
        the encoder: ARNESS and the DINT blocks with sparse experts.

    .. versionadded:: 2.2

    Brain-OF is an encoder pretrained jointly on fMRI, EEG and MEG (37 public
    datasets) to reconstruct masked signals in time and in frequency
    [brainof]_. This class is the encoder of the authors' code
    (``HanningGuo/BrainOF`` at commit ``4b6f4e1``: ``DintTransformer`` and the
    ``DataTransform`` that feeds it) with a linear head. The pretraining
    decoder, the paired fMRI-EEG/MEG model and the LoRA layers are not part of
    it. Where the figure of the paper and the code differ, the class follows
    the code: pre-norm blocks with layer scale, and an RMS norm of each
    attention head.

    .. rubric:: Architecture Overview

    To read a window with any number of channels (or fMRI regions) and
    samples, the model makes one token per channel and patch, and a fixed set
    of learned latents reads these tokens by cross-attention (ARNESS). Every
    window thus becomes the same number of latents, which a Transformer of
    DINT attention and sparse mixture-of-experts blocks encodes. With
    :math:`B` the batch size, :math:`C` channels, :math:`Q` = ``patch_size``,
    :math:`P` = ``ceil(n_times / Q)`` patches, :math:`N = C P` tokens,
    :math:`L` = ``n_latents`` and :math:`D` = ``embed_dim``::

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

      *Operations.* One convolution per entry of ``patch_embed_kernel_sizes``
      along the :math:`Q` samples of a patch, each followed by an
      :class:`~torch.nn.RMSNorm` over these samples, the activation and
      dropout, with :math:`D / Q` filters. The token of a patch holds the
      :math:`D / Q` filter outputs of each of its samples (``TemporalConv``
      in the reference).

      *Role.* The same filters serve every channel and patch, so that no
      token depends on the montage.

    - ``BrainOF.latents`` and ``BrainOF.arness`` **Any-Resolution Neural Signal
      Sampler**

      *Operations.* ``sampler_depth`` pre-norm blocks. In each, the :math:`L`
      latents are the queries of a DINT attention whose keys and values are
      the tokens followed by the latents, then go through a sparse mixture of
      experts. Token :math:`i` has rotary position :math:`i` and latent
      :math:`j` position ``latent_position_offset`` :math:`+ j`. The tokens
      are not updated.

      *Role.* A window of any size becomes :math:`L` latents, so that the
      cost of the encoder depends neither on the montage nor on the window
      length.

    - ``BrainOF.encoder`` **DINT Transformer**

      *Operations.* ``depth`` pre-norm blocks over the latents: DINT
      self-attention [dint]_, then a sparse mixture of experts, each scaled
      per feature (layer scale) and added to its input. Specifically, each
      attention head holds two softmax maps :math:`A_1` and :math:`A_2`, over
      half of its features each, and combines their outputs as

      .. math::

          \lambda\,\overline{A_1 V} + A_1 V - \lambda\,A_2 V, \qquad
          \lambda = e^{\lambda_{q1}\cdot\lambda_{k1}}
                    - e^{\lambda_{q2}\cdot\lambda_{k2}} + \lambda_{init},

      where the bar is the mean over the queries and :math:`\lambda_{init} =
      0.8 - 0.6\,e^{-0.3\,l}` in layer :math:`l`, counted from 0 in each
      stack. For each latent, the mixture (1) scores the ``n_experts``
      experts with a linear gate, (2) keeps the ``n_active_experts`` best
      ones (sigmoid score plus a balancing bias), (3) sums them, weighted by
      the softmax of their log-sigmoid scores, and (4) adds a shared expert
      that every latent goes through. The experts are bias-free gated layers,
      :math:`W_2(\mathrm{SiLU}(W_g x) \odot W_1 x)`.

      *Role.* The difference of the two maps suppresses irrelevant context
      and the mean brings in the context of all the latents. The shared
      expert is for what the modalities have in common, the routed ones for
      what is specific to each.

    - ``BrainOF.final_layer`` **Head**

      One :class:`~torch.nn.Linear` on the mean of the normalized latents
      (``head`` in the reference). It is not pretrained.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Patches of :math:`Q` samples, filtered along time by
      ``patch_embed``; the rotary position of a token gives the order of the
      patches of a channel.
    - **Spatial.** No channel name or position is read. A channel is known
      only by where its tokens sit in the sequence, so the channels must keep
      the order used when the head was trained.
    - **Spectral.** No frequency decomposition in the encoder; the pretraining
      targets include the spectrum, which this class does not compute.

    .. rubric:: Additional Mechanisms

    - **Standardization.** :class:`~braindecode.modules.ChannelScaler`
      z-scores each channel over the window, :math:`(x - \mu) / (\sigma + \epsilon)`
      with :math:`\epsilon` = ``standardize_eps``, as the ``DataTransform`` of
      the reference. The additive offset :math:`\epsilon` is negligible
      for EEG in µV and MEG in fT, the authors' units, but it flattens MEG in
      teslas (:math:`\sigma \approx 10^{-13}`). Scale such recordings first,
      or lower ``standardize_eps``. The reference standardizes the stored
      window and then cuts it to its configured length (2001 to 2000 samples
      for TUAB); this class standardizes the window it is given.
    - **Window length.** ``n_times`` need not be a multiple of ``patch_size``:
      the standardized window is zero-padded on both sides, the odd sample on
      the left, as in the reference.
    - **Number of tokens.** The latents take the positions from
      ``latent_position_offset`` on, and the released weights never saw more
      tokens than that: keep :math:`C P` at 2048 or below with them. A model
      built for more warns; the reference refuses such a window.
    - **Padded batches.** To give a recording padded in a batch
      (:func:`~braindecode.datasets.pad_channels_collate`) the output it
      gives alone, ``ch_mask`` hides the tokens of padded channels as
      attention keys and numbers the others as if they were alone. The
      reference pads the token sequence up to a fixed length and masks the
      padding, which gives the same features.
    - **Mixture of experts.** The reference runs each expert on the latents
      routed to it. To keep a graph that does not depend on the data, this
      class runs every expert on every latent and gives the unselected ones a
      zero weight, which gives the same output up to float32 rounding. An
      expert that no latent of a batch selects thus gets a zero gradient,
      where the reference gives it none: weight decay still reaches it. The
      balancing bias (``probs_correction_bias``) keeps its released value:
      the update that the reference's training loops apply to it at every
      step, in pretraining and in fine-tuning, is not part of the class.

    .. rubric:: Pretrained Weights

    The encoder of Brain-OF Base (``han-ning/Brain-OF-Base``, CC BY-NC 4.0),
    converted to these parameter names, is on the Hugging Face Hub at
    ``braindecode/brainof-base-pretrained``. For classification, train a new
    head on labeled examples. On the synthetic windows used to verify the
    conversion, the relative L2 difference between the two encoders' float32
    latents was below 1e-5.

    .. code-block:: python

        from braindecode.models import BrainOF

        model = BrainOF.from_pretrained(
            "braindecode/brainof-base-pretrained", n_chans=19, n_times=2000, n_outputs=2
        )

    On TUAB abnormal EEG detection, Guo et al. report 81.88 ± 0.17% balanced
    accuracy after full fine-tuning, 79.14 ± 0.24% with a frozen encoder and a
    linear probe, and 77.59 ± 0.27% when training Base from scratch (mean ±
    standard deviation over five seeds, Table 17 of [brainof]_).

    The authors' preparation scripts band-pass EEG (TUAB, SEED-V) and MEG
    (Cam-CAN) at 1-80 Hz and resample them to 200 Hz (resting-state Cam-CAN:
    190 Hz). Their TUAB windows, 10 s of 19 channels in µV, are also
    notch-filtered at 60 Hz and re-referenced to the average. MEG is in fT
    (magnetometers) and fT/cm (gradiometers). fMRI (HCP) is the mean signal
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
        expert, and the active experts together, are sized from it. The
        reference has one shared expert (``num_shared_experts=1``) in every
        configuration.
    ffn_multiple_of : int, default=32
        The hidden width of an expert, two thirds of its nominal width, is
        rounded up to a multiple of it (``multiple_of`` in the reference).
    patch_embed_kernel_sizes : tuple of int, default=(3, 3, 3)
        Kernel size along time of each convolution of ``patch_embed``, odd.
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
        # model-specific parameters, kept as attributes by the base class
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
        patch_embed_kernel_sizes: tuple[int, ...] = (3, 3, 3),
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
        positive = (
            "patch_size depth sampler_depth n_latents num_heads n_experts mlp_ratio "
            "ffn_multiple_of latent_position_offset sampler_rotary_base "
            "encoder_rotary_base norm_eps init_std lambda_init_std"
        )
        for name in positive.split():
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")
        if not standardize_eps > 0:
            raise ValueError(
                f"standardize_eps must be positive, got {standardize_eps}."
            )
        # A token is the patch of each filter; a head is two maps of even width
        if embed_dim % patch_size or embed_dim % (4 * num_heads):
            raise ValueError(
                f"embed_dim ({embed_dim}) must be a multiple of patch_size "
                f"({patch_size}) and of 4 * num_heads ({4 * num_heads})."
            )
        # The weights of the active experts are normalized among them
        if not 2 <= n_active_experts <= n_experts:
            raise ValueError(
                f"n_active_experts must be between 2 and n_experts ({n_experts}), "
                f"got {n_active_experts}."
            )
        # An even kernel with padding k // 2 lengthens the patch by one sample
        if not all(k > 0 and k % 2 for k in patch_embed_kernel_sizes):
            raise ValueError(
                "patch_embed_kernel_sizes must be positive odd numbers, got "
                f"{patch_embed_kernel_sizes}."
            )
        if not 0 <= drop_path_prob < 1:
            raise ValueError(f"drop_path_prob must be in [0, 1), got {drop_path_prob}.")
        # The tokens take the positions below latent_position_offset and the
        # latents those from it on; the reference refuses a longer window
        n_patches = -(-self.n_times // patch_size)
        n_tokens = self.n_chans * n_patches
        if n_tokens > latent_position_offset:
            warnings.warn(
                f"BrainOF: {n_tokens} tokens (n_chans x patches), more than "
                f"latent_position_offset ({latent_position_offset}): the last tokens "
                "take the positions of the latents, which pretraining never saw.",
                UserWarning,
                stacklevel=2,
            )

        # Layers
        # Following the nomenclature of the reference implementation

        self.standardize = ChannelScaler(zscore, eps=standardize_eps)
        # BrainOF centres the padding before the tokenizer sees the window.
        self.patch_tokenizer = PatchTokenizer(
            patch_size, n_times=n_patches * patch_size, on_non_divisible="error"
        )
        # Patch embedding: temporal convolutions along each patch, the same for
        # every token; padding k // 2 keeps the Q samples of the patch
        n_filters = embed_dim // patch_size
        self.patch_embed = nn.Sequential(
            *(
                layer
                for i, kernel_size in enumerate(patch_embed_kernel_sizes)
                for layer in (
                    nn.Conv2d(
                        1 if i == 0 else n_filters,
                        n_filters,
                        kernel_size=(1, kernel_size),
                        padding=(0, kernel_size // 2),
                    ),
                    # Over the Q samples of the patch, torch's default epsilon
                    nn.RMSNorm(patch_size),
                    activation(),
                    nn.Dropout(drop_prob),
                )
            )
        )
        self.to_tokens = Rearrange(
            "batch filters tokens samples -> batch tokens (samples filters)"
        )

        # Hidden width of a gated layer sized as a dense one: two thirds of the
        # dense width, rounded up to ffn_multiple_of. The active experts
        # together, and the shared expert, are each as wide as one dense layer
        ffn_dim = int(mlp_ratio * embed_dim)
        hidden_dims = [
            ffn_multiple_of * -(-int(2 * width / 3) // ffn_multiple_of)
            for width in (ffn_dim // n_active_experts, ffn_dim)
        ]
        attention = partial(_DintAttention, embed_dim, num_heads, norm_eps, drop_prob)
        experts = partial(
            _SparseMoE, embed_dim, n_experts, n_active_experts, hidden_dims, drop_prob
        )

        # ARNESS, the Any-Resolution Neural Signal Sampler: L learned latents
        # read the tokens of a window of any size by cross-attention. Drop path
        # grows linearly from 0 to drop_path_prob along each stack
        self.latents = nn.Parameter(torch.empty(n_latents, embed_dim))
        self.arness = nn.ModuleList(
            _ARNESSBlock(
                embed_dim,
                attention(layer=i, rotary_base=sampler_rotary_base),
                experts(),
                norm_eps,
                drop_path_prob * i / max(sampler_depth - 1, 1),
                latent_position_offset,
            )
            for i in range(sampler_depth)
        )
        # Encoder: pre-norm blocks of DINT self-attention and a sparse mixture
        # of experts over the latents, each scaled per feature (layer scale)
        self.encoder = nn.ModuleList(
            PreNormBlock(
                embed_dim,
                attention(layer=i, rotary_base=encoder_rotary_base),
                experts(),
                norm_layer=partial(nn.RMSNorm, eps=norm_eps),
                drop_path=drop_path_prob * i / max(depth - 1, 1),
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

    @property
    def standardize_eps(self) -> float:
        """Offset used by the channel standardization layer."""
        return self.standardize.eps

    @standardize_eps.setter
    def standardize_eps(self, eps: float) -> None:
        self.standardize.eps = float(eps)

    def _init_parameters(self) -> None:
        """Truncated-normal Linear and Conv2d weights with zero biases, unit
        RMSNorm weights, normal latents and lambdas, constant layer scales, a
        zero balancing bias; the residual outputs of encoder block ``i`` are
        divided by ``sqrt(2 * (i + 1))`` and the head is scaled by
        ``head_init_scale``, as the reference does."""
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
                    rescale_parameter(expert.fc2.weight, i + 1)
            if isinstance(self.final_layer, nn.Linear):  # not a headless model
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
        batch_size, _, n_times = x.shape
        if ch_mask is not None:
            # Padded channels, whatever they hold, become zeros: (batch, C, n_times)
            x = x.masked_fill(~ch_mask.unsqueeze(-1), 0.0)

        # Subtracting a sample first makes flat channels exactly zero.
        x32 = x.to(torch.promote_types(x.dtype, torch.float32))
        x = self.standardize(x32 - x32[..., :1]).to(x.dtype)
        # Zeros on both sides up to P whole patches, the odd one on the left:
        # (batch, C, P * Q)
        n_patches = (n_times + self.patch_size - 1) // self.patch_size
        n_pad = n_patches * self.patch_size - n_times
        # (the right side as a difference: an exported graph can then prove
        # that the padded length is P * Q)
        n_left = (n_pad + 1) // 2
        x = F.pad(x, (n_left, n_pad - n_left))
        patches = self.patch_tokenizer(x)  # (batch, C, P, Q)
        # Concatenating channels keeps the patch count dynamic in torch.export.
        x = torch.cat(patches.unbind(1), dim=1)  # (batch, N, Q)

        # Temporal filters of each patch: (batch, 1, N, Q) -> (batch, D / Q, N, Q)
        x = self.patch_embed(x.unsqueeze(1))
        # One token per patch, the filters interleaved sample by sample:
        # (batch, N, D)
        x = self.to_tokens(x)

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


class _DintAttention(nn.Module):
    r"""Differential attention with an integral term (DINT). Private:
    ``braindecode.modules`` has no attention with two maps per head.

    Each of the ``num_heads`` heads holds two attention maps, :math:`A_1` and
    :math:`A_2`, over half of its features each, and combines their outputs
    as :math:`\lambda\,\overline{A_1 V} + A_1 V - \lambda\,A_2 V`, the bar
    being the mean over the queries (see :class:`BrainOF`). With
    ``H = num_heads``, ``d = dim / (2 H)``, queries ``x (batch, n_q, dim)``
    and keys and values from ``context (batch, n_k, dim)``, ``x`` itself in
    self-attention::

        1. to_q, to_kv, split in two maps per head  -> q, k (batch, 2H, n, d)
                                                       v (batch, 2H, n_k, 2d)
        2. rotary positions on q and k              -> same shapes
        3. attention of each map over the values    -> (batch, 2H, n_q, 2d)
        4. combination of the two maps of a head    -> (batch, H, n_q, 2d)
        5. head_norm, heads concatenated, proj      -> (batch, n_q, dim)
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        norm_eps: float,
        drop_prob: float,
        layer: int,
        rotary_base: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        # d: width of one attention map
        self.head_dim = dim // (2 * num_heads)
        self.rotary_base = rotary_base
        # Constant part of lambda in layer `layer`, counted from 0
        # (get_lambda_init in the reference)
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, 2 * dim, bias=False)
        # lambda_q1, lambda_q2, lambda_k1, lambda_k2, each of width d
        self.lambda_qk = nn.Parameter(torch.empty(4 * self.head_dim))
        # Over the 2d features of each head
        self.head_norm = nn.RMSNorm(2 * self.head_dim, eps=norm_eps)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop_prob)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        x_pos: Optional[torch.Tensor] = None,
        context_pos: Optional[torch.Tensor] = None,
        key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Self-attention over the positions 0..n-1 unless a context is given
        if context is None:
            context = x
        batch_size, n_queries, _ = x.shape
        n_keys = context.shape[1]
        if x_pos is None:
            x_pos = torch.arange(n_queries, device=x.device)
        if context_pos is None:
            context_pos = torch.arange(n_keys, device=x.device)

        # Queries and keys of the two maps of each head: (batch, 2H, n, d)
        q = self.to_q(x).reshape(
            batch_size, n_queries, 2 * self.num_heads, self.head_dim
        )
        k, v = self.to_kv(context).chunk(2, dim=-1)
        k = k.reshape(batch_size, n_keys, 2 * self.num_heads, self.head_dim)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        # Both maps of a head read the same values: (batch, 2H, n_k, 2d)
        v = v.reshape(batch_size, n_keys, self.num_heads, 2 * self.head_dim)
        v = v.transpose(1, 2).repeat_interleave(2, dim=1)

        # Rotary angles in float32 at least: half precision cannot hold the
        # positions above 256. One angle per position and pair of features,
        # the same for every map: (n, d) -> (1, n, d), or (batch, n, d) ->
        # (batch, 1, n, d)
        dtype = torch.promote_types(q.dtype, torch.float32)
        inv_freq = rotary_frequencies(
            self.head_dim, self.rotary_base, device=q.device, dtype=dtype
        )
        q_angles = rotary_angles(x_pos.to(dtype), inv_freq).unsqueeze(-3)
        k_angles = rotary_angles(context_pos.to(dtype), inv_freq).unsqueeze(-3)
        q = apply_rotary(q, q_angles.cos(), q_angles.sin()).to(v.dtype)
        k = apply_rotary(k, k_angles.cos(), k_angles.sin()).to(v.dtype)

        # Keys that take part, the same for every map and query:
        # (batch, 1, 1, n_k)
        attn_mask: Optional[torch.Tensor] = None
        if key_mask is not None:
            attn_mask = key_mask[:, None, None, :]
        # Attention of every map: (batch, 2H, n_q, 2d). The values are twice
        # as wide as the queries, which torch's kernels do not all take (the
        # output is cut to the query width on some devices): exact
        out = scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=self.head_dim**-0.5, exact=True
        )
        # The two maps of each head: (batch, H, 2, n_q, 2d)
        out = out.unflatten(1, (self.num_heads, 2))
        first, second = out[:, :, 0], out[:, :, 1]

        # lambda = exp(lambda_q1 . lambda_k1) - exp(lambda_q2 . lambda_k2) + init
        lambda_qk = self.lambda_qk.view(2, 2, self.head_dim)
        lambda_value = (lambda_qk[0] * lambda_qk[1]).sum(dim=-1).exp()
        lambda_full = lambda_value[0] - lambda_value[1] + self.lambda_init
        # Integral term (mean over the queries) plus the differential
        # attention: (batch, H, n_q, 2d)
        out = (
            lambda_full * first.mean(dim=-2, keepdim=True)
            + first
            - lambda_full * second
        )
        # Heads normalized one by one, then concatenated: (batch, n_q, dim)
        out = self.head_norm(out).transpose(1, 2).flatten(2)
        # Output projection and its dropout: (batch, n_q, dim)
        return self.proj_drop(self.proj(out))


class _SparseMoE(nn.Module):
    """Sparse mixture of experts with a shared expert. Private:
    ``braindecode.modules`` has no mixture of experts; the experts themselves
    are :class:`~braindecode.modules.FeedForwardBlock`.

    Steps, for tokens ``(batch, n, dim)`` and ``E = n_experts``::

        1. gate: a score per expert, sigmoid, plus the balancing bias -> (batch, n, E)
        2. the n_active_experts best experts of each token, weighted
           by the softmax of their log-sigmoid scores, zero elsewhere -> (batch, n, E)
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
        hidden_dims: list[int],
        drop_prob: float,
    ) -> None:
        super().__init__()
        self.n_active_experts = n_active_experts
        # Router: one score per expert
        self.gate = nn.Linear(dim, n_experts, bias=False)
        # Load-balancing bias of the selection, learned in pretraining
        self.register_buffer("probs_correction_bias", torch.zeros(n_experts))
        # Bias-free gated layers, w2(silu(gate) * hidden), with dropout after
        # the gating and after the output; hidden_dims: routed, shared
        expert = partial(
            FeedForwardBlock,
            dim,
            expansion=1,
            drop_p=drop_prob,
            activation=nn.SiLU,
            gated=True,
            bias=False,
            output_drop_p=drop_prob,
        )
        self.experts = nn.ModuleList(
            expert(hidden_features=hidden_dims[0]) for _ in range(n_experts)
        )
        self.shared_expert = expert(hidden_features=hidden_dims[1])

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
    two inputs (private: the shared block takes one). The latents attend the
    tokens followed by the latents, then go through a sparse mixture of
    experts, each scaled per feature (layer scale) and added to the latents
    with drop path. Token ``i`` has position ``i``, or its rank among the
    real tokens under a mask, and latent ``j`` position
    ``latent_position_offset + j``. Tokens ``(batch, n_tokens, dim)`` and
    latents ``(batch, n_latents, dim)`` give the new latents; the tokens are
    not updated."""

    def __init__(
        self,
        dim: int,
        attn: nn.Module,
        mlp: nn.Module,
        norm_eps: float,
        drop_path_prob: float,
        latent_position_offset: int,
    ) -> None:
        super().__init__()
        self.latent_position_offset = latent_position_offset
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
        batch_size, n_tokens, _ = tokens.shape
        n_latents = latents.shape[1]
        # Positions of the tokens, then of the latents: (batch, N + L). Padded
        # tokens are hidden as keys and the real ones are numbered as if they
        # were alone, as the reference packs them; the latents are always
        # attended
        token_pos = torch.arange(n_tokens, device=tokens.device).expand(batch_size, -1)
        key_mask: Optional[torch.Tensor] = None
        if token_mask is not None:
            token_pos = token_mask.cumsum(dim=1) - 1
            key_mask = F.pad(token_mask, (0, n_latents), value=True)
        latent_pos = self.latent_position_offset + torch.arange(
            n_latents, device=tokens.device
        )
        context_pos = torch.cat((token_pos, latent_pos.expand(batch_size, -1)), dim=1)

        # Cross-attention from the latents: (batch, n_latents, dim)
        queries = self.norm_latents(latents)
        context = torch.cat((self.norm1(tokens), queries), dim=1)
        attended = self.attn(queries, context, latent_pos, context_pos, key_mask)
        latents = latents + self.drop_path(self.gamma_1 * attended)
        # Mixture of experts: (batch, n_latents, dim)
        return latents + self.drop_path(self.gamma_2 * self.mlp(self.norm2(latents)))
