# Authors: Dongyang Li (original implementation and braindecode adaptation)
#
# License: MIT
# Adapted from https://github.com/dongyangli-del/EEG_Image_decode (MIT),
# ``models/atms.py`` at commit ``773f0ccb85``.
from __future__ import annotations

from typing import Dict, Optional, Union

import torch
from einops.layers.torch import Rearrange
from pydantic import NonNegativeInt, PositiveInt
from torch import Tensor, nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Probability, check_bounds
from braindecode.modules import (
    FeedForwardBlock,
    MultiHeadAttention,
    PostNormResidual,
    PostNormTransformerBlock,
    SinusoidalPositionalEncoding,
)


class ATMS(EEGModuleMixin, nn.Module, license="mit"):
    r"""ATM-S EEG/MEG encoder from Li et al. (2024) [li2024atm]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    :Application: Visual Decoding
    :Modality: EEG, MEG
    :Task: Prediction, Embedding
    :Sampling rate: 250 Hz
    :Inputs: n_chans, n_outputs, n_times

    .. figure:: ../_static/model/atms_arch.png
       :align: center
       :alt: ATMS architecture
       :width: 100%

       Structure of ATM: each channel's sequence is embedded as one variate
       token alongside a subject or shared token, mixed by channel-wise
       attention, aggregated by the temporal-spatial convolution module and
       mapped by the residual MLP projector. Reproduced from Fig. 3 of
       [li2024atm]_ (MIT, ``imgs/encoder.png`` of the reference repository at
       ``773f0ccb85``), with two spelling errors in the labels corrected.

    .. versionadded:: 2.2

    ATM-S (Adaptive Thinking Mapper, subject-aware) encodes an EEG/MEG window
    into an embedding aligned with the CLIP image embedding of the seen image
    by contrastive learning. The embedding serves zero-shot classification and
    retrieval, and conditions a diffusion model for image reconstruction. This
    class is the brain encoder of the authors' ``ATMS`` (commit ``773f0ccb85``),
    plus a linear head; the contrastive loss and its learned temperature
    (``logit_scale``) belong to training and are not part of it.

    .. rubric:: Architecture Overview

    Each channel's time series is one token (an inverted transformer, as in
    iTransformer), a learned subject token joins them, and a transformer mixes
    the channels. The subject token is then dropped, and the same TSConv
    encoder and projector as :class:`NICE` map the channel tokens to the
    embedding::

        (batch, n_chans, n_times) -> linear over time -> (batch, n_chans, d_model)
        -> + sinusoidal channel position, prepend subject token
        -> (batch, 1 + n_chans, d_model) -> transformer -> drop subject token
        -> (batch, n_chans, d_model) -> TSConv -> 1x1 convolution -> flatten
        -> projector -> (batch, embed_dim) -> (batch, n_outputs)

    .. rubric:: Macro Components

    ``ATMS.value_embedding`` and ``ATMS.position_embedding``
        **Operations.** A linear layer from ``n_times`` to ``d_model`` applied
        to each channel, plus the fixed sinusoidal encoding of the channel
        index. **Role.** One token per channel, ``(batch, n_chans, d_model)``.

    ``ATMS.subject_embedding`` and ``ATMS.shared_subject_token``
        **Operations.** A lookup table of one learned token per subject trained
        jointly (``n_subjects``), and one shared learned token used for
        ``subject_ids=None``, for ids outside ``[0, n_subjects)``, and for every
        sample when ``n_subjects=0``.
        **Role.** The subject token prepended to the channel tokens, so that
        attention can adapt to the participant.

    ``ATMS.encoder``
        **Operations.** ``n_layers`` post-norm transformer blocks, each
        ``LayerNorm(x + Dropout(MHA(x)))`` then
        ``LayerNorm(x + Dropout(FFN(x)))`` with ``n_heads`` heads of width
        ``d_model // n_heads`` and a feed-forward width ``d_ff``, followed by a
        final LayerNorm. **Role.** Attention across channels (and the subject
        token), ``(batch, 1 + n_chans, d_model)``.

    ``ATMS.tsconv`` and ``ATMS.projection``
        **Operations.** As in :class:`NICE`, with ``d_model`` as the time
        axis: a temporal convolution with ``n_filters`` kernels of size
        ``(1, filter_time_length)``, average pooling of size
        ``(1, pool_time_length)`` and stride ``(1, pool_time_stride)``, batch
        norm + activation, a spatial convolution over all ``n_chans`` tokens,
        batch norm + activation, dropout and a 1x1 convolution. **Role.**
        ``(batch, n_filters, 1, n_steps)``.

    ``ATMS.projector``
        **Operations.** The flattened ``(time, filters)`` map goes through a
        linear layer to ``embed_dim``, then
        ``LayerNorm(x + Dropout(Linear(GELU(x))))``. **Role.** Its output is
        the aligned embedding, returned as ``"features"`` by
        ``return_features=True``. It is not L2-normalised; the reference's
        retrieval training normalises it before the contrastive loss.

    ``ATMS.final_layer``
        **Operations.** Linear classifier on the embedding. **Role.** Not in
        the original, which uses the embedding for zero-shot classification,
        retrieval and reconstruction.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** the value embedding reads the whole window of each channel;
      the TSConv then gives ``n_steps`` tokens along its ``d_model`` axis,
      each reading ``filter_time_length + pool_time_length - 1`` positions (75
      with defaults).
    - **Spatial:** self-attention between channel tokens (with a sinusoidal
      channel-index encoding), then one convolution over all ``n_chans``
      tokens; the montage is fixed at construction.
    - **Spectral:** no explicit transform; the value embedding and the
      ``n_filters`` temporal kernels learn the bands.

    .. rubric:: Additional Mechanisms

    - The paper uses THINGS-EEG2 (63 channels, 250 Hz, 0-1 s, so
      ``n_chans=63, n_times=250``) and THINGS-MEG (271 channels, 200 Hz,
      0-1 s, so ``n_chans=271, n_times=200``). With ``d_model=250`` the
      projector reads ``40 * 36 = 1440`` features, as the reference's
      ``Proj_eeg(embedding_dim=1440)``; ``embed_dim=1024`` is the reference's
      ``proj_dim``.
    - The reference's attention projections are ``n_heads * (d_model //
      n_heads)`` wide (248 for the defaults, not 250), and its feed-forward
      layers are 1x1 ``Conv1d``; here they are linear layers with the same
      weights.
    - ``n_subjects`` is the number of subjects trained jointly: 1 for
      within-subject training (the default), 10 for joint training on all of
      THINGS-EEG2, 0 for no learned subject tokens (every sample gets the
      shared token, whatever its id; for example when test subjects are unseen
      in training). ``subject_ids`` is an optional ``(batch,)`` integer tensor
      of 0-based ids. Each sample whose id is out of range gets the shared
      token on its own, as in the reference from commit ``1e7c8688fd`` on; at
      ``773f0ccb85``, one id ``>= n_subjects`` gives it to the whole batch and
      a negative id raises an error.
    - Not included: the reference's ``joint_train`` option (one value embedding
      per subject), and its ``subject_wise_linear``, ``mask_token`` and
      ``mask_embedding``, which its ``forward`` does not use.

    `License <https://github.com/dongyangli-del/EEG_Image_decode/blob/773f0ccb85/LICENSE>`_

    Parameters
    ----------
    d_model : int, default=250
        Token width of the channel transformer (``d_model`` in the reference),
        also the length of the time axis that the TSConv reads.
    n_heads : int, default=4
        Number of attention heads; each is ``d_model // n_heads`` wide.
    n_layers : int, default=1
        Number of transformer blocks (``e_layers``).
    d_ff : int, default=256
        Hidden width of the transformer's feed-forward layers.
    n_subjects : int, default=1
        Number of subjects trained jointly, one learned token each
        (``num_subjects``); 1 for within-subject training, 0 for none (every
        sample uses the shared token).
    transformer_activation : type[nn.Module], default=nn.GELU
        Activation of the transformer's feed-forward layers.
    drop_prob_transformer : float, default=0.25
        Dropout of the token embedding, the attention weights and the
        transformer sub-layers (``dropout``).
    n_filters : int, default=40
        Number of temporal and spatial filters of the TSConv.
    filter_time_length : int, default=25
        Temporal kernel length.
    pool_time_length : int, default=51
        Average-pooling length.
    pool_time_stride : int, default=5
        Average-pooling stride.
    embed_dim : int, default=1024
        Size of the aligned embedding (``proj_dim``).
    activation : type[nn.Module], default=nn.ELU
        Activation of the TSConv.
    drop_prob : float, default=0.5
        Dropout of the TSConv.
    drop_prob_proj : float, default=0.5
        Dropout in the projector's residual branch (``drop_proj``).

    References
    ----------
    .. [li2024atm] Li, D., Wei, C., Li, S., Zou, J., Qin, H., & Liu, Q.
        (2024). Visual Decoding and Reconstruction via EEG Embeddings with
        Guided Diffusion. Advances in Neural Information Processing Systems
        (NeurIPS). https://arxiv.org/abs/2403.07721
    """

    _time_axis = "fixed"  # fixed: value_embedding.weight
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
        d_model: PositiveInt = 250,
        n_heads: PositiveInt = 4,
        n_layers: PositiveInt = 1,
        d_ff: PositiveInt = 256,
        n_subjects: NonNegativeInt = 1,
        transformer_activation: type[nn.Module] = nn.GELU,
        drop_prob_transformer: Probability = 0.25,
        n_filters: PositiveInt = 40,
        filter_time_length: PositiveInt = 25,
        pool_time_length: PositiveInt = 51,
        pool_time_stride: PositiveInt = 5,
        embed_dim: PositiveInt = 1024,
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

        check_bounds(n_heads=n_heads, d_model=d_model)
        # The TSConv reads d_model positions; its first token needs
        # filter_time_length + pool_time_length - 1 of them.
        receptive_field = filter_time_length + pool_time_length - 1
        check_bounds(receptive_field=receptive_field, d_model=d_model)

        self.n_subjects = n_subjects
        self.embed_dim = embed_dim
        # Same formula as NICE, on the d_model axis:
        # (d_model - filter_time_length - pool_time_length + 1) // stride + 1.
        n_steps = (d_model - receptive_field) // pool_time_stride + 1

        # (batch, n_chans, n_times) -> (batch, n_chans, d_model)
        self.value_embedding = nn.Linear(self.n_times, d_model)
        # (batch, n_chans, d_model) -> (batch, n_chans, d_model)
        self.position_embedding = SinusoidalPositionalEncoding(self.n_chans, d_model)
        # n_subjects=0 gives an empty table: every sample uses the shared token.
        self.subject_embedding = nn.Embedding(n_subjects, d_model)
        self.shared_subject_token = nn.Parameter(torch.randn(1, d_model))
        self.embedding_dropout = nn.Dropout(drop_prob_transformer)
        # The reference floors the head width: 250 // 4 = 62.
        head_dim = d_model // n_heads
        self.encoder = nn.Sequential(
            *[
                # (batch, 1 + n_chans, d_model) -> (batch, 1 + n_chans, d_model)
                PostNormTransformerBlock(
                    d_model,
                    MultiHeadAttention(
                        d_model,
                        n_heads,
                        dropout=drop_prob_transformer,
                        head_dim=head_dim,
                    ),
                    FeedForwardBlock(
                        d_model,
                        1,
                        drop_prob_transformer,
                        transformer_activation,
                        hidden_features=d_ff,
                    ),
                    drop_prob_transformer,
                )
                for _ in range(n_layers)
            ],
            nn.LayerNorm(d_model),  # (batch, 1 + n_chans, d_model)
        )

        self.add_kernel_dim = Rearrange("batch chans time -> batch 1 chans time")
        self.tsconv = nn.Sequential(
            # (batch, 1, n_chans, d_model)
            # -> (batch, n_filters, n_chans, d_model - filter_time_length + 1)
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

    def _init_parameters(self) -> None:
        """Model-specific initialization (see ``reset_parameters``); the
        constructor draws the token as it builds it."""
        nn.init.normal_(self.shared_subject_token)

    def forward(
        self,
        x: Tensor,
        subject_ids: Optional[Tensor] = None,
        return_features: bool = False,
    ) -> Union[Tensor, Dict[str, Optional[Tensor]]]:
        """Encode ``x`` of shape (batch, n_chans, n_times).

        Returns logits ``(batch, n_outputs)``. ``return_features=True`` returns
        ``"features"`` (the aligned embedding, ``(batch, embed_dim)``),
        ``"cls_token"`` (None), and ``"tokens"``
        ``(batch, n_chans, d_model)``: the channel tokens after the
        transformer, without the subject token.

        ``subject_ids`` is an optional ``(batch,)`` integer tensor. Ids in
        ``[0, n_subjects)`` select their learned token; ``None``, other ids, and
        every id when ``n_subjects=0`` use the shared token.
        """
        # (batch, n_chans, n_times) -> (batch, n_chans, d_model)
        x = self.value_embedding(x)
        # (batch, n_chans, d_model) + channel-index encoding
        x = self.position_embedding(x)
        if subject_ids is None or self.n_subjects == 0:
            # (1, d_model) -> (batch, 1, d_model)
            subject_token = self.shared_subject_token.expand(x.shape[0], 1, -1)
        else:
            known = (subject_ids >= 0) & (subject_ids < self.n_subjects)  # (batch,)
            # (batch,) -> (batch, d_model); out-of-range ids are replaced below
            learned = self.subject_embedding(subject_ids.clamp(0, self.n_subjects - 1))
            # (batch, d_model) -> (batch, 1, d_model)
            subject_token = torch.where(
                known.unsqueeze(-1), learned, self.shared_subject_token
            ).unsqueeze(1)
        # (batch, n_chans, d_model) -> (batch, 1 + n_chans, d_model)
        x = torch.cat([subject_token, x], dim=1)
        x = self.embedding_dropout(x)  # (batch, 1 + n_chans, d_model)
        # (batch, 1 + n_chans, d_model) -> (batch, 1 + n_chans, d_model)
        x = self.encoder(x)
        # Drop the subject token: (batch, n_chans, d_model)
        tokens = x[:, 1:]
        # (batch, n_chans, d_model) -> (batch, 1, n_chans, d_model)
        x = self.add_kernel_dim(tokens)
        # (batch, 1, n_chans, d_model) -> (batch, n_filters, 1, n_steps)
        x = self.tsconv(x)
        # (batch, n_filters, 1, n_steps) -> (batch, n_filters, 1, n_steps)
        x = self.projection(x)
        # (batch, n_filters, 1, n_steps) -> (batch, n_steps * n_filters)
        x = self.flatten(x)
        # (batch, n_steps * n_filters) -> (batch, embed_dim)
        features = self.projector(x)
        if return_features:
            out: Dict[str, Optional[Tensor]] = {
                "features": features,
                "cls_token": None,
                "tokens": tokens,
            }
            return out
        # (batch, embed_dim) -> (batch, n_outputs)
        return self.final_layer(features)
