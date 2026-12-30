# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#          Anton Soloviev <anton@praviel.com>
#
# License: BSD (3-clause)

import copy
from typing import Dict, Optional, Union

import numpy as np
import torch
from einops.layers.torch import Rearrange
from pydantic import PositiveInt
from torch import nn

from braindecode.functional import init_weights_
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Probability, Sizes, check_same_length
from braindecode.modules.channels import ChannelLayer

# The 20 channels used to pre-train BENDR, in the order expected by the
# `braindecode/braindecode-bendr` checkpoint. The first 19 entries are the
# EEG channels taken verbatim from `dn3.transforms.instance.To1020.EEG_20_div`
# (https://github.com/SPOClab-ca/dn3/blob/master/dn3/transforms/instance.py).
# Their positions come from MNE's ``standard_1005`` montage in the head
# frame, as ``raw.set_montage`` gives them (T5/T6 are legacy names that
# share positions with P7/P8 there).
#
# The 20th entry is ``SCALE``, a relative-amplitude statistic (not an
# electrode) appended by ``To1020(include_scale_ch=True)`` during
# pre-training. Since it has no physical position, the ``loc`` below is
# the centroid of the 19 EEG positions — purely a placeholder for the
# spline that ``channel_strategy="native"`` applies to other montages.
# Any other ``channel_strategy`` leaves SCALE at zero unless the input has it. It is NOT the SCALE the pre-training pipeline computes
# (which is an RMS-like amplitude via ``dn3.MappingDeep1010``); users
# who need a faithful SCALE must compute it themselves and feed 20
# channels to :class:`BENDR` directly.
_BENDR_TARGET_CHS_TUPLES: list[tuple[str, tuple[float, float, float]]] = [
    ("FP1", (-0.0309026, +0.1145852, +0.0278666)),  # standard_1005
    ("FP2", (+0.0284095, +0.1153463, +0.0277213)),  # standard_1005
    ("F7", (-0.0718766, +0.0731035, +0.0257905)),  # standard_1005
    ("F3", (-0.0518090, +0.0866879, +0.0787141)),  # standard_1005
    ("FZ", (-0.0012293, +0.0932745, +0.1026393)),  # standard_1005
    ("F4", (+0.0502743, +0.0874384, +0.0772707)),  # standard_1005
    ("F8", (+0.0714353, +0.0745051, +0.0251010)),  # standard_1005
    ("T7", (-0.0859821, +0.0148716, +0.0311734)),  # standard_1005
    ("C3", (-0.0671487, +0.0233582, +0.1045107)),  # standard_1005
    ("CZ", (-0.0013741, +0.0276171, +0.1401995)),  # standard_1005
    ("C4", (+0.0653289, +0.0235731, +0.1036924)),  # standard_1005
    ("T8", (+0.0832614, +0.0152582, +0.0309730)),  # standard_1005
    ("T5", (-0.0744580, -0.0421232, +0.0412736)),  # standard_1005 (= P7)
    ("P3", (-0.0550382, -0.0442103, +0.0999090)),  # standard_1005
    ("PZ", (-0.0017095, -0.0452130, +0.1266729)),  # standard_1005
    ("P4", (+0.0536360, -0.0443345, +0.1005160)),  # standard_1005
    ("T6", (+0.0710325, -0.0422600, +0.0411989)),  # standard_1005 (= P8)
    ("O1", (-0.0315736, -0.0805684, +0.0547896)),  # standard_1005
    ("O2", (+0.0276831, -0.0804888, +0.0547341)),  # standard_1005
    (
        "SCALE",
        (-0.0011601, +0.0194958, +0.0681445),
    ),  # centroid of the 19 EEG positions (placeholder; see comment above)
]

BENDR_TARGET_CHS_INFO: list[dict] = [
    {"ch_name": ch, "kind": "eeg", "loc": np.asarray(loc, dtype=float)}
    for ch, loc in _BENDR_TARGET_CHS_TUPLES
]
BENDR_CHANNEL_ORDER: list[str] = [ch for ch, _ in _BENDR_TARGET_CHS_TUPLES]


class BENDR(EEGModuleMixin, nn.Module):
    r"""BENDR (BErt-inspired Neural Data Representations) from Kostas et al (2021) [bendr]_.

    :bdg-success:`Convolution` :bdg-danger:`Foundation Model`

    :Application: General
    :Modality: EEG
    :Task: Prediction, Embedding
    :Sampling rate: 250 Hz
    :Example: ``BENDR(n_chans=22, n_outputs=4, n_times=1000)``

    .. figure:: https://www.frontiersin.org/files/Articles/653659/fnhum-15-653659-HTML/image_m/fnhum-15-653659-g001.jpg
        :align: center
        :alt: BENDR Architecture
        :width: 1000px

    The **BENDR** architecture adapts techniques used for language modeling (LM) toward the
    development of encephalography modeling (EM) [bendr]_. It utilizes a self-supervised
    training objective to learn compressed representations of raw EEG signals [bendr]_. The
    model is capable of modeling completely novel raw EEG sequences recorded with differing
    hardware and subjects, aiming for transferable performance across a variety of downstream
    BCI and EEG classification tasks [bendr]_.

    .. rubric:: Architectural Overview

    BENDR is adapted from wav2vec 2.0 [wav2vec2]_ and is composed of two main stages: a
    feature extractor (Convolutional stage) that produces BErt-inspired Neural Data
    Representations (BENDR), followed by a transformer encoder (Contextualizer) [bendr]_.

    .. rubric:: Macro Components

    - `BENDR.encoder` **(Convolutional Stage/Feature Extractor)**
        - *Operations.* A stack of six short-receptive field 1D convolutions [bendr]_. Each
          block consists of 1D convolution, GroupNorm, and GELU activation.
        - *Role.* Takes raw data :math:`X_{raw}` and dramatically downsamples it to a new
          sequence of vectors (BENDR) [bendr]_. Each resulting vector has a length of 512.
    - `BENDR.contextualizer` **(Transformer Encoder)**
        - *Operations.* A transformer encoder that uses layered, multi-head self-attention
          [bendr]_. It employs T-Fixup weight initialization [tfixup]_ and uses 8 layers
          and 8 heads.
        - *Role.* Maps the sequence of BENDR vectors to a contextualized sequence. The
          classifier reads its last position, as the authors' code does; the paper
          describes the output of the fixed start token [bendr]_.
    - `Contextualizer.position_encoder` **(Positional Encoding)**
        - *Operations.* An additive (grouped) convolution layer with a receptive field of 25
          and 16 groups [bendr]_.
        - *Role.* Encodes position information before the input enters the transformer.

    .. rubric:: How the information is encoded temporally, spatially, and spectrally

    * **Temporal.**
      The convolutional encoder uses a stack of blocks where the stride matches the receptive
      field (e.g., 3 for the first block, 2 for subsequent blocks) [bendr]_. This process
      downsamples the raw data by a factor of 96, resulting in an effective sampling frequency
      of approximately 2.67 Hz.
    * **Spatial.**
      To maintain simplicity and reduce complexity, the convolutional stage uses **1D
      convolutions** and elects not to mix EEG channels across the first stage [bendr]_. The
      input includes 20 channels (19 EEG channels and one relative amplitude channel).
    * **Spectral.**
      The convolution operations implicitly extract features from the raw EEG signal [bendr]_.
      The representations (BENDR) are derived from the raw waveform using convolutional
      operations followed by sequence modeling [wav2vec2]_.

    .. rubric:: Additional Mechanisms

    - **Self-Supervision (Pre-training).** Uses a masked sequence learning approach (adapted
      from wav2vec 2.0 [wav2vec2]_) where contiguous spans of BENDR sequences are masked, and
      the model attempts to reconstruct the original underlying encoded vector based on the
      transformer output and a set of negative distractors [bendr]_.
    - **Regularization.** LayerDrop [layerdrop]_ and Dropout (at probabilities 0.01 and 0.15,
      respectively) are used during pre-training [bendr]_. The implementation also uses T-Fixup
      scaling for parameter initialization [tfixup]_.
    - **Input Conditioning.** A fixed token (a vector filled with the value **-5**) is
      prepended to the BENDR sequence before input to the transformer, serving as the aggregate
      representation token [bendr]_.

    .. important::
       **Pre-trained Weights Available**

       This model has pre-trained weights available on the Hugging Face Hub.
       You can load them using:

       .. code-block:: python

           from braindecode.models import BENDR

           # Load pre-trained model from Hugging Face Hub
           # you can specify `n_outputs` for your downstream task
           model = BENDR.from_pretrained("braindecode/braindecode-bendr", n_outputs=2)

       To push your own trained model to the Hub:

       .. code-block:: python

           # After training your model
           model.push_to_hub(
               repo_id="username/my-bendr-model", commit_message="Upload trained BENDR model"
           )

       Requires installing ``braindecode[hub]`` for Hub integration.

    Notes
    -----
    * The full BENDR architecture contains a large number of parameters; configuration (1)
      involved training over **one billion parameters** [bendr]_.
    * Randomly initialized full BENDR architecture was generally ineffective at solving
      downstream tasks without prior self-supervised training [bendr]_.
    * The pre-training task (contrastive predictive coding via masking) is generalizable,
      exhibiting strong uniformity of performance across novel subjects, hardware, and
      tasks [bendr]_.

    .. warning::

        **Important:** To utilize the full potential of BENDR, the model requires
        **self-supervised pre-training** on large, unlabeled EEG datasets (like TUEG) followed
        by subsequent fine-tuning on the specific downstream classification task [bendr]_.

    References
    ----------
    .. [bendr] Kostas, D., Aroca-Ouellette, S., & Rudzicz, F. (2021).
       BENDR: Using transformers and a contrastive self-supervised learning task to learn from
       massive amounts of EEG data.
       Frontiers in Human Neuroscience, 15, 653659.
       https://doi.org/10.3389/fnhum.2021.653659
    .. [wav2vec2] Baevski, A., Zhou, Y., Mohamed, A., & Auli, M. (2020).
       wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.
       In H. Larochelle, M. Ranzato, R. Hadsell, M. F. Balcan, & H. Lin (Eds),
       Advances in Neural Information Processing Systems (Vol. 33, pp. 12449-12460).
       https://dl.acm.org/doi/10.5555/3495724.3496768
    .. [tfixup] Huang, T. K., Liang, S., Jha, A., & Salakhutdinov, R. (2020).
       Improving Transformer Optimization Through Better Initialization.
       In International Conference on Machine Learning (pp. 4475-4483). PMLR.
       https://dl.acm.org/doi/10.5555/3524938.3525354
    .. [layerdrop] Fan, A., Grave, E., & Joulin, A. (2020).
       Reducing Transformer Depth on Demand with Structured Dropout.
       International Conference on Learning Representations.
       Retrieved from https://openreview.net/forum?id=SylO2yStDr

    .. versionadded:: 1.2

    Parameters
    ----------
    encoder_h : int, default=512
        Hidden size (number of output channels) of the convolutional encoder. This determines
        the dimensionality of the BENDR feature vectors produced by the encoder.
    contextualizer_hidden : int, default=3076
        Hidden size of the feedforward layer within each transformer block. The paper uses
        approximately 2x the transformer dimension (3076 ~ 2 x 1536).
    projection_head : bool, default=False
        If True, adds a projection layer at the end of the encoder to project back to the
        input feature size. This is used during self-supervised pre-training but typically
        disabled during fine-tuning.
    drop_prob : float, default=0.1
        Dropout probability applied throughout the model. The paper recommends 0.15 for
        pre-training and 0.0 for fine-tuning. Default is 0.1 as a compromise.
    layer_drop : float, default=0.0
        Probability of dropping entire transformer layers during training (LayerDrop
        regularization [layerdrop]_). The paper uses 0.01 for pre-training and 0.0 for
        fine-tuning.
    activation : :class:`torch.nn.Module`, default=:class:`torch.nn.GELU`
        Activation function used in the encoder convolutional blocks. The paper uses GELU
        activation throughout.
    transformer_layers : int, default=8
        Number of transformer encoder layers in the contextualizer. The paper uses 8 layers.
    transformer_heads : int, default=8
        Number of attention heads in each transformer layer. The paper uses 8 heads with
        head dimension of 192 (1536 / 8).
    position_encoder_length : int, default=25
        Kernel size for the convolutional positional encoding layer. The paper uses a
        receptive field of 25 with 16 groups.
    enc_width : tuple of int, default=(3, 2, 2, 2, 2, 2)
        Kernel sizes for each of the 6 convolutional blocks in the encoder. Each value
        corresponds to one block.
    enc_downsample : tuple of int, default=(3, 2, 2, 2, 2, 2)
        Stride values for each of the 6 convolutional blocks in the encoder. The total
        downsampling factor is the product of all strides (3 x 2 x 2 x 2 x 2 x 2 = 96).
    start_token : int or float, default=-5
        Value used to fill the start token embedding that is prepended to the BENDR sequence
        before input to the transformer. This token's output is used as the aggregate
        representation for classification.
    final_layer : bool, default=True
        If True, includes a final linear classification layer that maps from encoder_h to
        n_outputs. If False, the model outputs the contextualized features directly.
    encoder_only : bool, default=False
        If True, bypass the contextualizer and use 4-chunk temporal pooling on the encoder
        output instead. This corresponds to the encoder-only configuration described in
        Section 2.4 and Table 2 of Kostas et al. (2021) [bendr]_, which outperformed the
        full model on 4 out of 5 downstream tasks. The encoder output is split into 4 equal
        temporal chunks, each chunk is mean-pooled, and the results are concatenated to
        produce a feature vector of size ``encoder_h * 4`` (2048-dim with default settings).
        The contextualizer is still created (to allow loading pretrained weights) but is not
        used in the forward pass. Requires input length of at least
        ``4 * product(enc_downsample)`` samples (384 with default downsampling of 96x).
    """

    _time_axis = "free"
    _channel_axis = (
        "fixed"  # fixed: encoder.conv_blocks.0.0.parametrizations.weight.original1
    )

    _channel_target = BENDR_CHANNEL_ORDER

    def __init__(
        self,
        # Signal related parameters
        n_chans: int | None = None,
        n_outputs: int | None = None,
        n_times: int | None = None,
        chs_info: list[dict] | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        # Model parameters
        encoder_h: PositiveInt = 512,  # Hidden size of the encoder convolutional layers
        contextualizer_hidden: PositiveInt = 3076,  # Feedforward hidden size in transformer
        projection_head: bool = False,  # Whether encoder should project back to input feature size (unused in original fine-tuning)
        drop_prob: Probability = 0.1,  # General dropout probability (paper: 0.15 for pretraining, 0.0 for fine-tuning)
        layer_drop: Probability = 0.0,  # Probability of dropping transformer layers during training (paper: 0.01 for pretraining)
        activation: type[nn.Module] = nn.GELU,  # Activation function
        # Transformer specific parameters
        transformer_layers: PositiveInt = 8,
        transformer_heads: PositiveInt = 8,
        position_encoder_length: PositiveInt = 25,  # Kernel size for positional encoding conv
        enc_width: Sizes = (3, 2, 2, 2, 2, 2),
        enc_downsample: Sizes = (3, 2, 2, 2, 2, 2),
        start_token: float = -5,  # Value for start token embedding
        final_layer: bool = True,  # Whether to include the final linear layer
        encoder_only: bool = False,  # If True, bypass contextualizer and use 4-chunk pooling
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

        # Keep these parameters if needed later, otherwise they are captured by the mixin
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq

        # No chs_info (incl. from_pretrained) or the canonical order: no
        # tokenizer, so released checkpoints stay bit-identical. Any other
        # montage is projected onto the 20 canonical channels.
        _chs_info = self._signal_param("chs_info")
        self.channel_tokenizer = None
        backbone_n_chans = self.n_chans
        if _chs_info is not None:
            user_names = [ch["ch_name"] for ch in _chs_info]  # type: ignore[index]
            canonical = BENDR_CHANNEL_ORDER
            if [n.lower() for n in user_names] != [n.lower() for n in canonical]:
                self.channel_tokenizer = ChannelLayer(
                    BENDR_TARGET_CHS_INFO, "spline", _chs_info, reg=0.0
                )
                backbone_n_chans = len(BENDR_TARGET_CHS_INFO)

        self.encoder_h = encoder_h
        self.contextualizer_hidden = contextualizer_hidden
        self.include_final_layer = final_layer
        self.encoder_only = encoder_only

        self.encoder = _ConvEncoderBENDR(
            in_features=backbone_n_chans,
            encoder_h=encoder_h,
            dropout=drop_prob,
            projection_head=projection_head,
            enc_width=enc_width,
            enc_downsample=enc_downsample,
            activation=activation,
        )

        self.contextualizer = _BENDRContextualizer(
            in_features=self.encoder.encoder_h,  # Use the output feature size of the encoder
            hidden_feedforward=contextualizer_hidden,
            heads=transformer_heads,
            layers=transformer_layers,
            dropout=drop_prob,  # Use general dropout probability
            activation=activation,
            position_encoder=position_encoder_length,  # Pass position encoder kernel size
            layer_drop=layer_drop,
            start_token=start_token,  # Keep fixed start token value
        )
        # encoder_only → 4-chunk pooling produces encoder_h*4 features
        # full model → start token produces encoder_h features
        if self.encoder_only:
            in_features = encoder_h * 4
        else:
            in_features = encoder_h

        self._head_in_features = in_features
        self.final_layer = None
        if self.include_final_layer:
            self._build_head(self.n_outputs)
        self._min_n_times = 1

    def _build_head(self, n_outputs):
        linear = nn.Linear(in_features=self._head_in_features, out_features=n_outputs)
        self.final_layer = nn.utils.parametrizations.weight_norm(
            linear, name="weight", dim=1
        )

    def reset_head(self, n_outputs: int) -> None:
        self.include_final_layer = True
        self._update_init_kwargs(final_layer=True)
        self._build_head(n_outputs)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        if self.channel_tokenizer is not None:
            x = self.channel_tokenizer(x)[0]
        encoded = self.encoder(x)
        # encoded: [batch_size, encoder_h, n_encoded_times]

        if self.encoder_only:
            # 4-chunk temporal pooling (Kostas et al. 2021, Section 2.4)
            n_time = encoded.shape[2]
            if n_time < 4:
                raise RuntimeError(
                    f"Encoder output has {n_time} time steps, which is too few "
                    f"for 4-chunk pooling (need at least 4). Increase input length."
                )
            # Use tensor_split for uneven chunks so no frames are dropped
            chunks = torch.tensor_split(encoded, 4, dim=2)
            feature = torch.cat([c.mean(dim=2) for c in chunks], dim=1)
            # feature: [batch_size, encoder_h * 4]
        else:
            context = self.contextualizer(encoded)
            # context: [batch_size, encoder_h, n_encoded_times + 1] (due to start token)

            # Read the last position, as the reference's BENDRClassification does. The
            # paper describes the start token (index 0), but with the released weights
            # that output hardly depends on the input (#1495).
            feature = context[:, :, -1]
            # feature: [batch_size, encoder_h]

        if return_features:
            out: Dict[str, Optional[torch.Tensor]] = {
                "features": feature,
                "cls_token": None,
            }
            return out

        if self.final_layer is not None:
            feature = self.final_layer(feature)
            # feature: [batch_size, n_outputs]

        return feature


class _ConvEncoderBENDR(nn.Module):
    def __init__(
        self,
        in_features,
        encoder_h=512,
        enc_width=(3, 2, 2, 2, 2, 2),
        dropout=0.0,
        projection_head=False,
        enc_downsample=(3, 2, 2, 2, 2, 2),
        activation=nn.GELU,
    ):
        super().__init__()
        self.encoder_h = encoder_h
        self.in_features = in_features

        if not isinstance(enc_width, (list, tuple)):
            enc_width = [enc_width]
        if not isinstance(enc_downsample, (list, tuple)):
            enc_downsample = [enc_downsample]
        check_same_length(enc_width=enc_width, enc_downsample=enc_downsample)

        # Centerable convolutions make life simpler
        enc_width = [
            e if e % 2 != 0 else e + 1 for e in enc_width
        ]  # Ensure odd kernel size
        self._downsampling = enc_downsample
        self._width = enc_width

        current_in_features = in_features
        self.encoder = nn.Sequential()
        for i, (width, downsample) in enumerate(zip(enc_width, enc_downsample)):
            self.encoder.add_module(
                "Encoder_{}".format(i),
                nn.Sequential(
                    nn.Conv1d(
                        current_in_features,
                        encoder_h,
                        width,
                        stride=downsample,
                        padding=width
                        // 2,  # Correct padding for 'same' output length before stride
                    ),
                    # channel-wise dropout (matches paper specification), on
                    # (batch, channels, times) activations
                    nn.Dropout1d(dropout),
                    nn.GroupNorm(
                        encoder_h // 2, encoder_h
                    ),  # Consider making num_groups configurable or ensure encoder_h is divisible by 2
                    activation(),
                ),
            )
            current_in_features = encoder_h
        if projection_head:
            self.encoder.add_module(
                "projection_head",
                nn.Conv1d(encoder_h, encoder_h, 1),
            )

    def forward(self, x):
        return self.encoder(x)


class _TFixupEncoderLayer(nn.TransformerEncoderLayer):
    """Post-norm layer without the fast path (never taken: ``batch_first=False``),
    which reads ``norm1.weight``, an Identity under T-Fixup, and cannot be scripted."""

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        x = self.norm1(
            src + self._sa_block(src, src_mask, src_key_padding_mask, is_causal)
        )
        return self.norm2(x + self._ff_block(x))


class _BENDRContextualizer(nn.Module):
    r"""Transformer-based contextualizer for BENDR."""

    def __init__(
        self,
        in_features,
        hidden_feedforward=3076,
        heads=8,
        layers=8,
        dropout=0.1,  # Default dropout
        activation=nn.GELU,  # Activation for transformer FF layer
        position_encoder=25,  # Kernel size for conv positional encoding
        layer_drop=0.0,  # Probability of dropping a whole layer
        start_token=-5,  # Value for start token embedding
    ):
        super().__init__()
        self.dropout = dropout
        self.layer_drop = layer_drop
        self.start_token = start_token  # Store start token value

        # Paper specification: transformer_dim = 3 * encoder_h (1536 for encoder_h=512)
        self.transformer_dim = 3 * in_features
        self.in_features = in_features
        # --- Positional Encoding --- (Applied before projection)
        self.position_encoder = None
        if position_encoder > 0:
            conv = nn.Conv1d(
                in_features,
                in_features,
                kernel_size=position_encoder,
                padding=position_encoder // 2,
                groups=16,  # Number of groups for depthwise separation
            )
            # T-Fixup positional encoding initialization (paper specification)
            nn.init.normal_(conv.weight, mean=0, std=2 / self.transformer_dim)
            nn.init.constant_(conv.bias, 0)

            conv = nn.utils.parametrizations.weight_norm(conv, name="weight", dim=2)
            self.relative_position = nn.Sequential(conv, activation())

        # --- Input Conditioning --- (Includes projection up to transformer_dim)
        # Rearrange, Norm, Dropout, Project, Rearrange
        self.input_conditioning = nn.Sequential(
            Rearrange(
                "batch channel time -> batch time channel"
            ),  # Batch, Time, Channels
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, self.transformer_dim),  # Project up using Linear
            # nn.Conv1d(in_features, self.transformer_dim, 1), # Alternative: Project up using Conv1d
            Rearrange(
                "batch time channel -> time batch channel"
            ),  # Time, Batch, Channels (Transformer expected format)
        )

        # --- Transformer Encoder Layers ---
        # Paper uses T-Fixup: remove internal LayerNorm layers

        encoder_layer = _TFixupEncoderLayer(
            d_model=self.transformer_dim,  # Use projected dimension
            nhead=heads,
            dim_feedforward=hidden_feedforward,
            dropout=dropout,  # Dropout within transformer layer
            activation=activation(),
            batch_first=False,  # Expects (T, B, C)
            norm_first=False,  # Standard post-norm architecture
        )

        # T-Fixup: Replace internal LayerNorms with Identity
        encoder_layer.norm1 = nn.Identity()
        encoder_layer.norm2 = nn.Identity()

        self.transformer_layers = nn.ModuleList(
            [copy.deepcopy(encoder_layer) for _ in range(layers)]
        )

        # Retained for compatibility with released state dicts. The original
        # contextualizer defines this norm but does not apply it in forward.
        self.norm = nn.LayerNorm(self.transformer_dim).requires_grad_(False)

        # --- Output Layer --- (Project back down to in_features)
        # Paper uses Conv1d with kernel=1 (equivalent to Linear but expects (B,C,T) input)
        self.output_layer = nn.Conv1d(self.transformer_dim, in_features, 1)

        # Initialize parameters with T-Fixup (paper specification)
        self.apply(self._init_bert_params)

    def reset_parameters(self) -> None:
        """Initialize this block's weights (T-Fixup); the constructor
        initializes the positional convolution before its weight norm."""
        if getattr(self, "relative_position", None) is not None:
            conv = self.relative_position[0]
            weight = torch.empty_like(conv.weight)
            nn.init.normal_(weight, mean=0, std=2 / self.transformer_dim)
            with torch.no_grad():
                conv.weight = weight  # through the weight-norm parametrization
            nn.init.constant_(conv.bias, 0)
        self.apply(self._init_bert_params)

    def _init_bert_params(self, module):
        """Initialize linear layers and apply T-Fixup scaling."""
        scale = 0.67 * len(self.transformer_layers) ** (-0.25)

        def xavier_tfixup(weight):
            nn.init.xavier_uniform_(weight.data)
            weight.data = scale * weight.data  # T-Fixup scaling

        init_weights_(module, weights={nn.Linear: xavier_tfixup})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x: [batch_size, in_features, seq_len]

        # Apply relative positional encoding
        if hasattr(self, "relative_position"):
            pos_enc = self.relative_position(x)
            x = x + pos_enc

        # Apply input conditioning (includes projection up and rearrange)
        x = self.input_conditioning(x)
        # x: [seq_len, batch_size, transformer_dim]

        # Prepend start token
        if self.start_token is not None:
            token_emb = torch.full(
                (1, x.shape[1], x.shape[2]),
                float(self.start_token),
                device=x.device,
                dtype=x.dtype,
            )
            x = torch.cat([token_emb, x], dim=0)
        # x: [seq_len + 1, batch_size, transformer_dim]

        # Apply transformer layers with layer drop
        for layer in self.transformer_layers:
            if not self.training or torch.rand(1) > self.layer_drop:
                x = layer(x)
        # x: [seq_len + 1, batch_size, transformer_dim]

        # Permute to (B, C, T) format for Conv1d output layer
        x = x.permute(1, 2, 0)
        # x: [batch_size, transformer_dim, seq_len + 1]

        # Apply output projection (Conv1d expects B, C, T)
        x = self.output_layer(x)
        # x: [batch_size, in_features, seq_len + 1]

        return x
