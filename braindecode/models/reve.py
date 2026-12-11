"""
REVE (Representation for EEG with versatile embeddings) model.
Authors: Jonathan Lys (jonathan.lys@imt-atlantique.org)
License: BSD 3 clause

ReveMAE and reve_block_masks are derived from reve_eeg
(https://github.com/elouayas/reve_eeg, MIT).
"""

import contextlib
import logging
import math
import warnings
from functools import partial
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.functional import (
    check_ch_mask,
    check_n_chans,
    init_weights_,
    pad_or_crop_to_patches,
    patch_count,
    scaled_dot_product_attention,
)
from braindecode.functional.patches import _check_on_non_divisible
from braindecode.models.base import EEGModuleMixin, deprecated_forward_kwargs
from braindecode.modules.channels import _reve_position_bank, resolve_channel_positions
from braindecode.modules.layers import RMSNorm

logger = logging.getLogger(__name__)


class REVE(EEGModuleMixin, nn.Module):
    r"""
    **R**\ epresentation for **E**\ EG with **V**\ ersatile **E**\ mbeddings (REVE) from El Ouahidi et al. (2025) [reve]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer`

    .. figure:: https://brain-bzh.github.io/reve/static/images/architecture.png
        :align: center
        :alt:  REVE Training pipeline overview
        :width: 1000px

    Foundation models have transformed machine learning by reducing reliance on
    task-specific data and induced biases through large-scale pretraining. While
    successful in language and vision, their adoption in EEG has lagged due to the
    heterogeneity of public datasets, which are collected under varying protocols,
    devices, and electrode configurations. Existing EEG foundation models struggle
    to generalize across these variations, often restricting pretraining to a single
    setup and resulting in suboptimal performance, particularly under linear probing.

    REVE is a pretrained model explicitly designed to generalize across diverse EEG signals. It introduces
    a **4D positional encoding** scheme that enables processing signals of arbitrary length and electrode
    arrangement. Using a masked autoencoding objective, REVE was pretrained on over **60,000 hours** of EEG
    data from **92 datasets** spanning **25,000 subjects**, the largest EEG pretraining effort to date.

    .. rubric:: Channels Invariant Positional Encoding

    Prior EEG foundation models (:class:`~braindecode.models.Labram`, :class:`~braindecode.models.BIOT`) rely on
    fixed positional embeddings, making direct transfer to unseen electrode layouts infeasible. CBraMod uses
    convolution-based positional encoding that requires fine-tuning when adapting to new configurations.
    As noted in the CBraMod paper: *"fixing the pre-trained parameters during training on downstream
    datasets will lead to a very large performance decline."*

    REVE's 4D positional encoding jointly encodes spatial :math:`(x, y, z)` and temporal :math:`(t)` positions
    using Fourier embeddings, enabling true cross-configuration transfer without retraining. The fourier embedding
    have inspiration on brainmodule [brainmodule]_, generalized to 4D for EEG with the channel spatial coordinates
    and temporal patch index.

    .. rubric:: Linear Probing Performance

    A key advantage of REVE is producing useful latent representation without heavy fine-tuning. Under linear
    probing (frozen encoder), REVE achieves state-of-the-art results on downstream EEG tasks.
    This enables practical deployment in low-data scenarios where extensive fine-tuning is not feasible.

    .. rubric:: Architecture

    The model adopts modern Transformer components validated through ablation studies:

    - **Normalization**: RMSNorm outperforms LayerNorm;
    - **Activation**: GEGLU outperforms GELU;
    - **Attention**: Flash Attention via PyTorch's SDPA;
    - **Masking ratio**: 55% optimal for spatio-temporal block masking

    These choices align with best practices from large language models and were empirically validated
    on EEG data.

    .. rubric:: Secondary Loss

    A secondary reconstruction objective using attention pooling across layers prevents over-specialization
    in the final layer. This pooling acts as an information bottleneck, forcing the model to distill key
    information from the entire sequence. Ablations show this loss is crucial for linear probing quality:
    removing it drops average performance in 10% under the frozen evaluation.

    .. rubric:: Macro Components

    - ``REVE.to_patch_embedding`` **Patch Tokenization**

      The EEG signal is split into overlapping patches along the time dimension, generating
      :math:`p = \left\lceil \frac{T - w}{w - o} \right\rceil + 1` patches of size :math:`w`
      with overlap :math:`o`, where :math:`T \geq w` is the signal length: with
      ``on_non_divisible="pad"`` the signal is right zero-padded so the last patch ends
      at its end (a signal shorter than :math:`w` gives one padded patch).
      By default (``on_non_divisible="crop"``, as the reference and braindecode 1.8)
      the trailing samples are dropped:
      :math:`p = \left\lfloor \frac{T - w}{w - o} \right\rfloor + 1`. Each patch is linearly projected to the embedding dimension.

    - ``REVE.fourier4d`` + ``REVE.mlp4d`` **4D Positional Embedding (4DPE)**

      The 4DPE encodes each token's 4D coordinates :math:`(x, y, z, t)` where :math:`(x, y, z)` are the
      3D spatial coordinates from a standardized electrode position bank, and :math:`t` is the temporal
      patch index. The encoding combines:

      1. **Fourier embedding**: Sinusoidal encoding across multiple frequencies for smooth interpolation
         to unseen positions
      2. **MLP embedding**: :class:`~torch.nn.Linear` (4 → embed_dim) → :class:`~torch.nn.GELU` → :class:`~torch.nn.LayerNorm` for learnable refinement

      Both components are summed and normalized. The 4DPE adds negligible computational overhead,
      scaling linearly with the number of tokens.

    - ``REVE.transformer`` **Transformer Encoder**

      Pre-LayerNorm Transformer with multi-head self-attention (:class:`~torch.nn.RMSNorm`), feed-forward networks (GEGLU
      activation), and residual connections. Default configuration: 22 layers, 8 heads, 512 embedding
      dimension (~72M parameters).

    - ``REVE.final_layer`` **Classification Head**

      Two modes (controlled by the ``attention_pooling`` parameter):

      - When ``attention_pooling`` is disabled (e.g., ``None`` or ``False``): flatten all tokens
        → :class:`~torch.nn.LayerNorm` → :class:`~torch.nn.Linear`
      - When ``attention_pooling`` is enabled: attention pooling with a learnable query token
        attending to all encoder outputs

    .. rubric:: Known Limitations

    - **Sparse electrode setups**: Performance degrades with very few channels. On motor imagery,
      accuracy drops from 0.824 (64 channels) to 0.660 (1 channel). For tasks requiring broad
      spatial coverage (e.g., imagined speech), performance with <4 channels approaches chance level.
    - **Demographic bias**: The pretraining corpus aggregates publicly available datasets, most
      originating from North America and Europe, resulting in limited demographic diversity,
      more details about the datasets used for pretraining can be found in the REVE paper [reve]_.

    .. rubric:: Pretrained Weights

    Weights are available on `HuggingFace <https://huggingface.co/collections/brain-bzh/reve>`_,
    but you must agree to the data usage terms before downloading:

    - ``brain-bzh/reve-base``: 72M parameters, 512 embedding dim, 22 layers (~260 A100 GPU hours)
    - ``brain-bzh/reve-large``: ~400M parameters, 1250 embedding dim

    .. important::
       **Pre-trained Weights Available (Registration Required)**

       This model has pre-trained weights available on the Hugging Face Hub.
       **You must first register and agree to the data usage terms on the authors'
       HuggingFace repository before you can access the weights.**
       `Link here <https://huggingface.co/collections/brain-bzh/reve>`_.

       You can load them using:

       .. code-block:: python

           from braindecode.models import REVE

           # Load pre-trained model from Hugging Face Hub
           model = REVE.from_pretrained("brain-bzh/reve-base")

       To push your own trained model to the Hub:

       .. code-block:: python

           # After training your model
           model.push_to_hub(
               repo_id="username/my-reve-model", commit_message="Upload trained REVE model"
           )

       Requires installing ``braindecode[hub]`` for Hub integration.

    .. rubric:: Usage

    .. code-block:: python

        from braindecode.models import REVE

        model = REVE(
            n_outputs=4,  # e.g., 4-class motor imagery
            n_chans=22,
            n_times=1000,  # 5 seconds at 200 Hz
            sfreq=200,
            chs_info=[{"ch_name": "C3"}, {"ch_name": "C4"}, ...],
        )

        # Forward pass: (batch, n_chans, n_times) -> (batch, n_outputs)
        output = model(eeg_data, pos=channel_positions)

    .. warning::

        Input data must be sampled at **200 Hz** to match pretraining. The model applies
        z-score normalization followed by clipping at 15 standard deviations internally
        during pretraining-users should apply similar preprocessing.

    Parameters
    ----------
    embed_dim : int, default=512
        Embedding dimension. Use 512 for REVE-Base, 1250 for REVE-Large.
    depth : int, default=22
        Number of Transformer layers.
    heads : int, default=8
        Number of attention heads.
    head_dim : int, default=64
        Dimension per attention head.
    mlp_dim_ratio : float, default=2.66
        FFN hidden dimension ratio: ``mlp_dim = embed_dim × mlp_dim_ratio``.
    use_geglu : bool, default=True
        Use GEGLU activation (recommended) or standard GELU.
    freqs : int, default=4
        Number of frequencies for Fourier positional embedding.
    patch_size : int, default=200
        Temporal patch size in samples (200 samples = 1 second at 200 Hz).
    patch_overlap : int, default=20
        Overlap between patches in samples.
    on_non_divisible : {"pad", "crop", "error"} or None, default=None
        How the overlapping patches (step ``patch_size - patch_overlap``)
        treat a window they do not tile, i.e. ``(n_times - patch_size) % step
        != 0`` or ``n_times < patch_size``: right zero-pad to the next tiled
        length, crop the trailing samples, or raise. ``None`` crops, as the
        reference implementation (:meth:`torch.Tensor.unfold`) and braindecode
        1.8 did, and warns (``FutureWarning``) when the window is not tiled;
        pass ``"crop"`` or ``"pad"`` explicitly to choose and silence it.
        All three give the same model and output for a tiled window. With the
        default ``patch_size=200`` and ``patch_overlap=20``, ``n_times=1000``
        is not tiled: ``"pad"`` gives 6 patches, ``"crop"`` 5.
    attention_pooling : bool, default=False
        Pooling strategy for aggregating transformer outputs before classification.
        If ``False`` (default), all tokens are flattened into a single vector of size
        ``(n_chans x n_patches x embed_dim)``, which is then passed through LayerNorm
        and a linear classifier. If ``True``, uses attention-based pooling with a
        learnable query token that attends to all encoder outputs, producing a single
        embedding of size ``embed_dim``. Attention pooling is more parameter-efficient
        for long sequences and variable-length inputs.
    montage : str, optional
        Prefix of the bank's montage-specific names: with ``"biosemi128"``,
        ``A1`` reads ``biosemi128_A1`` (near the vertex) instead of the 10-20
        earlobe ``A1``.
    on_missing : {"error", "drop", "nearest"}, default="error"
        Channels of ``chs_info`` the bank does not name; see
        :func:`~braindecode.modules.resolve_channel_positions`. Dropped channels
        are not read when ``forward`` gets no ``pos``.

    References
    ----------
    .. [reve] El Ouahidi, Y., Lys, J., Thölke, P., Farrugia, N., Pasdeloup, B.,
       Gripon, V., Jerbi, K. & Lioi, G. (2025). REVE: A Foundation Model for EEG -
       Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects.
       The Thirty-Ninth Annual Conference on Neural Information Processing Systems.
       https://openreview.net/forum?id=ZeFMtRBy4Z
    .. [brainmodule] Défossez, A., Caucheteux, C., Rapin, J., Kabeli, O., & King, J. R.
       (2023). Decoding speech perception from non-invasive brain recordings. Nature
       Machine Intelligence, 5(10), 1097-1107.

    Notes
    -----
    The position bank maps 10-20/10-10/10-05, BioSemi-128 and EGI HydroCel-129
    electrode names to 3D coordinates, rebuilt from MNE's montages. This enables the
    4D positional encoding to generalize across electrode configurations without
    requiring matched layouts between pretraining and downstream tasks.
    """

    _time_axis = "fixed"  # fixed: final_layer.1.weight is sized by n_times
    _channel_axis = "fixed"  # fixed: final_layer.1.weight is sized by n_chans

    # Constant, so TorchScript compiles only the head in use (``cls_query_token``
    # exists only with attention pooling).
    __constants__ = ["use_attention_pooling"]
    # Typed for TorchScript: ``None`` unless on_missing="drop" removed channels.
    channel_index: Optional[torch.Tensor]

    # Configs and checkpoints saved before ``on_non_divisible`` existed cropped.
    _legacy_on_non_divisible = "crop"

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        # REVE specific parameters
        embed_dim: int = 512,
        depth: int = 22,
        heads: int = 8,
        head_dim: int = 64,
        mlp_dim_ratio: float = 2.66,
        use_geglu: bool = True,
        freqs: int = 4,
        patch_size: int = 200,
        patch_overlap: int = 20,
        attention_pooling: bool = False,
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
        on_non_divisible: Optional[str] = None,
        montage: Optional[str] = None,
        on_missing: str = "error",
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

        self.embed_dim = embed_dim
        self.freqs = freqs
        self.patch_size = patch_size
        self.patch_overlap = patch_overlap
        if patch_overlap >= patch_size:
            raise ValueError(
                f"patch_overlap ({patch_overlap}) must be smaller than patch_size "
                f"({patch_size}): the patch step would not be positive."
            )
        # Unset: crop, as braindecode 1.8 and the reference did, so code written
        # for 1.8 keeps its patch count, head size and outputs.
        default_mode = on_non_divisible is None
        mode = "crop" if on_non_divisible is None else on_non_divisible
        _check_on_non_divisible(mode)
        self.on_non_divisible = mode
        known_n_times = self._signal_param("n_times")
        if known_n_times is not None:
            step = patch_size - patch_overlap
            # Raises for "crop" below one patch and for "error" on an untiled window.
            patch_count(known_n_times, patch_size, mode, step)
            untiled = known_n_times < patch_size or (known_n_times - patch_size) % step
            if default_mode and untiled:
                warnings.warn(
                    f"REVE's patches do not tile {known_n_times} samples: the "
                    "trailing samples are cropped, as in braindecode 1.8. Pass "
                    "on_non_divisible='pad' to zero-pad the window instead, or "
                    "on_non_divisible='crop' to keep cropping without this warning.",
                    FutureWarning,
                    stacklevel=2,
                )
            if mode == "pad" and untiled:
                warnings.warn(
                    f"REVE's patches do not tile {known_n_times} samples: the input "
                    "will be padded.",
                    UserWarning,
                    stacklevel=2,
                )
        self.depth = depth
        self.heads = heads
        self.head_dim = head_dim
        self.mlp_dim_ratio = mlp_dim_ratio
        self.use_geglu = use_geglu

        self.use_attention_pooling = attention_pooling
        self.montage = montage
        self.on_missing = on_missing

        self._position_bank = RevePositionBank()
        default_pos = None  # (n_kept, 3) positions of the chs_info montage
        channel_index = None  # input channels kept by on_missing (None: all)
        self._n_pos_chans: Optional[int] = None
        if self._chs_info is not None:
            pos, kept = resolve_channel_positions(
                self._chs_info,
                _reve_position_bank(),
                montage,
                on_missing,
            )
            default_pos = torch.as_tensor(pos, dtype=torch.float32)
            self._n_pos_chans = len(kept)
            if len(kept) < len(self._chs_info):
                channel_index = torch.as_tensor(kept)
        # Buffers, so that .to() moves them; not saved, as they are not weights.
        self.register_buffer("channel_index", channel_index, persistent=False)
        self.register_buffer("default_pos", default_pos, persistent=False)

        self.to_patch_embedding = nn.Sequential(
            nn.Linear(in_features=self.patch_size, out_features=self.embed_dim)
        )

        self.fourier4d = FourierEmb4D(self.embed_dim, freqs=self.freqs)

        self.mlp4d = nn.Sequential(
            nn.Linear(4, self.embed_dim, bias=False),
            nn.GELU(),
            nn.LayerNorm(self.embed_dim),
        )

        self.ln = nn.LayerNorm(self.embed_dim)  # 4DPE module layernorm

        self.transformer = TransformerBackbone(
            dim=self.embed_dim,
            depth=self.depth,
            heads=self.heads,
            head_dim=self.head_dim,
            mlp_dim=int(self.embed_dim * self.mlp_dim_ratio),
            geglu=self.use_geglu,
        )

        self._build_head(self.n_outputs)

        if self.use_attention_pooling:
            self.cls_query_token = nn.Parameter(torch.randn(1, 1, self.embed_dim))
        self._n_times_step = self.patch_size - self.patch_overlap
        self._n_times_offset = self.patch_size
        self._snaps_in_prepare_inputs = False
        self._min_n_times = 1 if self.on_non_divisible == "pad" else self.patch_size
        if self.use_attention_pooling:
            self._time_axis = "free"

    def _accepts_any_n_chans(self, args: tuple, kwargs: dict) -> bool:
        if super()._accepts_any_n_chans(args, kwargs):
            return True
        pos = self._call_arg(args, kwargs, "pos")
        return pos is not None and self._accepts_any_n_times(args, kwargs)

    def _accepts_any_n_times(self, args: tuple, kwargs: dict) -> bool:
        ret_out = self._call_arg(args, kwargs, "return_output", False)
        ret_feat = self._call_arg(args, kwargs, "return_features", False)
        return bool(self.use_attention_pooling or ret_out or ret_feat)

    def _get_flattened_output_dim(self) -> int:
        """Helper function to compute the flattened output dimension after the transformer."""

        if self.use_attention_pooling:
            return self.embed_dim

        # The count forward produces (padded patch included with "pad").
        n_patches = patch_count(
            self.n_times,
            self.patch_size,
            self.on_non_divisible,
            self.patch_size - self.patch_overlap,
        )

        n_chans = self.n_chans if self._n_pos_chans is None else self._n_pos_chans
        flat_dim = n_chans * n_patches * self.embed_dim
        return flat_dim

    def _build_head(self, n_outputs):
        if self.use_attention_pooling:
            self.final_layer = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, n_outputs),
            )
        else:
            final_dim = self._get_flattened_output_dim()
            self.final_layer = nn.Sequential(
                nn.Flatten(),
                nn.LayerNorm(final_dim),
                nn.Linear(final_dim, n_outputs),
            )

    def reset_head(self, n_outputs: int) -> None:
        self._n_outputs = n_outputs
        self._update_init_kwargs(n_outputs=n_outputs)
        self._build_head(n_outputs)

    def get_positions(self, channel_names: list[str]) -> torch.Tensor:
        """Fetch channel positions from the position bank.

        Parameters
        ----------
        channel_names : list[str]
            List of channel names for which to fetch positions.

        Returns
        -------
        torch.Tensor
            Tensor of shape (num_channels, 3) containing the (x, y, z) positions of the channels.
        """

        return self._position_bank.forward(channel_names)

    @deprecated_forward_kwargs(eeg="x")
    def forward(
        self,
        x: torch.Tensor,
        pos: Optional[torch.Tensor] = None,
        return_output: bool = False,
        return_features: bool = False,
        ch_mask: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, List[torch.Tensor], Dict[str, Optional[torch.Tensor]]]:
        """
        Forward pass of the model.

        Goes through the following steps:
        1. Patch extraction from the EEG signal.
        2. 4D positional embedding computation.
        3. Transformer encoding.
        4. Final layer processing (if `return_output` is False).

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape (batch_size, channels, sequence_length).
        pos : torch.Tensor
            Position tensor of shape (batch_size, channels, 3) representing (x, y, z) coordinates.
            If omitted, the positions resolved from ``chs_info`` are used (and only
            the kept channels are read when ``on_missing="drop"`` removed some).
        return_output : bool, optional
            If True, returns the output from the transformer directly, zero for the
            tokens of padded channels.
            If False, applies the final layer and returns the processed output. Default is False.
        return_features : bool, optional
            If True, returns a dict ``{"features": Tensor, "cls_token": None,
            "tokens": Tensor}`` with the encoder tokens before the final layer,
            ``(batch, n_chans, n_patches, embed_dim)`` in both, zero for padded
            channels. Default is False.
        ch_mask : torch.Tensor, optional
            ``(batch, n_chans)`` mask of real channels, see
            :func:`~braindecode.functional.check_ch_mask`. Padded channels affect no
            pooled output; their positions only need to be finite (e.g. 0). The
            classification head needs ``attention_pooling=True``.

        Returns
        -------
        torch.Tensor or list[torch.Tensor] or dict
            Default: ``torch.Tensor`` after the final layer.
            If ``return_output=True``: ``list[torch.Tensor]`` from transformer layers.
            If ``return_features=True``: ``dict`` with ``"features"`` and ``"cls_token"`` keys.
        """

        if return_output and return_features:
            raise ValueError(
                "return_output and return_features are mutually exclusive."
            )

        mask = check_ch_mask(ch_mask, x)
        if (
            mask is not None
            and not self.use_attention_pooling
            and not (return_output or return_features)
        ):
            raise ValueError(
                "ch_mask needs attention_pooling=True: the flattened head is tied "
                "to the channels."
            )
        if pos is None and self.default_pos is not None:  # the chs_info montage
            check_n_chans(
                x,
                self.n_chans,
                "REVE",
                "pass pos for these channels, or use a channel_strategy.",
            )
        elif pos is not None and not (
            self.use_attention_pooling or return_output or return_features
        ):
            head_channels = self._n_pos_chans
            check_n_chans(
                x,
                self.n_chans if head_channels is None else head_channels,
                "REVE",
                "use attention_pooling=True or return_features=True for another montage.",
            )
        channel_index = self.channel_index
        if pos is None and channel_index is not None:
            x = x.index_select(1, channel_index.to(x.device))
            if mask is not None:
                # A sample whose real channels were all dropped has none left.
                mask = check_ch_mask(
                    mask.index_select(1, channel_index.to(x.device)), x
                )
        if mask is not None:
            # Padding may hold NaN, which the patch embedding would spread.
            x = x.masked_fill(~mask[:, :, None], 0.0)
        step = self.patch_size - self.patch_overlap
        # Right zero-pad (or crop) so the overlapping patches tile the window;
        # a tiled window is passed through untouched.
        x = pad_or_crop_to_patches(x, self.patch_size, self.on_non_divisible, step)
        patches = x.unfold(dimension=2, size=self.patch_size, step=step)
        batch_size, channel, n_patches, _ = patches.shape

        if pos is None:
            if self.default_pos is None:
                raise ValueError(
                    "No positions provided and no default positions available. Please provide channel positions."
                )
            # One copy for the whole batch: the embedding below broadcasts.
            pos = self.default_pos.unsqueeze(0).to(x.device)
        token_mask: Optional[torch.Tensor] = None
        attn_mask: Optional[torch.Tensor] = None
        if mask is not None:
            pos = pos.masked_fill(~mask[:, :, None], 0.0)
            # Tokens are (channel, patch), channel outermost.
            token_mask = mask.repeat_interleave(n_patches, dim=1)
            attn_mask = token_mask[:, None, None, :]

        pos = FourierEmb4D.add_time_patch(pos, n_patches)
        # Positions stay in float32 for the Fourier features; the embedding
        # follows the signal's dtype.
        pos_embed = self.ln(
            self.fourier4d(pos).to(x.dtype) + self.mlp4d(pos.to(x.dtype))
        )

        # Patch embedding: (batch, channels, n_patches, patch_size) -> (batch, channels, n_patches, embed_dim)
        patch_embeddings = self.to_patch_embedding(patches)

        # Flatten spatial and temporal dimensions into a single sequence dimension
        # (batch, channels, n_patches, embed_dim) -> (batch, channels * n_patches, embed_dim)
        # This creates a sequence of tokens where each token represents one patch from one channel
        x = patch_embeddings.flatten(1, 2) + pos_embed
        encoded = self.transformer(x, return_output, attn_mask)

        if not isinstance(encoded, torch.Tensor):  # return_output: one per layer
            if token_mask is not None:
                encoded = [h.masked_fill(~token_mask[:, :, None], 0.0) for h in encoded]
            return encoded

        # Reshape back from flattened sequence to separate channel and temporal dimensions
        # (batch, channels * n_patches, embed_dim) -> (batch, channels, n_patches, embed_dim)
        # This recovers the spatio-temporal structure for downstream processing
        x = encoded.reshape(batch_size, channel, n_patches, self.embed_dim)
        if mask is not None:
            x = x.masked_fill(~mask[:, :, None, None], 0.0)

        if return_features:
            out: Dict[str, Optional[torch.Tensor]] = {
                "features": x,
                "cls_token": None,
                "tokens": x,
            }
            return out

        if self.use_attention_pooling:
            x = self._attention_pooling(x, token_mask)

        x = self.final_layer(x)
        return x

    def _attention_pooling(
        self, x: torch.Tensor, token_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Apply attention pooling on the sequence dimension of x.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, S, E), where B is the batch size,
            C is the number of channels, S is the sequence length,
            and E is the embedding dimension. Typically the output from the transformer.
        token_mask : torch.Tensor, optional
            ``(B, C*S)`` boolean mask of the tokens that take part, ``True`` for
            real ones.

        Returns
        -------
        torch.Tensor
            Output tensor of shape (B, E) after attention pooling.
        """

        batch_size, n_channels, seq_len, embed_dim = x.shape
        # Flatten channel and sequence dimensions for attention pooling
        # (batch, channels, seq_len, embed_dim) -> (batch, channels * seq_len, embed_dim)
        x = x.flatten(1, 2)
        query_output = self.cls_query_token.expand(batch_size, -1, -1)  # (B, 1, E)
        attention_scores = torch.matmul(query_output, x.transpose(-1, -2)) / (
            self.embed_dim**0.5
        )  # (B, 1, C*S)
        if token_mask is not None:
            attention_scores = attention_scores.masked_fill(
                ~token_mask[:, None, :], float("-inf")
            )
        attention_weights = torch.softmax(attention_scores, dim=-1)  # (B, 1, C*S)
        out = torch.matmul(attention_weights, x).squeeze(1)  # (B, E)
        return out


#################################################################################
#                                  Layers                                       #
#################################################################################


class GEGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gates = x.chunk(2, dim=-1)
        return F.gelu(gates) * x


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, geglu: bool) -> None:
        super().__init__()
        self.geglu = geglu
        self.net = nn.Sequential(
            RMSNorm(dim, eps=1e-6),
            nn.Linear(dim, hidden_dim * 2 if geglu else hidden_dim, bias=False),
            GEGLU() if geglu else nn.GELU(),
            nn.Linear(hidden_dim, dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.geglu:
            return self.net(x)
        # GEGLU halves as two matmuls on the weight's row halves: contiguous
        # outputs instead of strided views of one output (copied on HPU).
        x = self.net[0](x)
        weight = self.net[1].weight
        half = weight.shape[0] // 2
        x, gates = F.linear(x, weight[:half]), F.linear(x, weight[half:])
        return self.net[3](F.gelu(gates) * x)


#################################################################################
#                                  Attention                                    #
#################################################################################


class Attention(nn.Module):
    """
    Multi-head self-attention layer with RMSNorm.
    """

    def __init__(self, dim: int, heads: int = 8, head_dim: int = 64) -> None:
        super().__init__()
        inner_dim = head_dim * heads
        self.heads = heads
        self.norm = RMSNorm(dim, eps=1e-6)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        # (batch, seq, heads * dim) -> (batch, heads, seq, dim), and back
        q = q.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k = k.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        v = v.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        out = scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.to_out(out.transpose(1, 2).flatten(2))


#################################################################################
#                                  Transformer                                  #
#################################################################################


class TransformerBackbone(nn.Module):
    """
    Transformer backbone consisting of multiple layers of attention and feed-forward networks.
    """

    def __init__(
        self, dim: int, depth: int, heads: int, head_dim: int, mlp_dim: int, geglu: bool
    ) -> None:
        super().__init__()
        self.dim = dim
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Attention(
                            self.dim,
                            heads=heads,
                            head_dim=head_dim,
                        ),
                        FeedForward(self.dim, mlp_dim, geglu),
                    ]
                )
            )

    def forward(
        self,
        x: torch.Tensor,
        return_out_layers: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        out_layers = [x] if return_out_layers else []
        for layer in self.layers:  # (attention, feed-forward)
            x = layer[0](x, attn_mask) + x
            x = layer[1](x) + x
            if return_out_layers:
                out_layers.append(x)
        if return_out_layers:
            return out_layers
        return x


##################################################################################
#                                       4D PE                                    #
##################################################################################


class FourierEmb4D(nn.Module):
    """
    Fourier positional embedding for 4D positions (x, y, z, t).
    This version allows for a reduced number of frequencies (n_freqs),
    and ensures the output embedding has the specified dimension.

    Parameters
    ----------
    dimension : int
        The dimension of the output embedding. Must be an even number.
    freqs : int
        The number of frequencies to use for the Fourier embedding.
    increment_time : float, optional
        The time increment to scale the time dimension. Default is 0.1.
    margin : float, optional
        The margin to add to the position coordinates to avoid boundary issues. Default is 0.4.

    """

    def __init__(
        self,
        dimension: int,
        freqs: int,
        increment_time: float = 0.1,
        margin: float = 0.4,
    ) -> None:
        super().__init__()
        self.dimension = dimension
        self.freqs = freqs
        self.increment_time = increment_time
        self.margin = margin

    def forward(self, positions_: torch.Tensor) -> torch.Tensor:
        # In float32 with autocast off: Intel Gaudi (HPU) autocast also downcasts
        # the position * frequency products to bf16 before sin/cos (~3 % off).
        if torch.jit.is_scripting():  # TorchScript needs a constant autocast device
            emb = self._embed(positions_.float()).to(positions_.dtype)
        else:
            device_type = positions_.device.type
            # Meta tensors have no autocast state to switch off.
            autocast_off = (
                contextlib.nullcontext()
                if device_type == "meta"
                else torch.autocast(device_type=device_type, enabled=False)
            )
            with autocast_off:
                emb = self._embed(positions_.float()).to(positions_.dtype)
        return emb

    def _embed(self, positions_: torch.Tensor) -> torch.Tensor:
        positions = positions_.clone()
        positions[:, :, -1] *= self.increment_time
        input_shape = positions.shape
        batch_dims = list(input_shape[:-1])

        freqs_w = torch.arange(self.freqs, device=positions.device).to(positions)
        freqs_z = freqs_w[:, None]
        freqs_y = freqs_z[:, None]
        freqs_x = freqs_y[:, None]
        width = 1 + 2 * self.margin
        positions = positions + self.margin
        p_x = 2 * math.pi * freqs_x / width
        p_y = 2 * math.pi * freqs_y / width
        p_z = 2 * math.pi * freqs_z / width
        p_w = 2 * math.pi * freqs_w / width
        positions = positions[..., None, None, None, None, :]
        loc = (
            positions[..., 0] * p_x
            + positions[..., 1] * p_y
            + positions[..., 2] * p_z
            + positions[..., 3] * p_w
        )
        batch_dims.append(-1)
        loc = loc.view(batch_dims)

        half_dim = self.dimension // 2
        current_dim = loc.shape[-1]
        if current_dim != half_dim:
            if current_dim > half_dim:
                loc = loc[..., :half_dim]
            else:
                raise ValueError(
                    f"Input dimension ({current_dim}) is too small for target "
                    f"embedding dimension ({self.dimension}). Expected at least {half_dim}."
                )

        emb = torch.cat([torch.cos(loc), torch.sin(loc)], dim=-1)
        return emb

    @staticmethod
    def add_time_patch(pos: torch.Tensor, num_patches: int) -> torch.Tensor:
        """
        Expand the position tensor by adding a time dimension, handling batched data.

        Parameters
        ----------
        pos : torch.Tensor
            Input tensor of shape (B, C, 3), where B is the batch size,
            C is the number of channels, and 3 represents x, y, z.
        num_patches : int
            The number of time patches.

        Returns
        -------
        torch.Tensor
            Output tensor of shape (B, C * num_patches, 4), where each position is repeated with each time value.
        """
        batch, nchans, _ = pos.shape
        # Repeat each position for each time step
        pos_repeated = pos.unsqueeze(2).repeat(
            1, 1, num_patches, 1
        )  # Shape: (batch, nchans, num_patches, 3)
        # Generate time values with the specified increment
        time_values = torch.arange(
            0, num_patches, 1, device=pos.device
        ).float()  # Shape: (num_patches,)
        time_values = time_values.view(1, 1, num_patches, 1).expand(
            batch, nchans, num_patches, 1
        )  # (batch, nchans, num_patches, 1)
        # Concatenate the repeated positions with the time values along the last dimension
        pos_with_time = torch.cat(
            (pos_repeated, time_values), dim=-1
        )  # Shape: (batch, nchans, num_patches, 4)
        # Reshape to (batch, nchans * num_patches, 4)
        pos_with_time = pos_with_time.view(batch, nchans * num_patches, 4)

        return pos_with_time


class RevePositionBank(torch.nn.Module):
    """REVE's electrode positions (m) by channel name.

    The 543 names and positions of REVE's pretraining bank, rebuilt from MNE's
    montages without a download: the 10-05 family, BioSemi-128 (also as
    ``biosemi128_<name>``) and EGI HydroCel-129 aligned on 10-05 ``Cz``.

    Parameters
    ----------
    url : str, optional
        Ignored, the bank is no longer downloaded; passing it warns.
    timeout : int, optional
        Ignored, like ``url``.
    cache_dir : str, optional
        Ignored, like ``url``.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        timeout: Optional[int] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        if url is not None or timeout is not None or cache_dir is not None:
            warnings.warn(
                "RevePositionBank no longer downloads its positions: url, timeout "
                "and cache_dir are ignored and will be removed.",
                FutureWarning,
                stacklevel=2,
            )
        bank = _reve_position_bank()
        self.position_names = list(bank)
        self.mapping = {name: i for i, name in enumerate(bank)}
        positions = torch.as_tensor(np.stack(list(bank.values())), dtype=torch.float32)
        self.register_buffer("embedding", positions, persistent=False)

    @torch.jit.unused  # name lookup at construction; never part of a scripted forward
    def forward(self, channel_names: list[str]) -> torch.Tensor:
        """Positions ``(len(channel_names), 3)`` of bank names.

        A name matches exactly, else ignoring case. Raises a
        :class:`ValueError` for a name the bank does not hold, so the rows
        always match ``channel_names``; to place other names (aliases, ``loc``,
        bipolar pairs) use :func:`~braindecode.modules.resolve_channel_positions`.
        """
        # Built from the mapping at call time, so a bank pickled before this fold
        # existed still matches ignoring case.
        fold = {name.upper(): i for name, i in self.mapping.items()}
        indices = [self.mapping.get(q, fold.get(q.upper())) for q in channel_names]
        missing = [q for q, i in zip(channel_names, indices) if i is None]
        if missing:
            raise ValueError(
                f"The REVE position bank has no position for {missing}; use "
                "braindecode.modules.resolve_channel_positions to place them "
                "(aliases, 'loc', bipolar pairs) or pass pos to forward."
            )
        index = torch.tensor(indices, dtype=torch.long, device=self.embedding.device)
        return self.embedding[index]

    def get_all_positions(self) -> list[str]:
        return self.position_names


##################################################################################
#                                  Pretraining                                   #
##################################################################################


class ReveMAE(nn.Module):
    r"""REVE's masked-autoencoder pretraining objective, from El Ouahidi et al. (2025).

    .. versionadded:: 2.2

    Wraps a headless :class:`~braindecode.models.REVE` encoder (``n_outputs=None``)
    with the decoder, mask token and losses REVE was pretrained with. A port of
    ``MAE`` of reve_eeg (https://github.com/elouayas/reve_eeg,
    ``src/models/mae.py``, MIT) that keeps its parameter names: a reve_eeg ``MAE``
    state dict loads with ``strict=True`` into a ``ReveMAE`` of the same sizes,
    with ``secondary_loss_weight=0`` when it was built with ``token_avg=False``.
    The encoder stays a :class:`~braindecode.models.REVE`:
    ``encoder.save_pretrained`` exports it alone. Masks come from
    :func:`reve_block_masks`.

    For ``x`` cut into ``n_patches`` patches per channel, ``N = n_chans * n_patches``
    tokens, ``M`` hidden (``masked``) and ``V`` visible (``unmasked``):

    1. ``encoder.to_patch_embedding`` plus the 4D positional embedding
       (``encoder.fourier4d``, ``encoder.mlp4d``, ``encoder.ln``), positions
       jittered by ``position_noise`` in training: ``(batch, N, embed_dim)``.
    2. ``encoder.transformer`` on the visible tokens: ``(batch, V, embed_dim)``,
       with its ``depth + 1`` layer outputs.
    3. Decoder input: the encoded visible tokens (``enc_to_dec``) and
       ``mask_token`` at the hidden ones, each plus its positional embedding
       (``pos_enc_to_dec``): ``(batch, N, decoder_embed_dim)``.
    4. ``decoder``, then ``to_pixels`` at the hidden tokens:
       ``(batch, M, patch_size)``.
    5. The loss, in training
       :math:`\operatorname{mean}|\hat{x}_M - x_M| + \lambda\,\operatorname{mean}|\tilde{x}_M - x_M|`,
       where :math:`\tilde{x}_M` is ``cls_to_pixels(c + p_M)``, :math:`c` the
       attention pooling of every layer output of step 2 by ``cls_query_token``,
       :math:`p_M` the positional embeddings of the hidden tokens and
       :math:`\lambda` ``secondary_loss_weight``. In eval mode, or with
       :math:`\lambda = 0`, the loss is the first term alone, as in the reference.

    ``enc_to_dec`` and ``pos_enc_to_dec`` are linear layers when
    ``decoder_embed_dim`` differs from the encoder's ``embed_dim`` and identities
    otherwise. The secondary loss adds the encoder-width context :math:`c` to
    decoder-width positions, so it needs equal widths (the reference fails there
    too).

    Differences from the reference: ``masked`` and ``unmasked`` are required (the
    reference drew random masks without them); the position noise is drawn from
    torch's generator, not NumPy's; the patches follow ``encoder.on_non_divisible``
    (the reference crops).

    Parameters
    ----------
    encoder : REVE
        Headless encoder (``n_outputs=None``, without ``attention_pooling``); its
        ``patch_size`` sets the reconstruction targets. The constructor
        re-initializes ``encoder.transformer`` in place, as reve_eeg's
        ``init_mae`` does (reve_eeg always builds a fresh encoder): a truncated
        normal for every linear layer of ``encoder.transformer`` and ``decoder``,
        ``mask_token`` and ``cls_query_token``. Load pretrained weights after
        construction to continue pretraining.
    decoder_embed_dim : int, optional
        Decoder width; the encoder's ``embed_dim`` if ``None``.
    decoder_depth : int, default=4
        Decoder transformer layers.
    decoder_heads : int, default=8
        Decoder attention heads.
    decoder_head_dim : int, default=64
        Dimension per decoder attention head.
    decoder_mlp_dim_ratio : float, default=2.66
        Decoder feed-forward width ``int(decoder_embed_dim * decoder_mlp_dim_ratio)``
        (GEGLU, as reve_eeg's decoder configuration).
    secondary_loss_weight : float, default=0.1
        Weight :math:`\lambda` of the secondary loss (reference
        ``token_avg_lambda``); 0 builds no secondary head (reference
        ``token_avg=False``).
    secondary_mlp_ratio : int, default=4
        Hidden width of ``cls_to_pixels``, ``secondary_mlp_ratio * embed_dim``.
    position_noise : float, default=0.0025
        Standard deviation in meters of the Gaussian jitter of the positions in
        training, one draw per channel shared by the batch (reference
        ``noise_ratio``).
    init_std : float, default=0.02
        Standard deviation of the truncated normal initialization.
    init_cutoff_factor : float, default=3.0
        The truncation, in standard deviations.
    """

    def __init__(
        self,
        encoder: REVE,
        *,
        decoder_embed_dim: Optional[int] = None,
        decoder_depth: int = 4,
        decoder_heads: int = 8,
        decoder_head_dim: int = 64,
        decoder_mlp_dim_ratio: float = 2.66,
        secondary_loss_weight: float = 0.1,
        secondary_mlp_ratio: int = 4,
        position_noise: float = 0.0025,
        init_std: float = 0.02,
        init_cutoff_factor: float = 3.0,
    ) -> None:
        super().__init__()
        if (
            not isinstance(encoder, REVE)
            or not isinstance(encoder.final_layer, nn.Identity)
            or encoder.use_attention_pooling
        ):
            raise ValueError(
                "encoder must be a REVE built with n_outputs=None and "
                f"attention_pooling=False, got {encoder!r}."
            )
        dim = encoder.embed_dim
        decoder_dim = dim if decoder_embed_dim is None else decoder_embed_dim
        positive = dict(
            decoder_embed_dim=decoder_dim,
            decoder_depth=decoder_depth,
            decoder_heads=decoder_heads,
            decoder_head_dim=decoder_head_dim,
            decoder_mlp_dim_ratio=decoder_mlp_dim_ratio,
            secondary_mlp_ratio=secondary_mlp_ratio,
            init_std=init_std,
            init_cutoff_factor=init_cutoff_factor,
        )
        for name, value in positive.items():
            if not value > 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        for name, value in dict(
            secondary_loss_weight=secondary_loss_weight, position_noise=position_noise
        ).items():
            if not value >= 0:
                raise ValueError(f"{name} must be non-negative, got {value}.")
        if secondary_loss_weight > 0 and decoder_dim != dim:
            raise ValueError(
                f"decoder_embed_dim ({decoder_dim}) must equal the encoder's "
                f"embed_dim ({dim}) when secondary_loss_weight > 0."
            )
        self.secondary_loss_weight = secondary_loss_weight
        self.position_noise = position_noise

        self.encoder = encoder
        self.decoder = TransformerBackbone(
            dim=decoder_dim,
            depth=decoder_depth,
            heads=decoder_heads,
            head_dim=decoder_head_dim,
            mlp_dim=int(decoder_dim * decoder_mlp_dim_ratio),
            geglu=True,
        )
        self.mask_token = nn.Parameter(torch.zeros(decoder_dim))
        same = decoder_dim == dim
        self.enc_to_dec = nn.Identity() if same else nn.Linear(dim, decoder_dim)
        self.pos_enc_to_dec = nn.Identity() if same else nn.Linear(dim, decoder_dim)
        self.to_pixels = nn.Linear(decoder_dim, encoder.patch_size)
        if secondary_loss_weight > 0:
            self.cls_query_token = nn.Parameter(torch.zeros(1, 1, dim))
            self.cls_to_pixels = nn.Sequential(
                nn.Linear(dim, secondary_mlp_ratio * dim, bias=False),
                nn.ReLU(),
                nn.Linear(secondary_mlp_ratio * dim, encoder.patch_size),
            )

        bound = init_cutoff_factor * init_std
        trunc = partial(nn.init.trunc_normal_, std=init_std, a=-bound, b=bound)
        for transformer in (encoder.transformer, self.decoder):
            transformer.apply(
                partial(init_weights_, weights={nn.Linear: trunc}, norms=())
            )
        trunc(self.mask_token)
        if secondary_loss_weight > 0:
            trunc(self.cls_query_token)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        masked: torch.Tensor,
        unmasked: torch.Tensor,
    ) -> torch.Tensor:
        """Pretraining loss of a batch.

        Parameters
        ----------
        x : torch.Tensor
            EEG ``(batch, n_chans, n_times)``.
        pos : torch.Tensor
            Electrode positions ``(batch, n_chans, 3)`` in meters.
        masked, unmasked : torch.Tensor
            ``(batch, M)`` and ``(batch, V)`` indices of the hidden and visible
            tokens, channel ``c``, patch ``t`` at ``c * n_patches + t``: the
            results of :func:`reve_block_masks` stacked over the batch.

        Returns
        -------
        torch.Tensor
            The scalar loss.
        """
        encoder = self.encoder
        step = encoder.patch_size - encoder.patch_overlap
        # Patches as REVE.forward cuts them: (batch, n_chans, n_patches, patch_size)
        x = pad_or_crop_to_patches(
            x, encoder.patch_size, encoder.on_non_divisible, step
        )
        patches = x.unfold(dimension=2, size=encoder.patch_size, step=step)
        batch, n_chans, n_patches, _ = patches.shape
        # Tokens channel-major, as REVE.forward: (batch, N, patch_size)
        patches = patches.flatten(1, 2)
        if self.training:  # one jitter per channel, shared by the batch
            noise = torch.randn(n_chans, 3, device=pos.device, dtype=pos.dtype)
            pos = pos + self.position_noise * noise
        # 4D positional embedding: (batch, N, embed_dim)
        pos = FourierEmb4D.add_time_patch(pos, n_patches)
        pos_embed = encoder.ln(
            encoder.fourier4d(pos).to(x.dtype) + encoder.mlp4d(pos.to(x.dtype))
        )
        tokens = encoder.to_patch_embedding(patches) + pos_embed
        rows = torch.arange(batch, device=x.device)[:, None]
        # Encoder on the visible tokens: depth + 1 outputs of (batch, V, embed_dim)
        layers = encoder.transformer(tokens[rows, unmasked], True)
        # Decoder input, zero where no mask names a token: (batch, N, decoder_embed_dim)
        dec_pos = self.pos_enc_to_dec(pos_embed)
        decoder_in = torch.zeros_like(dec_pos)
        decoder_in[rows, unmasked] = (
            self.enc_to_dec(layers[-1]) + dec_pos[rows, unmasked]
        )
        decoder_in[rows, masked] = self.mask_token + dec_pos[rows, masked]
        # Reconstruction of the hidden patches: (batch, M, patch_size)
        target = patches[rows, masked]
        pred = self.to_pixels(self.decoder(decoder_in)[rows, masked])
        loss = F.l1_loss(pred, target)
        if self.training and self.secondary_loss_weight > 0:
            # Attention pooling of every layer's tokens: (batch, 1, embed_dim)
            layer_tokens = torch.cat(layers, dim=1)
            query = self.cls_query_token.expand(batch, -1, -1)
            context = scaled_dot_product_attention(query, layer_tokens, layer_tokens)
            # The pooled context at each hidden position: (batch, M, patch_size)
            pred_cls = self.cls_to_pixels(context + dec_pos[rows, masked])
            loss = loss + self.secondary_loss_weight * F.l1_loss(pred_cls, target)
        return loss


def reve_block_masks(
    pos: np.ndarray | torch.Tensor,
    *,
    n_patches: int,
    mask_ratio: float = 0.55,
    radius: float = 0.03,
    block_patches: int = 3,
    dropout_ratio: float = 0.1,
    dropout_radius: float = 0.04,
    rng: np.random.Generator | np.random.RandomState | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw REVE's spatio-temporal block masks of one window, for :class:`ReveMAE`.

    .. versionadded:: 2.2

    A port of ``create_block_masks`` and ``spatial_masking`` of reve_eeg
    (https://github.com/elouayas/reve_eeg, ``src/utils/data_loading.py``, MIT),
    the defaults from its ``preprocessing/default.yaml``.

    A draw hides the channels within ``radius`` of random visible channels until
    at least ``int(mask_ratio * n_chans)`` are hidden, then keeps that many. One
    draw hides ``block_patches`` consecutive patches, and each of the
    ``n_patches % block_patches`` trailing patches gets a draw of its own. A
    first draw, with ``dropout_ratio`` and ``dropout_radius``, picks
    ``int(dropout_ratio * n_chans)`` channels hidden in every patch (channel dropout); every later draw keeps
    them and fills the quota with its other channels in random order. Each
    patch hides exactly ``int(mask_ratio * n_chans)`` channels: 110 of 209
    tokens for 19 channels and 11 patches, 770 of 1,419 for 129.

    Differences from reve_eeg 06a7059: the tokens are numbered channel-major, as
    :class:`~braindecode.models.REVE` lays them out (the reference numbered them
    patch-major); the quota is cut at random with the dropout channels kept in
    every patch (the reference kept the lowest channel indices of each draw and
    drew the trailing patches without the dropout channels); windows with
    ``n_patches % block_patches == 0`` or ``n_patches < block_patches`` are
    masked (the reference raises); the indices are sorted (the reference
    shuffles them).

    Parameters
    ----------
    pos : numpy.ndarray or torch.Tensor
        Electrode positions ``(n_chans, 3)`` in meters.
    n_patches : int
        Patches per channel, as :class:`~braindecode.models.REVE` cuts the window.
    mask_ratio : float, default=0.55
        Fraction of the channels hidden in each patch (reference
        ``masking.ratio``).
    radius : float, default=0.03
        Radius in meters of a hidden neighborhood (``radius_spat_mask``).
    block_patches : int, default=3
        Consecutive patches one draw hides (``radius_temp_mask``).
    dropout_ratio : float, default=0.1
        Fraction of the channels hidden in every patch, at most ``mask_ratio``;
        0 drops none.
    dropout_radius : float, default=0.04
        Radius in meters of the dropout neighborhoods (``dropout_radius``).
    rng : numpy.random.Generator or numpy.random.RandomState, optional
        Source of the draws; ``numpy.random.default_rng()`` if ``None``.

    Returns
    -------
    masked : torch.Tensor
        Sorted ``int64`` indices of the hidden tokens; channel ``c``, patch ``t``
        is token ``c * n_patches + t``.
    unmasked : torch.Tensor
        Sorted ``int64`` indices of the visible tokens, the rest.
    """
    pos = np.asarray(pos, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3 or not np.isfinite(pos).all():
        raise ValueError(f"pos must be finite, (n_chans, 3), got shape {pos.shape}.")
    n_chans = len(pos)
    quota = int(mask_ratio * n_chans)
    for name, value, ok, bound in (
        ("n_patches", n_patches, n_patches >= 1, "at least 1"),
        ("block_patches", block_patches, block_patches >= 1, "at least 1"),
        (
            "mask_ratio",
            mask_ratio,
            0 < mask_ratio < 1 and quota >= 1,
            f"in (0, 1) and hide one of the {n_chans} channels",
        ),
        (
            "dropout_ratio",
            dropout_ratio,
            0 <= dropout_ratio <= mask_ratio,
            f"in [0, mask_ratio={mask_ratio}]",
        ),
        ("radius", radius, radius >= 0, "non-negative"),
        ("dropout_radius", dropout_radius, dropout_radius >= 0, "non-negative"),
    ):
        if not ok:
            raise ValueError(f"{name} must be {bound}, got {value}.")
    rng = np.random.default_rng() if rng is None else rng
    # Squared distances of all pairs, O(n_chans ** 2): what the reference's
    # KD-tree compares with the squared radius.
    sq_dist = ((pos[:, None] - pos[None]) ** 2).sum(-1)

    def draw(ratio, r, hidden):  # the reference's spatial_masking
        hidden = hidden.copy()
        while hidden.sum() < int(ratio * n_chans):
            hidden |= sq_dist[rng.choice(np.flatnonzero(~hidden))] <= r**2
        return np.flatnonzero(hidden)

    none = np.zeros(n_chans, dtype=bool)
    dropout_draw = draw(dropout_ratio, dropout_radius, none)  # none if ratio 0
    dropped = rng.permutation(dropout_draw)[: int(dropout_ratio * n_chans)]
    start = none.copy()
    start[dropped] = True
    # Blocks of block_patches patches, then the trailing patches one by one.
    full = n_patches - n_patches % block_patches
    spans = [(t, t + block_patches) for t in range(0, full, block_patches)]
    spans += [(t, t + 1) for t in range(full, n_patches)]
    hidden = np.zeros((n_chans, n_patches), dtype=bool)  # (channel, patch)
    for t0, t1 in spans:
        rest = rng.permutation(np.setdiff1d(draw(mask_ratio, radius, start), dropped))
        hidden[np.concatenate([dropped, rest])[:quota], t0:t1] = True
    # Channel-major flattening: channel c, patch t is token c * n_patches + t.
    return (
        torch.from_numpy(np.flatnonzero(hidden)),
        torch.from_numpy(np.flatnonzero(~hidden)),
    )
