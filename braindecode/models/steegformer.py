# Authors: Adam Mounir <am91ris@gmail.com>
#
# License: BSD (3-clause)
"""STEEGFormer — ViT-MAE EEG foundation model.

Port of Yang et al. (2026), https://github.com/LiuyinYang1101/STEEGFormer
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from functools import partial
from typing import Dict, Union

import torch
from einops.layers.torch import Rearrange
from torch import nn

from braindecode.functional import init_weights_, sinusoidal_positional_encoding
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import resolve_channel_indices
from braindecode.modules import (
    FeedForwardBlock,
    MultiHeadAttention,
    PatchTokenizer,
    PreNormTransformerBlock,
)

# Full-model pickles of v2.0.0 use the former class name in this module.
_TransformerEncoderBlock = PreNormTransformerBlock

# Weight initialization of the reference implementation.
_init_weights = partial(init_weights_, weights={nn.Linear: nn.init.xavier_uniform_})


class STEEGFormer(EEGModuleMixin, nn.Module):
    r"""STEEGFormer from Yang et al. (2026) [Yang2026]_.

    :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model`

    .. figure:: https://raw.githubusercontent.com/LiuyinYang1101/STEEGFormer/main/assets/graphic_overview.png
        :align: center
        :width: 1000px

        ST-EEGFormer architecture, reproduced from the official repository
        (``LiuyinYang1101/STEEGFormer``).

    .. versionadded:: 1.6.1

    .. rubric:: Architecture Overview

    ViT-based EEG foundation model, pre-trained with a Masked Autoencoder
    (MAE) objective on raw EEG. Each channel is cut into non-overlapping
    temporal patches that are linearly embedded into tokens, augmented with
    temporal and channel positional information, prepended with a learned CLS
    token, encoded by a stack of pre-norm Transformer blocks, and read out by a
    linear head.

    .. rubric:: Macro Components

    - **Patch + token embedding** (``STEEGFormer.patch_embed``).
      *Operations:* cut each channel into ``seq`` non-overlapping patches
      of ``patch_size`` samples (``ceil(n_times / patch_size)``, the last one
      right zero-padded, by default; see ``on_non_divisible``) and linearly project
      each to an ``embed_dim`` token. *Role:* turn a ``C``-channel segment into
      ``C * seq`` tokens (one per (channel, time-patch) pair).
    - **Positional embeddings** (``STEEGFormer.temporal_pos``,
      ``STEEGFormer.channel_pos``). *Operations:* add a fixed sinusoidal
      temporal encoding over the ``seq`` patches and a learned channel
      embedding drawn from a shared montage vocabulary. *Role:* mark when (in
      time) and on which electrode each token sits, so the same electrode
      shares its embedding across datasets with different channel sets.
    - **Transformer encoder** (``STEEGFormer.encoder``). *Operations:*
      ``depth`` pre-norm ViT blocks (multi-head self-attention + MLP), reusing
      braindecode's :class:`~braindecode.modules.MultiHeadAttention` and
      :class:`~braindecode.modules.FeedForwardBlock`. *Role:* mix information
      across all (channel, time-patch) tokens.
    - **Read-out + head** (``STEEGFormer.norm``, ``STEEGFormer.final_layer``).
      *Operations:* ``"avg"`` mean-pools the patch tokens (CLS excluded);
      ``"cls"`` layer-normalises the sequence and takes the CLS token; a linear
      layer maps to ``n_outputs``. *Role:* produce the class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - *Temporal:* non-overlapping temporal patches with a fixed sinusoidal
      position encoding over the ``seq`` patches.
    - *Spatial (channels):* a learned channel embedding indexed through a
      shared montage vocabulary of standard electrode positions.
    - *Spectral:* none explicit; frequency content is learned implicitly by
      the patch projection and self-attention.

    .. rubric:: Additional Mechanisms

    A learned CLS token (sequence position 0) summarises the sequence for the
    ``"cls"`` read-out. Optional stochastic depth (``drop_path``) and dropout
    (``drop_prob``) regularise training; both default to ``0`` to match the
    released checkpoints.

    .. rubric:: Variants

    The released variants differ in width/depth and, for ``largeV2``, the
    channel-vocabulary size (``patch_size=16``, ``mlp_ratio=4`` throughout):

    .. list-table::
       :header-rows: 1

       * - Variant
         - ``embed_dim``
         - ``depth``
         - ``num_heads``
         - ``n_chans_pos``
       * - small
         - 512
         - 8
         - 8
         - 145
       * - base
         - 768
         - 12
         - 12
         - 145
       * - large
         - 1024
         - 24
         - 16
         - 145
       * - largeV2
         - 1024
         - 24
         - 16
         - 256

    .. rubric:: Pre-trained weights

    Ready-to-use checkpoints are re-hosted on the Hugging Face Hub under the
    braindecode organization. These repos convert the official MAE encoder
    checkpoints to braindecode's key names and include ``config.json`` plus
    ``model.safetensors``/``pytorch_model.bin``:

    .. list-table::
       :header-rows: 1

       * - Variant
         - Hub repo
         - Notes
       * - small
         - ``braindecode/STEEGFormer-small``
         - 145-slot channel vocabulary
       * - base
         - ``braindecode/STEEGFormer-base``
         - 145-slot channel vocabulary
       * - large
         - ``braindecode/STEEGFormer-large``
         - 145-slot channel vocabulary
       * - largeV2
         - ``braindecode/STEEGFormer-largeV2``
         - 256-slot channel vocabulary (the 142 names + HBN sensors)

    Use the regular Hub API to load a re-hosted checkpoint::

        model = STEEGFormer.from_pretrained(
            "braindecode/STEEGFormer-small", n_outputs=4, n_chans=22
        )

    The re-hosted repos save complete braindecode model files, so they include a
    classification head tensor for serialization. Only the encoder weights are
    from the official MAE pretraining; pass ``n_outputs`` for the downstream
    task so the head is rebuilt as needed.

    To regenerate the re-hosted files from the official GitHub checkpoints, run
    the standalone ``convert_steegformer_checkpoints.py`` archived in each Hub
    repo; the model itself loads braindecode-format state dicts, so
    ``from_pretrained`` needs no conversion.

    .. note::
        Numerical equivalence of the encoder features with the reference
        implementation has been verified on the released checkpoints. The
        channel-to-vocabulary mapping is resolved from the electrode names
        in ``chs_info`` (looked up in :data:`STEEGFORMER_CHANNEL_ORDER`, the
        BENDR/LaBraM convention). largeV2's 256 slots start with the same
        142 names and also read ``E1`` ... ``E129`` as HBN's HydroCel-129
        sensors (pass ``chan_pos_idx`` for another EGI net). A channel whose
        name is not in the vocabulary is assigned the slot of the
        nearest 10-05 site, using its head-frame 3D position from
        ``chs_info``; named channels always keep their own slot. Only when
        positions are unavailable does it fall back to the identity mapping
        (channel ``i`` -> slot ``i``), with a warning. Pass ``chan_pos_idx``
        to override explicitly.

    Parameters
    ----------
    patch_size : int
        Temporal patch size (unfold), default 16.
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How :class:`~braindecode.modules.PatchTokenizer` treats a time axis that
        is not a multiple of ``patch_size`` (right zero-pad, crop, or raise).
        The reference implementation crops (``"crop"``); both give the same
        output when ``n_times`` is a multiple of ``patch_size``.
    embed_dim : int
        Token embedding dimension (512 / 768 / 1024 across variants).
    depth : int
        Number of Transformer encoder blocks.
    num_heads : int
        Number of attention heads.
    mlp_ratio : int
        Hidden-to-embedding ratio of the MLP blocks.
    drop_prob : float
        Dropout rate.
    drop_path : float
        Stochastic-depth rate (max of a linear schedule over ``depth``), default
        ``0`` (disabled, matching the released checkpoints).
    activation : type[nn.Module]
        Activation layer class used in the feed-forward blocks, default
        :class:`~torch.nn.GELU`.
    global_pool : str
        Token aggregation before the head (``"avg"`` or ``"cls"``).
    n_chans_pos : int
        Size of the shared montage vocabulary the channel embedding is drawn
        from (145 for small/base/large, 256 for ``largeV2``), default 145.
    chan_pos_idx : array-like of int, optional
        Montage-vocabulary slot of each input channel, shape ``(n_chans,)``.
        If omitted, it is resolved from ``chs_info`` electrode names, then
        from electrode positions for names outside the vocabulary (falling
        back to ``range(n_chans)``).

    References
    ----------
    .. [Yang2026] Yang, L., Sun, Q., Li, A. & Van Hulle, M. M. (2026). Are EEG
       foundation models worth it? Comparative evaluation with traditional
       decoders in diverse BCI tasks. The Fourteenth International Conference
       on Learning Representations (ICLR 2026).
       https://openreview.net/forum?id=5Xwm8e6vbh
    """

    _time_axis = "free"
    _channel_axis = "fixed"  # fixed: channel_indices is sized by n_chans

    # Configs and checkpoints saved before ``on_non_divisible`` existed cropped.
    _legacy_on_non_divisible = "crop"

    def __init__(
        self,
        # --- signal-related (handled by EEGModuleMixin) ---
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        # --- model hyperparameters (defaults: "small" variant) ---
        patch_size: int = 16,
        embed_dim: int = 512,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        drop_prob: float = 0.0,
        drop_path: float = 0.0,
        activation: type[nn.Module] = nn.GELU,
        global_pool: str = "avg",
        n_chans_pos: int = 145,
        chan_pos_idx: torch.Tensor | Sequence[int] | None = None,
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
        on_non_divisible: str = "pad",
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

        if global_pool not in ("avg", "cls"):
            raise ValueError(
                f"global_pool must be 'avg' or 'cls', got {global_pool!r}."
            )
        if embed_dim % 2 != 0:
            raise ValueError(
                f"embed_dim must be even for the sinusoidal temporal encoding, "
                f"got {embed_dim}."
            )
        if isinstance(mlp_ratio, bool) or mlp_ratio != int(mlp_ratio):
            # FeedForwardBlock expands by an integer factor; reject non-integer
            # (and bool) ratios rather than silently truncating them.
            raise ValueError(f"mlp_ratio must be a whole number, got {mlp_ratio!r}.")
        mlp_ratio = int(mlp_ratio)

        self.patch_size = patch_size
        self.on_non_divisible = on_non_divisible
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.drop_prob = drop_prob
        self.drop_path = drop_path
        self.activation = activation
        self.global_pool = global_pool
        self.n_chans_pos = n_chans_pos

        # Map each input channel to its slot in the shared montage vocabulary.
        # Priority: explicit ``chan_pos_idx`` wins; otherwise resolve from the
        # electrode names, then positions in ``chs_info``; if neither is usable,
        # fall back to the identity mapping (channel i -> slot i).
        explicit_chan_pos = chan_pos_idx is not None
        if explicit_chan_pos:
            chan_pos_idx = torch.as_tensor(chan_pos_idx, dtype=torch.long)
        else:
            chan_pos_idx = self._chan_pos_idx_from_chs_info()
        if chan_pos_idx.shape != (self.n_chans,):
            raise ValueError(
                f"chan_pos_idx must have shape ({self.n_chans},), got "
                f"{tuple(chan_pos_idx.shape)}."
            )
        if chan_pos_idx.numel() and (
            int(chan_pos_idx.max()) >= n_chans_pos or int(chan_pos_idx.min()) < 0
        ):
            raise ValueError(
                f"chan_pos_idx values must be in [0, {n_chans_pos}), got range "
                f"[{int(chan_pos_idx.min())}, {int(chan_pos_idx.max())}]."
            )
        # Non-persistent: the channel->vocab-slot selection is montage-specific
        # and is recomputed from chan_pos_idx at construction, so it must NOT be
        # baked into a pushed checkpoint (it would clobber or shape-mismatch a
        # different montage on from_pretrained).
        self.register_buffer("channel_indices", chan_pos_idx, persistent=False)
        # An EXPLICIT chan_pos_idx must survive the (JSON) config round-trip: the
        # Hub config layer drops numpy/tensor values, silently reverting to the
        # identity mapping. Store the resolved slots as a JSON-able list. An
        # auto-resolved mapping is left untouched (None) so chs_info re-resolves
        # per montage on reload.
        if explicit_chan_pos:
            cfg = getattr(self, "_hub_mixin_config", None)
            if isinstance(cfg, dict):
                cfg["chan_pos_idx"] = chan_pos_idx.tolist()

        # Patch embedding + positional embeddings + CLS token.
        self.patch_embed = PatchTokenizer(
            patch_size=patch_size,
            n_times=self.n_times,
            emb_dim=embed_dim,
            learnable=True,
            on_non_divisible=on_non_divisible,
            projection="linear",
            output_order="patch_channel",
        )
        self.temporal_pos = _TemporalPositionalEncoding(embed_dim)
        self.channel_pos = _ChannelPositionalEmbed(n_chans_pos, embed_dim)
        self.flatten_tokens = Rearrange(
            "batch seq n_chans embed_dim -> batch (seq n_chans) embed_dim"
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_drop = nn.Dropout(drop_prob)

        # Transformer encoder (reuses braindecode's attention/FFN blocks).
        # Stochastic depth follows timm's linear schedule from 0 to drop_path.
        dpr = torch.linspace(0, drop_path, depth).tolist()
        self.encoder = nn.Sequential(
            *[
                PreNormTransformerBlock(
                    embed_dim,
                    MultiHeadAttention(embed_dim, num_heads, drop_prob),
                    FeedForwardBlock(
                        embed_dim,
                        expansion=int(mlp_ratio),
                        drop_p=drop_prob,
                        activation=activation,
                    ),
                    drop_prob,
                    eps=1e-6,
                    drop_path=dpr[i],
                )
                for i in range(depth)
            ]
        )

        # Classification head.
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)
        self.head_drop = nn.Dropout(drop_prob)
        self._n_times_step = patch_size
        self._min_n_times = 1 if on_non_divisible == "pad" else patch_size

        # Upstream MAE init (xavier-uniform Linears, unit/zero LayerNorm) on every
        # submodule, then the faithful-port specials: a normal(std=0.02) CLS token
        # (the channel embedding keeps its zero init from _ChannelPositionalEmbed).
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Model-specific initialization (see ``reset_parameters``)."""
        self.apply(_init_weights)
        nn.init.normal_(self.cls_token, std=0.02)

    def reset_head(self, n_outputs: int) -> None:
        """Replace the linear classification head for a new ``n_outputs``.

        Called by :meth:`from_pretrained` when the requested number of outputs
        differs from the pre-trained checkpoint (whose head is discarded).
        """
        self._n_outputs = n_outputs
        self._update_init_kwargs(n_outputs=n_outputs)
        self.final_layer = nn.Linear(self.embed_dim, n_outputs)
        _init_weights(self.final_layer)  # match the constructor's head init

    def _chan_pos_idx_from_chs_info(self) -> torch.Tensor:
        """Resolve montage-vocabulary slots from the ``chs_info`` electrode names.

        Looks each electrode name up in :data:`STEEGFORMER_CHANNEL_ORDER`
        (case-insensitive), and for largeV2 (``n_chans_pos=256``) also the HBN
        sensors ``E1`` ... ``E129``. For any other ``n_chans_pos`` pass
        ``chan_pos_idx`` explicitly. Unknown names use the nearest 10-05 site
        from valid head-frame positions. Falls back to the identity mapping --
        and warns -- when ``chs_info`` is absent, the vocabulary does not apply,
        or an unknown channel lacks a valid position. Raises an actionable error
        if the identity mapping exceeds the embedding capacity.
        """
        chs_info = self._signal_param("chs_info")
        if not chs_info:
            identity = self._identity_channel_indices()
            warnings.warn(
                "STEEGFormer: no chs_info provided; using the identity channel "
                "mapping (input channel i -> vocab slot i), which rarely matches "
                "the pretrained electrode layout. Pass chs_info or chan_pos_idx "
                "to align your montage with the pre-trained channel embedding.",
                UserWarning,
                stacklevel=2,
            )
            return identity
        vocabulary = _CHANNEL_INDEX_BY_N_CHANS_POS.get(self.n_chans_pos)
        if vocabulary is None:
            identity = self._identity_channel_indices()
            warnings.warn(
                f"STEEGFormer: name-based channel resolution knows the "
                f"vocabularies of the released checkpoints (n_chans_pos="
                f"{sorted(_CHANNEL_INDEX_BY_N_CHANS_POS)}), but this model has "
                f"n_chans_pos={self.n_chans_pos}. Pass chan_pos_idx explicitly; "
                f"using the identity mapping for now.",
                UserWarning,
                stacklevel=2,
            )
            return identity
        names = [ch.get("ch_name", "") for ch in chs_info]  # type: ignore[attr-defined]
        idx = [vocabulary.get(n.upper()) for n in names]
        missing = [n for n, j in zip(names, idx) if j is None]
        if missing:
            shown = ", ".join(missing[:8]) + ("..." if len(missing) > 8 else "")
            # Only unnamed channels are placed by position; named ones keep their slot.
            unknown = [ch for ch, j in zip(chs_info, idx) if j is None]
            by_position = resolve_channel_indices(
                unknown, STEEGFORMER_CHANNEL_ORDER, montage="standard_1005"
            )
            if by_position is not None:
                warnings.warn(
                    f"STEEGFormer: {len(missing)} channel name(s) absent from the "
                    f"montage vocabulary ({shown}); assigned each the slot of the "
                    f"nearest 10-05 site from its position in chs_info. Pass "
                    f"`chan_pos_idx` explicitly to choose the mapping yourself.",
                    UserWarning,
                    stacklevel=2,
                )
                nearest = iter(by_position)
                idx = [next(nearest) if j is None else j for j in idx]
                return torch.tensor(idx, dtype=torch.long)
            identity = self._identity_channel_indices()
            warnings.warn(
                f"STEEGFormer: {len(missing)} channel name(s) absent from the "
                f"montage vocabulary ({shown}) and without a valid head-frame "
                f"position in chs_info; falling back to the identity channel "
                f"mapping. Pass `chan_pos_idx` explicitly to align an arbitrary "
                f"montage with the pre-trained channel embedding.",
                UserWarning,
                stacklevel=2,
            )
            return identity
        return torch.tensor(idx, dtype=torch.long)

    def _identity_channel_indices(self) -> torch.Tensor:
        """Validate capacity before using input order as channel embedding slots."""
        if self.n_chans > self.n_chans_pos:
            raise ValueError(
                f"STEEGFormer: channels cannot be mapped automatically, and the "
                f"identity mapping does not fit {self.n_chans} channels in the "
                f"{self.n_chans_pos}-slot vocabulary. Set a montage on the "
                f"recording and pass its chs_info for the published 145-slot "
                f"vocabulary, or pass `chan_pos_idx` explicitly."
            )
        return torch.arange(self.n_chans)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Encode an EEG batch into class logits (or encoder features).

        Parameters
        ----------
        x : torch.Tensor
            EEG input of shape ``(batch, n_chans, n_times)``.
        return_features : bool
            If ``True``, return the layer-normalised encoder tokens as
            ``{"features": patch_tokens, "cls_token": cls_token}`` instead of
            the class logits (the unified braindecode foundation-model API). The
            ``cls_token`` then matches the feature the ``"cls"`` head consumes.

        Returns
        -------
        torch.Tensor | dict
            Class logits of shape ``(batch, n_outputs)``, or the feature dict
            ``{"features", "cls_token"}`` when ``return_features`` is set.
        """
        if torch.jit.is_scripting() and x.shape[1] != self.n_chans:
            # The eager check lives in EEGModuleMixin.__call__ (scripting skips it).
            raise ValueError(
                f"STEEGFormer was built for {self.n_chans} channels but got "
                f"input with {x.shape[1]}; rebuild the model for this montage."
            )
        # Tokens + positional embeddings, kept on the (seq, channel) grid.
        # Pads, crops or rejects a non-multiple of patch_size (on_non_divisible).
        tokens = self.patch_embed(x)  # (batch, seq, n_chans, embed_dim)
        seq = tokens.shape[1]
        tokens = (
            tokens + self.temporal_pos(seq) + self.channel_pos(self.channel_indices)
        )
        tokens = self.flatten_tokens(tokens)

        # Prepend the CLS token (combined with the temporal encoding at pos. 0).
        cls = self.cls_token + self.temporal_pos.cls_token_encoding()
        cls = cls.expand(tokens.shape[0], -1, -1)
        x = torch.cat([cls, tokens], dim=1)
        x = self.pos_drop(x)

        x = self.encoder(x)

        if return_features:
            # Layer-normalise before exposing the encoder representation, as the
            # reference MAE encoder and the ``cls`` read-out do (and matching the
            # braindecode convention, e.g. LaBraM). CLS at index 0, patches after.
            normed = self.norm(x)
            return {"features": normed[:, 1:, :], "cls_token": normed[:, 0, :]}

        # Aggregate tokens, then classify. Mirrors the reference: average
        # pooling discards the CLS token and applies no final norm, whereas the
        # CLS read-out normalises the sequence first and then takes the CLS token.
        if self.global_pool == "avg":
            x = x[:, 1:].mean(dim=1)  # mean over tokens, excluding CLS
        else:  # "cls"
            x = self.norm(x)[:, 0]
        return self.final_layer(self.head_drop(x))


# Slot order of the official checkpoints' channel embedding (``channels_mapping``
# of LiuyinYang1101/STEEGFormer, MIT): an electrode's slot is its index here.
# small/base/large have 145 slots, the last three unnamed; largeV2 has 256 slots,
# the first 142 named as here (see ``_HBN_CHANNEL_SLOTS``).
STEEGFORMER_CHANNEL_ORDER = """
    C1 Pz C4 F6 FTT8h Oz Fp1 FCC5h TPP8h CPP6h C2 F4 OI2h AF4 FCz CCP6h TP8 POO10h
    FC1 FC6 C5 P8 FT8 P6 P9 Fz AFF1 TPP10h AFF2 P10 CPP2h M1 FCC6h FTT7h FC2 PPO2
    AFp3h AF7 PO10 AF8 CPP1h P7 F1 AFp4h PO9 FT9 CP2 Iz FCC1h FC5 T5 CP5 CP6 FFC5h
    F2 M2 POO9h AFF5h PO4 POO3h Fp2 T3 CP4 POz TTP7h T7 A2 CCP4h T8 PPO10h FC3 F3 F5
    A1 P3 FC4 FCC2h FFC6h FFT8h CCP2h CPP4h T6 FTT9h PPO6h CP3 CP1 AF3 FT10 OI1h
    TPP9h P5 I2 CCP1h T4 CCP3h O1 PO5 PPO9h PPO5h P1 AFz PO6 PO3 O2 CPP5h FFC1h
    FCC4h FFT7h FFC2h FFC4h Cz TP7 Fpz FTT10h PO7 CPP3h P4 P2 F8 CPz FCC3h FFC3h FT7
    I1 TTP8h AFF6h CCP5h C6 PPO1 PO8 C3 POO4h TPP7h F7 T9 TP9 T10 TP10 POO1 POO2
    PPO1h PPO2h
""".split()
# Slots of the small/base/large embedding, whose names are the vocabulary above.
_CHANNELS_VOCAB_SIZE = 145
# Upper-cased electrode name -> slot, for a case-insensitive lookup of ``chs_info`` names.
_CHANNEL_INDEX = {name.upper(): i for i, name in enumerate(STEEGFORMER_CHANNEL_ORDER)}
# largeV2's slot of HBN's HydroCel-129 sensor ``E{i + 1}``: ``HBN_MODEL_CHANIDX``
# of LiuyinYang1101/STEEGFormer (MIT), eeg_foundation_2025/utils/models_vit_eeg.py
# at 5dde2fc383e2d5fd3416d7edfbc6c315e1212de5 (release ST-EEGFormer-largeV2).
_HBN_CHANNEL_SLOTS = [
    142, 39, 13, 54, 143, 14, 144, 145, 60, 146, 25, 147, 18, 112, 148, 100, 149,
    150, 42, 151, 152, 6, 86, 71, 153, 37, 72, 49, 70, 0, 154, 155, 133, 122, 156,
    130, 85, 45, 157, 158, 20, 84, 159, 134, 65, 111, 51, 160, 161, 162, 90, 74,
    163, 164, 119, 165, 135, 41, 166, 99, 167, 1, 168, 24, 114, 169, 102, 170, 171,
    95, 172, 63, 173, 174, 5, 175, 58, 176, 177, 178, 179, 180, 103, 181, 117, 182,
    46, 183, 184, 129, 185, 116, 62, 186, 29, 21, 23, 52, 187, 137, 188, 16, 127,
    2, 10, 189, 190, 68, 191, 192, 75, 34, 193, 136, 194, 22, 19, 195, 196, 197, 87,
    118, 3, 11, 198, 199, 200, 201, 110,
]  # fmt: skip
# Names resolved for each released ``n_chans_pos``: small/base/large and largeV2.
_CHANNEL_INDEX_BY_N_CHANS_POS = {
    _CHANNELS_VOCAB_SIZE: _CHANNEL_INDEX,
    256: _CHANNEL_INDEX | {f"E{i + 1}": s for i, s in enumerate(_HBN_CHANNEL_SLOTS)},
}


class _TemporalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding over temporal patches.

    Standard sine/cosine encoding (Vaswani et al., 2017). Position ``0`` is
    reserved for the CLS token, so the ``seq`` temporal patches use positions
    ``1..seq`` (matching the released checkpoints).

    Parameters
    ----------
    embed_dim : int
        Token embedding dimension (must be even).
    max_len : int
        Maximum number of positions (CLS token included).
    """

    def __init__(self, embed_dim: int, max_len: int = 2048):
        super().__init__()
        self.max_len = max_len
        pe = sinusoidal_positional_encoding(max_len, embed_dim)
        # Non-persistent: deterministic, regenerated identically at init.
        self.register_buffer("pe", pe, persistent=False)

    def cls_token_encoding(self) -> torch.Tensor:
        # Encoding at position 0, shape (embed_dim,).
        return self.pe[0]

    def forward(self, seq: int) -> torch.Tensor:
        if seq + 1 > self.max_len:
            raise ValueError(
                f"Too many temporal patches ({seq}) for max_len={self.max_len}; "
                "increase max_len."
            )
        # Positions 1..seq (position 0 is reserved for the CLS token) ->
        # (1, seq, 1, embed_dim) to broadcast over batch and channels.
        return self.pe[1 : seq + 1][None, :, None]


class _ChannelPositionalEmbed(nn.Module):
    """Learned channel positional embedding over a shared montage vocabulary.

    The reference model does not learn one vector *per input channel* but one
    vector per entry of a fixed **montage vocabulary** of ``n_vocab`` standard
    electrode positions (145 in Yang et al.). Each input channel is mapped to
    its slot in that vocabulary, so the same electrode shares its embedding
    across datasets with different channel sets. Zero initialisation means the
    model starts as if there were no channel embedding and learns it from data.

    Parameters
    ----------
    n_vocab : int
        Size of the shared montage vocabulary (number of known electrode slots).
    embed_dim : int
        Token embedding dimension.
    """

    def __init__(self, n_vocab: int, embed_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(n_vocab, embed_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize this block's weights."""
        nn.init.zeros_(self.embedding.weight)

    def forward(self, channel_indices: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(channel_indices)  # (n_chans, embed_dim)
        # -> (1, 1, n_chans, embed_dim) to broadcast over batch and patches.
        return emb[None, None]
