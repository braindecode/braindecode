# Authors: Kieren Yu, Ziyang Liu, Chang Huang, Jintai Chen and Kaishun Wu (original model)
#          SadMan ZaMaN (Braindecode adaptation)
#
# Code adapted from https://anonymous.4open.science/r/Neural-State-Prediction-7289/
# Copyright (c) 2026 kierenyyu
#
# License: MIT
from __future__ import annotations

from functools import partial
from typing import Dict, Optional, Union

import torch
from torch import Tensor, nn

from braindecode.functional import init_weights_
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import resolve_channel_indices, warn_if_sfreq_differs
from braindecode.modules import (
    FeedForwardBlock,
    PatchTokenizer,
    TimmAttention,
)
from braindecode.modules.channels import _ALIASES
from braindecode.modules.layers import Residual


class NSP(EEGModuleMixin, nn.Module, license="mit"):
    r"""NSP from Yu et al (2026) [nsp]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2

    Neural State Prediction (NSP) is a self-supervised framework that trains an
    EEG encoder to predict latent features of masked patches. This class is the
    encoder of the NSP-Large configuration, a Cascaded Spatial-Temporal
    Transformer (CST), followed by the mean-pooling classification head of the
    authors' code [nspcode]_. It does not contain the pretraining parts: the
    mask token, the predictor, the EMA target encoder and the losses. The
    authors released no weights, so the model starts from a random
    initialization.

    .. rubric:: Architecture Overview

    With ``C`` electrodes, ``T`` samples, ``P = T / patch_size`` patches and
    width ``D = embed_dim``:

    .. code-block:: text

       EEG (B, C, T)
       -> linear patch projection, LayerNorm     (B, C, P, D)
       -> + electrode identity and position      (B, C, P, D)
       -> 8x [spatial attention over C
              -> temporal attention over P
              -> SwiGLU feed-forward]            (B, P, C, D)
       -> LayerNorm                              (B, P, C, D)
       -> mean over P and C                      (B, D)
       -> Dropout, Linear                        (B, n_outputs)

    .. rubric:: Macro Components

    - ``NSP.patch_embed`` and ``NSP.patch_norm`` **Patch projection**

      *Operations.* One linear layer, shared by all electrodes, maps each
      non-overlapping patch of ``patch_size`` samples to ``D`` features, which a
      LayerNorm normalizes. *Role.* Gives one token per electrode and patch.

    - ``NSP.electrode_embedding`` **Electrode identity and position**

      *Operations.* Adds to every token of electrode :math:`c` a learned vector
      :math:`e_c` and two projections of its coordinates :math:`r_c`, one linear
      and one through a two-layer network (the "ACPE" of the reference):

      .. math::

         z_{c,p} = \mathrm{Dropout}(h_{c,p} + e_c + W r_c) + \mathrm{MLP}(r_c).

      *Role.* Attention over electrodes has no order of its own: these terms
      tell it which electrode a token comes from.

    - ``NSP.encoder`` **Cascaded Spatial-Temporal Transformer**

      *Operations.* Each block applies three pre-norm residual sub-layers in
      sequence, :math:`x \leftarrow x + f(\mathrm{LayerNorm}(x))`: attention
      over the electrodes of one patch, attention over the patches of one
      electrode, and a SwiGLU feed-forward network
      :math:`W_3(\mathrm{SiLU}(W_1 x) \odot W_2 x)`. *Role.* Mixes space, then
      time, at a cost of :math:`O(P C^2 + C P^2)` instead of the
      :math:`O(P^2 C^2)` of attention over all tokens.

    - ``NSP.final_layer`` **Classification head**

      *Operations.* Dropout and a linear layer on the mean of all tokens.
      *Role.* Gives one logit per class.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Rotary position encoding of the patch index in the temporal
      attention, which looks at past and future patches. The angles follow the
      input length, so windows of another length than ``n_times`` also run.
    - **Spatial.** Learned electrode vectors and electrode coordinates. The
      coordinates are the authors' fixed table of 19 electrodes; their norms go
      from 1 to 1.16, although the reference calls them unit-sphere positions.
      Positions in ``chs_info`` are not used.
    - **Spectral.** No explicit spectral encoding.

    .. rubric:: Additional Mechanisms

    - **Electrodes.** The model knows 19 electrodes of the 10-20 system: ``Fp1
      Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2`` (``T3 T4 T5 T6``
      are read as ``T7 T8 P7 P8``). With ``chs_info``, each channel gets the
      identity and position of its name, so any order or subset of these
      electrodes works. With ``n_chans`` alone, the channels are taken to be the
      first ``n_chans`` of this list. For any other montage, pass ``chs_info``
      and a ``channel_strategy``, which maps it onto the 19 electrodes.
      ``"zero"`` fills missing electrodes with zeros. The authors do the same,
      but first use some neighbors in their place (such as FC3 for F3).
    - **Preprocessing.** The authors pretrain on 6 s windows at 200 Hz, with a
      0.5-40 Hz band-pass, a 50 or 60 Hz notch filter, common average reference,
      clipping at 500 microvolts and a z-score per recording.
    - **Equivalence notes.** With the same weights, the features and logits match
      the authors' ``NSPModel.encode`` and ``ClassificationHead``.

    Parameters
    ----------
    patch_size : int, default=40
        Samples per patch (0.2 s at 200 Hz).
    embed_dim : int, default=512
        Token width ``D`` (reference ``d_model``). Must be a multiple of
        ``2 * num_heads``, since the rotary encoding rotates pairs of features.
    num_layers : int, default=8
        Number of spatial-temporal blocks (reference ``n_layers``).
    num_heads : int, default=8
        Heads of each attention (reference ``n_heads``).
    dim_feedforward : int, default=2048
        Hidden width of the feed-forward network (reference ``d_ffn``).
    position_dim : int, default=64
        Hidden width of the network on the electrode coordinates (reference
        ``acpe_embed_dim``).
    activation : type of nn.Module, default=nn.SiLU
        Gate activation of the feed-forward network.
    position_activation : type of nn.Module, default=nn.GELU
        Activation of the network on the electrode coordinates.
    drop_prob : float, default=0.1
        Dropout on the tokens, the attention weights and the feed-forward output
        (reference ``dropout``).
    head_drop_prob : float, default=0.3
        Dropout before the classification layer, as in the authors' fine-tuning
        configuration.
    embedding_init_std : float, default=0.02
        Standard deviation of the initial electrode vectors.
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How :class:`~braindecode.modules.PatchTokenizer` treats a time axis that
        is not a multiple of ``patch_size`` (right zero-pad, crop, or raise). The
        reference only runs on multiples.
    channel_strategy : str, default="native"
        How to map another montage onto the 19 electrodes.
    channel_strategy_kwargs : dict or None, default=None
        Options for :class:`~braindecode.modules.ChannelLayer`.

    References
    ----------
    .. [nsp] Yu, K., Liu, Z., Huang, C., Chen, J., & Wu, K. (2026). Neural State
       Prediction: Obstructing Shortcut Learning in EEG Foundation Models.
       https://arxiv.org/abs/2609.31167
    .. [nspcode] Authors' implementation (MIT):
       https://anonymous.4open.science/r/Neural-State-Prediction-7289/
    """

    _time_axis = "free"
    _channel_axis = "fixed"  # fixed: one electrode identity per input channel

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
        patch_size: int = 40,
        embed_dim: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        position_dim: int = 64,
        activation: type[nn.Module] = nn.SiLU,
        position_activation: type[nn.Module] = nn.GELU,
        drop_prob: float = 0.1,
        head_drop_prob: float = 0.3,
        embedding_init_std: float = 0.02,
        on_non_divisible: str = "pad",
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
        for name, size in (
            ("patch_size", patch_size),
            ("embed_dim", embed_dim),
            ("num_layers", num_layers),
            ("num_heads", num_heads),
            ("dim_feedforward", dim_feedforward),
            ("position_dim", position_dim),
        ):
            if size < 1:
                raise ValueError(f"{name} must be positive, got {size}.")
        if embed_dim % (2 * num_heads):
            raise ValueError(
                f"embed_dim ({embed_dim}) must be a multiple of 2 * num_heads "
                f"({2 * num_heads}): the rotary encoding rotates pairs of features."
            )
        for name, value in (
            ("drop_prob", drop_prob),
            ("head_drop_prob", head_drop_prob),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1, got {value}.")
        if embedding_init_std < 0:
            raise ValueError(
                f"embedding_init_std must not be negative, got {embedding_init_std}."
            )
        warn_if_sfreq_differs("NSP", self._sfreq, 200)
        self.embedding_init_std = embedding_init_std

        n_times = self._signal_param("n_times")  # None: any window length
        self.patch_embed = PatchTokenizer(
            patch_size,
            n_times=n_times or patch_size,
            emb_dim=embed_dim,
            learnable=True,
            on_non_divisible=on_non_divisible,
            projection="linear",
        )
        self.patch_norm = nn.LayerNorm(embed_dim)
        self.electrode_embedding = _ElectrodeEmbedding(
            electrodes=self._electrode_indices(),
            embed_dim=embed_dim,
            position_dim=position_dim,
            activation=position_activation,
            drop_prob=drop_prob,
        )
        self.encoder = nn.Sequential(
            *[
                _CSTBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dim_feedforward=dim_feedforward,
                    activation=activation,
                    drop_prob=drop_prob,
                    n_patches=self.patch_embed.n_patches(n_times) if n_times else None,
                )
                for _ in range(num_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(embed_dim)
        self.final_layer = nn.Sequential(
            nn.Dropout(head_drop_prob), nn.Linear(embed_dim, self.n_outputs)
        )
        # Input checks of the base class: windows on the patch grid
        self.on_non_divisible = on_non_divisible
        self._n_times_step = patch_size
        self._min_n_times = 1 if on_non_divisible == "pad" else patch_size

        self._init_parameters()

    def _electrode_indices(self) -> list[int]:
        """Index in the electrode table of each input channel."""
        names = list(_ELECTRODE_POSITIONS)
        chs_info = self._signal_param("chs_info")
        if chs_info is None:  # the first channels of the table, as the reference
            if self.n_chans > len(names):
                raise ValueError(
                    f"NSP has {len(names)} electrodes, got n_chans={self.n_chans}. "
                    "Pass chs_info and a channel_strategy to map another montage."
                )
            return list(range(self.n_chans))
        ch_names = [ch["ch_name"] for ch in chs_info]
        indices = resolve_channel_indices(
            [{"ch_name": _ALIASES.get(name.lower(), name)} for name in ch_names], names
        )
        if indices is None or len(set(indices)) != len(indices):
            raise ValueError(
                f"NSP needs distinct channels among {names}, got {ch_names}. Pass a "
                'channel_strategy (for example "spline") to map another montage.'
            )
        return indices

    def _init_parameters(self) -> None:
        """Initialization of the reference; the head keeps PyTorch's."""
        rule = {
            nn.Linear: nn.init.xavier_uniform_,
            nn.Embedding: partial(nn.init.normal_, std=self.embedding_init_std),
        }
        for name, child in self.named_children():
            if name != "final_layer":
                child.apply(partial(init_weights_, weights=rule, norms=()))

    def forward(
        self, x: Tensor, return_features: bool = False
    ) -> Union[Tensor, Dict[str, Optional[Tensor]]]:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            If True, return the encoder output instead of the logits.

        Returns
        -------
        torch.Tensor or dict
            Logits ``(batch, n_outputs)``; or, with features, ``{"features":
            (batch, n_patches, n_chans, embed_dim), "cls_token": None}``.
        """
        # Cut into patches and project them
        # x: (batch, n_chans, n_patches, embed_dim)
        x = self.patch_embed(x)
        # Normalize the features of each token, same shape
        x = self.patch_norm(x)
        # Add which electrode the token comes from and where it is, same shape
        x = self.electrode_embedding(x)
        # Put the patches first, as the encoder expects
        # x: (batch, n_patches, n_chans, embed_dim)
        x = x.transpose(1, 2)
        # Mix the electrodes, then the patches, in each block, same shape
        x = self.encoder(x)
        # Normalize the encoder output, same shape
        x = self.encoder_norm(x)
        if return_features:
            features: Dict[str, Optional[Tensor]] = {"features": x, "cls_token": None}
            return features
        # Average all tokens
        # x: (batch, embed_dim)
        x = x.mean(dim=(1, 2))
        # Classify
        # returns: (batch, n_outputs)
        return self.final_layer(x)


#: Electrode positions of the reference (``ELECTRODE_COORDS_10_20`` in its
#: ``acpe.py``), in its channel order, with the current names T7, T8, P7, P8.
_ELECTRODE_POSITIONS = {
    "Fp1": (-0.309, 0.951, -0.029),
    "Fp2": (0.309, 0.951, -0.029),
    "F7": (-0.809, 0.588, 0.000),
    "F3": (-0.309, 0.951, 0.588),
    "Fz": (0.000, 1.000, 0.309),
    "F4": (0.309, 0.951, 0.588),
    "F8": (0.809, 0.588, 0.000),
    "T7": (-1.000, 0.000, 0.000),
    "C3": (-0.309, 0.309, 0.951),
    "Cz": (0.000, 0.309, 1.000),
    "C4": (0.309, 0.309, 0.951),
    "T8": (1.000, 0.000, 0.000),
    "P7": (-0.809, -0.588, 0.000),
    "P3": (-0.309, -0.309, 0.951),
    "Pz": (0.000, -0.309, 1.000),
    "P4": (0.309, -0.309, 0.951),
    "P8": (0.809, -0.588, 0.000),
    "O1": (-0.309, -0.951, 0.588),
    "O2": (0.309, -0.951, 0.588),
}

NSP._channel_target = list(_ELECTRODE_POSITIONS)


class _ElectrodeEmbedding(nn.Module):
    """Add the identity and the position of its electrode to every token.

    1. Add a learned vector and a linear projection of the coordinates.
    2. Apply dropout.
    3. Add the output of a two-layer network on the coordinates.

    Shape: ``(batch, n_chans, n_patches, embed_dim)``, unchanged. The learned
    vectors cover all electrodes of the table, so the weights have the same
    shapes for any subset of them.
    """

    def __init__(
        self,
        electrodes: list[int],
        embed_dim: int,
        position_dim: int,
        activation: type[nn.Module],
        drop_prob: float,
    ) -> None:
        super().__init__()
        positions = torch.tensor(list(_ELECTRODE_POSITIONS.values()))
        index = torch.tensor(electrodes)
        # Both follow from the montage, so they are not saved
        self.register_buffer("electrodes", index, persistent=False)
        self.register_buffer("positions", positions[index], persistent=False)
        self.identity = nn.Embedding(len(positions), embed_dim)
        self.position_proj = nn.Linear(3, embed_dim, bias=False)
        self.dropout = nn.Dropout(drop_prob)
        self.position_mlp = nn.Sequential(
            nn.Linear(3, position_dim),
            activation(),
            nn.LayerNorm(position_dim),
            nn.Linear(position_dim, embed_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        # Learned vector of each electrode, repeated for every patch
        # identity: (n_chans, 1, embed_dim)
        identity = self.identity(self.electrodes).unsqueeze(1)
        # Linear projection of the coordinates, same shape as identity
        position = self.position_proj(self.positions).unsqueeze(1)
        # x: (batch, n_chans, n_patches, embed_dim)
        x = self.dropout(x + identity + position)
        # Two-layer projection of the coordinates, same shape as x after the sum
        return x + self.position_mlp(self.positions).unsqueeze(1)


class _CSTBlock(nn.Module):
    """Cascaded spatial-temporal block: three pre-norm residual sub-layers.

    1. Attention over the electrodes of each patch.
    2. Attention over the patches of each electrode, with rotary positions.
    3. Gated feed-forward network on each token.

    Shape: ``(batch, n_patches, n_chans, embed_dim)``, unchanged. The shared
    pre-norm blocks have one attention, and the shared criss-cross layers run
    both attentions in parallel on halves of the features.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dim_feedforward: int,
        activation: type[nn.Module],
        drop_prob: float,
        n_patches: int | None,
    ) -> None:
        super().__init__()
        self.spatial = Residual(
            nn.Sequential(
                nn.LayerNorm(embed_dim),
                TimmAttention(embed_dim, num_heads, attn_drop=drop_prob),
            )
        )
        self.temporal = Residual(
            nn.Sequential(
                nn.LayerNorm(embed_dim),
                TimmAttention(
                    embed_dim,
                    num_heads,
                    attn_drop=drop_prob,
                    rotary_runs=1,
                    rotary_run_len=n_patches,
                ),
            )
        )
        self.feed_forward = Residual(
            nn.Sequential(
                nn.LayerNorm(embed_dim),
                FeedForwardBlock(
                    embed_dim,
                    expansion=1,  # unused: hidden_features sets the width
                    drop_p=0.0,
                    activation=activation,
                    hidden_features=dim_feedforward,
                    gated=True,
                    bias=False,
                    output_drop_p=drop_prob,
                ),
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, n_patches, n_chans, embed_dim = x.shape
        # One sequence of electrodes per patch
        # x: (batch * n_patches, n_chans, embed_dim)
        x = x.reshape(batch * n_patches, n_chans, embed_dim)
        # Attention over the electrodes, same shape
        x = self.spatial(x)
        # Back to separate axes, then swap patches and electrodes
        # x: (batch, n_chans, n_patches, embed_dim)
        x = x.reshape(batch, n_patches, n_chans, embed_dim).transpose(1, 2)
        # One sequence of patches per electrode
        # x: (batch * n_chans, n_patches, embed_dim)
        x = x.reshape(batch * n_chans, n_patches, embed_dim)
        # Attention over the patches, same shape
        x = self.temporal(x)
        # Feed-forward network on each token, same shape
        x = self.feed_forward(x)
        # Back to separate axes, then swap electrodes and patches
        # returns: (batch, n_patches, n_chans, embed_dim)
        return x.reshape(batch, n_chans, n_patches, embed_dim).transpose(1, 2)
