# Authors: Mansooreh Montazerin, Sima Zabihi, Elahe Rahimian, Arash Mohammadi, Farnoosh Naderkhani (original paper)
#          Braindecode developers (independent implementation)
#
# License: BSD-3-Clause

from __future__ import annotations

from functools import partial
from typing import Annotated

import torch
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import check_n_chans, init_weights_
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Probability
from braindecode.modules import PreNormBlock, TimmAttention, TimmMlp


class ViTHGR(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""ViT-HGR from Montazerin et al. (2022/2023) [montazerin2023vithgr]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    :Application: Gesture recognition (sEMG)
    :Modality: sEMG
    :Task: Prediction
    :Sampling rate: 2048 Hz
    :Inputs: n_chans, n_outputs, n_times

    .. versionadded:: 2.2

    Vision Transformer for Hand Gesture Recognition (ViT-HGR) adapts a compact
    Vision Transformer to high-density surface electromyography (HD-sEMG) arrays
    for multi-gesture myoelectric decoding [montazerin2022embc]_,
    [montazerin2023vithgr]_. Given a multi-channel HD-sEMG window
    :math:`(B, C, T)`, electrode channels are arranged into a 2-D spatial grid
    :math:`(R_{\mathrm{grid}} \times W_{\mathrm{grid}} = C)` to form a 4-D
    spatio-temporal image :math:`(B, R_{\mathrm{grid}}, T, W_{\mathrm{grid}})`,
    tokenized into non-overlapping 2-D patches via a strided convolution,
    augmented with a learnable ``[CLS]`` token and positional embeddings, and
    classified after ``depth`` pre-norm self-attention blocks.

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/vithgr_arch.png
        :align: center
        :alt: ViTHGR architecture
        :width: 100%

    In the reference 128-channel HD-sEMG configuration (two :math:`8 \times 8`
    flexor and extensor grids concatenated into :math:`R_{\mathrm{grid}} = 8`
    rows by :math:`W_{\mathrm{grid}} = 16` columns over :math:`T = 128` samples
    at 2048 Hz), ``ViTHGR`` reshapes :math:`x` into :math:`(B, 8, 128, 16)`,
    extracts :math:`N_p = (T / P_t) \cdot (W_{\mathrm{grid}} / P_s)` patch
    tokens with a :math:`(P_t, P_s) = (8, 16)` 2-D convolution, prepends
    ``cls_token``, adds ``pos_embed``, runs ``depth`` ViT blocks, and reads out
    the normalized ``[CLS]`` embedding::

        x (B, C, T)
          -> reshape + permute to HD-sEMG grid -> (B, R_grid, T, W_grid)
          -> patch_proj: Conv2d(R_grid, D, kernel=(P_t, P_s), stride=(P_t, P_s))
             + flatten + transpose -> patch_tokens (B, N_p, D)
          -> prepend cls_token + add pos_embed + pos_drop -> (B, 1 + N_p, D)
          -> blocks: depth x PreNormBlock(TimmAttention, TimmMlp) -> (B, 1 + N_p, D)
          -> norm: LayerNorm(D) -> cls_token = tokens[:, 0] (B, D)   [return_features]
          -> final_layer: Linear(D, n_outputs) -> logits (B, n_outputs)

    .. rubric:: Macro Components

    - ``ViTHGR.patch_proj`` **2-D spatio-temporal patch tokenizer**

      *Operations.* Reshapes :math:`x \in \mathbb{R}^{B \times C \times T}` into
      :math:`(B, R_{\mathrm{grid}}, W_{\mathrm{grid}}, T)`, transposes to
      :math:`(B, R_{\mathrm{grid}}, T, W_{\mathrm{grid}})`, applies
      :class:`torch.nn.Conv2d` with kernel and stride
      ``(time_patch_size, resolved_spatial_patch)``, flattens the resulting
      :math:`(T / P_t, W_{\mathrm{grid}} / P_s)` patch grid, and transposes to
      :math:`(B, N_p, D)`.

      *Role.* Embeds simultaneous activity across all :math:`R_{\mathrm{grid}}`
      array rows and :math:`P_s` array columns over :math:`P_t` consecutive time
      samples into a single patch token of width ``embed_dim``.

    - ``ViTHGR.cls_token``, ``ViTHGR.pos_embed``, and ``ViTHGR.pos_drop`` **Sequence framing**

      *Operations.* Expands the learnable class token :math:`(1, 1, D)` across
      the batch, prepends it to the :math:`N_p` patch tokens, adds learnable
      1-D positional embeddings :math:`(1, 1 + N_p, D)`, and applies
      ``Dropout(drop_prob)``.

      *Role.* Provides a global summary slot and encodes spatio-temporal patch
      order for self-attention.

    - ``ViTHGR.blocks`` and ``ViTHGR.norm`` **Pre-norm Vision Transformer encoder**

      *Operations.* ``depth`` stacked :class:`~braindecode.modules.PreNormBlock`
      layers combining :class:`~braindecode.modules.TimmAttention`
      (``n_heads=8``, ``attn_drop_prob=0.27``, ``proj_drop=0.10``) and
      :class:`~braindecode.modules.TimmMlp` (hidden width
      :math:`\max(1, \lfloor D \cdot \text{mlp\_ratio} \rfloor)`, ``activation``
      default :class:`torch.nn.GELU`, ``drop=0.10``) with
      ``LayerNorm(eps=layer_norm_eps)``, followed by a final ``LayerNorm``.

      *Role.* Captures cross-patch motor-unit co-activation across time and
      electrode sub-arrays with shallow attention (``depth=1`` in
      [montazerin2023vithgr]_).

    - ``ViTHGR.final_layer`` **Gesture classification head**

      *Operations.* Linear projection :math:`\mathbb{R}^{D} \to
      \mathbb{R}^{\text{n\_outputs}}` applied to the normalized ``[CLS]`` token
      ``tokens[:, 0]``.

      *Role.* Maps the window-level gesture representation to class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** ``n_times`` must be a positive multiple of
      ``time_patch_size`` (:math:`P_t = 8`, 3.9 ms at 2048 Hz); temporal order
      across the :math:`T / P_t` frames is encoded via ``pos_embed`` and mixed
      globally by self-attention.
    - **Spatial:** factors :math:`C = R_{\mathrm{grid}} \cdot W_{\mathrm{grid}}`.
      When ``grid_rows=None``, uses the canonical :math:`8 \times 16` layout
      for 128-channel HD-sEMG (or :math:`(C / 16) \times 16` whenever
      :math:`16 \mid C`, and :math:`1 \times C` otherwise), and defaults
      ``spatial_patch_size`` to :math:`W_{\mathrm{grid}}` so arbitrary channel
      counts tile without manual grid tuning.
    - **Spectral:** operates directly on time-domain (or envelope-filtered /
      :math:`\mu`-law-compressed) sEMG waveforms without an internal STFT.

    .. rubric:: Additional Mechanisms

    - **Feature extraction:** ``model(x, return_features=True)`` returns
      ``{"features": norm_tokens[:, 1:], "embedding": cls_out, "cls_token":
      cls_out}`` where ``cls_out = norm_tokens[:, 0]`` matches the auxiliary
      ``cls_token_final`` returned alongside logits in [montazerin2023vithgr]_.
    - **Input requirements:** fixed ``(batch, n_chans, n_times)`` geometry with
      ``n_times >= time_patch_size`` and ``n_times % time_patch_size == 0``.

    Parameters
    ----------
    grid_rows : int or None, default=None
        Number of HD-sEMG electrode rows :math:`R_{\mathrm{grid}}` treated as
        2-D convolution input channels (``in_chans=8`` in [montazerin2023vithgr]_).
        Must divide ``n_chans`` when specified. When ``None``, defaults to
        ``n_chans // 16`` if ``n_chans % 16 == 0`` (giving ``8`` for 128-channel
        HD-sEMG) and ``1`` otherwise.
    time_patch_size : int, default=8
        Temporal patch height :math:`P_t` in samples (``patch_size[0]=8`` in
        [montazerin2023vithgr]_). Must divide ``n_times``.
    spatial_patch_size : int or None, default=None
        Spatial patch width :math:`P_s` across the :math:`W_{\mathrm{grid}} =
        \text{n\_chans} / R_{\mathrm{grid}}` grid columns
        (``patch_size[1]=16`` in [montazerin2023vithgr]_). When ``None``,
        defaults to :math:`W_{\mathrm{grid}}`.
    embed_dim : int, default=64
        Patch and Transformer token embedding dimension :math:`D`
        (``embed_dim=64`` in [montazerin2023vithgr]_). Must be divisible by
        ``n_heads``.
    depth : int, default=1
        Number of stacked Vision Transformer blocks (``depth=1`` in
        [montazerin2023vithgr]_).
    n_heads : int, default=8
        Number of self-attention heads (``n_heads=8`` in
        [montazerin2023vithgr]_).
    mlp_ratio : float, default=1.0
        Ratio of MLP hidden dimension to ``embed_dim`` (``mlp_ratio=1.0`` in
        [montazerin2023vithgr]_).
    qkv_bias : bool, default=False
        Include learnable biases on the fused QKV projection
        (``qkv_bias=False`` in [montazerin2023vithgr]_).
    drop_prob : float, default=0.10
        Dropout probability for positional embeddings, attention output
        projection, and MLP layers (``p=0.10`` in [montazerin2023vithgr]_).
    attn_drop_prob : float, default=0.27
        Dropout probability on the softmax attention weights
        (``attn_p=0.27`` in [montazerin2023vithgr]_).
    layer_norm_eps : float, default=1e-6
        ``eps`` argument for every :class:`torch.nn.LayerNorm` layer.
    init_std : float, default=0.02
        Truncated-normal standard deviation used in :meth:`_init_parameters` for
        ``cls_token``, ``pos_embed``, linear layers, and ``patch_proj``.
    activation : type[nn.Module], default=nn.GELU
        Activation class inside each :class:`~braindecode.modules.TimmMlp`
        block.

    References
    ----------
    .. [montazerin2022embc] Montazerin, M., Zabihi, S., Rahimian, E.,
       Mohammadi, A., & Naderkhani, F. (2022). ViT-HGR: Vision
       Transformer-based Hand Gesture Recognition from High Density Surface EMG
       Signals. 44th Annual International Conference of the IEEE Engineering in
       Medicine & Biology Society (EMBC), 5115-5119.
       https://doi.org/10.1109/EMBC48229.2022.9871489
    .. [montazerin2023vithgr] Montazerin, M., Rahimian, E., Naderkhani, F.,
       Atashzar, S. F., Yanushkevich, S., & Mohammadi, A. (2023).
       Transformer-based hand gesture recognition from instantaneous to fused
       neural decomposition of high-density EMG signals. Scientific Reports,
       13, 11000. https://doi.org/10.1038/s41598-023-36490-w
    """

    _time_axis = "fixed"
    _channel_axis = "fixed"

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
        grid_rows: PositiveInt | None = None,
        time_patch_size: PositiveInt = 8,
        spatial_patch_size: PositiveInt | None = None,
        embed_dim: PositiveInt = 64,
        depth: PositiveInt = 1,
        n_heads: PositiveInt = 8,
        mlp_ratio: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1.0,
        qkv_bias: bool = False,
        drop_prob: Probability = 0.10,
        attn_drop_prob: Probability = 0.27,
        layer_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        init_std: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 0.02,
        activation: type[nn.Module] = nn.GELU,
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

        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )
        if embed_dim % n_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by n_heads ({n_heads})."
            )

        self._min_n_times = time_patch_size
        if self.n_times < time_patch_size:
            raise ValueError(
                f"{type(self).__name__} needs at least {time_patch_size} time "
                f"samples and got n_times={self.n_times}."
            )
        if self.n_times % time_patch_size != 0:
            raise ValueError(
                f"n_times ({self.n_times}) must be divisible by "
                f"time_patch_size ({time_patch_size})."
            )

        if grid_rows is not None:
            if self.n_chans % grid_rows != 0:
                raise ValueError(
                    f"n_chans ({self.n_chans}) must be divisible by "
                    f"grid_rows ({grid_rows})."
                )
            resolved_rows = grid_rows
        else:
            # Canonical 16-column HD-sEMG dual-8x8 layout when divisible by 16
            resolved_rows = self.n_chans // 16 if self.n_chans % 16 == 0 else 1
        resolved_cols = self.n_chans // resolved_rows

        resolved_spatial_patch = (
            resolved_cols if spatial_patch_size is None else spatial_patch_size
        )
        if resolved_cols % resolved_spatial_patch != 0:
            raise ValueError(
                f"Grid column count ({resolved_cols}) must be divisible by "
                f"spatial_patch_size ({resolved_spatial_patch})."
            )

        self.grid_rows = grid_rows
        self.resolved_grid_rows = resolved_rows
        self.resolved_grid_cols = resolved_cols
        self.time_patch_size = time_patch_size
        self.spatial_patch_size = spatial_patch_size
        self.resolved_spatial_patch = resolved_spatial_patch
        self.embed_dim = embed_dim
        self.depth = depth
        self.n_heads = n_heads
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.drop_prob = drop_prob
        self.attn_drop_prob = attn_drop_prob
        self.layer_norm_eps = layer_norm_eps
        self.init_std = init_std
        self.activation = activation

        n_time_patches = self.n_times // time_patch_size
        n_spatial_patches = resolved_cols // resolved_spatial_patch
        self.n_patches = n_time_patches * n_spatial_patches

        # Strided 2-D patch embedding over (time, grid_cols) with grid_rows as input channels
        self.patch_proj = nn.Conv2d(
            in_channels=resolved_rows,
            out_channels=embed_dim,
            kernel_size=(time_patch_size, resolved_spatial_patch),
            stride=(time_patch_size, resolved_spatial_patch),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.n_patches, embed_dim))
        self.pos_drop = nn.Dropout(drop_prob)

        mlp_hidden_dim = max(1, int(embed_dim * mlp_ratio))
        norm_factory = partial(nn.LayerNorm, eps=layer_norm_eps)
        self.blocks = nn.ModuleList(
            [
                PreNormBlock(
                    dim=embed_dim,
                    attn=TimmAttention(
                        dim=embed_dim,
                        num_heads=n_heads,
                        qkv_bias=qkv_bias,
                        attn_drop=attn_drop_prob,
                        proj_drop=drop_prob,
                        exact=True,
                    ),
                    mlp=TimmMlp(
                        in_features=embed_dim,
                        hidden_features=mlp_hidden_dim,
                        out_features=embed_dim,
                        act_layer=activation,
                        drop=drop_prob,
                    ),
                    norm_layer=norm_factory,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Initialize token embeddings, patch projection, and Transformer weights."""
        trunc_init = partial(nn.init.trunc_normal_, std=self.init_std)
        self.apply(
            partial(
                init_weights_,
                weights={nn.Linear: trunc_init, nn.Conv2d: trunc_init},
            )
        )
        nn.init.trunc_normal_(self.cls_token, std=self.init_std)
        nn.init.trunc_normal_(self.pos_embed, std=self.init_std)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Classify an HD-sEMG window ``x`` or return patch and ``[CLS]`` tokens.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            If ``True``, return ``{"features": patch_tokens, "embedding":
            cls_token, "cls_token": cls_token}`` after ``self.norm``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Class logits ``(batch, n_outputs)``, or the feature dictionary when
            ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"ViTHGR expects a 3-D input (batch, n_chans, n_times), got {x.shape}."
            )
        check_n_chans(x, self.n_chans, "ViTHGR")
        if x.size(-1) != self.n_times:
            raise ValueError(
                f"ViTHGR expects n_times={self.n_times}, got {x.size(-1)}."
            )

        batch_size = x.size(0)
        # Arrange electrodes into 2-D HD-sEMG image: (B, R_grid, T, W_grid)
        grid = x.reshape(
            batch_size,
            self.resolved_grid_rows,
            self.resolved_grid_cols,
            self.n_times,
        ).permute(0, 1, 3, 2)

        # Tokenize 2-D spatio-temporal patches: (B, N_p, D)
        tokens = self.patch_proj(grid).flatten(2).transpose(1, 2)
        # Prepend learnable [CLS] token and add positional embeddings: (B, 1 + N_p, D)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = self.pos_drop(torch.cat((cls_tokens, tokens), dim=1) + self.pos_embed)

        # Contextualize tokens across stacked Vision Transformer blocks: (B, 1 + N_p, D)
        for block in self.blocks:
            tokens = block(tokens)

        # Final LayerNorm over sequence and [CLS] readout: (B, 1 + N_p, D) -> (B, D)
        tokens = self.norm(tokens)
        cls_out = tokens[:, 0]
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": tokens[:, 1:],
                "embedding": cls_out,
                "cls_token": cls_out,
            }
            return out

        # Project [CLS] representation to gesture class logits: (B, n_outputs)
        return self.final_layer(cls_out)
