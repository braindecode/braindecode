# Authors: Tashin Ahmed <tashinahmed@aol.com>
#
# License: BSD (3-clause)
#
# Original implementation, ported from the Nervation-ChromoFormer reference of
# the NeuralBench benchmark (facebookresearch/neuroai pull request 462, branch
# ``nervation-chromoformer``).

from __future__ import annotations

import numpy as np
import torch
from pydantic import PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    check_divisible,
)


class ChromoFormer(EEGModuleMixin, nn.Module):
    r"""ChromoFormer, a dual-stream spatio-temporal decoder for fNIRS windows
    (Nervation, 2026; preprint in preparation).

    :bdg-info:`Attention/Transformer` :bdg-dark-line:`Channel`

    .. figure:: ../_static/model/chromo_former_arch.png
       :align: center
       :alt: ChromoFormer architecture
       :width: 900px

       The two streams read the same window: Stream A convolves across
       channels and time, Stream B encodes every channel separately and mixes
       them with a spatial Transformer; the two embeddings are fused by an MLP
       head (original artwork for this port).

    .. versionadded:: 2.2

    Two independent encoders read the same window of HbO/HbR channels
    (Nervation-ChromoFormer of the NeuralBench benchmark):

    * **Stream A** convolves across channels and time with multi-scale
      ``Conv1d`` kernels, which captures fast lateralised and regional
      haemodynamic patterns (motor imagery, mental arithmetic, audiovisual
      stimulation).
    * **Stream B** is channel-agnostic per channel: a multi-scale temporal
      stem, temporal-bin statistics and optional 3-D optode positions are
      projected to one token per channel, mixed by a Transformer across
      channels and pooled by attention, which captures global haemodynamic
      states (pain, workload, clinical groups).

    The two stream embeddings are LayerNorm-ed, concatenated and fused by an
    MLP; during training each stream is dropped out independently, so the head
    never depends on both. The model is task-specific and trains from scratch
    by default; Stream B can be initialised from the masked-channel
    reconstruction checkpoint of the reference benchmark configuration with
    ``pretrained_path``.

    .. rubric:: Architecture Overview

    With :math:`B` the batch size, :math:`C` = ``n_chans``, :math:`T` =
    ``n_times``, :math:`D` = ``embed_dim`` and :math:`K` = ``n_time_bins``::

        x                                                       (B, C, T)
        - Stream A (if use_conv_stream):
          - conv stems, short + long                            (B, D, T) + (B, D, T)
          - conv_block1, residual conv_block2                   (B, D, T)
          - avg/max pool, conv_fuse                             (B, D)
        - Stream B:
          - per-channel temporal branches                       (B * C, S * len(kernels), T)
          - temporal_norm, activation, K time bins              (B, C, K * S * len(kernels) + 2)
          - channel_proj                                        (B, C, D)
          - optode positions or channel embedding               (B, C, D)
          - n_layers spatial Transformer blocks                 (B, C, D)
          - attentive pooling                                   (B, D)
        - LayerNorm per stream, stream dropout, fuse_proj       (B, D)
        - final_layer                                           (B, n_outputs)

    .. rubric:: Macro Components

    - ``ChromoFormer.conv_stem_short``, ``ChromoFormer.conv_stem_long``,
      ``ChromoFormer.conv_block1``, ``ChromoFormer.conv_block2``,
      ``ChromoFormer.conv_fuse`` **Stream A** (cross-channel Conv1d).

      *Operations.* Two stems of kernel 5 and 11 sample the whole channel axis
      at once and their sums pass a GroupNorm/GELU/dropout block, a residual
      second block, then an average and a max pooling whose outputs the fusion
      linear joins.

      *Role.* The only stage that reads the spatial arrangement of the
      channels: its first filters carry the cross-channel weights, so it
      captures lateralised and regional patterns.

    - ``ChromoFormer.temporal_branches``, ``ChromoFormer.temporal_norm``,
      ``ChromoFormer.channel_proj`` **Stream B temporal stem** (per channel).

      *Operations.* Every channel row is padded, encoded alone by one small
      convolution per kernel of ``temporal_kernels``, normalised over the
      branches, cut into ``n_time_bins`` average bins and projected, with the
      per-channel mean and second-half slope appended, to one token.

      *Role.* A channel-agnostic temporal encoder: the weights are shared over
      the channels, so any montage size is accepted.

    - ``ChromoFormer.pos_mlp``, ``ChromoFormer.channel_emb``
      **Optode positions.**

      *Operations.* With ``chs_info`` positions, the channel midpoints go
      through an MLP and are added to the tokens; without them a learned
      embedding of the channel index is added instead.

      *Role.* The identity of a channel inside Stream B.

    - ``ChromoFormer.spatial_blocks``, ``ChromoFormer.pool``
      **Spatial Transformer.**

      *Operations.* ``n_layers`` pre-norm Transformer blocks mix the channel
      tokens, and a learned-query attention pools them into one embedding.

      *Role.* The global haemodynamic read-out.

    - ``ChromoFormer.norm_a``, ``ChromoFormer.norm_b``,
      ``ChromoFormer.fuse_proj``, ``ChromoFormer.final_layer``
      **Fusion head.**

      *Operations.* Each stream embedding is LayerNorm-ed, both are
      concatenated, projected by an MLP and classified.

      *Role.* In training, one of the two normalised embeddings is zeroed with
      probability ``stream_drop_prob`` (each stream half of that probability),
      so the head never depends on both streams.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Multi-scale convolutions (11 and 5 samples across
      channels; ``temporal_kernels`` per channel) and ``n_time_bins`` average
      bins, which reads a hemodynamic response at its own pace.
    - **Spatial.** Stream A mixes all channels; Stream B attends across
      channels, conditioned on 3-D optode midpoints when ``chs_info`` gives
      them and on a channel-index embedding otherwise.
    - **Spectral.** None.
    - **Chromophores.** HbO and HbR are ordinary rows, in the order used in
      training: the benchmark stacks all HbO rows before the HbR rows,
      ``HbO_1, ..., HbO_C, HbR_1, ..., HbR_C``.

    .. rubric:: Additional Mechanisms

    - **Missing samples.** A NaN or inf marks a missing sample and is read as
      zero. The reference receives finite benchmark inputs and has no explicit
      mask.
    - **Long inputs.** The per-channel rows are padded in row chunks of
      ``pad_row_chunk_size``, because one reflect-pad kernel over all
      :math:`B \cdot C` rows exceeds CUDA's 65,535 grid limit on the benchmark
      runs (1,134 channels at batch 64). Chunked and unchunked padding are
      bitwise equal.
    - **Reference.** This class ports the reference implementation of the
      NeuralBench pull request unchanged: with the same seed it draws the same
      weights, and the same weights give the same logits. Deviations: the
      reference drops an attention head silently when ``embed_dim`` is not
      divisible by ``n_heads``, here that raises; the reference branch of the
      stream dropout draws on the host, here the draw stays on the device; the
      reference names its head ``head``, here ``final_layer``.

    .. rubric:: Pretrained weights

    None are re-hosted on the Braindecode Hub. ``pretrained_path`` loads a
    local checkpoint of the reference masked-channel Stream-B pretraining:
    every key that matches is loaded, so Stream A and the head stay at their
    initialization when the checkpoint does not contain them, as in the
    benchmark configuration.

    Parameters
    ----------
    embed_dim : int, default=64
        Width of every stream, token and head (``d_model`` in the reference).
    n_layers : int, default=2
        Spatial Transformer blocks of Stream B.
    n_heads : int, default=4
        Heads of every attention. It must divide ``embed_dim``.
    drop_prob : float, default=0.3
        Dropout probability inside the streams and the fusion head
        (``dropout`` in the reference).
    stream_drop_prob : float, default=0.25
        Probability, in training only, that one of the two normalised stream
        embeddings is zeroed before the fusion.
    n_time_bins : int, default=8
        Average temporal bins of Stream B.
    temporal_kernels : tuple of int, default=(3, 7, 15)
        Kernel lengths of the per-channel temporal branches of Stream B.
    stem_channels : int, default=8
        Output channels of each per-channel temporal branch.
    conv_norm_groups : int, default=8
        Groups requested for the GroupNorm of Stream A; the effective count is
        capped to ``embed_dim`` and lowered until it divides it.
    conv_kernel_sizes : tuple of int, default=(5, 11, 5)
        Kernel lengths of the two Stream A stems (short, long) and of the
        residual second block, in samples; odd lengths keep the symmetric
        padding of the reference.
    use_conv_stream : bool, default=True
        Build and run Stream A. With ``False``, the head reads Stream B alone.
    pad_row_chunk_size : int, default=32768
        Rows per reflect-pad launch in Stream B (see Long inputs).
    activation : type[nn.Module], default=nn.GELU
        Activation of the streams, the Transformer blocks and the fusion head.
    mlp_ratio : float, default=4.0
        Hidden width of the Transformer feed-forward, as a multiple of
        ``embed_dim``.
    pretrained_path : str or None, default=None
        Local checkpoint of the reference Stream-B pretraining, loaded with
        ``load_state_dict(strict=False)`` after construction.
    """

    _time_axis = "free"
    _channel_axis = "fixed"  # fixed: conv_stem_short.weight

    def __init__(
        self,
        # Braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model-specific parameters
        embed_dim: PositiveInt = 64,
        n_layers: PositiveInt = 2,
        n_heads: PositiveInt = 4,
        drop_prob: Probability = 0.3,
        stream_drop_prob: Probability = 0.25,
        n_time_bins: PositiveInt = 8,
        temporal_kernels: tuple[PositiveInt, ...] = (3, 7, 15),
        stem_channels: PositiveInt = 8,
        conv_norm_groups: PositiveInt = 8,
        conv_kernel_sizes: tuple[PositiveInt, PositiveInt, PositiveInt] = (5, 11, 5),
        use_conv_stream: bool = True,
        pad_row_chunk_size: PositiveInt = 32768,
        activation: type[nn.Module] = nn.GELU,
        mlp_ratio: PositiveFloat = 4.0,
        pretrained_path: str | None = None,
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

        # Parameters
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.drop_prob = drop_prob
        self.stream_drop_prob = stream_drop_prob
        self.n_time_bins = n_time_bins
        self.temporal_kernels = tuple(temporal_kernels)
        self.stem_channels = stem_channels
        self.conv_kernel_sizes = tuple(conv_kernel_sizes)
        self.use_conv_stream = use_conv_stream
        self.pad_row_chunk_size = pad_row_chunk_size
        self.mlp_ratio = mlp_ratio

        # Checkers
        # Every attention splits the embed_dim features evenly over its heads.
        # The reference lowered n_heads to 1 instead; here that raises.
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        stem_short, stem_long, refine = self.conv_kernel_sizes
        # A group count must divide the width it normalizes: the reference
        # caps the requested groups to embed_dim and lowers until it divides
        norm_groups = min(conv_norm_groups, embed_dim)
        while embed_dim % norm_groups != 0:
            norm_groups -= 1

        # Optode positions: the channel midpoints of chs_info (MNE stores the
        # midpoint in loc[0:3]); without usable positions Stream B falls back
        # to a learned embedding of the channel index
        positions = self._positions_from_chs_info(self._chs_info)
        self.use_position_encoding = positions is not None
        if positions is None:
            positions = torch.zeros(self.n_chans, 3)
        self.register_buffer(
            "channel_positions", positions, persistent=False
        )  # (C, 3), not part of the state_dict

        # --- Stream A: cross-channel spatio-temporal Conv1d ---
        # Two stems read all C rows with short and long kernels; their sums
        # are the multi-scale input of the residual conv block
        self.conv_stem_short = nn.Conv1d(
            self.n_chans, embed_dim, kernel_size=stem_short, padding=stem_short // 2
        )
        self.conv_stem_long = nn.Conv1d(
            self.n_chans, embed_dim, kernel_size=stem_long, padding=stem_long // 2
        )
        self.conv_block1 = nn.Sequential(
            nn.GroupNorm(norm_groups, embed_dim),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=refine, padding=refine // 2),
            nn.GroupNorm(norm_groups, embed_dim),
            activation(),
            nn.Dropout(drop_prob),
        )
        # Joins the average-pooled and max-pooled stream summaries
        self.conv_fuse = nn.Linear(embed_dim * 2, embed_dim)

        # --- Stream B: per-channel temporal stem + spatial Transformer ---
        # One small convolution per kernel reads every channel row alone
        self.temporal_branches = nn.ModuleList(
            nn.Conv1d(1, stem_channels, kernel_size=kernel, padding=0)
            for kernel in self.temporal_kernels
        )
        n_feat = stem_channels * len(self.temporal_kernels)
        # One group per branch, so the branches are normalized separately
        self.temporal_norm = nn.GroupNorm(len(self.temporal_kernels), n_feat)
        self.temporal_act = activation()
        # K bins, the channel mean and the second-half slope are the token
        # statistics projected to one token per channel
        self.channel_proj = nn.Sequential(
            nn.Linear(n_feat * n_time_bins + 2, embed_dim),
            nn.LayerNorm(embed_dim),
            activation(),
            nn.Dropout(drop_prob),
        )
        # Optode midpoints to token space
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, embed_dim),
            activation(),
            nn.Linear(embed_dim, embed_dim),
        )
        # Fallback identity of a channel without positions
        self.channel_emb = nn.Embedding(self.n_chans, embed_dim)
        # The spatial Transformer: n_layers blocks over the channel tokens
        self.spatial_blocks = nn.ModuleList(
            _TransformerBlock(embed_dim, n_heads, drop_prob, mlp_ratio, activation)
            for _ in range(n_layers)
        )
        self.pool = _AttentivePool(embed_dim, n_heads=1)

        # --- Fusion head: one LayerNorm per stream, the MLP fusion, the head
        self.norm_a = nn.LayerNorm(embed_dim)
        self.norm_b = nn.LayerNorm(embed_dim)
        self.fuse_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)
        # The adaptive time pooling accepts any window length
        self._min_n_times = 1

        # Optional Stream-B initialization from the reference pretraining:
        # keys that match load, the rest (Stream A, a head of another width)
        # keep their initialization, as in the benchmark configuration
        if pretrained_path is not None:
            state = torch.load(pretrained_path, map_location="cpu", weights_only=True)
            self.load_state_dict(state, strict=False)

    @staticmethod
    def _positions_from_chs_info(chs_info: list[dict] | None) -> torch.Tensor | None:
        """``(C, 3)`` channel midpoints of ``chs_info``, or ``None``.

        MNE stores the source in ``loc[3:6]``, the detector in ``loc[6:9]`` and
        their midpoint in ``loc[0:3]``. Positions are used only when every
        channel has finite ones, all or nothing.
        """
        if not chs_info:
            return None
        locs = []
        for channel in chs_info:
            loc = channel.get("loc")
            if loc is None:
                return None
            locs.append(np.asarray(loc, dtype=np.float64)[:3])
        midpoints = np.stack(locs)
        if not np.isfinite(midpoints).all():
            return None
        return torch.tensor(midpoints, dtype=torch.float32)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Forward pass of the ChromoFormer model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape ``(batch_size, n_chans, n_times)``, HbO
            rows stacked before HbR rows as in training. A non-finite value
            (NaN or inf) marks a missing sample and is read as zero.
        return_features : bool, default=False
            If True, return the input of ``final_layer`` (the fused embedding,
            or the Stream B embedding without Stream A) instead of the logits.

        Returns
        -------
        torch.Tensor or dict
            Output tensor with shape ``(batch_size, n_outputs)``, or
            ``{"features": (batch_size, embed_dim), "cls_token": None}`` with
            ``return_features=True``.
        """
        # Shapes use the symbols of the class docstring: C rows, T samples,
        # D = embed_dim, K = n_time_bins.

        # Missing samples (NaN or inf) are read as zero
        # (batch, C, T), unchanged
        x = x.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
        if x.dim() != 3:  # flat time inputs reshape to the declared window
            x = x.reshape(x.shape[0], self.n_chans, -1)
        batch, n_chans, n_times = x.shape

        # --- Stream A: cross-channel spatio-temporal Conv1d ---
        if self.use_conv_stream:
            # Multi-scale stems over all the rows, added sample-wise
            # (batch, C, T) -> (batch, D, T), twice
            h_a = self.conv_stem_short(x) + self.conv_stem_long(x)
            # Norm/activation/dropout, then the residual second block
            # (batch, D, T), unchanged
            h_a = self.conv_block1(h_a)
            h_a = h_a + self.conv_block2(h_a)
            # Two window summaries of the stream
            # (batch, D, T) -> (batch, D), twice
            avg_a = nn.functional.adaptive_avg_pool1d(h_a, 1).squeeze(-1)
            max_a = nn.functional.adaptive_max_pool1d(h_a, 1).squeeze(-1)
            # The Stream A embedding
            # (batch, 2D) -> (batch, D)
            feat_a = self.conv_fuse(torch.cat([avg_a, max_a], dim=-1))

        # --- Stream B: per-channel temporal stem + spatial Transformer ---
        # The channel means
        # (batch, C, T) -> (batch, C, 1)
        ch_mean = x.mean(dim=2, keepdim=True)
        # The slope: second-half mean minus first-half mean
        # (batch, C, 1)
        mid = max(1, n_times // 2)
        ch_slope = x[:, :, mid:].mean(dim=2, keepdim=True) - x[:, :, :mid].mean(
            dim=2, keepdim=True
        )

        # One row per channel: the temporal branches run per channel
        # (batch, C, T) -> (batch * C, 1, T)
        x_flat = x.reshape(batch * n_chans, 1, n_times)
        branch_feats = []
        for conv in self.temporal_branches:
            kernel = conv.kernel_size[0]
            pad = kernel // 2
            # Reflect outside the window, replicate when the window is short
            mode = "replicate" if n_times <= pad else "reflect"
            # Chunked rows: one pad kernel over all B*C rows exceeds CUDA's
            # 65,535 grid limit (see Long inputs); chunks are bitwise equal
            x_pad = torch.cat(
                [
                    nn.functional.pad(chunk, (pad, pad), mode=mode)
                    for chunk in x_flat.split(self.pad_row_chunk_size, dim=0)
                ],
                dim=0,
            )
            # (batch * C, stem_channels, T)
            branch_feats.append(conv(x_pad))
        # The branch features, one group per branch
        # (batch * C, stem_channels * branches, T)
        h = torch.cat(branch_feats, dim=1)
        h = self.temporal_act(self.temporal_norm(h))

        # K average bins per channel: the temporal signature of the window
        # (batch * C, S, T) -> (batch, C, K * S)
        h_bins = nn.functional.adaptive_avg_pool1d(h, self.n_time_bins).reshape(
            batch, n_chans, -1
        )
        # Bins + mean + slope projected to one token per channel
        # (batch, C, K * S + 2) -> (batch, C, D)
        tokens = self.channel_proj(torch.cat([h_bins, ch_mean, ch_slope], dim=-1))

        # The identity of every channel: optode midpoints, or the learned
        # embedding of the channel index without positions
        if self.use_position_encoding:
            # (C, 3) -> (C, D), broadcast over the batch
            pos_enc = self.pos_mlp(self.channel_positions.to(x.dtype))
            tokens = tokens + pos_enc.unsqueeze(0)
        else:
            # (C,) -> (C, D), broadcast over the batch
            idx = torch.arange(n_chans, device=x.device)
            tokens = tokens + self.channel_emb(idx).unsqueeze(0)

        # The spatial Transformer over the channel tokens
        # (batch, C, D), unchanged
        for block in self.spatial_blocks:
            tokens = block(tokens)
        # The Stream B embedding: one learned query attends the tokens
        # (batch, C, D) -> (batch, D)
        feat_b = self.pool(tokens)

        # --- Fusion head: one LayerNorm per stream, stream dropout, MLP ---
        # (batch, D), unchanged
        fb = self.norm_b(feat_b)
        if not self.use_conv_stream:
            features = fb
        else:
            # (batch, D), unchanged
            fa = self.norm_a(feat_a)
            if self.training and self.stream_drop_prob > 0.0:
                # One device-side draw decides which stream is dropped: each
                # of the two halves of stream_drop_prob zeros one stream. The
                # reference drew the same probability on the host
                r = torch.rand((), device=x.device)
                drop_a = (r < self.stream_drop_prob / 2.0).to(fb.dtype)
                drop_b = (
                    (r >= self.stream_drop_prob / 2.0) & (r < self.stream_drop_prob)
                ).to(fb.dtype)
                fa = fa * (1.0 - drop_a)
                fb = fb * (1.0 - drop_b)
            # The fused embedding
            # (batch, 2D) -> (batch, D)
            features = self.fuse_proj(torch.cat([fa, fb], dim=-1))

        if return_features:
            return {"features": features, "cls_token": None}

        # The logits of the window
        # (batch, D) -> (batch, n_outputs)
        return self.final_layer(features)

    def reset_head(self, n_outputs: int) -> None:
        self._set_n_outputs(n_outputs)
        # A new classifier over the same embed_dim features, with PyTorch's
        # default initialization, as in the constructor
        self.final_layer = nn.Linear(self.final_layer.in_features, n_outputs)


class _TransformerBlock(nn.Module):
    """Pre-norm Transformer block over the channel tokens of Stream B.

    Private copy of the standard pre-norm block: the parameter layout and
    creation order match the NeuralBench reference implementation, so a seed
    draws the same weights and the released benchmark checkpoints load.

    Input ``(batch, n_tokens, embed_dim)`` -> output
    ``(batch, n_tokens, embed_dim)``.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        drop_prob: float,
        mlp_ratio: float,
        activation: type[nn.Module],
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, n_heads, batch_first=True, dropout=drop_prob
        )
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            activation(),
            nn.Dropout(drop_prob),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(drop_prob),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention over the tokens, pre-norm residual
        # (batch, N, D), unchanged
        y = self.ln1(x)
        y, _ = self.attn(y, y, y)
        x = x + y
        # Feed-forward, pre-norm residual
        # (batch, N, D), unchanged
        x = x + self.mlp(self.ln2(x))
        return x


class _AttentivePool(nn.Module):
    """Learned-query attention pooling of the channel tokens to one embedding.

    One learned query attends the ``(batch, n_tokens, embed_dim)`` tokens and
    its first output row is the pooled ``(batch, embed_dim)`` embedding.
    ``n_heads=1``: the single query has no heads to split.
    """

    def __init__(self, embed_dim: int, n_heads: int):
        super().__init__()
        if embed_dim % n_heads != 0:
            n_heads = 1
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim, n_heads, batch_first=True, dropout=0.0
        )

    def reset_parameters(self) -> None:
        """Draw the query like the constructor does (std 0.02); the attention
        resets itself through its own ``_reset_parameters``."""
        nn.init.normal_(self.query, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        # The learned query, one per sample
        # (1, 1, D) -> (batch, 1, D)
        query = self.query.expand(batch, -1, -1)
        out, _ = self.attn(query, x, x)
        # (batch, 1, D) -> (batch, D)
        return out[:, 0, :]
