# Authors: Robin Schirrmeister <robintibor@gmail.com>
#
# License: BSD (3-clause)
#
# ``FourierEmb`` and ``ChannelMerger`` below are re-implemented from
# ``neuraltrain.models.common`` (Meta Platforms, Inc., MIT License) to match the
# upstream attention scores numerically (parity-gated); shared by BrainModule
# and DANCE.
from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence

import torch
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from torch import Tensor, nn

from braindecode.functional import drop_path, sinusoidal_positional_encoding


class Ensure4d(nn.Module):
    """Ensure the input tensor has 4 dimensions.

    This is a small utility layer that repeatedly adds a singleton dimension at
    the end until the input has shape ``(batch, channels, time, 1)``.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import Ensure4d
    >>> module = Ensure4d()
    >>> outputs = module(torch.randn(2, 3, 10))
    >>> outputs.shape
    torch.Size([2, 3, 10, 1])
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        while len(x.shape) < 4:
            x = x.unsqueeze(-1)
        return x


class Chomp1d(nn.Module):
    """Remove samples from the end of a sequence.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import Chomp1d
    >>> module = Chomp1d(chomp_size=5)
    >>> inputs = torch.randn(2, 3, 20)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 3, 15])
    """

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def extra_repr(self) -> str:
        return "chomp_size={}".format(self.chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x.contiguous()
        return x[:, :, : -self.chomp_size].contiguous()


class TimeDistributed(nn.Module):
    """Apply module on multiple windows.

    Apply the provided module on a sequence of windows and return their
    concatenation.
    Useful with sequence-to-prediction models (e.g. sleep stager which must map
    a sequence of consecutive windows to the label of the middle window in the
    sequence).

    Parameters
    ----------
    module : nn.Module
        Module to be applied to the input windows. Must accept an input of
        shape (batch_size, n_channels, n_times).

    Examples
    --------
    >>> import torch
    >>> from torch import nn
    >>> from braindecode.modules import TimeDistributed
    >>> module = TimeDistributed(nn.Conv1d(3, 4, kernel_size=3, padding=1))
    >>> inputs = torch.randn(2, 5, 3, 20)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 5, 4])
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Sequence of windows, of shape (batch_size, seq_len, n_channels,
            n_times).

        Returns
        -------
        torch.Tensor
            Shape (batch_size, seq_len, output_size).
        """
        b, s, c, t = x.shape
        out = self.module(x.reshape(b * s, c, t))
        return out.reshape(b, s, -1)


class DropPath(nn.Module):
    """Drop paths, also known as Stochastic Depth, per sample.

    When applied in main path of residual blocks.

    Parameters
    ----------
    drop_prob: float (default=0.0)
        Drop path probability (should be in range 0-1).

    Notes
    -----
    Code copied and modified from VISSL facebookresearch:
    https://github.com/facebookresearch/vissl/blob/0b5d6a94437bc00baed112ca90c9d78c6ccfbafb/vissl/models/model_helpers.py#L676

    All rights reserved.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import DropPath
    >>> module = DropPath(drop_prob=0.2)
    >>> module.train()
    >>> inputs = torch.randn(2, 3, 10)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 3, 10])
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)

    # Utility function to print DropPath module
    def extra_repr(self) -> str:
        return f"p={self.drop_prob}"


class Residual(nn.Module):
    """Residual connection ``x + drop_path(fn(x))``.

    The usual pre-norm transformer sub-layer: the normalization, if any, is
    part of ``fn``.

    Parameters
    ----------
    fn : torch.nn.Module
        The sub-layer.
    drop_path : float
        Stochastic depth rate of the sub-layer's output (:class:`DropPath`).
        ``0`` (default) disables it.
    """

    def __init__(self, fn: nn.Module, drop_path: float = 0.0) -> None:
        super().__init__()
        self.fn = fn
        self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop_path(self.fn(x))


class PostNormResidual(nn.Module):
    """Post-norm residual connection ``LayerNorm(dropout(module(x)) + x)``.

    Parameters
    ----------
    module : torch.nn.Module
        The sub-layer.
    dim : int
        Size of the last dimension, normalized by the LayerNorm.
    drop_prob : float
        Dropout rate on the sub-layer's output.
    """

    def __init__(self, module: nn.Module, dim: int, drop_prob: float) -> None:
        super().__init__()
        self.module = module
        self.drop = nn.Dropout(drop_prob)
        self.layernorm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Every operation preserves (*, dim): module(x), dropout, residual sum,
        # then LayerNorm over dim (e.g. NICE uses (batch, embed_dim)).
        return self.layernorm(self.drop(self.module(x)) + x)


class PreNormBlock(nn.Module):
    """Pre-norm transformer block with timm's parameter names.

    ``x = x + drop_path(gamma_1 * attn(norm1(x)))`` then
    ``x = x + drop_path(gamma_2 * mlp(norm2(x)))``, as in ViT/MAE/BEiT
    checkpoints (``norm1``, ``attn``, ``norm2``, ``mlp``; ``gamma_1``,
    ``gamma_2`` with layer scale). EEGPT, EEGDINO, LUNA and NeuroRVQ use it,
    so their released weights load with the same keys.

    Parameters
    ----------
    dim : int
        Token width, normalized by ``norm1`` and ``norm2``.
    attn : torch.nn.Module
        Token-mixing sub-layer, ``(batch, seq, dim) -> (batch, seq, dim)``.
    mlp : torch.nn.Module
        Feed-forward sub-layer, same shape.
    norm_layer : type of torch.nn.Module, default=torch.nn.LayerNorm
        Called as ``norm_layer(dim)``.
    drop_path : float, default=0.0
        Stochastic depth rate on both sub-layer outputs (:class:`DropPath`);
        ``0`` disables it.
    layer_scale : float, optional
        Initial value of the per-feature ``gamma_1``/``gamma_2`` scales
        (CaiT/BEiT layer scale); ``None`` adds no such parameters.

    Examples
    --------
    >>> import torch
    >>> from torch import nn
    >>> from braindecode.modules import PreNormBlock, TimmAttention, TimmMlp
    >>> block = PreNormBlock(16, TimmAttention(16, 4), TimmMlp(16, 32))
    >>> block(torch.randn(2, 5, 16)).shape
    torch.Size([2, 5, 16])
    """

    # for models pickled before the attribute existed (NeuroRVQ's default)
    layer_scale = 1e-5

    def __init__(
        self,
        dim: int,
        attn: nn.Module,
        mlp: nn.Module,
        norm_layer: Callable[[int], nn.Module] = nn.LayerNorm,
        drop_path: float = 0.0,
        layer_scale: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = attn
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = mlp
        self.gamma_1: Optional[nn.Parameter]
        self.gamma_2: Optional[nn.Parameter]
        if layer_scale is not None:
            self.gamma_1 = nn.Parameter(layer_scale * torch.ones(dim))
            self.gamma_2 = nn.Parameter(layer_scale * torch.ones(dim))
        else:
            self.gamma_1 = None
            self.gamma_2 = None
        self.layer_scale = layer_scale

    def reset_parameters(self) -> None:
        """Set both layer scales to ``layer_scale``."""
        for gamma in (self.gamma_1, self.gamma_2):
            if gamma is not None:
                nn.init.constant_(gamma, self.layer_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.attn(self.norm1(x))
        assert isinstance(y, torch.Tensor)  # narrows a Union return for TorchScript
        if self.gamma_1 is not None:
            y = self.gamma_1 * y
        x = x + self.drop_path(y)
        y = self.mlp(self.norm2(x))
        if self.gamma_2 is not None:
            y = self.gamma_2 * y
        return x + self.drop_path(y)


class LearnedPositionalEncoding(nn.Module):
    """Learned additive positional encoding, ``dropout(x + encoding[:, :seq])``.

    The ``encoding`` parameter is drawn from ``N(0, 1)``, shape
    ``(1, length, dim)``; a shorter sequence uses its first rows. CTNet and
    MSCFormer use it, so their released weights load with the same keys.

    Parameters
    ----------
    length : int
        Largest sequence length.
    dim : int
        Token width.
    drop_prob : float, default=0.0
        Dropout after the addition.
    """

    def __init__(self, length: int, dim: int, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(drop_prob)
        self.encoding = nn.Parameter(torch.empty(1, length, dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Draw the encoding from ``N(0, 1)``."""
        nn.init.normal_(self.encoding)

    def forward(self, x: Tensor) -> Tensor:
        """``(batch, seq, dim) -> (batch, seq, dim)``."""
        return self.dropout(x + self.encoding[:, : x.size(1), :])


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding, ``dropout(x + pe[:, :seq])``.

    The table ``pe`` of shape ``(1, max_len, dim)`` comes from
    :func:`braindecode.functional.sinusoidal_positional_encoding`.

    Parameters
    ----------
    max_len : int
        Largest sequence length.
    dim : int
        Token width.
    drop_prob : float, default=0.0
        Dropout after the addition.
    persistent : bool, default=False
        Store the table in the ``state_dict`` (released BIOT and MEDFormer
        checkpoints carry it).
    """

    def __init__(
        self, max_len: int, dim: int, drop_prob: float = 0.0, persistent: bool = False
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(drop_prob)
        pe = sinusoidal_positional_encoding(max_len, dim).unsqueeze(0)
        self.pe: Tensor
        self.register_buffer("pe", pe, persistent=persistent)

    def forward(self, x: Tensor) -> Tensor:
        """``(batch, seq, dim) -> (batch, seq, dim)``."""
        return self.dropout(x + self.pe[:, : x.size(1)])


class PreNormTransformerBlock(nn.Sequential):
    """Pre-norm transformer block as a plain ``Sequential`` of two residuals.

    ``Residual(LayerNorm -> attn -> Dropout)`` then
    ``Residual(LayerNorm -> ffn -> Dropout)``; the children are indexed
    (``0.fn.0``, ``0.fn.1``, ...), as in EEGConformer's released layout.
    EEGConformer, MIRepNet, fNIRS-T, STEEGFormer and CORTEG use it.

    Parameters
    ----------
    dim : int
        Token width, normalized before each sub-layer.
    attn : torch.nn.Module
        Token-mixing sub-layer, ``(batch, seq, dim) -> (batch, seq, dim)``. To
        call the block with an ``attn_mask`` it takes the mask as a second
        argument, like :class:`~braindecode.modules.MultiHeadAttention`.
    ffn : torch.nn.Module
        Feed-forward sub-layer, same shape.
    drop_prob : float
        Dropout after each sub-layer.
    eps : float, default=1e-5
        Epsilon of the two norms.
    drop_path : float, default=0.0
        Stochastic depth rate of each residual branch (:class:`DropPath`).
    norm_layer : type of torch.nn.Module, default=torch.nn.LayerNorm
        Norm before each sub-layer, called as ``norm_layer(dim, eps=eps)``.
    """

    def __init__(
        self,
        dim: int,
        attn: nn.Module,
        ffn: nn.Module,
        drop_prob: float,
        *,
        eps: float = 1e-5,
        drop_path: float = 0.0,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__(
            Residual(
                nn.Sequential(norm_layer(dim, eps=eps), attn, nn.Dropout(drop_prob)),
                drop_path,
            ),
            Residual(
                nn.Sequential(norm_layer(dim, eps=eps), ffn, nn.Dropout(drop_prob)),
                drop_path,
            ),
        )

    def forward_masked(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        """``forward`` with ``attn_mask`` passed to the attention sub-layer, see
        :class:`~braindecode.modules.MultiHeadAttention`; ``(batch, seq, dim)`` in
        and out. ``forward`` stays the plain sequential call, so any one-argument
        ``attn`` still scripts.
        """
        attention = self[0]
        sublayer = attention.fn  # LayerNorm, attn, Dropout
        x = x + attention.drop_path(sublayer[2](sublayer[1](sublayer[0](x), attn_mask)))
        return self[1](x)


class PostNormTransformerBlock(nn.Module):
    """Post-norm transformer block: ``attention`` then ``feed_forward``, each a
    :class:`PostNormResidual` (``LayerNorm(dropout(sub-layer(x)) + x)``).
    CTNet and MSCFormer use it.

    Parameters
    ----------
    dim : int
        Token width, normalized after each sub-layer.
    attn : torch.nn.Module
        Token-mixing sub-layer, ``(batch, seq, dim) -> (batch, seq, dim)``.
    ffn : torch.nn.Module
        Feed-forward sub-layer, same shape.
    drop_prob : float
        Dropout on each sub-layer's output.
    """

    def __init__(
        self, dim: int, attn: nn.Module, ffn: nn.Module, drop_prob: float
    ) -> None:
        super().__init__()
        self.attention = PostNormResidual(attn, dim, drop_prob)
        self.feed_forward = PostNormResidual(ffn, dim, drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        return self.feed_forward(self.attention(x))


class SqueezeFinalOutput(nn.Module):
    """

    Removes empty dimension at end and potentially removes empty time
    dimension. It does not just use squeeze as we never want to remove
    first dimension.

    Returns
    -------
    x: torch.Tensor
        squeezed tensor
    """

    def __init__(self) -> None:
        super().__init__()

        self.squeeze = Rearrange("b c t 1 -> b c t")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1) drop feature dim
        x = self.squeeze(x)
        # 2) drop time dim if singleton
        if x.shape[-1] == 1:
            x = x.squeeze(-1)
        return x


class SubjectLayers(nn.Module):
    """Per-subject linear transformation layer.

    Applies subject-specific linear transformations to the input. Each subject
    owns an independent weight matrix, enabling personalized feature
    processing.
    """

    init_id = False  # for models pickled before the attribute existed

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_subjects: int,
        init_id: bool = False,
    ) -> None:
        super().__init__()
        if init_id and in_channels != out_channels:
            raise AssertionError("init_id requires in_channels == out_channels")
        self.init_id = init_id
        self.weights = nn.Parameter(torch.empty(n_subjects, in_channels, out_channels))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Draw from ``N(0, 1 / in_channels)``, or set the scaled identity."""
        in_channels = self.weights.shape[1]
        # Drawn even with init_id, so a seed gives the same later layers.
        nn.init.normal_(self.weights)
        if self.init_id:
            self.weights[:] = torch.eye(in_channels)[None]
        self.weights *= 1 / (in_channels**0.5)

    def forward(self, x: torch.Tensor, subjects: torch.Tensor) -> torch.Tensor:
        """Apply the subject-specific linear transforms."""
        _, C, D = self.weights.shape
        weights = self.weights.gather(0, subjects.view(-1, 1, 1).expand(-1, C, D))
        return torch.einsum("bct,bcd->bdt", x, weights)

    def __repr__(self) -> str:
        S, C, D = self.weights.shape
        return f"SubjectLayers({C}, {D}, {S})"


class SessionLayers(nn.Module):
    """One layer per recording session, each applied to the samples of its session.

    Unlike :class:`SubjectLayers`, the layers can be of any type and size, and the
    layers of sessions absent from a batch get no gradient at all, so an optimizer
    leaves them, their momentum and their weight decay alone.

    Parameters
    ----------
    layers : sequence of torch.nn.Module
        Layer of each session. All give outputs of the same shape.

    Examples
    --------
    >>> import torch
    >>> from torch import nn
    >>> from braindecode.modules import SessionLayers
    >>> module = SessionLayers([nn.Linear(8, 4) for _ in range(3)])
    >>> module(torch.randn(2, 5, 8), torch.tensor([2, 0])).shape
    torch.Size([2, 5, 4])
    """

    def __init__(self, layers: Sequence[nn.Module]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x: Tensor, session_ids: Optional[Tensor] = None) -> Tensor:
        """Apply to sample ``i`` of ``x`` the layer ``session_ids[i]``, integers of
        shape ``(batch,)``; ``None`` applies the first layer to all of them."""
        if session_ids is None:
            return self.layers[0](x)
        n_sessions = len(self.layers)
        if bool(((session_ids < 0) | (session_ids >= n_sessions)).any()):
            raise ValueError(f"session_ids must be in [0, {n_sessions}).")
        # sorted by session, so that each layer reads one slice of the batch
        order = torch.argsort(session_ids, stable=True)
        counts: List[int] = torch.bincount(session_ids, minlength=n_sessions).tolist()
        slices = x[order].split(counts)
        out: List[Tensor] = []
        for i, layer in enumerate(self.layers):
            if counts[i] > 0:
                out.append(layer(slices[i]))
        return torch.cat(out)[torch.argsort(order)]


class FourierEmb(nn.Module):
    """2D Fourier positional embedding over electrode ``(x, y)`` in ``[0, 1]``.

    Matches ``neuraltrain.models.common.FourierEmbModel`` (parity-gated) so
    :class:`ChannelMerger` produces identical attention scores.

    Parameters
    ----------
    dimension : int
        Output embedding dimension. ``dimension == (n_freqs ** 2) * 2`` with
        ``n_freqs = round((dimension / 2) ** 0.5)`` (must be an integer; ``32``
        for the default ``2048``).
    margin : float
        Position offset/width term from the upstream construction.
    """

    _spatial_dims = 2

    def __init__(self, dimension: int = 2048, margin: float = 0.2) -> None:
        super().__init__()
        self.n_dims = self._spatial_dims
        n_freqs_f = (dimension / 2) ** (1 / self.n_dims)
        n_freqs = round(n_freqs_f)
        if abs(n_freqs_f - n_freqs) > 1e-6:
            raise ValueError("(dimension / 2) ** (1 / 2) must be an integer.")
        self.margin = margin
        freqs = torch.arange(n_freqs)
        width = 1 + 2 * self.margin
        pos = 2 * math.pi * freqs / width
        self.register_buffer("pos", pos)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        # positions: (B, n_chans, 2) in [0, 1].
        d = positions.shape[-1]
        if d != self.n_dims:
            raise ValueError(f"Expected {self.n_dims} positions, got {d}.")
        positions = positions + self.margin
        locs = torch.einsum("bcd,f->bcfd", [positions, self.pos])
        # Outer sum over the n_dims = 2 axes -> grid of n_freqs**2 frequencies.
        loc_grid = locs[..., 0].unsqueeze(-1) + locs[..., 1].unsqueeze(-2)
        if self.n_dims == 3:
            loc_grid = loc_grid.unsqueeze(-1) + locs[..., 2][:, :, None, None, :]
        loc_grid = loc_grid.flatten(positions.dim() - 1)  # (B, n_chans, n_freqs**2)
        emb = torch.cat([torch.cos(loc_grid), torch.sin(loc_grid)], dim=-1)
        return emb  # (B, n_chans, (n_freqs**2)*2) == (..., dimension)


class ChannelMerger(nn.Module):
    """Spatial Fourier-attention merge: ``n_chans`` -> ``out_channels``.

    Montage-agnostic spatial attention: each virtual channel softmax-attends
    over the input channels using a learned head weighted against a Fourier
    embedding of the electrode ``(x, y)`` positions. Matches
    ``neuraltrain.models.common.ChannelMergerModel`` (parity-gated); braindecode
    has no subjects, so ``per_subject=False`` and ``subject_ids`` is dropped.

    Parameters
    ----------
    out_channels : int
        Number of virtual output channels. The default is ``270``.
    pos_dim : int
        Fourier embedding dimension. The default is ``2048``.
    dropout : float
        Spatial-attention dropout *radius* (non-parametric, training only) --
        NOT a Bernoulli probability. Each training step draws a random center in
        normalized ``[0, 1]^2`` position space and bans every channel within
        this radius from the softmax. Values ``>= 1`` ban all channels and zero
        the output. The default is ``0.2``.
    invalid_value : float
        Position value marking padded/invalid channels (masked out of the
        softmax). The default is ``-0.1``.
    """

    _embedding_cls = FourierEmb

    def __init__(
        self,
        out_channels: int = 270,
        pos_dim: int = 2048,
        dropout: float = 0.2,
        invalid_value: float = -0.1,
    ) -> None:
        super().__init__()
        self.heads = nn.Parameter(torch.empty(out_channels, pos_dim))
        self.reset_parameters()
        self.embedding = self._embedding_cls(pos_dim)
        self.n_dims = self.embedding.n_dims
        self.dropout = dropout
        self.invalid_value = invalid_value

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Draw the heads from ``N(0, 1 / pos_dim)``."""
        nn.init.normal_(self.heads)
        self.heads /= self.heads.shape[1] ** 0.5

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # x: (B, n_chans, T); positions: (B, n_chans, 2). Transcribed from
        # neuraltrain ChannelMergerModel (per_subject=False, embed_ref=False,
        # unmerge=False; subject_ids unused -- braindecode has no subjects).
        B, C, _ = positions.shape
        embedding = self.embedding(positions)  # (B, n_chans, pos_dim)
        # score_offset lives on ``positions``' device (the invalid_mask is derived
        # from positions) and in ``x``'s dtype (so the final ``weights @ x`` works
        # under half precision); numerics-neutral in the usual fp32 same-device case.
        score_offset = torch.zeros((B, C), device=positions.device, dtype=x.dtype)
        invalid_mask = (positions == self.invalid_value).all(dim=-1)
        score_offset = score_offset.masked_fill(invalid_mask, float("-inf"))
        if self.training and self.dropout != 0.0:
            center = torch.rand((self.n_dims,), device=positions.device)
            distance = positions[:, :, : self.n_dims] - center
            banned = torch.linalg.vector_norm(distance, 2, dim=-1) <= self.dropout
            score_offset = score_offset.masked_fill(banned, float("-inf"))
        heads = self.heads[None].expand(B, -1, -1)  # (B, out, pos_dim)
        # (B, out, n_chans)
        scores = torch.einsum("bcd,bod->boc", [embedding, heads])
        scores = scores + score_offset[:, None]
        # Softmax over an entirely excluded montage has NaN gradients.
        excluded = torch.isneginf(score_offset)
        empty = excluded.all(dim=1)[:, None, None]
        scores = scores.masked_fill(empty, 0.0)
        weights = torch.softmax(scores, dim=2).nan_to_num().masked_fill(empty, 0.0)
        # (B, out, n_chans) @ (B, n_chans, T) -> (B, out, T)
        return weights @ x.masked_fill(excluded[:, :, None], 0.0)


@torch.jit.unused
def _hpu_fused_rms_norm(x: Tensor, weight: Tensor, eps: Optional[float]) -> Tensor:
    from habana_frameworks.torch.hpex.normalization import FusedRMSNorm

    return FusedRMSNorm.apply(
        x, weight, torch.finfo(x.dtype).eps if eps is None else eps
    )


class RMSNorm(nn.RMSNorm):
    """:class:`torch.nn.RMSNorm`; Gaudi's fused kernel on HPU.

    On HPU, torch's RMSNorm runs op by op (square, mean, rsqrt, two products,
    and their backward ops). With a weight over the last dimension, in float32
    or bfloat16, the bridge's fused kernel runs it instead. Same parameters and
    state dict; other devices are unchanged.
    """

    def forward(self, x: Tensor) -> Tensor:
        if (
            not torch.jit.is_scripting()
            and x.device.type == "hpu"
            and self.weight is not None
            and len(self.normalized_shape) == 1
            and x.dtype == self.weight.dtype
            and (x.dtype == torch.float32 or x.dtype == torch.bfloat16)
        ):
            return _hpu_fused_rms_norm(x, self.weight, self.eps)
        return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
