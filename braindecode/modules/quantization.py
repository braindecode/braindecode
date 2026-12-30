# Authors: Qian Xiao and OpenTSLab BrainOmni contributors
#          Bruno Aristimunha <b.aristimunha@gmail.com> (braindecode adaptation)
#
# License: MIT
#
# The residual vector quantization is adapted from
# https://github.com/lucidrains/vector-quantize-pytorch (MIT License) and the
# BrainOmni port (https://github.com/OpenTSLab/BrainOmni, MIT License, 2025
# OpenTSLab). Shared here so EMA vector-quantization layers are not duplicated
# across tokenizer models.
from __future__ import annotations

from functools import partial

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def _move_fp32_buffer(fn, buffer: torch.Tensor) -> torch.Tensor:
    moved = fn(buffer)
    if moved.dtype in (torch.float16, torch.bfloat16):
        # Preserve the original values when the parent model is cast.
        return buffer.to(device=moved.device, dtype=torch.float32)
    return moved


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


@torch.no_grad()
def _broadcast_tensors(tensors, src: int = 0) -> None:
    if not _is_distributed():
        return
    for tensor in tensors:
        dist.broadcast(tensor, src=src)


@torch.no_grad()
def _all_reduce_sum(tensor: torch.Tensor) -> None:
    if _is_distributed():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)


def _efficient_rotation_trick_transform(u, q, e):
    # Householder reflection + rank-1 correction: e - 2<e,w>w + 2<e,u>q, w = normalize(u+q).
    w = F.normalize(u + q, p=2.0, dim=1, eps=1e-6).detach()
    ew = (e * w).sum(dim=1, keepdim=True)
    eu = (e * u.detach()).sum(dim=1, keepdim=True)
    return e - 2 * ew * w + 2 * eu * q.detach()


def _rotate_to(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Rotation-trick straight-through estimator (Fifty et al. 2024)."""
    orig_shape = src.shape
    src = src.reshape(-1, orig_shape[-1])
    tgt = tgt.reshape(-1, orig_shape[-1])
    norm_src = torch.linalg.vector_norm(src, 2, dim=-1, keepdim=True).clamp(min=1e-6)
    norm_tgt = torch.linalg.vector_norm(tgt, 2, dim=-1, keepdim=True).clamp(min=1e-6)
    rotated = _efficient_rotation_trick_transform(src / norm_src, tgt / norm_tgt, src)
    rotated = rotated * (norm_tgt / norm_src).detach()
    return rotated.reshape(orig_shape)


class EMACodebook(nn.Module):
    """EMA-updated Euclidean codebook.

    Buffer keys match the upstream BrainOmni checkpoint. Codebook statistics
    and embeddings use at least float32. The quantized output follows the
    input dtype.

    Parameters
    ----------
    dim : int
        Dimensionality of each codebook vector.
    codebook_size : int
        Number of codebook entries.
    decay : float
        Exponential moving-average decay for codebook updates.
    epsilon : float
        Small constant for numerical stability in EMA normalisation.
    threshold_ema_dead_code : int
        Minimum cluster size below which a code is considered dead and
        replaced with a random sample from the current batch.
    kmeans_init : bool
        If ``True``, initialize embeddings and cluster counts from the first
        input batch, matching the released BrainOmni training implementation.
    kmeans_iters : int
        Number of K-means iterations used for first-batch initialization.
    """

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        decay: float = 0.99,
        epsilon: float = 1e-6,
        threshold_ema_dead_code: int = 2,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if codebook_size <= 0:
            raise ValueError(f"codebook_size must be positive, got {codebook_size}.")
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must satisfy 0 <= decay < 1, got {decay}.")
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}.")
        if threshold_ema_dead_code < 0:
            raise ValueError(
                "threshold_ema_dead_code must be non-negative, got "
                f"{threshold_ema_dead_code}."
            )
        if kmeans_iters <= 0:
            raise ValueError(f"kmeans_iters must be positive, got {kmeans_iters}.")
        self.decay = decay
        self.epsilon = epsilon
        self.threshold_ema_dead_code = threshold_ema_dead_code
        self.codebook_size = codebook_size
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters

        embed = torch.zeros(codebook_size, dim)
        if not kmeans_init:
            nn.init.kaiming_uniform_(embed)
        # The float flag and all buffer names match the official checkpoints.
        self.register_buffer("inited", torch.tensor([float(not kmeans_init)]))
        self.register_buffer("cluster_size", torch.zeros(codebook_size))
        self.register_buffer("embed", embed)
        self.register_buffer("embed_avg", embed.clone())

    def _apply(self, fn, recurse=True):
        return super()._apply(partial(_move_fp32_buffer, fn), recurse)

    def _sample_vectors(self, samples: torch.Tensor, num: int) -> torch.Tensor:
        num_samples, device = samples.shape[0], samples.device
        if num_samples >= num:
            indices = torch.randperm(num_samples, device=device)[:num]
        else:
            indices = torch.randint(0, num_samples, (num,), device=device)
        return samples[indices]

    # No ``@torch.no_grad()`` decorators here: TorchScript resolves a decorated
    # method's names in torch's wrapper module. Only init_embed_ calls this,
    # under no_grad.
    def _kmeans(self, samples: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        samples = samples.reshape(-1, samples.shape[-1])
        dim, dtype = samples.shape[1], samples.dtype
        if samples.shape[0] < self.codebook_size:
            noise = torch.randn(
                self.codebook_size - samples.shape[0],
                dim,
                device=samples.device,
                dtype=dtype,
            )
            samples = torch.cat([samples, noise], dim=0)
        # Cluster sums can exceed float16 range even when every sample is finite.
        samples = samples.to(torch.promote_types(dtype, torch.float32))
        centers = self._sample_vectors(samples, self.codebook_size)
        bins = torch.ones(self.codebook_size, device=samples.device, dtype=torch.long)
        # A batch smaller than the 4096 drawn vectors is sampled with replacement:
        # search the nearest center once per distinct row, not once per draw.
        rows, inverse = torch.unique(samples, dim=0, return_inverse=True)
        for _ in range(self.kmeans_iters):
            # Exact (non-matmul) mode keeps the released ``kmeans`` assignments
            # without materialising the (n_samples, codebook_size, dim) broadcast.
            distances = torch.cdist(
                rows,
                centers,
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            buckets = distances.argmin(dim=-1)[inverse]
            bins = torch.bincount(buckets, minlength=self.codebook_size)
            empty = bins == 0
            bins[empty] = 1
            new_centers = samples.new_zeros((self.codebook_size, dim))
            new_centers.scatter_add_(0, buckets.unsqueeze(-1).expand(-1, dim), samples)
            new_centers = new_centers / bins.unsqueeze(-1)
            centers = torch.where(empty.unsqueeze(-1), centers, new_centers)
        return centers, bins

    def _check_onnx_export(self) -> None:
        if self.kmeans_init and not bool(self.inited.item()):
            raise ValueError(
                "Initialize the EMA codebook with representative data or load a fitted checkpoint before ONNX export."
            )

    def init_embed_(self, data: torch.Tensor) -> None:
        """Initialize fresh codebooks from data and synchronize rank-zero state."""
        # First-batch K-means is deliberately stateful and data-dependent, so it
        # cannot be captured by ``torch.export``. Evaluation exports consume an
        # already initialized or pretrained codebook and leave its buffers alone.
        # Without k-means init there is nothing to do (and no host sync).
        if not self.kmeans_init or (
            torch.compiler.is_compiling() and not self.training
        ):
            return
        if bool(self.inited.item()):
            return
        with torch.no_grad():
            data = data.reshape(-1, data.shape[-1])
            sampled = self._sample_vectors(data, 4096)
            embed, cluster_size = self._kmeans(sampled)
            self.embed.copy_(embed)
            self.embed_avg.copy_(embed)
            self.cluster_size.copy_(cluster_size)
            self.inited.fill_(1)
            if not torch.jit.is_scripting():
                _broadcast_tensors(self.buffers())

    def replace_(self, samples: torch.Tensor, mask: torch.Tensor) -> None:
        modified = torch.where(
            mask[..., None],
            self._sample_vectors(samples, self.codebook_size),
            self.embed,
        )
        self.embed.data.copy_(modified)

    def expire_codes_(self, batch_samples: torch.Tensor) -> None:
        if self.threshold_ema_dead_code == 0:
            return
        expired = self.cluster_size < self.threshold_ema_dead_code
        if not torch.any(expired):
            return
        batch_samples = batch_samples.reshape(-1, batch_samples.shape[-1])
        self.replace_(batch_samples, expired)
        if not torch.jit.is_scripting():
            _broadcast_tensors(self.buffers())

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            work = torch.promote_types(x.dtype, torch.float32)
            x = x.to(work)
            embed = self.embed.t().to(work)
            # x2 - 2 x @ e + e2 written into the (N, codebook_size) product:
            # same operations and rounding, no two more temporaries of that size.
            dist = (2 * x @ embed).to(work)
            dist = torch.sub(x.pow(2).sum(1, keepdim=True), dist, out=dist)
            dist = dist.add_(embed.pow(2).sum(0, keepdim=True))
            indices = dist.argmin(dim=-1)
        return indices

    def dequantize(self, embed_ind: torch.Tensor) -> torch.Tensor:
        return F.embedding(embed_ind, self.embed)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape, dtype = x.shape, x.dtype
        x = x.reshape(-1, shape[-1])
        self.init_embed_(x)
        flat_ind = self.quantize(x)
        embed_ind = flat_ind.view(shape[:-1])
        quantize = self.dequantize(embed_ind).type(dtype)

        if self.training:
            # As in the released encodec/BrainOmni ``EuclideanCodebook``, the
            # replacement writes ``embed`` only, and the EMA step below rebuilds
            # ``embed`` from ``embed_avg``. Kept as released for checkpoint parity.
            self.expire_codes_(x)
            # EMA update of the cluster sizes and code sums (.data detaches grad),
            # summed per code by index_add_ (at least float32: exact counts) instead
            # of a dense (N, codebook_size) one-hot and GEMM; no host sync either
            # (bincount and F.one_hot read the index range).
            work = torch.promote_types(dtype, torch.float32)
            ones = x.new_ones(flat_ind.shape[0], dtype=work)
            one_hot_sum = ones.new_zeros(self.codebook_size)
            one_hot_sum = one_hot_sum.index_add_(0, flat_ind, ones)
            if not torch.jit.is_scripting():
                _all_reduce_sum(one_hot_sum)
            self.cluster_size.data.mul_(self.decay).add_(
                one_hot_sum, alpha=1 - self.decay
            )
            embed_sum = ones.new_zeros(self.codebook_size, x.shape[1])
            embed_sum = embed_sum.index_add_(0, flat_ind, x.to(work)).to(torch.float32)
            if not torch.jit.is_scripting():
                _all_reduce_sum(embed_sum)
            self.embed_avg.data.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)
            smoothed = (self.cluster_size + self.epsilon) / (
                self.cluster_size.sum() + self.epsilon * self.codebook_size
            )
            cluster_size = smoothed * self.cluster_size.sum()
            embed_normalized = self.embed_avg / cluster_size.unsqueeze(1)
            self.embed.data.copy_(embed_normalized)

        return quantize, embed_ind


class VectorQuantizer(nn.Module):
    """Single-layer vector quantisation with optional rotation-trick STE.

    Parameters
    ----------
    dim : int
        Input/output feature dimensionality.
    codebook_size : int
        Number of codebook entries.
    codebook_dim : int or None
        Internal codebook dimensionality. If different from ``dim``,
        learned projection layers are added. Defaults to ``dim``.
    decay : float
        EMA decay for the underlying :class:`EMACodebook`.
    epsilon : float
        Numerical stability constant for codebook EMA updates.
    threshold_ema_dead_code : int
        Dead-code replacement threshold (see :class:`EMACodebook`).
    rotation_trick : bool
        When ``True`` the rotation-trick STE (Fifty et al., 2024) is used instead
        of the standard straight-through estimator.
    kmeans_init : bool
        Whether to initialize the codebook from the first input batch.
    kmeans_iters : int
        Number of K-means iterations used for first-batch initialization.
    """

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        codebook_dim: int | None = None,
        decay: float = 0.99,
        epsilon: float = 1e-6,
        threshold_ema_dead_code: int = 2,
        rotation_trick: bool = True,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
    ) -> None:
        super().__init__()
        _codebook_dim: int = codebook_dim if codebook_dim is not None else dim
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if _codebook_dim <= 0:
            raise ValueError(f"codebook_dim must be positive, got {_codebook_dim}.")
        requires_projection = _codebook_dim != dim
        self.project_in = (
            nn.Linear(dim, _codebook_dim) if requires_projection else nn.Identity()
        )
        self.project_out = (
            nn.Linear(_codebook_dim, dim) if requires_projection else nn.Identity()
        )
        self._codebook = EMACodebook(
            dim=_codebook_dim,
            codebook_size=codebook_size,
            decay=decay,
            epsilon=epsilon,
            threshold_ema_dead_code=threshold_ema_dead_code,
            kmeans_init=kmeans_init,
            kmeans_iters=kmeans_iters,
        )
        self.rotation_trick = rotation_trick
        self.codebook_size = codebook_size

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_dtype = x.dtype
        x = self.project_in(x)
        quantize, embed_ind = self._codebook(x)
        if self.training:
            if self.rotation_trick:
                quantize = _rotate_to(x, quantize).to(input_dtype)
            else:
                quantize = x + (quantize - x).detach()
        work = torch.promote_types(x.dtype, torch.float32)
        loss = F.mse_loss(x.to(work), quantize.detach().to(work)) * 0.25
        if not self.training:
            loss = loss.detach()
        quantize = self.project_out(quantize)
        return quantize, embed_ind, loss


class ResidualVectorQuantizer(nn.Module):
    """Residual vector quantisation with L2-normalisation.

    Uses the EMA optimisation path with no quantize-dropout. Each residual
    stage is handled by a :class:`VectorQuantizer` layer.

    Parameters
    ----------
    dim : int
        Input feature dimensionality.
    codebook_dim : int
        Internal dimensionality of each :class:`VectorQuantizer` codebook.
    codebook_size : int
        Number of entries in each codebook.
    num_quantizers : int
        Number of residual VQ stages stacked sequentially.
    rotation_trick : bool
        Passed through to each :class:`VectorQuantizer` layer.
    """

    def __init__(
        self,
        dim: int,
        codebook_dim: int,
        codebook_size: int,
        num_quantizers: int,
        rotation_trick: bool = True,
    ) -> None:
        super().__init__()
        for name, value in (
            ("dim", dim),
            ("codebook_dim", codebook_dim),
            ("codebook_size", codebook_size),
            ("num_quantizers", num_quantizers),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        self.num_quantizers = num_quantizers
        self.layers = nn.ModuleList(
            [
                VectorQuantizer(
                    dim=dim,
                    codebook_size=codebook_size,
                    codebook_dim=codebook_dim,
                    rotation_trick=rotation_trick,
                )
                for _ in range(num_quantizers)
            ]
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.normalize(x, p=2.0, dim=-1)
        # A 0-dim zero adds and promotes like the scalar 0.0 (TorchScript-typable).
        quantized_out = x.new_zeros(())
        residual = x
        all_losses: list[torch.Tensor] = []
        all_indices: list[torch.Tensor] = []
        for vq in self.layers:
            quantized, indices, loss = vq(residual)
            residual = residual - quantized.detach()
            quantized_out = quantized_out + quantized
            all_losses.append(loss)
            all_indices.append(indices)
        all_losses_t = torch.stack(all_losses, dim=-1)
        all_indices_t = torch.stack(all_indices, dim=-1)
        return quantized_out, all_indices_t, all_losses_t.mean()


class _BioCodecLevel(nn.Module):
    """One residual level of the BioCodec quantizer: its projections and codebook.

    ``project_in`` maps ``(..., dim)`` to ``(..., codebook_dim)``, ``project_out``
    back; ``codebook`` is ``(codebook_size, codebook_dim)``, a buffer that is zero
    until a checkpoint fills it. The attribute names are the checkpoint's keys.
    """

    def __init__(self, dim: int, codebook_dim: int, codebook_size: int):
        super().__init__()
        self.project_in = nn.Linear(dim, codebook_dim)
        self.project_out = nn.Linear(codebook_dim, dim)
        self.register_buffer("codebook", torch.zeros(codebook_size, codebook_dim))


class _BioCodecQuantizer(nn.Module):
    """Frozen residual vector quantizer of BioCodec: codes by cosine similarity.

    Not the shared :class:`~braindecode.modules.ResidualVectorQuantizer`, which
    picks entries by Euclidean distance and carries the EMA training state.

    Steps of ``forward``, for each of the ``n_q`` levels in turn:

    1. ``project_in`` maps the residual to ``codebook_dim``; it and the codebook
       entries are L2-normalized.
    2. The code is the entry with the highest cosine similarity; the scores are
       computed in at least float32, also in a half-precision model.
    3. The chosen entry, as stored (not normalized), is mapped back by
       ``project_out`` and subtracted from the residual for the next level.

    ``forward`` maps the residual ``(n, n_tokens, dim)`` to the integer codes
    ``(n, n_tokens, n_q)``; ``embed`` maps codes ``(..., n_q)`` to their entries
    ``(..., n_q, codebook_dim)``; ``decode`` maps codes ``(..., n_q)`` to the
    quantized latents ``(..., dim)``, the sum of the projected entries.
    """

    def __init__(self, dim: int, codebook_dim: int, codebook_size: int, n_q: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [_BioCodecLevel(dim, codebook_dim, codebook_size) for _ in range(n_q)]
        )

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        # float32 for a half-precision model, whose scores would tie too often
        work = torch.promote_types(residual.dtype, torch.float32)
        codes = []
        for level in self.layers:
            # (n, n_tokens, dim) -> (n, n_tokens, codebook_dim), unit length
            z = F.normalize(level.project_in(residual).to(work), p=2.0, dim=-1)
            # (codebook_size, codebook_dim), unit length
            entries = F.normalize(level.codebook.to(work), p=2.0, dim=1)
            # (n, n_tokens, codebook_size) cosine similarities -> (n, n_tokens)
            index = (z @ entries.t()).max(dim=-1).indices
            # (n, n_tokens) -> (n, n_tokens, codebook_dim), the stored entries
            selected = F.embedding(index, level.codebook)
            # (n, n_tokens, codebook_dim) -> (n, n_tokens, dim), taken off the residual
            residual = residual - level.project_out(selected)
            codes.append(index)
        # n_q x (n, n_tokens) -> (n, n_tokens, n_q)
        return torch.stack(codes, dim=-1)

    def embed(self, codes: torch.Tensor) -> torch.Tensor:
        levels = []
        for q, level in enumerate(self.layers):
            # (...) -> (..., codebook_dim)
            levels.append(F.embedding(codes[..., q], level.codebook))
        # n_q x (..., codebook_dim) -> (..., n_q, codebook_dim)
        return torch.stack(levels, dim=-2)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        levels = []
        for q, level in enumerate(self.layers):
            # (...) -> (..., codebook_dim) -> (..., dim)
            levels.append(level.project_out(F.embedding(codes[..., q], level.codebook)))
        # n_q x (..., dim) -> (..., dim)
        return torch.stack(levels).sum(dim=0)
