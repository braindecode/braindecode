#!/usr/bin/env python3
"""Pretrain Braindecode's EEGX v2 on local BIDS TUAB and evaluate via NeuralBench.

Targets Voyager's local mode-700 TUAB BIDS vault:
  /voyager/ceph/users/bpinto/restricted_bids_vault/margaret_bids/TUAB_abnormal_BIDS
  /voyager/ceph/users/bpinto/restricted_bids_vault/margaret_bids/TUAB_healthy_BIDS

Implements the NeurIPS 2026 EEG-X v2 pretraining recipe (arXiv:2511.08861,
Emotiv/EEG-X eegx_hybrid_v2) directly around ``braindecode.models.EEGX``:
  - 128 Hz, 0.5-45 Hz zero-phase Hamming FIR, per-recording z-score clipped to [-15, 15]
  - 75% token masking, visible-only EEGX encoder, 1-layer cross-attention predictor,
    4-layer decoder, raw masked-patch MSE + SoftDiCT dictionary loss (lambda=1.0)
  - Exports clean ``model.safetensors`` + ``config.json`` via ``EEGX.save_pretrained``
    so the weights load directly with ``EEGX.from_pretrained(..., strict=True)``.
  - Evaluates the saved checkpoint with NeuralBench (``neuralbench.check_model``
    and ``neuralbench.evaluate_model``) using EEG-X's preprocessing overrides.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
from pathlib import Path

import mne
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from braindecode.functional import (
    scaled_dot_product_attention,
    sinusoidal_positional_encoding,
    spectral_input,
)
from braindecode.models import EEGX
from braindecode.models.eegx import _MONTAGES, _ContextLayer, _standard_1005_bank
from braindecode.modules import FeedForwardBlock
from braindecode.modules.channels import _ALIASES
from braindecode.modules.layers import RMSNorm
from braindecode.util import resolve_montage_name

TUH_19 = list(_MONTAGES["tuh"])
EEG_EXTS = (".edf", ".bdf", ".vhdr", ".set", ".fif")
DEFAULT_ABNORMAL = Path(
    "/voyager/ceph/users/bpinto/restricted_bids_vault/margaret_bids/TUAB_abnormal_BIDS"
)
DEFAULT_HEALTHY = Path(
    "/voyager/ceph/users/bpinto/restricted_bids_vault/margaret_bids/TUAB_healthy_BIDS"
)


def _clean_ch_name(name: str) -> str:
    cleaned = re.sub(r"^eeg\s+", "", name.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"-(ref|le|ar|avg)$", "", cleaned, flags=re.IGNORECASE)
    return _ALIASES.get(cleaned.lower(), cleaned).upper()


def _discover_subjects(root: Path, label: int) -> list[tuple[str, int, list[Path]]]:
    """Return [(subject_key, label, [eeg_files...])] sorted deterministically."""
    if not root.exists():
        raise FileNotFoundError(f"BIDS root not found: {root}")
    records = []
    for sub_dir in sorted(
        p for p in root.iterdir() if p.is_dir() and p.name.startswith("sub-")
    ):
        files = sorted(
            f
            for f in sub_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in EEG_EXTS
        )
        if files:
            records.append((f"{label}:{sub_dir.name}", label, files))
    return records


def _split_subjects(
    records: list[tuple[str, int, list[Path]]], seed: int
) -> tuple[list, list, list]:
    """Deterministic 80/10/10 subject-level split (no subject leakage)."""
    rng = np.random.default_rng(seed)
    by_label = {0: [], 1: []}
    for rec in records:
        by_label[rec[1]].append(rec)
    train, val, test = [], [], []
    for group in by_label.values():
        idx = rng.permutation(len(group))
        n = len(group)
        n_val = max(1, int(round(0.1 * n))) if n >= 3 else 0
        n_test = max(1, int(round(0.1 * n))) if n >= 3 else 0
        n_train = max(1, n - n_val - n_test)
        train.extend(group[i] for i in idx[:n_train])
        val.extend(group[i] for i in idx[n_train : n_train + n_val])
        test.extend(group[i] for i in idx[n_train + n_val :])
    return train, val, test


def _load_windows_from_file(
    path: Path, sfreq: float, window_samples: int
) -> np.ndarray | None:
    """Apply EEG-X native_signal_v1 preprocessing and return (N, 19, T) float32 windows."""
    raw = mne.io.read_raw(path, preload=True, verbose="ERROR")
    name_map = {_clean_ch_name(ch): ch for ch in raw.ch_names}
    picks = [name_map[ch.upper()] for ch in TUH_19 if ch.upper() in name_map]
    if len(picks) != len(TUH_19):
        return None
    raw.pick(picks)
    raw.filter(
        l_freq=0.5,
        h_freq=45.0,
        method="fir",
        fir_window="hamming",
        phase="zero",
        filter_length="auto",
        pad="reflect_limited",
        verbose="ERROR",
    )
    if not math.isclose(raw.info["sfreq"], sfreq, rel_tol=1e-4):
        raw.resample(sfreq, verbose="ERROR")
    data = raw.get_data().astype(np.float64, copy=False)  # (19, total_samples)
    if data.shape[1] < window_samples:
        return None
    mean = data.mean(axis=1, keepdims=True)
    std = np.maximum(data.std(axis=1, ddof=0, keepdims=True), 1e-6)
    data = np.clip((data - mean) / std, -15.0, 15.0).astype(np.float32)
    n_win = data.shape[1] // window_samples
    if n_win < 1:
        return None
    trimmed = data[:, : n_win * window_samples]
    return trimmed.reshape(len(TUH_19), n_win, window_samples).transpose(1, 0, 2)


class TUABWindowDataset(Dataset):
    """In-memory or cached window dataset over a subject split."""

    def __init__(
        self,
        subjects: list[tuple[str, int, list[Path]]],
        sfreq: float,
        window_samples: int,
        max_windows_per_file: int = 0,
    ) -> None:
        xs, ys = [], []
        for _, label, files in subjects:
            for path in files:
                win = _load_windows_from_file(path, sfreq, window_samples)
                if win is None:
                    continue
                if max_windows_per_file > 0:
                    win = win[:max_windows_per_file]
                xs.append(win)
                ys.append(np.full(len(win), label, dtype=np.int64))
        if not xs:
            raise RuntimeError("No valid 19-channel TUAB windows loaded for split.")
        self.x = np.concatenate(xs, axis=0)
        self.y = np.concatenate(ys, axis=0)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return torch.from_numpy(self.x[idx]), int(self.y[idx])


class SoftDiCTLoss(nn.Module):
    """Fixed random dilated-conv SoftDiCT dictionary loss (NeurIPS 2026 EEG-X v2)."""

    def __init__(
        self,
        kernel_sizes: tuple[int, ...] = (9, 15),
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        groups: int = 8,
        k: int = 32,
        temperature: float = 1.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.kernel_sizes = kernel_sizes
        self.dilations = dilations
        self.groups = groups
        self.k = k
        self.temperature = temperature
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for size in kernel_sizes:
            w = torch.randn(len(dilations), groups * k, 1, size, generator=gen)
            w -= w.mean(dim=-1, keepdim=True)
            w /= w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            self.register_buffer(f"filters_{size}", w)

    def _counts(
        self, sig: torch.Tensor, filt: torch.Tensor, dilation: int
    ) -> torch.Tensor:
        pad = dilation * (filt.shape[-1] - 1) // 2
        resp = F.conv1d(sig, filt, padding=pad, dilation=dilation)  # (N, G*K, T)
        resp = resp.transpose(1, 2).reshape(
            sig.size(0), sig.size(-1), self.groups, self.k
        )
        return F.softmax(resp / self.temperature, dim=-1).sum(dim=1).flatten(1)

    def features(self, eeg: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=eeg.device.type, enabled=False):
            b, c, t = eeg.shape
            sig = eeg.float().reshape(b * c, 1, t)
            parts = []
            for size in self.kernel_sizes:
                filts = getattr(self, f"filters_{size}")
                for i, dil in enumerate(self.dilations):
                    if torch.is_grad_enabled() and sig.requires_grad:
                        cnt = checkpoint(
                            self._counts, sig, filts[i], dil, use_reentrant=False
                        )
                    else:
                        cnt = self._counts(sig, filts[i], dil)
                    parts.append(cnt)
            return torch.cat(parts, dim=-1).reshape(b, c, -1).flatten(1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            tgt_feat = self.features(target)
        return F.mse_loss(self.features(pred), tgt_feat)


class _CrossAttnPredictorLayer(nn.Module):
    """1-layer cross-attention predictor matching Emotiv/EEG-X CrossAttnTRMBlock."""

    def __init__(
        self, dim: int, n_heads: int, hidden_dim: int, drop_prob: float, eps: float
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.eps = eps
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.ffn = FeedForwardBlock(
            dim,
            expansion=1,
            hidden_features=hidden_dim,
            activation=nn.GELU,
            drop_p=0.0,
            output_drop_p=drop_prob,
        )
        self.attn_norm = RMSNorm(dim, eps=eps)
        self.ffn_norm = RMSNorm(dim, eps=eps)
        self.drop = nn.Dropout(drop_prob)
        self.attn_scale = nn.Parameter(torch.tensor(1e-8))
        self.ffn_scale = nn.Parameter(torch.tensor(1e-8))

    def forward(self, visible: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        b, n_q, d = masked.shape
        n_kv = visible.size(1)
        q = (
            self.q_proj(masked)
            .reshape(b, n_q, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(visible)
            .reshape(b, n_kv, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(visible)
            .reshape(b, n_kv, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        dt = torch.promote_types(q.dtype, torch.float32)
        q = F.rms_norm(q.to(dt), (self.head_dim,), None, self.eps).to(q.dtype)
        k = F.rms_norm(k.to(dt), (self.head_dim,), None, self.eps).to(k.dtype)
        attn = scaled_dot_product_attention(
            q, k, v, dropout_p=self.drop.p if self.training else 0.0
        )
        out = self.out_proj(attn.transpose(1, 2).reshape(b, n_q, d))
        x = self.attn_norm(masked + self.drop(self.attn_scale * out))
        return self.ffn_norm(x + self.drop(self.ffn_scale * self.ffn(x)))


class EEGXPretrainer(nn.Module):
    """Asymmetric MAE + SoftDiCT pretraining wrapper around braindecode.models.EEGX."""

    def __init__(
        self,
        model: EEGX,
        mask_ratio: float = 0.75,
        decoder_depth: int = 4,
        dict_weight: float = 1.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.model = model
        self.mask_ratio = mask_ratio
        self.dict_weight = dict_weight
        tok = model.tokenizer
        dim = tok.embed_dim
        self.patch_size = tok.patch_size
        n_heads = model.encoder[0].n_heads
        eps = model.encoder[0].rms_norm_eps
        drop = model.encoder[0].residual_drop.p

        self.mask_token = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.predictor = _CrossAttnPredictorLayer(dim, n_heads, 4 * dim, drop, eps)
        self.decoder = nn.Sequential(
            *[
                _ContextLayer(dim, n_heads, 4 * dim, drop, nn.GELU, 1e-8, eps)
                for _ in range(decoder_depth)
            ]
        )
        self.reconstruction_head = nn.Linear(dim, self.patch_size)
        self.soft_dict = SoftDiCTLoss(seed=seed)

    def _positions(
        self, batch: int, n_patches: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        tok = self.model.tokenizer
        spatial = tok.spatial_encoding[list(tok.channel_indices)].to(
            device=device, dtype=dtype
        )
        temporal = sinusoidal_positional_encoding(
            n_patches,
            tok.embed_dim,
            base=tok.temporal_freq_base,
            device=device,
            dtype=dtype,
        )
        pos = spatial.unsqueeze(0).unsqueeze(0) + temporal.unsqueeze(0).unsqueeze(2)
        return pos.expand(batch, -1, -1, -1).reshape(
            batch, n_patches * len(tok.channel_indices), tok.embed_dim
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, t = x.shape
        n_patches = t // self.patch_size
        tokens = self.model.tokenizer(x)  # (B, P*C, D)
        pos = self._positions(b, n_patches, x.device, tokens.dtype)
        n_tok = tokens.size(1)
        n_vis = max(1, int(round(n_tok * (1.0 - self.mask_ratio))))

        perm = torch.argsort(torch.rand(b, n_tok, device=x.device), dim=1)
        vis_idx, mask_idx = perm[:, :n_vis], perm[:, n_vis:]
        gather_vis = vis_idx.unsqueeze(-1).expand(-1, -1, tokens.size(-1))
        gather_mask = mask_idx.unsqueeze(-1).expand(-1, -1, tokens.size(-1))

        enc_vis = self.model.encoder(tokens.gather(1, gather_vis))
        mask_queries = self.mask_token.to(tokens.dtype) + pos.gather(1, gather_mask)
        pred_hidden = self.predictor(enc_vis, mask_queries)

        full = torch.empty_like(tokens)
        full.scatter_(1, gather_vis, enc_vis)
        full.scatter_(1, gather_mask, pred_hidden)
        decoded = self.decoder(full + pos)
        pred_patches = self.reconstruction_head(decoded)  # (B, P*C, patch_size)

        target_patches = (
            x[:, :, : n_patches * self.patch_size]
            .reshape(b, c, n_patches, self.patch_size)
            .permute(0, 2, 1, 3)
            .reshape(b, n_tok, self.patch_size)
        )
        mask_sel = mask_idx.unsqueeze(-1).expand(-1, -1, self.patch_size)
        raw_mse = F.mse_loss(
            pred_patches.float().gather(1, mask_sel),
            target_patches.float().gather(1, mask_sel),
        )
        pred_eeg = (
            pred_patches.reshape(b, n_patches, c, self.patch_size)
            .permute(0, 2, 1, 3)
            .reshape(b, c, -1)
        )
        dict_loss = self.soft_dict(pred_eeg, x[:, :, : n_patches * self.patch_size])
        return raw_mse + self.dict_weight * dict_loss, raw_mse, dict_loss


def _make_optimizer(
    params, lr: float, weight_decay: float, betas=(0.9, 0.95), eps=1e-9
):
    try:
        from optimi import StableAdamW

        return StableAdamW(
            params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )
    except ImportError:
        return torch.optim.AdamW(
            params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )


def _cosine_lr(
    epoch: int, total_epochs: int, warmup: int, max_lr: float, min_lr: float
) -> float:
    if warmup > 0 and epoch < warmup:
        return max_lr * (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, total_epochs - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def pretrain(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    window_samples = int(round(args.window_seconds * args.sfreq))

    records = _discover_subjects(args.abnormal_root, 1) + _discover_subjects(
        args.healthy_root, 0
    )
    if args.max_subjects > 0:
        records = records[: args.max_subjects]
    train_subs, val_subs, test_subs = _split_subjects(records, args.seed)
    print(
        f"Subjects: train={len(train_subs)} val={len(val_subs)} test={len(test_subs)}"
    )

    train_ds = TUABWindowDataset(
        train_subs, args.sfreq, window_samples, args.max_windows_per_file
    )
    val_ds = TUABWindowDataset(
        val_subs, args.sfreq, window_samples, args.max_windows_per_file
    )
    print(f"Windows: train={len(train_ds)} val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    encoder = EEGX(
        n_chans=len(TUH_19),
        n_outputs=None,
        n_times=window_samples,
        sfreq=args.sfreq,
        montage="tuh",
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
    )
    trainer = EEGXPretrainer(
        encoder, mask_ratio=0.75, decoder_depth=4, dict_weight=1.0, seed=args.seed
    ).to(device)
    opt = _make_optimizer(
        trainer.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_dir = out_dir / "pretrained_encoder"

    best_val, stale = float("inf"), 0
    for epoch in range(args.epochs):
        lr = _cosine_lr(epoch, args.epochs, args.warmup_epochs, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr

        trainer.train()
        tr_raw, tr_dict, n_tr = 0.0, 0.0, 0
        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                loss, raw_mse, dict_loss = trainer(x)
            loss.backward()
            nn.utils.clip_grad_norm_(trainer.parameters(), args.grad_clip)
            opt.step()
            tr_raw += raw_mse.item() * len(x)
            tr_dict += dict_loss.item() * len(x)
            n_tr += len(x)

        trainer.eval()
        va_raw, n_va = 0.0, 0
        with torch.no_grad():
            for x, _ in val_loader:
                x = x.to(device, non_blocking=True)
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    _, raw_mse, _ = trainer(x)
                va_raw += raw_mse.item() * len(x)
                n_va += len(x)
        va_raw /= max(1, n_va)
        print(
            f"[pretrain epoch {epoch + 1:03d}/{args.epochs}] lr={lr:.2e} "
            f"train_raw={tr_raw / max(1, n_tr):.4f} train_dict={tr_dict / max(1, n_tr):.4f} val_raw={va_raw:.4f}"
        )
        if va_raw < best_val - 1e-4:
            best_val, stale = va_raw, 0
            encoder.save_pretrained(enc_dir)
        else:
            stale += 1
            if stale >= args.patience:
                print(
                    f"Early stopping at epoch {epoch + 1} (best val_raw={best_val:.4f})"
                )
                break

    weights_file = enc_dir / "model.safetensors"
    if weights_file.exists():
        sha = hashlib.sha256(weights_file.read_bytes()).hexdigest()
        print(f"Saved pretrained EEGX to {enc_dir} (sha256={sha[:16]}...)")
        # Verify strict backbone round-trip immediately after saving.
        EEGX.from_pretrained(enc_dir, strict=True)
        print(f"Verified EEGX.from_pretrained({enc_dir}, strict=True)")
    return enc_dir


#: NeuralBench preprocessing overrides matching EEG-X's v2 pretraining recipe.
EEGX_NEURALBENCH_OVERRIDES: dict[str, object] = {
    "data.neuro.frequency": 128.0,
    "data.neuro.filter": [0.5, 45.0],
    "data.neuro.notch_filter": [50.0, 60.0],
    "data.neuro.baseline": None,
    "data.neuro.scaler": "StandardScaler",
    "data.neuro.scale_factor": None,
    "data.neuro.clamp": 15,
    "data.channel_positions.normalize": False,
    "data.channel_positions.coord_frame": "mni",
}


class EEGXNeuralBenchAdapter(nn.Module):
    """Wrap a pretrained ``braindecode.models.EEGX`` backbone for NeuralBench.

    Accepts arbitrary channel counts, window lengths (right-padded to a multiple
    of ``patch_size``), ``channel_positions`` ``(B, C, 3)`` in MNI meters, and
    optional ``ch_names``. Returns ``(B, n_patches * n_chans, embed_dim)``.
    """

    def __init__(self, encoder: EEGX, spatial_freq_base: float = 5.0) -> None:
        super().__init__()
        self.encoder = encoder
        self.spatial_freq_base = spatial_freq_base
        bank_names, _ = _standard_1005_bank()
        self._bank_index = {name.upper(): idx for idx, name in enumerate(bank_names)}
        ch_pos = mne.channels.make_standard_montage(
            resolve_montage_name("standard_1005")
        ).get_positions()["ch_pos"]
        raw_pos = np.asarray([ch_pos[name] for name in bank_names], dtype=np.float64)
        center = raw_pos.mean(axis=0)
        radius = float(np.linalg.norm(raw_pos - center, axis=-1).max())
        self.register_buffer(
            "_coord_center", torch.as_tensor(center, dtype=torch.float32)
        )
        self.register_buffer("_coord_radius", torch.tensor(radius, dtype=torch.float32))

    def _encode_xyz(self, coords: torch.Tensor, dim: int) -> torch.Tensor:
        """Encode unit-sphere-normalized 3D coordinates ``(..., 3)`` to ``(..., dim)``."""
        k = dim // 6
        freqs = self.spatial_freq_base ** (
            -torch.linspace(0.0, 1.0, k, device=coords.device, dtype=torch.float64)
        )
        phases = coords.to(torch.float64).unsqueeze(-2) * freqs[:, None]
        feats = torch.stack((phases.sin(), phases.cos()), dim=-1).flatten(-3)
        return F.pad(feats / math.sqrt(3 * k), (0, dim - 6 * k)).to(coords.dtype)

    def _spatial_tokens(
        self,
        n_chans: int,
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
        channel_positions: torch.Tensor | None,
        ch_names: list[str] | None,
    ) -> torch.Tensor:
        tok = self.encoder.tokenizer
        bank = tok.spatial_encoding.to(device=device, dtype=dtype)
        # Fallback encoding from continuous 3D coordinates when provided.
        if channel_positions is not None:
            pos = channel_positions.to(device=device, dtype=torch.float32)
            norm_pos = (pos - self._coord_center) / self._coord_radius
            spatial = self._encode_xyz(norm_pos, tok.embed_dim).to(dtype)  # (B, C, D)
        else:
            spatial = torch.zeros(
                batch, n_chans, tok.embed_dim, device=device, dtype=dtype
            )
        if ch_names is not None:
            for c, raw_name in enumerate(ch_names[:n_chans]):
                key = _clean_ch_name(raw_name.split("-")[0])
                idx = self._bank_index.get(key)
                if idx is not None:
                    spatial[:, c] = bank[idx]
        return spatial

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor | None = None,
        ch_names: list[str] | None = None,
    ) -> torch.Tensor:
        tok = self.encoder.tokenizer
        pad = (-x.shape[-1]) % tok.patch_size
        if x.shape[-1] < tok.patch_size:
            pad = tok.patch_size - x.shape[-1]
        if pad:
            x = F.pad(x, (0, pad))
        patches = x.unfold(-1, tok.patch_size, tok.stride).permute(0, 2, 1, 3)
        batch, n_patches, n_chans, _ = patches.shape
        raw_tokens = tok.raw_projection(patches)
        spec_in = spectral_input(patches)
        window = tok.stft_window.to(device=spec_in.device, dtype=spec_in.dtype)
        rows = (spec_in * window).contiguous().flatten().view(-1, tok.patch_size)
        spectrum = torch.fft.fft(
            rows.to(torch.promote_types(rows.dtype, torch.complex64)), norm="ortho"
        )
        mag = (
            spectrum[:, : tok.patch_size // 2 + 1]
            .abs()
            .to(x)
            .view(batch, n_patches, n_chans, tok.patch_size // 2 + 1)
        )
        spec_tokens = tok.spectral_projection(mag)
        spatial = self._spatial_tokens(
            n_chans, batch, x.device, x.dtype, channel_positions, ch_names
        )
        temporal = sinusoidal_positional_encoding(
            n_patches,
            tok.embed_dim,
            base=tok.temporal_freq_base,
            device=x.device,
            dtype=x.dtype,
        )
        tokens = (
            raw_tokens
            + spec_tokens
            + spatial.unsqueeze(1)
            + temporal.unsqueeze(0).unsqueeze(2)
        ).reshape(batch, n_patches * n_chans, tok.embed_dim)
        return self.encoder.encoder(tok.norm(tokens))


def evaluate_with_neuralbench(enc_dir: Path, args: argparse.Namespace) -> None:
    """Run NeuralBench shape check and (unless check-only) benchmark evaluation."""
    from neuralbench import check_model, evaluate_model

    encoder = EEGX.from_pretrained(enc_dir, strict=True)
    adapter = EEGXNeuralBenchAdapter(encoder)
    tasks: str | list[str] = (
        args.neuralbench_task[0]
        if len(args.neuralbench_task) == 1
        else list(args.neuralbench_task)
    )
    check_df = check_model(adapter, "eeg", tasks, overrides=EEGX_NEURALBENCH_OVERRIDES)
    print(check_df.to_string(index=False))
    bad = check_df[check_df["status"] != "ok"]
    if not bad.empty:
        raise RuntimeError(f"NeuralBench check_model failed on {len(bad)} probe(s).")
    if args.neuralbench_check_only:
        return
    scores = evaluate_model(
        adapter,
        "eeg",
        tasks,
        name=args.neuralbench_name,
        overrides=EEGX_NEURALBENCH_OVERRIDES,
        downstream_wrapper=args.neuralbench_wrapper,
        download=not args.no_neuralbench_download,
        prepare=not args.no_neuralbench_prepare,
        cluster=args.neuralbench_cluster,
        debug=args.neuralbench_debug,
    )
    out_csv = Path(args.output_dir) / "neuralbench_scores.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_csv, index=False)
    print(f"Saved NeuralBench scores ({len(scores)} rows) to {out_csv}")
    if not scores.empty:
        print(scores.to_string(index=False))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--abnormal-root", type=Path, default=DEFAULT_ABNORMAL)
    p.add_argument("--healthy-root", type=Path, default=DEFAULT_HEALTHY)
    p.add_argument("--output-dir", type=Path, default=Path("eegx_tuab_release"))
    p.add_argument(
        "--eval-only",
        type=Path,
        default=None,
        help="Skip pretraining and evaluate this saved EEGX dir.",
    )
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--patch-size", type=int, default=32)
    p.add_argument("--sfreq", type=float, default=128.0)
    p.add_argument("--window-seconds", type=float, default=10.0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2.4e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--max-subjects", type=int, default=0)
    p.add_argument("--max-windows-per-file", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    # NeuralBench evaluation harness options
    p.add_argument(
        "--neuralbench-task",
        nargs="+",
        default=[],
        help="NeuralBench EEG task(s) or suite (e.g. lite, pathology, motor_imagery, all).",
    )
    p.add_argument("--neuralbench-name", default="eegx-v2-tuab")
    p.add_argument(
        "--neuralbench-wrapper",
        default="ft_mean_linear",
        help="NeuralBench downstream preset (e.g. frozen_mean_linear, ft_mean_linear, lpft_no-agg_attentive).",
    )
    p.add_argument(
        "--neuralbench-cluster", default=None, choices=[None, "auto", "slurm"]
    )
    p.add_argument("--neuralbench-check-only", action="store_true")
    p.add_argument("--neuralbench-debug", action="store_true")
    p.add_argument("--no-neuralbench-download", action="store_true")
    p.add_argument("--no-neuralbench-prepare", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    enc_dir = args.eval_only if args.eval_only is not None else pretrain(args)
    if args.neuralbench_task:
        evaluate_with_neuralbench(enc_dir, args)


if __name__ == "__main__":
    main()
