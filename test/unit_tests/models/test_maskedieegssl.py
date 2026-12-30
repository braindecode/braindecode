# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for MaskediEEGSSL."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import MaskediEEGSSL


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=6,
        n_outputs=23,
        n_times=140,
        sfreq=1000.0,
        embed_dim=32,
        n_heads=4,
        n_layers=2,
        ff_dim=64,
        head_hidden_dim=16,
        frame_size=20,
        frame_stride=10,
        context_order=2,
        context_step=2,
        drop_prob=0.0,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.13 * torch.sin(flat * 0.37 + (idx + 1) * 0.43)
            if param.ndim >= 2:
                vals = vals + 0.07 * torch.cos(flat * 0.19 - idx * 0.29)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight.fill_(1.0)
                m.bias.zero_()


def test_maskedieegssl_direct_frame_float64_parity_and_gradients():
    """Direct frame mode matches PyTorch pre-norm Transformer + ReLU Mel head in float64."""
    n_chans, n_times, n_outputs = 18, 12, 23
    embed_dim, n_heads, n_layers, ff_dim, head_hidden_dim = 32, 4, 2, 64, 16
    model = (
        MaskediEEGSSL(
            n_chans=n_chans,
            n_outputs=n_outputs,
            n_times=n_times,
            embed_dim=embed_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            ff_dim=ff_dim,
            head_hidden_dim=head_hidden_dim,
            frame_size=1,
            frame_stride=1,
            context_order=0,
            drop_prob=0.0,
        )
        .double()
        .eval()
    )
    _det_fill_(model)
    assert isinstance(model.frame_extractor, nn.Identity)
    assert model.n_frames == n_times
    assert model.feature_dim == n_chans

    # Build reference PyTorch pre-norm Transformer encoder + 2-layer ReLU Mel head
    ref_proj = nn.Linear(n_chans, embed_dim).double()
    ref_pos = nn.Parameter(model.pos_embed.detach().clone())
    enc_layer = nn.TransformerEncoderLayer(
        d_model=embed_dim,
        nhead=n_heads,
        dim_feedforward=ff_dim,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
        layer_norm_eps=model.norm_eps,
    ).double()
    ref_enc = nn.TransformerEncoder(
        enc_layer, num_layers=n_layers, enable_nested_tensor=False
    ).eval()
    ref_norm = nn.LayerNorm(embed_dim, eps=model.norm_eps).double()
    ref_mel = nn.Sequential(
        nn.Linear(embed_dim, head_hidden_dim),
        nn.ReLU(),
        nn.Linear(head_hidden_dim, n_outputs),
    ).double()

    with torch.no_grad():
        ref_proj.weight.copy_(model.input_proj.weight)
        ref_proj.bias.copy_(model.input_proj.bias)
        for blk, rlayer in zip(model.blocks, ref_enc.layers):
            rlayer.norm1.weight.copy_(blk.norm1.weight)
            rlayer.norm1.bias.copy_(blk.norm1.bias)
            rlayer.self_attn.in_proj_weight.copy_(blk.attn.qkv.weight)
            rlayer.self_attn.in_proj_bias.copy_(blk.attn.qkv.bias)
            rlayer.self_attn.out_proj.weight.copy_(blk.attn.proj.weight)
            rlayer.self_attn.out_proj.bias.copy_(blk.attn.proj.bias)
            rlayer.norm2.weight.copy_(blk.norm2.weight)
            rlayer.norm2.bias.copy_(blk.norm2.bias)
            rlayer.linear1.weight.copy_(blk.mlp.fc1.weight)
            rlayer.linear1.bias.copy_(blk.mlp.fc1.bias)
            rlayer.linear2.weight.copy_(blk.mlp.fc2.weight)
            rlayer.linear2.bias.copy_(blk.mlp.fc2.bias)
        ref_norm.weight.copy_(model.norm.weight)
        ref_norm.bias.copy_(model.norm.bias)
        ref_mel[0].weight.copy_(model.head_proj[0].weight)
        ref_mel[0].bias.copy_(model.head_proj[0].bias)
        ref_mel[2].weight.copy_(model.final_layer.weight)
        ref_mel[2].bias.copy_(model.final_layer.bias)

    x_bd = torch.sin(
        torch.arange(2 * n_chans * n_times, dtype=torch.float64) * 0.21
    ).reshape(2, n_chans, n_times)
    x_bd.requires_grad_(True)
    x_ref = x_bd.detach().transpose(1, 2).clone().requires_grad_(True)

    feats = model(x_bd, return_features=True)
    y_frames = model.decode_frames(x_bd)
    y_win = model(x_bd)

    ref_h = ref_norm(ref_enc(ref_proj(x_ref) + ref_pos[:, :n_times]))
    ref_frames = ref_mel(ref_h)
    ref_win = ref_frames.mean(dim=1)

    assert feats["features"].shape == (2, n_times, embed_dim)
    assert feats["embedding"].shape == (2, embed_dim)
    assert feats["cls_token"] is None
    assert torch.allclose(
        feats["embedding"], feats["features"].mean(dim=1), atol=1e-14, rtol=0.0
    )
    assert torch.allclose(feats["features"], ref_h, atol=1e-13, rtol=0.0)
    assert torch.allclose(y_frames, ref_frames, atol=1e-13, rtol=0.0)
    assert torch.allclose(y_win, ref_win, atol=1e-13, rtol=0.0)

    # Exact float64 backward input & parameter gradient parity
    model.zero_grad(set_to_none=True)
    y_win.square().mean().backward()
    ref_win.square().mean().backward()
    assert torch.allclose(x_bd.grad.transpose(1, 2), x_ref.grad, atol=1e-13, rtol=0.0)
    assert torch.allclose(
        model.final_layer.weight.grad, ref_mel[2].weight.grad, atol=1e-13, rtol=0.0
    )
    assert torch.allclose(model.pos_embed.grad, ref_pos.grad, atol=1e-13, rtol=0.0)


def test_maskedieegssl_quadrature_frontend_and_lag_stacking():
    """Verify closed-form frame counts, quadrature envelope formula, and lag order."""
    model = MaskediEEGSSL(**_small_kwargs()).double().eval()
    _det_fill_(model)
    # n_raw_frames = (140 - 20) // 10 + 1 = 13; guard = 2 * 2 = 4; n_frames = 13 - 8 = 5
    assert model.n_frames == 5
    assert model.n_lags == 5
    assert model.feature_dim == 6 * 5

    x = torch.sin(torch.arange(2 * 6 * 140, dtype=torch.float64) * 0.17).reshape(
        2, 6, 140
    )
    with torch.no_grad():
        # Exact quadrature envelope formula check on frame_extractor
        fe = model.frame_extractor
        iq = fe.quadrature_conv(x).reshape(2, 6, 2, 13)
        expected_env = torch.sqrt(iq.square().sum(dim=2) + model.envelope_eps)
        actual_env = fe(x)
        assert torch.allclose(actual_env, expected_env, atol=1e-14, rtol=0.0)

        # Exact lag-major channel-minor stacking check (offsets -4, -2, 0, +2, +4)
        frames = actual_env.transpose(1, 2)  # (2, 13, 6)
        offsets = [-4, -2, 0, 2, 4]
        centers = torch.arange(4, 9)
        idx = centers[:, None] + torch.tensor(offsets)[None, :]
        expected_tokens = frames[:, idx, :].reshape(2, 5, 30)
        z_expected = model.input_proj(expected_tokens) + model.pos_embed
        for blk in model.blocks:
            z_expected = blk(z_expected)
        z_expected = model.norm(z_expected)

        actual_feats = model(x, return_features=True)["features"]
        assert torch.allclose(actual_feats, z_expected, atol=1e-14, rtol=0.0)


def test_maskedieegssl_temporal_positions_pooling_dropout_and_reset_head():
    """Verify pos_embed sensitivity, trailing-frame contribution, dropout, and reset_head."""
    model = MaskediEEGSSL(**_small_kwargs()).double().eval()
    _det_fill_(model)

    x = torch.sin(torch.arange(2 * 6 * 140, dtype=torch.float64) * 0.23).reshape(
        2, 6, 140
    )
    # Perturbing only the trailing samples [125:140] affects only the final raw frame
    x_tail = x.clone()
    x_tail[:, :, 125:] += 3.5

    with torch.no_grad():
        y0 = model(x)
        y_tail = model(x_tail)
        y_frames = model.decode_frames(x)
        assert torch.allclose(y0, y_frames.mean(dim=1), atol=1e-14, rtol=0.0)
        pos_delta = torch.linspace(
            -1.0, 1.0, model.embed_dim, dtype=torch.float64
        ).view(1, 1, -1)
        model.pos_embed.add_(pos_delta)
        y_pos = model(x)

    assert not torch.allclose(y0, y_tail, atol=1e-6)
    assert not torch.allclose(y0, y_pos, atol=1e-6)

    # Train-mode dropout stochasticity
    m_drop = MaskediEEGSSL(**_small_kwargs(drop_prob=0.5)).train()
    _det_fill_(m_drop)
    x_tr = torch.randn(3, 6, 140)
    torch.manual_seed(10)
    o1 = m_drop(x_tr)
    torch.manual_seed(20)
    o2 = m_drop(x_tr)
    assert not torch.allclose(o1, o2)

    # reset_head preserves float64 dtype and updates n_outputs
    model.reset_head(7)
    assert model.n_outputs == 7
    with torch.no_grad():
        assert model(x).shape == (2, 7)


def test_maskedieegssl_construction_validation():
    """Invalid geometry, divisibility, or activation inputs fail at construction."""
    with pytest.raises(ValueError, match="divisible"):
        MaskediEEGSSL(**_small_kwargs(embed_dim=30, n_heads=4))
    with pytest.raises(ValueError, match="frame_size"):
        MaskediEEGSSL(**_small_kwargs(n_times=15, frame_size=20))
    with pytest.raises(ValueError, match="too short"):
        # n_raw_frames = (90 - 20) // 10 + 1 = 8 <= 2 * (2 * 2) = 8 -> 0 frames
        MaskediEEGSSL(**_small_kwargs(n_times=90, frame_size=20, frame_stride=10))
    with pytest.raises(ValueError, match="activation"):
        MaskediEEGSSL(**_small_kwargs(activation=nn.GELU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="head_activation"):
        MaskediEEGSSL(**_small_kwargs(head_activation=nn.ReLU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="3-D"):
        MaskediEEGSSL(**_small_kwargs()).eval()(torch.randn(2, 6))
