# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for MiSTR."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.functional import daubechies_filters, wavelet_decomposition
from braindecode.models import MiSTR


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=4,
        n_outputs=5,
        n_times=64,
        patch_size=16,
        patch_stride=8,
        n_wavelet_levels=3,
        wavelet_vanishing_moments=4,
        compressor_hidden_dim=16,
        latent_dim=12,
        embed_dim=16,
        n_heads=4,
        n_layers=2,
        ffn_dim=None,
        max_seq_len=32,
        drop_prob=0.0,
        activation=nn.ReLU,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.13 * torch.sin(flat * 0.31 + (idx + 1) * 0.47)
            if param.ndim >= 2:
                vals = vals + 0.07 * torch.cos(flat * 0.19 - idx * 0.23)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight.fill_(1.0)
                m.bias.zero_()


def test_mistr_default_geometry_return_features_and_reset_head():
    default_model = MiSTR(n_chans=22, n_outputs=4, n_times=1000).eval()
    assert sum(p.numel() for p in default_model.parameters()) == 48_452
    assert default_model.frame_feature_dim == 22 * 5
    assert default_model.ffn_dim == default_model.embed_dim == 32
    assert default_model.n_frames == 96

    model = MiSTR(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 4 * 64, dtype=torch.float64) * 0.17).reshape(
        2, 4, 64
    )
    n_frames = (64 - 16) // 8 + 1
    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
        expected_from_emb = model.final_layer(feats["embedding"])
        expected_from_frames = model.final_layer(feats["features"]).mean(dim=1)
    assert out.shape == (2, 5)
    assert feats["features"].shape == (2, n_frames, 16)
    assert feats["embedding"].shape == (2, 16)
    assert feats["cls_token"] is None
    assert torch.allclose(
        feats["embedding"], feats["features"].mean(dim=1), atol=1e-14, rtol=0.0
    )
    assert torch.allclose(out, expected_from_emb, atol=1e-14, rtol=0.0)
    assert torch.allclose(out, expected_from_frames, atol=1e-13, rtol=0.0)

    model.reset_head(n_outputs=7)
    with torch.no_grad():
        out_reset = model(x)
    assert out_reset.shape == (2, 7)


def test_mistr_construction_and_runtime_validation():
    with pytest.raises(ValueError, match="activation"):
        MiSTR(**_small_kwargs(activation=nn.ReLU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="divisible"):
        MiSTR(**_small_kwargs(embed_dim=18, n_heads=4))
    with pytest.raises(ValueError):
        MiSTR(**_small_kwargs(n_heads=0))
    with pytest.raises(ValueError, match="wavelet_vanishing_moments"):
        MiSTR(**_small_kwargs(patch_size=6, wavelet_vanishing_moments=4))
    with pytest.raises(ValueError, match="patch_size"):
        MiSTR(**_small_kwargs(n_times=12, patch_size=16))
    with pytest.raises(ValueError, match="max_seq_len"):
        MiSTR(**_small_kwargs(n_times=64, patch_size=16, patch_stride=8, max_seq_len=4))

    model = MiSTR(
        **_small_kwargs(n_times=32, patch_size=16, patch_stride=8, max_seq_len=4)
    ).eval()
    with pytest.raises(ValueError, match="3-D"):
        model(torch.randn(2, 4, 32, 32))
    with pytest.raises(ValueError, match="max_seq_len"):
        model.forward(torch.randn(2, 4, 64))


def test_mistr_wavelet_encoder_energies_and_sensitivity():
    model = MiSTR(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 4 * 64, dtype=torch.float64) * 0.21).reshape(
        2, 4, 64
    )
    with torch.no_grad():
        actual_energies = model.wavelet_encoder(x)
        # Recompute periodic db4 detail energies directly via functional API
        filters = daubechies_filters(4).double()
        windows = x.unfold(-1, 16, 8).transpose(1, 2)
        coeffs = wavelet_decomposition(windows, filters, n_levels=3)
        approx_len = model.wavelet_encoder._detail_split_sizes[0]
        parts = torch.split(
            coeffs, [approx_len, *model.wavelet_encoder._detail_split_sizes], dim=-1
        )
        expected_energies = torch.stack(
            [d.square().sum(dim=-1) for d in parts[1:]], dim=-1
        ).flatten(2)
        # Constant DC signal has zero detail coefficients (cA_L is excluded)
        dc_energies = model.wavelet_encoder(torch.full_like(x, 7.5))

    assert torch.allclose(actual_energies, expected_energies, atol=1e-6, rtol=1e-6)
    assert dc_energies.abs().max().item() < 1e-11

    # Trailing samples (seen only by the last sliding frame) and oscillating last channel
    # perturbation must affect output
    x_tail = x.clone()
    x_tail[:, :, -4:] += 3.5
    x_ch = x.clone()
    x_ch[:, -1, :] += 3.5 * torch.cos(torch.arange(64, dtype=torch.float64) * 1.1)
    with torch.no_grad():
        y0 = model(x)
        y_tail = model(x_tail)
        y_ch = model(x_ch)
    assert not torch.allclose(y0, y_tail, atol=1e-6)
    assert not torch.allclose(y0, y_ch, atol=1e-6)


def test_mistr_postnorm_transformer_parity_pos_encoding_and_dropout():
    model = MiSTR(**_small_kwargs(ffn_dim=24)).double().eval()
    _det_fill_(model)
    assert model.ffn_dim == 24

    # Build standard PyTorch post-norm TransformerEncoder layers with aligned weights
    ref_layers = nn.ModuleList(
        [
            nn.TransformerEncoderLayer(
                d_model=16,
                nhead=4,
                dim_feedforward=24,
                dropout=0.0,
                activation="relu",
                batch_first=True,
            ).double()
            for _ in range(2)
        ]
    ).eval()
    with torch.no_grad():
        for src, dst in zip(model.transformer_blocks, ref_layers):
            dst.self_attn.in_proj_weight.copy_(src.attention.module.qkv.weight)
            dst.self_attn.in_proj_bias.copy_(src.attention.module.qkv.bias)
            dst.self_attn.out_proj.weight.copy_(src.attention.module.proj.weight)
            dst.self_attn.out_proj.bias.copy_(src.attention.module.proj.bias)
            dst.norm1.weight.copy_(src.attention.layernorm.weight)
            dst.norm1.bias.copy_(src.attention.layernorm.bias)
            dst.linear1.weight.copy_(src.feed_forward.module[0].weight)
            dst.linear1.bias.copy_(src.feed_forward.module[0].bias)
            dst.linear2.weight.copy_(src.feed_forward.module[3].weight)
            dst.linear2.bias.copy_(src.feed_forward.module[3].bias)
            dst.norm2.weight.copy_(src.feed_forward.layernorm.weight)
            dst.norm2.bias.copy_(src.feed_forward.layernorm.bias)

    x = torch.sin(torch.arange(2 * 4 * 64, dtype=torch.float64) * 0.19).reshape(
        2, 4, 64
    )
    x_ref = x.detach().clone().requires_grad_(True)
    x_bd = x.detach().clone().requires_grad_(True)

    y_bd = model(x_bd)
    h = model.compressor(model.wavelet_encoder(x_ref))
    h = model.input_proj(h) + model.pos_encoding.encoding[:, : h.size(1), :]
    for layer in ref_layers:
        h = layer(h)
    y_ref = model.final_layer(h).mean(dim=1)

    assert torch.allclose(y_bd, y_ref, atol=1e-12, rtol=0.0)
    y_bd.square().mean().backward()
    y_ref.square().mean().backward()
    assert torch.allclose(x_bd.grad, x_ref.grad, atol=1e-12, rtol=0.0)

    # Positional encoding perturbation must alter output
    with torch.no_grad():
        y_before_pos = model(x)
        model.pos_encoding.encoding.add_(0.75)
        y_after_pos = model(x)
    assert not torch.allclose(y_before_pos, y_after_pos, atol=1e-6)

    # Compressor ReLU nonlinearity must be active (not bypassed)
    with torch.no_grad():
        model.compressor[0].weight.fill_(-0.5)
        model.compressor[0].bias.fill_(-1.0)
        lat_neg = model.compressor(torch.ones(2, 3, 12, dtype=torch.float64))
    assert torch.allclose(
        lat_neg,
        model.compressor[2].bias.expand_as(lat_neg),
        atol=1e-14,
        rtol=0.0,
    )

    # Dropout active in train mode, deterministic in eval mode
    m_drop = MiSTR(**_small_kwargs(drop_prob=0.5)).train()
    _det_fill_(m_drop)
    x_tr = torch.randn(3, 4, 64)
    torch.manual_seed(11)
    o1 = m_drop(x_tr)
    torch.manual_seed(22)
    o2 = m_drop(x_tr)
    assert not torch.allclose(o1, o2)
    m_drop.eval()
    with torch.no_grad():
        assert torch.equal(m_drop(x_tr), m_drop(x_tr))

    # Embedding resize test (embed_dim=128)
    m128 = MiSTR(n_chans=4, n_outputs=5, n_times=120, embed_dim=128).eval()
    assert m128.ffn_dim == 128
    with torch.no_grad():
        y128 = m128(torch.randn(2, 4, 120))
    assert y128.shape == (2, 5) and torch.isfinite(y128).all()
