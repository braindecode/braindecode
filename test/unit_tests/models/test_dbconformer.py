# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for DBConformer."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import DBConformer


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=6,
        n_outputs=4,
        n_times=80,
        sfreq=250.0,
        embed_dim=16,
        n_heads=4,
        temporal_depth=2,
        spatial_depth=2,
        radix=2,
        temporal_kernel_size=15,
        patch_size=20,
        spatial_conv_channels=8,
        spatial_kernel_size=9,
        spatial_stride=3,
        head_hidden_dims=(16, 8),
        head_drop_probs=(0.0, 0.0),
        drop_prob=0.0,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.12 * torch.sin(flat * 0.37 + (idx + 1) * 0.41)
            if param.ndim >= 2:
                vals = vals + 0.07 * torch.cos(flat * 0.19 - idx * 0.31)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                m.weight.fill_(1.0)
                m.bias.zero_()


def test_dbconformer_default_parameter_count_and_return_features():
    default_model = DBConformer(
        n_chans=22, n_outputs=4, n_times=1000, sfreq=250.0
    ).eval()
    assert sum(p.numel() for p in default_model.parameters()) == 176_029
    assert default_model.n_patches == 8

    model = DBConformer(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 6 * 80, dtype=torch.float64) * 0.19).reshape(
        2, 6, 80
    )
    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
        expected = model.final_layer(feats["features"])
    assert out.shape == (2, 4)
    assert feats["features"].shape == (2, 8)
    assert feats["branch_features"].shape == (2, 32)
    assert feats["temporal_features"].shape == (2, 16)
    assert feats["spatial_features"].shape == (2, 16)
    assert feats["cls_token"] is None
    assert torch.equal(out, expected)


def test_dbconformer_construction_validation():
    with pytest.raises(ValueError, match="divisible"):
        DBConformer(**_small_kwargs(embed_dim=18, n_heads=4))
    with pytest.raises(ValueError, match="patch_size"):
        DBConformer(**_small_kwargs(n_times=16, patch_size=20))
    with pytest.raises(ValueError, match="same length"):
        DBConformer(**_small_kwargs(head_hidden_dims=(16, 8), head_drop_probs=(0.2,)))
    with pytest.raises(ValueError, match="activation"):
        DBConformer(**_small_kwargs(activation=nn.ELU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stem_activation"):
        DBConformer(**_small_kwargs(stem_activation=nn.GELU()))  # type: ignore[arg-type]


def test_dbconformer_radix_multiscale_stem_and_embed_scaled_attention():
    model = (
        DBConformer(**_small_kwargs(radix=2, temporal_kernel_size=15)).double().eval()
    )
    _det_fill_(model)
    # Kernels for radix=2 from 15: 15 and (15 // 2) | 1 = 7
    k0 = model.temporal_stem.temporal_branches[0][0].kernel_size[0]
    k1 = model.temporal_stem.temporal_branches[1][0].kernel_size[0]
    assert (k0, k1) == (15, 7)

    # Zeroing branch 1 changes temporal_stem output, proving both radix branches contribute
    x = torch.sin(torch.arange(2 * 6 * 80, dtype=torch.float64) * 0.23).reshape(
        2, 6, 80
    )
    with torch.no_grad():
        t_before = model.temporal_stem(x)
        model.temporal_stem.temporal_branches[1][0].weight.zero_()
        t_after = model.temporal_stem(x)
    assert not torch.allclose(t_before, t_after, atol=1e-6)

    # Exact formula check on _EmbedScaledSelfMixer: scale == embed_dim ** -0.5
    mixer = model.temporal_blocks[0].attn
    tok = torch.cos(torch.arange(2 * 5 * 16, dtype=torch.float64) * 0.29).reshape(
        2, 5, 16
    )
    with torch.no_grad():
        q, k, v = mixer.qkv(tok).chunk(3, dim=-1)
        q = q.reshape(2, 5, 4, 4).transpose(1, 2)
        k = k.reshape(2, 5, 4, 4).transpose(1, 2)
        v = v.reshape(2, 5, 4, 4).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * (16**-0.5)
        expected = mixer.proj(
            (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(2, 5, 16)
        )
        actual = mixer(tok)
    assert torch.allclose(actual, expected, atol=1e-14, rtol=0.0)


def test_dbconformer_channel_attention_positional_embeddings_and_branches():
    model = DBConformer(**_small_kwargs(use_channel_attention=True)).double().eval()
    _det_fill_(model)
    with torch.no_grad():
        model.final_layer.weight.mul_(4.0)
        # Make channel_attn_pool strongly non-uniform so it differs from uniform mean
        model.channel_attn_pool[0].weight.mul_(5.0)
        model.channel_attn_pool[2].weight.copy_(
            torch.linspace(-2.0, 2.5, 16, dtype=torch.float64).unsqueeze(0)
        )

    s_tok = torch.sin(torch.arange(2 * 6 * 16, dtype=torch.float64) * 0.31).reshape(
        2, 6, 16
    )
    with torch.no_grad():
        attn_pooled = model._pool_spatial_tokens(s_tok)
        scores = model.channel_attn_pool(s_tok)
        expected_pool = (torch.softmax(scores, dim=1) * s_tok).sum(dim=1)
    assert torch.allclose(attn_pooled, expected_pool, atol=1e-14, rtol=0.0)
    assert not torch.allclose(attn_pooled, s_tok.mean(dim=1), atol=1e-4)

    # Verify both temporal_pos_emb and spatial_pos_emb affect branch outputs
    x = torch.sin(torch.arange(2 * 6 * 80, dtype=torch.float64) * 0.17).reshape(
        2, 6, 80
    )
    with torch.no_grad():
        f0 = model(x, return_features=True)
        raw_t = model.temporal_pos_emb(model.temporal_stem(x)).mean(dim=1)
        raw_s = model._pool_spatial_tokens(model.spatial_pos_emb(model.spatial_stem(x)))
        model.temporal_pos_emb.encoding.add_(0.9)
        f_tpos = model(x, return_features=True)
        model.spatial_pos_emb.encoding.add_(0.9)
        f_spos = model(x, return_features=True)
    assert not torch.allclose(f0["temporal_features"], raw_t, atol=1e-6)
    assert not torch.allclose(f0["spatial_features"], raw_s, atol=1e-6)
    assert not torch.allclose(
        f0["temporal_features"], f_tpos["temporal_features"], atol=1e-6
    )
    assert not torch.allclose(
        f_tpos["spatial_features"], f_spos["spatial_features"], atol=1e-6
    )

    # Both temporal and spatial branches drive final logits
    with torch.no_grad():
        y_base = model(x)
        # Zero temporal branch contribution vs zero spatial branch contribution
        bf_no_t = torch.cat(
            (torch.zeros_like(f_spos["temporal_features"]), f_spos["spatial_features"]),
            dim=-1,
        )
        bf_no_s = torch.cat(
            (f_spos["temporal_features"], torch.zeros_like(f_spos["spatial_features"])),
            dim=-1,
        )
        y_no_t = model.final_layer(model.head_mlp(bf_no_t))
        y_no_s = model.final_layer(model.head_mlp(bf_no_s))
    assert not torch.allclose(y_base, y_no_t, atol=1e-5)
    assert not torch.allclose(y_base, y_no_s, atol=1e-5)

    # Without channel attention & positional embeddings, plus train-mode dropout
    m_mean = DBConformer(
        **_small_kwargs(
            use_channel_attention=False,
            use_pos_emb=False,
            drop_prob=0.5,
            head_drop_probs=(0.0, 0.0),
        )
    ).train()
    assert m_mean.channel_attn_pool is None
    x_tr = torch.randn(3, 6, 80)
    torch.manual_seed(1)
    y1 = m_mean(x_tr)
    torch.manual_seed(2)
    y2 = m_mean(x_tr)
    assert not torch.allclose(y1, y2)

    m_hdrop = DBConformer(
        **_small_kwargs(drop_prob=0.0, head_drop_probs=(0.5, 0.4))
    ).train()
    torch.manual_seed(3)
    h1 = m_hdrop(x_tr)
    torch.manual_seed(4)
    h2 = m_hdrop(x_tr)
    assert not torch.allclose(h1, h2)
