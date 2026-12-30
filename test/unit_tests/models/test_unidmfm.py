# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for UniDMFM."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import UniDMFM


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=6,
        n_outputs=4,
        n_times=400,
        sfreq=200.0,
        patch_size=200,
        embed_dim=24,
        n_heads=4,
        n_layers=2,
        group_size=4,
        mlp_ratio=2.0,
        scale_kernels=(15, 49, 101),
        scale_strides=(5, 25, 50),
        scale_channels=8,
        scale_norm_groups=4,
        scale_pool_bins=10,
        max_channels=16,
        max_patches=12,
        drop_prob=0.0,
        drop_path_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.13 * torch.sin(flat * 0.31 + (idx + 1) * 0.47)
            if param.ndim >= 2:
                vals = vals + 0.07 * torch.cos(flat * 0.19 - idx * 0.29)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                flat = torch.arange(
                    m.weight.numel(), dtype=m.weight.dtype, device=m.weight.device
                )
                m.weight.copy_(1.0 + 0.1 * torch.sin(flat * 0.37))
                m.bias.copy_(0.05 * torch.cos(flat * 0.41))


def test_unidmfm_paper_defaults_meta_param_count_and_return_features():
    with torch.device("meta"):
        full = UniDMFM(n_chans=19, n_outputs=2, n_times=1000, sfreq=200.0)
    assert full.n_patches == 5
    assert full.embed_dim == 384
    assert full.n_heads == 12
    assert full.n_layers == 12
    assert full.final_layer.in_features == 19 * 5 * 384
    assert sum(p.numel() for p in full.parameters()) == 28_980_578

    model = UniDMFM(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 6 * 400, dtype=torch.float64) * 0.17).reshape(
        2, 6, 400
    )
    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
        expected = model.final_layer(feats["features"].flatten(1))
    assert out.shape == (2, 4)
    assert feats["features"].shape == (2, 6, 2, 24)
    assert feats["embedding"].shape == (2, 24)
    assert feats["cls_token"] is None
    assert torch.allclose(out, expected, atol=1e-14, rtol=0.0)


def test_unidmfm_construction_and_forward_validation():
    with pytest.raises(ValueError, match="divisible"):
        UniDMFM(**_small_kwargs(embed_dim=25, n_heads=4))
    with pytest.raises(ValueError, match="divisible"):
        UniDMFM(**_small_kwargs(scale_channels=10, scale_norm_groups=4))
    with pytest.raises(ValueError, match="same length"):
        UniDMFM(**_small_kwargs(scale_kernels=(15, 49), scale_strides=(5, 25, 50)))
    with pytest.raises(ValueError, match="at least one"):
        UniDMFM(**_small_kwargs(scale_kernels=(), scale_strides=()))
    with pytest.raises(ValueError, match="scale_kernels"):
        UniDMFM(**_small_kwargs(scale_kernels=(14, 49, 101)))
    with pytest.raises(ValueError, match="max_channels"):
        UniDMFM(**_small_kwargs(n_chans=6, max_channels=4))
    with pytest.raises(ValueError, match="max_patches"):
        UniDMFM(**_small_kwargs(n_times=400, patch_size=200, max_patches=1))
    with pytest.raises(ValueError, match="activation"):
        UniDMFM(**_small_kwargs(activation=nn.GELU()))  # type: ignore[arg-type]

    model = UniDMFM(**_small_kwargs(max_patches=2)).eval()
    with pytest.raises(ValueError, match="3-D"):
        model.forward(torch.zeros(6, 400))
    with pytest.raises(ValueError, match="max_patches"):
        model.forward(torch.zeros(1, 6, 600))


def test_unidmfm_multiscale_stem_and_factorized_stage_equations():
    model = (
        UniDMFM(**_small_kwargs(n_chans=6, group_size=4, n_layers=1)).double().eval()
    )
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 6 * 400, dtype=torch.float64) * 0.23).reshape(
        2, 6, 400
    )
    patches = x.reshape(2, 6, 2, 200)

    # Exact _MultiScaleStem reference equation
    stem = model.patch_tokenizer
    with torch.no_grad():
        x4d = patches.reshape(2, 12, 200).unsqueeze(1)
        branch_outs = []
        for br in stem.scale_branches:
            feat = br(x4d).permute(0, 2, 1, 3).reshape(24, stem.scale_channels, -1)
            branch_outs.append(stem.pool(feat).reshape(24, -1))
        ref_tokens = stem.proj_in(torch.cat(branch_outs, dim=1)).reshape(2, 6, 2, 24)
        ref_tokens = (
            ref_tokens
            + stem.channel_pos_emb[:, :6, :, :]
            + stem.patch_pos_emb[:, :, :2, :]
        )
        actual_tokens = stem(patches)
    assert torch.allclose(actual_tokens, ref_tokens, atol=1e-14, rtol=0.0)

    # Exact _FactorizedStage reference equation (asymmetric query pre-norm + grouped shared MHA)
    stage = model.stages[0]
    with torch.no_grad():
        t_in = actual_tokens.reshape(12, 2, 24)
        t_attn = stage.temporal_attn(stage.norm_temporal(t_in), t_in, t_in)[0]
        s_in = (t_in + t_attn).reshape(2, 6, 2, 24)
        groups = []
        for start, end in ((0, 4), (4, 6)):
            g_ch = end - start
            gf = s_in[:, start:end, :, :].permute(0, 2, 1, 3).reshape(4, g_ch, 24)
            q, k, v = stage.spatial_proj(gf).chunk(3, dim=-1)
            ga, _ = stage.temporal_attn(q, k, v)
            groups.append(
                stage.spatial_out(ga).reshape(2, 2, g_ch, 24).permute(0, 2, 1, 3)
            )
        s_out = stage.norm_spatial(s_in + torch.cat(groups, dim=1))
        ref_stage_out = s_out + stage.ffn(stage.norm_ffn(s_out))
        actual_stage_out = stage(actual_tokens)
    assert torch.allclose(actual_stage_out, ref_stage_out, atol=1e-14, rtol=0.0)

    # Spatial group isolation check: in 1 stage with group_size=4, channel 5 (group 1)
    # must NOT affect group 0 tokens [0:4], while channel 1 (group 0) MUST affect channel 0.
    with torch.no_grad():
        tok_g1 = actual_tokens.clone()
        tok_g1[:, 5, :, :] += 1.5
        out_g1 = stage(tok_g1)
        tok_g0 = actual_tokens.clone()
        tok_g0[:, 1, :, :] += 1.5
        out_g0 = stage(tok_g0)
    assert torch.allclose(out_g1[:, :4], actual_stage_out[:, :4], atol=1e-14, rtol=0.0)
    assert not torch.allclose(out_g1[:, 4:], actual_stage_out[:, 4:], atol=1e-6)
    assert not torch.allclose(out_g0[:, 0], actual_stage_out[:, 0], atol=1e-6)


def test_unidmfm_positions_pooling_non_divisible_and_regularization():
    model = UniDMFM(**_small_kwargs(pooling="mean")).double().eval()
    _det_fill_(model)
    assert model.final_layer.in_features == 24

    x = torch.sin(torch.arange(2 * 6 * 400, dtype=torch.float64) * 0.21).reshape(
        2, 6, 400
    )
    with torch.no_grad():
        y0 = model(x)
        feats = model(x, return_features=True)["features"]
        assert torch.allclose(
            y0, model.final_layer(feats.mean(dim=(1, 2))), atol=1e-14, rtol=0.0
        )

        # Non-uniform perturbations (avoid LayerNorm scalar-shift invariance)
        ch_delta = torch.linspace(-0.7, 0.7, 24, dtype=torch.float64)
        model.patch_tokenizer.channel_pos_emb.add_(ch_delta)
        y_ch = model(x)
        model.patch_tokenizer.patch_pos_emb.add_(ch_delta.flip(0))
        y_patch = model(x)
    assert not torch.allclose(y0, y_ch, atol=1e-6)
    assert not torch.allclose(y_ch, y_patch, atol=1e-6)

    # Non-divisible pad / crop / error equivalence
    x_odd = torch.sin(torch.arange(2 * 6 * 450, dtype=torch.float64) * 0.13).reshape(
        2, 6, 450
    )
    m_pad = (
        UniDMFM(**_small_kwargs(n_times=450, on_non_divisible="pad")).double().eval()
    )
    m_ref_pad = UniDMFM(**_small_kwargs(n_times=600)).double().eval()
    _det_fill_(m_pad)
    m_ref_pad.load_state_dict(m_pad.state_dict(), strict=True)
    with torch.no_grad():
        assert torch.allclose(
            m_pad(x_odd), m_ref_pad(F.pad(x_odd, (0, 150))), atol=1e-14, rtol=0.0
        )

    m_crop = (
        UniDMFM(**_small_kwargs(n_times=450, on_non_divisible="crop")).double().eval()
    )
    m_ref_crop = UniDMFM(**_small_kwargs(n_times=400)).double().eval()
    _det_fill_(m_crop)
    m_ref_crop.load_state_dict(m_crop.state_dict(), strict=True)
    with torch.no_grad():
        assert torch.allclose(
            m_crop(x_odd), m_ref_crop(x_odd[..., :400]), atol=1e-14, rtol=0.0
        )

    with pytest.raises(ValueError, match="divisible"):
        UniDMFM(**_small_kwargs(n_times=450, on_non_divisible="error"))

    # Stochastic depth schedule and train-mode dropout
    m_reg = UniDMFM(
        **_small_kwargs(n_layers=3, drop_prob=0.5, drop_path_rate=0.4)
    ).train()
    _det_fill_(m_reg)
    assert isinstance(m_reg.stages[0].drop_path, nn.Identity)
    assert pytest.approx(m_reg.stages[1].drop_path.drop_prob) == 0.2
    assert pytest.approx(m_reg.stages[2].drop_path.drop_prob) == 0.4
    x_tr = torch.randn(3, 6, 400)
    torch.manual_seed(11)
    o1 = m_reg(x_tr)
    torch.manual_seed(22)
    o2 = m_reg(x_tr)
    assert not torch.allclose(o1, o2)
