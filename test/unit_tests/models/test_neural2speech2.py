# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for Neural2Speech2."""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import nn

from braindecode.functional import sinusoidal_positional_encoding
from braindecode.models import Neural2Speech2


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=6,
        n_outputs=5,
        n_times=64,
        patch_size=8,
        patch_stride=4,
        embed_dim=24,
        acoustic_layers=2,
        acoustic_hidden_dim=12,
        n_layers=2,
        n_heads=4,
        mlp_ratio=2.0,
        qkv_bias=True,
        pos_encoding_base=10000.0,
        attn_drop_prob=0.0,
        drop_prob=0.0,
        norm_eps=1e-5,
        activation=nn.GELU,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.12 * torch.sin(flat * 0.31 + (idx + 1) * 0.43)
            if param.ndim >= 2:
                vals = vals + 0.05 * torch.cos(flat * 0.19 - idx * 0.29)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight.fill_(1.0)
                m.bias.zero_()


def test_neural2speech2_default_params_return_features_and_decode_frames():
    default_model = Neural2Speech2(n_chans=22, n_outputs=4).eval()
    assert sum(p.numel() for p in default_model.parameters()) == 3_416_580
    assert default_model.embed_dim == 256
    assert default_model.acoustic_hidden_dim == 128
    assert default_model.n_heads == 8
    assert default_model.n_layers == 3
    assert default_model.acoustic_layers == 2

    model = Neural2Speech2(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 6 * 64, dtype=torch.float64) * 0.17).reshape(
        2, 6, 64
    )
    n_frames = (64 - 8) // 4 + 1
    with torch.no_grad():
        out = model(x)
        frames = model.decode_frames(x)
        feats = model(x, return_features=True)
        expected = model.final_layer(feats["features"])

    assert out.shape == (2, 5)
    assert frames.shape == (2, n_frames, 5)
    assert torch.allclose(frames.mean(dim=1), out, atol=1e-13, rtol=0.0)
    assert set(feats) >= {
        "features",
        "embedding",
        "acoustic_features",
        "linguistic_features",
        "cls_token",
    }
    assert feats["features"].shape == (2, 24)
    assert feats["acoustic_features"].shape == (2, 24)
    assert feats["linguistic_features"].shape == (2, 24)
    assert feats["cls_token"] is None
    assert torch.equal(feats["features"], feats["embedding"])
    assert torch.allclose(out, expected, atol=1e-14, rtol=0.0)

    # Free time axis: arbitrary sequence lengths yield exact closed-form frame counts
    for n_times in (40, 96, 120):
        x_var = torch.randn(2, 6, n_times, dtype=torch.float64)
        exp_frames = (n_times - 8) // 4 + 1
        with torch.no_grad():
            y_var = model(x_var)
            f_var = model.decode_frames(x_var)
        assert y_var.shape == (2, 5)
        assert f_var.shape == (2, exp_frames, 5)

    model.reset_head(n_outputs=7)
    with torch.no_grad():
        assert model(x).shape == (2, 7)
        assert model.decode_frames(x).shape == (2, n_frames, 7)


def test_neural2speech2_construction_and_runtime_validation():
    with pytest.raises(ValueError, match="activation"):
        Neural2Speech2(**_small_kwargs(activation=nn.GELU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="divisible"):
        Neural2Speech2(**_small_kwargs(embed_dim=26, n_heads=4))
    with pytest.raises(ValueError):
        Neural2Speech2(**_small_kwargs(n_heads=0))
    with pytest.raises(ValueError, match="patch_size"):
        Neural2Speech2(**_small_kwargs(n_times=6, patch_size=8))

    # Single-layer LSTM with nonzero drop_prob must not emit a PyTorch warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m_single = Neural2Speech2(
            **_small_kwargs(acoustic_layers=1, drop_prob=0.2)
        ).eval()
    assert not caught
    assert m_single(torch.randn(2, 6, 64)).shape == (2, 5)

    # A13: changing only embed_dim to 128 succeeds with default n_heads=8
    m128 = Neural2Speech2(n_chans=6, n_outputs=5, embed_dim=128).eval()
    with torch.no_grad():
        y128 = m128(torch.randn(2, 6, 64))
    assert y128.shape == (2, 5) and torch.isfinite(y128).all()

    model = Neural2Speech2(**_small_kwargs()).eval()
    with pytest.raises(ValueError, match="3-D"):
        model.forward(torch.randn(2, 6, 64, 1))
    with pytest.raises(ValueError, match="at least 8 time samples"):
        model(torch.randn(2, 6, 4))
    with pytest.raises(ValueError, match="patch_size"):
        model.forward(torch.randn(2, 6, 4))


def test_neural2speech2_dual_pathways_and_gated_fusion_equations():
    model = Neural2Speech2(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 6 * 64, dtype=torch.float64) * 0.21).reshape(
        2, 6, 64
    )

    # Step-by-step equation verification in float64
    with torch.no_grad():
        tok = model.patch_act(model.patch_norm(model.patch_embed(x).transpose(1, 2)))
        pe = sinusoidal_positional_encoding(
            tok.size(1), 24, device=tok.device, dtype=tok.dtype, base=10000.0
        ).unsqueeze(0)
        tok = tok + pe
        h_ac_raw, _ = model.acoustic_encoder(tok)
        h_ac_ref = model.acoustic_norm(model.acoustic_proj(h_ac_raw))
        h_ling_ref = tok
        for blk in model.linguistic_blocks:
            h_ling_ref = blk(h_ling_ref)
        h_ling_ref = model.linguistic_norm(h_ling_ref)
        gate_ref = torch.sigmoid(
            model.fusion_gate(torch.cat((h_ac_ref, h_ling_ref), dim=-1))
        )
        h_fused_ref = model.fusion_norm(
            gate_ref * h_ac_ref + (1.0 - gate_ref) * h_ling_ref
        )

        feats = model(x, return_features=True)
        frames = model.decode_frames(x)
        out = model(x)

    assert torch.allclose(
        feats["acoustic_features"], h_ac_ref.mean(dim=1), atol=1e-13, rtol=0.0
    )
    assert torch.allclose(
        feats["linguistic_features"], h_ling_ref.mean(dim=1), atol=1e-13, rtol=0.0
    )
    assert torch.allclose(
        feats["features"], h_fused_ref.mean(dim=1), atol=1e-13, rtol=0.0
    )
    assert torch.allclose(frames, model.final_layer(h_fused_ref), atol=1e-13, rtol=0.0)
    assert torch.allclose(
        out, model.final_layer(h_fused_ref.mean(dim=1)), atol=1e-13, rtol=0.0
    )

    # Pathway isolation: acoustic perturbation changes acoustic+fused, not linguistic
    with torch.no_grad():
        orig_ac_w = model.acoustic_proj.weight.clone()
        model.acoustic_proj.weight.mul_(2.5)
        feats_ac = model(x, return_features=True)
        out_ac = model(x)
        model.acoustic_proj.weight.copy_(orig_ac_w)
    assert not torch.allclose(
        feats["acoustic_features"], feats_ac["acoustic_features"], atol=1e-6
    )
    assert torch.allclose(
        feats["linguistic_features"], feats_ac["linguistic_features"], atol=1e-14
    )
    assert not torch.allclose(out, out_ac, atol=1e-6)

    # Linguistic perturbation changes linguistic+fused, not acoustic
    with torch.no_grad():
        orig_ling_w = model.linguistic_blocks[-1].mlp.fc2.weight.clone()
        model.linguistic_blocks[-1].mlp.fc2.weight.mul_(2.5)
        feats_ling = model(x, return_features=True)
        out_ling = model(x)
        model.linguistic_blocks[-1].mlp.fc2.weight.copy_(orig_ling_w)
    assert not torch.allclose(
        feats["linguistic_features"], feats_ling["linguistic_features"], atol=1e-6
    )
    assert torch.allclose(
        feats["acoustic_features"], feats_ling["acoustic_features"], atol=1e-14
    )
    assert not torch.allclose(out, out_ling, atol=1e-6)

    # Sigmoid cross-fusion gate extremes: g -> 1 selects acoustic, g -> 0 selects linguistic
    with torch.no_grad():
        model.fusion_gate.weight.zero_()
        model.fusion_gate.bias.fill_(40.0)
        fused_ac_only = model(x, return_features=True)["features"]
        expected_ac_only = model.fusion_norm(h_ac_ref).mean(dim=1)

        model.fusion_gate.bias.fill_(-40.0)
        fused_ling_only = model(x, return_features=True)["features"]
        expected_ling_only = model.fusion_norm(h_ling_ref).mean(dim=1)

    assert torch.allclose(fused_ac_only, expected_ac_only, atol=1e-12, rtol=0.0)
    assert torch.allclose(fused_ling_only, expected_ling_only, atol=1e-12, rtol=0.0)
    assert not torch.allclose(fused_ac_only, fused_ling_only, atol=1e-4)


def test_neural2speech2_positional_encoding_bidirectionality_and_dropout():
    m_base = Neural2Speech2(**_small_kwargs(pos_encoding_base=10000.0)).double().eval()
    _det_fill_(m_base)
    m_alt = Neural2Speech2(**_small_kwargs(pos_encoding_base=50.0)).double().eval()
    m_alt.load_state_dict(m_base.state_dict())

    x = torch.sin(torch.arange(2 * 6 * 64, dtype=torch.float64) * 0.23).reshape(
        2, 6, 64
    )
    with torch.no_grad():
        y_base = m_base(x)
        y_alt = m_alt(x)
    assert not torch.allclose(y_base, y_alt, atol=1e-6)

    # Perturbing only the last 4 samples [60:64] (strictly after frame -2's
    # receptive field [52:60]) alters both overall output AND frame -2 of the
    # bidirectional acoustic pathway (proving backward recurrence)
    x_tail = x.clone()
    x_tail[:, :, -4:] += 4.0
    with torch.no_grad():
        _, h_ac_0, _ = m_base._encode_pathways(x)
        _, h_ac_tail, _ = m_base._encode_pathways(x_tail)
        y_tail = m_base(x_tail)
    assert not torch.allclose(y_base, y_tail, atol=1e-6)
    assert not torch.allclose(h_ac_0[:, -2, :], h_ac_tail[:, -2, :], atol=1e-6)

    # Isolated head_drop stochasticity in train mode and determinism in eval mode
    m_head_drop = Neural2Speech2(
        **_small_kwargs(acoustic_layers=1, drop_prob=0.5, attn_drop_prob=0.0)
    ).train()
    _det_fill_(m_head_drop)
    m_head_drop.pos_drop.p = 0.0
    x_tr = torch.randn(3, 6, 64)
    torch.manual_seed(101)
    o1 = m_head_drop(x_tr)
    torch.manual_seed(202)
    o2 = m_head_drop(x_tr)
    assert not torch.allclose(o1, o2)
    m_head_drop.eval()
    with torch.no_grad():
        assert torch.equal(m_head_drop(x_tr), m_head_drop(x_tr))

    # Isolated attn_drop_prob stochasticity in train mode
    m_attn_drop = Neural2Speech2(
        **_small_kwargs(drop_prob=0.0, attn_drop_prob=0.5)
    ).train()
    _det_fill_(m_attn_drop)
    torch.manual_seed(303)
    a1 = m_attn_drop(x_tr)
    torch.manual_seed(404)
    a2 = m_attn_drop(x_tr)
    assert not torch.allclose(a1, a2)
