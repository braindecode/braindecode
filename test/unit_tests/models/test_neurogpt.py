# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for NeuroGPT."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import NeuroGPT
from braindecode.models.neurogpt import NEUROGPT_CHANNEL_ORDER


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=6,
        n_outputs=4,
        n_times=140,
        sfreq=250.0,
        chunk_samples=40,
        chunk_stride=30,
        n_filters_time=8,
        filter_time_length=5,
        pool_time_length=8,
        pool_time_stride=4,
        encoder_layers=2,
        encoder_heads=2,
        encoder_mlp_ratio=2.0,
        embed_dim=16,
        n_layers=2,
        n_heads=4,
        mlp_ratio=2.0,
        max_chunks=8,
        pool_mode="mean",
        attn_drop_prob=0.0,
        drop_prob=0.0,
        drop_path_prob=0.0,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.13 * torch.sin(flat * 0.37 + (idx + 1) * 0.51)
            if param.ndim >= 2:
                vals = vals + 0.07 * torch.cos(flat * 0.19 - idx * 0.29)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight.fill_(1.0)
                m.bias.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.fill_(1.0)
                m.bias.zero_()
                m.running_mean.zero_()
                m.running_var.fill_(1.0)


def test_neurogpt_paper_scale_param_count_and_return_features():
    with torch.device("meta"):
        paper_model = NeuroGPT(n_chans=22, n_outputs=4, n_times=1000, sfreq=250.0)
    assert paper_model.n_intra_tokens == 27
    assert paper_model.chunk_proj.in_features == 1080
    assert paper_model.chunk_proj.out_features == 768
    assert sum(p.numel() for p in paper_model.parameters()) == 86_095_916
    assert len(NEUROGPT_CHANNEL_ORDER) == 22

    model = NeuroGPT(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 6 * 140, dtype=torch.float64) * 0.17).reshape(
        2, 6, 140
    )
    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
        expected = model.final_layer(feats["features"])
    assert out.shape == (2, 4)
    assert feats["features"].shape == (2, 16)
    assert feats["tokens"].shape == (2, 4, 16)  # (140 - 40) // 30 + 1 = 4 chunks
    assert feats["cls_token"] is None
    assert torch.equal(out, expected)


def test_neurogpt_strict_causal_masking_and_pool_modes():
    # Non-overlapping chunks (chunk_samples=40, chunk_stride=40) over 160 samples = 4 chunks
    base_kw = _small_kwargs(n_times=160, chunk_samples=40, chunk_stride=40)
    model_mean = NeuroGPT(**{**base_kw, "pool_mode": "mean"}).double().eval()
    _det_fill_(model_mean)
    model_last = NeuroGPT(**{**base_kw, "pool_mode": "last"}).double().eval()
    model_last.load_state_dict(model_mean.state_dict())

    x = torch.sin(torch.arange(2 * 6 * 160, dtype=torch.float64) * 0.21).reshape(
        2, 6, 160
    )
    # Perturb ONLY future chunks 2 and 3 (samples [80:160]); chunks 0 and 1 are identical
    x_future = x.clone()
    x_future[:, :, 80:] += 3.5 * torch.cos(torch.arange(80, dtype=torch.float64) * 0.31)
    # Perturb ONLY chunk 0 (samples [0:40]); chunks 1..3 are identical
    x_past = x.clone()
    x_past[:, :, :40] += 3.5 * torch.sin(torch.arange(40, dtype=torch.float64) * 0.27)

    with torch.no_grad():
        f_base = model_mean(x, return_features=True)
        f_future = model_mean(x_future, return_features=True)
        f_past = model_mean(x_past, return_features=True)
        f_last = model_last(x, return_features=True)
        out_mean = model_mean(x)
        out_last = model_last(x)

    # Strict causality: future chunks [80:160] must NOT leak into chunk tokens 0 or 1
    torch.testing.assert_close(
        f_base["tokens"][:, :2], f_future["tokens"][:, :2], atol=1e-12, rtol=0.0
    )
    # Future chunks themselves must change
    assert not torch.allclose(
        f_base["tokens"][:, 2:], f_future["tokens"][:, 2:], atol=1e-4
    )
    # Past context must propagate forward: perturbing chunk 0 changes chunk 1
    assert not torch.allclose(f_base["tokens"][:, 1], f_past["tokens"][:, 1], atol=1e-4)

    # Pool mode equivalence and distinctness
    torch.testing.assert_close(
        f_base["features"], f_base["tokens"].mean(dim=1), atol=1e-13, rtol=0.0
    )
    torch.testing.assert_close(
        f_last["features"], f_last["tokens"][:, -1], atol=1e-13, rtol=0.0
    )
    assert not torch.allclose(out_mean, out_last, atol=1e-5)


def test_neurogpt_stem_positional_norms_interpolation_and_dropout():
    model = NeuroGPT(**_small_kwargs(max_chunks=3)).double().eval()
    _det_fill_(model)

    # Exact _ChunkConvStem formula check
    chunk_in = torch.sin(torch.arange(3 * 6 * 40, dtype=torch.float64) * 0.29).reshape(
        3, 6, 40
    )
    stem = model.chunk_stem
    with torch.no_grad():
        h = stem.conv_spat(stem.conv_time(chunk_in.unsqueeze(1)))
        expected_stem = (
            stem.proj(stem.drop(stem.pool(stem.act(stem.bn(h)))))
            .squeeze(2)
            .transpose(1, 2)
            .contiguous()
        )
        actual_stem = stem(chunk_in)
    torch.testing.assert_close(actual_stem, expected_stem, atol=1e-14, rtol=0.0)

    # Sensitivity to intra-chunk pos embed, chunk pos embed, encoder_norm, final_norm
    # Use non-constant ramps so LayerNorm cannot cancel a constant scalar shift.
    x = torch.sin(torch.arange(2 * 6 * 100, dtype=torch.float64) * 0.19).reshape(
        2, 6, 100
    )  # 3 chunks <= max_chunks=3
    with torch.no_grad():
        y0 = model(x)

        enc_ramp = torch.linspace(
            -1.0, 1.0, model.encoder_pos_embed.numel(), dtype=torch.float64
        ).reshape_as(model.encoder_pos_embed)
        model.encoder_pos_embed.add_(enc_ramp)
        y_enc_pos = model(x)
        model.encoder_pos_embed.sub_(enc_ramp)

        chk_ramp = torch.linspace(
            -1.0, 1.0, model.chunk_pos_embed.numel(), dtype=torch.float64
        ).reshape_as(model.chunk_pos_embed)
        model.chunk_pos_embed.add_(chk_ramp)
        y_chk_pos = model(x)
        model.chunk_pos_embed.sub_(chk_ramp)

        norm_scale = torch.linspace(
            0.5, 2.0, model.encoder_norm.weight.numel(), dtype=torch.float64
        )
        model.encoder_norm.weight.mul_(norm_scale)
        y_enc_norm = model(x)
        model.encoder_norm.weight.div_(norm_scale)

        fn_scale = torch.linspace(
            0.5, 2.0, model.final_norm.weight.numel(), dtype=torch.float64
        )
        model.final_norm.weight.mul_(fn_scale)
        y_fin_norm = model(x)
        model.final_norm.weight.div_(fn_scale)

        # Long recording exceeding max_chunks=3 (160 samples -> 5 chunks > 3)
        x_long = torch.sin(
            torch.arange(2 * 6 * 160, dtype=torch.float64) * 0.13
        ).reshape(2, 6, 160)
        f_long = model(x_long, return_features=True)
        model.chunk_pos_embed.add_(chk_ramp)
        f_long_shifted = model(x_long, return_features=True)

    assert not torch.allclose(y0, y_enc_pos, atol=1e-5)
    assert not torch.allclose(y0, y_chk_pos, atol=1e-5)
    assert not torch.allclose(y0, y_enc_norm, atol=1e-5)
    assert not torch.allclose(y0, y_fin_norm, atol=1e-5)
    assert f_long["tokens"].shape == (2, 5, 16)
    assert torch.isfinite(f_long["tokens"]).all()
    assert not torch.allclose(f_long["tokens"], f_long_shifted["tokens"], atol=1e-5)

    # Isolated train-mode dropout check on head_drop only + batch=1 BatchNorm guard
    m_drop = NeuroGPT(**_small_kwargs(drop_prob=0.5, attn_drop_prob=0.0)).eval()
    _det_fill_(m_drop)
    m_drop.head_drop.train()
    x_tr = torch.randn(3, 6, 100)
    torch.manual_seed(11)
    o1 = m_drop(x_tr)
    torch.manual_seed(22)
    o2 = m_drop(x_tr)
    assert not torch.allclose(o1, o2)

    m_drop.train()
    out_b1 = m_drop(torch.randn(1, 6, 40))
    assert out_b1.shape == (1, 4) and torch.isfinite(out_b1).all()
    assert m_drop.chunk_stem.bn.training is True


def test_neurogpt_canonical_montage_strategy_and_validation():
    subset = [{"ch_name": name, "kind": "eeg"} for name in NEUROGPT_CHANNEL_ORDER[:8]]
    model_strat = NeuroGPT(
        chs_info=subset,
        n_outputs=4,
        n_times=100,
        chunk_samples=40,
        chunk_stride=30,
        n_filters_time=8,
        filter_time_length=5,
        pool_time_length=8,
        pool_time_stride=4,
        encoder_layers=1,
        encoder_heads=2,
        embed_dim=16,
        n_layers=1,
        n_heads=4,
        channel_strategy="idw",
    ).eval()
    assert model_strat.n_chans == 22
    with torch.no_grad():
        out = model_strat(torch.randn(2, 8, 100))
    assert out.shape == (2, 4) and torch.isfinite(out).all()

    with pytest.raises(ValueError, match="divisible"):
        NeuroGPT(**_small_kwargs(embed_dim=17, n_heads=4))
    with pytest.raises(ValueError, match="divisible"):
        NeuroGPT(**_small_kwargs(n_filters_time=9, encoder_heads=2))
    with pytest.raises(ValueError):
        NeuroGPT(**_small_kwargs(n_heads=0))
    with pytest.raises(ValueError, match="chunk_samples"):
        NeuroGPT(**_small_kwargs(chunk_samples=4, filter_time_length=5))
    with pytest.raises(ValueError, match="pool_time_length"):
        NeuroGPT(
            **_small_kwargs(chunk_samples=10, filter_time_length=5, pool_time_length=12)
        )
    with pytest.raises(ValueError, match="pool_mode"):
        NeuroGPT(**_small_kwargs(pool_mode="max"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="activation"):
        NeuroGPT(**_small_kwargs(activation=nn.GELU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="conv_activation"):
        NeuroGPT(**_small_kwargs(conv_activation=nn.ELU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least"):
        NeuroGPT(**_small_kwargs(n_times=30, chunk_samples=40))

    m = NeuroGPT(**_small_kwargs()).eval()
    with pytest.raises(ValueError, match="3-D"):
        m.forward(torch.randn(6, 140))
    with pytest.raises(ValueError, match="at least"):
        m.forward(torch.randn(2, 6, 30))
