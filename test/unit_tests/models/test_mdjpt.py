# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for MdJPT."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import MdJPT
from braindecode.models.mdjpt import _MDJPT_UNIFIED_CHANNELS


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=4,
        n_outputs=3,
        n_times=80,
        sfreq=125.0,
        patch_size=16,
        patch_stride=8,
        embed_dim=24,
        n_heads=4,
        n_layers=2,
        mlp_ratio=2.0,
        attn_drop_prob=0.0,
        drop_prob=0.0,
        head_hidden_dim=32,
        head_drop_prob=0.0,
        revin=True,
        revin_affine=True,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.13 * torch.sin(flat * 0.37 + (idx + 1) * 0.51)
            if param.ndim >= 2:
                vals = vals + 0.07 * torch.cos(flat * 0.23 - idx * 0.29)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight.fill_(1.0)
                m.bias.zero_()


def test_mdjpt_canonical_shapes_return_features_and_reset_head():
    # Canonical SEED affective EEG geometry: 60 channels, 5 s at 125 Hz (625 samples)
    seed_model = MdJPT(n_chans=60, n_outputs=3, n_times=625, sfreq=125.0).eval()
    assert seed_model.n_model_chans == 60
    assert seed_model.n_patches == 99  # (625 - 32) // 6 + 1

    model = MdJPT(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 4 * 80, dtype=torch.float64) * 0.19).reshape(
        2, 4, 80
    )
    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
        expected = model.final_layer(feats["features"])
    assert out.shape == (2, 3)
    assert feats["features"].shape == (2, 16)
    assert torch.equal(feats["features"], feats["embedding"])
    assert feats["cls_token"] is None
    assert torch.equal(out, expected)

    model.reset_head(7)
    with torch.no_grad():
        assert model(x).shape == (2, 7)


def test_mdjpt_construction_validation():
    with pytest.raises(ValueError, match="divisible"):
        MdJPT(**_small_kwargs(embed_dim=25, n_heads=4))
    with pytest.raises(ValueError, match="patch_size"):
        MdJPT(**_small_kwargs(n_times=12, patch_size=16))
    with pytest.raises(ValueError, match="head_hidden_dim"):
        MdJPT(**_small_kwargs(head_hidden_dim=1))
    with pytest.raises(ValueError, match="activation"):
        MdJPT(**_small_kwargs(activation=nn.GELU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="head_activation"):
        MdJPT(**_small_kwargs(head_activation=nn.ReLU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="chs_info"):
        MdJPT(**_small_kwargs(align_channels=True, chs_info=None))
    with pytest.raises(ValueError, match="interpolate"):
        MdJPT(
            **_small_kwargs(
                n_chans=2,
                align_channels=True,
                chs_info=[
                    {"ch_name": "UNKNOWN1", "kind": "eeg"},
                    {"ch_name": "UNKNOWN2", "kind": "eeg"},
                ],
            )
        )
    model = MdJPT(**_small_kwargs()).eval()
    with pytest.raises(ValueError, match="3-D"):
        model.forward(torch.randn(4, 80))


def test_mdjpt_revin_formula_and_batch_independence():
    x = torch.sin(torch.arange(2 * 4 * 80, dtype=torch.float64) * 0.21).reshape(
        2, 4, 80
    )
    x = x * torch.tensor([1.0, 3.0, 0.5, 2.0], dtype=torch.float64)[None, :, None]
    x = x + torch.tensor([5.0, -2.0, 1.5, 0.3], dtype=torch.float64)[None, :, None]

    # Exact RevIN formula with affine=True and subtract_last=False
    model = (
        MdJPT(**_small_kwargs(revin=True, revin_affine=True, revin_eps=1e-5))
        .double()
        .eval()
    )
    _det_fill_(model)
    with torch.no_grad():
        w = model.revin_layer.affine_weight.view(1, -1, 1)
        b = model.revin_layer.affine_bias.view(1, -1, 1)
        mean = x.mean(dim=-1, keepdim=True)
        stdev = torch.sqrt(x.var(dim=-1, unbiased=False, keepdim=True) + 1e-5)
        expected_norm = (x - mean) / stdev * w + b
        actual_norm = model.revin_layer(x)
    assert torch.allclose(actual_norm, expected_norm, atol=1e-14, rtol=0.0)

    # Exact RevIN formula with subtract_last=True and affine=False
    model_last = (
        MdJPT(
            **_small_kwargs(
                revin=True, revin_affine=False, subtract_last=True, revin_eps=1e-4
            )
        )
        .double()
        .eval()
    )
    with torch.no_grad():
        stdev_last = torch.sqrt(x.var(dim=-1, unbiased=False, keepdim=True) + 1e-4)
        expected_last = (x - x[:, :, -1:]) / stdev_last
        actual_last = model_last.revin_layer(x)
    assert torch.allclose(actual_last, expected_last, atol=1e-14, rtol=0.0)

    # Strict batch independence: perturbing sample 1 must not alter sample 0
    x_mod = x.clone()
    x_mod[1] = x_mod[1] * -7.0 + 13.0
    with torch.no_grad():
        y0 = model(x)
        y1 = model(x_mod)
    assert torch.equal(y0[0], y1[0])

    # RevIN enabled vs disabled produce distinct outputs on shifted/scaled inputs
    model_no_revin = MdJPT(**_small_kwargs(revin=False)).double().eval()
    _det_fill_(model_no_revin)
    x_shifted = x + 10.0
    with torch.no_grad():
        # Per-channel constant shift is absorbed by RevIN (mean subtraction)
        assert torch.allclose(model(x), model(x_shifted), atol=1e-12, rtol=0.0)
        # Without RevIN, a large shift clearly changes logits
        assert not torch.allclose(
            model_no_revin(x), model_no_revin(x_shifted), atol=1e-4
        )


def test_mdjpt_spherical_channel_alignment_and_identity():
    # 4-electrode 10-20 subset with legacy alias T3 -> T7
    subset_chs = [
        {"ch_name": "Fp1", "kind": "eeg"},
        {"ch_name": "T3", "kind": "eeg"},
        {"ch_name": "Cz", "kind": "eeg"},
        {"ch_name": "O2", "kind": "eeg"},
    ]
    model_idw = (
        MdJPT(
            **_small_kwargs(
                n_chans=4,
                chs_info=subset_chs,
                align_channels=True,
                n_interp_neighbors=3,
                interp_power=2.0,
            )
        )
        .double()
        .eval()
    )
    _det_fill_(model_idw)
    assert model_idw.n_model_chans == 60
    w_idw = model_idw.channel_aligner.weight
    assert w_idw.shape == (60, 4)
    # Every canonical channel row sums to 1
    assert torch.allclose(
        w_idw.sum(dim=1), torch.ones(60, dtype=torch.float64), atol=1e-6
    )
    # Exact copies for matched channels (including legacy T3 -> T7)
    for src_idx, canon_name in ((0, "FP1"), (1, "T7"), (2, "CZ"), (3, "O2")):
        row_idx = _MDJPT_UNIFIED_CHANNELS.index(canon_name)
        expected_row = torch.zeros(4, dtype=torch.float64)
        expected_row[src_idx] = 1.0
        assert torch.allclose(w_idw[row_idx], expected_row, atol=1e-6)

    # Missing frontal site FPZ is much closer to Fp1 (idx 0) than Cz (idx 2), both
    # in the top-3 neighborhood, so IDW (p=2) assigns Fp1 strictly higher weight
    fpz_row = _MDJPT_UNIFIED_CHANNELS.index("FPZ")
    assert w_idw[fpz_row, 0] > w_idw[fpz_row, 2] > 0.0
    assert w_idw[fpz_row, 3] == 0.0

    # interp_power=0.0 gives uniform mean 1/k over k=3 nearest electrodes
    model_mean = (
        MdJPT(
            **_small_kwargs(
                n_chans=4,
                chs_info=subset_chs,
                align_channels=True,
                n_interp_neighbors=3,
                interp_power=0.0,
            )
        )
        .double()
        .eval()
    )
    w_mean = model_mean.channel_aligner.weight[fpz_row]
    nonzero = w_mean[w_mean > 0]
    assert nonzero.numel() == 3
    assert torch.allclose(
        nonzero, torch.full((3,), 1.0 / 3.0, dtype=torch.float64), atol=1e-6
    )

    # Perturbing O2 (idx 3) propagates through alignment into output
    x = torch.sin(torch.arange(2 * 4 * 80, dtype=torch.float64) * 0.17).reshape(
        2, 4, 80
    )
    x_o2 = x.clone()
    x_o2[:, 3, :] *= 2.5
    x_o2[:, 3, :40] += 1.7
    with torch.no_grad():
        assert not torch.allclose(model_idw(x), model_idw(x_o2), atol=1e-5)

    # Identity mode when all 60 canonical channels are already in canonical order
    canon_chs = [{"ch_name": name, "kind": "eeg"} for name in _MDJPT_UNIFIED_CHANNELS]
    model_id = MdJPT(
        **_small_kwargs(n_chans=60, chs_info=canon_chs, align_channels=True)
    )
    assert isinstance(model_id.channel_aligner, nn.Identity)
    model_id_no_info = MdJPT(**_small_kwargs(n_chans=60, align_channels=True))
    assert isinstance(model_id_no_info.channel_aligner, nn.Identity)


def test_mdjpt_patching_pos_embed_pooling_prenorm_and_dropout():
    x = torch.sin(torch.arange(2 * 4 * 80, dtype=torch.float64) * 0.17).reshape(
        2, 4, 80
    )
    model = MdJPT(**_small_kwargs()).double().eval()
    _det_fill_(model)
    assert model.n_patches == 9  # (80 - 16) // 8 + 1

    # Perturbing only the trailing samples [72:80] (seen only by the final patch)
    # alters output, verifying strided unfolding covers the entire window
    x_tail = x.clone()
    x_tail[:, :, 72:] += 2.5
    with torch.no_grad():
        y0 = model(x)
        y_tail = model(x_tail)
    assert not torch.allclose(y0, y_tail, atol=1e-6)

    # Exact verification that pool="mean" averages across all patches before head_mlp
    with torch.no_grad():
        z_norm = model.revin_layer(x)
        z_patches = z_norm.unfold(-1, model.patch_size, model.patch_stride)
        z_tok = model.patch_proj(z_patches).reshape(
            2 * model.n_model_chans, model.n_patches, model.embed_dim
        )
        z_tok = z_tok + model.pos_embed
        for enc_layer in model.encoder_layers:
            z_tok = enc_layer(z_tok)
        z_enc = z_tok.reshape(
            2, model.n_model_chans, model.n_patches, model.embed_dim
        ).permute(0, 1, 3, 2)
        expected_y0 = model.final_layer(model.head_mlp(z_enc.mean(dim=-1).flatten(1)))
    assert torch.allclose(y0, expected_y0, atol=1e-13, rtol=0.0)

    # Non-uniform positional embedding perturbation (not absorbed by LayerNorm)
    ramp = torch.linspace(-1.2, 1.2, model.embed_dim, dtype=torch.float64)[None, :]
    with torch.no_grad():
        model.pos_embed.add_(ramp)
        y_pos = model(x)
        model.pos_embed.sub_(ramp)
    assert not torch.allclose(y0, y_pos, atol=1e-6)

    # Every transformer layer and MLP head stage actively transforms the signal
    with torch.no_grad():
        saved = model.encoder_layers[-1].feed_forward.module[3].weight.clone()
        model.encoder_layers[-1].feed_forward.module[3].weight.mul_(2.3)
        y_enc = model(x)
        model.encoder_layers[-1].feed_forward.module[3].weight.copy_(saved)
        assert not torch.allclose(y0, y_enc, atol=1e-6)

        saved_h = model.head_mlp[3].weight.clone()
        model.head_mlp[3].weight.mul_(2.3)
        y_mlp = model(x)
        model.head_mlp[3].weight.copy_(saved_h)
        assert not torch.allclose(y0, y_mlp, atol=1e-6)

    # padding_patch="end" adds one extra trailing patch
    model_pad = MdJPT(**_small_kwargs(padding_patch="end")).double().eval()
    _det_fill_(model_pad)
    assert model_pad.n_patches == 10
    with torch.no_grad():
        assert model_pad(x).shape == (2, 3)

    # pool="flatten" preserves all patch tokens into head_mlp
    model_flat = MdJPT(**_small_kwargs(pool="flatten")).double().eval()
    _det_fill_(model_flat)
    assert model_flat.head_mlp[0].in_features == 4 * 24 * 9
    with torch.no_grad():
        y_flat = model_flat(x)
        y_flat_tail = model_flat(x_tail)
    assert y_flat.shape == (2, 3)
    assert not torch.allclose(y_flat, y_flat_tail, atol=1e-6)

    # pre_norm=True variant builds PreNormBlock stages and backpropagates cleanly
    model_pre = MdJPT(**_small_kwargs(pre_norm=True)).double().train()
    out_pre = model_pre(x)
    assert out_pre.shape == (2, 3)
    out_pre.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model_pre.parameters()
        if p.requires_grad
    )

    # head_drop_prob is stochastic in train mode and deterministic in eval mode
    model_drop = MdJPT(**_small_kwargs(head_drop_prob=0.5)).train()
    _det_fill_(model_drop)
    x_tr = torch.randn(3, 4, 80)
    torch.manual_seed(11)
    o1 = model_drop(x_tr)
    torch.manual_seed(22)
    o2 = model_drop(x_tr)
    assert not torch.allclose(o1, o2)
    model_drop.eval()
    with torch.no_grad():
        assert torch.equal(model_drop(x_tr), model_drop(x_tr))
