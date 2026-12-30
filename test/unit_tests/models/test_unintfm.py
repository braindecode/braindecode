# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Unit tests for the UniNTFM dual-domain brain-region MoE foundation model."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import UniNTFM


def _make_chs_info(names: list[str]) -> list[dict]:
    chs = []
    for idx, name in enumerate(names):
        angle = 2.0 * math.pi * idx / max(len(names), 1)
        loc = np.zeros(12, dtype=np.float64)
        loc[:3] = [0.08 * math.cos(angle), 0.08 * math.sin(angle), 0.03]
        chs.append({"ch_name": name, "kind": "eeg", "loc": loc})
    return chs


def _small_model(**overrides) -> UniNTFM:
    defaults = dict(
        n_chans=6,
        n_outputs=4,
        n_times=128,
        sfreq=250.0,
        n_regions=5,
        max_electrodes_per_region=4,
        embed_dim=32,
        n_layers=2,
        n_heads=4,
        mlp_ratio=2.0,
        n_experts=4,
        top_k_experts=2,
        drop_prob=0.0,
        attn_drop_prob=0.0,
        drop_path_prob=0.0,
    )
    defaults.update(overrides)
    return UniNTFM(**defaults)


def test_unintfm_forward_return_features_and_reset_head():
    torch.manual_seed(0)
    model = _small_model(n_chans=5, n_outputs=3).eval()
    x = torch.randn(2, 5, 128)
    with torch.no_grad():
        logits = model(x)
        feats = model(x, return_features=True)

    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()
    assert set(feats) == {"features", "embedding", "cls_token"}
    assert feats["features"].shape == (2, 5 * 4, 32)
    assert feats["embedding"].shape == (2, 32)
    assert feats["cls_token"] is None

    # Embedding must equal the masked mean over active slots, not all slots
    active_mask = model.active_token_mask.squeeze(0).squeeze(-1).bool()
    expected_emb = feats["features"][:, active_mask, :].mean(dim=1)
    torch.testing.assert_close(feats["embedding"], expected_emb, atol=1e-6, rtol=1e-6)
    unmasked_mean = feats["features"].mean(dim=1)
    assert not torch.allclose(feats["embedding"], unmasked_mean, atol=1e-5)

    # Readout must match final_layer(embedding) when eval / drop_prob=0
    torch.testing.assert_close(logits, model.final_layer(feats["embedding"]))

    # reset_head changes output width cleanly
    model.reset_head(n_outputs=7)
    with torch.no_grad():
        new_logits = model(x)
    assert new_logits.shape == (2, 7)
    assert torch.isfinite(new_logits).all()


def test_unintfm_anatomical_region_routing_and_overflow():
    names = ["Fp1", "F3", "C3", "Cz", "P3", "T7", "O1", "AUX1"]
    chs_info = _make_chs_info(names)
    model = _small_model(
        n_chans=None,
        chs_info=chs_info,
        max_electrodes_per_region=4,
    ).eval()

    slot_map = model.slot_map  # (20, 8)
    valid = model.key_valid_mask.view(-1)  # (20,)
    # Every input channel appears with total routing weight 1.0
    torch.testing.assert_close(slot_map.sum(dim=0), torch.ones(len(names)))
    assert int(valid.sum().item()) == len(names)

    # Canonical lobes: frontal=0 (Fp1, F3), central=1 (C3, Cz),
    # parietal=2 (P3), temporal=3 (T7), occipital=4 (O1)
    assert slot_map[0, 0] == 1.0 and slot_map[1, 1] == 1.0  # frontal
    assert slot_map[4, 2] == 1.0 and slot_map[5, 3] == 1.0  # central
    assert slot_map[8, 4] == 1.0  # parietal
    assert slot_map[12, 5] == 1.0  # temporal
    assert slot_map[16, 6] == 1.0  # occipital

    # Overflow (> R * E channels) averages excess channels cleanly without dropping
    overflow_model = _small_model(
        n_chans=12, n_regions=2, max_electrodes_per_region=3
    ).eval()
    assert overflow_model.key_valid_mask.all()
    torch.testing.assert_close(
        overflow_model.slot_map.sum(dim=1), torch.ones(6), atol=1e-6, rtol=1e-6
    )
    with torch.no_grad():
        out = overflow_model(torch.randn(2, 12, 64))
    assert out.shape == (2, 4) and torch.isfinite(out).all()

    # Single-channel fallback works cleanly
    single = _small_model(n_chans=1).eval()
    assert int(single.key_valid_mask.sum().item()) == 1
    with torch.no_grad():
        out1 = single(torch.randn(2, 1, 64))
    assert out1.shape == (2, 4) and torch.isfinite(out1).all()


def test_unintfm_spectral_band_power_matches_rfft_and_affects_output():
    torch.manual_seed(1)
    model = (
        _small_model(
            n_chans=4,
            n_times=200,
            sfreq=250.0,
            n_freq_bands=5,
            freq_min=0.5,
            freq_max=50.0,
        )
        .double()
        .eval()
    )

    x_flat = torch.randn(6, 200, dtype=torch.float64)
    got_bands = model.region_projector._compute_band_powers(x_flat)

    # Independent torch.fft.rfft reference
    psd = torch.abs(torch.fft.rfft(x_flat, dim=-1)) ** 2
    freqs = torch.fft.rfftfreq(200, d=1.0 / 250.0, dtype=torch.float64)
    edges = torch.linspace(0.5, 50.0, 6, dtype=torch.float64)
    ref_bands = torch.stack(
        [
            psd[:, (freqs >= edges[i]) & (freqs < edges[i + 1])].mean(dim=-1)
            for i in range(5)
        ],
        dim=-1,
    )
    torch.testing.assert_close(got_bands, ref_bands, atol=1e-12, rtol=1e-12)

    # Empty frequency band (above Nyquist) must yield exact zeros without NaN
    empty_band_model = (
        _small_model(
            n_chans=2,
            n_times=32,
            sfreq=100.0,
            n_freq_bands=4,
            freq_min=60.0,
            freq_max=80.0,
        )
        .double()
        .eval()
    )
    empty_powers = empty_band_model.region_projector._compute_band_powers(
        torch.randn(3, 32, dtype=torch.float64)
    )
    assert torch.equal(empty_powers, torch.zeros(3, 4, dtype=torch.float64))

    # Distinct sine frequencies must produce distinct spectral embeddings & logits
    t = torch.arange(200, dtype=torch.float64) / 250.0
    low_sig = torch.sin(2.0 * math.pi * 6.0 * t).view(1, 1, -1).expand(1, 4, -1)
    high_sig = torch.sin(2.0 * math.pi * 38.0 * t).view(1, 1, -1).expand(1, 4, -1)
    with torch.no_grad():
        _, f_low = model.region_projector(
            torch.matmul(model.slot_map.double(), low_sig)
        )
        _, f_high = model.region_projector(
            torch.matmul(model.slot_map.double(), high_sig)
        )
        y_low = model(low_sig)
        y_high = model(high_sig)
    assert (f_low - f_high).abs().max().item() > 1e-3
    assert (y_low - y_high).abs().max().item() > 1e-4


def test_unintfm_bidirectional_cross_fusion():
    torch.manual_seed(2)
    model = _small_model(embed_dim=32, n_heads=4).eval()
    fusion = model.fusion
    t1 = torch.randn(2, 10, 32)
    f1 = torch.randn(2, 10, 32)
    t2 = torch.randn(2, 10, 32)
    f2 = torch.randn(2, 10, 32)

    with torch.no_grad():
        out_base = fusion(t1, f1)
        out_diff_t = fusion(t2, f1)
        out_diff_f = fusion(t1, f2)

    assert out_base.shape == (2, 10, 32)
    assert (out_base - out_diff_t).abs().max().item() > 1e-2
    assert (out_base - out_diff_f).abs().max().item() > 1e-2


def test_unintfm_rotary_and_topological_embeddings_affect_output():
    torch.manual_seed(3)
    m_rope = _small_model(use_rotary_pos_emb=True).eval()
    m_norope = _small_model(use_rotary_pos_emb=False).eval()
    m_norope.load_state_dict(m_rope.state_dict(), strict=True)

    x = torch.randn(2, 6, 128)
    with torch.no_grad():
        y_rope = m_rope(x)
        y_norope = m_norope(x)
    assert (y_rope - y_norope).abs().max().item() > 1e-4

    # Permuting channels across distinct regions must change logits
    x_perm = x.flip(1)
    with torch.no_grad():
        y_perm = m_rope(x_perm)
    assert (y_rope - y_perm).abs().max().item() > 1e-4

    # Zeroing topological embeddings changes output (kills dropped-embedding mutants)
    m_no_pos = _small_model(use_rotary_pos_emb=True).eval()
    m_no_pos.load_state_dict(m_rope.state_dict(), strict=True)
    with torch.no_grad():
        m_no_pos.region_embedding.weight.zero_()
        m_no_pos.intra_region_pos_embedding.weight.zero_()
        m_no_pos.positional_embedding.weight.zero_()
        y_no_pos = m_no_pos(x)
    assert (y_rope - y_no_pos).abs().max().item() > 1e-4


def test_unintfm_sparse_moe_topk_routing_and_dense_fallback():
    torch.manual_seed(4)
    model = _small_model(use_moe=True, n_experts=4, top_k_experts=2).eval()
    moe = model.stages[0].ffn
    x_tok = torch.randn(1, 1, 32)

    with torch.no_grad():
        probs = torch.softmax(moe.gate(x_tok), dim=-1)
        topk_vals, topk_idx = torch.topk(probs, 2, dim=-1)
        selected = set(topk_idx.view(-1).tolist())
        unselected = next(i for i in range(4) if i not in selected)
        chosen = next(iter(selected))

        # Exact manual top-2 weighted sum check
        norm_w = topk_vals / topk_vals.sum(dim=-1, keepdim=True)
        manual = norm_w[0, 0, 0] * moe.experts[topk_idx[0, 0, 0]](x_tok) + norm_w[
            0, 0, 1
        ] * moe.experts[topk_idx[0, 0, 1]](x_tok)
        base_out = moe(x_tok)
        torch.testing.assert_close(base_out, manual, atol=1e-6, rtol=1e-6)

        # Mutating an unselected expert must NOT change this token's output
        moe.experts[unselected][0].weight.add_(5.0)
        torch.testing.assert_close(moe(x_tok), base_out, atol=0.0, rtol=0.0)

        # Mutating a selected expert MUST change this token's output
        moe.experts[chosen][0].weight.add_(5.0)
        assert (moe(x_tok) - base_out).abs().max().item() > 1e-2

    # Dense FFN mode (use_moe=False) runs forward and backward cleanly
    dense = _small_model(use_moe=False)
    x = torch.randn(2, 6, 128)
    loss = dense(x).square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in dense.parameters()
    )


def test_unintfm_variable_length_dtypes_and_batch1_train():
    torch.manual_seed(5)
    model = _small_model(embed_dim=128, n_heads=8).eval()
    for n_times in (32, 128, 255):
        with torch.no_grad():
            y = model(torch.randn(2, 6, n_times))
        assert y.shape == (2, 4) and torch.isfinite(y).all()

    # float64 and bfloat16 dtype propagation
    for dtype in (torch.float64, torch.bfloat16):
        m_dt = _small_model().to(dtype).eval()
        with torch.no_grad():
            y = m_dt(torch.randn(2, 6, 64, dtype=dtype))
        assert y.dtype == dtype and torch.isfinite(y).all()

    # batch_size=1 in train mode succeeds and restores BatchNorm1d.training
    m_train = _small_model()
    m_train.train()
    bns = [m for m in m_train.modules() if isinstance(m, nn.BatchNorm1d)]
    assert len(bns) == 2
    y1 = m_train(torch.randn(1, 6, 64))
    assert y1.shape == (1, 4) and torch.isfinite(y1).all()
    assert all(bn.training for bn in bns)


def test_unintfm_config_roundtrip_and_channel_strategy():
    torch.manual_seed(6)
    chs = _make_chs_info(["Fp1", "C3", "Cz", "P3", "O1"])
    model = _small_model(n_chans=None, chs_info=chs).eval()
    rebuilt = UniNTFM.from_config(model.get_config()).eval()
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(2, 5, 128)
    with torch.no_grad():
        torch.testing.assert_close(model(x), rebuilt(x), atol=0.0, rtol=0.0)

    # channel_strategy="idw" maps a smaller subset montage onto the target montage
    mapped = _small_model(n_chans=None, chs_info=chs, channel_strategy="idw").eval()
    with torch.no_grad():
        y = mapped(torch.randn(2, 3, 128), chs_info=chs[:3])
    assert y.shape == (2, 4) and torch.isfinite(y).all()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"activation": nn.ReLU()}, "activation must be an nn.Module subclass"),
        (
            {"fusion_activation": nn.GELU()},
            "fusion_activation must be an nn.Module subclass",
        ),
        ({"time_conv_kernel_sizes": (7,)}, "time_conv_kernel_sizes"),
        ({"time_conv_kernel_sizes": (6, 5)}, "time_conv_kernel_sizes"),
        ({"embed_dim": 6, "n_heads": 2, "use_rotary_pos_emb": False}, "divisible by 4"),
        ({"embed_dim": 28, "n_heads": 8, "use_rotary_pos_emb": False}, "embed_dim"),
        ({"embed_dim": 24, "n_heads": 8, "use_rotary_pos_emb": True}, "embed_dim"),
        ({"n_experts": 2, "top_k_experts": 3}, "top_k_experts"),
        ({"freq_min": 50.0, "freq_max": 50.0}, "freq_min"),
        ({"n_times": 4}, "n_times"),
    ],
)
def test_unintfm_construction_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _small_model(**kwargs)


def test_unintfm_forward_input_validation():
    model = _small_model(n_chans=4).eval()
    with pytest.raises(ValueError, match="3-D input"):
        model.forward(torch.randn(4, 64))
    with pytest.raises(ValueError, match="n_chans"):
        model(torch.randn(2, 5, 64))
