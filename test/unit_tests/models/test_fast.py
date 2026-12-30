# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for FAST."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import FAST


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=8,
        n_outputs=5,
        n_times=80,
        sfreq=200.0,
        cnn_dim=8,
        embed_dim=24,
        n_heads=4,
        n_layers=2,
        mlp_ratio=2.0,
        window_size=20,
        window_stride=10,
        temporal_kernel_size=5,
        n_zones=4,
        attn_drop_prob=0.0,
        drop_prob=0.0,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.11 * torch.sin(flat * 0.33 + (idx + 1) * 0.49)
            if param.ndim >= 2:
                vals = vals + 0.06 * torch.cos(flat * 0.21 - idx * 0.27)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight.fill_(1.0)
                m.bias.zero_()


def test_fast_bci2020_63ch_parameter_count_and_return_features():
    electrodes_63 = [
        "Fp1",
        "Fp2",
        "F3",
        "F4",
        "C3",
        "C4",
        "P3",
        "P4",
        "O1",
        "O2",
        "F7",
        "F8",
        "T7",
        "T8",
        "P7",
        "P8",
        "Fz",
        "Cz",
        "Pz",
        "Oz",
        "FC1",
        "FC2",
        "CP1",
        "CP2",
        "FC5",
        "FC6",
        "CP5",
        "CP6",
        "TP9",
        "TP10",
        "POz",
        "F1",
        "F2",
        "C1",
        "C2",
        "P1",
        "P2",
        "AF3",
        "AF4",
        "FC3",
        "FC4",
        "CP3",
        "CP4",
        "PO3",
        "PO4",
        "F5",
        "F6",
        "C5",
        "C6",
        "P5",
        "P6",
        "AF7",
        "AF8",
        "FT7",
        "FT8",
        "TP7",
        "TP8",
        "PO7",
        "PO8",
        "FT9",
        "FT10",
        "Fpz",
        "CPz",
    ]
    chs_63 = [{"ch_name": n, "kind": "eeg"} for n in electrodes_63]
    bci_model = FAST(
        n_chans=63, chs_info=chs_63, n_outputs=5, n_times=1000, sfreq=200.0
    ).eval()
    assert sum(p.numel() for p in bci_model.parameters()) == 473_317
    assert bci_model.n_active_zones == 8
    assert bci_model.n_windows == 9

    model = FAST(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 8 * 80, dtype=torch.float64) * 0.19).reshape(
        2, 8, 80
    )
    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
        expected = model.final_layer(feats["features"])
    assert out.shape == (2, 5)
    assert feats["features"].shape == (2, 24)
    assert torch.equal(feats["features"], feats["cls_token"])
    assert torch.equal(out, expected)


def test_fast_construction_validation():
    with pytest.raises(ValueError, match="odd"):
        FAST(**_small_kwargs(temporal_kernel_size=4))
    with pytest.raises(ValueError, match="divisible"):
        FAST(**_small_kwargs(embed_dim=25, n_heads=4))
    with pytest.raises(ValueError, match="window_size"):
        FAST(**_small_kwargs(n_times=16, window_size=20))
    with pytest.raises(ValueError, match="temporal_kernel_size"):
        FAST(**_small_kwargs(window_size=3, temporal_kernel_size=5))
    with pytest.raises(ValueError, match="activation"):
        FAST(**_small_kwargs(activation=nn.GELU()))  # type: ignore[arg-type]


def test_fast_anatomical_zone_partitioning_and_multi_zone_contribution():
    chs_named = [
        {"ch_name": "Fp1", "kind": "eeg"},
        {"ch_name": "AF3", "kind": "eeg"},
        {"ch_name": "F3", "kind": "eeg"},
        {"ch_name": "FC1", "kind": "eeg"},
        {"ch_name": "C3", "kind": "eeg"},
        {"ch_name": "CP1", "kind": "eeg"},
        {"ch_name": "T7", "kind": "eeg"},
        {"ch_name": "POz", "kind": "eeg"},
    ]
    model = FAST(**_small_kwargs(n_chans=8, chs_info=chs_named)).double().eval()
    _det_fill_(model)
    # 7 active zones: Pre-frontal(0,1), Frontal(2), Pre-central(3), Central(4),
    # Post-central(5), Temporal(6), Occipital(7 via POz)
    assert model.n_active_zones == 7
    assert model.zone_encoders[0].ch_idx.tolist() == [0, 1]
    assert model.zone_encoders[-1].ch_idx.tolist() == [7]

    x = torch.sin(torch.arange(2 * 8 * 80, dtype=torch.float64) * 0.23).reshape(
        2, 8, 80
    )
    with torch.no_grad():
        y_all = model(x)
        # Perturbing only occipital channel 7 changes output through zone_encoders[-1]
        x_occ = x.clone()
        x_occ[:, 7, :] += 2.5
        y_occ = model(x_occ)
    assert not torch.allclose(y_all, y_occ, atol=1e-6)


def test_fast_sliding_windows_cls_pos_embeddings_and_dropout():
    model = FAST(**_small_kwargs()).double().eval()
    _det_fill_(model)
    with torch.no_grad():
        model.final_layer.weight.mul_(5.0)
    assert model.n_windows == 7  # (80 - 20) // 10 + 1

    x = torch.sin(torch.arange(2 * 8 * 80, dtype=torch.float64) * 0.17).reshape(
        2, 8, 80
    )
    # Perturbing only the trailing samples [70:80] (seen only by the final window!)
    # must alter output, killing a first-window-only mutant
    x_tail = x.clone()
    x_tail[:, :, 72:] += 3.0

    with torch.no_grad():
        y0 = model(x)
        y_tail = model(x_tail)
        model.pos_embed.add_(0.9)
        y_pos = model(x)
        model.cls_token.add_(0.9)
        y_cls = model(x)
    assert not torch.allclose(y0, y_tail, atol=1e-6)
    assert not torch.allclose(y0, y_pos, atol=1e-6)
    assert not torch.allclose(y_pos, y_cls, atol=1e-6)

    # Exact _ZoneConvStem formula check (cnn1 -> cnn2 -> cnn3 -> cnn4 -> act -> mean)
    stem0 = model.zone_encoders[0]
    win_in = torch.sin(torch.arange(3 * 8 * 20, dtype=torch.float64) * 0.29).reshape(
        3, 8, 20
    )
    with torch.no_grad():
        zx = win_in.index_select(1, stem0.ch_idx).unsqueeze(1)
        expected_stem = (
            stem0.act(stem0.cnn4(stem0.cnn3(stem0.cnn2(stem0.cnn1(zx)))))
            .squeeze(2)
            .mean(dim=-1)
        )
        actual_stem = stem0(win_in)
    assert torch.allclose(actual_stem, expected_stem, atol=1e-14, rtol=0.0)

    # Isolated train-mode dropout check on head_drop (with attn_drop_prob=0.0)
    m_drop = FAST(**_small_kwargs(drop_prob=0.5, attn_drop_prob=0.0)).train()
    _det_fill_(m_drop)
    x_tr = torch.randn(3, 8, 80)
    torch.manual_seed(10)
    o1 = m_drop(x_tr)
    torch.manual_seed(20)
    o2 = m_drop(x_tr)
    assert not torch.allclose(o1, o2)
