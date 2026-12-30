# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for TSMMF."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import TSMMF


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=10,
        n_outputs=3,
        n_times=80,
        sfreq=250.0,
        n_fnirs_chans=4,
        fnirs_stride=10,
        embed_dim=16,
        n_heads=4,
        self_depth=1,
        context_depth=1,
        cross_depth=1,
        eeg_kernel_size=5,
        fnirs_kernel_size=3,
        eeg_spatial_pools=(2, 2, 2),
        eeg_temporal_pools=(2, 2, 2),
        fnirs_pools=(2, 1, 2),
        conv_drop_prob=0.0,
        self_drop_prob=0.0,
        cross_drop_prob=0.0,
        drop_prob=0.0,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            if param.ndim == 1 and param.numel() == 3:
                # Keep branch_logits distinct (1.0, 1.0, 0.5)
                continue
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.11 * torch.sin(flat * 0.37 + (idx + 1) * 0.43)
            if param.ndim >= 2:
                vals = vals + 0.06 * torch.cos(flat * 0.19 - idx * 0.29)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                m.weight.fill_(1.0)
                m.bias.zero_()


def test_tsmmf_paper_100ch_parameter_count_and_return_features():
    paper_model = TSMMF(
        n_chans=100,
        n_outputs=3,
        n_times=1000,
        sfreq=250.0,
        n_fnirs_chans=40,
        fnirs_stride=25,
    ).eval()
    assert sum(p.numel() for p in paper_model.parameters()) == 657_798
    assert paper_model.n_eeg_chans == 60
    assert paper_model.n_fnirs_chans == 40
    assert paper_model.n_eeg_temporal_tokens == 50
    assert paper_model.n_fnirs_temporal_tokens == 10

    model = TSMMF(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 10 * 80, dtype=torch.float64) * 0.17).reshape(
        2, 10, 80
    )
    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
        expected = model.final_layer(feats["features"])
    assert out.shape == (2, 3)
    assert feats["features"].shape == (2, 48)
    assert feats["eeg_features"].shape == (2, 16)
    assert feats["fnirs_features"].shape == (2, 16)
    assert feats["cross_features"].shape == (2, 16)
    assert feats["cls_token"] is None
    w = torch.softmax(model.branch_logits, dim=0)
    expected_fused = torch.cat(
        (
            w[0] * feats["eeg_features"],
            w[1] * feats["fnirs_features"],
            w[2] * feats["cross_features"],
        ),
        dim=-1,
    )
    assert torch.allclose(feats["features"], expected_fused, atol=1e-15, rtol=0.0)
    assert torch.equal(out, expected)


def test_tsmmf_construction_validation():
    with pytest.raises(ValueError, match="at least 2 channels"):
        TSMMF(**_small_kwargs(n_chans=1, n_fnirs_chans=None))
    with pytest.raises(ValueError):
        TSMMF(**_small_kwargs(n_chans=6, n_fnirs_chans=6))
    with pytest.raises(ValueError, match="divisible"):
        TSMMF(**_small_kwargs(embed_dim=18, n_heads=4))
    with pytest.raises(ValueError, match="length 3"):
        TSMMF(**_small_kwargs(eeg_spatial_pools=(2, 2)))
    with pytest.raises(ValueError, match="3 entries"):
        TSMMF(**_small_kwargs(branch_init_weights=(1.0, 1.0)))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fnirs_stride"):
        TSMMF(
            **_small_kwargs(
                n_times=8,
                fnirs_stride=10,
                eeg_spatial_pools=(2, 2, 2),
                eeg_temporal_pools=(2, 2, 2),
            )
        )
    with pytest.raises(ValueError, match="collapses below 1 token"):
        TSMMF(**_small_kwargs(n_times=20, fnirs_stride=10, fnirs_pools=(2, 1, 2)))
    with pytest.raises(ValueError, match="activation"):
        TSMMF(**_small_kwargs(activation=nn.GELU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="conv_activation"):
        TSMMF(**_small_kwargs(conv_activation=nn.ReLU()))  # type: ignore[arg-type]


def test_tsmmf_chs_info_fnirs_routing_and_forward_modalities_equivalence():
    # Interleaved EEG and HbO/HbR fNIRS channels routed via chs_info
    chs_info = [
        {"ch_name": "Fz", "kind": "eeg"},
        {"ch_name": "S1_D1 hbo", "kind": "fnirs_cw_amplitude"},
        {"ch_name": "Cz", "kind": "eeg"},
        {"ch_name": "S1_D1 hbr", "kind": "fnirs_cw_amplitude"},
        {"ch_name": "Pz", "kind": "eeg"},
        {"ch_name": "Oz", "kind": "eeg"},
    ]
    model = (
        TSMMF(**_small_kwargs(n_chans=6, n_fnirs_chans=None, chs_info=chs_info))
        .double()
        .eval()
    )
    _det_fill_(model)
    assert model.eeg_indices.tolist() == [0, 2, 4, 5]
    assert model.fnirs_indices.tolist() == [1, 3]

    x = torch.sin(torch.arange(2 * 6 * 80, dtype=torch.float64) * 0.23).reshape(
        2, 6, 80
    )
    eeg, fnirs = model._split_and_downsample(x)
    assert torch.equal(eeg, x[:, [0, 2, 4, 5], :])
    assert torch.allclose(
        fnirs, torch.nn.functional.avg_pool1d(x[:, [1, 3], :], 10, 10), atol=1e-15
    )
    with torch.no_grad():
        y_single = model(x)
        y_dual = model.forward_modalities(eeg, fnirs)
    assert torch.equal(y_single, y_dual)

    with pytest.raises(ValueError, match="Expected eeg shape"):
        model.forward_modalities(torch.zeros(2, 3, 80, dtype=torch.float64), fnirs)
    with pytest.raises(ValueError, match="Expected fnirs shape"):
        model.forward_modalities(eeg, torch.zeros(2, 2, 9, dtype=torch.float64))


def test_tsmmf_embed_scaled_attention_modality_types_and_40ch_fnirs_order():
    model = TSMMF(**_small_kwargs()).double().eval()
    _det_fill_(model)

    # Exact formula check on _EmbedScaledProjector: scale == embed_dim ** -0.5
    proj = model.eeg_spatial_encoder.blocks[0].attn
    q_in = torch.sin(torch.arange(2 * 5 * 16, dtype=torch.float64) * 0.31).reshape(
        2, 5, 16
    )
    kv_in = torch.cos(torch.arange(2 * 7 * 16, dtype=torch.float64) * 0.29).reshape(
        2, 7, 16
    )
    with torch.no_grad():
        q = proj.queries(q_in).reshape(2, 5, 4, 4).transpose(1, 2)
        k = proj.keys(kv_in).reshape(2, 7, 4, 4).transpose(1, 2)
        v = proj.values(kv_in).reshape(2, 7, 4, 4).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * (16**-0.5)
        expected = proj.out_proj(
            (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(2, 5, 16)
        )
        actual = proj(q_in, kv_in)
    assert torch.allclose(actual, expected, atol=1e-14, rtol=0.0)

    # Paper 40-optode permutation differs from identity in forward output
    m_ord = (
        TSMMF(**_small_kwargs(n_chans=46, n_fnirs_chans=40, reorder_paper_fnirs=True))
        .double()
        .eval()
    )
    m_id = (
        TSMMF(**_small_kwargs(n_chans=46, n_fnirs_chans=40, reorder_paper_fnirs=False))
        .double()
        .eval()
    )
    _det_fill_(m_ord)
    m_id.load_state_dict(m_ord.state_dict())
    eeg46 = torch.sin(torch.arange(1 * 6 * 80, dtype=torch.float64) * 0.21).reshape(
        1, 6, 80
    )
    fnirs40 = torch.cos(torch.arange(1 * 40 * 8, dtype=torch.float64) * 0.33).reshape(
        1, 40, 8
    )
    with torch.no_grad():
        assert not torch.allclose(
            m_ord.forward_modalities(eeg46, fnirs40),
            m_id.forward_modalities(eeg46, fnirs40),
            atol=1e-6,
        )

    # Verify pos_emb, modality type_embedding[1], and non-uniform _StreamScoreGate
    eeg6 = torch.sin(torch.arange(2 * 6 * 80, dtype=torch.float64) * 0.17).reshape(
        2, 6, 80
    )
    fnirs4 = torch.cos(torch.arange(2 * 4 * 8, dtype=torch.float64) * 0.27).reshape(
        2, 4, 8
    )
    ramp = torch.linspace(-1.5, 1.5, 16, dtype=torch.float64)
    with torch.no_grad():
        y0 = model.forward_modalities(eeg6, fnirs4)
        model.eeg_spatial_encoder.pos_emb.add_(ramp)
        y_pos = model.forward_modalities(eeg6, fnirs4)
        model.spatial_context.type_embedding.weight[1].add_(ramp)
        y_type = model.forward_modalities(eeg6, fnirs4)

        gate = model.eeg_gate
        gate.score_weight.copy_(
            torch.linspace(-1.5, 2.0, 16, dtype=torch.float64).unsqueeze(1)
        )
        streams = torch.stack((q_in[:, 0], kv_in[:, 0]), dim=1)
        alpha = torch.softmax(streams @ gate.score_weight, dim=1)
        expected_gate = (alpha * streams).sum(dim=1)
        actual_gate = gate(streams)
    assert not torch.allclose(y0, y_pos, atol=1e-6)
    assert not torch.allclose(y_pos, y_type, atol=1e-6)
    assert torch.allclose(actual_gate, expected_gate, atol=1e-14, rtol=0.0)
    assert not torch.allclose(actual_gate, streams.mean(dim=1), atol=1e-4)


def test_tsmmf_bidirectional_cross_fusion_gates_and_branch_weights():
    model = TSMMF(**_small_kwargs()).double().eval()
    _det_fill_(model)
    with torch.no_grad():
        model.final_layer.weight.mul_(5.0)

    eeg1 = torch.sin(torch.arange(2 * 6 * 80, dtype=torch.float64) * 0.13).reshape(
        2, 6, 80
    )
    eeg2 = torch.cos(torch.arange(2 * 6 * 80, dtype=torch.float64) * 0.19).reshape(
        2, 6, 80
    )
    fnirs1 = torch.sin(torch.arange(2 * 4 * 8, dtype=torch.float64) * 0.37).reshape(
        2, 4, 8
    )
    fnirs2 = torch.cos(torch.arange(2 * 4 * 8, dtype=torch.float64) * 0.41).reshape(
        2, 4, 8
    )

    with torch.no_grad():
        f11 = model.forward_modalities(eeg1, fnirs1, return_features=True)
        f21 = model.forward_modalities(eeg2, fnirs1, return_features=True)
        f12 = model.forward_modalities(eeg1, fnirs2, return_features=True)

    # Changing EEG alters cross_features AND eeg_features (while fnirs_features stays fixed!)
    assert torch.allclose(f11["fnirs_features"], f21["fnirs_features"], atol=1e-14)
    assert not torch.allclose(f11["eeg_features"], f21["eeg_features"], atol=1e-6)
    assert not torch.allclose(f11["cross_features"], f21["cross_features"], atol=1e-6)

    # Changing fNIRS alters cross_features AND fnirs_features (while eeg_features stays fixed!)
    assert torch.allclose(f11["eeg_features"], f12["eeg_features"], atol=1e-14)
    assert not torch.allclose(f11["fnirs_features"], f12["fnirs_features"], atol=1e-6)
    assert not torch.allclose(f11["cross_features"], f12["cross_features"], atol=1e-6)

    # Changing branch_logits reweights the three branches in features & logits
    with torch.no_grad():
        y_before = model.forward_modalities(eeg1, fnirs1)
        model.branch_logits.copy_(torch.tensor([-3.0, 4.0, 0.2], dtype=torch.float64))
        y_after = model.forward_modalities(eeg1, fnirs1)
    assert not torch.allclose(y_before, y_after, atol=1e-5)

    # Isolated head_drop stochasticity in train mode
    m_drop = TSMMF(**_small_kwargs(drop_prob=0.5, conv_drop_prob=0.0)).train()
    _det_fill_(m_drop)
    x_tr = torch.randn(3, 10, 80)
    torch.manual_seed(1)
    o1 = m_drop(x_tr)
    torch.manual_seed(2)
    o2 = m_drop(x_tr)
    assert not torch.allclose(o1, o2)
