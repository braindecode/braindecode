# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and architectural unit tests for DBPNet."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from braindecode.models import DBPNet


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=6,
        n_outputs=2,
        n_times=32,
        sfreq=128.0,
        n_spatial_filters=8,
        n_heads=2,
        n_layers=1,
        temporal_conv_channels=12,
        temporal_kernel_size=5,
        temporal_hidden_dim=6,
        branch_out_dim=4,
        grid_size=16,
        filter_kernel_size=17,
        stem_channels=8,
        res_channels=(12, 16),
        res_strides=(1, 2),
        drop_prob=0.0,
        res_drop_prob=0.0,
        attn_drop_prob=0.0,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.08 * torch.sin(flat * 0.37 + (idx + 1) * 0.53)
            if param.ndim >= 2:
                vals = vals + 0.04 * torch.cos(flat * 0.19 - idx * 0.29)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, (nn.BatchNorm3d, nn.LayerNorm)):
                if m.weight is not None:
                    m.weight.fill_(1.0)
                if m.bias is not None:
                    m.bias.zero_()


def test_dbpnet_kul_default_parameter_count_and_shapes():
    model = DBPNet(n_chans=64, n_outputs=2, n_times=640, sfreq=128.0).eval()
    assert sum(p.numel() for p in model.parameters()) == 884_050
    x = torch.randn(2, 64, 640)
    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
    assert out.shape == (2, 2)
    assert feats["features"].shape == (2, 8)
    assert feats["temporal_features"].shape == (2, 4)
    assert feats["frequency_features"].shape == (2, 4)
    assert feats["cls_token"] is None
    with torch.no_grad():
        assert torch.equal(out, model.final_layer(feats["features"]))


def test_dbpnet_construction_validation():
    with pytest.raises(ValueError, match="divisible"):
        DBPNet(**_small_kwargs(n_spatial_filters=7, n_heads=2))
    with pytest.raises(ValueError, match="same length"):
        DBPNet(**_small_kwargs(res_channels=(12, 16, 24), res_strides=(1, 2)))
    with pytest.raises(ValueError, match="freq_bands"):
        DBPNet(**_small_kwargs(freq_bands=()))
    with pytest.raises(ValueError, match="f_low < f_high"):
        DBPNet(**_small_kwargs(freq_bands=((8.0, 4.0),)))
    with pytest.raises(ValueError, match="collapses below"):
        DBPNet(
            **_small_kwargs(
                grid_size=4, res_channels=(8, 12, 16), res_strides=(2, 2, 2)
            )
        )
    with pytest.raises(ValueError, match="temporal_kernel_size"):
        DBPNet(**_small_kwargs(n_times=4, temporal_kernel_size=7))
    with pytest.raises(ValueError, match="activation"):
        DBPNet(**_small_kwargs(activation=nn.ReLU()))  # type: ignore[arg-type]


def test_dbpnet_forward_branches_3d_and_4d_and_validation():
    model = DBPNet(**_small_kwargs()).double().eval()
    _det_fill_(model)
    seq_3d = torch.linspace(-1.0, 1.0, 2 * 8 * 20, dtype=torch.float64).reshape(
        2, 8, 20
    )
    fre_5d = torch.sin(
        torch.arange(2 * 1 * 5 * 16 * 16, dtype=torch.float64) * 0.13
    ).reshape(2, 1, 5, 16, 16)
    with torch.no_grad():
        out_3d = model.forward_branches(seq_3d, fre_5d)
        out_4d = model.forward_branches(seq_3d.unsqueeze(1), fre_5d)
    assert torch.equal(out_3d, out_4d)

    with pytest.raises(ValueError, match="seq_x shape"):
        model.forward_branches(torch.zeros(2, 7, 20, dtype=torch.float64), fre_5d)
    with pytest.raises(ValueError, match="at least 5 time steps"):
        model.forward_branches(torch.zeros(2, 8, 4, dtype=torch.float64), fre_5d)
    with pytest.raises(ValueError, match="fre_x shape"):
        model.forward_branches(
            seq_3d, torch.zeros(2, 1, 4, 16, 16, dtype=torch.float64)
        )


def test_dbpnet_temporal_attention_length_scaling_and_positional_encoding():
    model = (
        DBPNet(**_small_kwargs(n_spatial_filters=4, n_heads=1, n_layers=1))
        .double()
        .eval()
    )
    _det_fill_(model)
    # Palindromic temporal kernel (time-reversal invariant) with distinct channel
    # weights so LayerNorm's zero channel-mean does not cancel to zero:
    with torch.no_grad():
        ch_w = torch.tensor([-1.0, 0.6, -0.3, 0.9], dtype=torch.float64).view(1, 4, 1)
        t_w = torch.tensor([0.4, 0.2, 0.1, 0.2, 0.4], dtype=torch.float64).view(1, 1, 5)
        model.temporal_branch.temporal_conv.weight.copy_(
            (ch_w * t_w).expand_as(model.temporal_branch.temporal_conv.weight)
        )
        model.temporal_branch.temporal_conv.bias.zero_()
        model.temporal_branch.blocks[0].attn.in_proj.weight.mul_(8.0)
        model.temporal_branch.blocks[0].attn.out_proj.weight.mul_(8.0)
        model.temporal_branch.blocks[0].mlp.fc1.weight.mul_(8.0)
        model.temporal_branch.blocks[0].mlp.fc2.weight.mul_(8.0)
        model.temporal_branch.linear1.weight.mul_(6.0)
        model.temporal_branch.linear2.weight.mul_(6.0)
        model.temporal_branch.linear2.bias.fill_(0.5)
        model.final_layer.weight.mul_(6.0)

    t = torch.arange(24, dtype=torch.float64)
    seq_a = torch.stack(
        [torch.sin(0.3 * t + c * 0.7) + 0.8 * (t / 24.0) for c in range(4)], dim=0
    ).unsqueeze(0)
    seq_rev = seq_a.flip(-1)
    # With time-symmetric conv + global mean pool + permutation-equivariant
    # self-attention, without sinusoidal PE |y_fwd - y_rev| < 1e-14 in float64!
    fre = torch.zeros(1, 1, 5, 16, 16, dtype=torch.float64)
    with torch.no_grad():
        y_fwd = model.forward_branches(seq_a, fre)
        y_rev = model.forward_branches(seq_rev, fre)
    assert not torch.allclose(y_fwd, y_rev, atol=1e-6, rtol=0.0)

    # Exact formula check on _LengthScaledSelfMixer: (head_dim * seq_len) ** -0.5
    mixer = model.temporal_branch.blocks[0].attn
    tok = torch.sin(torch.arange(2 * 11 * 4, dtype=torch.float64) * 0.41).reshape(
        2, 11, 4
    )
    with torch.no_grad():
        q, k, v = mixer.in_proj(tok).chunk(3, dim=-1)
        scores = ((q * (4**-0.5)) @ k.transpose(-2, -1)) * (11**-0.5)
        expected = mixer.out_proj(torch.softmax(scores, dim=-1) @ v)
        actual = mixer(tok)
    assert torch.allclose(actual, expected, atol=1e-14, rtol=0.0)


def test_dbpnet_sigmoid_gate_and_dropouts_affect_outputs():
    # Verify sigmoid bounding vs unbounded linear on large negative pre-activations
    model = DBPNet(**_small_kwargs()).double().eval()
    _det_fill_(model)
    with torch.no_grad():
        model.temporal_branch.linear1.weight.zero_()
        model.temporal_branch.linear1.bias.fill_(-100.0)
        model.temporal_branch.linear2.weight.fill_(1.0)
        model.temporal_branch.linear2.bias.fill_(0.25)
    seq = torch.ones(1, 8, 20, dtype=torch.float64)
    with torch.no_grad():
        tem_out = model.temporal_branch(seq)
    # sigmoid(-100) ~ 0 -> linear2(0) = 0.25 -> ReLU(0.25) = 0.25
    assert torch.allclose(tem_out, torch.full_like(tem_out, 0.25), atol=1e-12)

    # Verify head drop_prob and res_drop_prob stochasticity in train mode (batch >= 2)
    m_drop = DBPNet(**_small_kwargs(drop_prob=0.5, res_drop_prob=0.5)).train()
    _det_fill_(m_drop)
    with torch.no_grad():
        m_drop.temporal_branch.linear2.bias.fill_(0.5)
        m_drop.frequency_branch.head[1].bias.fill_(0.5)
    x = torch.randn(4, 6, 32)
    torch.manual_seed(1)
    f1 = m_drop(x, return_features=True)
    torch.manual_seed(2)
    f2 = m_drop(x, return_features=True)
    assert not torch.allclose(f1["temporal_features"], f2["temporal_features"])
    assert not torch.allclose(f1["frequency_features"], f2["frequency_features"])


def test_dbpnet_spectral_bands_and_azimuthal_chs_info_sensitivity():
    # Distinct 3-D sensor layouts produce different azimuthal IDW topomaps & outputs
    chs_front_back = [
        {"ch_name": "Fp1", "loc": [-0.03, 0.09, 0.02] + [0.0] * 9},
        {"ch_name": "Fp2", "loc": [0.03, 0.09, 0.02] + [0.0] * 9},
        {"ch_name": "C3", "loc": [-0.07, 0.00, 0.06] + [0.0] * 9},
        {"ch_name": "C4", "loc": [0.07, 0.00, 0.06] + [0.0] * 9},
        {"ch_name": "O1", "loc": [-0.03, -0.09, 0.02] + [0.0] * 9},
        {"ch_name": "O2", "loc": [0.03, -0.09, 0.02] + [0.0] * 9},
    ]
    chs_swapped = list(reversed(chs_front_back))

    m_a = DBPNet(**_small_kwargs(chs_info=chs_front_back)).double().eval()
    m_b = DBPNet(**_small_kwargs(chs_info=chs_swapped)).double().eval()
    _det_fill_(m_a)
    m_b.load_state_dict(m_a.state_dict())
    assert not torch.allclose(m_a.topomap_proj, m_b.topomap_proj)

    # Spatially & spectrally structured signal: alpha (10 Hz) frontal vs gamma (40 Hz) occipital
    t = torch.arange(64, dtype=torch.float64) / 128.0
    alpha = torch.sin(2.0 * math.pi * 10.0 * t)
    gamma = torch.sin(2.0 * math.pi * 40.0 * t)
    x_alpha_front = torch.stack(
        [2.0 * alpha, 1.5 * alpha, 0.4 * gamma, 0.3 * gamma, 0.1 * gamma, 0.2 * gamma],
        dim=0,
    ).unsqueeze(0)
    x_gamma_front = torch.stack(
        [2.0 * gamma, 1.5 * gamma, 0.4 * alpha, 0.3 * alpha, 0.1 * alpha, 0.2 * alpha],
        dim=0,
    ).unsqueeze(0)

    with torch.no_grad():
        topo_a = m_a._compute_frequency_topomaps(x_alpha_front)
        topo_b = m_b._compute_frequency_topomaps(x_alpha_front)
        topo_g = m_a._compute_frequency_topomaps(x_gamma_front)
        with_bias = m_a.frequency_branch
        with_bias.head[1].bias.fill_(0.5)
        m_b.frequency_branch.head[1].bias.fill_(0.5)
        fa = m_a(x_alpha_front, return_features=True)["frequency_features"]
        fb = m_b(x_alpha_front, return_features=True)["frequency_features"]
        fg = m_a(x_gamma_front, return_features=True)["frequency_features"]
    assert not torch.allclose(topo_a, topo_b, atol=1e-5)
    assert not torch.allclose(topo_a, topo_g, atol=1e-5)
    assert not torch.allclose(fa, fb, atol=1e-6)
    assert not torch.allclose(fa, fg, atol=1e-6)


def test_dbpnet_dual_branch_fusion_and_residual_shortcut():
    model = DBPNet(**_small_kwargs()).double().eval()
    _det_fill_(model)
    with torch.no_grad():
        model.temporal_branch.linear2.bias.fill_(0.5)
        model.frequency_branch.head[1].bias.fill_(0.5)
        model.final_layer.weight.fill_(0.4)

    seq1 = torch.sin(torch.arange(160, dtype=torch.float64) * 0.23).reshape(1, 8, 20)
    seq2 = torch.cos(torch.arange(160, dtype=torch.float64) * 0.31).reshape(1, 8, 20)
    fre1 = torch.sin(torch.arange(1280, dtype=torch.float64) * 0.17).reshape(
        1, 1, 5, 16, 16
    )
    fre2 = torch.cos(torch.arange(1280, dtype=torch.float64) * 0.29).reshape(
        1, 1, 5, 16, 16
    )
    with torch.no_grad():
        y11 = model.forward_branches(seq1, fre1)
        y21 = model.forward_branches(seq2, fre1)
        y12 = model.forward_branches(seq1, fre2)
    assert not torch.allclose(y11, y21, atol=1e-7)
    assert not torch.allclose(y11, y12, atol=1e-7)

    # Verify residual shortcut in _BottleneckStage3d propagates when conv3 is zeroed
    stage0 = model.frequency_branch.stages[0]
    with torch.no_grad():
        stage0.conv3.conv.weight.zero_()
        stage0.conv3.bn.bias.zero_()
        stage0.downsample.bn.bias.fill_(0.5)
    vol = torch.ones(1, 8, 5, 4, 4, dtype=torch.float64)
    with torch.no_grad():
        stage_out = stage0(vol)
    assert stage_out.abs().sum().item() > 0.0
