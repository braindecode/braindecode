# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and mathematical unit tests for DeepSyncNet."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import DeepSyncNet


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=6,
        n_outputs=2,
        n_times=24,
        sfreq=120.0,
        n_fnirs_chans=3,
        fnirs_stride=4,
        grid_size=4,
        embed_dim=8,
        rfb_dilations=(3, 5),
        cbr_kernel_size=3,
        gated_fusion_kernel_size=3,
        fam_reduction=2,
        sta_kernel_sizes=(1, 3, 5),
        head_conv_kernel_size=3,
        head_spatial_stride=2,
        eeg_pool_depth=5,
        fused_pool_depth=7,
        eeg_head_dims=(12, 6, 4),
        fused_head_dims=(12, 6, 3),
        alpha_init=0.35,
        drop_prob=0.0,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, (name, param) in enumerate(module.named_parameters()):
            if name == "alpha":
                continue
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.09 * torch.sin(flat * 0.37 + (idx + 1) * 0.41)
            if param.ndim >= 2:
                vals = vals + 0.05 * torch.cos(flat * 0.23 - idx * 0.19)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm3d)):
                m.weight.fill_(1.0)
                m.bias.zero_()
                m.running_mean.zero_()
                m.running_var.fill_(1.0)


def test_deepsyncnet_paper_geometry_on_meta_and_return_features():
    with torch.device("meta"):
        paper_model = DeepSyncNet(n_chans=66, n_outputs=2, n_times=360, sfreq=120.0)
    assert paper_model.n_eeg_chans == 30
    assert paper_model.n_fnirs_chans == 36
    assert paper_model.n_fnirs_times == 30
    assert paper_model.n_eeg_times == 360
    assert sum(p.numel() for p in paper_model.parameters()) == 148_182_528

    model = DeepSyncNet(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 6 * 24, dtype=torch.float64) * 0.19).reshape(
        2, 6, 24
    )
    with torch.no_grad():
        logits = model(x)
        feats = model(x, return_features=True)
        expected = model.final_layer(feats["features"])
    assert logits.shape == (2, 2)
    assert feats["features"].shape == (2, 7)
    assert feats["embedding"].shape == (2, 7)
    assert feats["eeg_features"].shape == (2, 4)
    assert feats["fused_features"].shape == (2, 3)
    assert feats["cls_token"] is None
    expected_fused = torch.cat(
        (
            model.alpha * feats["fused_features"],
            (1.0 - model.alpha) * feats["eeg_features"],
        ),
        dim=-1,
    )
    assert torch.allclose(feats["features"], expected_fused, atol=1e-15, rtol=0.0)
    assert torch.equal(feats["features"], feats["embedding"])
    assert torch.equal(logits, expected)
    # Changing alpha directly shifts logits in exact proportion to the branch difference
    with torch.no_grad():
        model.alpha.fill_(0.8)
        shifted = model(x)
        expected_shifted = model.final_layer(
            torch.cat(
                (
                    0.8 * feats["fused_features"],
                    0.2 * feats["eeg_features"],
                ),
                dim=-1,
            )
        )
    assert torch.allclose(shifted, expected_shifted, atol=1e-14, rtol=0.0)
    assert not torch.allclose(shifted, logits, atol=1e-6)


def test_deepsyncnet_construction_and_input_validation():
    with pytest.raises(ValueError, match="activation"):
        DeepSyncNet(**_small_kwargs(activation=nn.ReLU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="embed_dim"):
        DeepSyncNet(**_small_kwargs(embed_dim=7))
    with pytest.raises(ValueError, match="n_fnirs_chans"):
        DeepSyncNet(**_small_kwargs(n_chans=4, n_fnirs_chans=4))
    with pytest.raises(ValueError, match="rfb_dilations"):
        DeepSyncNet(**_small_kwargs(rfb_dilations=()))
    with pytest.raises(ValueError, match="sta_kernel_sizes"):
        DeepSyncNet(**_small_kwargs(sta_kernel_sizes=()))
    with pytest.raises(ValueError, match="eeg_head_dims"):
        DeepSyncNet(**_small_kwargs(eeg_head_dims=(12, 6)))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fused_head_dims"):
        DeepSyncNet(**_small_kwargs(fused_head_dims=(12, 6)))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="grid_size"):
        DeepSyncNet(**_small_kwargs(grid_size=3, head_conv_kernel_size=5))
    with pytest.raises(ValueError, match="fnirs_stride"):
        DeepSyncNet(**_small_kwargs(n_times=3, fnirs_stride=4))
    with pytest.raises(ValueError, match="head_conv_kernel_size"):
        DeepSyncNet(
            **_small_kwargs(
                n_times=4, fnirs_stride=4, grid_size=5, head_conv_kernel_size=5
            )
        )

    model = DeepSyncNet(**_small_kwargs()).eval()
    with pytest.raises(ValueError, match="3-D input"):
        model(torch.zeros(2, 6))
    with pytest.raises(ValueError, match="batch size"):
        model.forward_modalities(torch.zeros(2, 3, 24), torch.zeros(3, 3, 6))
    with pytest.raises(ValueError, match="channels"):
        model.forward_modalities(torch.zeros(2, 2, 24), torch.zeros(2, 3, 6))
    with pytest.raises(ValueError, match="channels"):
        model.forward_modalities(torch.zeros(2, 3, 24), torch.zeros(2, 2, 6))
    with pytest.raises(ValueError, match="fnirs_stride"):
        model.forward_modalities(torch.zeros(2, 3, 20), torch.zeros(2, 3, 6))
    with pytest.raises(ValueError, match="ndim"):
        model.forward_modalities(torch.zeros(2, 3, 24), torch.zeros(2, 1, 6, 4, 4))
    with pytest.raises(ValueError, match="1 channel"):
        model.forward_modalities(
            torch.zeros(2, 2, 24, 4, 4), torch.zeros(2, 1, 6, 4, 4)
        )
    with pytest.raises(ValueError, match="spatial"):
        model.forward_modalities(
            torch.zeros(2, 1, 24, 4, 4), torch.zeros(2, 1, 6, 5, 5)
        )
    with pytest.raises(ValueError, match="fnirs_stride"):
        model.forward_modalities(
            torch.zeros(2, 1, 20, 4, 4), torch.zeros(2, 1, 6, 4, 4)
        )
    with pytest.raises(ValueError, match="head_conv_kernel_size"):
        model.forward_modalities(
            torch.zeros(2, 1, 24, 2, 2), torch.zeros(2, 1, 6, 2, 2)
        )


def test_deepsyncnet_channel_routing_single_channel_and_modalities_equivalence():
    chs_info = [
        {"ch_name": "Fz", "kind": "eeg"},
        {"ch_name": "S1_D1 hbo", "kind": "fnirs_cw_amplitude"},
        {"ch_name": "Cz", "kind": "eeg"},
        {"ch_name": "S1_D1 hbr", "kind": "fnirs_cw_amplitude"},
        {"ch_name": "Pz", "kind": "eeg"},
        {"ch_name": "Oz", "kind": "eeg"},
    ]
    model = (
        DeepSyncNet(**_small_kwargs(n_chans=6, n_fnirs_chans=None, chs_info=chs_info))
        .double()
        .eval()
    )
    _det_fill_(model)
    assert model.eeg_indices.tolist() == [0, 2, 4, 5]
    assert model.fnirs_indices.tolist() == [1, 3]

    x = torch.sin(torch.arange(2 * 6 * 24, dtype=torch.float64) * 0.17).reshape(
        2, 6, 24
    )
    eeg, fnirs = model._split_and_downsample(x)
    assert torch.equal(eeg, x[:, [0, 2, 4, 5], :])
    assert torch.allclose(
        fnirs, torch.nn.functional.avg_pool1d(x[:, [1, 3], :], 4, 4), atol=1e-15
    )
    fnirs_vol, eeg_vol = model._project_sensors_to_volumes(eeg, fnirs)
    with torch.no_grad():
        y_single = model(x)
        y_dual_3d = model.forward_modalities(eeg, fnirs)
        y_dual_5d = model.forward_modalities(eeg_vol, fnirs_vol)
        y_dual_4d = model.forward_modalities(eeg_vol.squeeze(1), fnirs_vol.squeeze(1))
        feats_dual = model.forward_modalities(eeg_vol, fnirs_vol, return_features=True)
    assert torch.equal(y_single, y_dual_3d)
    assert torch.equal(y_single, y_dual_5d)
    assert torch.equal(y_single, y_dual_4d)
    assert torch.equal(model.final_layer(feats_dual["features"]), y_single)

    # Single-channel fallback mirrors channel 0 to both EEG and fNIRS paths
    one_ch = DeepSyncNet(**_small_kwargs(n_chans=1, n_fnirs_chans=None)).eval()
    assert one_ch.eeg_indices.tolist() == [0]
    assert one_ch.fnirs_indices.tolist() == [0]
    with torch.no_grad():
        assert one_ch(torch.randn(2, 1, 24)).shape == (2, 2)


def test_deepsyncnet_blocks_match_exact_equations():
    model = DeepSyncNet(**_small_kwargs()).double().eval()
    _det_fill_(model)

    # 1. RFB: depth-concat of base + dilated branches, strided merge, and 1x1x1 residual
    rfb = model.rfb_fnirs
    x_rfb = torch.sin(
        torch.arange(2 * 1 * 4 * 4 * 4, dtype=torch.float64) * 0.23
    ).reshape(2, 1, 4, 4, 4)
    with torch.no_grad():
        b_outs = [rfb.branch_base(x_rfb), *(b(x_rfb) for b in rfb.dilated_branches)]
        expected_rfb = rfb.out_act(
            rfb.conv_cat(torch.cat(b_outs, dim=2)) + rfb.conv_residual(x_rfb)
        )
        actual_rfb = rfb(x_rfb)
    assert torch.allclose(actual_rfb, expected_rfb, atol=1e-14, rtol=0.0)

    # 2. GatedFusion: cross-rate sigmoid gates with residual g * x + x on both modalities
    gf = model.gated_fusion
    x_f = torch.sin(
        torch.arange(2 * 4 * 4 * 4 * 4, dtype=torch.float64) * 0.13
    ).reshape(2, 4, 4, 4, 4)
    x_e = torch.cos(
        torch.arange(2 * 4 * 16 * 4 * 4, dtype=torch.float64) * 0.11
    ).reshape(2, 4, 16, 4, 4)
    with torch.no_grad():
        cat = torch.cat((x_f, x_e), dim=2)
        g_f = torch.sigmoid(gf.pool_gate_fnirs(gf.conv_gate_fnirs(cat)))
        g_e = torch.sigmoid(gf.pool_gate_eeg(gf.conv_gate_eeg(cat)))
        e_ds = gf.conv_eeg_downsample(x_e)
        expected_gf = gf.conv_merge(
            torch.cat((g_f * x_f + x_f, g_e * e_ds + e_ds), dim=2)
        )
        actual_gf = gf(x_f, x_e)
    assert torch.allclose(actual_gf, expected_gf, atol=1e-14, rtol=0.0)

    # 3. FAM: temporal amax + bottleneck excitation + element-wise modulation + depth concat
    fam = model.fam_fused_1
    x_g = torch.sin(
        torch.arange(2 * 8 * 4 * 4 * 4, dtype=torch.float64) * 0.29
    ).reshape(2, 8, 4, 4, 4)
    x_t = torch.cos(
        torch.arange(2 * 8 * 6 * 4 * 4, dtype=torch.float64) * 0.31
    ).reshape(2, 8, 6, 4, 4)
    with torch.no_grad():
        pooled = x_g.amax(dim=2).reshape(2 * 4 * 4, 8)
        w = fam.act(fam.fc2(fam.act(fam.fc1(pooled)))).reshape(2, 8, 1, 4, 4)
        expected_fam = fam.conv(torch.cat((x_g * w, x_t), dim=2))
        actual_fam = fam(x_g, x_t)
    assert torch.allclose(actual_fam, expected_fam, atol=1e-14, rtol=0.0)

    # 4. STA: spatial avg + double sigmoid temporal gate * sum(multi-scale) + residual
    sta = model.sta_fused
    with torch.no_grad():
        sap = x_t.mean(dim=(-2, -1)).reshape(2 * 6, 8)
        gate = torch.sigmoid(sta.fc(sap)).reshape(2, 1, 6, 1, 1)
        ms = sum(branch(x_t) for branch in sta.multi_scale)
        expected_sta = gate * ms + x_t
        actual_sta = sta(x_t)
    assert torch.allclose(actual_sta, expected_sta, atol=1e-14, rtol=0.0)

    # 5. _AdaptiveTemporalPool3d matches AdaptiveAvgPool3d for non-divisible upsampling & downsampling
    for in_d, out_d, pool_layer in (
        (16, 7, model.fc_pool_fused[1]),
        (3, 5, model.fc_pool_eeg[1]),
    ):
        x_p = torch.sin(
            torch.arange(2 * 4 * in_d * 3 * 3, dtype=torch.float64) * 0.17
        ).reshape(2, 4, in_d, 3, 3)
        x_p1 = x_p.clone().requires_grad_(True)
        x_p2 = x_p.clone().requires_grad_(True)
        y_ours = pool_layer(x_p1)
        y_ref = nn.AdaptiveAvgPool3d((out_d, 1, 1))(x_p2).flatten(2)
        assert torch.allclose(y_ours, y_ref, atol=1e-15, rtol=0.0)
        g = torch.cos(
            torch.arange(y_ref.numel(), dtype=torch.float64) * 0.13
        ).reshape_as(y_ref)
        (y_ours * g).sum().backward()
        (y_ref * g).sum().backward()
        assert torch.allclose(x_p1.grad, x_p2.grad, atol=1e-15, rtol=0.0)
