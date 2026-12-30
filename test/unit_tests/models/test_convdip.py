# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral, parity, and validation unit tests for ConvDip."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import ConvDip


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.09 * torch.sin(flat * 0.31 + (idx + 1) * 0.57)
            if param.ndim >= 2:
                vals = vals + 0.05 * torch.cos(flat * 0.23 - idx * 0.19)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                if m.weight is not None:
                    m.weight.fill_(1.1)
                if m.bias is not None:
                    m.bias.fill_(0.05)


def _np_conv2d_valid_nhwc(
    x_nhwc: np.ndarray, kernel_hwio: np.ndarray, bias_o: np.ndarray
) -> np.ndarray:
    """Reference channels-last valid 2-D convolution matching Keras ``Conv2D``."""
    n, h, w, c_in = x_nhwc.shape
    kh, kw, _, c_out = kernel_hwio.shape
    out_h, out_w = h - kh + 1, w - kw + 1
    out = np.zeros((n, out_h, out_w, c_out), dtype=np.float64)
    for i in range(out_h):
        for j in range(out_w):
            patch = x_nhwc[:, i : i + kh, j : j + kw, :]
            out[:, i, j, :] = np.tensordot(
                patch, kernel_hwio, axes=([1, 2, 3], [0, 1, 2])
            )
    return out + bias_o[None, None, None, :]


def _esinet_convdip_reference_nhwc(model: ConvDip, grid_nhwc: np.ndarray) -> np.ndarray:
    """Independent float64 evaluation of ``esinet/net.py::_build_convdip_model``."""
    h = grid_nhwc.astype(np.float64)
    for block in model.conv_layers:
        conv = block[0]
        assert isinstance(conv, nn.Conv2d)
        # PyTorch (C_out, C_in, kH, kW) -> Keras (kH, kW, C_in, C_out)
        w_hwio = conv.weight.detach().numpy().transpose(2, 3, 1, 0)
        b_o = conv.bias.detach().numpy()
        h = np.tanh(_np_conv2d_valid_nhwc(h, w_hwio, b_o))

    # Keras Flatten() orders features (H_out, W_out, C_out).
    batch, out_h, out_w, out_c = h.shape
    flat_nhwc = h.reshape(batch, out_h * out_w * out_c)

    for idx, block in enumerate(model.dense_layers):
        linear = block[0]
        assert isinstance(linear, nn.Linear)
        w_pt = linear.weight.detach().numpy()
        b_pt = linear.bias.detach().numpy()
        if idx == 0:
            # Permute PyTorch (D, C_out * H_out * W_out) -> Keras (H_out * W_out * C_out, D)
            w_keras = (
                w_pt.reshape(-1, out_c, out_h, out_w)
                .transpose(2, 3, 1, 0)
                .reshape(out_h * out_w * out_c, -1)
            )
        else:
            w_keras = w_pt.T
        flat_nhwc = np.tanh(flat_nhwc @ w_keras + b_pt[None, :])

    w_out = model.final_layer.weight.detach().numpy().T
    b_out = model.final_layer.bias.detach().numpy()
    return flat_nhwc @ w_out + b_out[None, :]


def test_convdip_default_and_paper_parameter_counts_and_shapes():
    model = ConvDip(n_chans=22, n_outputs=4).eval()
    # 1*64*9+64 + 64*64*9+64 + 1600*200+200 + 200*4+4 = 358_572
    assert sum(p.numel() for p in model.parameters()) == 358_572
    x = torch.randn(2, 22, 64)
    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
    assert out.shape == (2, 4)
    assert feats["features"].shape == (2, 200)
    assert feats["embedding"].shape == (2, 200)
    assert feats["cls_token"] is None
    with torch.no_grad():
        assert torch.equal(out, model.final_layer(feats["features"]))

    # Hecker et al. (2021) Frontiers in Neuroscience configuration:
    # 7x11 -> Conv2d(1->8, k=3, pad=1) + BN -> 616 -> Dense(512) + BN -> n_outputs
    paper_model = ConvDip(
        n_chans=61,
        n_outputs=32,
        grid_size=(7, 11),
        conv_channels=(8,),
        conv_kernel_size=3,
        conv_padding=1,
        dense_units=(512,),
        use_batch_norm=True,
        drop_prob=0.0,
        activation=nn.ReLU,
    ).eval()
    # 1*8*9 + 2*8 + 616*512 + 2*512 + 512*32 + 32 = 332_920
    assert sum(p.numel() for p in paper_model.parameters()) == 332_920
    x_single = torch.randn(2, 61, 1)
    with torch.no_grad():
        y_paper = paper_model(x_single)
        f_paper = paper_model(x_single, return_features=True)
    assert y_paper.shape == (2, 32)
    assert f_paper["features"].shape == (2, 512)


def test_convdip_float64_parity_against_esinet_reference_math():
    model = (
        ConvDip(
            n_chans=8,
            n_outputs=5,
            grid_size=(9, 9),
            conv_channels=(8, 6),
            conv_kernel_size=3,
            conv_padding=0,
            dense_units=(16, 12),
            use_batch_norm=False,
            drop_prob=0.0,
            activation=nn.Tanh,
        )
        .double()
        .eval()
    )
    _det_fill_(model)

    # 4-D single-slice scalp grid parity (N, 1, H, W)
    grid_4d = torch.sin(
        torch.arange(3 * 1 * 9 * 9, dtype=torch.float64) * 0.17
    ).reshape(3, 1, 9, 9)
    with torch.no_grad():
        actual_4d = model.forward_grid(grid_4d)
        feats_4d = model.forward_grid(grid_4d, return_features=True)
    expected_4d = _esinet_convdip_reference_nhwc(
        model, grid_4d.permute(0, 2, 3, 1).numpy()
    )
    max_err_4d = float(np.max(np.abs(actual_4d.numpy() - expected_4d)))
    assert max_err_4d <= 1e-13
    assert feats_4d["features"].shape == (3, 12)
    assert torch.equal(feats_4d["embedding"], feats_4d["features"])
    assert feats_4d["cls_token"] is None
    with torch.no_grad():
        assert torch.equal(actual_4d, model.final_layer(feats_4d["features"]))

    # 5-D TimeDistributed scalp grid parity (B, T, 1, H, W)
    grid_5d = torch.cos(
        torch.arange(2 * 4 * 1 * 9 * 9, dtype=torch.float64) * 0.13
    ).reshape(2, 4, 1, 9, 9)
    with torch.no_grad():
        actual_5d = model.forward_grid(grid_5d)
        feats_5d = model.forward_grid(grid_5d, return_features=True)
    expected_5d = _esinet_convdip_reference_nhwc(
        model, grid_5d.reshape(8, 1, 9, 9).permute(0, 2, 3, 1).numpy()
    ).reshape(2, 4, 5)
    max_err_5d = float(np.max(np.abs(actual_5d.numpy() - expected_5d)))
    assert max_err_5d <= 1e-13
    assert feats_5d["features"].shape == (2, 4, 12)
    assert torch.allclose(
        feats_5d["embedding"], feats_5d["features"].mean(dim=1), atol=1e-14, rtol=0.0
    )
    assert feats_5d["cls_token"] is None


def test_convdip_construction_and_forward_validation():
    with pytest.raises(ValueError, match="collapses below 1x1"):
        ConvDip(
            n_chans=6,
            n_outputs=2,
            grid_size=(3, 3),
            conv_channels=(8, 8),
            conv_kernel_size=3,
            conv_padding=0,
        )
    with pytest.raises(ValueError, match="activation"):
        ConvDip(n_chans=6, n_outputs=2, activation=nn.ReLU())  # type: ignore[arg-type]

    model = ConvDip(
        n_chans=6, n_outputs=2, grid_size=(7, 9), conv_channels=(4,), dense_units=(8,)
    ).eval()
    with pytest.raises(ValueError, match="3-D input"):
        model(torch.zeros(2, 6))
    with pytest.raises(ValueError, match="channel"):
        model(torch.zeros(2, 5, 16))
    with pytest.raises(ValueError, match="4-D grid shape"):
        model.forward_grid(torch.zeros(2, 2, 7, 9))
    with pytest.raises(ValueError, match="4-D grid shape"):
        model.forward_grid(torch.zeros(2, 1, 9, 7))
    with pytest.raises(ValueError, match="5-D grid shape"):
        model.forward_grid(torch.zeros(2, 3, 2, 7, 9))
    with pytest.raises(ValueError, match="5-D grid shape"):
        model.forward_grid(torch.zeros(2, 3, 1, 7, 8))
    with pytest.raises(ValueError, match="4-D or 5-D"):
        model.forward_grid(torch.zeros(2, 7, 9))


def test_convdip_azimuthal_chs_info_and_spatial_scaling_behavior():
    chs_front_back = [
        {"ch_name": "Fp1", "loc": [-0.03, 0.09, 0.02] + [0.0] * 9},
        {"ch_name": "Fp2", "loc": [0.03, 0.09, 0.02] + [0.0] * 9},
        {"ch_name": "C3", "loc": [-0.07, 0.00, 0.06] + [0.0] * 9},
        {"ch_name": "C4", "loc": [0.07, 0.00, 0.06] + [0.0] * 9},
        {"ch_name": "O1", "loc": [-0.03, -0.09, 0.02] + [0.0] * 9},
        {"ch_name": "O2", "loc": [0.03, -0.09, 0.02] + [0.0] * 9},
    ]
    chs_swapped = list(reversed(chs_front_back))
    chs_names_only = [
        {"ch_name": ch["ch_name"], "kind": "eeg"} for ch in chs_front_back
    ]
    chs_unknown = [{"ch_name": f"UNK{i}", "kind": "eeg"} for i in range(6)]

    common = dict(
        n_chans=6,
        n_outputs=3,
        grid_size=(7, 9),
        conv_channels=(8,),
        dense_units=(12,),
        drop_prob=0.0,
    )
    m_a = ConvDip(chs_info=chs_front_back, **common).double().eval()
    m_b = ConvDip(chs_info=chs_swapped, **common).double().eval()
    m_std = ConvDip(chs_info=chs_names_only, **common).double().eval()
    m_unk = ConvDip(chs_info=chs_unknown, **common).double().eval()
    _det_fill_(m_a)
    m_b.load_state_dict(m_a.state_dict())

    # Row-normalized IDW weights sum to 1 per pixel and depend on electrode coordinates.
    assert torch.allclose(
        m_a.topomap_proj.sum(dim=1),
        torch.ones(63, dtype=torch.float64),
        atol=1e-6,
    )
    assert not torch.allclose(m_a.topomap_proj, m_b.topomap_proj)
    assert not torch.allclose(m_std.topomap_proj, m_unk.topomap_proj)

    x = torch.tensor(
        [[[3.0], [2.5], [0.2], [-0.4], [-2.0], [-3.3]]], dtype=torch.float64
    )
    with torch.no_grad():
        ga = m_a._project_to_grid(x)
        gb = m_b._project_to_grid(x)
        ya = m_a(x)
        yb = m_b(x)
        # Constant-in-time window of length 10 equals single time-point output.
        ya_rep = m_a(x.expand(1, 6, 10))
    assert not torch.allclose(ga, gb, atol=1e-4)
    assert not torch.allclose(ya, yb, atol=1e-4)
    assert torch.allclose(ya, ya_rep, atol=1e-13, rtol=0.0)

    # scale_individually=True removes channel offset and rescales variance;
    # scale_individually=False preserves offset and amplitude scaling.
    m_unscaled = (
        ConvDip(chs_info=chs_front_back, scale_individually=False, **common)
        .double()
        .eval()
    )
    m_unscaled.load_state_dict(m_a.state_dict())
    x_shifted_scaled = 5.0 * x + 10.0
    with torch.no_grad():
        g_scaled_orig = m_a._project_to_grid(x)
        g_scaled_mod = m_a._project_to_grid(x_shifted_scaled)
        g_raw_orig = m_unscaled._project_to_grid(x)
        g_raw_mod = m_unscaled._project_to_grid(x_shifted_scaled)
    assert torch.allclose(g_scaled_orig, g_scaled_mod, atol=1e-4)
    assert not torch.allclose(g_raw_orig, g_raw_mod, atol=1.0)
    assert torch.allclose(g_raw_mod, 5.0 * g_raw_orig + 10.0, atol=1e-12)

    # Single-channel input does not collapse to zero under scale_individually=True.
    m_1ch = (
        ConvDip(
            n_chans=1,
            n_outputs=2,
            grid_size=(5, 5),
            conv_channels=(4,),
            dense_units=(8,),
            scale_individually=True,
            drop_prob=0.0,
        )
        .double()
        .eval()
    )
    with torch.no_grad():
        g_1ch = m_1ch._project_to_grid(torch.full((1, 1, 4), 2.5, dtype=torch.float64))
    assert torch.allclose(g_1ch, torch.full_like(g_1ch, 2.5), atol=1e-12)


def test_convdip_batch_norm_dropout_padding_and_idw_parameters():
    # BatchNorm mode: BN2d and BN1d present, bias disabled before BN, batch=1 train safe.
    m_bn = ConvDip(
        n_chans=6,
        n_outputs=3,
        grid_size=(7, 9),
        conv_channels=(8, 8),
        conv_kernel_size=3,
        conv_padding=1,
        dense_units=(16,),
        use_batch_norm=True,
        drop_prob=0.0,
        activation=nn.ReLU,
    ).train()
    bn_layers = [
        m for m in m_bn.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]
    assert len(bn_layers) == 3
    assert m_bn.conv_layers[0][0].bias is None
    assert m_bn.dense_layers[0][0].bias is None

    x1 = torch.randn(1, 6, 12)
    g1 = torch.randn(1, 1, 7, 9)
    with torch.no_grad():
        y_sig = m_bn(x1)
        y_grid = m_bn.forward_grid(g1)
    assert y_sig.shape == (1, 3) and torch.isfinite(y_sig).all()
    assert y_grid.shape == (1, 3) and torch.isfinite(y_grid).all()
    assert all(bn.training for bn in bn_layers)

    # Padding=1 preserves spatial size (7x9), whereas padding=0 shrinks (5x7 -> 3x5).
    m_valid = ConvDip(
        n_chans=6,
        n_outputs=3,
        grid_size=(7, 9),
        conv_channels=(8, 8),
        conv_kernel_size=3,
        conv_padding=0,
        dense_units=(16,),
        drop_prob=0.0,
    ).eval()
    assert m_bn.dense_layers[0][0].in_features == 8 * 7 * 9
    assert m_valid.dense_layers[0][0].in_features == 8 * 3 * 5

    # Dropout stochasticity in train mode and determinism in eval mode.
    m_drop = ConvDip(
        n_chans=6,
        n_outputs=3,
        grid_size=(7, 7),
        conv_channels=(8,),
        dense_units=(16,),
        drop_prob=0.5,
    ).train()
    _det_fill_(m_drop)
    x4 = torch.randn(4, 6, 10)
    torch.manual_seed(11)
    y_t1 = m_drop(x4)
    torch.manual_seed(22)
    y_t2 = m_drop(x4)
    assert not torch.allclose(y_t1, y_t2)
    m_drop.eval()
    with torch.no_grad():
        assert torch.equal(m_drop(x4), m_drop(x4))

    # IDW power and eps alter projection matrix.
    m_idw1 = ConvDip(n_chans=6, n_outputs=2, idw_power=1.0, idw_eps=1e-3)
    m_idw2 = ConvDip(n_chans=6, n_outputs=2, idw_power=3.0, idw_eps=1e-3)
    m_idw3 = ConvDip(n_chans=6, n_outputs=2, idw_power=1.0, idw_eps=0.5)
    assert not torch.allclose(m_idw1.topomap_proj, m_idw2.topomap_proj)
    assert not torch.allclose(m_idw1.topomap_proj, m_idw3.topomap_proj)
