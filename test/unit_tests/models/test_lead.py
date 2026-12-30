# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral, checkpoint-schema, and float64 parity tests for :class:`braindecode.models.LEAD`."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import LEAD

# Golden float64 feature slice and input-gradient norm from unmodified
# ``LEADv2Backbone`` (DL4mHealth/LEAD@834753f / OrangeP0P/eeg-arena models/LEAD)
# on non-divisible n_times=120 with 3D electrode coordinates and sfreq=100 Hz.
_GOLDEN_FEAT_SLICE = [
    [
        0.04249387622481744,
        -0.015405268150625224,
        0.1880839206606551,
        0.027567081764595235,
        -0.06254235302152124,
        -0.04836583723693297,
    ],
    [
        0.046139570848025384,
        -0.015375564081454424,
        0.18920113600447186,
        0.0275815704079382,
        -0.06404538638203316,
        -0.04843326438006958,
    ],
]
_GOLDEN_XGRAD_NORM = 0.15445296378807138


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, (_, param) in enumerate(module.named_parameters()):
            vals = (
                torch.sin(
                    torch.arange(1, param.numel() + 1, dtype=torch.float64)
                    * (0.31 + 0.07 * idx)
                )
                * 0.2
            )
            param.copy_(vals.reshape_as(param))


def _small_lead(**overrides) -> LEAD:
    kwargs = dict(
        n_chans=3,
        n_outputs=2,
        n_times=35,
        sfreq=200.0,
        patch_size=10,
        patch_stride=10,
        embed_dim=20,
        n_heads=4,
        depth=2,
        mlp_dim=24,
        max_patches=16,
        drop_prob=0.0,
    )
    kwargs.update(overrides)
    return LEAD(**kwargs)


def test_lead_reference_golden_parity_and_pbase_state_dict_keys():
    """Matches unmodified LEADv2Backbone in float64 and preserves P-Base 365-key encoder schema."""
    coords = {
        "Fp1": [-0.03, 0.09, 0.04],
        "Cz": [0.0, 0.0, 0.12],
        "O2": [0.03, -0.09, 0.03],
    }
    chs_info = [
        {
            "ch_name": k,
            "kind": "eeg",
            "loc": np.array([*v, *[0.0] * 9], dtype=np.float64),
        }
        for k, v in coords.items()
    ]
    model = (
        LEAD(
            chs_info=chs_info,
            n_outputs=2,
            n_times=120,
            sfreq=100.0,
            patch_size=50,
            patch_stride=50,
            embed_dim=24,
            n_heads=4,
            depth=2,
            mlp_dim=32,
            drop_prob=0.0,
        )
        .double()
        .eval()
    )
    _det_fill_(model)

    x = (
        (torch.cos(torch.arange(1, 2 * 3 * 120 + 1, dtype=torch.float64) * 0.19) * 0.6)
        .reshape(2, 3, 120)
        .requires_grad_(True)
    )
    feats_dict = model(x, return_features=True)
    feats = feats_dict["features"]
    feats.sum().backward()

    # Upstream Electrode3DEmbedding casts 3D coords to float32 (~6e-10 vs float64).
    torch.testing.assert_close(
        feats[:, :6],
        torch.tensor(_GOLDEN_FEAT_SLICE, dtype=torch.float64),
        atol=1e-9,
        rtol=1e-9,
    )
    assert feats.shape == (2, 72)
    assert feats_dict["tokens"].shape == (2, 3, 3, 24)
    assert feats_dict["cls_token"] is None
    assert x.grad is not None
    assert abs(float(x.grad.norm().item()) - _GOLDEN_XGRAD_NORM) <= 1e-9

    # Verify default 12-layer P-Base backbone has all 365 encoder state_dict tensors (+2 head = 367)
    with torch.device("meta"):
        pbase = LEAD(n_chans=19, n_outputs=2, sfreq=200.0)
    sd_keys = set(pbase.state_dict())
    assert len(sd_keys) == 367
    assert "enc_embedding.value_embedding.weight" in sd_keys
    assert "enc_embedding.pos_embedding" in sd_keys
    assert "enc_embedding.sr_embedding.weight" in sd_keys
    assert (
        "encoder.attn_layers.11.attention.temporal_attention.query_projection.weight"
        in sd_keys
    )
    assert (
        "encoder.attn_layers.11.attention.spatial_attention.out_projection.bias"
        in sd_keys
    )
    assert "encoder.attn_layers.11.attention.fuse_proj.weight" in sd_keys
    assert "encoder.attn_layers.11.conv1.weight" in sd_keys
    assert "encoder.norm.weight" in sd_keys


def test_lead_exact_3d_sinusoidal_swiglu_gate_and_last_patch_readout():
    """Verify replicate padding, (d_x, d_y, d_z) 3D PE, gated attention, SwiGLU, and last-patch readout."""
    # embed_dim=20 -> d_x=6, d_y=6, d_z=8 (tests uneven axis split and odd/even sin/cos)
    chs_info = [
        {
            "ch_name": "C1",
            "kind": "eeg",
            "loc": np.array([0.04, -0.02, 0.11, *[0.0] * 9]),
        },
        {
            "ch_name": "EEG:Cz",
            "kind": "eeg",
            "loc": np.zeros(
                12
            ),  # zero loc -> falls back to colin27_1005 by stripped name
        },
        {
            "ch_name": "UnknownSensor",
            "kind": "eeg",
            "loc": np.zeros(12),  # unknown -> falls back to (0, 0, 0)
        },
    ]
    model = (
        _small_lead(
            n_chans=None,
            chs_info=chs_info,
            depth=1,
            embed_dim=20,
            coord_wavelength=500.0,
        )
        .double()
        .eval()
    )
    coords = model.enc_embedding.coords
    assert torch.allclose(
        coords[0], torch.tensor([0.04, -0.02, 0.11], dtype=coords.dtype)
    )
    assert coords[1].norm().item() > 0.05  # resolved EEG:Cz from standard montage
    assert torch.equal(coords[2], torch.zeros(3))

    # Manual check of _Electrode3DEmbedding for axis dims (6, 6, 8) at wavelength=500
    pe = model.enc_embedding.channel_embedding(coords.double())
    assert pe.shape == (3, 20)
    for start, dim, axis_idx in ((0, 6, 0), (6, 6, 1), (12, 8, 2)):
        freq = torch.exp(
            -math.log(500.0)
            * (2.0 * torch.arange(dim // 2, dtype=torch.float64))
            / float(dim)
        )
        angles = coords[:, axis_idx].double().unsqueeze(1) * freq
        torch.testing.assert_close(pe[:, start : start + dim : 2], torch.sin(angles))
        torch.testing.assert_close(
            pe[:, start + 1 : start + dim : 2], torch.cos(angles)
        )

    # Replicate right-padding on n_times=23 with patch_size=10, patch_stride=10 -> padded to 30 (3 patches)
    x = torch.randn(2, 3, 23, dtype=torch.float64)
    x_rep = torch.cat([x, x[:, :, -1:].expand(-1, -1, 7)], dim=-1)
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(x_rep), atol=1e-13, rtol=1e-13)

        # Verify gated fusion + SwiGLU + post-norm equation on depth=1
        tokens = model.enc_embedding(x.transpose(1, 2).contiguous())
        layer = model.encoder.attn_layers[0]
        att = layer.attention
        xt = att.temporal_attention(att.t_norm(tokens.reshape(2 * 3, 3, 20))).reshape(
            2, 9, 20
        )
        xc = (
            att.spatial_attention(
                att.c_norm(
                    tokens.reshape(2, 3, 3, 20).transpose(1, 2).reshape(6, 3, 20)
                )
            )
            .reshape(2, 3, 3, 20)
            .transpose(1, 2)
            .reshape(2, 9, 20)
        )
        g = torch.sigmoid(att.fuse_proj(torch.cat([xt, xc], dim=-1)))
        h = tokens + (g * xt + (1.0 - g) * xc)
        u, v = layer.conv1(layer.norm1(h).transpose(-1, 1)).chunk(2, dim=1)
        y = layer.conv2(u * F.silu(v)).transpose(-1, 1)
        enc = model.encoder.norm(layer.norm2(h + y))
        last = enc.reshape(2, 3, 3, 20)[:, :, -1, :]
        expected = model.final_layer(F.gelu(last).reshape(2, 60))
        torch.testing.assert_close(model(x), expected, atol=1e-13, rtol=1e-13)

    # Zero-depth model reads ONLY the final temporal patch (not patch 0)
    d0 = _small_lead(depth=0, n_times=20).double().eval()
    x_a = torch.randn(1, 3, 20, dtype=torch.float64)
    x_b = x_a.clone()
    x_b[:, :, :10] += 5.0  # change patch 0 only; patch 1 (10:20) unchanged
    with torch.no_grad():
        torch.testing.assert_close(d0(x_a), d0(x_b), atol=1e-13, rtol=1e-13)
        x_c = x_a.clone()
        x_c[:, :, 10:] += 5.0  # change last patch -> output MUST change
        assert not torch.allclose(d0(x_a), d0(x_c))


def test_lead_sampling_rate_resolution_dropout_and_reset_head():
    """Verify exact/nearest sampling-rate token selection, use_sr_embedding=False, dropout, and reset_head."""
    m200 = _small_lead(sfreq=200.0)
    m100 = _small_lead(sfreq=100.0)
    m50 = _small_lead(sfreq=50.0)
    assert int(m200.enc_embedding.sr_index.item()) == 0
    assert int(m100.enc_embedding.sr_index.item()) == 1
    assert int(m50.enc_embedding.sr_index.item()) == 2
    # sr_embedding initializes to zeros so multi-rate tokens start neutral
    assert torch.count_nonzero(m200.enc_embedding.sr_embedding.weight) == 0

    with pytest.warns(UserWarning, match="nearest sampling-rate token 100 Hz"):
        m_near = _small_lead(sfreq=128.0)
    assert int(m_near.enc_embedding.sr_index.item()) == 1

    # Non-zero sr_embedding distinguishes sfreq=200 from sfreq=50 on identical other weights
    with torch.no_grad():
        ramp = torch.linspace(-1.0, 1.0, 20)
        m200.enc_embedding.sr_embedding.weight.copy_(
            torch.stack([ramp, torch.zeros(20), -ramp])
        )
        m50.load_state_dict(m200.state_dict())
        x = torch.randn(2, 3, 30)
        assert not torch.allclose(m200.eval()(x), m50.eval()(x))

    no_sr = _small_lead(use_sr_embedding=False, sampling_rates=())
    assert no_sr.enc_embedding.sr_embedding is None
    assert no_sr.eval()(x).shape == (2, 2)

    # Custom activation, overlapping stride, att_drop_prob, and train-mode dropout
    drop_m = _small_lead(
        patch_stride=5,
        drop_prob=0.4,
        att_drop_prob=0.2,
        activation=nn.SiLU,
    ).train()
    assert isinstance(drop_m.act, nn.SiLU)
    assert drop_m.encoder.attn_layers[
        0
    ].attention.temporal_attention.attn_drop.p == pytest.approx(0.2)
    torch.manual_seed(10)
    y1 = drop_m(x)
    torch.manual_seed(11)
    y2 = drop_m(x)
    assert not torch.allclose(y1, y2)

    drop_m.eval().reset_head(5)
    with torch.no_grad():
        assert drop_m(x).shape == (2, 5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"embed_dim": 2, "n_heads": 2}, "embed_dim must be >= 3"),
        ({"embed_dim": 18, "n_heads": 4}, "divisible"),
        ({"n_heads": 0}, "invalid n_heads=0"),
        ({"sampling_rates": (), "use_sr_embedding": True}, "must not be empty"),
        ({"sampling_rates": (200, 100, 200)}, "distinct rates"),
        ({"n_times": 9, "patch_size": 10}, "needs at least 10 time samples"),
        ({"n_times": 50, "max_patches": 4}, "exceeding max_patches=4"),
    ],
)
def test_lead_rejects_invalid_configurations(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _small_lead(**kwargs)


def test_lead_rejects_runtime_max_patches_overflow():
    model = _small_lead(n_times=None, max_patches=3).eval()
    with pytest.raises(ValueError, match="exceeding max_patches=3"):
        model(torch.randn(1, 3, 40))
