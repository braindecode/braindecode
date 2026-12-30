# Authors: Braindecode developers
#
# License: BSD-3-Clause
"""Behavioral and float64 reference-parity tests for :class:`braindecode.models.KASTBAR`."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import KASTBAR
from braindecode.models.kastbar import (
    KASTBAR_CHANNEL_ALIASES,
    KASTBAR_CHANNEL_ORDER,
    KASTBAR_SCALE_GROUPS,
)

# Golden float64 outputs and gradient norms verified against unmodified
# ``BTH_DualStream`` + ``NeuralTransformer`` (KAST-BAR/KAST-BAR@53d262c,
# model/model_bth_dual_stream.py & model/model_neural_transformer.py) on the
# deterministic closed-form weights and input in
# ``test_kastbar_reference_golden_parity_and_gradients``.
_GOLDEN_OUT = [
    [0.08523997551243714, -0.4091308144090217, 0.5777408943218156],
    [0.08525532497426211, -0.4091479337630299, 0.57775953746853],
]
_GOLDEN_TOK_SLICE = [
    [
        -0.24924840189429612,
        0.04881559552774099,
        0.13455635332707122,
        0.0874739759641722,
    ],
    [
        -0.24937966017360413,
        0.04896526312985944,
        0.13439581061478767,
        0.08763731212488605,
    ],
]
_GOLDEN_EMB_SLICE = [
    [
        -0.49141841726872193,
        0.31056544862343055,
        -0.1335969451033937,
        0.34853198023393306,
    ],
    [
        -0.4914925704437168,
        0.31065066781228196,
        -0.1336889404031353,
        0.34862612063464177,
    ],
]
_GOLDEN_XGRAD_NORM = 4.8230240972908156e-05
_GOLDEN_CONV0_GRAD_NORM = 5.50942652009679e-05
_GOLDEN_S5_ATTN_GRAD_NORM = 0.13501327184370068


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


def _small_kastbar(**overrides) -> KASTBAR:
    kwargs = dict(
        n_chans=3,
        n_outputs=2,
        n_times=40,
        sfreq=200.0,
        patch_size=20,
        embed_dim=16,
        n_layers=1,
        n_heads=4,
        n_fusion_layers=5,
        latent_dim=8,
        conv_channels=4,
        conv_groups=2,
        conv_kernel_sizes=(5, 3, 3),
        conv_strides=(4, 1, 1),
        max_channels=100,
        max_time_patches=8,
        drop_prob=0.0,
        cross_scale_drop_prob=0.0,
    )
    kwargs.update(overrides)
    return KASTBAR(**kwargs)


def test_kastbar_reference_golden_parity_and_gradients():
    """Matches unmodified KAST-BAR BTH_DualStream encoder in float64 forward and gradients."""
    chs_info = [{"ch_name": "FP1"}, {"ch_name": "CZ"}, {"ch_name": "O2"}]
    model = (
        KASTBAR(
            chs_info=chs_info,
            n_outputs=3,
            n_times=400,
            sfreq=200.0,
            patch_size=200,
            embed_dim=64,
            n_layers=2,
            n_heads=4,
            n_fusion_layers=5,
            latent_dim=32,
            conv_channels=16,
            bias=False,
            drop_prob=0.0,
            cross_scale_drop_prob=0.0,
        )
        .double()
        .eval()
    )
    _det_fill_(model)
    assert model.channel_indices.tolist() == [3, 42, 87]

    x_base = (
        torch.cos(torch.arange(1, 2 * 3 * 400 + 1, dtype=torch.float64) * 0.17) * 0.5
    ).reshape(2, 3, 400)
    x = x_base.clone().requires_grad_(True)

    logits = model(x)
    logits.sum().backward()
    with torch.no_grad():
        feats = model(x_base, return_features=True)

    torch.testing.assert_close(
        logits, torch.tensor(_GOLDEN_OUT, dtype=torch.float64), atol=1e-13, rtol=1e-13
    )
    torch.testing.assert_close(
        feats["features"][:, 0, :4],
        torch.tensor(_GOLDEN_TOK_SLICE, dtype=torch.float64),
        atol=1e-13,
        rtol=1e-13,
    )
    torch.testing.assert_close(
        feats["embedding"][:, :4],
        torch.tensor(_GOLDEN_EMB_SLICE, dtype=torch.float64),
        atol=1e-13,
        rtol=1e-13,
    )
    assert feats["features"].shape == (2, 182, 32)
    assert feats["embedding"].shape == (2, 32)
    assert feats["cls_token"] is None
    assert x.grad is not None
    assert abs(float(x.grad.norm().item()) - _GOLDEN_XGRAD_NORM) <= 1e-14
    assert (
        abs(
            float(model.temporal_conv.stages[0][0].weight.grad.norm().item())
            - _GOLDEN_CONV0_GRAD_NORM
        )
        <= 1e-14
    )
    assert (
        abs(
            float(
                model.main_stream_s5_layers[0]
                .cross_scale_attn.out_proj.weight.grad.norm()
                .item()
            )
            - _GOLDEN_S5_ATTN_GRAD_NORM
        )
        <= 1e-14
    )


def test_kastbar_channel_resolution_aliases_and_hierarchy():
    """Verify 90-electrode table, aliases, EDF affixes, 3D coord fallback, and 5-scale hierarchy."""
    assert len(KASTBAR_CHANNEL_ORDER) == 90
    assert KASTBAR_CHANNEL_ORDER[0] == "AF9"
    assert KASTBAR_CHANNEL_ORDER[-1] == "I2"
    assert [len(scale) for scale in KASTBAR_SCALE_GROUPS] == [1, 3, 12, 36, 90]
    for scale in KASTBAR_SCALE_GROUPS:
        flat = tuple(ch for group in scale for ch in group)
        assert flat == KASTBAR_CHANNEL_ORDER
    assert KASTBAR_CHANNEL_ALIASES["T3"] == "T7"

    # 1. Case-insensitive names + EDF affixes + legacy aliases (T3->T7, M1->TP9, CB1->PO7)
    chs_named = [
        {"ch_name": "eeg fp1-ref"},
        {"ch_name": "EEG T3-LE"},
        {"ch_name": "m1"},
        {"ch_name": "CB1"},
    ]
    m_named = _small_kastbar(n_chans=None, chs_info=chs_named)
    assert m_named.channel_indices.tolist() == [
        KASTBAR_CHANNEL_ORDER.index("FP1"),
        KASTBAR_CHANNEL_ORDER.index("T7"),
        KASTBAR_CHANNEL_ORDER.index("TP9"),
        KASTBAR_CHANNEL_ORDER.index("PO7"),
    ]

    # 2. Unknown labels with 3D head coordinates fall back to nearest standard_1005 site
    chs_coords = [
        {
            "ch_name": "SensorCz",
            "kind": "eeg",
            "loc": np.array([0.0, 0.0, 0.12, *[0.0] * 9]),
        },
        {
            "ch_name": "SensorO1",
            "kind": "eeg",
            "loc": np.array([-0.03, -0.09, 0.02, *[0.0] * 9]),
        },
    ]
    m_coords = _small_kastbar(n_chans=None, chs_info=chs_coords)
    assert m_coords.channel_indices.shape == (2,)
    assert all(0 <= idx < 90 for idx in m_coords.channel_indices.tolist())

    # 3. Unnamed channels without coordinates fall back to sequential [0, 1, 2]
    m_seq = _small_kastbar(n_chans=3, chs_info=None)
    assert m_seq.channel_indices.tolist() == [0, 1, 2]

    # 4. Resolved slot >= max_channels raises ValueError at construction
    with pytest.raises(ValueError, match="exceeds max_channels"):
        _small_kastbar(
            n_chans=None,
            chs_info=[{"ch_name": "O2"}],  # index 87
            max_channels=50,
        )


def test_kastbar_embeddings_residual_scale_and_shared_fusion():
    """Embeddings, intermediate residual_scale, frame-major stem, and share_cross_scale take effect."""
    model = _small_kastbar(n_chans=2, n_times=40, patch_size=20).double().eval()
    _det_fill_(model)
    x = torch.randn(2, 2, 40, dtype=torch.float64)

    with torch.no_grad():
        base_out = model(x)

        # Perturb pos_embed with non-constant ramp (avoids LayerNorm scalar-shift invariance)
        ramp = torch.linspace(-0.5, 0.5, model.embed_dim, dtype=torch.float64)
        model.pos_embed.weight[model.channel_indices[0]] += ramp
        assert not torch.allclose(model(x), base_out)
        model.pos_embed.weight[model.channel_indices[0]] -= ramp

        # Perturb time_embed with non-constant ramp
        model.time_embed.weight[1] += ramp
        assert not torch.allclose(model(x), base_out)
        model.time_embed.weight[1] -= ramp

        # Verify residual_scale=0.0 changes output relative to residual_scale=0.1
        m_no_res = (
            _small_kastbar(n_chans=2, n_times=40, patch_size=20, residual_scale=0.0)
            .double()
            .eval()
        )
        m_no_res.load_state_dict(model.state_dict())
        assert not torch.allclose(m_no_res(x), base_out)

        # Verify _TemporalConv flattens (frames, conv_channels), not (conv_channels, frames)
        patches = model.patch_tokenizer(x)
        flat = patches.reshape(2, 4, 20)
        h = flat.unsqueeze(1)
        for stage in model.temporal_conv.stages:
            h = stage(h)
        frame_major = model.temporal_conv.proj(h.permute(0, 2, 3, 1).flatten(2))
        chan_major = model.temporal_conv.proj(h.permute(0, 2, 1, 3).flatten(2))
        assert not torch.allclose(frame_major, chan_major)
        torch.testing.assert_close(model.temporal_conv(flat), frame_major)

    # share_cross_scale=True stores 1 fusion module per stream and supports gradients
    shared = _small_kastbar(
        n_chans=2, n_times=40, patch_size=20, share_cross_scale=True
    ).double()
    assert len(shared.main_stream_s1_layers) == 1
    assert len(shared.main_stream_s5_layers) == 1
    assert sum(p.numel() for p in shared.parameters()) < sum(
        p.numel() for p in model.parameters()
    )
    out_shared = shared(x)
    assert out_shared.shape == (2, 2)
    out_shared.sum().backward()
    assert (
        shared.main_stream_s1_layers[0].cross_scale_attn.out_proj.weight.grad
        is not None
    )


def test_kastbar_non_divisible_policies_sfreq_warning_and_headless():
    """on_non_divisible ('crop', 'pad', 'error'), sfreq warning, bias, dropout, and headless mode."""
    with pytest.warns(UserWarning, match="200"):
        crop_model = _small_kastbar(
            n_times=None, sfreq=250.0, on_non_divisible="crop"
        ).eval()

    x_exact = torch.randn(2, 3, 40)
    x_trailing = torch.cat([x_exact, torch.randn(2, 3, 7)], dim=-1)
    with torch.no_grad():
        torch.testing.assert_close(crop_model(x_trailing), crop_model(x_exact))

    pad_model = _small_kastbar(n_times=None, on_non_divisible="pad").eval()
    pad_model.load_state_dict(crop_model.state_dict())
    with torch.no_grad():
        # Short window (< patch_size) succeeds under "pad": 1 patch * 91 tokens
        short_feats = pad_model(torch.randn(2, 3, 9), return_features=True)
        assert short_feats["features"].shape == (2, 91, 8)

    err_model = _small_kastbar(n_times=None, on_non_divisible="error").eval()
    with pytest.raises(ValueError):
        err_model(x_trailing)

    # Runtime max_time_patches overflow when n_times was undeclared
    with pytest.raises(ValueError, match="max_time_patches"):
        crop_model(torch.randn(1, 3, 20 * 9))

    # bias=False omits bias on base encoder LayerNorms and projections; bias=True adds them
    assert crop_model.encoder[0][0].fn[0].bias is None
    assert crop_model.encoder[0][0].fn[1].proj.bias is None
    biased = _small_kastbar(bias=True)
    assert biased.encoder[0][0].fn[0].bias is not None
    assert biased.encoder[0][0].fn[1].proj.bias is not None

    # Headless construction (n_outputs=None) + reset_head + head_init_scale=0
    headless = _small_kastbar(n_outputs=None).eval()
    assert isinstance(headless.final_layer, nn.Identity)
    headless.reset_head(4)
    assert headless(x_exact).shape == (2, 4)

    zero_head = _small_kastbar(head_init_scale=0.0).eval()
    assert torch.count_nonzero(zero_head.final_layer.weight) == 0
    assert torch.count_nonzero(zero_head.final_layer.bias) == 0

    # Isolate pos_drop and cross_scale_drop_prob in train mode
    drop_m = _small_kastbar(
        drop_prob=0.5, cross_scale_drop_prob=0.0, head_init_scale=1.0
    ).eval()
    drop_m.pos_drop.train()
    torch.manual_seed(1)
    p1 = drop_m(x_exact, return_features=True)["embedding"]
    torch.manual_seed(2)
    p2 = drop_m(x_exact, return_features=True)["embedding"]
    assert not torch.allclose(p1, p2)

    cs_drop_m = _small_kastbar(
        drop_prob=0.0, cross_scale_drop_prob=0.5, head_init_scale=1.0
    ).train()
    torch.manual_seed(1)
    c1 = cs_drop_m(x_exact, return_features=True)["embedding"]
    torch.manual_seed(2)
    c2 = cs_drop_m(x_exact, return_features=True)["embedding"]
    assert not torch.allclose(c1, c2)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"embed_dim": 18, "n_heads": 4}, "divisible"),
        ({"n_heads": 0}, "invalid n_heads=0"),
        ({"n_fusion_layers": 0}, "invalid n_fusion_layers=0"),
        ({"latent_dim": 0}, "invalid latent_dim=0"),
        ({"conv_channels": 6, "conv_groups": 4}, "divisible"),
        ({"conv_kernel_sizes": (5, 3), "conv_strides": (4, 1, 1)}, "same length"),
        ({"conv_kernel_sizes": (5, 4, 3)}, "conv_kernel_sizes"),
        ({"n_times": 200, "max_time_patches": 8}, "max_time_patches"),
        ({"n_times": 10, "on_non_divisible": "crop"}, "at least one full patch of 20"),
        ({"n_chans": 91, "chs_info": None}, "max_channels"),
        ({"activation": "gelu"}, "nn.Module subclass"),
    ],
)
def test_kastbar_rejects_invalid_configurations(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _small_kastbar(**kwargs)


def test_kastbar_rejects_non_3d_input_wrong_channels_and_rescales_depth():
    model = _small_kastbar().eval()
    with pytest.raises(ValueError, match="3D input"):
        model(torch.randn(2, 3, 2, 20))
    with pytest.raises(ValueError, match="channels"):
        model(torch.randn(2, 4, 40))

    # Verify depth rescaling factor 1 / sqrt(2 * layer_id) shrunk deeper encoder proj std
    big = KASTBAR(
        n_chans=2,
        n_outputs=2,
        n_times=200,
        sfreq=200.0,
        embed_dim=128,
        n_heads=4,
        n_layers=8,
        n_fusion_layers=1,
        latent_dim=16,
        init_std=0.02,
    )
    std_l1 = float(big.encoder[0][0].fn[1].proj.weight.std().item())
    std_l8 = float(big.encoder[7][0].fn[1].proj.weight.std().item())
    assert std_l8 < std_l1 * (1.0 / math.sqrt(4.0))
