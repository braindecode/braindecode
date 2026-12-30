# Authors: Braindecode developers
#
# License: BSD-3-Clause
"""Behavioral and float64 reference-parity tests for :class:`braindecode.models.NeuroLM`."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import NeuroLM
from braindecode.models.neurolm import NEUROLM_CHANNEL_ORDER

# Golden float64 outputs and gradient norms from unmodified
# ``NeuralTransformer`` (935963004/NeuroLM@0cda987, model/model_neural_transformer.py)
# on the deterministic closed-form weights and input in ``test_neurolm_reference_golden_parity``.
_GOLDEN_OUT = [
    [0.02944560198294277, 0.10168836647244728, -0.24730943003372885],
    [0.02914926276336538, 0.10187463087626336, -0.24734318986147763],
]
_GOLDEN_TOK_SLICE = [
    [
        0.36022193885536236,
        -0.3187577475865118,
        0.008620306732786964,
        -0.04389654769250015,
    ],
    [
        0.35805416412060553,
        -0.31968690054763765,
        0.010109600694666737,
        -0.04425652884247604,
    ],
]
_GOLDEN_EMB_SLICE = [
    [
        0.352016877264224,
        -0.31462917253737493,
        0.01285171950931091,
        -0.04092915060151259,
    ],
    [
        0.35152102838153304,
        -0.3152469418631001,
        0.013206503153894378,
        -0.041118457498140526,
    ],
]
_GOLDEN_XGRAD_NORM = 0.005685891360039552
_GOLDEN_CONV0_GRAD_NORM = 0.009052273217832396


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


def _small_neurolm(**overrides) -> NeuroLM:
    kwargs = dict(
        n_chans=3,
        n_outputs=2,
        n_times=40,
        sfreq=200.0,
        patch_size=20,
        embed_dim=16,
        n_layers=2,
        n_heads=4,
        conv_channels=4,
        conv_groups=2,
        conv_kernel_sizes=(5, 3, 3),
        conv_strides=(4, 1, 1),
        max_channels=140,
        max_time_patches=8,
        drop_prob=0.0,
    )
    kwargs.update(overrides)
    return NeuroLM(**kwargs)


def test_neurolm_reference_golden_parity_and_gradients():
    """Matches unmodified NeuroLM NeuralTransformer in float64 forward, features, and gradients."""
    chs_info = [{"ch_name": "FP1"}, {"ch_name": "CZ"}, {"ch_name": "O2"}]
    model = (
        NeuroLM(
            chs_info=chs_info,
            n_outputs=3,
            n_times=400,
            sfreq=200.0,
            patch_size=200,
            embed_dim=768,
            n_layers=2,
            n_heads=12,
            conv_channels=16,
            bias=False,
            drop_prob=0.0,
        )
        .double()
        .eval()
    )
    _det_fill_(model)
    assert model.channel_indices.tolist() == [0, 41, 82]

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
    assert feats["features"].shape == (2, 6, 768)
    assert feats["embedding"].shape == (2, 768)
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


def test_neurolm_channel_resolution_modes_and_pad_token_exclusion():
    """Verify 10-20/bipolar lookup, EDF affixes, 3D coordinate fallback, and unnamed sequential slots."""
    assert len(NEUROLM_CHANNEL_ORDER) == 139
    assert NEUROLM_CHANNEL_ORDER[0] == "FP1"
    assert NEUROLM_CHANNEL_ORDER[136] == "pad"

    # 1. Case-insensitive names + EDF affixes + bipolar pair
    chs_named = [
        {"ch_name": "eeg fp1-ref"},
        {"ch_name": "EEG Cz-LE"},
        {"ch_name": "fp1-f7"},
    ]
    m_named = _small_neurolm(n_chans=None, chs_info=chs_named)
    assert m_named.channel_indices.tolist() == [0, 41, 120]

    # 2. Unknown label + "pad" label with 3D head coordinates fall back to nearest standard_1005 site
    chs_coords = [
        {
            "ch_name": "SensorCz",
            "kind": "eeg",
            "loc": np.array([0.0, 0.0, 0.12, *[0.0] * 9]),
        },
        {
            "ch_name": "pad",
            "kind": "eeg",
            "loc": np.array([-0.03, 0.09, 0.04, *[0.0] * 9]),
        },
    ]
    m_coords = _small_neurolm(n_chans=None, chs_info=chs_coords)
    assert m_coords.channel_indices.shape == (2,)
    assert 136 not in m_coords.channel_indices.tolist()

    # 3. Unnamed channels without coordinates fall back to sequential [0, 1, 2]
    m_seq = _small_neurolm(n_chans=3, chs_info=None)
    assert m_seq.channel_indices.tolist() == [0, 1, 2]

    # 4. Resolved slot >= max_channels raises ValueError at construction
    with pytest.raises(ValueError, match="exceeds max_channels"):
        _small_neurolm(
            n_chans=None,
            chs_info=[{"ch_name": "O2"}],  # index 82
            max_channels=50,
        )


def test_neurolm_patch_channel_ordering_and_frame_major_stem():
    """Tokens are ordered (patch, channel) and stem flattens (frames, conv_channels)."""
    model = _small_neurolm(n_chans=2, n_times=40, patch_size=20).double().eval()
    x = torch.randn(1, 2, 40, dtype=torch.float64)

    with torch.no_grad():
        # Patch 0 has [ch0_p0, ch1_p0], Patch 1 has [ch0_p1, ch1_p1]
        patches = model.patch_tokenizer(x)
        assert patches.shape == (1, 2, 2, 20)
        torch.testing.assert_close(patches[0, 0, 0], x[0, 0, :20])
        torch.testing.assert_close(patches[0, 0, 1], x[0, 1, :20])
        torch.testing.assert_close(patches[0, 1, 0], x[0, 0, 20:40])
        torch.testing.assert_close(patches[0, 1, 1], x[0, 1, 20:40])

        # Verify _TemporalConv uses permute(0, 2, 3, 1) (frames before conv_channels)
        flat = patches.reshape(1, 4, 20)
        h = flat.unsqueeze(1)
        for stage in model.temporal_conv.stages:
            h = stage(h)
        frame_major = model.temporal_conv.proj(h.permute(0, 2, 3, 1).flatten(2))
        chan_major = model.temporal_conv.proj(h.permute(0, 2, 1, 3).flatten(2))
        assert not torch.allclose(frame_major, chan_major)
        torch.testing.assert_close(model.temporal_conv(flat), frame_major)


def test_neurolm_non_divisible_policies_sfreq_warning_and_headless():
    """on_non_divisible ('crop', 'pad', 'error'), sfreq warning, bias, and headless mode work."""
    with pytest.warns(UserWarning, match="200"):
        crop_model = _small_neurolm(
            n_times=None, sfreq=250.0, on_non_divisible="crop"
        ).eval()

    x_exact = torch.randn(2, 3, 40)
    x_trailing = torch.cat([x_exact, torch.randn(2, 3, 7)], dim=-1)
    with torch.no_grad():
        torch.testing.assert_close(crop_model(x_trailing), crop_model(x_exact))

    pad_model = _small_neurolm(n_times=None, on_non_divisible="pad").eval()
    pad_model.load_state_dict(crop_model.state_dict())
    with torch.no_grad():
        # Short window (< patch_size) succeeds under "pad" and produces 1 patch * 3 chans = 3 tokens
        short_feats = pad_model(torch.randn(2, 3, 9), return_features=True)
        assert short_feats["features"].shape == (2, 3, 16)

    err_model = _small_neurolm(n_times=None, on_non_divisible="error").eval()
    with pytest.raises(ValueError):
        err_model(x_trailing)

    # Runtime max_time_patches overflow in forward when n_times was undeclared
    with pytest.raises(ValueError, match="max_time_patches"):
        crop_model(torch.randn(1, 3, 20 * 9))

    # bias=False omits bias on block LayerNorms and projections; bias=True adds them
    assert crop_model.encoder[0][0].fn[0].bias is None
    assert crop_model.encoder[0][0].fn[1].proj.bias is None
    biased = _small_neurolm(bias=True)
    assert biased.encoder[0][0].fn[0].bias is not None
    assert biased.encoder[0][0].fn[1].proj.bias is not None

    # Headless construction (n_outputs=None) + reset_head + head_init_scale=0
    headless = _small_neurolm(n_outputs=None).eval()
    assert isinstance(headless.final_layer, nn.Identity)
    headless.reset_head(4)
    assert headless(x_exact).shape == (2, 4)

    zero_head = _small_neurolm(head_init_scale=0.0).eval()
    assert torch.count_nonzero(zero_head.final_layer.weight) == 0
    assert torch.count_nonzero(zero_head.final_layer.bias) == 0

    # Isolate pos_drop from encoder dropouts and also test full train-mode dropout
    drop_m = _small_neurolm(drop_prob=0.5).eval()
    drop_m.pos_drop.train()
    torch.manual_seed(1)
    p1 = drop_m(x_exact)
    torch.manual_seed(2)
    p2 = drop_m(x_exact)
    assert not torch.allclose(p1, p2)

    drop_m.train()
    torch.manual_seed(1)
    y1 = drop_m(x_exact)
    torch.manual_seed(2)
    y2 = drop_m(x_exact)
    assert not torch.allclose(y1, y2)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"embed_dim": 18, "n_heads": 4}, "divisible"),
        ({"n_heads": 0}, "invalid n_heads=0"),
        ({"conv_channels": 6, "conv_groups": 4}, "divisible"),
        ({"conv_kernel_sizes": (5, 3), "conv_strides": (4, 1, 1)}, "same length"),
        ({"conv_kernel_sizes": (5, 4, 3)}, "conv_kernel_sizes"),
        ({"n_times": 200, "max_time_patches": 8}, "max_time_patches"),
        ({"n_times": 10, "on_non_divisible": "crop"}, "needs at least 20 time samples"),
        ({"activation": "gelu"}, "nn.Module subclass"),
    ],
)
def test_neurolm_rejects_invalid_configurations(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _small_neurolm(**kwargs)


def test_neurolm_rejects_non_3d_input_and_wrong_channel_count():
    model = _small_neurolm().eval()
    with pytest.raises(ValueError, match="3D input"):
        model(torch.randn(2, 3, 2, 20))
    with pytest.raises(ValueError, match="channels"):
        model(torch.randn(2, 4, 40))
    # Verify depth rescaling factor 1 / sqrt(2 * layer_id) shrunk deeper proj std vs init_std
    big = NeuroLM(
        n_chans=2,
        n_outputs=2,
        n_times=200,
        sfreq=200.0,
        embed_dim=128,
        n_heads=4,
        n_layers=8,
        init_std=0.02,
    )
    std_l1 = float(big.encoder[0][0].fn[1].proj.weight.std().item())
    std_l8 = float(big.encoder[7][0].fn[1].proj.weight.std().item())
    assert std_l8 < std_l1 * (1.0 / math.sqrt(4.0))
