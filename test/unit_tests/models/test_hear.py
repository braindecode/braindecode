# Authors: Braindecode developers
#
# License: BSD-3-Clause
"""Unit tests for HEAR coordinate resolution, spatial-bias attention, and pooling."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import HEAR


def _small_hear_kwargs(**overrides):
    # patch_size=16, stem_kernel_size=3, stem_stride=4 -> n_frames = (16+2-3)//4 + 1 = 4.
    # conv_channels=4 -> embed_dim = 16, num_heads=2 -> head_dim = 8.
    base = dict(
        n_chans=3,
        n_outputs=2,
        n_times=32,
        sfreq=200.0,
        patch_size=16,
        conv_channels=4,
        conv_groups=2,
        stem_kernel_size=3,
        stem_stride=4,
        refine_kernel_size=3,
        depth=2,
        num_heads=2,
        mlp_ratio=2.0,
        spatial_embed_hidden_dim=8,
        spatial_bias_hidden_dim=8,
        head_expansion=2,
        drop_prob=0.0,
        drop_path_prob=0.0,
    )
    base.update(overrides)
    return base


def test_hear_construction_and_input_validation():
    # Activation parameters must be nn.Module classes.
    for key in ("activation", "spatial_activation", "head_activation"):
        with pytest.raises(ValueError, match=f"{key} must be an nn.Module class"):
            HEAR(**_small_hear_kwargs(**{key: nn.GELU()}))

    # conv_channels must be divisible by conv_groups; derived embed_dim by num_heads.
    with pytest.raises(ValueError, match="divisible"):
        HEAR(**_small_hear_kwargs(conv_channels=6, conv_groups=4))
    with pytest.raises(ValueError, match="divisible"):
        HEAR(**_small_hear_kwargs(num_heads=3))

    # Nominal patch count cannot exceed max_time_patches, and runtime forward checks it too.
    with pytest.raises(ValueError, match="max_time_patches"):
        HEAR(**_small_hear_kwargs(n_times=64, patch_size=16, max_time_patches=3))
    bounded = HEAR(
        **_small_hear_kwargs(n_times=32, patch_size=16, max_time_patches=2)
    ).eval()
    with pytest.raises(ValueError, match="max_time_patches"):
        bounded(torch.randn(1, 3, 48))

    # on_non_divisible='error' rejects untiled lengths; 'crop' requires >= patch_size.
    with pytest.raises(ValueError, match="divisible"):
        HEAR(**_small_hear_kwargs(n_times=20, patch_size=16, on_non_divisible="error"))
    with pytest.raises(ValueError, match="at least"):
        HEAR(**_small_hear_kwargs(n_times=12, patch_size=16, on_non_divisible="crop"))

    # Coordinate resolution errors: unknown standard_1020 name, unknown heterogeneous
    # channel with zero loc, and >108 fallback channels without chs_info.
    bad_chs = [{"ch_name": "UNKNOWN_XYZ", "kind": "eeg", "loc": np.zeros(12)}]
    with pytest.raises(ValueError, match="standard_1020"):
        HEAR(
            **_small_hear_kwargs(
                n_chans=None, chs_info=bad_chs, channel_mode="standard_1020"
            )
        )
    with pytest.raises(ValueError, match="heterogeneous"):
        HEAR(
            **_small_hear_kwargs(
                n_chans=None, chs_info=bad_chs, channel_mode="heterogeneous"
            )
        )
    with pytest.raises(ValueError, match="108"):
        HEAR(**_small_hear_kwargs(n_chans=109))

    # Bipolar channel label resolves via first endpoint in standard_1020 mode.
    bipolar_chs = [
        {"ch_name": "EEG:Fp1-F7", "kind": "eeg", "loc": np.zeros(12)},
        {"ch_name": "EEG:C3-P3", "kind": "eeg", "loc": np.zeros(12)},
    ]
    bipolar_model = HEAR(
        **_small_hear_kwargs(
            n_chans=None, chs_info=bipolar_chs, channel_mode="standard_1020"
        )
    ).eval()
    with torch.no_grad():
        assert bipolar_model(torch.randn(2, 2, 32)).shape == (2, 2)

    # Direct forward rejects non-3D inputs and wrong channel count.
    with pytest.raises(ValueError, match="3D"):
        bipolar_model.forward(torch.randn(2, 1, 2, 32))
    with pytest.raises(ValueError, match="channels"):
        bipolar_model(torch.randn(2, 3, 32))


def test_hear_coordinate_branches_and_time_embedding_sensitivity():
    """Verify both spatial_encoder (abs_pos_emb) and spatial_bias_mlp + elec_mha
    (rel_pos_bias) independently respond to 3-D coordinates, and time_embed affects tokens."""
    chs_a = [
        {
            "ch_name": "C3",
            "kind": "eeg",
            "loc": np.array([-0.06, 0.00, 0.06, *([0.0] * 9)]),
        },
        {
            "ch_name": "Cz",
            "kind": "eeg",
            "loc": np.array([0.00, 0.00, 0.10, *([0.0] * 9)]),
        },
        {
            "ch_name": "C4",
            "kind": "eeg",
            "loc": np.array([0.06, 0.00, 0.06, *([0.0] * 9)]),
        },
    ]
    chs_b = [
        {
            "ch_name": "C3",
            "kind": "eeg",
            "loc": np.array([0.08, -0.07, -0.02, *([0.0] * 9)]),
        },
        {
            "ch_name": "Cz",
            "kind": "eeg",
            "loc": np.array([-0.05, 0.09, 0.01, *([0.0] * 9)]),
        },
        {
            "ch_name": "C4",
            "kind": "eeg",
            "loc": np.array([0.01, -0.09, 0.04, *([0.0] * 9)]),
        },
    ]
    x = torch.randn(2, 3, 32, dtype=torch.float64)

    # 1. Absolute coordinate branch only (use_abs_pos_emb=True, use_rel_pos_bias=False)
    torch.manual_seed(0)
    abs_a = (
        HEAR(
            **_small_hear_kwargs(
                n_chans=None,
                chs_info=chs_a,
                use_abs_pos_emb=True,
                use_rel_pos_bias=False,
            )
        )
        .double()
        .eval()
    )
    abs_b = (
        HEAR(
            **_small_hear_kwargs(
                n_chans=None,
                chs_info=chs_b,
                use_abs_pos_emb=True,
                use_rel_pos_bias=False,
            )
        )
        .double()
        .eval()
    )
    abs_b.load_state_dict(abs_a.state_dict(), strict=True)
    with torch.no_grad():
        assert not torch.allclose(abs_a(x), abs_b(x))

    # 2. Pairwise relative spatial bias branch only (use_abs_pos_emb=False, use_rel_pos_bias=True)
    torch.manual_seed(1)
    rel_a = (
        HEAR(
            **_small_hear_kwargs(
                n_chans=None,
                chs_info=chs_a,
                use_abs_pos_emb=False,
                use_rel_pos_bias=True,
            )
        )
        .double()
        .eval()
    )
    rel_b = (
        HEAR(
            **_small_hear_kwargs(
                n_chans=None,
                chs_info=chs_b,
                use_abs_pos_emb=False,
                use_rel_pos_bias=True,
            )
        )
        .double()
        .eval()
    )
    rel_b.load_state_dict(rel_a.state_dict(), strict=True)
    with torch.no_grad():
        # Set larger spatial_bias_mlp weights so pairwise differences strongly modulate attention
        for p in rel_a.spatial_bias_mlp.parameters():
            p.mul_(20.0)
        rel_b.load_state_dict(rel_a.state_dict(), strict=True)
        feat_rel_a = rel_a(x, return_features=True)["features"]
        feat_rel_b = rel_b(x, return_features=True)["features"]
        assert not torch.allclose(feat_rel_a, feat_rel_b, atol=1e-5, rtol=1e-5)
        assert not torch.equal(rel_a(x), rel_b(x))

        # Also verify time_embed and elec_mha contribute to forward features
        rel_zero_time = (
            HEAR(
                **_small_hear_kwargs(
                    n_chans=None,
                    chs_info=chs_a,
                    use_abs_pos_emb=False,
                    use_rel_pos_bias=True,
                )
            )
            .double()
            .eval()
        )
        rel_zero_time.load_state_dict(rel_a.state_dict(), strict=True)
        rel_zero_time.time_embed.fill_(1.5)
        assert not torch.allclose(
            feat_rel_a,
            rel_zero_time(x, return_features=True)["features"],
            atol=1e-5,
            rtol=1e-5,
        )


def test_hear_stem_block_pooling_and_reset_parameters():
    """Check _TemporalConvStem frame-major ordering, layer-scale / QK-norm / pooling modes,
    pad-vs-crop behaviour, and reset_parameters restoration."""
    torch.manual_seed(3)
    model = HEAR(**_small_hear_kwargs(depth=1, use_mean_pooling=True)).double().eval()
    x = torch.randn(2, 3, 32, dtype=torch.float64)

    # Verify _TemporalConvStem matches explicit Conv2d + GroupNorm + (T, C) flattening
    patches = x.reshape(2, 3, 2, 16)
    stacked = patches.reshape(2, 1, 6, 16)
    stem = model.patch_embed
    h = F.gelu(
        F.group_norm(
            F.conv2d(
                stacked,
                stem.conv1.weight,
                stem.conv1.bias,
                stride=(1, 4),
                padding=(0, 1),
            ),
            2,
            stem.norm1.weight,
            stem.norm1.bias,
            1e-5,
        )
    )
    h = F.gelu(
        F.group_norm(
            F.conv2d(h, stem.conv2.weight, stem.conv2.bias, padding=(0, 1)),
            2,
            stem.norm2.weight,
            stem.norm2.bias,
            1e-5,
        )
    )
    h = F.gelu(
        F.group_norm(
            F.conv2d(h, stem.conv3.weight, stem.conv3.bias, padding=(0, 1)),
            2,
            stem.norm3.weight,
            stem.norm3.bias,
            1e-5,
        )
    )
    expected_stem = h.permute(0, 2, 3, 1).flatten(2)
    with torch.no_grad():
        torch.testing.assert_close(stem(patches), expected_stem, atol=1e-13, rtol=1e-13)

        # Verify return_features mean-pooled fc_norm consistency with final_layer(head_mlp(features))
        feats = model(x, return_features=True)
        assert feats["features"].shape == (2, 16)
        assert feats["cls_token"].shape == (2, 16)
        assert feats["tokens"].shape == (2, 6, 16)
        expected_pooled = model.fc_norm(feats["tokens"].mean(dim=1))
        torch.testing.assert_close(
            feats["features"], expected_pooled, atol=1e-13, rtol=1e-13
        )
        torch.testing.assert_close(
            model(x),
            model.final_layer(model.head_mlp(feats["features"])),
            atol=1e-13,
            rtol=1e-13,
        )

        # Verify gamma_1 and gamma_2 independently modulate the attention and FFN branches
        blk = model.blocks[0]
        y_orig = model(x)
        g1_saved = blk.gamma_1.clone()
        blk.gamma_1.zero_()
        y_no_attn = model(x)
        blk.gamma_1.copy_(g1_saved)
        g2_saved = blk.gamma_2.clone()
        blk.gamma_2.zero_()
        y_no_mlp = model(x)
        blk.gamma_2.copy_(g2_saved)
        assert not torch.allclose(y_orig, y_no_attn)
        assert not torch.allclose(y_orig, y_no_mlp)

    # Verify CLS pooling mode (use_mean_pooling=False) and linear-only head (head_expansion=0)
    cls_model = (
        HEAR(**_small_hear_kwargs(depth=1, use_mean_pooling=False, head_expansion=0))
        .double()
        .eval()
    )
    with torch.no_grad():
        cls_feats = cls_model(x, return_features=True)
        assert torch.equal(cls_feats["features"], cls_feats["cls_token"])
        assert torch.equal(cls_model(x), cls_model.final_layer(cls_feats["features"]))

    # Verify pad vs crop on untiled length 40 (patch_size=16 -> 3 patches vs 2 patches)
    x_odd = torch.randn(2, 3, 40, dtype=torch.float64)
    pad_m = (
        HEAR(**_small_hear_kwargs(n_times=32, on_non_divisible="pad")).double().eval()
    )
    crop_m = (
        HEAR(**_small_hear_kwargs(n_times=32, on_non_divisible="crop")).double().eval()
    )
    crop_m.load_state_dict(pad_m.state_dict(), strict=True)
    with torch.no_grad():
        assert pad_m(x_odd, return_features=True)["tokens"].shape == (2, 9, 16)
        assert crop_m(x_odd, return_features=True)["tokens"].shape == (2, 6, 16)
        torch.testing.assert_close(
            crop_m(x_odd), crop_m(x_odd[..., :32]), atol=0.0, rtol=0.0
        )

    # Verify reset_parameters restores gamma_1, gamma_2, q_bias, and v_bias
    with torch.no_grad():
        pad_m.blocks[0].gamma_1.fill_(99.0)
        pad_m.blocks[0].gamma_2.fill_(-42.0)
        pad_m.blocks[0].attn.q_bias.fill_(7.0)
        pad_m.blocks[0].attn.v_bias.fill_(-7.0)
    pad_m.reset_parameters()
    assert torch.allclose(
        pad_m.blocks[0].gamma_1, torch.full_like(pad_m.blocks[0].gamma_1, 0.1)
    )
    assert torch.allclose(
        pad_m.blocks[0].gamma_2, torch.full_like(pad_m.blocks[0].gamma_2, 0.1)
    )
    assert torch.count_nonzero(pad_m.blocks[0].attn.q_bias) == 0
    assert torch.count_nonzero(pad_m.blocks[0].attn.v_bias) == 0
