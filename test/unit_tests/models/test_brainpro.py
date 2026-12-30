# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and contract unit tests for :class:`braindecode.models.BrainPro`."""

from __future__ import annotations

import math

import mne
import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import BrainPro


def _small_brainpro(**kwargs) -> BrainPro:
    defaults = dict(
        n_chans=6,
        n_outputs=3,
        n_times=80,
        sfreq=200.0,
        patch_size=40,
        embed_dim=32,
        n_heads=4,
        shared_depth=1,
        branch_depth=1,
        n_process_branches=3,
        n_template_channels=8,
        n_regions=2,
        temporal_kernel_sizes=(3, 5),
        stem_channels=4,
        stem_groups=2,
        stem_stride=4,
        refine_kernel_size=3,
        mlp_ratio=2.0,
        max_time_patches=4,
        drop_prob=0.0,
        attn_drop_prob=0.0,
        drop_path_prob=0.0,
    )
    defaults.update(kwargs)
    return BrainPro(**defaults)


def _montage_chs_info(names: list[str]) -> list[dict]:
    montage = mne.channels.make_standard_montage("colin27_1020")
    info = mne.create_info(names, 200.0, "eeg")
    info.set_montage(montage)
    return list(info["chs"])


def test_forward_shapes_and_return_features():
    torch.manual_seed(0)
    model = _small_brainpro().eval()
    x = torch.randn(2, 6, 80)

    with torch.no_grad():
        logits = model(x)
        feats = model(x, return_features=True)

    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()
    assert feats["cls_token"] is None
    assert feats["features"].shape == (2, 32)
    assert feats["embedding"].shape == (2, 32)
    assert feats["process_weights"].shape == (2, 3)
    torch.testing.assert_close(
        feats["process_weights"].sum(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5
    )
    assert (feats["process_weights"] >= 0.0).all()
    # Readout head applies directly to returned features in eval mode.
    with torch.no_grad():
        torch.testing.assert_close(model.final_layer(feats["features"]), logits)


def test_topographic_retrieval_permutation_invariance_and_coordinate_sensitivity():
    names = ["Fp1", "Fp2", "C3", "Cz", "C4", "O1"]
    chs_orig = _montage_chs_info(names)
    perm = [4, 1, 5, 0, 3, 2]
    chs_perm = [chs_orig[i] for i in perm]

    torch.manual_seed(7)
    m_orig = _small_brainpro(chs_info=chs_orig, n_chans=None).eval()
    m_perm = _small_brainpro(chs_info=chs_perm, n_chans=None).eval()
    m_perm.load_state_dict(m_orig.state_dict(), strict=True)

    x = torch.randn(2, len(names), 80)
    x_perm = x[:, perm, :]

    with torch.no_grad():
        y_orig = m_orig(x)
        y_perm = m_perm(x_perm)
        # Reordering electrodes and coordinates together leaves outputs invariant.
        torch.testing.assert_close(y_orig, y_perm, atol=1e-5, rtol=1e-5)

        # Feeding permuted signal without updating coordinates must change outputs.
        y_mismatch = m_orig(x_perm)
        assert not torch.allclose(y_orig, y_mismatch, atol=1e-4)

        # Changing the topographic retrieval bandwidth changes retrieved outputs.
        y_sharp_before = y_orig.clone()
        m_orig.topo_retriever.log_precision.data.add_(2.5)
        y_sharp_after = m_orig(x)
        assert not torch.allclose(y_sharp_before, y_sharp_after, atol=1e-4)


def test_coordinate_resolution_aliases_bipolar_and_fallback():
    chs_alias = [
        {"ch_name": "EEG T3-REF", "kind": "eeg", "loc": np.zeros(12)},
        {"ch_name": "T4-LE", "kind": "eeg", "loc": np.zeros(12)},
        {"ch_name": "F3-C3", "kind": "eeg", "loc": np.zeros(12)},
        {"ch_name": "UNKNOWN_CH", "kind": "eeg", "loc": np.zeros(12)},
    ]
    chs_canonical = [
        {"ch_name": "T7", "kind": "eeg", "loc": np.zeros(12)},
        {"ch_name": "T8", "kind": "eeg", "loc": np.zeros(12)},
        {"ch_name": "F3-C3", "kind": "eeg", "loc": np.zeros(12)},
        {"ch_name": "UNKNOWN_CH", "kind": "eeg", "loc": np.zeros(12)},
    ]
    m1 = _small_brainpro(chs_info=chs_alias, n_chans=None)
    m2 = _small_brainpro(chs_info=chs_canonical, n_chans=None)
    torch.testing.assert_close(m1.input_coords, m2.input_coords, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        m1.input_coords.norm(dim=-1), torch.ones(4), atol=1e-5, rtol=1e-5
    )


def test_free_channels_and_ch_mask_nan_invariance():
    torch.manual_seed(3)
    model = _small_brainpro(n_chans=5).eval()

    # Dynamic arbitrary channel counts without passing explicit coords.
    with torch.no_grad():
        for c in (3, 5, 9):
            out = model(torch.randn(2, c, 80))
            assert out.shape == (2, 3) and torch.isfinite(out).all()

    # Padded batch with NaN padding matches each unpadded recording alone.
    real_counts = [1, 4, 2]
    max_c = max(real_counts)
    xs = [torch.randn(n_real, 80) for n_real in real_counts]
    coords_list = [torch.randn(n_real, 3) for n_real in real_counts]

    x_pad = torch.full((len(real_counts), max_c, 80), float("nan"))
    c_pad = torch.zeros((len(real_counts), max_c, 3))
    mask = torch.zeros((len(real_counts), max_c), dtype=torch.bool)
    for i, (xi, ci) in enumerate(zip(xs, coords_list)):
        x_pad[i, : len(xi)] = xi
        c_pad[i, : len(ci)] = ci
        mask[i, : len(xi)] = True

    x_pad.requires_grad_(True)
    y_batched = model(x_pad, ch_mask=mask, coords=c_pad)
    y_batched.sum().backward()
    assert torch.equal(x_pad.grad[~mask], torch.zeros_like(x_pad.grad[~mask]))
    assert torch.isfinite(x_pad.grad[mask]).all()

    with torch.no_grad():
        y_alone = torch.cat(
            [model(xi.unsqueeze(0), coords=ci) for xi, ci in zip(xs, coords_list)],
            dim=0,
        )
    torch.testing.assert_close(y_batched.detach(), y_alone, atol=1e-5, rtol=1e-5)


def test_free_time_non_divisible_and_long_window_interpolation():
    torch.manual_seed(11)
    # Non-divisible pad matches explicit zero-padding.
    m_pad = _small_brainpro(n_times=80, patch_size=40, on_non_divisible="pad").eval()
    x_odd = torch.randn(2, 6, 55)
    x_padded = torch.nn.functional.pad(x_odd, (0, 25))
    with torch.no_grad():
        torch.testing.assert_close(m_pad(x_odd), m_pad(x_padded), atol=1e-6, rtol=1e-6)

    # Non-divisible crop matches explicit cropping.
    m_crop = _small_brainpro(n_times=80, patch_size=40, on_non_divisible="crop").eval()
    m_crop.load_state_dict(m_pad.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(
            m_crop(x_odd), m_crop(x_odd[..., :40]), atol=1e-6, rtol=1e-6
        )

    # Longer than max_time_patches * patch_size uses linear interpolation of time_embed.
    x_long = torch.randn(2, 6, 240)  # 6 patches > max_time_patches=4
    with torch.no_grad():
        y_long = m_pad(x_long)
        # Reversing temporal patches must change output (positional encoding active).
        x_rev = x_long.reshape(2, 6, 6, 40).flip(2).reshape(2, 6, 240)
        y_rev = m_pad(x_rev)
    assert y_long.shape == (2, 3) and torch.isfinite(y_long).all()
    assert not torch.allclose(y_long, y_rev, atol=1e-4)


def test_process_routing_branches_shared_encoder_and_fusion_gate():
    torch.manual_seed(19)
    model = _small_brainpro(n_process_branches=3).eval()
    x = torch.randn(2, 6, 80)

    # Explicit scalar and per-sample process_id give exact one-hot routing weights.
    with torch.no_grad():
        f_scalar = model(x, return_features=True, process_id=torch.tensor(1))
        expected_scalar = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        torch.testing.assert_close(f_scalar["process_weights"], expected_scalar)

        pid_batch = torch.tensor([0, 2])
        f_batch = model(x, return_features=True, process_id=pid_batch)
        expected_batch = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        torch.testing.assert_close(f_batch["process_weights"], expected_batch)

        # Branch isolation: perturbing branch 1 affects process_id=1 but NOT process_id=0.
        y_p0_before = model(x, process_id=torch.tensor(0))
        y_p1_before = model(x, process_id=torch.tensor(1))
        y_auto_before = model(x)

        for p in model.process_branches[1].parameters():
            p.data.mul_(3.0).add_(0.25)

        y_p0_after = model(x, process_id=torch.tensor(0))
        y_p1_after = model(x, process_id=torch.tensor(1))
        y_auto_after = model(x)

    torch.testing.assert_close(y_p0_before, y_p0_after, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(y_p1_before, y_p1_after, atol=1e-4)
    assert not torch.allclose(y_auto_before, y_auto_after, atol=1e-4)

    # Shared encoder and fusion gate both contribute actively.
    with torch.no_grad():
        y_ref = model(x)
        saved_shared = [p.data.clone() for p in model.shared_encoder.parameters()]
        for p in model.shared_encoder.parameters():
            p.data.zero_()
        y_no_shared = model(x)
        for p, s in zip(model.shared_encoder.parameters(), saved_shared):
            p.data.copy_(s)
        assert not torch.allclose(y_ref, y_no_shared, atol=1e-4)

        saved_gate_b = model.process_fusion_gate.bias.data.clone()
        model.process_fusion_gate.bias.data.fill_(5.0)
        y_gate_shifted = model(x)
        model.process_fusion_gate.bias.data.copy_(saved_gate_b)
        assert not torch.allclose(y_ref, y_gate_shifted, atol=1e-4)

        # Router temperature sharpens/flattens soft routing weights.
        w_t1 = model(x, return_features=True)["process_weights"]
        model.router_temperature = 0.05
        w_t_low = model(x, return_features=True)["process_weights"]
        assert not torch.allclose(w_t1, w_t_low, atol=1e-4)


def test_spatial_region_compression_and_multiscale_stem_sensitivity():
    torch.manual_seed(23)
    model = _small_brainpro().eval()
    x = torch.randn(2, 6, 80)

    with torch.no_grad():
        y_base = model(x)

        # Spatial template embedding changes outputs.
        saved_se = model.spatial_embed.data.clone()
        model.spatial_embed.data.add_(torch.randn_like(model.spatial_embed))
        assert not torch.allclose(y_base, model(x), atol=1e-4)
        model.spatial_embed.data.copy_(saved_se)

        # Region pooling logits change outputs.
        saved_rl = model.region_logits.data.clone()
        model.region_logits.data.add_(torch.randn_like(model.region_logits) * 2.0)
        assert not torch.allclose(y_base, model(x), atol=1e-4)
        model.region_logits.data.copy_(saved_rl)

        # Region embedding changes outputs.
        saved_re = model.region_embed.data.clone()
        model.region_embed.data.add_(torch.randn_like(model.region_embed))
        assert not torch.allclose(y_base, model(x), atol=1e-4)
        model.region_embed.data.copy_(saved_re)

        # Second multi-scale temporal stem branch contributes actively.
        saved_b1 = [
            p.data.clone() for p in model.temporal_stem.branches[1].parameters()
        ]
        for p in model.temporal_stem.branches[1].parameters():
            p.data.zero_()
        assert not torch.allclose(y_base, model(x), atol=1e-4)
        for p, s in zip(model.temporal_stem.branches[1].parameters(), saved_b1):
            p.data.copy_(s)


def test_dropout_train_vs_eval_and_reset_parameters():
    torch.manual_seed(29)
    model = _small_brainpro(drop_prob=0.5, attn_drop_prob=0.0, drop_path_prob=0.0)
    x = torch.randn(2, 6, 80)

    model.train()
    # pos_drop introduces stochasticity in returned features before head_drop.
    f1 = model(x, return_features=True)["features"]
    f2 = model(x, return_features=True)["features"]
    assert not torch.allclose(f1, f2, atol=1e-5)
    y1 = model(x)
    y2 = model(x)
    assert not torch.allclose(y1, y2, atol=1e-5)

    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(x), atol=0.0, rtol=0.0)

    # Also verify non-zero attn_drop_prob and drop_path_prob run cleanly in train mode.
    model_reg = _small_brainpro(drop_prob=0.2, attn_drop_prob=0.3, drop_path_prob=0.3)
    model_reg.train()
    assert torch.isfinite(model_reg(x)).all()

    # reset_parameters restores topo_retriever.log_precision and redraws embeddings.
    model.topo_retriever.log_precision.data.fill_(9.0)
    old_time = model.time_embed.data.clone()
    model.reset_parameters()
    expected_lp = math.log(1.0 / model.topo_temperature)
    assert model.topo_retriever.log_precision.item() == pytest.approx(expected_lp)
    assert not torch.equal(model.time_embed.data, old_time)


def test_validation_errors():
    with pytest.raises(ValueError, match="activation"):
        _small_brainpro(activation=nn.GELU())
    with pytest.raises(ValueError, match="temporal_kernel_sizes"):
        _small_brainpro(temporal_kernel_sizes=())
    with pytest.raises(ValueError, match="embed_dim"):
        _small_brainpro(embed_dim=30, n_heads=4)
    with pytest.raises(ValueError, match="stem_channels"):
        _small_brainpro(stem_channels=5, stem_groups=2)
    with pytest.raises(ValueError, match="stem_stride"):
        _small_brainpro(patch_size=10, stem_stride=12)
    with pytest.raises(ValueError, match="divisible"):
        _small_brainpro(n_times=55, patch_size=40, on_non_divisible="error")
    with pytest.raises(ValueError, match="patch_size"):
        _small_brainpro(n_times=20, patch_size=40, on_non_divisible="crop")

    model = _small_brainpro().eval()
    with pytest.raises(ValueError, match="3-D"):
        model(torch.randn(6, 80))
    with pytest.raises(ValueError, match="coords"):
        model(torch.randn(2, 6, 80), coords=torch.randn(5, 3))
    with pytest.raises(ValueError, match="process_id"):
        model(torch.randn(2, 6, 80), process_id=torch.tensor([0, 1, 2]))
    with pytest.raises(ValueError, match="process_id"):
        model(torch.randn(2, 6, 80), process_id=torch.tensor([0, 9]))
