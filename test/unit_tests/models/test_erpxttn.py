# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD-3
"""Unit tests for ERPXTTN."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import ERPXTTN


def _synthetic_erp_dataset(
    n_per_class: int = 24,
    n_chans: int = 3,
    n_times: int = 206,
    sfreq: float = 256.0,
    seed: int = 7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetic two-class ERP epochs with four distinct deflections."""
    rng = np.random.default_rng(seed)
    x = (
        rng.standard_normal((2 * n_per_class, n_chans, n_times)).astype(np.float32)
        * 0.25
    )
    t_ms = np.arange(n_times, dtype=np.float32) / sfreq * 1000.0
    wave = (
        1.4 * np.exp(-0.5 * ((t_ms - 120.0) / 18.0) ** 2)
        - 1.9 * np.exp(-0.5 * ((t_ms - 260.0) / 22.0) ** 2)
        + 2.5 * np.exp(-0.5 * ((t_ms - 430.0) / 28.0) ** 2)
        - 1.2 * np.exp(-0.5 * ((t_ms - 630.0) / 24.0) ** 2)
    )
    x[:n_per_class, 1, :] += wave
    if n_chans > 1:
        x[:n_per_class, 0, :] += 0.6 * wave
    if n_chans > 2:
        x[:n_per_class, 2, :] += 0.9 * wave
    y = np.concatenate([np.ones(n_per_class), np.zeros(n_per_class)]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def _midline_chs_info() -> list[dict]:
    return [{"ch_name": name, "kind": "eeg"} for name in ("Fz", "Cz", "Pz")]


def test_erpxttn_prototypes_forward_and_grounded_readout():
    """Prototype fitting, grounded readout identity, and multiclass output shapes."""
    torch.manual_seed(0)
    x_tr, y_tr = _synthetic_erp_dataset()
    model = ERPXTTN(
        n_outputs=1,
        n_chans=3,
        chs_info=_midline_chs_info(),
        n_times=206,
        sfreq=256.0,
        drop_prob=0.0,
    ).eval()

    # Initial binary readout scale matches match_scale_init with zero bias.
    assert model.detect_ch == 1
    assert model.final_layer.weight.item() == pytest.approx(10.0)
    assert model.final_layer.bias.item() == pytest.approx(0.0)

    model.set_prototypes(x_tr, y_tr)
    assert model.K == 4
    assert len(model.detected_windows_ms) == 4
    assert (model.proto_w > 0).all()

    x_eval = x_tr[:4]
    with torch.no_grad():
        logits = model(x_eval)
        feats = model(x_eval, return_features=True)

    assert logits.shape == (4, 1)
    assert feats["features"].shape == (4, 1)
    assert feats["embedding"].shape == (4, model.embed_dim)
    assert feats["cls_token"] is None
    assert feats["attention"].shape == (4, model.max_peaks, model.K)
    assert feats["match"].shape == (4, model.max_peaks, model.K)
    assert feats["mask"].shape == (4, model.max_peaks)
    assert feats["center"].shape == (4, model.max_peaks)
    assert feats["bounds"].shape == (4, model.max_peaks, 2)
    assert feats["mask"].any()
    assert feats["match"].abs().max().item() > 0.05

    # Grounded bilinear identity: routing_score = sum_{p,k}(a * m * mask) / n_valid.
    mask_f = feats["mask"].float()
    expected_score = (
        ((feats["attention"] * feats["match"]) * mask_f.unsqueeze(-1)).sum(dim=(1, 2))
        / mask_f.sum(dim=1).clamp_min(1.0)
    ).unsqueeze(-1)
    torch.testing.assert_close(feats["features"], expected_score, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        logits, model.final_layer(expected_score), atol=1e-6, rtol=1e-6
    )

    # Attention rows sum to 1 across prototypes.
    torch.testing.assert_close(
        feats["attention"].sum(dim=-1),
        torch.ones(4, model.max_peaks),
        atol=1e-6,
        rtol=1e-6,
    )

    # Multiclass head initialization breaks symmetry across output classes.
    multi = ERPXTTN(n_outputs=3, n_chans=3, n_times=206, sfreq=256.0).eval()
    assert multi(x_eval).shape == (4, 3)
    assert (
        multi.final_layer.weight[0, 0]
        < multi.final_layer.weight[1, 0]
        < multi.final_layer.weight[2, 0]
    )


def test_erpxttn_positional_self_attn_activation_and_clamp_causal():
    """Perturbing pos_embed, peak_mixer, activation, score_clamp, and whitener changes outputs."""
    torch.manual_seed(1)
    x_tr, y_tr = _synthetic_erp_dataset()
    x_eval = x_tr[:3]

    base = ERPXTTN(
        n_outputs=1,
        n_chans=3,
        chs_info=_midline_chs_info(),
        n_times=206,
        sfreq=256.0,
        drop_prob=0.0,
        use_self_attn=True,
    ).eval()
    base.set_prototypes(x_tr, y_tr)
    with torch.no_grad():
        base_out = base(x_eval)
        base_feats = base(x_eval, return_features=True)

    # 1. Non-constant perturbation to pos_embed (avoiding LayerNorm constant-shift invariance).
    # Checking embedding isolates _interp_pos(center) independently of proto_patch_idx keys.
    pos_model = ERPXTTN.from_config(base.get_config()).eval()
    pos_model.load_state_dict(base.state_dict())
    with torch.no_grad():
        ramp = torch.linspace(-1.0, 1.0, pos_model.embed_dim).unsqueeze(0)
        grid_scale = torch.linspace(0.5, 2.0, pos_model.n_grid).unsqueeze(1)
        pos_model.pos_embed.add_(ramp * grid_scale)
        pos_feats = pos_model(x_eval, return_features=True)
    assert not torch.allclose(
        pos_feats["embedding"], base_feats["embedding"], atol=1e-4
    )
    assert not torch.allclose(
        pos_feats["attention"], base_feats["attention"], atol=1e-4
    )

    # 2. Disabling peak_mixer removes self-attention parameters and changes routing.
    nosa = ERPXTTN(
        n_outputs=1,
        n_chans=3,
        chs_info=_midline_chs_info(),
        n_times=206,
        sfreq=256.0,
        drop_prob=0.0,
        use_self_attn=False,
    ).eval()
    assert nosa.peak_mixer is None
    sd = {k: v for k, v in base.state_dict().items() if not k.startswith("peak_mixer.")}
    nosa.load_state_dict(sd, strict=True)
    with torch.no_grad():
        nosa_out = nosa(x_eval)
    assert not torch.allclose(nosa_out, base_out, atol=1e-4)

    # 3. Non-identity activation alters projected embeddings and logits.
    gelu_model = ERPXTTN(
        n_outputs=1,
        n_chans=3,
        chs_info=_midline_chs_info(),
        n_times=206,
        sfreq=256.0,
        drop_prob=0.0,
        activation=nn.GELU,
    ).eval()
    gelu_model.load_state_dict(base.state_dict(), strict=True)
    with torch.no_grad():
        gelu_out = gelu_model(x_eval)
        gelu_feats = gelu_model(x_eval, return_features=True)
    assert not torch.allclose(
        gelu_feats["embedding"], base_feats["embedding"], atol=1e-4
    )
    assert not torch.allclose(gelu_out, base_out, atol=1e-4)

    # 4. Score clamp bounds extreme QK logits before softmax.
    tight = ERPXTTN(
        n_outputs=1,
        n_chans=3,
        chs_info=_midline_chs_info(),
        n_times=206,
        sfreq=256.0,
        drop_prob=0.0,
        score_clamp=0.25,
    ).eval()
    tight.load_state_dict(base.state_dict(), strict=True)
    with torch.no_grad():
        tight.router.w_q.weight.mul_(50.0)
        base_hi = ERPXTTN.from_config(base.get_config()).eval()
        base_hi.load_state_dict(base.state_dict(), strict=True)
        base_hi.router.w_q.weight.mul_(50.0)
        a_tight = tight(x_eval, return_features=True)["attention"]
        a_wide = base_hi(x_eval, return_features=True)["attention"]
    # With scores clamped to [-0.25, 0.25], max attention prob is strictly < 0.9.
    assert a_tight.max().item() < 0.85
    assert a_wide.max().item() > a_tight.max().item() + 0.1

    # 5. Grounded match responds causally to prototype whitener / template changes.
    flipped = ERPXTTN.from_config(base.get_config()).eval()
    flipped.load_state_dict(base.state_dict(), strict=True)
    with torch.no_grad():
        flipped.proto_white.neg_()
        flipped_out = flipped(x_eval)
    torch.testing.assert_close(flipped_out, -base_out, atol=1e-5, rtol=1e-5)


def test_erpxttn_silent_trial_gradients_and_peak_sensitivity():
    """Silent trials yield finite gradients; peak_prominence and detection_channel steer peaks."""
    torch.manual_seed(2)
    x_tr, y_tr = _synthetic_erp_dataset()
    model = ERPXTTN(
        n_outputs=2,
        n_chans=3,
        chs_info=_midline_chs_info(),
        n_times=206,
        sfreq=256.0,
        drop_prob=0.0,
    )
    model.set_prototypes(x_tr, y_tr)

    # Batch with one real trial and one completely silent (all-zero) trial in train mode.
    x_batch = x_tr[:2].clone()
    x_batch[0].zero_()
    model.train()
    out = model(x_batch)
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
    assert model.patch_proj.weight.grad.abs().max().item() > 0.0
    assert model.router.w_q.weight.grad.abs().max().item() > 0.0
    assert model.peak_mixer.w_q.weight.grad.abs().max().item() > 0.0

    # Higher peak_prominence filters out weaker trial deflections.
    low_p = ERPXTTN(
        n_outputs=2, n_chans=3, n_times=206, sfreq=256.0, peak_prominence=0.01
    ).eval()
    high_p = ERPXTTN(
        n_outputs=2, n_chans=3, n_times=206, sfreq=256.0, peak_prominence=5.0
    ).eval()
    with torch.no_grad():
        m_low = low_p(x_tr[:3], return_features=True)["mask"]
        m_high = high_p(x_tr[:3], return_features=True)["mask"]
    assert m_low.sum().item() > m_high.sum().item()

    # Detection channel selection by name changes detected peaks when channels differ.
    x_diff = torch.zeros(2, 3, 206)
    t_ms = torch.arange(206, dtype=torch.float32) / 256.0 * 1000.0
    x_diff[:, 0, :] = 2.0 * torch.exp(-0.5 * ((t_ms - 200.0) / 20.0) ** 2)
    x_diff[:, 2, :] = 2.0 * torch.exp(-0.5 * ((t_ms - 550.0) / 20.0) ** 2)
    m_fz = ERPXTTN(
        n_outputs=2,
        n_chans=3,
        chs_info=_midline_chs_info(),
        n_times=206,
        sfreq=256.0,
        detection_channel="Fz",
    ).eval()
    m_pz = ERPXTTN(
        n_outputs=2,
        n_chans=3,
        chs_info=_midline_chs_info(),
        n_times=206,
        sfreq=256.0,
        detection_channel="Pz",
    ).eval()
    assert m_fz.detect_ch == 0 and m_pz.detect_ch == 2
    with torch.no_grad():
        c_fz = m_fz(x_diff, return_features=True)["center"]
        c_pz = m_pz(x_diff, return_features=True)["center"]
    assert not torch.equal(c_fz, c_pz)


def test_erpxttn_matched_filter_decomposition_and_dynamic_k():
    """compute_mf_channel sums exactly to compute_mf, and K resizes when fewer peaks exist."""
    x_tr, y_tr = _synthetic_erp_dataset()
    model = ERPXTTN(
        n_outputs=1, n_chans=3, chs_info=_midline_chs_info(), n_times=206, sfreq=256.0
    ).eval()
    model.set_prototypes(x_tr, y_tr)

    x_eval = x_tr[:5]
    mf = model.compute_mf(x_eval)
    mfc, ctr = model.compute_mf_channel(x_eval)
    assert mf.shape == (5, model.K)
    assert mfc.shape == (5, model.K, 3)
    assert ctr.shape == (5, model.K, 3)
    torch.testing.assert_close(mfc.sum(dim=2), mf, atol=1e-5, rtol=1e-5)

    # Verify bipolar contrast (ch0 - ch1) formula directly for prototype 0.
    s, e = int(model.mf_window[0, 0].item()), int(model.mf_window[0, 1].item())
    tk = model.mf_template[0, :, s:e]
    expected_c01 = (
        (x_eval[:, 0, s:e] - x_eval[:, 1, s:e]) * (tk[0] - tk[1]).unsqueeze(0)
    ).sum(dim=1) / model.mf_template_norm[0]
    torch.testing.assert_close(ctr[:, 0, 0], expected_c01, atol=1e-5, rtol=1e-5)

    # Dynamic K shrinkage: single-bump difference wave yields K < max_k.
    rng = np.random.default_rng(99)
    x_one = rng.standard_normal((40, 3, 206)).astype(np.float32) * 0.05
    t_ms = np.arange(206, dtype=np.float32) / 256.0 * 1000.0
    x_one[:20, 1, :] += 3.0 * np.exp(-0.5 * ((t_ms - 350.0) / 25.0) ** 2)
    y_one = np.concatenate([np.ones(20), np.zeros(20)]).astype(np.int64)
    model_shrink = ERPXTTN(
        n_outputs=1, n_chans=3, n_times=206, sfreq=256.0, max_k=4, peak_prominence=0.5
    ).eval()
    model_shrink.set_prototypes(torch.from_numpy(x_one), torch.from_numpy(y_one))
    assert 1 <= model_shrink.K < 4
    assert model_shrink.proto_seg.shape[0] == model_shrink.K
    assert model_shrink(torch.from_numpy(x_one[:2])).shape == (2, 1)


def test_erpxttn_config_roundtrip_after_set_prototypes():
    """Config + state_dict reload reproduces outputs exactly after prototype fitting."""
    torch.manual_seed(3)
    x_tr, y_tr = _synthetic_erp_dataset()
    model = ERPXTTN(
        n_outputs=2, n_chans=3, chs_info=_midline_chs_info(), n_times=206, sfreq=256.0
    ).eval()
    model.set_prototypes(x_tr, y_tr)

    rebuilt = ERPXTTN.from_config(model.get_config()).eval()
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(
            rebuilt(x_tr[:4]), model(x_tr[:4]), atol=0.0, rtol=0.0
        )


def test_erpxttn_validation_errors():
    """Invalid hyperparameters, input shapes, and degenerate training sets raise clear errors."""
    with pytest.raises(ValueError, match="n_heads"):
        ERPXTTN(n_outputs=2, n_chans=3, n_times=206, sfreq=256.0, n_heads=0)
    with pytest.raises(ValueError, match="divisible"):
        ERPXTTN(
            n_outputs=2, n_chans=3, n_times=206, sfreq=256.0, embed_dim=64, n_heads=5
        )
    with pytest.raises(ValueError, match="min_window_ms"):
        ERPXTTN(
            n_outputs=2,
            n_chans=3,
            n_times=206,
            sfreq=256.0,
            min_window_ms=250.0,
            max_window_ms=100.0,
        )
    with pytest.raises(ValueError, match="n_times"):
        ERPXTTN(n_outputs=2, n_chans=3, n_times=8, sfreq=256.0, trial_smooth_sigma=3.0)
    with pytest.raises(ValueError, match="activation"):
        ERPXTTN(
            n_outputs=2,
            n_chans=3,
            n_times=206,
            sfreq=256.0,
            activation=nn.ReLU(),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="detection_channel"):
        ERPXTTN(n_outputs=2, n_chans=3, n_times=206, sfreq=256.0, detection_channel="")

    model = ERPXTTN(n_outputs=2, n_chans=3, n_times=206, sfreq=256.0).eval()
    with pytest.raises(ValueError, match="3-D"):
        model.forward(torch.randn(3, 206))
    with pytest.raises(ValueError, match="channels"):
        model(torch.randn(2, 4, 206))
    with pytest.raises(ValueError, match="time samples"):
        model.forward(torch.randn(2, 3, 100))

    with pytest.raises(ValueError, match="X_train"):
        model.set_prototypes(torch.randn(4, 2, 206), torch.tensor([0, 0, 1, 1]))
    with pytest.raises(ValueError, match="y_train"):
        model.set_prototypes(torch.randn(4, 3, 206), torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="class 1 and class 0"):
        model.set_prototypes(torch.randn(4, 3, 206), torch.zeros(4, dtype=torch.long))
    with pytest.raises(RuntimeError, match="no peaks"):
        model.set_prototypes(
            torch.zeros(4, 3, 206), torch.tensor([0, 0, 1, 1], dtype=torch.long)
        )
