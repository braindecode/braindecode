# Authors: Braindecode developers
#
# License: BSD (3-clause)
"""Behavioral and float64 reference-parity tests for :class:`braindecode.models.ViTHGR`."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import ViTHGR

# Golden float64 logits and input-gradient norm produced by unmodified
# ``VisionTransformer`` from Montazerin et al. (2022/2023, ``ViT-EMG/models.py``)
# on the 32-channel (4 x 8 grid), 32-sample deterministic setup below
# (0.0 max forward, cls_token, and x.grad difference).
_GOLDEN_VITHGR_LOGITS = [
    [
        0.2658220848947903,
        -0.029546453964334626,
        -0.011396621183566588,
        -0.15341088610164844,
        -0.06426427378631572,
        0.3314771910032579,
        -0.0740033850882051,
    ],
    [
        0.26582187021629156,
        -0.029546721910006873,
        -0.01139650859922639,
        -0.1534105752584612,
        -0.06426426793144624,
        0.33147688239092576,
        -0.07400350853227136,
    ],
]
_GOLDEN_VITHGR_GRAD_NORM = 0.00050207466617634


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, (_, param) in enumerate(module.named_parameters()):
            vals = (
                torch.sin(
                    torch.arange(1, param.numel() + 1, dtype=torch.float64)
                    * (0.17 + 0.07 * idx)
                )
                * 0.15
            )
            param.copy_(vals.reshape_as(param))


def _small_vithgr(**overrides) -> ViTHGR:
    kwargs = dict(
        n_chans=32,
        n_outputs=7,
        n_times=32,
        grid_rows=4,
        time_patch_size=8,
        spatial_patch_size=8,
        embed_dim=16,
        depth=2,
        n_heads=4,
        mlp_ratio=1.5,
        qkv_bias=True,
        drop_prob=0.0,
        attn_drop_prob=0.0,
    )
    kwargs.update(overrides)
    return ViTHGR(**kwargs)


def test_vithgr_reference_float64_forward_cls_and_gradient_parity():
    """Bitwise float64 forward, cls_token, and backward parity against ViT-EMG."""
    model = _small_vithgr().double().eval()
    _det_fill_(model)

    x = (
        (torch.cos(torch.arange(1, 2 * 32 * 32 + 1, dtype=torch.float64) * 0.19) * 0.5)
        .reshape(2, 32, 32)
        .requires_grad_(True)
    )
    logits = model(x)
    weights = torch.arange(1, logits.numel() + 1, dtype=torch.float64).reshape_as(
        logits
    )
    (logits * weights).sum().backward()

    torch.testing.assert_close(
        logits,
        torch.tensor(_GOLDEN_VITHGR_LOGITS, dtype=torch.float64),
        atol=1e-13,
        rtol=1e-13,
    )
    assert x.grad is not None
    assert abs(float(x.grad.norm().item()) - _GOLDEN_VITHGR_GRAD_NORM) <= 1e-15

    with torch.no_grad():
        feats = model(x.detach(), return_features=True)
    assert feats["features"].shape == (2, 4, 16)
    assert feats["embedding"].shape == (2, 16)
    assert feats["cls_token"] is not None
    assert torch.equal(feats["embedding"], feats["cls_token"])
    torch.testing.assert_close(
        model.final_layer(feats["cls_token"]),
        logits.detach(),
        atol=1e-13,
        rtol=1e-13,
    )


def test_vithgr_canonical_128ch_grid_and_arbitrary_channel_fallbacks():
    """Resolves 128-ch HD-sEMG to 8x16 with 16 patches, and handles non-16-divisible n_chans."""
    hd = ViTHGR(n_chans=128, n_outputs=66, n_times=128).eval()
    assert hd.resolved_grid_rows == 8
    assert hd.resolved_grid_cols == 16
    assert hd.resolved_spatial_patch == 16
    assert hd.n_patches == 16
    with torch.no_grad():
        assert hd(torch.randn(2, 128, 128)).shape == (2, 66)

    # Non-multiple of 16 falls back to 1 x C grid; explicit 2D spatial patching works
    non16 = ViTHGR(n_chans=22, n_outputs=4, n_times=24, time_patch_size=8).eval()
    assert non16.resolved_grid_rows == 1
    assert non16.resolved_grid_cols == 22
    assert non16.n_patches == 3
    with torch.no_grad():
        assert non16(torch.randn(2, 22, 24)).shape == (2, 4)

    grid_2d = _small_vithgr(spatial_patch_size=4).eval()
    assert grid_2d.n_patches == 8  # (32 // 8) * (8 // 4)
    with torch.no_grad():
        assert grid_2d(torch.randn(2, 32, 32)).shape == (2, 7)


def test_vithgr_positional_sensitivity_dropouts_reset_and_validation():
    """Positional embeddings break temporal patch permutation invariance; dropouts & checks work."""
    torch.manual_seed(3)
    model = _small_vithgr().double().eval()
    x = torch.randn(1, 32, 32, dtype=torch.float64)
    # Permute the 4 temporal patch segments of length 8
    x_perm = x.reshape(1, 32, 4, 8)[:, :, [2, 0, 3, 1], :].reshape(1, 32, 32)
    with torch.no_grad():
        y_orig = model(x)
        y_perm = model(x_perm)
        assert not torch.allclose(y_orig, y_perm)
        # Zeroing pos_embed makes CLS readout invariant to temporal patch order!
        model.pos_embed.zero_()
        torch.testing.assert_close(model(x), model(x_perm), atol=1e-13, rtol=1e-13)

    # Isolated positional, attention, and MLP dropouts each inject train stochasticity
    inp = torch.randn(2, 32, 32)
    pos_dm = _small_vithgr(drop_prob=0.5, attn_drop_prob=0.0).eval()
    pos_dm.pos_drop.train()
    torch.manual_seed(1)
    a_pos = pos_dm(inp)
    torch.manual_seed(2)
    b_pos = pos_dm(inp)
    assert not torch.allclose(a_pos, b_pos)

    attn_dm = _small_vithgr(drop_prob=0.0, attn_drop_prob=0.5).train()
    torch.manual_seed(1)
    a_att = attn_dm(inp)
    torch.manual_seed(2)
    b_att = attn_dm(inp)
    assert not torch.allclose(a_att, b_att)

    # Verify reset_parameters reinitializes filled weights to non-zero values
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(4.0)
    model.reset_parameters()
    assert not (model.cls_token == 4.0).any()
    assert not (model.cls_token == 0.0).all()
    assert not (model.pos_embed == 4.0).any()
    assert not (model.pos_embed == 0.0).all()

    with pytest.raises(ValueError, match="divisible by n_heads"):
        _small_vithgr(embed_dim=18, n_heads=4)
    with pytest.raises(ValueError, match="divisible by time_patch_size"):
        _small_vithgr(n_times=30, time_patch_size=8)
    with pytest.raises(ValueError, match="needs at least 8 time samples"):
        _small_vithgr(n_times=4, time_patch_size=8)
    with pytest.raises(ValueError, match="divisible by grid_rows"):
        _small_vithgr(n_chans=30, grid_rows=4)
    with pytest.raises(ValueError, match="divisible by spatial_patch_size"):
        _small_vithgr(n_chans=32, grid_rows=4, spatial_patch_size=3)
    with pytest.raises(ValueError, match="activation must be"):
        _small_vithgr(activation="gelu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_times=32"):
        model(torch.randn(1, 32, 16, dtype=torch.float64))
