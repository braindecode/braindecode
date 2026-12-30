# Authors: Braindecode developers
#
# License: BSD (3-clause)
"""Behavioral and float64 reference-parity tests for :class:`braindecode.models.BIT`."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from braindecode.models import BIT

# Golden float64 dense per-patch logits (sample 0, all 5 classes, first 3 patches)
# and input-gradient norm produced by ``NeuralEncoder`` + ``ReadOut`` from
# ``yzhang511/bit`` (``models/ndt.py`` + ``models/model_utils.py``, with the
# CUDA FlashAttention ``bfloat16`` cast disabled so native float64 runs).
_GOLDEN_DENSE_SLICE = [
    [0.3162296054981715, 0.3160700324822193, 0.3157654038350912],
    [-0.16423681382936742, -0.164240501052481, -0.16415928199920574],
    [-0.1092760112880019, -0.10911324183212834, -0.1088790216784023],
    [0.22443951437933748, 0.22430209737015872, 0.22401783374195663],
    [-0.10489541848001685, -0.10493906164478123, -0.10492685472279571],
]
_GOLDEN_XGRAD_NORM = 0.016830179428079173


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, (_, param) in enumerate(module.named_parameters()):
            vals = (
                torch.sin(
                    torch.arange(1, param.numel() + 1, dtype=torch.float64)
                    * (0.23 + 0.05 * idx)
                )
                * 0.15
            )
            param.copy_(vals.reshape_as(param))


def _small_bit(**overrides) -> BIT:
    kwargs = dict(
        n_chans=6,
        n_outputs=5,
        n_times=30,
        patch_size=5,
        embed_dim=16,
        n_layers=2,
        n_heads=4,
        mlp_dim=24,
        drop_prob=0.0,
        embed_drop_prob=0.0,
        smooth_sd=2.0,
        use_rope=True,
        rope_theta=10000.0,
        context_forward=2,
        context_backward=1,
        fixup_init=False,
    )
    kwargs.update(overrides)
    return BIT(**kwargs)


def test_bit_reference_float64_forward_and_gradient_parity():
    """Matches yzhang511/bit NeuralEncoder + ReadOut in float64 forward and backward."""
    dense_model = _small_bit(pool="none").double().eval()
    _det_fill_(dense_model)

    x = (
        (torch.cos(torch.arange(1, 2 * 6 * 30 + 1, dtype=torch.float64) * 0.19) * 0.7)
        .reshape(2, 6, 30)
        .requires_grad_(True)
    )
    dense_out = dense_model(x)
    assert dense_out.shape == (2, 5, 6)

    weights = torch.arange(1, dense_out.numel() + 1, dtype=torch.float64).reshape_as(
        dense_out
    )
    (dense_out * weights).sum().backward()

    torch.testing.assert_close(
        dense_out[0, :, :3],
        torch.tensor(_GOLDEN_DENSE_SLICE, dtype=torch.float64),
        atol=1e-12,
        rtol=1e-12,
    )
    assert x.grad is not None
    assert abs(float(x.grad.norm().item()) - _GOLDEN_XGRAD_NORM) <= 1e-12

    # Mean-pooled window output equals mean of per-patch logits because Linear commutes with mean
    mean_model = _small_bit(pool="mean").double().eval()
    mean_model.load_state_dict(dense_model.state_dict(), strict=True)
    with torch.no_grad():
        pooled_out = mean_model(x.detach())
        feats = mean_model(x.detach(), return_features=True)
    assert pooled_out.shape == (2, 5)
    torch.testing.assert_close(
        pooled_out, dense_out.detach().mean(dim=-1), atol=1e-13, rtol=1e-13
    )
    assert feats["features"].shape == (2, 6, 16)
    torch.testing.assert_close(
        feats["embedding"], feats["features"].mean(dim=1), atol=1e-13, rtol=1e-13
    )
    assert feats["cls_token"] is None


def test_bit_causal_context_blocks_future_leakage_and_rope_is_position_sensitive():
    """Causal context (context_forward=0) prevents future perturbation from changing earlier tokens."""
    causal = (
        _small_bit(
            smooth_sd=None,
            context_forward=0,
            context_backward=-1,
            pool="none",
        )
        .double()
        .eval()
    )
    _det_fill_(causal)

    x1 = torch.randn(1, 6, 30, dtype=torch.float64)
    x2 = x1.clone()
    # Corrupt only the final 2 patches (samples 20..29)
    x2[:, :, 20:] = 50.0
    with torch.no_grad():
        y1 = causal(x1)
        y2 = causal(x2)
    # Patches 0..3 must be bit-identical under causal attention, while patch 4..5 change
    torch.testing.assert_close(y1[:, :, :4], y2[:, :, :4], atol=1e-13, rtol=1e-13)
    assert not torch.allclose(y1[:, :, 4:], y2[:, :, 4:])

    # RoPE makes full bidirectional attention sensitive to relative patch distances
    torch.manual_seed(0)
    rope_on = (
        _small_bit(
            smooth_sd=None,
            context_forward=-1,
            context_backward=-1,
            use_rope=True,
            rope_theta=10.0,
            pool="none",
        )
        .double()
        .eval()
    )
    rope_off = (
        _small_bit(
            smooth_sd=None,
            context_forward=-1,
            context_backward=-1,
            use_rope=False,
            rope_theta=10.0,
            pool="none",
        )
        .double()
        .eval()
    )
    rope_off.load_state_dict(rope_on.state_dict(), strict=True)

    # Non-isometric patch permutation [2, 0, 5, 1, 4, 3] changes pairwise distances |j - i|
    perm = [2, 0, 5, 1, 4, 3]
    patches = x1.reshape(1, 6, 6, 5)
    perm_x = patches[:, :, perm, :].reshape(1, 6, 30)
    with torch.no_grad():
        # Without RoPE, attention is permutation-equivariant across patches
        torch.testing.assert_close(
            rope_off(x1)[:, :, perm], rope_off(perm_x), atol=1e-13, rtol=1e-13
        )
        # With RoPE at timestamps t_i = i * P, permuting patches alters output logits
        assert (rope_on(x1)[:, :, perm] - rope_on(perm_x)).abs().max().item() > 1e-5


def test_bit_smoothing_noise_factors_and_non_divisible_modes():
    """Verify Gaussian smoothing, train-only noise, factors bottleneck, and pad/crop/error patching."""
    smooth_on = _small_bit(smooth_sd=2.0).double().eval()
    smooth_off = _small_bit(smooth_sd=None).double().eval()
    _det_fill_(smooth_on)
    smooth_off.load_state_dict(smooth_on.state_dict(), strict=True)

    impulse = torch.zeros(1, 6, 30, dtype=torch.float64)
    impulse[:, :, 15] = 5.0
    with torch.no_grad():
        assert not torch.allclose(smooth_on(impulse), smooth_off(impulse))

    # Training noise is stochastic in .train() when enable_noise=True and disabled in .eval()
    noisy = _small_bit(
        enable_noise=True,
        white_noise_sd=0.3,
        constant_offset_sd=0.1,
        drop_prob=0.0,
        embed_drop_prob=0.0,
    ).train()
    torch.manual_seed(1)
    n1 = noisy(impulse.float())
    torch.manual_seed(2)
    n2 = noisy(impulse.float())
    assert not torch.allclose(n1, n2)
    noisy.eval()
    with torch.no_grad():
        assert torch.equal(noisy(impulse.float()), noisy(impulse.float()))

    # Isolated dropouts (embed_drop, attn/mlp drop, factors_drop) each affect train output
    for drop_kw in (
        {"embed_drop_prob": 0.5, "drop_prob": 0.0},
        {"embed_drop_prob": 0.0, "drop_prob": 0.5},
        {
            "embed_drop_prob": 0.0,
            "drop_prob": 0.0,
            "factors_dim": 10,
            "factors_drop_prob": 0.5,
        },
    ):
        dm = _small_bit(**drop_kw).train()
        inp = torch.randn(2, 6, 30)
        torch.manual_seed(10)
        a = dm(inp)
        torch.manual_seed(20)
        b = dm(inp)
        assert not torch.allclose(a, b)

    # Factors projection changes embedding width from embed_dim=16 to factors_dim=10
    fac = _small_bit(factors_dim=10, pool="none").eval()
    with torch.no_grad():
        fdict = fac(torch.randn(2, 6, 30), return_features=True)
        fout = fac(torch.randn(2, 6, 30))
    assert fdict["features"].shape == (2, 6, 10)
    assert fdict["embedding"].shape == (2, 10)
    assert fout.shape == (2, 5, 6)

    # Non-divisible length 17 with patch_size=5 -> 4 patches ("pad") vs 3 patches ("crop")
    pad_m = _small_bit(
        n_times=17, smooth_sd=None, on_non_divisible="pad", pool="none"
    ).eval()
    crop_m = _small_bit(
        n_times=17, smooth_sd=None, on_non_divisible="crop", pool="none"
    ).eval()
    crop_m.load_state_dict(pad_m.state_dict(), strict=True)
    x17 = torch.randn(2, 6, 17)
    with torch.no_grad():
        assert pad_m(x17).shape == (2, 5, 4)
        assert crop_m(x17).shape == (2, 5, 3)


def test_bit_fixup_scaling_and_parameter_validation():
    """Verify Fixup weight scaling ratio and construction-time ValueError checks."""
    torch.manual_seed(7)
    no_fix = _small_bit(n_layers=4, fixup_init=False, fixup_coeff=0.67)
    torch.manual_seed(7)
    with_fix = _small_bit(n_layers=4, fixup_init=True, fixup_coeff=0.67)

    expected_scale = 0.67 * (4**-0.25)
    torch.testing.assert_close(
        with_fix.layers[0].attn.out_proj.weight,
        no_fix.layers[0].attn.out_proj.weight * expected_scale,
    )
    torch.testing.assert_close(
        with_fix.layers[0].attn.value.weight,
        no_fix.layers[0].attn.value.weight * (expected_scale * math.sqrt(2.0)),
    )
    torch.testing.assert_close(
        with_fix.layers[0].mlp[0].weight,
        no_fix.layers[0].mlp[0].weight * expected_scale,
    )
    torch.testing.assert_close(
        with_fix.layers[0].mlp[3].weight,
        no_fix.layers[0].mlp[3].weight * expected_scale,
    )

    with pytest.raises(ValueError, match="divisible by n_heads"):
        _small_bit(embed_dim=18, n_heads=4)
    with pytest.raises(ValueError, match="even when use_rope=True"):
        _small_bit(embed_dim=12, n_heads=4, use_rope=True)
    with pytest.raises(ValueError, match="context_forward"):
        _small_bit(context_forward=-2)
    with pytest.raises(ValueError, match="context_backward"):
        _small_bit(context_backward=-2)
    with pytest.raises(ValueError, match="divisible"):
        _small_bit(n_times=17, on_non_divisible="error")
    with pytest.raises(ValueError, match="activation must be"):
        _small_bit(activation="gelu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="factors_activation must be"):
        _small_bit(factors_activation="relu")  # type: ignore[arg-type]
