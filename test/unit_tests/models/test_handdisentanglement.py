# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and float64 reference-parity tests for :class:`braindecode.models.HandDisentanglement`."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import HandDisentanglement

# Golden float64 outputs and input-gradient norm produced by unmodified
# ``Encoder_p``, ``Encoder_s``, and ``ANNmodel`` from Yuan et al. (2024, 2025,
# ``HandDisentanglement/models.py``) on the deterministic 256-ch (16x16 grid),
# 4-feature setup below (0.0 max forward, subject_features, and grad diff).
_GOLDEN_LOGITS = [
    [
        0.2345446345850908,
        0.012894622620304587,
        -0.18772812484412854,
        -0.03444588295772909,
        0.10705012098044192,
    ],
    [
        0.21883218524802064,
        0.010238657726787649,
        -0.17085828116337107,
        -0.039141318567530864,
        0.09222641526980509,
    ],
]
_GOLDEN_ZP_NORM = 5.7046409018981645
_GOLDEN_ZS_NORM = 6.275989977282299
_GOLDEN_XGRAD_NORM = 8.553396633585338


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


def _small_model(**overrides) -> HandDisentanglement:
    kwargs = dict(
        n_chans=256,
        n_outputs=5,
        n_times=4,
        encoder_channels=(16, 12, 8),
        head_hidden_dim=16,
        drop_prob=0.0,
    )
    kwargs.update(overrides)
    return HandDisentanglement(**kwargs)


def test_handdisentanglement_reference_float64_parity():
    """Bitwise float64 forward, disentangled latents, and backward parity."""
    model = _small_model().double().eval()
    _det_fill_(model)

    x = (
        (torch.cos(torch.arange(1, 2 * 256 * 4 + 1, dtype=torch.float64) * 0.19) * 0.5)
        .reshape(2, 256, 4)
        .requires_grad_(True)
    )
    feats = model(x, return_features=True)
    logits = model.final_layer(feats["embedding"])
    logits_direct = model(x)
    assert torch.equal(logits, logits_direct)

    w_l = torch.arange(1, logits.numel() + 1, dtype=torch.float64).reshape_as(logits)
    w_s = (
        torch.arange(
            1, feats["subject_features"].numel() + 1, dtype=torch.float64
        ).reshape_as(feats["subject_features"])
        * 0.01
    )
    ((logits * w_l).sum() + (feats["subject_features"] * w_s).sum()).backward()

    torch.testing.assert_close(
        logits,
        torch.tensor(_GOLDEN_LOGITS, dtype=torch.float64),
        atol=1e-13,
        rtol=1e-13,
    )
    assert feats["features"].shape == (2, 8, 2, 2)
    assert feats["subject_features"].shape == (2, 8, 2, 2)
    assert feats["embedding"].shape == (2, 16)
    assert feats["cls_token"] is None
    assert not torch.allclose(feats["features"], feats["subject_features"])
    assert abs(float(feats["features"].norm().item()) - _GOLDEN_ZP_NORM) <= 1e-13
    assert (
        abs(float(feats["subject_features"].norm().item()) - _GOLDEN_ZS_NORM) <= 1e-13
    )
    assert x.grad is not None
    assert abs(float(x.grad.norm().item()) - _GOLDEN_XGRAD_NORM) <= 1e-13


def test_handdisentanglement_grid_resolution_and_architecture_options():
    """Resolves canonical HD-sEMG grids and wires slope, eps, and activations."""
    hd = HandDisentanglement(n_chans=256, n_outputs=10, n_times=4).eval()
    assert (hd.resolved_grid_rows, hd.resolved_grid_cols) == (16, 16)
    assert hd.latent_spatial_shape == (2, 2)
    assert hd.latent_dim == 512
    with torch.no_grad():
        assert hd(torch.randn(2, 256, 4)).shape == (2, 10)

    # 128-ch dual-8x8 array resolves to 8x16 -> (1, 2) after 3 stride-2 stages
    dual = _small_model(n_chans=128, n_times=8).eval()
    assert (dual.resolved_grid_rows, dual.resolved_grid_cols) == (8, 16)
    assert dual.latent_spatial_shape == (1, 2)
    assert dual.latent_dim == 16
    with torch.no_grad():
        assert dual(torch.randn(2, 128, 8)).shape == (2, 5)

    # Explicit grid_rows overrides factor search (4x16 survives 3 stride-2 stages)
    explicit = _small_model(n_chans=64, grid_rows=4).eval()
    assert (explicit.resolved_grid_rows, explicit.resolved_grid_cols) == (4, 16)
    assert explicit.latent_spatial_shape == (1, 2)
    with torch.no_grad():
        assert explicit(torch.randn(2, 64, 4)).shape == (2, 5)

    # 8x8 grid with 2 stages (or stride=1) works and respects custom activations
    custom = _small_model(
        n_chans=64,
        encoder_channels=(16, 8),
        activation=nn.ELU,
        head_activation=nn.GELU,
    ).eval()
    assert (custom.resolved_grid_rows, custom.resolved_grid_cols) == (8, 8)
    assert custom.latent_spatial_shape == (2, 2)
    assert any(isinstance(m, nn.ELU) for m in custom.encoder_p.modules())
    assert any(isinstance(m, nn.GELU) for m in custom.pattern_projector.modules())
    with torch.no_grad():
        assert custom(torch.randn(2, 64, 4)).shape == (2, 5)

    # leaky_relu_slope and instance_norm_eps both affect forward outputs
    x_tiny = torch.linspace(-1e-3, 1e-3, 2 * 256 * 4, dtype=torch.float64).reshape(
        2, 256, 4
    )
    m_base = _small_model(leaky_relu_slope=0.2, instance_norm_eps=1e-5).double().eval()
    m_slope = _small_model(leaky_relu_slope=0.8, instance_norm_eps=1e-5).double().eval()
    m_eps = _small_model(leaky_relu_slope=0.2, instance_norm_eps=1e-1).double().eval()
    _det_fill_(m_base)
    m_slope.load_state_dict(m_base.state_dict())
    m_eps.load_state_dict(m_base.state_dict())
    with torch.no_grad():
        y_base = m_base(x_tiny)
        assert not torch.allclose(y_base, m_slope(x_tiny))
        assert not torch.allclose(y_base, m_eps(x_tiny))
        # Permuting electrodes changes 2-D spatial convolution outputs
        perm = torch.arange(255, -1, -1)
        assert not torch.allclose(y_base, m_base(x_tiny[:, perm, :]))


def test_handdisentanglement_dropout_reset_and_validation():
    """Dropout injects train stochasticity, reset_parameters refreshes weights, invalid inputs raise."""
    inp = torch.randn(2, 256, 4)
    dm = _small_model(drop_prob=0.5).train()
    torch.manual_seed(1)
    y_a = dm(inp)
    torch.manual_seed(2)
    y_b = dm(inp)
    assert not torch.allclose(y_a, y_b)

    with torch.no_grad():
        for p in dm.parameters():
            p.fill_(3.0)
    dm.reset_parameters()
    assert not all((p == 3.0).all() for p in dm.parameters())

    with pytest.raises(ValueError, match="activation must be"):
        _small_model(activation="leaky_relu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="head_activation must be"):
        _small_model(head_activation=nn.ReLU())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="divisible by grid_rows"):
        _small_model(n_chans=256, grid_rows=7)
    with pytest.raises(ValueError, match="fewer than 2 spatial elements"):
        _small_model(n_chans=64)  # 8x8 -> 4x4 -> 2x2 -> 1x1 under 3 stride-2 stages
    with pytest.raises(ValueError, match="collapses to"):
        _small_model(n_chans=16, kernel_size=9, padding=0, stride=2)

    m = _small_model().eval()
    with pytest.raises(ValueError, match="3-D input"):
        m.forward(torch.randn(2, 256))
    with pytest.raises(ValueError, match="channels"):
        m.forward(torch.randn(2, 128, 4))
    with pytest.raises(ValueError, match="n_times=4"):
        m.forward(torch.randn(2, 256, 6))
