# Authors: Braindecode developers
#
# License: BSD (3-clause)
"""Behavioral and NeurIPS 2024 reference-parity tests for :class:`braindecode.models.SEEGNificant`."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import SEEGNificant


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, (_, param) in enumerate(module.named_parameters()):
            vals = (
                torch.sin(
                    torch.arange(1, param.numel() + 1, dtype=torch.float64)
                    * (0.19 + 0.05 * idx)
                )
                * 0.2
            )
            param.copy_(vals.reshape_as(param))


def _seeg_chs_info(
    coords_m: list[tuple[float, float, float]],
) -> list[dict]:
    chs = []
    for idx, xyz in enumerate(coords_m):
        loc = np.zeros(12, dtype=np.float64)
        loc[:3] = xyz
        chs.append({"ch_name": f"SEEG{idx + 1}", "kind": "seeg", "loc": loc})
    return chs


def _small_seegnificant(**overrides) -> SEEGNificant:
    chs = _seeg_chs_info(
        [
            (-0.042, 0.015, 0.010),
            (0.038, -0.022, 0.018),
            (-0.015, -0.050, -0.012),
            (0.0, 0.0, 0.0),  # padded contact
        ]
    )
    kwargs = dict(
        chs_info=chs,
        n_outputs=2,
        n_times=100,
        embed_dim=4,
        depth=2,
        n_heads=2,
        ffn_expansion=2,
        conv_kernel_size=20,
        pool_kernel_size=20,
        pool_stride=5,
        mlp_hidden_dim=16,
        head_hidden_dim=8,
        drop_prob=0.0,
    )
    kwargs.update(overrides)
    return SEEGNificant(**kwargs)


def test_seegnificant_closed_form_geometry_and_mni_coord_scale_equivalence():
    """Closed-form token count matches NeurIPS 2024 (600 -> 105 -> 5880) and coord_scale=1000 matches mm."""
    paper = SEEGNificant(n_chans=28, n_outputs=1, n_times=600).eval()
    assert paper.n_time_tokens == 105
    assert paper.mlp[0].in_features == 2 * 28 * 105  # 5880 in pretrained checkpoint
    assert (
        paper.mni_encoding.projection.in_features == 189
    )  # 9 centers x 7 scales x 3 axes

    coords_m = [
        (-0.042, 0.015, 0.010),
        (0.038, -0.022, 0.018),
        (-0.015, -0.050, -0.012),
        (0.0, 0.0, 0.0),
    ]
    coords_mm = [(x * 1000.0, y * 1000.0, z * 1000.0) for x, y, z in coords_m]

    m_metres = (
        _small_seegnificant(chs_info=_seeg_chs_info(coords_m), coord_scale=1000.0)
        .double()
        .eval()
    )
    m_mm = (
        _small_seegnificant(chs_info=_seeg_chs_info(coords_mm), coord_scale=1.0)
        .double()
        .eval()
    )
    _det_fill_(m_metres)
    m_mm.load_state_dict(m_metres.state_dict(), strict=True)

    x = torch.randn(2, 4, 100, dtype=torch.float64)
    explicit_mm = (
        torch.tensor(coords_mm, dtype=torch.float64).unsqueeze(0).expand(2, -1, -1)
    )
    with torch.no_grad():
        y_metres = m_metres(x)
        y_mm = m_mm(x)
        y_explicit = m_metres(x, mni_coords=explicit_mm)
        feats = m_metres(x, return_features=True)

    torch.testing.assert_close(y_metres, y_mm, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(y_metres, y_explicit, atol=1e-13, rtol=1e-13)
    assert feats["features"].shape == (2, 16)
    assert torch.equal(feats["embedding"], feats["features"])
    assert feats["cls_token"] is None


def test_seegnificant_padded_zero_coord_masking_and_all_zero_stability():
    """Zero-coord contacts are masked in forward and all-zero coords stay finite."""
    m_masked = _small_seegnificant(mask_zero_coords=True).double().eval()
    m_unmasked = _small_seegnificant(mask_zero_coords=False).double().eval()
    _det_fill_(m_masked)
    m_unmasked.load_state_dict(m_masked.state_dict(), strict=True)

    x = (
        (torch.cos(torch.arange(1, 2 * 4 * 100 + 1, dtype=torch.float64) * 0.23) * 0.7)
        .reshape(2, 4, 100)
        .requires_grad_(True)
    )
    y = m_masked(x)
    w = torch.arange(1, y.numel() + 1, dtype=torch.float64).reshape_as(y)
    (y * w).sum().backward()

    torch.testing.assert_close(
        y,
        torch.tensor(
            [
                [-0.13974825694594042, 0.07266180989178946],
                [-0.1394058885542476, 0.07219907369137295],
            ],
            dtype=torch.float64,
        ),
        atol=1e-13,
        rtol=1e-13,
    )
    assert x.grad is not None
    assert abs(float(x.grad.norm().item()) - 0.0012110310166902952) <= 1e-14

    # Contact 3 has (0, 0, 0) MNI coords, so mask_zero_coords=True alters spatial attention vs False
    with torch.no_grad():
        assert not torch.allclose(y, m_unmasked(x.detach()))

    # Even when chs_info is omitted (all coords 0,0,0), forward & backward stay finite
    no_chs = SEEGNificant(
        n_chans=4,
        n_outputs=2,
        n_times=100,
        conv_kernel_size=20,
        pool_kernel_size=20,
        drop_prob=0.0,
    ).eval()
    x_no = torch.randn(2, 4, 100, requires_grad=True)
    out = no_chs(x_no)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x_no.grad is not None and torch.isfinite(x_no.grad).all()


def test_seegnificant_multi_subject_heads_output_activation_and_validation():
    """Multi-subject task heads route per-sample subject_index cleanly; checks and BN guard work."""
    multi = (
        _small_seegnificant(
            n_subjects=3,
            subject_specific_final=True,
            output_activation=nn.ReLU,
            n_outputs=1,
        )
        .double()
        .eval()
    )
    _det_fill_(multi)

    x = torch.randn(2, 4, 100, dtype=torch.float64)
    with torch.no_grad():
        y_00 = multi(x, subject_index=torch.tensor([0, 0]))
        y_20 = multi(x, subject_index=torch.tensor([2, 0]))
    assert (y_00 >= 0.0).all() and (y_20 >= 0.0).all()
    assert not torch.allclose(y_00[0], y_20[0])
    torch.testing.assert_close(y_00[1], y_20[1], atol=1e-13, rtol=1e-13)

    # Negating final_layer weights produces negative pre-activation logits that ReLU clamps to 0
    with torch.no_grad():
        multi.final_layer.weight.mul_(-1.0)
        y_neg_clamped = multi(x, subject_index=torch.tensor([0, 2]))
    assert torch.equal(y_neg_clamped, torch.zeros_like(y_neg_clamped))

    # Batch-1 train mode leaves BatchNorm2d running stats untouched and applies dropout
    tr = _small_seegnificant(drop_prob=0.4).train()
    bn = tr.patch_stem[1]
    assert isinstance(bn, nn.BatchNorm2d)
    bn_before = bn.running_mean.clone()
    assert tr(torch.randn(1, 4, 100)).shape == (1, 2)
    assert torch.equal(bn.running_mean, bn_before)

    xb = torch.randn(3, 4, 100)
    torch.manual_seed(1)
    a = tr(xb)
    torch.manual_seed(2)
    b = tr(xb)
    assert not torch.allclose(a, b)

    # Isolate mlp dropout specifically so M9_drop_mlp_dropout cannot hide behind stem/block dropouts
    tr.eval()
    tr.mlp[2].train()
    torch.manual_seed(3)
    m_a = tr(xb, return_features=True)["features"]
    torch.manual_seed(4)
    m_b = tr(xb, return_features=True)["features"]
    assert not torch.allclose(m_a, m_b)

    with pytest.raises(ValueError, match="subject_index is required"):
        multi(x)
    with pytest.raises(ValueError, match="1-D subject_index"):
        multi(x, subject_index=torch.tensor([0, 1, 2]))
    with pytest.raises(ValueError, match="Expected mni_coords shape"):
        multi(
            x,
            mni_coords=torch.zeros(2, 3, 3, dtype=torch.float64),
            subject_index=torch.tensor([0, 1]),
        )
    with pytest.raises(ValueError, match="n_times=100"):
        multi(
            torch.randn(2, 4, 120, dtype=torch.float64),
            subject_index=torch.tensor([0, 1]),
        )
    with pytest.raises(ValueError, match="divisible by n_heads"):
        _small_seegnificant(embed_dim=3, n_heads=2)
    with pytest.raises(ValueError, match="rbf_grid_bounds"):
        _small_seegnificant(rbf_grid_bounds=(10.0, -10.0, 5.0))
    with pytest.raises(ValueError, match="rbf_scales"):
        _small_seegnificant(rbf_scales=())
    with pytest.raises(ValueError, match="needs at least 39 time samples"):
        _small_seegnificant(n_times=38, conv_kernel_size=20, pool_kernel_size=20)
    with pytest.raises(ValueError, match="activation must be"):
        _small_seegnificant(activation="gelu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="head_activation must be"):
        _small_seegnificant(head_activation="relu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="output_activation must be"):
        _small_seegnificant(output_activation="relu")  # type: ignore[arg-type]
