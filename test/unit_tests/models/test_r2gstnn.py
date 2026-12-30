# Authors: Braindecode developers
#
# License: BSD (3-clause)
"""Behavioral and LibEER float64 reference-parity tests for :class:`braindecode.models.R2GSTNN`."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import R2GSTNN

# Golden float64 logits and segment-feature gradient norm produced by
# unmodified ``R2GSTNN`` from ``XJTU-EEG/LibEER`` (``LibEER/models/R2GSTNN.py``)
# on the 62-channel 16-region SEED setup below (0.0 max forward and grad diff).
_GOLDEN_SEED_LOGITS = [
    [0.15476542799143891, -0.1274743404318356, 0.0292166803801839],
    [0.1547680626078668, -0.12747543218227297, 0.029214002668210774],
]
_GOLDEN_SEG_GRAD_NORM = 4.4665615433624e-05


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


def _chs_with_xyz(
    specs: list[tuple[str, tuple[float, float, float] | None]],
) -> list[dict]:
    chs = []
    for name, xyz in specs:
        loc = np.zeros(12, dtype=np.float64)
        if xyz is not None:
            loc[:3] = xyz
        chs.append({"ch_name": name, "kind": "eeg", "loc": loc})
    return chs


def _small_r2gstnn(**overrides) -> R2GSTNN:
    kwargs = dict(
        n_chans=8,
        n_outputs=3,
        n_segments=4,
        regional_hidden_dim=6,
        global_hidden_dim=8,
        global_k=3,
        regional_temporal_dim=10,
        global_temporal_dim=12,
        classifier_hidden_dims=(16, 8),
        max_regions=4,
        drop_prob=0.0,
    )
    kwargs.update(overrides)
    return R2GSTNN(**kwargs)


def test_r2gstnn_libeer_seed62_float64_forward_and_gradient_parity():
    """Bitwise float64 parity against XJTU-EEG/LibEER R2GSTNN on 62-channel SEED."""
    model = (
        R2GSTNN(
            n_chans=62,
            n_outputs=3,
            n_segments=4,
            regional_hidden_dim=6,
            global_hidden_dim=8,
            global_k=3,
            regional_temporal_dim=10,
            global_temporal_dim=12,
            classifier_hidden_dims=(512, 128),
            drop_prob=0.0,
        )
        .double()
        .eval()
    )
    assert model.n_regions == 16
    assert model.resolved_region_groups[0] == (3, 0, 1, 2, 4)
    assert model.resolved_region_groups[-1] == (58, 59, 60)

    _det_fill_(model)
    seg = (
        (
            torch.cos(torch.arange(1, 2 * 4 * 62 * 5 + 1, dtype=torch.float64) * 0.13)
            * 0.6
        )
        .reshape(2, 4, 62, 5)
        .requires_grad_(True)
    )
    logits = model.forward_segment_features(seg)
    weights = torch.arange(1, logits.numel() + 1, dtype=torch.float64).reshape_as(
        logits
    )
    (logits * weights).sum().backward()

    torch.testing.assert_close(
        logits,
        torch.tensor(_GOLDEN_SEED_LOGITS, dtype=torch.float64),
        atol=1e-13,
        rtol=1e-13,
    )
    assert seg.grad is not None
    assert abs(float(seg.grad.norm().item()) - _GOLDEN_SEG_GRAD_NORM) <= 1e-15


def test_r2gstnn_raw_eeg_segment_cropping_and_return_features():
    """Raw (B, C, T) crops T % n_segments trailing samples and exposes hierarchical features."""
    model = (
        _small_r2gstnn(region_groups=((0, 1), (2, 3), (4, 5), (6, 7))).double().eval()
    )
    _det_fill_(model)

    # T = 19 = 4 * 4 + 3; corrupting the 3 trailing samples leaves logits bit-identical
    t = torch.arange(2 * 8 * 19, dtype=torch.float64).reshape(2, 8, 19)
    x = 0.4 + 1.1 * torch.sin(0.21 * t) + 0.3 * torch.cos(0.37 * t).square()
    x_tail = x.clone()
    x_tail[..., 16:] = -777.0

    with torch.no_grad():
        y = model(x)
        y_tail = model(x_tail)
        feats = model(x, return_features=True)

    assert y.shape == (2, 3)
    assert torch.equal(y, y_tail)
    assert set(feats) == {
        "features",
        "embedding",
        "regional_features",
        "global_features",
        "cls_token",
    }
    assert feats["cls_token"] is None
    assert feats["regional_features"].shape == (2, 4 * 10)
    assert feats["global_features"].shape == (2, 12)
    expected_joint = torch.cat(
        (feats["global_features"], feats["regional_features"]), dim=1
    )
    assert torch.equal(feats["features"], expected_joint)
    assert torch.equal(feats["embedding"], expected_joint)

    # Global learner activation rectifies negative slot projections before global_bilstm
    with torch.no_grad():
        model.global_learner.region_proj.bias.fill_(-1.0)
    id_model = (
        _small_r2gstnn(
            region_groups=((0, 1), (2, 3), (4, 5), (6, 7)),
            activation=nn.Identity,
        )
        .double()
        .eval()
    )
    id_model.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        g_relu = model(x, return_features=True)["global_features"]
        g_id = id_model(x, return_features=True)["global_features"]
    assert not torch.allclose(g_relu, g_id)


def test_r2gstnn_region_partitioning_from_coords_names_and_single_channel():
    """Partitions electrodes spatially from 3D coords / 10-05 names and handles n_chans=1."""
    chs = _chs_with_xyz(
        [
            ("O2", (0.04, -0.08, 0.02)),
            ("Fp1", (-0.03, 0.09, 0.02)),
            ("Fp2", (0.03, 0.09, 0.02)),
            ("O1", (-0.04, -0.08, 0.02)),
        ]
    )
    coord_m = _small_r2gstnn(n_chans=None, chs_info=chs, max_regions=2)
    # Anterior channels (Fp1=1, Fp2=2) grouped ahead of posterior (O1=3, O2=0)
    assert coord_m.resolved_region_groups == ((1, 2), (3, 0))

    named_chs = _chs_with_xyz(
        [("O2", None), ("FP1", None), ("FP2", None), ("O1", None)]
    )
    named_m = _small_r2gstnn(n_chans=None, chs_info=named_chs, max_regions=2)
    assert [set(g) for g in named_m.resolved_region_groups] == [{1, 2}, {0, 3}]

    single_m = _small_r2gstnn(n_chans=1, max_regions=16).eval()
    assert single_m.resolved_region_groups == ((0,),)
    with torch.no_grad():
        assert single_m(torch.randn(2, 1, 20)).shape == (2, 3)


def test_r2gstnn_batch1_train_dropout_reset_and_validation():
    """Batch-1 BN guard, train dropout, reset_parameters(), and ValueError checks work."""
    model = _small_r2gstnn(drop_prob=0.5).train()
    bn = next(m for m in model.classifier.modules() if isinstance(m, nn.BatchNorm1d))
    bn_mean_before = bn.running_mean.clone()

    out_b1 = model(torch.randn(1, 8, 20))
    assert out_b1.shape == (1, 3)
    assert torch.equal(bn.running_mean, bn_mean_before)

    x = torch.randn(3, 8, 20, requires_grad=True)
    torch.manual_seed(1)
    a = model(x)
    torch.manual_seed(2)
    b = model(x)
    assert not torch.allclose(a, b)
    a.sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name

    # Verify reset_parameters restores LibEER's signature init constants (BN weight=0.5, global forget bias=1.5)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(9.0)
    model.reset_parameters()
    assert torch.allclose(bn.weight, torch.full_like(bn.weight, 0.5))
    glob_bias = model.temporal_learner.global_bilstm.bias_ih_l0
    q = glob_bias.numel() // 4
    assert torch.allclose(glob_bias[q : 2 * q], torch.full((q,), 1.5))

    with pytest.raises(ValueError, match="global_hidden_dim must be even"):
        _small_r2gstnn(global_hidden_dim=7)
    with pytest.raises(ValueError, match="regional_temporal_dim must be even"):
        _small_r2gstnn(regional_temporal_dim=9)
    with pytest.raises(ValueError, match="global_temporal_dim must be even"):
        _small_r2gstnn(global_temporal_dim=11)
    with pytest.raises(ValueError, match="at least one region"):
        _small_r2gstnn(region_groups=())
    with pytest.raises(ValueError, match="at least one channel index"):
        _small_r2gstnn(region_groups=((0, 1), ()))
    # Bad index behind valid index catches first-element-only validation mutants
    with pytest.raises(ValueError, match=r"\[0, 7\]"):
        _small_r2gstnn(region_groups=((0, 1), (2, 8)))
    with pytest.raises(ValueError, match="needs at least 4 time samples"):
        _small_r2gstnn(n_times=3, n_segments=4)
    with pytest.raises(ValueError, match="activation must be"):
        _small_r2gstnn(activation="relu")  # type: ignore[arg-type]
