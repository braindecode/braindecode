# Authors: Braindecode developers
#
# License: BSD (3-clause)
"""Behavioral and TorchEEG float64 reference-parity tests for :class:`braindecode.models.SSTEmotionNet`."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import SSTEmotionNet

# Golden float64 logits and 4-D grid gradient norm matching
# ``torcheeg.models.SSTEmotionNet`` (``torcheeg/models/cnn/sst_emotion_net.py``)
# with clean initial BatchNorm3d running statistics (0.0 max forward and grad diff).
_GOLDEN_SST_LOGITS = [
    [-0.018217321185379137, -0.1380724402429258, 0.042149421297408673],
    [-0.018217321212143672, -0.13807244020021014, 0.04214942129725591],
]
_GOLDEN_SST_GRAD_NORM = 2.842597841640618e-09


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, (_, param) in enumerate(module.named_parameters()):
            vals = (
                torch.sin(
                    torch.arange(1, param.numel() + 1, dtype=torch.float64)
                    * (0.17 + 0.05 * idx)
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


def _small_sstemotionnet(**overrides) -> SSTEmotionNet:
    kwargs = dict(
        n_chans=8,
        n_outputs=3,
        n_times=64,
        sfreq=128.0,
        grid_size=(16, 16),
        n_temporal_frames=9,
        filter_kernel_size=17,
        spectral_depth=10,
        temporal_depth=10,
        spectral_growth_rate=4,
        temporal_growth_rate=6,
        n_dense_blocks=3,
        hidden_dim=12,
        dense_drop_prob=0.0,
        drop_prob=0.0,
    )
    kwargs.update(overrides)
    return SSTEmotionNet(**kwargs)


def test_sstemotionnet_torcheeg_grid_float64_forward_and_gradient_parity():
    """Bitwise float64 parity on 4-D (B, F_s + F_t, H, W) grids against TorchEEG SSTEmotionNet."""
    model = _small_sstemotionnet().double().eval()
    _det_fill_(model)

    grid = (
        (
            torch.cos(torch.arange(1, 2 * 14 * 16 * 16 + 1, dtype=torch.float64) * 0.13)
            * 0.6
        )
        .reshape(2, 14, 16, 16)
        .requires_grad_(True)
    )
    logits = model.forward_grid(grid)
    weights = torch.arange(1, logits.numel() + 1, dtype=torch.float64).reshape_as(
        logits
    )
    (logits * weights).sum().backward()

    torch.testing.assert_close(
        logits,
        torch.tensor(_GOLDEN_SST_LOGITS, dtype=torch.float64),
        atol=1e-13,
        rtol=1e-13,
    )
    assert grid.grad is not None
    assert abs(float(grid.grad.norm().item()) - _GOLDEN_SST_GRAD_NORM) <= 1e-15


def test_sstemotionnet_raw_eeg_spectral_temporal_sensitivity_and_idw_coords():
    """Raw (B, C, T) front-end maps 3D coords/10-05 names, free time lengths, and band energy."""
    chs = _chs_with_xyz(
        [
            ("Fp1", (-0.03, 0.09, 0.02)),
            ("Fp2", (0.03, 0.09, 0.02)),
            ("C3", (-0.06, 0.0, 0.06)),
            ("C4", (0.06, 0.0, 0.06)),
        ]
    )
    named = _chs_with_xyz([("FP1", None), ("FP2", None), ("C3", None), ("C4", None)])
    m_coord = _small_sstemotionnet(n_chans=None, chs_info=chs).double().eval()
    m_named = _small_sstemotionnet(n_chans=None, chs_info=named).double().eval()
    assert m_coord.spatial_proj.shape == (256, 4)
    assert m_named.spatial_proj.shape == (256, 4)
    torch.testing.assert_close(
        m_coord.spatial_proj.sum(dim=-1),
        torch.ones(256, dtype=torch.float64),
        atol=1e-6,
        rtol=1e-6,
    )

    _det_fill_(m_coord)
    t64 = torch.linspace(0.0, 0.5, 64, dtype=torch.float64)
    # Spatially heterogeneous rhythms: frontal 10 Hz + central 22 Hz vs swapped
    sin10 = torch.sin(2.0 * np.pi * 10.0 * t64)
    sin22 = torch.sin(2.0 * np.pi * 22.0 * t64)
    x_alpha = torch.stack((2.5 * sin10, sin10, sin22, 2.5 * sin22), dim=0).repeat(
        2, 1, 1
    )
    x_beta = torch.stack((2.5 * sin22, sin22, sin10, 2.5 * sin10), dim=0).repeat(
        2, 1, 1
    )

    with torch.no_grad():
        grid_a = m_coord._raw_to_grid(x_alpha)
        grid_b = m_coord._raw_to_grid(x_beta)
        assert grid_a.shape == (2, 14, 16, 16)
        # Spectral topomaps (first 5 channels) distinguish 10 Hz alpha from 22 Hz beta
        assert not torch.allclose(grid_a[:, :5], grid_b[:, :5])

        feats = m_coord(x_alpha, return_features=True)
        out_64 = m_coord(x_alpha)
        out_120 = m_coord(torch.randn(2, 4, 120, dtype=torch.float64))

    assert out_64.shape == (2, 3)
    assert out_120.shape == (2, 3)
    assert set(feats) == {
        "features",
        "embedding",
        "spectral_features",
        "temporal_features",
        "cls_token",
    }
    assert feats["cls_token"] is None
    assert feats["features"].shape == (2, 12)
    assert torch.equal(feats["features"], feats["embedding"])

    # n_chans=1 fallback builds and forwards cleanly
    single = _small_sstemotionnet(n_chans=1).eval()
    with torch.no_grad():
        assert single(torch.randn(2, 1, 40)).shape == (2, 3)


def test_sstemotionnet_batch1_train_dropouts_reset_and_validation():
    """Batch-1 BN3d guard, isolated dense/task dropouts, reset_parameters(), and checks work."""
    model = _small_sstemotionnet(dense_drop_prob=0.5, drop_prob=0.5).train()
    bn3d = next(m for m in model.modules() if isinstance(m, nn.BatchNorm3d))
    bn_before = bn3d.running_mean.clone()

    assert model(torch.randn(1, 8, 64)).shape == (1, 3)
    assert torch.equal(bn3d.running_mean, bn_before)

    xb = torch.randn(2, 8, 64)
    # Isolate task_drop
    model.eval()
    model.task_drop.train()
    torch.manual_seed(1)
    t1 = model(xb)
    torch.manual_seed(2)
    t2 = model(xb)
    assert not torch.allclose(t1, t2)

    # Isolate dense_drop_prob inside 3-D dense blocks
    dense_only = _small_sstemotionnet(dense_drop_prob=0.5, drop_prob=0.0).train()
    torch.manual_seed(1)
    d1 = dense_only(xb)
    torch.manual_seed(2)
    d2 = dense_only(xb)
    assert not torch.allclose(d1, d2)

    with torch.no_grad():
        for p in model.parameters():
            p.fill_(3.0)
    model.reset_parameters()
    assert not (model.final_layer.weight == 3.0).any()

    with pytest.raises(ValueError, match="grid_size"):
        _small_sstemotionnet(grid_size=(8, 16))
    with pytest.raises(ValueError, match="freq_bands must contain"):
        _small_sstemotionnet(freq_bands=())
    # Bad band behind valid leading band catches first-element-only validation mutants
    with pytest.raises(ValueError, match=r"freq_bands\[1\]"):
        _small_sstemotionnet(freq_bands=((1.0, 4.0), (8.0, 4.0)))
    with pytest.raises(ValueError, match="filter_kernel_size must be odd"):
        _small_sstemotionnet(filter_kernel_size=16)
    with pytest.raises(ValueError, match=r"\(depth - 4\) % 3 == 0"):
        _small_sstemotionnet(spectral_depth=11)
    with pytest.raises(ValueError, match="too small to form >= 1 layer"):
        _small_sstemotionnet(spectral_depth=7, bottleneck=True)
    with pytest.raises(ValueError, match="too small for 3 dense blocks"):
        _small_sstemotionnet(freq_bands=((1.0, 4.0), (4.0, 8.0)), n_dense_blocks=3)
    with pytest.raises(ValueError, match="activation must be"):
        _small_sstemotionnet(activation="relu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Expected grid_x shape"):
        model.forward_grid(torch.zeros(2, 5, 16, 16))
