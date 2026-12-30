# Authors: Braindecode developers
#
# License: BSD (3-clause)
"""Unit tests for BiDANN hemisphere partitioning, LibEER float64 equivalence, and contracts."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import BiDANN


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


def test_bidann_hemisphere_partition_from_3d_coords_and_names():
    # 3-D coordinates: left (x < 0), exact midline (x = 0), boundary (+tol), right (x > tol)
    tol = 1e-3
    chs = _chs_with_xyz(
        [
            ("L1", (-0.05, 0.02, 0.08)),
            ("Mid0", (0.0, 0.03, 0.12)),
            ("MidBoundary", (tol, 0.03, 0.11)),
            ("R1", (0.05, 0.02, 0.08)),
        ]
    )
    model = BiDANN(chs_info=chs, n_outputs=3, midline_tol=tol)
    assert model.left_indices.tolist() == [0, 1, 2]
    assert model.right_indices.tolist() == [1, 2, 3]

    # Case-insensitive MNE standard_1005 fallback when loc is all zeros
    named_chs = _chs_with_xyz([("FP1", None), ("C4", None), ("O1", None), ("F4", None)])
    named_model = BiDANN(chs_info=named_chs, n_outputs=2)
    assert named_model.left_indices.tolist() == [0, 2]
    assert named_model.right_indices.tolist() == [1, 3]

    # Unilateral coordinates and synthetic unknown names fall back deterministically
    unilateral_chs = _chs_with_xyz(
        [
            ("R1", (0.04, 0.01, 0.08)),
            ("R2", (0.06, 0.02, 0.07)),
            ("R3", (0.05, -0.01, 0.08)),
        ]
    )
    uni_model = BiDANN(chs_info=unilateral_chs, n_outputs=2)
    assert uni_model.left_indices.tolist() == [0, 2]
    assert uni_model.right_indices.tolist() == [1]

    single_model = BiDANN(n_chans=1, n_outputs=2)
    assert single_model.left_indices.tolist() == [0]
    assert single_model.right_indices.tolist() == [0]


def test_bidann_hemisphere_asymmetry_on_channel_swap():
    chs_lr = _chs_with_xyz([("F3", (-0.05, 0.08, 0.07)), ("F4", (0.05, 0.08, 0.07))])
    chs_rl = _chs_with_xyz([("F4", (0.05, 0.08, 0.07)), ("F3", (-0.05, 0.08, 0.07))])

    torch.manual_seed(11)
    model_lr = (
        BiDANN(
            chs_info=chs_lr,
            n_outputs=3,
            n_segments=4,
            hidden_dim=8,
            projected_steps=3,
            classifier_hidden_dims=(8, 4),
        )
        .double()
        .eval()
    )
    model_rl = (
        BiDANN(
            chs_info=chs_rl,
            n_outputs=3,
            n_segments=4,
            hidden_dim=8,
            projected_steps=3,
            classifier_hidden_dims=(8, 4),
        )
        .double()
        .eval()
    )
    model_rl.load_state_dict(model_lr.state_dict(), strict=True)

    assert model_lr.left_indices.tolist() == [0]
    assert model_lr.right_indices.tolist() == [1]
    assert model_rl.left_indices.tolist() == [1]
    assert model_rl.right_indices.tolist() == [0]

    x = torch.randn(2, 2, 40, dtype=torch.float64)
    x_swapped = x[:, [1, 0], :]
    with torch.no_grad():
        out_lr = model_lr(x)
        out_lr_swapped = model_lr(x_swapped)
        out_rl_swapped = model_rl(x_swapped)

    # Left and right extractors do not share weights, so swapping channels changes logits
    assert not torch.allclose(out_lr, out_lr_swapped)
    # Reversing both chs_info and channel rows routes the same signal to each hemisphere
    assert torch.equal(out_lr, out_rl_swapped)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"left_channels": (0, 1), "right_channels": None}, "both be provided"),
        ({"left_channels": None, "right_channels": (2, 3)}, "both be provided"),
        ({"left_channels": (), "right_channels": (0, 1)}, "at least one"),
        ({"left_channels": (0, 1), "right_channels": ()}, "at least one"),
        # Bad index behind a valid leading index guards against first-element-only checks
        ({"left_channels": (0, 4), "right_channels": (1, 2)}, r"\[0, 3\]"),
        ({"left_channels": (0, 1), "right_channels": (2, 5)}, r"\[0, 3\]"),
        ({"left_channels": (0, 1, 1), "right_channels": (2, 3)}, "duplicate"),
        ({"left_channels": (0, 1), "right_channels": (2, 3, 2)}, "duplicate"),
    ],
)
def test_bidann_explicit_hemisphere_channel_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        BiDANN(n_chans=4, n_outputs=2, **kwargs)


def test_bidann_rejects_short_window_at_construction():
    with pytest.raises(ValueError, match="needs at least 9 time samples"):
        BiDANN(n_chans=4, n_outputs=2, n_times=8, n_segments=9)


def test_bidann_float64_equivalence_with_libeer_pipeline():
    torch.manual_seed(42)
    model = (
        BiDANN(
            n_chans=3,
            n_outputs=2,
            n_segments=3,
            hidden_dim=4,
            n_lstm_layers=2,
            projected_steps=2,
            classifier_hidden_dims=(5, 3),
            left_channels=(0, 1),
            right_channels=(1, 2),
            drop_prob=0.0,
        )
        .double()
        .eval()
    )

    # Check LibEER's 2 * h classifier hidden widths: (2*2*4=16) -> 10 -> 6 -> 2
    assert model.classifier[0].weight.shape == (10, 16)
    assert model.classifier[3].weight.shape == (6, 10)
    assert model.final_layer.weight.shape == (2, 6)

    # Non-zero-mean asymmetric signal of length 14 = 3 * 4 + 2; trailing 2 samples are cropped
    t = torch.arange(2 * 3 * 14, dtype=torch.float64).reshape(2, 3, 14)
    x = 0.7 + 1.3 * torch.sin(0.17 * t) + 0.4 * torch.cos(0.31 * t).pow(2)
    x_corrupted_tail = x.clone()
    x_corrupted_tail[..., 12:] = 999.0

    def _expected_hemi(ext, x_h: torch.Tensor) -> torch.Tensor:
        segs = x_h[..., :12].reshape(2, x_h.size(1), 3, 4)
        mean = segs.mean(dim=-1)
        mean_sq = (segs * segs).mean(dim=-1)
        std = torch.sqrt(torch.clamp(mean_sq - mean * mean, min=1e-6))
        rms = torch.sqrt(torch.clamp(mean_sq, min=1e-6))
        maxv = segs.amax(dim=-1)
        minv = segs.amin(dim=-1)
        seq = (
            torch.stack((mean, std, rms, maxv, minv), dim=-1)
            .permute(0, 2, 1, 3)
            .reshape(2, 3, x_h.size(1) * 5)
        )
        lstm_out, _ = ext.lstm(seq)
        proj = F.linear(
            lstm_out.transpose(1, 2), ext.temporal_proj.weight, ext.temporal_proj.bias
        )
        act = F.relu(ext.batch_norm(proj))
        # Step-major transpose (B, P, H) before flatten, matching LibEER BiDANNFeatureExtractor
        return act.transpose(1, 2).reshape(2, 2 * 4)

    with torch.no_grad():
        ref_left = _expected_hemi(model.left_extractor, x[:, [0, 1], :])
        ref_right = _expected_hemi(model.right_extractor, x[:, [1, 2], :])
        ref_concat = torch.cat((ref_left, ref_right), dim=1)
        h1 = model.classifier[2](F.relu(model.classifier[0](ref_concat)))
        h2 = model.classifier[5](F.relu(model.classifier[3](h1)))
        ref_logits = model.final_layer(h2)

        logits = model(x)
        logits_tail = model(x_corrupted_tail)
        feats = model(x, return_features=True)

    assert torch.equal(logits, ref_logits)
    assert torch.equal(logits_tail, ref_logits)
    assert set(feats) == {
        "features",
        "embedding",
        "left_features",
        "right_features",
        "cls_token",
    }
    assert feats["cls_token"] is None
    assert torch.equal(feats["left_features"], ref_left)
    assert torch.equal(feats["right_features"], ref_right)
    assert torch.equal(feats["features"], ref_concat)
    assert torch.equal(feats["embedding"], ref_concat)


def test_bidann_reset_parameters_reinitializes_weights_and_zeroes_biases():
    torch.manual_seed(3)
    model = BiDANN(
        n_chans=4,
        n_outputs=3,
        n_segments=3,
        hidden_dim=6,
        projected_steps=2,
        classifier_hidden_dims=(8, 4),
    )
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(5.5)

    torch.manual_seed(9)
    model.reset_parameters()

    for name, param in model.named_parameters():
        assert not (param == 5.5).any(), f"{name} kept pre-reset values"
        if (
            "bias" in name
            and "batch_norm" not in name
            and "classifier.2" not in name
            and "classifier.5" not in name
        ):
            assert torch.equal(param, torch.zeros_like(param)), f"{name} was not zeroed"
    for module in (*model.classifier.modules(), model.final_layer):
        if isinstance(module, nn.Linear):
            assert torch.equal(module.bias, torch.zeros_like(module.bias))
