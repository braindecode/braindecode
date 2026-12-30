# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and float64 reference-parity tests for :class:`braindecode.models.SimpleB2T`."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import SimpleB2T

# Golden float64 unit-norm word embeddings and input-gradient norm from
# unmodified ``ClinicalCNN(SimpleConvTimeAgg(...))``
# (neural-processing-lab/SimpleB2T@51ef953) on the deterministic setup below.
_GOLDEN_FEAT_SLICE = [
    [
        0.49193847960216125,
        0.012770253751077702,
        0.31439677073814243,
        -0.16549720719072894,
        0.10782556620274966,
        0.07538258644014151,
    ],
    [
        0.4919379650243707,
        0.012770256764023949,
        0.3143966028556395,
        -0.16549720736641324,
        0.10782548294989108,
        0.07538245498156287,
    ],
]
_GOLDEN_XGRAD_NORM = 0.00011606999905215366


def _meg_chs_info() -> list[dict]:
    return [
        {
            "ch_name": "MEG1",
            "kind": "meg",
            "loc": np.array([-0.05, 0.04, 0.08, *[0.0] * 9]),
        },
        {
            "ch_name": "MEG2",
            "kind": "meg",
            "loc": np.array([0.05, 0.04, 0.08, *[0.0] * 9]),
        },
        {
            "ch_name": "MEG3",
            "kind": "meg",
            "loc": np.array([0.0, -0.06, 0.09, *[0.0] * 9]),
        },
        {
            "ch_name": "MEG4",
            "kind": "meg",
            "loc": np.array([0.02, 0.01, 0.11, *[0.0] * 9]),
        },
    ]


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, (_, param) in enumerate(module.named_parameters()):
            vals = (
                torch.sin(
                    torch.arange(1, param.numel() + 1, dtype=torch.float64)
                    * (0.31 + 0.07 * idx)
                )
                * 0.2
            )
            param.copy_(vals.reshape_as(param))


def _small_simpleb2t(**overrides) -> SimpleB2T:
    kwargs = dict(
        chs_info=_meg_chs_info(),
        n_outputs=3,
        n_times=30,
        sfreq=50.0,
        embed_dim=16,
        use_channel_merger=True,
        n_virtual_channels=6,
        fourier_emb_dim=32,
        merger_drop_prob=0.2,
        initial_linear=12,
        use_subject_layers=True,
        n_subjects=1,
        conv_hidden=10,
        conv_depth=3,
        kernel_size=3,
        glu=2,
        glu_context=1,
        input_drop_prob=0.1,
        time_agg_out="att",
        att_hidden_dim=8,
        mlp_depth=2,
        mlp_hidden_dim=20,
        drop_prob=0.0,
    )
    kwargs.update(overrides)
    return SimpleB2T(**kwargs)


def test_simpleb2t_reference_golden_parity_and_unit_sphere_features():
    """Matches unmodified ClinicalCNN in float64 forward and backward and outputs unit-L2 embeddings."""
    model = _small_simpleb2t().double().eval()
    _det_fill_(model)

    x = (
        (torch.cos(torch.arange(1, 2 * 4 * 30 + 1, dtype=torch.float64) * 0.29) * 0.5)
        .reshape(2, 4, 30)
        .requires_grad_(True)
    )
    feats_dict = model(x, return_features=True)
    feats = feats_dict["features"]
    (feats * torch.arange(1, 17, dtype=torch.float64)).sum().backward()

    torch.testing.assert_close(
        feats[:, :6],
        torch.tensor(_GOLDEN_FEAT_SLICE, dtype=torch.float64),
        atol=1e-12,
        rtol=1e-12,
    )
    torch.testing.assert_close(
        feats.norm(dim=-1),
        torch.ones(2, dtype=torch.float64),
        atol=1e-13,
        rtol=1e-13,
    )
    torch.testing.assert_close(feats_dict["embedding"], feats, atol=1e-13, rtol=1e-13)
    assert feats_dict["cls_token"] is None
    assert x.grad is not None
    assert abs(float(x.grad.norm().item()) - _GOLDEN_XGRAD_NORM) <= 1e-11


def test_simpleb2t_channel_merger_auto_disable_and_subject_layers():
    """ChannelMerger auto-disables with warning without 3D coords; SubjectLayers routes subject_index."""
    with pytest.warns(UserWarning, match="no usable electrode locations"):
        no_loc = _small_simpleb2t(
            chs_info=None,
            n_chans=4,
            use_channel_merger=True,
            initial_linear=0,
            use_subject_layers=False,
        ).eval()
    assert no_loc.merger is None
    assert no_loc.initial_linear is None
    assert no_loc.subject_layers is None
    assert no_loc(torch.randn(2, 4, 25)).shape == (2, 3)

    # Multi-subject routing + identity initialization option
    multi_subj = (
        _small_simpleb2t(
            n_subjects=3,
            subject_layers_id=True,
            input_drop_prob=0.0,
        )
        .double()
        .eval()
    )
    # Force distinct subject matrices so subject 0 and subject 2 differ
    with torch.no_grad():
        multi_subj.subject_layers.weights[2].mul_(2.5)
        x = torch.randn(2, 4, 30, dtype=torch.float64)
        out_00 = multi_subj(x, subject_index=torch.tensor([0, 0]))
        out_20 = multi_subj(x, subject_index=torch.tensor([2, 0]))
    assert not torch.allclose(out_00[0], out_20[0])
    torch.testing.assert_close(out_00[1], out_20[1], atol=1e-13, rtol=1e-13)

    # Error branches on subject_index
    with pytest.raises(ValueError, match="subject_index is required"):
        multi_subj(x)
    with pytest.raises(ValueError, match="Expected 1D subject_index"):
        multi_subj(x, subject_index=torch.tensor([0, 1, 2]))
    with pytest.raises(ValueError, match="requires use_subject_layers=True"):
        no_loc(torch.randn(2, 4, 25), subject_index=torch.tensor([0, 0]))


def test_simpleb2t_time_agg_modes_dilation_period_skip_and_glu():
    """Verify 'att', 'gap', and 'linear' temporal pooling, dilation reset, skip, and GLU schedule."""
    att_m = _small_simpleb2t(time_agg_out="att", n_times=None).eval()
    gap_m = _small_simpleb2t(time_agg_out="gap", n_times=None).eval()
    lin_m = _small_simpleb2t(time_agg_out="linear", n_times=30).eval()
    assert att_m._time_axis == "free"
    assert gap_m._time_axis == "free"
    assert lin_m._time_axis == "fixed"

    with torch.no_grad():
        for length in (17, 30, 45):
            assert att_m(torch.randn(2, 4, length)).shape == (2, 3)
            assert gap_m(torch.randn(2, 4, length)).shape == (2, 3)
        assert lin_m(torch.randn(2, 4, 30)).shape == (2, 3)

    # Verify dilation_period resets dilation (1, 2, 1, 2) and glu=2 schedules stages 1 and 3
    sched = _small_simpleb2t(
        conv_depth=4,
        dilation_growth=2,
        dilation_period=2,
        glu=2,
        glu_context=2,
        batch_norm=False,
        input_drop_prob=0.0,
    )
    dilations = [stage[0].dilation[0] for stage in sched.encoder.sequence]
    assert dilations == [1, 2, 1, 2]
    assert isinstance(sched.encoder.glus[0], nn.Identity)
    assert isinstance(sched.encoder.glus[1], nn.Sequential)
    assert sched.encoder.glus[1][0].kernel_size == (5,)
    assert isinstance(sched.encoder.glus[2], nn.Identity)
    assert isinstance(sched.encoder.glus[3], nn.Sequential)

    # Verify skip=True differs from skip=False on identical weights when conv widths match
    skip_on = _small_simpleb2t(skip=True, input_drop_prob=0.0).double().eval()
    skip_off = _small_simpleb2t(skip=False, input_drop_prob=0.0).double().eval()
    skip_off.load_state_dict(skip_on.state_dict(), strict=True)
    x = torch.randn(2, 4, 30, dtype=torch.float64)
    with torch.no_grad():
        assert not torch.allclose(skip_on(x), skip_off(x))


def test_simpleb2t_batch1_train_dropouts_headless_and_validation():
    """Batch-size 1 BN guard, train-mode dropouts, headless mode, and construction checks work."""
    model = _small_simpleb2t(
        conv_drop_prob=0.3,
        drop_prob=0.3,
        activation=nn.SiLU,
    ).train()
    bn_layer = next(m for m in model.encoder.modules() if isinstance(m, nn.BatchNorm1d))
    bn_before = bn_layer.running_mean.clone()
    out_b1 = model(torch.randn(1, 4, 30))
    assert out_b1.shape == (1, 3)
    assert torch.equal(bn_layer.running_mean, bn_before)

    x = torch.randn(3, 4, 30, requires_grad=True)
    torch.manual_seed(1)
    y1 = model(x)
    torch.manual_seed(2)
    y2 = model(x)
    assert not torch.allclose(y1, y2)
    y1.sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name

    # Headless construction (n_outputs=None) exposes unit-norm embeddings via return_features=True
    headless = _small_simpleb2t(n_outputs=None).eval()
    with pytest.raises(ValueError, match="headless"):
        headless(torch.randn(2, 4, 30))
    with torch.no_grad():
        emb = headless(torch.randn(2, 4, 30), return_features=True)["features"]
    assert emb.shape == (2, 16)
    torch.testing.assert_close(emb.norm(dim=-1), torch.ones(2), atol=1e-6, rtol=1e-6)
    headless.reset_head(5)
    assert headless(torch.randn(2, 4, 30)).shape == (2, 5)

    with pytest.raises(ValueError, match="fourier_emb_dim must equal"):
        _small_simpleb2t(fourier_emb_dim=100)
    with pytest.raises(ValueError, match="zero-width stage"):
        _small_simpleb2t(conv_hidden=1, growth=0.1, conv_depth=4)
    with pytest.raises(ValueError, match="Expected 3D input"):
        headless(torch.randn(2, 4, 1, 30))
