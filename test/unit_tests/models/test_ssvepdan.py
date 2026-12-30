# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioural and mathematical parity tests for :class:`braindecode.models.SSVEPDAN`."""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import SSVEPDAN


@pytest.mark.parametrize("train_mode", [False, True], ids=["eval", "train"])
def test_ssvepdan_float64_alignment_equations(train_mode):
    """Aligner forward and gradients match the paper's equations in float64."""
    torch.manual_seed(0)
    batch, n_chans, n_times, n_outputs = 4, 8, 64, 5
    model = SSVEPDAN(
        n_outputs=n_outputs,
        n_chans=n_chans,
        n_times=n_times,
        n_filters_spat=8,
        latent_dim=64,
        bn_eps=1e-4,
        bn_momentum=0.2,
    ).double()
    model.train(train_mode)

    x_model = torch.randn(
        batch, n_chans, n_times, dtype=torch.float64, requires_grad=True
    )
    x_ref = x_model.detach().clone().requires_grad_(True)

    # Snapshot running stats before the model updates them in train mode.
    aligner = model.aligners[0]
    bn_mean = aligner.spatial_bn.running_mean.detach().clone()
    bn_var = aligner.spatial_bn.running_var.detach().clone()

    aligned = model.align(x_model)
    logits = model(x_model)

    # Reset running stats before computing reference with identical initial stats.
    h = F.conv2d(
        x_ref.unsqueeze(1),
        aligner.spatial_conv.weight,
        aligner.spatial_conv.bias,
        padding=0,
    )
    h = h.permute(0, 2, 1, 3)
    h = F.batch_norm(
        h,
        bn_mean,
        bn_var,
        aligner.spatial_bn.weight,
        aligner.spatial_bn.bias,
        training=train_mode,
        momentum=0.2,
        eps=1e-4,
    )
    h = h.permute(0, 1, 3, 2)
    h = F.linear(h, aligner.decoder[0].weight, aligner.decoder[0].bias)
    h = torch.tanh(h)
    h = F.linear(h, aligner.decoder[3].weight, aligner.decoder[3].bias)
    expected_aligned = h.permute(0, 1, 3, 2).squeeze(1)

    assert aligned.shape == (batch, n_chans, n_times)
    torch.testing.assert_close(aligned, expected_aligned, atol=1e-14, rtol=0.0)

    # In eval mode, forward logits equal final_layer(aligned.flatten(1)) bitwise.
    if not train_mode:
        expected_logits = F.linear(
            expected_aligned.reshape(batch, -1),
            model.final_layer.weight,
            model.final_layer.bias,
        )
        torch.testing.assert_close(logits, expected_logits, atol=1e-14, rtol=0.0)

    # Verify input and parameter gradient parity on the alignment graph.
    grad_weights = torch.randn_like(expected_aligned)
    model.zero_grad()
    x_model_g = x_ref.detach().clone().requires_grad_(True)
    aligner.spatial_bn.running_mean.copy_(bn_mean)
    aligner.spatial_bn.running_var.copy_(bn_var)
    (model.align(x_model_g) * grad_weights).sum().backward()
    model_grads = {
        name: param.grad.detach().clone() for name, param in aligner.named_parameters()
    }
    grad_x_model = x_model_g.grad.detach().clone()

    model.zero_grad()
    (expected_aligned * grad_weights).sum().backward()
    torch.testing.assert_close(grad_x_model, x_ref.grad, atol=1e-14, rtol=0.0)
    for name, param in aligner.named_parameters():
        torch.testing.assert_close(model_grads[name], param.grad, atol=1e-14, rtol=0.0)


def test_ssvepdan_linear_and_temporal_variants():
    """``activation=nn.Identity`` is affine and ``temporal_kernel_size`` filters time."""
    torch.manual_seed(1)
    x1 = torch.randn(2, 6, 48, dtype=torch.float64)
    x2 = torch.randn(2, 6, 48, dtype=torch.float64)
    zeros = torch.zeros_like(x1)

    linear_model = (
        SSVEPDAN(n_outputs=3, n_chans=6, n_times=48, activation=nn.Identity)
        .double()
        .eval()
    )
    with torch.no_grad():
        offset = linear_model.align(zeros)
        lhs = linear_model.align(2.0 * x1 - 0.5 * x2) - offset
        rhs = 2.0 * (linear_model.align(x1) - offset) - 0.5 * (
            linear_model.align(x2) - offset
        )
    torch.testing.assert_close(lhs, rhs, atol=1e-12, rtol=1e-12)

    # Nonlinear default (Tanh) must not satisfy superposition.
    tanh_model = SSVEPDAN(n_outputs=3, n_chans=6, n_times=48).double().eval()
    with torch.no_grad():
        t_off = tanh_model.align(zeros)
        t_lhs = tanh_model.align(2.0 * x1 - 0.5 * x2) - t_off
        t_rhs = 2.0 * (tanh_model.align(x1) - t_off) - 0.5 * (
            tanh_model.align(x2) - t_off
        )
    assert (t_lhs - t_rhs).abs().max().item() > 1e-3

    # Temporal convolution ablation preserves length and backpropagates through conv2 + BN2.
    temporal_model = SSVEPDAN(
        n_outputs=3, n_chans=6, n_times=48, temporal_kernel_size=15
    )
    temporal_model.train()
    x_f32 = torch.randn(3, 6, 48)
    out_before = temporal_model(x_f32)
    assert out_before.shape == (3, 3)
    out_before.square().mean().backward()
    tconv = temporal_model.aligners[0].temporal_conv
    assert isinstance(tconv, nn.Sequential)
    for param in tconv.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum().item() > 0.0

    # Perturbing temporal conv weights must change eval output.
    temporal_model.eval()
    with torch.no_grad():
        y0 = temporal_model.align(x_f32)
        tconv[0].weight.add_(0.5)
        y1 = temporal_model.align(x_f32)
    assert (y1 - y0).abs().max().item() > 1e-3


@pytest.mark.parametrize("filter_method", ["fir", "iir"])
def test_ssvepdan_filterbank_and_4d_align(filter_method):
    """Multi-subband filterbank runs independent per-band aligners and matches 4-D align."""
    torch.manual_seed(2)
    bands = ((6.0, 40.0), (14.0, 50.0), (22.0, 60.0))
    model = (
        SSVEPDAN(
            n_outputs=4,
            n_chans=6,
            n_times=128,
            sfreq=250.0,
            band_filters=bands,
            filter_method=filter_method,
        )
        .double()
        .eval()
    )

    assert model.n_bands == 3
    assert len(model.aligners) == 3

    x = torch.randn(2, 6, 128, dtype=torch.float64)
    with torch.no_grad():
        aligned_3d = model.align(x)
        x_bands = model.filter_bank(x)
        aligned_4d = model.align(x_bands)
        logits = model(x)

    assert aligned_3d.shape == (2, 3, 6, 128)
    assert logits.shape == (2, 4)
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(aligned_3d, aligned_4d, atol=1e-14, rtol=0.0)

    # Perturbing only sub-band 1 must affect only output sub-band 1.
    x_perturbed = x_bands.clone()
    x_perturbed[:, 1] += 3.0
    with torch.no_grad():
        aligned_perturbed = model.align(x_perturbed)
    torch.testing.assert_close(
        aligned_perturbed[:, 0], aligned_4d[:, 0], atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        aligned_perturbed[:, 2], aligned_4d[:, 2], atol=0.0, rtol=0.0
    )
    assert (aligned_perturbed[:, 1] - aligned_4d[:, 1]).abs().max().item() > 1e-3


def test_ssvepdan_drop_prob_behaviour():
    """Non-zero ``drop_prob`` regularizes both decoder and readout during training."""
    torch.manual_seed(3)
    x = torch.randn(4, 6, 32)
    model = SSVEPDAN(n_outputs=3, n_chans=6, n_times=32, drop_prob=0.5)
    model.train()
    a1 = model.align(x)
    a2 = model.align(x)
    assert not torch.allclose(a1, a2)

    # Readout dropout must also act independently of alignment.
    model.aligners.eval()
    y1 = model(x)
    y2 = model(x)
    assert not torch.allclose(y1, y2)


def test_ssvepdan_bn_params_and_batch1_train():
    """``bn_eps``/``bn_momentum`` propagate and batch-size-1 train preserves BN stats."""
    model = SSVEPDAN(
        n_outputs=2,
        n_chans=4,
        n_times=32,
        temporal_kernel_size=5,
        bn_eps=2e-4,
        bn_momentum=0.25,
    )
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(bn_layers) == 2
    for bn in bn_layers:
        assert bn.eps == pytest.approx(2e-4)
        assert bn.momentum == pytest.approx(0.25)

    model.train()
    stats_before = [
        (bn.running_mean.clone(), bn.running_var.clone()) for bn in bn_layers
    ]
    x1 = torch.randn(1, 4, 32)
    out = model(x1)
    assert out.shape == (1, 2)
    assert all(bn.training for bn in bn_layers)
    for bn, (m0, v0) in zip(bn_layers, stats_before):
        torch.testing.assert_close(bn.running_mean, m0, atol=0.0, rtol=0.0)
        torch.testing.assert_close(bn.running_var, v0, atol=0.0, rtol=0.0)


def test_ssvepdan_config_features_and_head():
    """Parameter counts, config round-trip, ``return_features``, and ``reset_head``."""
    # Canonical Tsinghua Benchmark dimensions (8 ch, 1.5 s @ 250 Hz, 40 stimuli).
    bench = SSVEPDAN(n_chans=8, n_times=375, n_outputs=40)
    assert sum(p.numel() for p in bench.aligners.parameters()) == 1170
    assert sum(p.numel() for p in bench.parameters()) == 121210

    # Full config JSON round-trip with non-default options.
    torch.manual_seed(4)
    model = SSVEPDAN(
        n_outputs=4,
        n_chans=6,
        n_times=64,
        sfreq=250.0,
        n_filters_spat=12,
        latent_dim=32,
        temporal_kernel_size=9,
        band_filters=((8.0, 40.0), (16.0, 60.0)),
        filter_method="fir",
        bn_eps=1e-4,
        bn_momentum=0.05,
        drop_prob=0.1,
        activation=nn.ELU,
    ).eval()
    rebuilt = SSVEPDAN.from_config(json.loads(json.dumps(model.get_config()))).eval()
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(2, 6, 64)
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(x), model(x))

    # return_features captures flattened aligned waveforms and reset_head resizes logits.
    simple = SSVEPDAN(n_outputs=3, n_chans=5, n_times=40).eval()
    x_s = torch.randn(2, 5, 40)
    with torch.no_grad():
        feats = simple(x_s, return_features=True)
        aligned_flat = simple.align(x_s).reshape(2, -1)
    torch.testing.assert_close(feats["features"], aligned_flat)
    torch.testing.assert_close(feats["embedding"], aligned_flat)
    assert feats["cls_token"] is None

    simple.reset_head(7)
    with torch.no_grad():
        assert simple(x_s).shape == (2, 7)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_filters_spat": 0}, "n_filters_spat"),
        ({"n_filters_spat": -2}, "n_filters_spat"),
        ({"latent_dim": 0}, "latent_dim"),
        ({"latent_dim": -8}, "latent_dim"),
        ({"temporal_kernel_size": 0}, "temporal_kernel_size"),
        ({"temporal_kernel_size": 65}, "temporal_kernel_size"),
        ({"drop_prob": -0.1}, "drop_prob"),
        ({"drop_prob": 1.1}, "drop_prob"),
        ({"bn_eps": 0.0}, "bn_eps"),
        ({"bn_momentum": -0.1}, "bn_momentum"),
        ({"bn_momentum": 1.2}, "bn_momentum"),
        ({"activation": nn.Tanh()}, "activation"),
        ({"activation": int}, "activation"),
        ({"band_filters": [], "sfreq": 250.0}, "non-empty"),
        ({"band_filters": "6-90", "sfreq": 250.0}, "non-empty"),
        ({"band_filters": [(6.0,)], "sfreq": 250.0}, r"\(low, high\) pair"),
        ({"band_filters": [(20.0, 10.0)], "sfreq": 250.0}, "0 < low < high < sfreq/2"),
        ({"band_filters": [(0.0, 20.0)], "sfreq": 250.0}, "0 < low < high < sfreq/2"),
        ({"band_filters": [(6.0, 125.0)], "sfreq": 250.0}, "0 < low < high < sfreq/2"),
        ({"band_filters": [(6.0, 40.0)]}, "sfreq"),
        ({"filter_method": "wavelet"}, "filter_method"),
    ],
)
def test_ssvepdan_validation_errors(kwargs, match):
    """Invalid hyperparameters fail fast at construction with ValueError."""
    with pytest.raises(ValueError, match=match):
        SSVEPDAN(n_outputs=2, n_chans=4, n_times=64, **kwargs)


def test_ssvepdan_runtime_input_errors():
    """Malformed input shapes raise clear ValueErrors."""
    model = SSVEPDAN(n_outputs=2, n_chans=4, n_times=32).eval()
    with pytest.raises(ValueError, match="3-D"):
        model(torch.randn(2, 4, 1, 32))
    with pytest.raises(ValueError, match="channels"):
        model(torch.randn(2, 5, 32))
    with pytest.raises(ValueError, match="3-D or 4-D"):
        model.align(torch.randn(4, 32))
    with pytest.raises(ValueError, match="sub-bands"):
        model.align(torch.randn(2, 3, 4, 32))
    with pytest.raises(ValueError, match="channels"):
        model.align(torch.randn(2, 1, 5, 32))
