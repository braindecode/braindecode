# Authors: Braindecode developers
#
# License: BSD-3-Clause

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import ADFCNN


def test_adfcnn_paper_geometry_and_token_counts():
    """3 s at 250 Hz (750 samples, BCI IV 2a) gives 23 + 28 = 51 dual-scale tokens."""
    model = ADFCNN(n_chans=22, n_outputs=4, n_times=750).eval()
    assert model.spectral_1[0].kernel_size == (1, 125)
    assert model.spectral_2[0].kernel_size == (1, 30)
    assert model.final_layer.in_features == 8 * (23 + 28)
    assert model.final_layer.out_features == 4

    x = torch.randn(2, 22, 750)
    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
    assert out.shape == (2, 4)
    assert torch.isfinite(out).all()
    assert feats["features"].shape == (2, 408)
    assert feats["embedding"].shape == (2, 408)
    assert feats["cls_token"] is None


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_times": 74}, r"pool_size_2 \(75\) must be <= n_times \(74\)"),
        (
            {"n_times": 80, "pool_size_1": 81},
            r"pool_size_1 \(81\) must be <= n_times \(80\)",
        ),
        ({"n_filters_time": 0}, "invalid n_filters_time=0"),
        ({"depth_multiplier": 0}, "invalid depth_multiplier=0"),
        ({"pool_mode": "sum"}, "invalid pool_mode='sum'"),
        ({"drop_prob": 1.5}, "invalid drop_prob=1.5"),
    ],
)
def test_adfcnn_rejects_invalid_construction(kwargs, match):
    base = {"n_chans": 4, "n_outputs": 2, "n_times": 100}
    with pytest.raises(ValueError, match=match):
        ADFCNN(**{**base, **kwargs})


def test_adfcnn_depth_multiplier_scales_spatial_and_attention_widths():
    """depth_multiplier > 1 and custom kernel/pool parameters wire into every branch."""
    model = ADFCNN(
        n_chans=6,
        n_outputs=3,
        n_times=80,
        n_filters_time=4,
        depth_multiplier=3,
        kernel_1=31,
        kernel_2=15,
        pool_size_1=16,
        pool_stride_1=8,
        pool_size_2=20,
        pool_stride_2=10,
    ).eval()
    # f1 = 4, f2 = 12; w_1 = (80 - 16)//8 + 1 = 9, w_2 = (80 - 20)//10 + 1 = 7 -> w_total = 16
    assert model.spectral_1[0].kernel_size == (1, 31)
    assert model.spectral_2[0].kernel_size == (1, 15)
    assert model.spatial_1[0].in_channels == 4
    assert model.spatial_1[0].out_channels == 12
    assert model.spatial_1[0].groups == 4
    assert model.spatial_1[0].bias is None
    assert model.spatial_1[7].kernel_size == (1, 16)
    assert model.spatial_1[7].stride == (1, 8)
    assert model.spatial_2[0].in_channels == 4
    assert model.spatial_2[0].out_channels == 12
    assert model.spatial_2[0].groups == 1
    assert model.spatial_2[3].kernel_size == (1, 20)
    assert model.spatial_2[3].stride == (1, 10)
    assert model.w_q.in_features == 12 and model.w_q.out_features == 12
    assert model.final_layer.in_features == 12 * 16

    with torch.no_grad():
        out = model(torch.randn(2, 6, 80))
    assert out.shape == (2, 3)


def test_adfcnn_exact_forward_formula_and_row_major_attention_reshape():
    """Verify exact dual-branch log-power order, L2-normalized F2xF2 attention, and reshape."""
    torch.manual_seed(0)
    model = ADFCNN(
        n_chans=3,
        n_outputs=2,
        n_times=100,
        n_filters_time=4,
        depth_multiplier=1,
        drop_prob=0.0,
    ).double().eval()
    x = torch.randn(2, 3, 100, dtype=torch.float64)

    with torch.no_grad():
        actual = model(x)

        # Manual step-by-step evaluation of the exact ADFCNN equations:
        x4 = x.unsqueeze(1)
        s1 = model.spatial_1(model.spectral_1(x4))
        # Explicitly verify spatial_2 computes Square -> AvgPool2d -> SafeLog (not Pool -> Square)
        h2 = model.spatial_2[1](model.spatial_2[0](model.spectral_2(x4)))
        s2_expected = torch.log(
            torch.clamp(
                F.avg_pool2d(h2.square(), kernel_size=(1, 75), stride=(1, 25)),
                min=model.log_eps,
            )
        )
        torch.testing.assert_close(model.spatial_2(model.spectral_2(x4)), s2_expected)

        # Verify Square-before-Pool differs from Pool-before-Square (Jensen's inequality)
        s2_wrong_order = torch.log(
            torch.clamp(
                F.avg_pool2d(h2, kernel_size=(1, 75), stride=(1, 25)).square(),
                min=model.log_eps,
            )
        )
        assert not torch.allclose(s2_expected, s2_wrong_order)

        cat = torch.cat((s1, s2_expected), dim=3)  # (2, 4, 1, 5)
        tokens = cat.squeeze(2).permute(0, 2, 1)  # (2, 5, 4)
        q = F.normalize(model.w_q(tokens).permute(0, 2, 1), dim=-1, eps=model.norm_eps)
        k = F.normalize(model.w_k(tokens).permute(0, 2, 1), dim=-1, eps=model.norm_eps)
        v = model.w_v(tokens).permute(0, 2, 1)
        attn = ((q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))).softmax(dim=-1)
        assert attn.shape == (2, 4, 4)

        # Reference line 84 uses row-major .reshape(B, W, F2), distinct from .transpose(1, 2)
        av_reshaped = (attn @ v).reshape(2, 5, 4)
        av_transposed = (attn @ v).transpose(1, 2)
        assert not torch.allclose(av_reshaped, av_transposed)

        fused = (tokens + av_reshaped).reshape(2, 1, 5, 4).permute(0, 3, 1, 2)
        expected = model.final_layer(fused.flatten(1))

    assert torch.equal(actual, expected)


def test_adfcnn_pool_mode_max_and_log_eps_and_norm_eps_are_wired():
    """pool_mode='max', log_eps, norm_eps, and activation all change computation."""
    torch.manual_seed(1)
    x = torch.randn(2, 3, 100)

    mean_model = ADFCNN(n_chans=3, n_outputs=2, n_times=100, pool_mode="mean").eval()
    max_model = ADFCNN(n_chans=3, n_outputs=2, n_times=100, pool_mode="max").eval()
    max_model.load_state_dict(mean_model.state_dict())
    assert isinstance(max_model.spatial_1[7], nn.MaxPool2d)
    assert isinstance(max_model.spatial_2[3], nn.MaxPool2d)
    with torch.no_grad():
        assert not torch.allclose(mean_model(x), max_model(x))

    # Zero out spatial_2 conv & BN weights/bias so Square() outputs exact zeros -> SafeLog hits log_eps
    eps_a = ADFCNN(n_chans=3, n_outputs=2, n_times=100, log_eps=1e-6, drop_prob=0.0).eval()
    eps_b = ADFCNN(n_chans=3, n_outputs=2, n_times=100, log_eps=1e-2, drop_prob=0.0).eval()
    with torch.no_grad():
        eps_a.spatial_2[1].weight.zero_()
        eps_a.spatial_2[1].bias.zero_()
        eps_b.load_state_dict(eps_a.state_dict())
        assert not torch.allclose(eps_a(x), eps_b(x))

    # Test norm_eps independently on q (with ||k|| > 1) and on k (with ||q|| > 1)
    # so ignoring norm_eps on either q or k alone fails this test.
    for target_proj, other_proj in (("w_q", "w_k"), ("w_k", "w_q")):
        torch.manual_seed(7)
        norm_a = ADFCNN(
            n_chans=3, n_outputs=2, n_times=100, norm_eps=1e-12, drop_prob=0.0
        ).eval()
        norm_b = ADFCNN(
            n_chans=3, n_outputs=2, n_times=100, norm_eps=10.0, drop_prob=0.0
        ).eval()
        with torch.no_grad():
            getattr(norm_a, target_proj).weight.mul_(1e-3)
            getattr(norm_a, target_proj).bias.mul_(1e-3)
            getattr(norm_a, other_proj).weight.mul_(50.0)
            norm_b.load_state_dict(norm_a.state_dict())
            assert (norm_a(x) - norm_b(x)).abs().max().item() > 1e-3

    # Non-default activation class is instantiated in spatial_1
    gelu_model = ADFCNN(
        n_chans=3, n_outputs=2, n_times=100, activation=nn.GELU
    ).eval()
    assert isinstance(gelu_model.spatial_1[2], nn.GELU)
    assert isinstance(gelu_model.spatial_1[6], nn.GELU)


def test_adfcnn_max_norm_constrains_all_five_convolutions():
    """Large raw weights are clamped to max_norm on all five constrained Conv2d layers."""
    model = ADFCNN(n_chans=3, n_outputs=2, n_times=100, max_norm=0.5).eval()
    constrained = [
        model.spectral_1[0],
        model.spectral_2[0],
        model.spatial_1[0],
        model.spatial_1[4],
        model.spatial_2[0],
    ]
    with torch.no_grad():
        for conv in constrained:
            conv.parametrizations.weight.original.fill_(5.0)
            norms = conv.weight.reshape(conv.weight.shape[0], -1).norm(p=2, dim=1)
            assert torch.all(norms <= 0.5 + 1e-6)


def test_adfcnn_batch1_train_mode_and_dropout_and_gradients():
    """Batch-size 1 in train mode freezes BN stats; batch >= 2 exercises dropout and gradients."""
    model = ADFCNN(n_chans=4, n_outputs=3, n_times=100, drop_prob=0.5).train()
    bn_before = model.spectral_1[1].running_mean.clone()
    out_b1 = model(torch.randn(1, 4, 100))
    assert out_b1.shape == (1, 3)
    assert torch.equal(model.spectral_1[1].running_mean, bn_before)

    # With batch=2 in train mode, dropout makes two seeded forwards differ, and backward reaches all params
    x = torch.randn(2, 4, 100, requires_grad=True)
    torch.manual_seed(10)
    out1 = model(x)
    torch.manual_seed(11)
    out2 = model(x)
    assert not torch.allclose(out1, out2)

    out1.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

    # Verify readout dropout after residual addition is active even when branch/attn dropouts are 0
    readout_probe = ADFCNN(n_chans=4, n_outputs=3, n_times=100, drop_prob=0.5).train()
    for m in (readout_probe.spatial_1, readout_probe.spatial_2):
        for sub in m.modules():
            if isinstance(sub, nn.Dropout):
                sub.p = 0.0
    with torch.no_grad():
        readout_probe.w_v.weight.zero_()
        readout_probe.w_v.bias.zero_()
        x_det = torch.randn(2, 4, 100)
        torch.manual_seed(20)
        r1 = readout_probe(x_det)
        torch.manual_seed(21)
        r2 = readout_probe(x_det)
    assert not torch.allclose(r1, r2)
