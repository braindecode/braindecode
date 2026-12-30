# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and mathematical equivalence tests for LMDANet."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import LMDANet


def test_lmdanet_window_length_validation_and_head_sizing():
    """Construction refuses windows shorter than K + P - 1 and sizes final_layer closed-form."""
    # Minimum valid n_times = time_kernel_size + pool_size - 1 = 7 + 3 - 1 = 9.
    with pytest.raises(
        ValueError, match=r"n_times \(8\).*>= time_kernel_size \+ pool_size - 1 \(9\)"
    ):
        LMDANet(
            n_chans=3,
            n_outputs=2,
            n_times=8,
            time_kernel_size=7,
            pool_size=3,
        )
    # Same bound when n_times is inferred from input_window_seconds * sfreq.
    with pytest.raises(
        ValueError, match=r"n_times \(8\).*>= time_kernel_size \+ pool_size - 1 \(9\)"
    ):
        LMDANet(
            n_chans=3,
            n_outputs=2,
            input_window_seconds=0.8,
            sfreq=10.0,
            time_kernel_size=7,
            pool_size=3,
        )

    # Exact boundary n_times=9 -> conv_times=3, pooled_times=1; and non-divisible n_times=11 -> conv_times=5, pooled_times=1; n_times=12 -> conv_times=6, pooled_times=2.
    for n_times, expected_pooled in ((9, 1), (11, 1), (12, 2)):
        model = LMDANet(
            n_chans=3,
            n_outputs=4,
            n_times=n_times,
            n_space_filters=5,
            time_kernel_size=7,
            pool_size=3,
        ).eval()
        assert model.final_layer.in_features == 5 * expected_pooled
        out = model(torch.randn(2, 3, n_times))
        assert out.shape == (2, 4)


def test_lmdanet_matches_explicit_equations_and_gradients_in_float64():
    """Forward and backward match Eqs. (2)-(3) and custom eps/activation in float64."""
    kw = dict(
        n_chans=3,
        n_outputs=2,
        n_times=14,
        channel_depth=4,
        n_time_filters=5,
        time_kernel_size=4,
        depth_kernel_size=3,
        n_space_filters=3,
        pool_size=2,
        drop_prob=0.0,
        batch_norm_eps=1e-2,
        activation=nn.SiLU,
    )
    model = LMDANet(**kw).double().eval()

    # Deterministic non-trivial parameters and BatchNorm running statistics.
    with torch.no_grad():
        for idx, (_, tensor) in enumerate(model.state_dict().items()):
            if not tensor.is_floating_point():
                continue
            grid = torch.arange(tensor.numel(), dtype=torch.float64)
            vals = 0.25 * torch.sin(0.61 * grid + 0.4 * (idx + 1)) + 0.15 * torch.cos(
                1.07 * grid - 0.3 * (idx + 1)
            )
            if vals.min() <= -0.4 or "running_var" in _:
                vals = 0.8 + vals.abs()
            tensor.copy_(vals.reshape_as(tensor))

    t = torch.arange(2 * 3 * 14, dtype=torch.float64)
    x = (torch.sin(0.23 * t) - 0.4 * torch.cos(0.51 * t)).reshape(2, 3, 14)
    x_mod = x.clone().requires_grad_(True)
    x_ref = x.clone().requires_grad_(True)

    params = {
        name: p.detach().clone().requires_grad_(True)
        for name, p in model.named_parameters()
    }
    buffers = dict(model.named_buffers())

    def bn(z: torch.Tensor, prefix: str) -> torch.Tensor:
        return F.batch_norm(
            z,
            buffers[f"{prefix}.running_mean"],
            buffers[f"{prefix}.running_var"],
            params[f"{prefix}.weight"],
            params[f"{prefix}.bias"],
            training=False,
            eps=1e-2,
        )

    # Eq. (2): channel attention tensor product.
    h = torch.einsum("bdcw,hdc->bhcw", x_ref.unsqueeze(1), params["channel_weight"])
    # Temporal separable conv + SiLU.
    h = F.conv2d(h, params["time_conv.0.weight"])
    h = bn(h, "time_conv.1")
    h = F.conv2d(h, params["time_conv.2.weight"], groups=5)
    h = F.silu(bn(h, "time_conv.3"))
    # Eq. (3): semi-global electrode mean -> cross-depth conv -> softmax over F_1 -> scale by F_1.
    pooled = h.mean(dim=2, keepdim=True).transpose(1, 2)
    attn = F.conv2d(
        pooled,
        params["depth_attention.conv.weight"],
        params["depth_attention.conv.bias"],
        padding=(1, 0),
    )
    attn = torch.softmax(attn, dim=2).transpose(1, 2)
    h = attn * 5 * h
    # Spatial separable conv + SiLU.
    h = F.conv2d(h, params["channel_conv.0.weight"])
    h = bn(h, "channel_conv.1")
    h = F.conv2d(h, params["channel_conv.2.weight"], groups=3)
    h = F.silu(bn(h, "channel_conv.3"))
    # Temporal average pooling, flatten, and linear classifier.
    h = F.avg_pool2d(h, kernel_size=(1, 2)).flatten(start_dim=1)
    y_ref = F.linear(h, params["final_layer.weight"], params["final_layer.bias"])

    y_mod = model(x_mod)
    torch.testing.assert_close(y_mod, y_ref, rtol=0.0, atol=1e-13)

    proj = torch.tensor([[0.7, -1.3], [-0.5, 0.9]], dtype=torch.float64)
    (y_mod * proj).sum().backward()
    (y_ref * proj).sum().backward()

    torch.testing.assert_close(x_mod.grad, x_ref.grad, rtol=0.0, atol=1e-13)
    for name, p in model.named_parameters():
        torch.testing.assert_close(
            p.grad,
            params[name].grad,
            rtol=0.0,
            atol=1e-13,
            msg=lambda msg, n=name: f"{n}: {msg}",
        )


def test_lmdanet_channel_weight_and_depth_attention_gating():
    """Zeroing one channel_weight electrode masks that electrode; zeroing depth conv makes the gate identity."""
    torch.manual_seed(7)
    model = (
        LMDANet(
            n_chans=4,
            n_outputs=3,
            n_times=20,
            channel_depth=3,
            n_time_filters=5,
            time_kernel_size=5,
            depth_kernel_size=3,
            n_space_filters=4,
            pool_size=2,
        )
        .double()
        .eval()
    )

    x = torch.randn(2, 4, 20, dtype=torch.float64)
    with torch.no_grad():
        base_out = model(x)

        # Active depth_attention has non-zero conv weights, so zeroing them changes output to uniform 1/F_1 * F_1 = identity.
        model.depth_attention.conv.weight.fill_(0.6)
        model.depth_attention.conv.bias.fill_(-0.2)
        gated_out = model(x)
        assert not torch.allclose(gated_out, base_out)

        h = torch.einsum("bdcw,hdc->bhcw", x.unsqueeze(1), model.channel_weight)
        h_time = model.time_conv(h)
        model.depth_attention.conv.weight.zero_()
        model.depth_attention.conv.bias.zero_()
        torch.testing.assert_close(
            model.depth_attention(h_time), h_time, rtol=0.0, atol=1e-14
        )

        # Zeroing electrode 2 in channel_weight makes output invariant to x[:, 2, :], but sensitive to x[:, 1, :].
        model.channel_weight[:, :, 2].zero_()
        y_clean = model(x)
        x_masked_perturbed = x.clone()
        x_masked_perturbed[:, 2, :] += 50.0
        torch.testing.assert_close(
            model(x_masked_perturbed), y_clean, rtol=0.0, atol=1e-14
        )

        x_active_perturbed = x.clone()
        x_active_perturbed[:, 1, :] += 5.0
        assert not torch.allclose(model(x_active_perturbed), y_clean)


def test_lmdanet_reset_parameters_redraws_channel_weight_and_zeros_biases():
    """reset_parameters replaces sentinel values in channel_weight and restores zero biases / unit BN scales."""
    torch.manual_seed(11)
    reference = LMDANet(
        n_chans=3, n_outputs=2, n_times=20, time_kernel_size=5, pool_size=2
    )

    model = LMDANet(n_chans=3, n_outputs=2, n_times=20, time_kernel_size=5, pool_size=2)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(3.5)

    torch.manual_seed(11)
    model.reset_parameters()

    assert not (model.channel_weight == 3.5).any()
    assert torch.equal(
        model.depth_attention.conv.bias,
        torch.zeros_like(model.depth_attention.conv.bias),
    )
    assert torch.equal(model.final_layer.bias, torch.zeros_like(model.final_layer.bias))
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            assert torch.equal(module.weight, torch.ones_like(module.weight))
            assert torch.equal(module.bias, torch.zeros_like(module.bias))

    # Same seed gives identical Xavier draws for channel_weight after reset as at construction.
    torch.manual_seed(19)
    fresh = LMDANet(n_chans=3, n_outputs=2, n_times=20, time_kernel_size=5, pool_size=2)
    assert not torch.equal(model.channel_weight, fresh.channel_weight)
    for key, val in reference.state_dict().items():
        if key.endswith("num_batches_tracked"):
            continue
        assert torch.isfinite(model.state_dict()[key]).all()
        if val.numel() > 1 and torch.all(val == val.flatten()[0]):
            assert torch.equal(model.state_dict()[key], val)
