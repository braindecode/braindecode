# Authors: Braindecode contributors
#
# License: BSD-3-Clause
"""Behavioral and float64 reference-parity tests for :class:`braindecode.models.MHANet`."""

from __future__ import annotations

import warnings

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import MHANet

# Golden float64 outputs and gradient norms from unmodified TorchEEG MHANet
# (torcheeg/torcheeg@4fbe88bd34, torcheeg/models/transformer/mhanet.py) on the
# deterministic closed-form weights and input in ``test_mhanet_reference_golden_parity``.
_GOLDEN_OUT = [
    [0.02463210728005108, 0.09378285994131444, -0.2861220612770133],
    [0.024632106821470184, 0.09378285978324918, -0.2861220608251466],
]
_GOLDEN_XGRAD_NORM = 2.111980060910428e-09
_GOLDEN_QKV_GRAD_NORM = 2.5795239912383574e-08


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


def test_mhanet_published_aad_geometry_and_no_padding_warnings():
    """Default 64-ch KUL 1 s @ 128 Hz geometry forwards without even-kernel warnings."""
    model = MHANet(n_chans=64, n_outputs=2, n_times=128, sfreq=128.0).eval()
    assert sum(p.numel() for p in model.parameters()) == 20_860

    x = torch.randn(2, 64, 128)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.no_grad():
            out = model(x)
            feats = model(x, return_features=True)
    padding_warnings = [w for w in caught if "padding='same'" in str(w.message)]
    assert not padding_warnings
    assert out.shape == (2, 2)
    assert torch.isfinite(out).all()
    assert feats["features"].shape == (2, 5)
    assert feats["embedding"].shape == (2, 5)
    assert feats["cls_token"] is None

    model.reset_head(4)
    with torch.no_grad():
        assert model(x).shape == (2, 4)


def test_mhanet_reference_golden_parity_and_gradients():
    """Matches unmodified TorchEEG MHANet in float64 forward and backward."""
    model = (
        MHANet(
            n_chans=16,
            n_outputs=3,
            n_times=32,
            n_heads=4,
            bias=True,
            drop_prob=0.0,
        )
        .double()
        .eval()
    )
    _det_fill_(model)

    x = (
        (torch.cos(torch.arange(1, 2 * 16 * 32 + 1, dtype=torch.float64) * 0.23) * 0.7)
        .reshape(2, 16, 32)
        .requires_grad_(True)
    )
    out = model(x)
    out.sum().backward()

    expected = torch.tensor(_GOLDEN_OUT, dtype=torch.float64)
    torch.testing.assert_close(out, expected, atol=1e-13, rtol=1e-13)
    assert x.grad is not None
    assert abs(float(x.grad.norm().item()) - _GOLDEN_XGRAD_NORM) <= 1e-15
    assert (
        abs(
            float(model.channel_attention.qkv.weight.grad.norm().item())
            - _GOLDEN_QKV_GRAD_NORM
        )
        <= 1e-15
    )


def test_mhanet_exact_stage_equations_temperature_and_shortcut():
    """Verify MTA gating, transposed L2 channel attention + temperature, MGA residual, and STC."""
    torch.manual_seed(3)
    model = (
        MHANet(
            n_chans=8,
            n_outputs=2,
            n_times=20,
            n_heads=2,
            bias=True,
            temporal_kernels=(2, 4, 5),
            global_kernels=(3, 4),
            global_dilations=(1, 3),
            st_channels=4,
            st_kernel_size=3,
            drop_prob=0.0,
        )
        .double()
        .eval()
    )
    with torch.no_grad():
        model.channel_attention.temperature.copy_(
            torch.tensor([[[0.5]], [[2.5]]], dtype=torch.float64)
        )

    x = torch.randn(2, 8, 20, dtype=torch.float64)
    with torch.no_grad():
        actual = model(x)

        # 1. Manual MTA + Transposed Channel Attention
        x4 = x.unsqueeze(2)  # (2, 8, 1, 20)
        ca = model.channel_attention
        q, k, v = ca.qkv_dwconv(ca.qkv(x4)).chunk(3, dim=1)

        mta = ca.multiscale_temporal_attention
        mta_branches = mta.up_channel_conv(
            mta.spatio_conv(v.permute(0, 2, 1, 3)).squeeze(2)
        ).chunk(3, dim=1)
        gated_sum = torch.zeros_like(mta_branches[0])
        for br, tl, k_sz in zip(mta_branches, mta.temporal_layers, (2, 4, 5)):
            pl = (k_sz - 1) // 2
            pr = (k_sz - 1) - pl
            gate = F.elu(tl.norm(tl.multiscale_conv(F.pad(br, (pl, pr))))).mean(
                dim=-1, keepdim=True
            )
            gated_sum = gated_sum + gate * br
        v_mta = mta.project_out(gated_sum.unsqueeze(2))
        torch.testing.assert_close(mta(v), v_mta, atol=1e-13, rtol=1e-13)

        qh = F.normalize(q.reshape(2, 2, 4, 20), dim=-1)
        kh = F.normalize(k.reshape(2, 2, 4, 20), dim=-1)
        vh = v_mta.reshape(2, 2, 4, 20)
        attn = ((qh @ kh.transpose(-2, -1)) * ca.temperature).softmax(dim=-1)
        ca_expected = ca.project_out((attn @ vh).reshape(2, 8, 1, 20))
        torch.testing.assert_close(ca(x4), ca_expected, atol=1e-13, rtol=1e-13)

        # Changing temperature changes channel-attention logits, and reset_parameters restores 1.0
        ca_unit_temp = ((qh @ kh.transpose(-2, -1)) * 1.0).softmax(dim=-1)
        assert not torch.allclose(attn, ca_unit_temp)

        # 2. Manual MGA with odd and even*odd dilated asymmetric same-padding + residual shortcut
        mga_in = ca_expected.permute(0, 2, 1, 3)  # (2, 1, 8, 20)
        mga = model.multiscale_global_attention
        exp = mga.up_channel(mga.norm(mga_in))
        b0, b1 = exp.chunk(2, dim=1)
        # k=3, d=1 -> eff=2 -> symmetric pad 1; k=4, d=3 -> eff=9 -> asymmetric pad (4, 5, 4, 5)
        g0 = mga.convs[0](b0) * b0
        g1 = mga.convs[1](F.pad(b1, (4, 5, 4, 5))) * b1
        mga_expected = mga.down_channel(exp * torch.cat([g0, g1], dim=1)) + mga_in
        torch.testing.assert_close(mga(mga_in), mga_expected, atol=1e-13, rtol=1e-13)

        # 3. Manual STC + final_layer
        stc_out = model.spatiotemporal_convolution(mga_expected)
        assert stc_out.shape == (2, 4, 1, 1)
        expected = model.final_layer(stc_out.flatten(1))
        torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-13)

    model.channel_attention.reset_parameters()
    assert torch.equal(
        model.channel_attention.temperature,
        torch.ones_like(model.channel_attention.temperature),
    )


def test_mhanet_custom_hyperparameters_batch1_and_dropout():
    """bias, activation, epsilons, batch-1 BN guard, and dropout are wired."""
    no_bias = MHANet(n_chans=8, n_outputs=2, n_times=16, n_heads=2, bias=False)
    assert no_bias.channel_attention.qkv.bias is None
    assert no_bias.channel_attention.qkv_dwconv.bias is None
    assert no_bias.channel_attention.project_out.bias is None

    gelu_model = MHANet(
        n_chans=8,
        n_outputs=2,
        n_times=16,
        n_heads=2,
        dwconv_kernel_size=5,
        activation=nn.GELU,
        layer_norm_eps=1e-2,
        batch_norm_eps=1e-2,
        drop_prob=0.5,
    )
    assert gelu_model.channel_attention.qkv_dwconv.kernel_size == (5, 5)
    assert isinstance(
        gelu_model.channel_attention.multiscale_temporal_attention.temporal_layers[
            0
        ].act,
        nn.GELU,
    )
    assert isinstance(
        gelu_model.spatiotemporal_convolution.temporal_convolution[2], nn.GELU
    )
    assert isinstance(
        gelu_model.spatiotemporal_convolution.spatio_convolution[2], nn.GELU
    )
    assert (
        gelu_model.channel_attention.multiscale_temporal_attention.temporal_layers[
            0
        ].norm.eps
        == 1e-2
    )
    assert gelu_model.multiscale_global_attention.norm.eps == 1e-2
    assert gelu_model.spatiotemporal_convolution.temporal_convolution[1].eps == 1e-2

    # Batch=1 in train mode keeps BatchNorm running_mean untouched
    gelu_model.train()
    bn_before = gelu_model.multiscale_global_attention.norm.running_mean.clone()
    out_b1 = gelu_model(torch.randn(1, 8, 16))
    assert out_b1.shape == (1, 2)
    assert torch.equal(
        gelu_model.multiscale_global_attention.norm.running_mean, bn_before
    )

    # Train-mode dropout produces distinct draws on batch >= 2, eval mode is deterministic
    x = torch.randn(3, 8, 16, requires_grad=True)
    torch.manual_seed(10)
    y1 = gelu_model(x)
    torch.manual_seed(11)
    y2 = gelu_model(x)
    assert not torch.allclose(y1, y2)

    y1.sum().backward()
    for name, p in gelu_model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name

    gelu_model.eval()
    with torch.no_grad():
        assert torch.equal(gelu_model(x), gelu_model(x))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_chans": 10, "n_heads": 4}, "divisible"),
        ({"n_heads": 0}, "invalid n_heads=0"),
        ({"dwconv_kernel_size": 4}, "dwconv_kernel_size"),
        ({"global_kernels": (3, 5), "global_dilations": (1, 2, 3)}, "same length"),
        ({"n_times": 3, "st_kernel_size": 4}, "needs at least 4 time samples"),
        ({"activation": "elu"}, "nn.Module subclass"),
        ({"drop_prob": 1.2}, "invalid drop_prob"),
    ],
)
def test_mhanet_rejects_invalid_configurations(kwargs, match):
    base = {"n_chans": 8, "n_outputs": 2, "n_times": 16, "n_heads": 2}
    with pytest.raises(ValueError, match=match):
        MHANet(**{**base, **kwargs})
