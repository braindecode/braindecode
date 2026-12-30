# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for SlimSeiz."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import SlimSeiz


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=6,
        n_outputs=4,
        embed_dim=16,
        depth=3,
        stem_kernel_size=5,
        kernel_size=5,
        dilation_base=2,
        se_reduction=4,
        min_squeeze_channels=4,
        drop_prob=0.0,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.15 * torch.sin(flat * 0.37 + (idx + 1) * 0.41)
            if param.ndim >= 2:
                vals = vals + 0.08 * torch.cos(flat * 0.19 - idx * 0.29)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.weight.fill_(1.0)
                m.bias.zero_()
                m.running_mean.zero_()
                m.running_var.fill_(1.0)


def test_slimseiz_default_params_return_features_and_reset_head():
    default_model = SlimSeiz(n_chans=22, n_outputs=4).eval()
    assert sum(p.numel() for p in default_model.parameters()) == 104_740

    wide = SlimSeiz(n_chans=8, n_outputs=3, embed_dim=128).eval()
    with torch.no_grad():
        y_wide = wide(torch.randn(2, 8, 64))
    assert y_wide.shape == (2, 3)
    assert torch.isfinite(y_wide).all()

    model = SlimSeiz(**_small_kwargs(head_hidden_dim=12)).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 6 * 65, dtype=torch.float64) * 0.17).reshape(
        2, 6, 65
    )
    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
        expected = model.final_layer(feats["features"])
    assert out.shape == (2, 4)
    assert feats["features"].shape == (2, 12)
    assert feats["backbone_features"].shape == (2, 32)
    assert feats["embedding"].shape == (2, 12)
    assert feats["cls_token"] is None
    assert torch.equal(out, expected)

    # Free time axis: different window lengths (down to T=1) run cleanly
    with torch.no_grad():
        y_one = model(x[:, :, :1])
        y_short = model(x[:, :, :19])
        y_long = model(torch.cat((x, x), dim=-1))
    assert y_one.shape == (2, 4) and torch.isfinite(y_one).all()
    assert y_short.shape == (2, 4)
    assert y_long.shape == (2, 4)
    assert torch.isfinite(y_short).all() and torch.isfinite(y_long).all()

    # reset_head swaps final_layer cleanly for a new class count
    model.reset_head(7)
    with torch.no_grad():
        assert model(x).shape == (2, 7)


def test_slimseiz_construction_and_input_validation():
    with pytest.raises(ValueError, match="activation"):
        SlimSeiz(**_small_kwargs(activation=nn.GELU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="head_activation"):
        SlimSeiz(**_small_kwargs(head_activation=nn.ELU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SlimSeiz(**_small_kwargs(stem_kernel_size=6))
    with pytest.raises(ValueError):
        SlimSeiz(**_small_kwargs(kernel_size=4))
    with pytest.raises(ValueError):
        SlimSeiz(**_small_kwargs(embed_dim=0))
    with pytest.raises(ValueError):
        SlimSeiz(**_small_kwargs(depth=0))
    with pytest.raises(ValueError):
        SlimSeiz(**_small_kwargs(dilation_base=0))
    with pytest.raises(ValueError):
        SlimSeiz(**_small_kwargs(se_reduction=0))
    with pytest.raises(ValueError):
        SlimSeiz(**_small_kwargs(min_squeeze_channels=0))
    with pytest.raises(ValueError):
        SlimSeiz(**_small_kwargs(drop_prob=-0.1))

    model = SlimSeiz(**_small_kwargs()).eval()
    with pytest.raises(ValueError, match="3-D"):
        model(torch.randn(2, 6))
    with pytest.raises(ValueError, match="channel"):
        model(torch.randn(2, 5, 40))


def test_slimseiz_gated_dilated_unit_and_se_bottleneck():
    model = (
        SlimSeiz(
            **_small_kwargs(
                embed_dim=20,
                depth=3,
                kernel_size=5,
                dilation_base=2,
                se_reduction=4,
                min_squeeze_channels=4,
            )
        )
        .double()
        .eval()
    )
    _det_fill_(model)

    # Dilations grow exponentially as dilation_base ** idx with symmetric padding
    dilations = [b.depthwise.dilation[0] for b in model.blocks]
    paddings = [b.depthwise.padding[0] for b in model.blocks]
    assert dilations == [1, 2, 4]
    assert paddings == [2, 4, 8]
    # SE bottleneck = max(4, 20 // 4) = 5; clamped case = max(6, 12 // 4) = 6
    assert model.blocks[0].channel_gate[1].out_channels == 5
    clamped = SlimSeiz(
        **_small_kwargs(embed_dim=12, se_reduction=4, min_squeeze_channels=6)
    )
    assert clamped.blocks[0].channel_gate[1].out_channels == 6

    # Exact float64 unit math: residual + SE(norm(pointwise(tanh(v) * sigmoid(g))))
    unit = model.blocks[1]
    z = torch.cos(torch.arange(2 * 20 * 37, dtype=torch.float64) * 0.23).reshape(
        2, 20, 37
    )
    with torch.no_grad():
        val, gate = unit.depthwise(z).chunk(2, dim=1)
        gated = torch.tanh(val) * torch.sigmoid(gate)
        mixed = unit.norm(unit.pointwise(gated))
        se = unit.channel_gate(mixed)
        expected = z + mixed * se
        actual = unit(z)
    assert torch.allclose(actual, expected, atol=1e-14, rtol=0.0)
    # Prove residual, gating, and SE each have non-trivial effect
    assert not torch.allclose(actual, mixed * se, atol=1e-4)
    assert not torch.allclose(actual, z + mixed, atol=1e-4)


def test_slimseiz_projection_dual_pooling_head_and_train_guards():
    model = SlimSeiz(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 6 * 53, dtype=torch.float64) * 0.31).reshape(
        2, 6, 53
    )
    with torch.no_grad():
        h = model.proj(model.blocks(model.stem(x)))
        expected_pool = torch.cat((h.mean(dim=-1), h.amax(dim=-1)), dim=1)
        expected_head = model.head_mlp(expected_pool)
        expected_logits = model.final_layer(expected_head)
        feats = model(x, return_features=True)
        actual_logits = model(x)
    assert torch.allclose(
        feats["backbone_features"], expected_pool, atol=1e-14, rtol=0.0
    )
    assert torch.allclose(feats["features"], expected_head, atol=1e-14, rtol=0.0)
    assert torch.allclose(actual_logits, expected_logits, atol=1e-14, rtol=0.0)
    # Mean and max halves are distinct and non-redundant
    half = model.embed_dim
    assert not torch.allclose(
        feats["backbone_features"][:, :half],
        feats["backbone_features"][:, half:],
        atol=1e-4,
    )
    # head_mlp applies head_activation (ELU) before final_layer
    with torch.no_grad():
        linear_only = model.head_mlp[0](expected_pool)
    assert not torch.allclose(feats["features"], linear_only, atol=1e-4)

    # Train-mode dropout stochastically perturbs outputs (both blocks & head)
    m_drop = SlimSeiz(**_small_kwargs(drop_prob=0.5)).train()
    x_tr = torch.randn(3, 6, 53)
    torch.manual_seed(1)
    y1 = m_drop(x_tr)
    torch.manual_seed(2)
    y2 = m_drop(x_tr)
    assert not torch.allclose(y1, y2)

    # Batch size 1 (including T=1) in train mode succeeds via BatchNorm guard
    # without mutating running BatchNorm tracking counters
    tracked_before = int(m_drop.stem[1].num_batches_tracked.item())
    y_b1 = m_drop(torch.randn(1, 6, 1))
    assert y_b1.shape == (1, 4) and torch.isfinite(y_b1).all()
    assert int(m_drop.stem[1].num_batches_tracked.item()) == tracked_before
