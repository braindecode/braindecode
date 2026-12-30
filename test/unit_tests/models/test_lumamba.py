# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Tests for LuMamba: selective scan, bidirectionality, topology invariance,
masking, padding modes, validation, and reset hooks."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from braindecode.models import LuMamba
from braindecode.models.lumamba import _selective_scan


def _chs_info(n_chans: int, seed: int = 0) -> list[dict]:
    """Synthetic 3-D EEG electrode locations on a head-sized sphere."""
    rng = np.random.default_rng(seed)
    positions = rng.normal(scale=0.07, size=(n_chans, 3))
    return [
        {"ch_name": f"E{i}", "kind": "eeg", "loc": np.r_[positions[i], np.zeros(9)]}
        for i in range(n_chans)
    ]


def _tiny_lumamba(**kwargs) -> LuMamba:
    defaults = dict(
        n_outputs=3,
        n_chans=4,
        n_times=80,
        patch_size=16,
        num_queries=2,
        embed_dim=16,
        n_layers=2,
        num_heads=2,
        mlp_ratio=2.0,
        expand=2,
        d_state=4,
        d_conv=3,
        num_query_layers=2,
        drop_prob=0.0,
        drop_prob_head=0.0,
    )
    defaults.update(kwargs)
    return LuMamba(**defaults).eval()


def _reference_recurrence(x, dt, a_neg, b_ssm, c_ssm, d_skip):
    """Step-by-step float64 Mamba-1 recurrence without vectorized precomputation."""
    state = x.new_zeros(x.shape[0], x.shape[2], a_neg.shape[1])
    ys = []
    for step in range(x.shape[1]):
        decay = torch.exp(dt[:, step].unsqueeze(-1) * a_neg)
        drive = (dt[:, step] * x[:, step]).unsqueeze(-1) * b_ssm[:, step].unsqueeze(1)
        state = decay * state + drive
        ys.append(
            (state * c_ssm[:, step].unsqueeze(1)).sum(dim=-1) + d_skip * x[:, step]
        )
    return torch.stack(ys, dim=1)


@pytest.mark.parametrize("n_steps", [1, 5, 17])
def test_selective_scan_matches_reference_recurrence(n_steps):
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(2, n_steps, 6, generator=gen, dtype=torch.float64)
    dt = 0.01 + 0.05 * torch.rand(2, n_steps, 6, generator=gen, dtype=torch.float64)
    a_neg = -(0.1 + 0.5 * torch.rand(6, 4, generator=gen, dtype=torch.float64))
    b_ssm = torch.randn(2, n_steps, 4, generator=gen, dtype=torch.float64)
    c_ssm = torch.randn(2, n_steps, 4, generator=gen, dtype=torch.float64)
    d_skip = torch.randn(6, generator=gen, dtype=torch.float64)

    got = _selective_scan(x, dt, a_neg, b_ssm, c_ssm, d_skip)
    expected = _reference_recurrence(x, dt, a_neg, b_ssm, c_ssm, d_skip)
    torch.testing.assert_close(got, expected, rtol=1e-13, atol=1e-13)


def test_unidirectional_is_causal_and_bidirectional_couples_future_patches():
    torch.manual_seed(0)
    seq1 = torch.randn(1, 5, 32)
    seq2 = seq1.clone()
    seq2[:, -1, :] += torch.linspace(0.5, 2.5, 32)

    uni = _tiny_lumamba(n_times=64, bidirectional=False)
    assert all(blk.mamba_rev is None for blk in uni.mamba_blocks)
    with torch.no_grad():
        u1 = uni.mamba_blocks[0](seq1)
        u2 = uni.mamba_blocks[0](seq2)
    # Unidirectional Mamba is strictly causal: earlier steps cannot see step -1.
    torch.testing.assert_close(u1[:, :-1], u2[:, :-1], rtol=0, atol=0)
    assert not torch.allclose(u1[:, -1], u2[:, -1])

    bi_add = _tiny_lumamba(n_times=64, bidirectional=True, bidirectional_strategy="add")
    bi_mul = _tiny_lumamba(
        n_times=64, bidirectional=True, bidirectional_strategy="ew_multiply"
    )
    bi_mul.load_state_dict(bi_add.state_dict())
    with torch.no_grad():
        b1 = bi_add.mamba_blocks[0](seq1)
        b2 = bi_add.mamba_blocks[0](seq2)
        m1 = bi_mul.mamba_blocks[0](seq1)
    # Reverse scan propagates the last-step change back to step 0.
    assert not torch.allclose(b1[:, 0], b2[:, 0])
    # Elementwise multiplication combines branches differently from addition.
    assert not torch.allclose(b1, m1)

    # Full forward differs across bidirectional=False, "add", and "ew_multiply".
    x = torch.randn(2, 4, 64)
    with torch.no_grad():
        y_uni = uni(x)
        y_add = bi_add(x)
        y_mul = bi_mul(x)
    assert y_uni.shape == y_add.shape == y_mul.shape == (2, 3)
    assert not torch.allclose(y_add, y_mul)


def test_channel_permutation_invariance_and_coordinate_sensitivity():
    torch.manual_seed(0)
    chs = _chs_info(5, seed=7)
    order = [3, 0, 4, 1, 2]
    model = _tiny_lumamba(n_chans=None, chs_info=chs)
    permuted = _tiny_lumamba(n_chans=None, chs_info=[chs[i] for i in order])
    permuted.load_state_dict(model.state_dict())

    x = torch.randn(2, 5, 80)
    with torch.no_grad():
        out_orig = model(x)
        out_perm = permuted(x[:, order])
    torch.testing.assert_close(out_orig, out_perm, rtol=1e-5, atol=1e-5)

    # Non-uniform coordinate shift (not a constant offset, which min-max removes)
    # must alter the representation.
    pos = (
        torch.as_tensor(np.stack([c["loc"][:3] for c in chs]), dtype=torch.float32)
        .unsqueeze(0)
        .expand(2, -1, -1)
    )
    shifted_pos = pos + torch.linspace(-0.05, 0.08, 15).reshape(1, 5, 3)
    with torch.no_grad():
        out_shifted = model(x, pos=shifted_pos)
    assert not torch.allclose(out_orig, out_shifted)

    # Topology invariance: same weights run directly on a different channel count.
    with torch.no_grad():
        out_more = model(torch.randn(2, 7, 80))
    assert out_more.shape == (2, 3) and torch.isfinite(out_more).all()


def test_ch_mask_matches_unpadded_recording_and_zeroes_padding_grad():
    torch.manual_seed(0)
    chs = _chs_info(5, seed=3)
    model = _tiny_lumamba(n_chans=None, chs_info=chs)
    x = torch.randn(2, 5, 80)
    mask = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, True]]
    )
    x_padded = x.clone()
    x_padded[~mask] = float("nan")
    x_padded.requires_grad_(True)

    out_batched = model(x_padded, ch_mask=mask)
    out_batched.sum().backward()
    assert torch.equal(x_padded.grad[~mask], torch.zeros_like(x_padded.grad[~mask]))
    assert torch.isfinite(x_padded.grad[mask]).all()

    with torch.no_grad():
        alone_0 = model(x[0:1, :3])
        alone_1 = model(x[1:2, :5])
    torch.testing.assert_close(out_batched[0:1].detach(), alone_0, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_batched[1:2].detach(), alone_1, rtol=1e-5, atol=1e-5)


def test_on_non_divisible_modes():
    torch.manual_seed(0)
    x_div = torch.randn(2, 4, 64)
    ref = _tiny_lumamba(n_times=64, on_non_divisible="pad")
    for mode in ("crop", "error"):
        other = _tiny_lumamba(n_times=64, on_non_divisible=mode)
        other.load_state_dict(ref.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(other(x_div), ref(x_div), rtol=0, atol=0)

    x_odd = torch.randn(2, 4, 70)
    pad_model = _tiny_lumamba(n_times=70, on_non_divisible="pad")
    pad_ref = _tiny_lumamba(n_times=80, on_non_divisible="pad")
    pad_ref.load_state_dict(pad_model.state_dict())
    crop_model = _tiny_lumamba(n_times=70, on_non_divisible="crop")
    crop_model.load_state_dict(pad_model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(
            pad_model(x_odd), pad_ref(F.pad(x_odd, (0, 10))), rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            crop_model(x_odd), pad_ref(x_odd[..., :64]), rtol=1e-5, atol=1e-5
        )
    with pytest.raises(ValueError, match="divisible"):
        _tiny_lumamba(n_times=70, on_non_divisible="error")


def test_architecture_parameters_control_layer_shapes_and_activation():
    model = _tiny_lumamba(
        num_queries=3,
        embed_dim=32,
        n_layers=3,
        expand=3,
        d_state=5,
        d_conv=5,
        dt_rank=7,
        num_query_layers=4,
        patch_norm_groups=2,
        activation=nn.SiLU,
    )
    assert model.d_model == 96
    assert len(model.mamba_blocks) == 3 and len(model.norm_layers) == 3
    assert len(model.cross_attn.query_self_attn.layers) == 4
    fwd = model.mamba_blocks[0].mamba_fwd
    assert fwd.in_proj.weight.shape == (2 * 3 * 96, 96)
    assert fwd.conv1d.weight.shape == (3 * 96, 1, 5)
    assert fwd.x_proj.weight.shape == (7 + 2 * 5, 3 * 96)
    assert fwd.dt_proj.weight.shape == (3 * 96, 7)
    assert fwd.A_log.shape == (3 * 96, 5)
    assert isinstance(model.patch_embed.proj_in[2], nn.SiLU)

    # Default dt_rank follows ceil(d_model / 16)
    default_rank = _tiny_lumamba(num_queries=3, embed_dim=32)
    assert default_rank.dt_rank == math.ceil(96 / 16)
    with torch.no_grad():
        out = model(torch.randn(2, 4, 80))
    assert out.shape == (2, 3) and torch.isfinite(out).all()


def test_reset_head_and_reset_parameters():
    torch.manual_seed(0)
    model = _tiny_lumamba(n_outputs=2, dt_min=1e-3, dt_max=1e-1).double()
    model.reset_head(5)
    assert model.n_outputs == 5
    assert model.get_config()["n_outputs"] == 5
    assert not model.final_layer.training
    with torch.no_grad():
        out = model(torch.randn(2, 4, 80, dtype=torch.float64))
    assert out.shape == (2, 5) and out.dtype == torch.float64

    with torch.no_grad():
        for param in model.parameters():
            param.fill_(float("nan"))
    model.reset_parameters()
    assert all(p.isfinite().all() for p in model.parameters())
    # Verify Mamba SSM-specific initialization survived _init_parameters().
    fwd = model.mamba_blocks[0].mamba_fwd
    dt_vals = F.softplus(fwd.dt_proj.bias)
    assert (dt_vals >= 1e-4 - 1e-6).all() and (dt_vals <= 1e-1 + 1e-6).all()
    expected_a = torch.log(torch.arange(1, 5, dtype=torch.float64)).expand_as(fwd.A_log)
    torch.testing.assert_close(fwd.A_log, expected_a)
    torch.testing.assert_close(fwd.D, torch.ones_like(fwd.D))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"embed_dim": 16, "num_heads": 3}, "embed_dim"),
        ({"embed_dim": 16, "patch_norm_groups": 3}, "patch_norm_groups"),
        ({"dt_min": 0.2, "dt_max": 0.1}, "dt_min"),
        ({"patch_size": 10}, "patch_size"),
        ({"bidirectional_strategy": "concat"}, "bidirectional_strategy"),
        (
            {
                "n_chans": None,
                "chs_info": [
                    {
                        "ch_name": "E0",
                        "kind": "eeg",
                        "loc": np.r_[0.05, 0.0, 0.05, np.zeros(9)],
                    },
                    {"ch_name": "E1", "kind": "eeg", "loc": np.zeros(12)},
                ],
            },
            "E1",
        ),
    ],
    ids=["heads", "norm_groups", "dt_bounds", "patch_size", "strategy", "partial_locs"],
)
def test_invalid_configuration_raises(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _tiny_lumamba(**kwargs)
