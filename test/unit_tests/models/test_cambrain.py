# Authors: Braindecode contributors
#
# License: BSD-3

import json
import math

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import CaMBRAIN
from braindecode.models.cambrain import (
    _apply_rotary_ssm,
    _heavy_tail_activation,
    _mamba3_siso_scan,
)


def _small_model(**kwargs):
    defaults = dict(
        n_outputs=3,
        n_chans=4,
        n_times=128,
        sfreq=256.0,
        embed_dim=64,
        n_layers=2,
        patch_size=16,
        patch_stride=16,
        n_queries=4,
        n_heads=4,
        n_freq_bands=4,
        max_pos_patches=10,
        d_state=16,
        head_dim=16,
        ssm_expand=2,
        n_ssm_groups=1,
    )
    defaults.update(kwargs)
    return CaMBRAIN(**defaults)


def test_strict_causality():
    """Modifying future samples after patch t0 cannot alter latent states at t <= t0."""
    torch.manual_seed(0)
    model = _small_model(n_times=160).eval()  # 10 patches of 16 samples
    x = torch.randn(2, 4, 160)
    x_future_perturbed = x.clone()
    cutoff_patch = 5
    cutoff_sample = cutoff_patch * 16
    x_future_perturbed[:, :, cutoff_sample:] += 50.0 * torch.randn_like(
        x_future_perturbed[:, :, cutoff_sample:]
    )

    with torch.no_grad():
        feats_orig = model(x, return_features=True)["features"]
        feats_pert = model(x_future_perturbed, return_features=True)["features"]

    # All patches strictly before the perturbation must match identically.
    torch.testing.assert_close(
        feats_orig[:, :cutoff_patch], feats_pert[:, :cutoff_patch], atol=1e-6, rtol=1e-6
    )
    # Patches at and after the perturbation must change.
    assert not torch.allclose(
        feats_orig[:, cutoff_patch:], feats_pert[:, cutoff_patch:], atol=1e-3
    )


def test_mamba3_scan_matches_recurrent_step_form():
    """Vectorized causal Mamba-3 SISO scan matches step-by-step recurrence."""
    torch.manual_seed(7)
    batch, n_steps, n_heads, head_dim, d_state, n_angles = 2, 12, 3, 4, 8, 2
    q = torch.randn(batch, n_steps, n_heads, d_state, dtype=torch.float64)
    k = torch.randn(batch, n_steps, n_heads, d_state, dtype=torch.float64)
    v = torch.randn(batch, n_steps, n_heads, head_dim, dtype=torch.float64)
    z = torch.randn(batch, n_steps, n_heads, head_dim, dtype=torch.float64)
    dt = torch.nn.functional.softplus(
        torch.randn(batch, n_heads, n_steps, dtype=torch.float64)
    )
    decay = -_heavy_tail_activation(
        torch.randn(batch, n_heads, n_steps, dtype=torch.float64)
    ).clamp(min=1e-4)
    adt = decay * dt
    trap = torch.randn(batch, n_heads, n_steps, dtype=torch.float64)
    q_bias = torch.randn(n_heads, d_state, dtype=torch.float64)
    k_bias = torch.randn(n_heads, d_state, dtype=torch.float64)
    angles = torch.randn(batch, n_steps, n_heads, n_angles, dtype=torch.float64)
    d_skip = torch.randn(n_heads, dtype=torch.float64)

    y_parallel = _mamba3_siso_scan(
        q, k, v, adt, dt, trap, q_bias, k_bias, angles, d_skip, z
    )

    # Independent step-by-step recurrent evaluation of the Mamba-3 equations.
    angle_state = torch.zeros(batch, n_heads, n_angles, dtype=torch.float64)
    ssm_state = torch.zeros(batch, n_heads, head_dim, d_state, dtype=torch.float64)
    k_prev = torch.zeros(batch, n_heads, d_state, dtype=torch.float64)
    v_prev = torch.zeros(batch, n_heads, head_dim, dtype=torch.float64)
    two_pi = 2.0 * math.pi
    step_outputs = []
    for t in range(n_steps):
        dt_t = dt[:, :, t]
        trap_t = torch.sigmoid(trap[:, :, t])
        alpha_t = torch.exp(adt[:, :, t])
        beta_t = (1.0 - trap_t) * dt_t * alpha_t
        gamma_t = trap_t * dt_t

        angle_state = angle_state + (
            torch.tanh(angles[:, t]) * math.pi
        ) * dt_t.unsqueeze(-1)
        angle_state = angle_state - two_pi * torch.floor(angle_state / two_pi)
        cos_t = torch.cos(angle_state).unsqueeze(1)
        sin_t = torch.sin(angle_state).unsqueeze(1)
        q_t = _apply_rotary_ssm(
            (q[:, t] + q_bias.unsqueeze(0)).unsqueeze(1), cos_t, sin_t
        ).squeeze(1)
        k_t = _apply_rotary_ssm(
            (k[:, t] + k_bias.unsqueeze(0)).unsqueeze(1), cos_t, sin_t
        ).squeeze(1)
        v_t = v[:, t]

        ssm_state = (
            alpha_t[..., None, None] * ssm_state
            + beta_t[..., None, None] * (v_prev.unsqueeze(-1) * k_prev.unsqueeze(-2))
            + gamma_t[..., None, None] * (v_t.unsqueeze(-1) * k_t.unsqueeze(-2))
        )
        y_t = (
            torch.einsum("bhpn,bhn->bhp", ssm_state, q_t) + d_skip[None, :, None] * v_t
        )
        step_outputs.append(y_t * torch.nn.functional.silu(z[:, t]))
        k_prev, v_prev = k_t, v_t

    y_recurrent = torch.stack(step_outputs, dim=1)
    torch.testing.assert_close(y_parallel, y_recurrent, atol=1e-12, rtol=1e-12)


def test_return_features_and_reset_head():
    """return_features exposes per-patch states and last-token embedding; reset_head updates logits."""
    torch.manual_seed(1)
    model = _small_model(n_outputs=2, n_times=128).eval()
    x = torch.randn(2, 4, 128)
    with torch.no_grad():
        feats = model(x, return_features=True)
        logits = model(x)

    assert feats["features"].shape == (2, 8, 64)
    assert feats["embedding"].shape == (2, 64)
    assert feats["cls_token"] is None
    torch.testing.assert_close(feats["embedding"], feats["features"][:, -1, :])
    torch.testing.assert_close(logits, model.final_layer(feats["embedding"]))

    model.reset_head(5)
    assert model.n_outputs == 5
    with torch.no_grad():
        assert model(x).shape == (2, 5)


def test_cyclic_pos_embed_and_variable_channels():
    """Longer streams wrap cyclic pos_embed cleanly; arbitrary channel counts and positions work."""
    torch.manual_seed(2)
    model = _small_model(max_pos_patches=6).eval()
    # 15 patches > max_pos_patches=6 wraps indices cleanly via tau mod 6.
    x_long = torch.randn(2, 7, 240)
    pos_7 = torch.randn(7, 3)
    pos_batch = torch.randn(2, 7, 3)
    with torch.no_grad():
        out_default = model(x_long)
        out_pos = model(x_long, channel_positions=pos_7)
        out_bpos = model(x_long, channel_positions=pos_batch)
    assert out_default.shape == (2, 3)
    assert out_pos.shape == (2, 3)
    assert out_bpos.shape == (2, 3)
    assert not torch.allclose(out_default, out_pos)
    assert not torch.allclose(out_pos, out_bpos)


def test_config_and_hub_round_trip(tmp_path):
    """JSON config round-trip and save_pretrained/from_pretrained reproduce outputs."""
    torch.manual_seed(3)
    chs = [
        {
            "ch_name": f"Ch{i}",
            "kind": "eeg",
            "loc": np.array([0.5 * i - 0.75, 0.2, 0.3, *([0.0] * 9)]),
        }
        for i in range(4)
    ]
    model = _small_model(
        n_chans=None,
        chs_info=chs,
        patch_stride=8,
        rope_fraction=1.0,
        n_ssm_groups=2,
        activation=nn.SiLU,
        ffn_activation=nn.GELU,
    ).eval()
    x = torch.randn(2, 4, 128)
    with torch.no_grad():
        expected = model(x)

    cfg = json.loads(json.dumps(model.get_config()))
    rebuilt = CaMBRAIN.from_config(cfg).eval()
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(x), expected)

    model.save_pretrained(tmp_path)
    loaded = CaMBRAIN.from_pretrained(tmp_path).eval()
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), expected)


def test_ch_mask_matches_unpadded_and_blocks_nan_gradients():
    """Masked channels with NaN values do not affect real channels or receive gradients."""
    torch.manual_seed(4)
    model = _small_model().eval()
    x = torch.randn(2, 4, 128)
    mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    x_masked = x.clone()
    x_masked[~mask] = float("nan")
    x_masked.requires_grad_(True)

    out_batch = model(x_masked, ch_mask=mask)
    out_batch.sum().backward()
    assert torch.isfinite(x_masked.grad[mask]).all()
    assert torch.equal(x_masked.grad[~mask], torch.zeros_like(x_masked.grad[~mask]))

    with torch.no_grad():
        out_alone = model(x[0:1, :3])
    torch.testing.assert_close(out_batch[0:1].detach(), out_alone, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "bad_kwargs, match",
    [
        ({"embed_dim": 66, "n_queries": 4}, "divisible"),
        ({"embed_dim": 64, "n_queries": 4, "n_heads": 3}, "divisible"),
        ({"embed_dim": 64, "ssm_expand": 2, "head_dim": 24}, "divisible"),
        (
            {"embed_dim": 64, "ssm_expand": 2, "head_dim": 16, "n_ssm_groups": 3},
            "divisible",
        ),
        ({"d_state": 2, "rope_fraction": 0.5}, "rotary pair"),
        ({"dt_min": 0.2, "dt_max": 0.1}, "dt_max"),
        ({"adapter_mlp_ratio": 0.01}, "adapter_ffn_dim"),
        ({"mlp_ratio": 0.005}, "ffn_hidden_dim"),
        ({"n_times": 8, "patch_size": 16}, "at least 16"),
    ],
)
def test_invalid_construction_raises_value_error(bad_kwargs, match):
    """Invalid inter-parameter combinations fail at construction with ValueError."""
    with pytest.raises(ValueError, match=match):
        _small_model(**bad_kwargs)


def test_runtime_input_validation():
    """Too-short inputs and mismatched channel_positions shapes raise ValueError."""
    model = _small_model(n_times=None).eval()
    with pytest.raises(ValueError, match="at least 16 time samples"):
        model(torch.randn(1, 4, 8))
    with pytest.raises(ValueError, match="channel_positions"):
        model(torch.randn(1, 4, 64), channel_positions=torch.randn(5, 3))
