# Authors: Braindecode contributors
#
# License: BSD-3

import json
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import CaMBRAIN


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


def _sample_chs_info(n_chans: int = 4) -> list[dict]:
    return [
        {
            "ch_name": f"Ch{i}",
            "kind": "eeg",
            "loc": np.array([0.5 * i - 0.75, 0.2, 0.3, *([0.0] * 9)]),
        }
        for i in range(n_chans)
    ]


def _independent_cambrain_reference(
    x: torch.Tensor,
    positions: torch.Tensor,
    sd: dict[str, torch.Tensor],
    *,
    patch_stride: int,
    n_queries: int,
    n_heads: int,
    max_pos_patches: int,
    d_state: int,
    head_dim: int,
    ssm_expand: int,
    a_floor: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Self-contained step-by-step reference using only PyTorch primitives."""
    batch, n_chans, n_times = x.shape
    embed_dim = sd["final_norm.weight"].shape[0]
    query_dim = embed_dim // n_queries
    q_head_dim = query_dim // n_heads
    d_inner = embed_dim * ssm_expand
    n_ssm_heads = d_inner // head_dim
    n_angles = d_state // 4  # rope_fraction=0.5 -> d_state / 2 rotated -> / 2 pairs

    # 1. Patch convolution + LayerNorm
    patches = F.conv1d(
        x.reshape(batch * n_chans, 1, n_times),
        sd["adapter.patch_embed.weight"],
        sd["adapter.patch_embed.bias"],
        stride=patch_stride,
    )
    n_patches = patches.shape[-1]
    patches = patches.reshape(batch, n_chans, query_dim, n_patches).permute(0, 3, 1, 2)
    patches = F.layer_norm(
        patches,
        (query_dim,),
        sd["adapter.embed_norm.weight"],
        sd["adapter.embed_norm.bias"],
        norm_eps,
    )

    # 2. 3D octave Fourier positional features [sin, cos] + pos_mlp
    angles = positions.unsqueeze(-1) * sd["adapter.freq_bands"]
    fourier = torch.stack((torch.sin(angles), torch.cos(angles)), dim=-1).flatten(-3)
    pos_h = F.gelu(
        F.linear(fourier, sd["adapter.pos_mlp.0.weight"], sd["adapter.pos_mlp.0.bias"])
    )
    pos_emb = F.layer_norm(
        pos_h,
        (query_dim,),
        sd["adapter.pos_mlp.2.weight"],
        sd["adapter.pos_mlp.2.bias"],
        norm_eps,
    )
    kv = (patches + pos_emb.unsqueeze(0).unsqueeze(0)).reshape(
        batch * n_patches, n_chans, query_dim
    )

    # 3. Cross-attention with learned queries + residual FFN + out_norm
    queries = sd["adapter.queries"]
    q_norm = F.layer_norm(
        queries,
        (query_dim,),
        sd["adapter.attn_norm.weight"],
        sd["adapter.attn_norm.bias"],
        norm_eps,
    )
    q = (
        F.linear(q_norm, sd["adapter.q_proj.weight"])
        .reshape(1, n_queries, n_heads, q_head_dim)
        .transpose(1, 2)
        .expand(batch * n_patches, -1, -1, -1)
    )
    k = (
        F.linear(kv, sd["adapter.k_proj.weight"])
        .reshape(batch * n_patches, n_chans, n_heads, q_head_dim)
        .transpose(1, 2)
    )
    v = (
        F.linear(kv, sd["adapter.v_proj.weight"])
        .reshape(batch * n_patches, n_chans, n_heads, q_head_dim)
        .transpose(1, 2)
    )
    attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q_head_dim)
    attn_out = (
        torch.matmul(torch.softmax(attn_scores, dim=-1), v)
        .transpose(1, 2)
        .reshape(batch, n_patches, n_queries, query_dim)
    )
    q_out = queries.unsqueeze(0).unsqueeze(0) + F.linear(
        attn_out, sd["adapter.o_proj.weight"], sd["adapter.o_proj.bias"]
    )
    ffn_in = F.layer_norm(
        q_out,
        (query_dim,),
        sd["adapter.ffn_norm.weight"],
        sd["adapter.ffn_norm.bias"],
        norm_eps,
    )
    ffn_mid = F.gelu(
        F.linear(ffn_in, sd["adapter.ffn.0.weight"], sd["adapter.ffn.0.bias"])
    )
    q_out = q_out + F.linear(
        ffn_mid, sd["adapter.ffn.2.weight"], sd["adapter.ffn.2.bias"]
    )
    tokens = F.layer_norm(
        q_out.reshape(batch, n_patches, embed_dim),
        (embed_dim,),
        sd["adapter.out_norm.weight"],
        sd["adapter.out_norm.bias"],
        norm_eps,
    )

    # 4. Cyclic temporal positional embedding (tau mod max_pos_patches)
    pos_idx = torch.arange(n_patches, device=x.device) % max_pos_patches
    tokens = tokens + sd["pos_embed"][:, pos_idx, :]

    # 5. Single Mamba-3 SISO recurrent layer + SwiGLU FFN
    u = F.layer_norm(
        tokens,
        (embed_dim,),
        sd["mamba_norms.0.weight"],
        sd["mamba_norms.0.bias"],
        norm_eps,
    )
    proj = F.linear(u, sd["mamba_blocks.0.in_proj.weight"])
    z, xv, b_raw, c_raw, dd_dt, dd_a, trap, ang_raw = torch.split(
        proj,
        [
            d_inner,
            d_inner,
            d_state,
            d_state,
            n_ssm_heads,
            n_ssm_heads,
            n_ssm_heads,
            n_angles,
        ],
        dim=-1,
    )
    # Verify both negative and positive dd_a branches are exercised
    assert (dd_a < 0).any() and (dd_a > 0).any()

    z = z.reshape(batch, n_patches, n_ssm_heads, head_dim)
    xv = xv.reshape(batch, n_patches, n_ssm_heads, head_dim)
    b_n = F.rms_norm(
        b_raw.reshape(batch, n_patches, 1, d_state),
        (d_state,),
        sd["mamba_blocks.0.B_norm.weight"],
        norm_eps,
    ).expand(batch, n_patches, n_ssm_heads, d_state)
    c_n = F.rms_norm(
        c_raw.reshape(batch, n_patches, 1, d_state),
        (d_state,),
        sd["mamba_blocks.0.C_norm.weight"],
        norm_eps,
    ).expand(batch, n_patches, n_ssm_heads, d_state)

    ht_a = torch.where(dd_a >= 0.0, 1.0 + dd_a, 1.0 / (1.0 - dd_a))
    decay = -ht_a.clamp(min=a_floor)
    dt = F.softplus(dd_dt + sd["mamba_blocks.0.dt_bias"])
    adt = decay * dt
    ang_rad = (
        (torch.tanh(ang_raw) * math.pi)
        .unsqueeze(2)
        .expand(batch, n_patches, n_ssm_heads, n_angles)
    )
    b_bias = sd["mamba_blocks.0.B_bias"].squeeze(1)
    c_bias = sd["mamba_blocks.0.C_bias"].squeeze(1)
    d_skip = sd["mamba_blocks.0.D"]

    angle_state = torch.zeros(batch, n_ssm_heads, n_angles, dtype=x.dtype)
    ssm_state = torch.zeros(batch, n_ssm_heads, head_dim, d_state, dtype=x.dtype)
    k_prev = torch.zeros(batch, n_ssm_heads, d_state, dtype=x.dtype)
    v_prev = torch.zeros(batch, n_ssm_heads, head_dim, dtype=x.dtype)
    two_pi = 2.0 * math.pi
    rot_dim = 2 * n_angles
    step_outs = []
    for t in range(n_patches):
        angle_state = angle_state + ang_rad[:, t] * dt[:, t].unsqueeze(-1)
        angle_state = angle_state - two_pi * torch.floor(angle_state / two_pi)
        cos_t, sin_t = torch.cos(angle_state), torch.sin(angle_state)

        q_raw = c_n[:, t] + c_bias.unsqueeze(0)
        k_raw = b_n[:, t] + b_bias.unsqueeze(0)
        qr = q_raw[..., :rot_dim].reshape(batch, n_ssm_heads, n_angles, 2)
        q_rot = torch.cat(
            (
                torch.stack(
                    (
                        qr[..., 0] * cos_t - qr[..., 1] * sin_t,
                        qr[..., 0] * sin_t + qr[..., 1] * cos_t,
                    ),
                    dim=-1,
                ).flatten(-2),
                q_raw[..., rot_dim:],
            ),
            dim=-1,
        )
        kr = k_raw[..., :rot_dim].reshape(batch, n_ssm_heads, n_angles, 2)
        k_rot = torch.cat(
            (
                torch.stack(
                    (
                        kr[..., 0] * cos_t - kr[..., 1] * sin_t,
                        kr[..., 0] * sin_t + kr[..., 1] * cos_t,
                    ),
                    dim=-1,
                ).flatten(-2),
                k_raw[..., rot_dim:],
            ),
            dim=-1,
        )

        tr_t = torch.sigmoid(trap[:, t])
        al_t = torch.exp(adt[:, t])
        be_t = (1.0 - tr_t) * dt[:, t] * al_t
        ga_t = tr_t * dt[:, t]
        v_t = xv[:, t]
        ssm_state = (
            al_t[..., None, None] * ssm_state
            + be_t[..., None, None] * (v_prev.unsqueeze(-1) * k_prev.unsqueeze(-2))
            + ga_t[..., None, None] * (v_t.unsqueeze(-1) * k_rot.unsqueeze(-2))
        )
        y_t = (
            torch.einsum("bhpn,bhn->bhp", ssm_state, q_rot)
            + d_skip[None, :, None] * v_t
        )
        step_outs.append(y_t * F.silu(z[:, t]))
        k_prev, v_prev = k_rot, v_t

    mamba_out = F.linear(
        torch.stack(step_outs, dim=1).reshape(batch, n_patches, d_inner),
        sd["mamba_blocks.0.out_proj.weight"],
    )
    tokens = tokens + mamba_out

    s_in = F.layer_norm(
        tokens,
        (embed_dim,),
        sd["swiglu_norms.0.weight"],
        sd["swiglu_norms.0.bias"],
        norm_eps,
    )
    val_gate = F.linear(s_in, sd["swiglu_blocks.0.0.weight"])
    val, gate = val_gate.chunk(2, dim=-1)
    tokens = tokens + F.linear(val * F.silu(gate), sd["swiglu_blocks.0.3.weight"])

    # 6. Final norm and last-token head
    hidden = F.layer_norm(
        tokens,
        (embed_dim,),
        sd["final_norm.weight"],
        sd["final_norm.bias"],
        norm_eps,
    )
    logits = F.linear(
        hidden[:, -1, :], sd["final_layer.weight"], sd["final_layer.bias"]
    )
    return hidden, logits


def test_strict_causality():
    """Modifying future samples after patch t0 cannot alter latent states at t <= t0."""
    torch.manual_seed(0)
    model = _small_model(n_times=160).eval()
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

    torch.testing.assert_close(
        feats_orig[:, :cutoff_patch], feats_pert[:, :cutoff_patch], atol=1e-6, rtol=1e-6
    )
    assert not torch.allclose(
        feats_orig[:, cutoff_patch:], feats_pert[:, cutoff_patch:], atol=1e-3
    )


def test_public_forward_matches_independent_recurrent_reference():
    """End-to-end public CaMBRAIN matches an independent recurrent reference to float64 precision.

    Covers 3D Fourier [sin, cos] encoding, cyclic pos_embed wrapping (n_patches > max_pos_patches),
    positive and negative heavy-tail decay branches, 2x2 rotary phase sign, exponential-trapezoidal
    discretization, SwiGLU, and final-token readout without importing any private helpers.
    """
    torch.manual_seed(7)
    model = (
        CaMBRAIN(
            n_outputs=2,
            n_chans=3,
            n_times=64,
            sfreq=256.0,
            embed_dim=16,
            n_layers=1,
            patch_size=16,
            patch_stride=16,
            n_queries=2,
            n_heads=2,
            n_freq_bands=2,
            max_pos_patches=3,
            d_state=4,
            head_dim=8,
            ssm_expand=2,
            n_ssm_groups=1,
            rope_fraction=0.5,
            init_std=0.5,
        )
        .double()
        .eval()
    )
    # Use a mix of zero and non-zero coordinates so cos(0)=1 is directly exercised.
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.4, -0.3, 0.7], [-0.5, 0.6, -0.2]], dtype=torch.float64
    )
    x = torch.randn(2, 3, 64, dtype=torch.float64)

    with torch.no_grad():
        got_feats = model(x, return_features=True, channel_positions=positions)[
            "features"
        ]
        got_logits = model(x, channel_positions=positions)
        ref_feats, ref_logits = _independent_cambrain_reference(
            x,
            positions,
            model.state_dict(),
            patch_stride=16,
            n_queries=2,
            n_heads=2,
            max_pos_patches=3,
            d_state=4,
            head_dim=8,
            ssm_expand=2,
            a_floor=1e-4,
            norm_eps=1e-5,
        )

    torch.testing.assert_close(got_feats, ref_feats, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(got_logits, ref_logits, atol=1e-12, rtol=1e-12)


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
    x_long = torch.randn(2, 7, 240)
    pos_7 = torch.randn(7, 3)
    pos_b1 = pos_7.unsqueeze(0)
    pos_batch = torch.randn(2, 7, 3)
    with torch.no_grad():
        out_default = model(x_long)
        out_pos = model(x_long, channel_positions=pos_7)
        out_b1 = model(x_long, channel_positions=pos_b1)
        out_bpos = model(x_long, channel_positions=pos_batch)
    assert out_default.shape == (2, 3)
    assert out_pos.shape == (2, 3)
    assert out_bpos.shape == (2, 3)
    torch.testing.assert_close(out_b1, out_pos)
    assert not torch.allclose(out_default, out_pos)
    assert not torch.allclose(out_pos, out_bpos)


@pytest.mark.parametrize(
    "use_chs_info", [False, True], ids=["fallback-pos", "chs-info"]
)
def test_meta_to_empty_load_state_dict_matches_cpu_bitwise(use_chs_info):
    """Meta-device build materialized via to_empty + strict load_state_dict matches CPU bitwise."""
    torch.manual_seed(5)
    extra = (
        {"n_chans": None, "chs_info": _sample_chs_info(4)}
        if use_chs_info
        else {"n_chans": 4}
    )
    cpu_model = _small_model(**extra).eval()
    with torch.device("meta"):
        meta_model = _small_model(**extra).eval()
    meta_model.to_empty(device="cpu")
    meta_model.load_state_dict(cpu_model.state_dict(), strict=True)

    x = torch.randn(2, 4, 128)
    with torch.no_grad():
        assert torch.equal(meta_model(x), cpu_model(x))


def test_config_and_hub_round_trip(tmp_path):
    """JSON config round-trip and save_pretrained/from_pretrained reproduce outputs."""
    torch.manual_seed(3)
    model = _small_model(
        n_chans=None,
        chs_info=_sample_chs_info(4),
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


def test_ch_mask_blocks_nan_signals_and_nan_coordinates():
    """Masked channels with NaN signals and NaN coordinates do not leak or receive gradients."""
    torch.manual_seed(4)
    model = _small_model().eval()
    x = torch.randn(2, 4, 128)
    pos = torch.randn(2, 4, 3)
    mask = torch.tensor([[True, True, True, False], [True, True, True, True]])

    x_masked = x.clone()
    x_masked[~mask] = float("nan")
    x_masked.requires_grad_(True)

    pos_masked = pos.clone()
    pos_masked[~mask] = float("nan")
    pos_masked.requires_grad_(True)

    out_batch = model(x_masked, ch_mask=mask, channel_positions=pos_masked)
    assert torch.isfinite(out_batch).all()
    out_batch.sum().backward()
    assert torch.isfinite(x_masked.grad[mask]).all()
    assert torch.equal(x_masked.grad[~mask], torch.zeros_like(x_masked.grad[~mask]))
    assert torch.isfinite(pos_masked.grad[mask]).all()
    assert torch.equal(pos_masked.grad[~mask], torch.zeros_like(pos_masked.grad[~mask]))

    with torch.no_grad():
        out_alone = model(x[0:1, :3], channel_positions=pos[0:1, :3])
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
        ({"rope_fraction": 0.25}, "rope_fraction"),
        ({"d_state": 2, "rope_fraction": 0.5}, "rotary pair"),
        ({"dt_min": 0.2, "dt_max": 0.1}, "dt_max"),
        ({"adapter_mlp_ratio": 0.01}, "adapter_ffn_dim"),
        ({"mlp_ratio": 0.005}, "ffn_hidden_dim"),
        ({"n_times": 8, "patch_size": 16}, "at least 16"),
        ({"n_chans": None, "chs_info": []}, "at least one channel"),
    ],
)
def test_invalid_construction_raises_value_error(bad_kwargs, match):
    """Invalid inter-parameter combinations and empty chs_info fail at construction with ValueError."""
    with pytest.raises(ValueError, match=match):
        _small_model(**bad_kwargs)


def test_runtime_input_validation():
    """Too-short inputs and mismatched channel_positions shapes (including batch) raise ValueError."""
    model = _small_model(n_times=None).eval()
    with pytest.raises(ValueError, match="at least 16 time samples"):
        model(torch.randn(1, 4, 8))
    with pytest.raises(ValueError, match="channel_positions"):
        model(torch.randn(2, 4, 64), channel_positions=torch.randn(5, 3))
    with pytest.raises(ValueError, match="channel_positions"):
        model(torch.randn(2, 4, 64), channel_positions=torch.randn(3, 4, 3))
