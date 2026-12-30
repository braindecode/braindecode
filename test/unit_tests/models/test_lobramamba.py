# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical tests for :class:`braindecode.models.LoBrAMamba`."""

from __future__ import annotations

import mne
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import LoBrAMamba
from braindecode.models.util import _fnirs_chs_info


def _build_small(**kwargs) -> LoBrAMamba:
    defaults = dict(
        n_chans=6,
        n_outputs=3,
        n_times=20,
        embed_dim=16,
        n_layers=2,
        d_state=8,
        d_conv=1,
        expand=2,
    )
    defaults.update(kwargs)
    return LoBrAMamba(**defaults).eval()


def test_hypersignal_derivation_matches_precomputed_and_forward_hypersignals():
    """``compute_hypersignals=True`` derives ``[HbO, HbR, HbO+HbR, HbO-HbR]``
    and matches both ``compute_hypersignals=False`` and ``forward_hypersignals``
    to float64 machine precision."""
    torch.manual_seed(0)
    m_auto = _build_small(n_chans=6, compute_hypersignals=True).double()
    m_pre = _build_small(n_chans=12, compute_hypersignals=False).double()
    m_pre.load_state_dict(m_auto.state_dict())

    hbo = torch.randn(2, 3, 20, dtype=torch.float64)
    hbr = torch.randn(2, 3, 20, dtype=torch.float64)
    x_pairs = torch.cat((hbo, hbr), dim=1)
    hbt = hbo + hbr
    hbd = hbo - hbr
    x_pre = torch.cat((hbo, hbr, hbt, hbd), dim=1)
    x_4stream = torch.stack((hbo, hbr, hbt, hbd), dim=1)

    with torch.no_grad():
        out_auto = m_auto(x_pairs)
        out_pre = m_pre(x_pre)
        out_4s = m_auto.forward_hypersignals(x_4stream)
        feats_auto = m_auto(x_pairs, return_features=True)["features"]
        feats_4s = m_auto.forward_hypersignals(x_4stream, return_features=True)[
            "features"
        ]

    torch.testing.assert_close(out_auto, out_pre, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(out_auto, out_4s, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(feats_auto, feats_4s, rtol=0.0, atol=1e-12)

    # Swapping HbT and HbD must change the output (verifies exact group order).
    swapped = torch.stack((hbo, hbr, hbd, hbt), dim=1)
    with torch.no_grad():
        assert not torch.allclose(m_auto.forward_hypersignals(swapped), out_4s)


def test_interleaved_chs_info_and_channel_order_match_stacked():
    """MNE interleaved ``chs_info`` and explicit ``channel_order='interleaved'``
    reproduce stacked-order outputs on permuted HbO/HbR inputs."""
    torch.manual_seed(1)
    stacked = LoBrAMamba(
        chs_info=_fnirs_chs_info(4),
        n_outputs=2,
        n_times=24,
        embed_dim=16,
        n_layers=1,
    ).eval()
    interleaved_info = LoBrAMamba(
        chs_info=_fnirs_chs_info(4, interleaved=True),
        n_outputs=2,
        n_times=24,
        embed_dim=16,
        n_layers=1,
    ).eval()
    interleaved_explicit = LoBrAMamba(
        n_chans=8,
        n_outputs=2,
        n_times=24,
        embed_dim=16,
        n_layers=1,
        channel_order="interleaved",
    ).eval()
    interleaved_info.load_state_dict(stacked.state_dict())
    interleaved_explicit.load_state_dict(stacked.state_dict())

    x_stacked = torch.randn(2, 8, 24)
    x_interleaved = x_stacked.reshape(2, 2, 4, 24).transpose(1, 2).reshape(2, 8, 24)

    with torch.no_grad():
        y_stacked = stacked(x_stacked)
        torch.testing.assert_close(
            interleaved_info(x_interleaved), y_stacked, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            interleaved_explicit(x_interleaved), y_stacked, rtol=0.0, atol=0.0
        )


def test_sba_applies_independent_per_group_instance_norm():
    """Adding a constant offset to one hemoglobin group changes ``x_shared``
    (fed to ``shared_branch``) but leaves per-group normalized ``x_hyper``
    invariant because ``InstanceNorm2d`` normalizes each group separately."""
    torch.manual_seed(2)
    model = _build_small(n_chans=6, embed_dim=12, n_layers=1).double()
    x_4s = torch.randn(2, 4, 3, 20, dtype=torch.float64)
    x_shifted = x_4s.clone()
    # Add a large constant shift only to HbO (group 0) across optodes and time.
    x_shifted[:, 0] = x_shifted[:, 0] + 50.0

    with torch.no_grad():
        shared_ref, hyper_ref = model.sba(x_4s)
        shared_shift, hyper_shift = model.sba(x_shifted)

    # conv_1xs(HbO + c) shifts all optodes of group 0 by the same constant ->
    # per-group InstanceNorm2d cancels it completely, whereas x_shared changes.
    torch.testing.assert_close(hyper_shift, hyper_ref, rtol=1e-10, atol=1e-10)
    assert (shared_shift - shared_ref).abs().max().item() > 1.0


def test_hl_and_shared_branch_both_contribute_to_features_and_logits():
    """``return_features=True`` concatenates ``[x_hl (4*C_opt), x_branch (D)]``
    and ``final_layer`` reads both halves."""
    torch.manual_seed(3)
    model = _build_small(n_chans=6, embed_dim=16, n_layers=1).double()
    x = torch.randn(2, 6, 20, dtype=torch.float64)
    n_hyper = 4 * model.n_optodes

    with torch.no_grad():
        feats = model(x, return_features=True)
        base_f = feats["features"]
        base_y = model(x)
        assert base_f.shape == (2, n_hyper + model.embed_dim)
        assert feats["cls_token"] is None
        torch.testing.assert_close(model.final_layer(base_f), base_y, rtol=0, atol=0)

        # Verify shared_branch applies both sigmoid activations (outputs strictly in (0, 1))
        # and matches the explicit BN -> Sigmoid -> DWSConv -> BN -> Sigmoid formula.
        hbo, hbr = x[:, :3], x[:, 3:]
        x_shared, _ = model.sba(torch.stack((hbo, hbr, hbo + hbr, hbo - hbr), dim=1))
        sb = model.shared_branch
        expected_branch = torch.sigmoid(
            sb.bn2(sb.conv2(torch.sigmoid(sb.bn1(x_shared))))
        ).flatten(1)
        torch.testing.assert_close(
            base_f[:, n_hyper:], expected_branch, rtol=0.0, atol=1e-12
        )
        assert (base_f[:, n_hyper:] > 0.0).all() and (base_f[:, n_hyper:] < 1.0).all()

        # Perturb only shared_branch -> only the tail embed_dim features move.
        model.shared_branch.conv2.point_conv.bias.add_(2.5)
        f_branch = model(x, return_features=True)["features"]
        torch.testing.assert_close(f_branch[:, :n_hyper], base_f[:, :n_hyper])
        assert (f_branch[:, n_hyper:] - base_f[:, n_hyper:]).abs().max().item() > 1e-3

        # Perturb only HL -> only the first 4*n_optodes features move.
        model.hl.norms[0].bias.add_(3.0)
        f_hl = model(x, return_features=True)["features"]
        assert (f_hl[:, :n_hyper] - f_branch[:, :n_hyper]).abs().max().item() > 1e-2
        torch.testing.assert_close(f_hl[:, n_hyper:], f_branch[:, n_hyper:])


@pytest.mark.parametrize("d_conv", [1, 3])
def test_selective_ssm_matches_reference_recurrence_and_is_causal(d_conv):
    """Pure-PyTorch Mamba-1 layer matches step-by-step selective scan equations
    in float64 to <= 1e-12 and preserves strict causality along the sequence."""
    torch.manual_seed(4)
    model = _build_small(
        n_chans=6, embed_dim=12, n_layers=1, d_state=6, d_conv=d_conv, expand=2
    ).double()
    ssm = model.hl.ssm_layers[0]
    u = torch.randn(2, 12, 12, dtype=torch.float64)

    with torch.no_grad():
        actual = ssm(u)

        # Independent reference selective-scan computation (mamba_ssm.Mamba math)
        bsz, seq_len, _ = u.shape
        x_in, z_in = ssm.in_proj(u).chunk(2, dim=-1)
        x_conv = F.silu(ssm.conv1d(x_in.transpose(1, 2))[..., :seq_len]).transpose(1, 2)
        x_dbl = ssm.x_proj(x_conv)
        dt_raw, b_mat, c_mat = torch.split(
            x_dbl, [ssm.dt_rank, ssm.d_state, ssm.d_state], dim=-1
        )
        delta = F.softplus(ssm.dt_proj(dt_raw))
        a_mat = -torch.exp(ssm.A_log)
        h = torch.zeros(bsz, ssm.d_inner, ssm.d_state, dtype=torch.float64)
        ref_steps = []
        for t in range(seq_len):
            da = torch.exp(delta[:, t, :, None] * a_mat[None, :, :])
            dbu = delta[:, t, :, None] * b_mat[:, t, None, :] * x_conv[:, t, :, None]
            h = da * h + dbu
            y_t = (h * c_mat[:, t, None, :]).sum(dim=-1) + ssm.D * x_conv[:, t]
            ref_steps.append(y_t * F.silu(z_in[:, t]))
        expected = ssm.out_proj(torch.stack(ref_steps, dim=1))

        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-12)

        # Strict causality: perturbing token 5 leaves tokens 0..4 unchanged.
        u_future = u.clone()
        u_future[:, 5] = u_future[:, 5] + 7.5
        out_future = ssm(u_future)
        torch.testing.assert_close(out_future[:, :5], actual[:, :5], rtol=0, atol=0)
        assert (out_future[:, 5:] - actual[:, 5:]).abs().max().item() > 1e-3


def test_hl_residual_and_transposed_layernorm_and_mean_pool():
    """Zeroing ``out_proj`` leaves the identity residual path through
    ``LayerNorm(4 * n_optodes)`` over the transposed hypersignal axis."""
    torch.manual_seed(5)
    model = _build_small(n_chans=6, embed_dim=10, n_layers=1, drop_prob=0.0).double()
    with torch.no_grad():
        model.hl.ssm_layers[0].out_proj.weight.zero_()
        x = torch.randn(2, 12, 10, dtype=torch.float64)
        expected = model.hl.norms[0](x.transpose(-1, -2)).mean(dim=1)
        actual = model.hl(x)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-12)


def test_paper_geometries_and_parameter_customization():
    """Paper UFFT (20 pairs, 40 samples, 3 classes) and MA/WG (36 pairs, 30
    samples, 2 classes) configurations and custom Mamba/activation options."""
    ufft = LoBrAMamba(n_chans=40, n_outputs=3, n_times=40).eval()
    assert ufft(torch.randn(2, 40, 40)).shape == (2, 3)

    ma_wg = LoBrAMamba(n_chans=72, n_outputs=2, n_times=30).eval()
    assert ma_wg(torch.randn(2, 72, 30)).shape == (2, 2)

    custom = LoBrAMamba(
        n_chans=8,
        n_outputs=4,
        n_times=30,
        embed_dim=128,
        n_layers=3,
        d_state=8,
        d_conv=3,
        expand=3,
        dt_rank=5,
        conv_bias=False,
        proj_bias=True,
        sba_drop_prob=0.0,
        drop_prob=0.1,
        activation=nn.GELU,
        branch_activation=nn.Tanh,
    ).eval()
    ssm0 = custom.hl.ssm_layers[0]
    assert ssm0.dt_rank == 5
    assert ssm0.d_inner == 3 * 128
    assert ssm0.conv1d.bias is None
    assert ssm0.in_proj.bias is not None and ssm0.out_proj.bias is not None
    assert isinstance(ssm0.act, nn.GELU)
    assert isinstance(custom.shared_branch.act1, nn.Tanh)
    assert isinstance(custom.shared_branch.act2, nn.Tanh)
    assert custom(torch.randn(2, 8, 30)).shape == (2, 4)


def test_batch_size_one_in_train_mode_restores_bn_training_flag():
    """Batch size 1 in train mode succeeds via BatchNorm guard and leaves BN
    in training mode afterwards."""
    model = _build_small(n_chans=4, n_outputs=2, n_times=20).train()
    x = torch.randn(1, 4, 20)
    out = model(x)
    assert out.shape == (1, 2) and torch.isfinite(out).all()
    assert model.shared_branch.bn1.training and model.shared_branch.bn2.training

    out_4s = model.forward_hypersignals(torch.randn(1, 4, 2, 20))
    assert out_4s.shape == (1, 2) and torch.isfinite(out_4s).all()
    assert model.shared_branch.bn1.training and model.shared_branch.bn2.training


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_chans": 5}, r"n_chans \(5\) must be divisible by chromophores \(2\)"),
        ({"n_chans": 2}, r"min_n_optodes \(2\) must be <= n_optodes \(1\)"),
        (
            {"n_chans": 6, "compute_hypersignals": False},
            r"n_chans \(6\) must be divisible by chromophores \(4\)",
        ),
        (
            {"n_chans": 4, "compute_hypersignals": False},
            r"min_n_optodes \(2\) must be <= n_optodes \(1\)",
        ),
        ({"dt_min": 0.2, "dt_max": 0.1}, r"dt_min \(0.2\) must be <= dt_max \(0.1\)"),
        ({"activation": nn.SiLU()}, "activation must be an nn.Module subclass"),
        (
            {"branch_activation": nn.Sigmoid()},
            "branch_activation must be an nn.Module subclass",
        ),
        (
            {
                "n_chans": None,
                "chs_info": _fnirs_chs_info(2, interleaved=True),
                "channel_order": "stacked",
            },
            "contradicts chs_info",
        ),
        (
            {
                "n_chans": None,
                "chs_info": mne.create_info(["Fz", "Cz", "Pz", "Oz"], 10.0, "eeg")[
                    "chs"
                ],
            },
            "paired HbO/HbR",
        ),
    ],
)
def test_invalid_configuration_raises_value_error(kwargs, match):
    params = {"n_chans": 6, "n_outputs": 2, "n_times": 20, **kwargs}
    with pytest.raises(ValueError, match=match):
        LoBrAMamba(**params)


def test_forward_hypersignals_rejects_bad_shapes():
    model = _build_small(n_chans=6, n_outputs=2, n_times=20)
    for bad_shape in ((2, 3, 20), (2, 3, 3, 20), (2, 4, 2, 20), (2, 4, 3, 19)):
        with pytest.raises(ValueError, match="Expected hypersignals with shape"):
            model.forward_hypersignals(torch.randn(*bad_shape))
