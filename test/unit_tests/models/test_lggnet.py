# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: MIT
"""Behavioral and mathematical parity tests for LGGNet."""

from __future__ import annotations

import json

import mne
import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import LGGNet
from braindecode.util import resolve_montage_name


def _reference_lggnet_forward(
    model: LGGNet,
    x: torch.Tensor,
) -> torch.Tensor:
    """Evaluate Eqs. 1-14 of Ding et al. (2023) directly from ``model`` weights.

    Uses unclamped ``torch.log`` (valid when pooled power > ``power_eps``) and
    explicit matrix degree normalization ``D^{-1/2} A D^{-1/2}`` via
    ``torch.diag_embed``.
    """
    x_2d = x.unsqueeze(1)
    branch_outputs = []
    for branch in model.temporal_blocks:
        conv: nn.Conv2d = branch[0]
        pool: nn.AvgPool2d = branch[2]
        filtered = conv(x_2d)
        # Unclamped log-power (Eq. 2)
        branch_outputs.append(torch.log(pool(filtered.pow(2))))
    z_ms = torch.cat(branch_outputs, dim=-1)

    # Kernel-level 1x1 attentive fusion (Eqs. 4-5)
    bn_t1 = model.temporal_fusion[0]
    conv_fuse = model.temporal_fusion[1]
    act_fuse = model.temporal_fusion[2]
    pool_fuse = model.temporal_fusion[3]
    bn_t2 = model.temporal_fusion[4]
    z_fuse = bn_t2(pool_fuse(act_fuse(conv_fuse(bn_t1(z_ms)))))
    z_nodes = z_fuse.permute(0, 2, 1, 3).reshape(x.shape[0], model.n_chans, -1)

    # Local graph-filtering and regional mean aggregation (Eqs. 8-9)
    w_local = model.local_graph.local_filter_weight
    b_local = model.local_graph.local_filter_bias
    z_filtered = model.local_graph.activation(z_nodes * w_local - b_local)
    z_local = torch.stack(
        [
            z_filtered[:, list(group), :].mean(dim=1)
            for group in model.resolved_region_groups
        ],
        dim=1,
    )

    # Dynamic similarity-masked global GCN (Eqs. 10-13)
    n_regions = len(model.resolved_region_groups)
    sim = torch.bmm(z_local, z_local.transpose(1, 2))
    sym_mask = model.global_graph.global_adj + model.global_graph.global_adj.t()
    adj = torch.relu(sim * sym_mask) + torch.eye(
        n_regions, dtype=x.dtype, device=x.device
    )
    d_mat = torch.diag_embed(adj.sum(dim=-1).pow(-0.5))
    adj_norm = torch.bmm(torch.bmm(d_mat, adj), d_mat)

    z_bn = model.global_graph.bn_in(z_local)
    support = (
        torch.matmul(z_bn, model.global_graph.gcn_weight) - model.global_graph.gcn_bias
    )
    z_global = model.global_graph.bn_out(
        model.global_graph.activation(torch.bmm(adj_norm, support))
    )

    # Classifier head (Eq. 14 without softmax)
    flat = model.dropout(z_global.reshape(x.shape[0], -1))
    return model.final_layer(flat)


@pytest.mark.parametrize(
    (
        "n_times",
        "sfreq",
        "window_ratios",
        "n_temp_filters",
        "pool_size",
        "pool_stride",
        "fuse_pool_size",
    ),
    [
        (128, 128.0, (0.5, 0.25, 0.125), 16, 16, 4, 2),
        # Sub-sample ratio * sfreq < 1 clamps kernel length to 1; fuse_pool_size=3 drops remainder
        (45, 20.0, (0.02, 0.25, 0.5), 6, 5, 3, 3),
    ],
)
def test_lggnet_closed_form_feature_dim_matches_temporal_path(
    n_times,
    sfreq,
    window_ratios,
    n_temp_filters,
    pool_size,
    pool_stride,
    fuse_pool_size,
):
    model = LGGNet(
        n_chans=4,
        n_outputs=3,
        n_times=n_times,
        sfreq=sfreq,
        window_ratios=window_ratios,
        n_temp_filters=n_temp_filters,
        pool_size=pool_size,
        pool_stride=pool_stride,
        fuse_pool_size=fuse_pool_size,
        graph_hidden_dim=8,
    ).eval()

    expected_pool_steps = sum(
        (n_times - max(1, int(r * sfreq)) + 1 - pool_size) // pool_stride + 1
        for r in window_ratios
    )
    expected_feature_dim = n_temp_filters * (expected_pool_steps // fuse_pool_size)
    assert model.feature_dim == expected_feature_dim

    x = torch.randn(2, 4, n_times)
    with torch.no_grad():
        cat = torch.cat([b(x.unsqueeze(1)) for b in model.temporal_blocks], dim=-1)
        assert cat.shape == (2, n_temp_filters, 4, expected_pool_steps)
        fused = model.temporal_fusion(cat)
        assert fused.shape == (
            2,
            n_temp_filters,
            4,
            expected_pool_steps // fuse_pool_size,
        )
        assert model(x).shape == (2, 3)


def test_lggnet_paper_equations_parity_float64():
    torch.manual_seed(7)
    model = (
        LGGNet(
            n_chans=6,
            n_outputs=3,
            n_times=96,
            sfreq=64.0,
            region_groups=((0, 2), (1, 3, 4), (5,)),
            n_temp_filters=8,
            window_ratios=(0.5, 0.25, 0.125),
            pool_size=8,
            pool_stride=4,
            fuse_pool_size=2,
            graph_hidden_dim=10,
            drop_prob=0.0,
        )
        .double()
        .eval()
    )

    # Populate non-trivial BatchNorm running statistics and biases so every
    # normalization, subtracted bias, and symmetric mask term is active.
    with torch.no_grad():
        model.local_graph.local_filter_bias.uniform_(-0.3, 0.3)
        model.global_graph.gcn_bias.uniform_(-0.3, 0.3)
        # Asymmetric raw global_adj with mixed signs exercises M + M.T and ReLU
        model.global_graph.global_adj.copy_(
            torch.tensor(
                [[0.4, -0.9, 0.6], [0.2, -0.5, -0.8], [-0.1, 0.3, 0.5]],
                dtype=torch.float64,
            )
        )
        for idx, bn in enumerate(
            (
                model.temporal_fusion[0],
                model.temporal_fusion[4],
                model.global_graph.bn_in,
                model.global_graph.bn_out,
            ),
            start=1,
        ):
            n = bn.num_features
            bn.running_mean.copy_(
                torch.linspace(-0.4, 0.4, n, dtype=torch.float64) * idx
            )
            bn.running_var.copy_(torch.linspace(0.7, 1.8, n, dtype=torch.float64))
            bn.weight.copy_(torch.linspace(0.8, 1.3, n, dtype=torch.float64))
            bn.bias.copy_(torch.linspace(-0.2, 0.25, n, dtype=torch.float64) * idx)

    x_base = torch.randn(3, 6, 96, dtype=torch.float64) + 0.5

    # Confirm power_eps is strictly inactive on this signal.
    with torch.no_grad():
        min_pooled_power = min(
            b[2](b[0](x_base.unsqueeze(1)).pow(2)).min().item()
            for b in model.temporal_blocks
        )
    assert min_pooled_power > model.power_eps * 1e4

    x_model = x_base.clone().requires_grad_(True)
    out_model = model(x_model)
    out_model.square().mean().backward()
    grads_model = {k: p.grad.detach().clone() for k, p in model.named_parameters()}

    model.zero_grad(set_to_none=True)
    x_ref = x_base.clone().requires_grad_(True)
    out_ref = _reference_lggnet_forward(model, x_ref)
    out_ref.square().mean().backward()
    grads_ref = {k: p.grad.detach().clone() for k, p in model.named_parameters()}

    torch.testing.assert_close(out_model, out_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(x_model.grad, x_ref.grad, rtol=1e-12, atol=1e-12)
    for key in grads_model:
        torch.testing.assert_close(
            grads_model[key], grads_ref[key], rtol=1e-12, atol=1e-12
        )


def test_lggnet_custom_and_auto_region_groups():
    # 1. Standard 10-20 names (including legacy aliases and EEG/-REF affixes)
    names = ["EEG O2-REF", "Fp1", "T3", "Fp2", "T8", "Cz", "O1"]
    chs_named = [{"ch_name": n, "kind": "eeg", "loc": np.zeros(12)} for n in names]
    model_named = LGGNet(
        chs_info=chs_named,
        n_outputs=2,
        n_times=64,
        sfreq=64.0,
        n_temp_filters=4,
        pool_size=4,
        pool_stride=4,
        graph_hidden_dim=6,
    ).eval()
    # Canonical order: Fp (1, 3), C (5), O (0, 6), T-l (2), T-r (4)
    assert model_named.resolved_region_groups == ((1, 3), (5,), (0, 6), (2,), (4,))

    # Swapping two electrodes inside the same local region (Fp1 <-> Fp2) while
    # permuting their local filter rows leaves regional mean pooling invariant.
    perm = [0, 3, 2, 1, 4, 5, 6]
    swapped = LGGNet(
        chs_info=[chs_named[i] for i in perm],
        n_outputs=2,
        n_times=64,
        sfreq=64.0,
        n_temp_filters=4,
        pool_size=4,
        pool_stride=4,
        graph_hidden_dim=6,
    ).eval()
    swapped.load_state_dict(model_named.state_dict())
    with torch.no_grad():
        swapped.local_graph.local_filter_weight.copy_(
            model_named.local_graph.local_filter_weight[perm]
        )
        swapped.local_graph.local_filter_bias.copy_(
            model_named.local_graph.local_filter_bias[:, perm, :]
        )
        x = torch.randn(2, len(names), 64)
        torch.testing.assert_close(swapped(x[:, perm]), model_named(x), rtol=0, atol=0)

    # 2. Non-standard names with 3D scalp coordinates resolve to neuroanatomical lobes
    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    info = mne.create_info(["Fp1", "O1", "Fp2", "O2"], sfreq=64.0, ch_types="eeg")
    info.set_montage(montage)
    chs_coords = [
        {"ch_name": f"Custom{i}", "kind": "eeg", "loc": ch["loc"].copy()}
        for i, ch in enumerate(info["chs"])
    ]
    model_coords = LGGNet(
        chs_info=chs_coords,
        n_outputs=2,
        n_times=64,
        sfreq=64.0,
        n_temp_filters=4,
        pool_size=4,
        pool_stride=4,
        graph_hidden_dim=6,
    )
    # Interleaved frontal (0, 2) and occipital (1, 3), not contiguous ((0,), (1,), ...)
    assert model_coords.resolved_region_groups == ((0, 2), (1, 3))

    # 3. Fallback contiguous partition for chs_info=None and unpositioned generic names
    model_one = LGGNet(
        n_chans=1,
        n_outputs=2,
        n_times=64,
        sfreq=64.0,
        n_temp_filters=4,
        pool_size=4,
        pool_stride=4,
    ).eval()
    assert model_one.resolved_region_groups == ((0,),)
    assert model_one(torch.randn(2, 1, 64)).shape == (2, 2)

    chs_generic = [{"ch_name": f"Ch{i}", "kind": "eeg"} for i in range(7)]
    model_fallback = LGGNet(
        chs_info=chs_generic,
        n_outputs=2,
        n_times=64,
        sfreq=64.0,
        default_n_regions=3,
        n_temp_filters=4,
        pool_size=4,
        pool_stride=4,
    )
    assert model_fallback.resolved_region_groups == ((0, 1, 2), (3, 4), (5, 6))

    # 4. Explicit region_groups round-trips through JSON get_config / from_config
    explicit = LGGNet(
        n_chans=4,
        n_outputs=2,
        n_times=64,
        sfreq=64.0,
        region_groups=((3, 0), (2, 1)),
        n_temp_filters=4,
        pool_size=4,
        pool_stride=4,
        graph_hidden_dim=6,
    ).eval()
    rebuilt = LGGNet.from_config(json.loads(json.dumps(explicit.get_config()))).eval()
    rebuilt.load_state_dict(explicit.state_dict())
    assert rebuilt.resolved_region_groups == ((3, 0), (2, 1))
    probe = torch.randn(2, 4, 64)
    with torch.no_grad():
        assert torch.equal(rebuilt(probe), explicit(probe))


def test_lggnet_power_eps_stabilizes_zero_signal():
    model_a = LGGNet(
        n_chans=3,
        n_outputs=2,
        n_times=64,
        sfreq=64.0,
        n_temp_filters=4,
        pool_size=4,
        pool_stride=4,
        power_eps=1e-12,
        graph_hidden_dim=6,
    ).eval()
    model_b = LGGNet(
        n_chans=3,
        n_outputs=2,
        n_times=64,
        sfreq=64.0,
        n_temp_filters=4,
        pool_size=4,
        pool_stride=4,
        power_eps=1e-2,
        graph_hidden_dim=6,
    ).eval()
    model_b.load_state_dict(model_a.state_dict())
    with torch.no_grad():
        for branch in (*model_a.temporal_blocks, *model_b.temporal_blocks):
            branch[0].bias.zero_()

    silent = torch.zeros(2, 3, 64, requires_grad=True)
    out_a = model_a(silent)
    out_a.sum().backward()
    assert torch.isfinite(out_a).all()
    assert silent.grad is not None and torch.isfinite(silent.grad).all()
    with torch.no_grad():
        out_b = model_b(torch.zeros(2, 3, 64))
    assert not torch.allclose(out_a.detach(), out_b)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"window_ratios": ()}, "window_ratios"),
        # Second branch kernel (32) + pool_size (8) - 1 = 39 > n_times (38)
        ({"n_times": 38, "window_ratios": (0.125, 0.5), "pool_size": 8}, "too short"),
        # 1 branch gives 1 pooled step < fuse_pool_size=2
        (
            {
                "n_times": 39,
                "window_ratios": (0.5,),
                "pool_size": 8,
                "pool_stride": 4,
                "fuse_pool_size": 2,
            },
            "fuse_pool_size",
        ),
        ({"region_groups": ()}, "at least one region"),
        ({"region_groups": ((0,), ())}, "non-empty sequence"),
        ({"region_groups": ((0,), (0, -1))}, "out of bounds"),
        ({"region_groups": ((0,), (0, 4))}, "out of bounds"),
        ({"region_groups": ((0,), (True,))}, "integers"),
        ({"region_groups": (0, 1)}, "non-empty sequence"),
    ],
)
def test_lggnet_rejects_invalid_configuration(kwargs, match):
    base = dict(
        n_chans=4,
        n_outputs=2,
        n_times=64,
        sfreq=64.0,
        n_temp_filters=4,
        pool_size=8,
        pool_stride=4,
    )
    with pytest.raises(ValueError, match=match):
        LGGNet(**(base | kwargs))


def test_lggnet_reset_parameters_and_dropout():
    torch.manual_seed(11)
    first = LGGNet(
        n_chans=4,
        n_outputs=2,
        n_times=64,
        sfreq=64.0,
        n_temp_filters=4,
        pool_size=4,
        pool_stride=4,
        graph_hidden_dim=8,
        drop_prob=0.5,
    )
    x = torch.randn(4, 4, 64)
    first.train()
    feat_1 = first(x, return_features=True)["features"]
    feat_2 = first(x, return_features=True)["features"]
    assert not torch.equal(feat_1, feat_2)
    assert (feat_1 == 0).any()

    with torch.no_grad():
        for p in first.parameters():
            p.fill_(9.5)
    torch.manual_seed(11)
    fresh = LGGNet(
        n_chans=4,
        n_outputs=2,
        n_times=64,
        sfreq=64.0,
        n_temp_filters=4,
        pool_size=4,
        pool_stride=4,
        graph_hidden_dim=8,
        drop_prob=0.5,
    ).eval()
    torch.manual_seed(11)
    first.reset_parameters()
    first.eval()

    assert torch.equal(
        first.local_graph.local_filter_bias,
        torch.zeros_like(first.local_graph.local_filter_bias),
    )
    assert torch.equal(
        first.global_graph.gcn_bias,
        torch.zeros_like(first.global_graph.gcn_bias),
    )
    with torch.no_grad():
        torch.testing.assert_close(first(x), fresh(x), rtol=0, atol=0)
