# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: Apache-2.0
"""Behavioral and mathematical parity tests for ATDGNN."""

from __future__ import annotations

import json

import mne
import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import ATDGNN
from braindecode.util import resolve_montage_name


def _reference_atdgnn_forward(model: ATDGNN, x: torch.Tensor) -> torch.Tensor:
    """Evaluate the ATDGNN forward equations directly from ``model`` weights.

    Uses unclamped ``torch.log`` (valid when pooled power > ``power_eps``) and
    explicit matrix degree normalization ``D^{-1/2} A D^{-1/2}`` via
    ``torch.diag_embed``.
    """
    x_2d = x.unsqueeze(1)
    branch_outputs = []
    for branch in model.temporal_blocks:
        conv: nn.Conv2d = branch[0]
        pool: nn.AvgPool2d = branch[2]
        branch_outputs.append(torch.log(pool(conv(x_2d).pow(2))))
    z_ms = torch.cat(branch_outputs, dim=-1)

    # Strided 1D feature integration
    b, f_dim, n_chans, length = z_ms.shape
    z_int = model.feature_integrator.conv(z_ms.reshape(b, n_chans, f_dim * length))

    # Sliding-window multi-head self-attention + 1D TCN + fusion
    swp = model.sliding_window_processor
    win_outs = []
    for start in range(0, z_int.shape[2] - swp.window_size + 1, swp.window_stride):
        w = z_int[:, :, start : start + swp.window_size].permute(0, 2, 1)
        w = swp.layer_norm1(w)
        attn_out, _ = swp.multi_head_attention(w, w, w)
        attn_out = swp.layer_norm2(attn_out + w)
        win_outs.append(swp.tcn(attn_out.permute(0, 2, 1)))
    stacked = torch.stack(win_outs, dim=2).permute(0, 3, 1, 2).reshape(b, n_chans, -1)
    z_fused = swp.fusion_conv(stacked)

    # Local graph filtering (subtracted bias) and regional mean aggregation
    w_local = model.local_graph.local_filter_weight
    b_local = model.local_graph.local_filter_bias
    z_filt = model.local_graph.activation(z_fused * w_local - b_local)
    z_reg = torch.stack(
        [
            z_filt[:, list(group), :].mean(dim=1)
            for group in model.resolved_region_groups
        ],
        dim=1,
    )

    # Pre-GCN BN -> stacked dynamic GCN (additive bias) -> post-GCN BN
    h = model.bn_in(z_reg)
    n_regions = len(model.resolved_region_groups)
    eye = torch.eye(n_regions, dtype=x.dtype, device=x.device)
    for layer in model.dynamic_gcn.layers:
        adj = torch.bmm(h, h.transpose(1, 2)) + eye
        d_mat = torch.diag_embed(adj.sum(dim=-1).pow(-0.5))
        adj_norm = torch.bmm(torch.bmm(d_mat, adj), d_mat)
        support = torch.matmul(h, layer.weight) + layer.bias
        h = layer.activation(torch.bmm(adj_norm, support))
    h = model.bn_out(h)

    return model.final_layer(model.dropout(h.reshape(b, -1)))


@pytest.mark.parametrize(
    (
        "n_times",
        "sfreq",
        "window_ratios",
        "n_temp_filters",
        "pool_size",
        "pool_stride",
        "integrator_kernel_size",
        "integrator_stride",
        "window_size",
        "window_stride",
        "graph_hidden_dim",
    ),
    [
        (256, 128.0, (0.5, 0.25, 0.125), 16, 8, 4, 16, 16, 32, 8, None),
        # Sub-sample ratio * sfreq < 1 clamps kernel length to 1; explicit graph_hidden_dim
        (60, 20.0, (0.02, 0.25, 0.5), 8, 4, 2, 12, 6, 16, 5, 24),
    ],
)
def test_atdgnn_closed_form_geometry_matches_forward(
    n_times,
    sfreq,
    window_ratios,
    n_temp_filters,
    pool_size,
    pool_stride,
    integrator_kernel_size,
    integrator_stride,
    window_size,
    window_stride,
    graph_hidden_dim,
):
    model = ATDGNN(
        n_chans=4,
        n_outputs=3,
        n_times=n_times,
        sfreq=sfreq,
        n_temp_filters=n_temp_filters,
        window_ratios=window_ratios,
        pool_size=pool_size,
        pool_stride=pool_stride,
        integrator_kernel_size=integrator_kernel_size,
        integrator_stride=integrator_stride,
        embed_dim=16,
        num_heads=4,
        window_size=window_size,
        window_stride=window_stride,
        graph_hidden_dim=graph_hidden_dim,
        graph_out_dim=10,
    ).eval()

    expected_pool_steps = sum(
        (n_times - max(1, int(r * sfreq)) + 1 - pool_size) // pool_stride + 1
        for r in window_ratios
    )
    expected_int_len = (
        n_temp_filters * expected_pool_steps - integrator_kernel_size
    ) // integrator_stride + 1
    expected_n_windows = (expected_int_len - window_size) // window_stride + 1
    expected_feature_dim = expected_n_windows * window_size
    expected_hidden = n_times if graph_hidden_dim is None else graph_hidden_dim

    assert model.integrated_len == expected_int_len
    assert model.n_windows == expected_n_windows
    assert model.feature_dim == expected_feature_dim
    assert model.graph_hidden_dim == expected_hidden

    x = torch.randn(2, 4, n_times)
    with torch.no_grad():
        cat = torch.cat([b(x.unsqueeze(1)) for b in model.temporal_blocks], dim=-1)
        assert cat.shape == (2, n_temp_filters, 4, expected_pool_steps)
        integrated = model.feature_integrator(cat)
        assert integrated.shape == (2, 16, expected_int_len)
        windowed = model.sliding_window_processor(integrated)
        assert windowed.shape == (2, 4, expected_feature_dim)
        assert model(x).shape == (2, 3)


@pytest.mark.parametrize("n_graph_layers", [1, 2, 3])
def test_atdgnn_paper_equations_parity_float64(n_graph_layers):
    torch.manual_seed(17)
    model = (
        ATDGNN(
            n_chans=6,
            n_outputs=3,
            n_times=128,
            sfreq=64.0,
            region_groups=((0, 2), (1, 3, 4), (5,)),
            n_temp_filters=8,
            window_ratios=(0.5, 0.25, 0.125),
            pool_size=8,
            pool_stride=4,
            integrator_kernel_size=8,
            integrator_stride=8,
            embed_dim=16,
            num_heads=4,
            window_size=16,
            window_stride=8,
            tcn_kernel_size=3,
            fusion_kernel_size=3,
            graph_hidden_dim=14,
            graph_out_dim=10,
            n_graph_layers=n_graph_layers,
            drop_prob=0.0,
        )
        .double()
        .eval()
    )

    # Populate non-trivial biases and positive-shifted BN stats so every
    # subtracted/additive bias, attention path, and dynamic adjacency term is active
    # while row sums remain strictly positive for unclamped reference parity.
    with torch.no_grad():
        model.local_graph.local_filter_bias.uniform_(-0.2, 0.2)
        for layer in model.dynamic_gcn.layers:
            layer.bias.uniform_(-0.2, 0.2)
        for idx, bn in enumerate(
            (model.sliding_window_processor.tcn[1], model.bn_in, model.bn_out),
            start=1,
        ):
            n = bn.num_features
            bn.running_mean.copy_(torch.linspace(0.0, 0.1, n, dtype=torch.float64))
            bn.running_var.copy_(torch.linspace(0.7, 1.6, n, dtype=torch.float64))
            bn.weight.copy_(torch.linspace(0.8, 1.3, n, dtype=torch.float64))
            bn.bias.copy_(torch.linspace(0.15, 0.35, n, dtype=torch.float64) * idx)

    x_base = torch.randn(3, 6, 128, dtype=torch.float64) + 0.5

    # Confirm power_eps clamp is strictly inactive on this signal.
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
    out_ref = _reference_atdgnn_forward(model, x_ref)
    out_ref.square().mean().backward()
    grads_ref = {k: p.grad.detach().clone() for k, p in model.named_parameters()}

    torch.testing.assert_close(out_model, out_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(x_model.grad, x_ref.grad, rtol=1e-12, atol=1e-12)
    for key in grads_model:
        torch.testing.assert_close(
            grads_model[key], grads_ref[key], rtol=1e-12, atol=1e-12
        )


def test_atdgnn_custom_and_auto_region_groups():
    small_kw = dict(
        n_outputs=2,
        n_times=96,
        sfreq=64.0,
        n_temp_filters=4,
        pool_size=4,
        pool_stride=4,
        integrator_kernel_size=4,
        integrator_stride=4,
        embed_dim=8,
        num_heads=2,
        window_size=12,
        window_stride=6,
        graph_hidden_dim=12,
        graph_out_dim=6,
    )

    # 1. Standard 10-20 names (including legacy aliases and EEG/-REF affixes)
    names = ["EEG O2-REF", "Fp1", "T3", "Fp2", "T8", "Cz", "O1"]
    chs_named = [{"ch_name": n, "kind": "eeg", "loc": np.zeros(12)} for n in names]
    model_named = ATDGNN(chs_info=chs_named, **small_kw).eval()
    assert model_named.resolved_region_groups == ((1, 3), (5,), (0, 6), (2,), (4,))

    # Swapping two electrodes inside the same region (Fp1 <-> Fp2) while permuting
    # local_graph rows leaves regional mean pooling bitwise invariant.
    perm = [0, 3, 2, 1, 4, 5, 6]
    z = torch.randn(2, len(names), model_named.feature_dim)
    swapped = ATDGNN(chs_info=[chs_named[i] for i in perm], **small_kw).eval()
    swapped.load_state_dict(model_named.state_dict())
    with torch.no_grad():
        swapped.local_graph.local_filter_weight.copy_(
            model_named.local_graph.local_filter_weight[perm]
        )
        swapped.local_graph.local_filter_bias.copy_(
            model_named.local_graph.local_filter_bias[:, perm, :]
        )
        torch.testing.assert_close(
            swapped.local_graph(z[:, perm]),
            model_named.local_graph(z),
            rtol=0,
            atol=0,
        )

    # 2. Non-standard names with 3D scalp coordinates resolve to neuroanatomical lobes
    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    info = mne.create_info(["Fp1", "O1", "Fp2", "O2"], sfreq=64.0, ch_types="eeg")
    info.set_montage(montage)
    chs_coords = [
        {"ch_name": f"Custom{i}", "kind": "eeg", "loc": ch["loc"].copy()}
        for i, ch in enumerate(info["chs"])
    ]
    model_coords = ATDGNN(chs_info=chs_coords, **small_kw)
    assert model_coords.resolved_region_groups == ((0, 2), (1, 3))

    # 3. Fallback contiguous partition for chs_info=None and generic channel names
    model_one = ATDGNN(n_chans=1, **small_kw).eval()
    assert model_one.resolved_region_groups == ((0,),)
    assert model_one(torch.randn(2, 1, 96)).shape == (2, 2)

    chs_generic = [{"ch_name": f"Ch{i}", "kind": "eeg"} for i in range(7)]
    model_fallback = ATDGNN(chs_info=chs_generic, default_n_regions=3, **small_kw)
    assert model_fallback.resolved_region_groups == ((0, 1, 2), (3, 4), (5, 6))

    # 4. Explicit region_groups round-trips through JSON get_config / from_config
    explicit = ATDGNN(n_chans=4, region_groups=((3, 0), (2, 1)), **small_kw).eval()
    rebuilt = ATDGNN.from_config(json.loads(json.dumps(explicit.get_config()))).eval()
    rebuilt.load_state_dict(explicit.state_dict())
    assert rebuilt.resolved_region_groups == ((3, 0), (2, 1))
    probe = torch.randn(2, 4, 96)
    with torch.no_grad():
        assert torch.equal(rebuilt(probe), explicit(probe))


def test_atdgnn_numerical_stability_silent_and_negative_rowsum():
    common = dict(
        n_chans=3,
        n_outputs=2,
        n_times=96,
        sfreq=64.0,
        n_temp_filters=4,
        pool_size=4,
        pool_stride=4,
        integrator_kernel_size=4,
        integrator_stride=4,
        embed_dim=8,
        num_heads=2,
        window_size=12,
        window_stride=6,
        graph_hidden_dim=10,
        graph_out_dim=6,
    )
    model_a = ATDGNN(**common, power_eps=1e-12).eval()
    model_b = ATDGNN(**common, power_eps=1e-2).eval()
    model_b.load_state_dict(model_a.state_dict())
    with torch.no_grad():
        for branch in (*model_a.temporal_blocks, *model_b.temporal_blocks):
            branch[0].bias.zero_()

    # Silent recording stays finite with finite gradients and responds to power_eps
    silent = torch.zeros(2, 3, 96, requires_grad=True)
    out_a = model_a(silent)
    out_a.sum().backward()
    assert torch.isfinite(out_a).all()
    assert silent.grad is not None and torch.isfinite(silent.grad).all()
    with torch.no_grad():
        out_b = model_b(torch.zeros(2, 3, 96))
    assert not torch.allclose(out_a.detach(), out_b)

    # Anti-correlated region vectors create strictly negative raw adjacency row sums:
    # row 0 has dot(h0, h0) + dot(h0, h1) + dot(h0, h2) + 1 = 4 - 4 - 4 + 1 = -3 < 0.
    gcn_layer = model_a.dynamic_gcn.layers[0]
    feat_dim = gcn_layer.weight.shape[0]
    h_neg = torch.ones(2, 3, feat_dim, requires_grad=True)
    with torch.no_grad():
        h_neg[:, 0, :].neg_()
    adj = gcn_layer.normalize_adjacency(h_neg)
    assert torch.isfinite(adj).all()
    gcn_out = gcn_layer(h_neg)
    gcn_out.sum().backward()
    assert torch.isfinite(gcn_out).all()
    assert h_neg.grad is not None and torch.isfinite(h_neg.grad).all()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"window_ratios": ()}, "window_ratios"),
        # Second branch kernel (32) + pool_size (8) - 1 = 39 > n_times (38)
        ({"n_times": 38, "window_ratios": (0.125, 0.5), "pool_size": 8}, "too short"),
        # flat_len < integrator_kernel_size
        ({"integrator_kernel_size": 10000}, "integrator_kernel_size"),
        # integrated_len < window_size
        ({"window_size": 500}, "window_size"),
        # embed_dim not divisible by num_heads
        ({"embed_dim": 10, "num_heads": 4}, "divisible"),
        # Even kernel sizes rejected by OddInt
        ({"tcn_kernel_size": 4}, "odd"),
        ({"fusion_kernel_size": 2}, "odd"),
        # Invalid region_groups
        ({"region_groups": ()}, "at least one region"),
        ({"region_groups": ((0,), ())}, "non-empty sequence"),
        ({"region_groups": ((0,), (0, -1))}, "out of bounds"),
        ({"region_groups": ((0,), (0, 4))}, "out of bounds"),
        ({"region_groups": ((0,), (True,))}, "integers"),
        ({"region_groups": (0, 1)}, "non-empty sequence"),
    ],
)
def test_atdgnn_rejects_invalid_configuration(kwargs, match):
    base = dict(
        n_chans=4,
        n_outputs=2,
        n_times=128,
        sfreq=64.0,
        n_temp_filters=8,
        pool_size=8,
        pool_stride=4,
        integrator_kernel_size=8,
        integrator_stride=8,
        embed_dim=16,
        num_heads=4,
        window_size=16,
        window_stride=8,
    )
    with pytest.raises(ValueError, match=match):
        ATDGNN(**(base | kwargs))


def test_atdgnn_reset_parameters_dropout_and_embed_dim():
    base = dict(
        n_chans=4,
        n_outputs=2,
        n_times=128,
        sfreq=64.0,
        n_temp_filters=8,
        pool_size=4,
        pool_stride=4,
        integrator_kernel_size=8,
        integrator_stride=8,
        embed_dim=16,
        num_heads=4,
        window_size=16,
        window_stride=8,
        graph_hidden_dim=12,
        graph_out_dim=8,
        n_graph_layers=4,
        drop_prob=0.5,
    )
    torch.manual_seed(11)
    first = ATDGNN(**base)
    assert len(first.dynamic_gcn.layers) == 4
    assert first.dynamic_gcn.layers[1].weight.shape == (12, 12)
    assert first.dynamic_gcn.layers[2].weight.shape == (12, 12)

    x = torch.randn(4, 4, 128)
    first.train()
    feat_1 = first(x, return_features=True)["features"]
    feat_2 = first(x, return_features=True)["features"]
    assert not torch.equal(feat_1, feat_2)
    assert (feat_1 == 0).any()

    with torch.no_grad():
        for p in first.parameters():
            p.fill_(9.5)
    torch.manual_seed(11)
    fresh = ATDGNN(**base).eval()
    torch.manual_seed(11)
    first.reset_parameters()
    first.eval()

    assert torch.equal(
        first.local_graph.local_filter_bias,
        torch.zeros_like(first.local_graph.local_filter_bias),
    )
    for layer in first.dynamic_gcn.layers:
        assert torch.equal(layer.bias, torch.zeros_like(layer.bias))
    with torch.no_grad():
        torch.testing.assert_close(first(x), fresh(x), rtol=0, atol=0)

    # Confirm embed_dim=128 works standalone with default num_heads=8
    wide = ATDGNN(
        n_chans=3,
        n_outputs=2,
        n_times=800,
        sfreq=200.0,
        embed_dim=128,
    ).eval()
    with torch.no_grad():
        out_wide = wide(torch.randn(2, 3, 800))
    assert out_wide.shape == (2, 2) and torch.isfinite(out_wide).all()
