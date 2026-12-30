# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and validation unit tests for :class:`braindecode.models.MSGM`."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from braindecode.models import MSGM


def _small_msgm(**overrides) -> MSGM:
    kwargs = dict(
        n_chans=6,
        n_outputs=2,
        n_times=800,
        sfreq=100.0,
        embed_dim=16,
        sub_window_seconds=(2.0, 1.0),
        region_ids=(0, 0, 0, 1, 1, 1),
        drop_prob=0.0,
    )
    kwargs.update(overrides)
    return MSGM(**kwargs)


def test_msgm_forward_shapes_paper_montages_and_api() -> None:
    """SEED 62-ch, FACED 32-ch, return_features, reset_head, embed_dim=128."""
    with torch.device("meta"):
        seed_model = MSGM(n_chans=62, n_outputs=2, n_times=4000, sfreq=200.0)
    assert seed_model.scale_lengths == (16, 23, 36, 76)
    assert sum(p.numel() for p in seed_model.parameters()) == 354507

    with torch.device("meta"):
        faced_model = MSGM(
            n_chans=32,
            n_outputs=3,
            n_times=2000,
            sfreq=100.0,
            sub_window_seconds=(4.0, 2.0, 1.0),
        )
    assert faced_model.scale_lengths == (16, 36, 76)
    assert faced_model.local_region_mask.shape == (32, 32)

    torch.manual_seed(0)
    model = _small_msgm(embed_dim=128, n_layers=2).eval()
    x = torch.randn(2, 6, 800)
    with torch.no_grad():
        logits = model(x)
        feats = model(x, return_features=True)
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()
    assert feats["embedding"].shape == (2, 128)
    assert feats["cls_token"] is None

    model.reset_head(5)
    with torch.no_grad():
        assert model(x).shape == (2, 5)


def test_msgm_rpsd_frequency_selectivity_dc_invariance_and_silence() -> None:
    """Welch rPSD isolates a 10 Hz sinusoid, ignores DC offset, handles silence."""
    sfreq = 100.0
    n_times = 800
    model = _small_msgm(n_times=n_times, sfreq=sfreq).eval()
    t = torch.arange(n_times, dtype=torch.float32) / sfreq
    alpha_wave = torch.sin(2.0 * math.pi * 10.0 * t).view(1, 1, n_times).repeat(1, 6, 1)

    with torch.no_grad():
        scales_clean = model.feature_extractor(alpha_wave)
        scales_dc = model.feature_extractor(alpha_wave + 1000.0)
        scales_zero = model.feature_extractor(torch.zeros_like(alpha_wave))

    assert [s.shape for s in scales_clean] == [(1, 12, 6, 7), (1, 28, 6, 7)]
    for s_clean, s_dc, s_zero in zip(scales_clean, scales_dc, scales_zero):
        # 10 Hz lives in band index 2 = (8, 12) Hz; band index 6 = (30, 45) Hz is empty.
        assert (s_clean[..., 2] > 0.90).all()
        assert (s_clean[..., 6] < 0.01).all()
        torch.testing.assert_close(s_dc, s_clean, atol=1e-4, rtol=1e-4)
        assert torch.isfinite(s_zero).all() and (s_zero == 0).all()


def test_msgm_spatial_priors_region_mask_and_quantiles() -> None:
    """Spatial priors respect region masks, quantile thresholds, and batch independence."""
    torch.manual_seed(1)
    model = _small_msgm(
        region_ids=(0, 0, 0, 1, 1, 1), pcc_quantile=0.5, md_quantile=0.5
    ).eval()
    x = torch.randn(2, 6, 800)

    with torch.no_grad():
        scales = model.feature_extractor(x)
        global_adj, local_adj = model.scale_priors[0](
            scales[0], model.local_region_mask
        )

    assert global_adj.shape == (2, 6, 6)
    assert local_adj.shape == (2, 6, 6)
    # Cross-region block (0..2 vs 3..5) must be identically zero in local_adj.
    assert (local_adj[:, :3, 3:] == 0).all()
    assert (local_adj[:, 3:, :3] == 0).all()
    # Intra-region edges match global_adj.
    torch.testing.assert_close(local_adj[:, :3, :3], global_adj[:, :3, :3])
    torch.testing.assert_close(local_adj[:, 3:, 3:], global_adj[:, 3:, 3:])
    # Some cross-region edges exist in global_adj under permissive 0.5/0.5 quantiles.
    assert (global_adj[:, :3, 3:] > 0).any()

    # Stricter thresholds yield fewer or equal active edges than permissive thresholds.
    strict = _small_msgm(
        region_ids=(0, 0, 0, 1, 1, 1), pcc_quantile=0.9, md_quantile=0.1
    ).eval()
    with torch.no_grad():
        strict.scale_priors[0].projection.copy_(model.scale_priors[0].projection)
        strict.scale_priors[0].bias.copy_(model.scale_priors[0].bias)
        g_strict, _ = strict.scale_priors[0](scales[0], strict.local_region_mask)
    assert (g_strict > 0).sum() < (global_adj > 0).sum()

    # Eval-mode batch independence: modifying sample 1 does not alter sample 0.
    x_mod = x.clone()
    x_mod[1].mul_(-4.0).add_(2.5)
    with torch.no_grad():
        y0 = model(x)[0]
        y0_mod = model(x_mod)[0]
    torch.testing.assert_close(y0_mod, y0, atol=1e-6, rtol=1e-6)


def test_msgm_graph_encoders_and_mamba_components_contribute() -> None:
    """Every graph branch, Chebyshev order, filter bias, Mamba A/D/gate affects output."""
    torch.manual_seed(2)
    model = _small_msgm(
        region_ids=(0, 0, 0, 1, 1, 1), pcc_quantile=0.5, md_quantile=0.5
    ).eval()
    scales = [torch.randn(2, length, 6, 7) for length in model.scale_lengths]

    with torch.no_grad():
        base_out = model.forward_scales(scales)

    # Perturbing each of the 4 graph encoders, base_embedding, scale_priors,
    # Mamba A_log, D, and gate changes logits measurably.
    targets = [
        model.global_shallow_encoder.convs[0].projection.weight,
        model.global_shallow_encoder.biases[0],
        model.global_deep_encoder.convs[1].projection.weight,
        model.local_shallow_encoder.convs[0].projection.weight,
        model.local_deep_encoder.convs[1].projection.weight,
        model.base_embedding.weight,
        model.scale_priors[0].projection,
        model.scale_priors[0].bias,
        model.msst_mamba.layers[0].mixer.A_log,
        model.msst_mamba.layers[0].mixer.D,
        model.msst_mamba.layers[0].mixer.conv1d.weight,
        model.msst_mamba.layers[0].norm.weight,
    ]
    for param in targets:
        orig = param.detach().clone()
        delta = torch.linspace(-0.5, 0.5, param.numel()).reshape_as(param)
        with torch.no_grad():
            param.add_(delta)
            pert_out = model.forward_scales(scales)
            param.copy_(orig)
        assert not torch.allclose(pert_out, base_out, atol=1e-6)


def test_msgm_chebyshev_bias_sign_and_mamba_l2_normalization() -> None:
    """Graph layer subtracts filter_bias (ReLU(out - bias)) and L2-normalizes streams."""
    torch.manual_seed(3)
    model = _small_msgm().eval()
    enc = model.global_shallow_encoder
    x = torch.randn(1, 4, 6, 7)
    adj = torch.eye(6).unsqueeze(0)
    with torch.no_grad():
        # Large positive bias with ReLU(out - bias) zeros the graph conv activations,
        # leaving only tokenizer.bias; a large negative bias would keep activations > 0.
        enc.biases[0].fill_(1e4)
        out_pos = enc(x, adj)
        expected_zero_act = enc.tokenizer.bias.view(1, 1, -1).expand_as(out_pos)
        torch.testing.assert_close(out_pos, expected_zero_act, atol=1e-6, rtol=1e-6)

    # Uniformly scaling msst_mamba.norm.weight leaves L2-normalized embeddings unchanged.
    scales = [torch.randn(2, length, 6, 7) for length in model.scale_lengths]
    with torch.no_grad():
        y_ref = model.forward_scales(scales)
        model.msst_mamba.norm.weight.mul_(7.5)
        y_scaled = model.forward_scales(scales)
    torch.testing.assert_close(y_scaled, y_ref, atol=1e-5, rtol=1e-5)


def test_msgm_nondefault_activations_and_single_scale() -> None:
    """Custom activation, graph_activation, and single-scale setup run cleanly."""
    torch.manual_seed(4)
    m_default = _small_msgm(sub_window_seconds=(2.0,)).eval()
    m_gelu = _small_msgm(
        sub_window_seconds=(2.0,),
        activation=nn.GELU,
        graph_activation=nn.ELU,
        chebyshev_order=2,
        dt_rank=4,
    ).eval()
    x = torch.randn(2, 6, 800)
    with torch.no_grad():
        y1 = m_default(x)
        y2 = m_gelu(x)
    assert y1.shape == y2.shape == (2, 2)
    assert torch.isfinite(y1).all() and torch.isfinite(y2).all()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_chans": 1}, "at least 2 channels"),
        ({"region_ids": (0, 1)}, "region_ids length"),
        ({"freq_bands": ((10.0, 10.0),)}, "low < high"),
        ({"freq_bands": ((1.0, 60.0),)}, "exceeds Nyquist"),
        (
            {"n_times": 200, "sub_window_seconds": (2.0,)},
            "must be shorter than n_times",
        ),
        (
            {"n_times": 210, "sub_window_seconds": (2.0,), "sub_overlap": 0.5},
            "at least 2 steps",
        ),
        (
            {
                "sfreq": 100.0,
                "sub_window_seconds": (0.01,),
                "freq_bands": ((1.0, 4.0),),
            },
            "at least 2",
        ),
        (
            {
                "n_times": 800,
                "sfreq": 100.0,
                "sub_window_seconds": (0.05,),
                "freq_bands": ((1.0, 4.0),),
            },
            "fewer than 2 frequency bins",
        ),
        ({"activation": nn.SiLU()}, "activation must be an nn.Module subclass"),
        (
            {"graph_activation": "relu"},
            "graph_activation must be an nn.Module subclass",
        ),
    ],
)
def test_msgm_construction_validation(kwargs: dict, match: str) -> None:
    """Invalid model configurations fail fast at construction with ValueError."""
    with pytest.raises(ValueError, match=match):
        _small_msgm(**kwargs)


def test_msgm_forward_input_validation() -> None:
    """Forward methods validate input rank, channel count, length, and scale count."""
    model = _small_msgm().eval()
    with pytest.raises(ValueError, match="3-D input"):
        model(torch.randn(2, 6))
    with pytest.raises(ValueError, match="channels"):
        model(torch.randn(2, 5, 800))
    with pytest.raises(ValueError, match="n_times=800"):
        model(torch.randn(2, 6, 700))
    with pytest.raises(ValueError, match="Expected 2 scale tensors"):
        model.forward_scales([torch.randn(2, 12, 6, 7)])
