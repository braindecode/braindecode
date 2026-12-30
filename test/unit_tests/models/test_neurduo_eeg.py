"""Behavioral unit tests for NeurDuoEEG."""

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import NeurDuoEEG


def _chs(names=("Fp1", "Fp2", "C3", "C4")):
    return [{"ch_name": name, "kind": "eeg"} for name in names]


def _small_neurduo(chs_info=None, **kwargs):
    defaults = dict(
        n_outputs=3,
        chs_info=chs_info if chs_info is not None else _chs(),
        patch_size=16,
        patch_hidden_dim=8,
        metadata_hidden_dim=8,
        embed_dim=16,
        slow_dim=12,
        n_layers=2,
        slow_n_layers=1,
        fast_d_state=4,
        slow_d_state=4,
        n_heads=4,
        channel_attn_every=2,
        queue_size=8,
        writer_window=4,
        memory_bank_size=4,
        write_every_n_steps=2,
        drop_prob=0.0,
    )
    defaults.update(kwargs)
    return NeurDuoEEG(**defaults).eval()


def test_causality_future_chunks_do_not_affect_past_states():
    """Perturbing future chunks leaves all earlier fused states unchanged."""
    torch.manual_seed(0)
    model = _small_neurduo(normalize_window=False)
    x = torch.randn(2, 4, 16 * 8)
    x_perturbed = x.clone()
    x_perturbed[:, :, 16 * 5 :] += 10.0

    with torch.no_grad():
        f1 = model(x, return_features=True)["features"]
        f2 = model(x_perturbed, return_features=True)["features"]

    assert f1.shape == (2, 4, 8, 28)
    torch.testing.assert_close(f1[:, :, :5, :], f2[:, :, :5, :], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(f1[:, :, 5:, :], f2[:, :, 5:, :])


def test_memory_consolidation_and_bank_capacity():
    """Slow states stay zero before the first write step and respect bank capacity."""
    torch.manual_seed(1)
    model = _small_neurduo(
        normalize_window=False,
        write_every_n_steps=4,
        writer_window=4,
        memory_bank_size=2,
    )
    # Short window (< write_every_n_steps): no memory written, slow half is all zero
    x_short = torch.randn(2, 4, 16 * 3)
    with torch.no_grad():
        f_short = model(x_short, return_features=True)["features"]
    assert f_short.shape == (2, 4, 3, 28)
    assert f_short[..., :16].abs().sum() > 0
    assert torch.equal(f_short[..., 16:], torch.zeros_like(f_short[..., 16:]))

    # Long window (12 chunks -> 3 memory tokens at steps 3, 7, 11)
    x_long = torch.randn(2, 4, 16 * 12)
    with torch.no_grad():
        f_bank2 = model(x_long, return_features=True)["features"]
    # Steps 0..2 precede first write step; steps 3..11 have active slow + context states
    assert torch.equal(f_bank2[:, :, :3, 16:], torch.zeros_like(f_bank2[:, :, :3, 16:]))
    assert f_bank2[:, :, 3:, 16:].abs().sum() > 0

    # Changing memory_bank_size from 2 to 1 with identical weights alters steps >= 7
    # (when >= 2 tokens exist) while keeping steps 0..6 identical.
    model_bank1 = _small_neurduo(
        normalize_window=False,
        write_every_n_steps=4,
        writer_window=4,
        memory_bank_size=1,
    )
    model_bank1.load_state_dict(model.state_dict())
    with torch.no_grad():
        f_bank1 = model_bank1(x_long, return_features=True)["features"]
    torch.testing.assert_close(f_bank1[:, :, :7, :], f_bank2[:, :, :7, :])
    assert not torch.allclose(f_bank1[:, :, 7:, 16:], f_bank2[:, :, 7:, 16:])

    # queue_size bounds the effective memory-writer pooling window when queue_size < writer_window
    m_q2 = _small_neurduo(
        normalize_window=False,
        write_every_n_steps=2,
        writer_window=6,
        queue_size=2,
    )
    m_q6 = _small_neurduo(
        normalize_window=False,
        write_every_n_steps=2,
        writer_window=6,
        queue_size=6,
    )
    m_q6.load_state_dict(m_q2.state_dict())
    assert m_q2.effective_writer_window == 2
    assert m_q6.effective_writer_window == 6
    x_q = torch.randn(2, 4, 16 * 8)
    with torch.no_grad():
        f_q2 = m_q2(x_q, return_features=True)["features"]
        f_q6 = m_q6(x_q, return_features=True)["features"]
    # First write (step 1) pools 2 states in both; step 3 pools 2 vs 4 states
    torch.testing.assert_close(f_q2[:, :, :3, :], f_q6[:, :, :3, :])
    assert not torch.allclose(f_q2[:, :, 3:, 16:], f_q6[:, :, 3:, 16:])


def test_cross_channel_attention_mixes_channels():
    """Interleaved channel attention couples channels; channel_attn_every=0 decouples them."""
    torch.manual_seed(2)
    x = torch.randn(1, 4, 16 * 4)
    x_ch1 = x.clone()
    x_ch1[:, 1, :] += 5.0

    coupled = _small_neurduo(normalize_window=False, channel_attn_every=2)
    with torch.no_grad():
        f_a = coupled(x, return_features=True)["features"]
        f_b = coupled(x_ch1, return_features=True)["features"]
    assert not torch.allclose(f_a[:, 0], f_b[:, 0])

    independent = _small_neurduo(normalize_window=False, channel_attn_every=0)
    with torch.no_grad():
        g_a = independent(x, return_features=True)["features"]
        g_b = independent(x_ch1, return_features=True)["features"]
    torch.testing.assert_close(g_a[:, 0], g_b[:, 0], atol=0.0, rtol=0.0)
    assert not torch.allclose(g_a[:, 1], g_b[:, 1])


def test_electrode_metadata_aliases_references_and_permutation():
    """Legacy 10-20 aliases match modern names, reference tags affect output, and
    channel permutations preserve pooled logits."""
    torch.manual_seed(3)
    modern = _small_neurduo(chs_info=_chs(["T7", "T8", "P7", "P8"]))
    legacy = _small_neurduo(chs_info=_chs(["T3", "T4", "T5", "T6"]))
    legacy.load_state_dict(modern.state_dict())

    x = torch.randn(2, 4, 16 * 4)
    with torch.no_grad():
        y_modern = modern(x)
        y_legacy = legacy(x)
    assert torch.equal(y_modern, y_legacy)

    # Different reference suffixes map to distinct reference_ids
    ref_le = _small_neurduo(chs_info=_chs(["Fp1-LE", "Fp2-LE", "C3-LE", "C4-LE"]))
    ref_a1 = _small_neurduo(chs_info=_chs(["Fp1-A1", "Fp2-A1", "C3-A1", "C4-A1"]))
    ref_a1.load_state_dict(ref_le.state_dict())
    with torch.no_grad():
        assert not torch.allclose(ref_le(x), ref_a1(x))

    # Permuting channels + chs_info permutes features and preserves pooled logits
    order = [2, 0, 3, 1]
    base_names = ["Fp1", "Fp2", "C3", "C4"]
    m1 = _small_neurduo(chs_info=_chs(base_names))
    m2 = _small_neurduo(chs_info=_chs([base_names[i] for i in order]))
    m2.load_state_dict(m1.state_dict())
    with torch.no_grad():
        f1 = m1(x, return_features=True)["features"]
        f2 = m2(x[:, order], return_features=True)["features"]
        torch.testing.assert_close(f2, f1[:, order], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(m2(x[:, order]), m1(x), atol=1e-5, rtol=1e-5)

    # Non-standard channel names fall back to finite non-zero loc[:3]
    custom_chs = [
        {
            "ch_name": f"CUSTOM_{i}",
            "kind": "eeg",
            "loc": np.array([0.1 * (i + 1), 0.02, 0.05, *[0.0] * 9]),
        }
        for i in range(4)
    ]
    m_custom = _small_neurduo(chs_info=custom_chs)
    with torch.no_grad():
        assert m_custom(x).shape == (2, 3)


def test_window_normalization_invariance_and_silence():
    """Window normalization is invariant to positive global scale and channel DC shifts,
    and keeps outputs and gradients finite on all-zero windows."""
    torch.manual_seed(4)
    x = torch.randn(2, 4, 16 * 4)
    dc = torch.tensor([10.0, -5.0, 3.0, 7.0]).view(1, 4, 1)
    x_shifted_scaled = 5.0 * x + dc

    m_norm = _small_neurduo(normalize_window=True)
    with torch.no_grad():
        torch.testing.assert_close(
            m_norm(x), m_norm(x_shifted_scaled), atol=1e-5, rtol=1e-5
        )

    m_raw = _small_neurduo(normalize_window=False)
    m_raw.load_state_dict(m_norm.state_dict())
    with torch.no_grad():
        assert not torch.allclose(m_raw(x), m_raw(x_shifted_scaled))

    # Silent input: finite forward and finite gradients on every trainable parameter
    m_norm.train()
    x_zero = torch.zeros(2, 4, 16 * 4, requires_grad=True)
    out = m_norm(x_zero)
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    assert x_zero.grad is not None and torch.isfinite(x_zero.grad).all()
    for name, param in m_norm.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"

    # Shared scale uses the lower median of positive channel stds (not min or max):
    # with decoupled channels, changing only the smallest or largest-std channel
    # leaves the other channels' normalized representations unchanged.
    m_indep = _small_neurduo(normalize_window=True, channel_attn_every=0)
    base = torch.randn(1, 4, 16 * 4)
    base = base - base.mean(dim=-1, keepdim=True)
    base = base / base.std(dim=-1, keepdim=True)
    x_med = base * torch.tensor([0.2, 2.0, 2.5, 5.0]).view(1, 4, 1)
    x_low = x_med.clone()
    x_low[:, 0] *= 0.5  # alters min std (0.2 -> 0.1), preserves lower median (2.0)
    x_high = x_med.clone()
    x_high[:, 3] *= 10.0  # alters max std (5.0 -> 50.0), preserves lower median (2.0)
    with torch.no_grad():
        f_med = m_indep(x_med, return_features=True)["features"]
        f_low = m_indep(x_low, return_features=True)["features"]
        f_high = m_indep(x_high, return_features=True)["features"]
    torch.testing.assert_close(f_low[:, 1:], f_med[:, 1:], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(f_high[:, :3], f_med[:, :3], atol=1e-5, rtol=1e-5)

    # Single-sample window (patch_size=1, n_times=1 -> dof=0): finite output and x.grad
    m_one = _small_neurduo(
        patch_size=1,
        normalize_window=True,
        write_every_n_steps=1,
    ).train()
    x_one = torch.randn(2, 4, 1, requires_grad=True)
    out_one = m_one(x_one)
    assert torch.isfinite(out_one).all()
    out_one.square().mean().backward()
    assert x_one.grad is not None and torch.isfinite(x_one.grad).all()


def test_construction_and_input_validation():
    """Invalid hyperparameter relations and runtime shapes raise ValueError."""
    with pytest.raises(ValueError, match="divisible"):
        _small_neurduo(embed_dim=14, n_heads=4, channel_attn_every=2)
    with pytest.raises(ValueError, match="dt_min"):
        _small_neurduo(dt_min=0.2, dt_max=0.1)
    with pytest.raises(ValueError, match="patch_size"):
        _small_neurduo(n_times=8, patch_size=16)
    with pytest.raises(ValueError, match="activation"):
        _small_neurduo(activation=nn.GELU())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one channel"):
        _small_neurduo(chs_info=[])
    with pytest.raises(ValueError, match="unresolved channels"):
        _small_neurduo(chs_info=[{"ch_name": "UNKNOWN_CH", "kind": "eeg"}])
    with pytest.raises(ValueError, match="max_reference_types"):
        _small_neurduo(
            chs_info=[{"ch_name": "Fp1-A1", "kind": "eeg"}], max_reference_types=5
        )

    model = _small_neurduo(patch_size=16, patch_stride=8)
    with pytest.raises(ValueError, match="at least 16 time samples"):
        model(torch.randn(1, 4, 15))
    with pytest.raises(ValueError, match="channels"):
        model(torch.randn(1, 3, 64))

    # Overlapping patch_stride=8 on n_times=40 gives 1 + (40 - 16) // 8 = 4 steps
    with torch.no_grad():
        feats = model(torch.randn(2, 4, 40), return_features=True)
    assert feats["features"].shape == (2, 4, 4, 28)
    assert feats["embedding"].shape == (2, 28)
    assert feats["cls_token"] is None


def test_architecture_parameters_and_small_backbone_count():
    """All configuring parameters wire into module shapes, and NeurDuo-Small's
    default backbone matches the paper's 4.70M parameter count."""
    model = _small_neurduo(
        patch_kernel_sizes=(3, 5),
        patch_refine_kernel_size=5,
        fast_conv_kernel_size=2,
        slow_conv_kernel_size=5,
        activation=nn.SiLU,
    )
    shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert shapes["signal_patch_encoder.branches.1.0.weight"] == (8, 1, 5)
    assert shapes["signal_patch_encoder.branches.0.2.weight"] == (8, 8, 5)
    assert shapes["signal_patch_encoder.merge.0.weight"] == (8, 16, 1)
    assert shapes["fast_backbone.blocks.0.conv1d.weight"] == (32, 1, 2)
    assert shapes["slow_backbone.blocks.0.conv1d.weight"] == (24, 1, 5)
    assert isinstance(model.signal_patch_encoder.merge[1], nn.SiLU)

    # Exact NeurDuo-Small backbone parameter count from README (4.70M = 4,703,554)
    with torch.device("meta"):
        small = NeurDuoEEG(chs_info=_chs(), n_outputs=None)
    backbone_params = sum(p.numel() for p in small.parameters())
    assert backbone_params == 4_703_554


def test_mamba1_output_gate_receives_gradients_and_modulates_output():
    """The z-gating half of Mamba-1 in_proj contributes to outputs and gradients."""
    torch.manual_seed(5)
    model = _small_neurduo(normalize_window=False).train()
    x = torch.randn(2, 4, 16 * 4)
    out = model(x)
    out.square().mean().backward()

    block = model.fast_backbone.blocks[0]
    d_inner = block.d_inner
    assert block.in_proj.weight.grad is not None
    assert block.in_proj.weight.grad[d_inner:].abs().sum() > 0

    model.eval()
    with torch.no_grad():
        y_before = model(x)
        block.in_proj.weight[d_inner:].zero_()
        y_after = model(x)
    assert not torch.allclose(y_before, y_after)
