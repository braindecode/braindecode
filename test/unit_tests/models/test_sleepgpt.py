# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for SleepGPT."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import SleepGPT


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=4,
        n_outputs=5,
        n_times=80,
        sfreq=100.0,
        n_psg_channels=8,
        epoch_samples=80,
        patch_size=20,
        n_fft=32,
        n_freq_bins=16,
        embed_dim=32,
        n_layers=2,
        n_heads=4,
        tfffn_start_layer=1,
        drop_prob=0.0,
        proj_drop_prob=0.0,
        attn_drop_prob=0.0,
        drop_path_prob=0.0,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.09 * torch.sin(flat * 0.31 + (idx + 1) * 0.47)
            if param.ndim >= 2:
                vals = vals + 0.05 * torch.cos(flat * 0.17 - idx * 0.23)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight.fill_(1.0)
                m.bias.zero_()


def test_sleepgpt_large_param_count_and_return_features():
    # Build Large on meta device so 134.8M parameter count is checked in <10 ms
    with torch.device("meta"):
        large = SleepGPT(n_chans=8, n_outputs=5, n_times=3000, sfreq=100.0)
    assert sum(p.numel() for p in large.parameters()) == 134_807_045

    model = SleepGPT(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 4 * 80, dtype=torch.float64) * 0.19).reshape(
        2, 4, 80
    )
    with torch.no_grad():
        logits = model(x)
        feats = model(x, return_features=True)
        expected = model.final_layer(
            model.head_drop(model.head_norm(feats["features"]))
        )
    assert logits.shape == (2, 5)
    assert feats["features"].shape == (2, 64)
    assert torch.equal(feats["features"], feats["cls_token"])
    assert torch.equal(logits, expected)


def test_sleepgpt_construction_validation():
    with pytest.raises(ValueError):
        SleepGPT(**_small_kwargs(patch_size=21))
    with pytest.raises(ValueError):
        SleepGPT(**_small_kwargs(n_fft=33))
    with pytest.raises(ValueError, match="divisible"):
        SleepGPT(**_small_kwargs(epoch_samples=85, patch_size=20))
    with pytest.raises(ValueError, match="divisible"):
        SleepGPT(**_small_kwargs(embed_dim=30, n_heads=4))
    with pytest.raises(ValueError, match="patch_size"):
        SleepGPT(**_small_kwargs(patch_size=40, epoch_samples=80, n_fft=32))
    with pytest.raises(ValueError, match="n_freq_bins"):
        SleepGPT(**_small_kwargs(n_fft=32, n_freq_bins=18))
    with pytest.raises(ValueError, match="exceed n_fft // 2"):
        SleepGPT(**_small_kwargs(epoch_samples=16, patch_size=16, n_fft=32))
    with pytest.raises(ValueError, match="epoch_samples"):
        SleepGPT(**_small_kwargs(n_times=40, epoch_samples=80))
    with pytest.raises(ValueError, match="activation"):
        SleepGPT(**_small_kwargs(activation=nn.GELU()))  # type: ignore[arg-type]


def test_sleepgpt_canonical_psg_channel_routing_is_permutation_invariant():
    names_a = ["C3-M2", "EOG horizontal", "EMG submental", "EEG Fpz-Cz", "O1-A2"]
    perm = [3, 1, 4, 0, 2]
    names_b = [names_a[i] for i in perm]
    chs_a = [{"ch_name": n, "kind": "eeg"} for n in names_a]
    chs_b = [{"ch_name": n, "kind": "eeg"} for n in names_b]

    m_a = SleepGPT(**_small_kwargs(n_chans=5, chs_info=chs_a)).double().eval()
    m_b = SleepGPT(**_small_kwargs(n_chans=5, chs_info=chs_b)).double().eval()
    _det_fill_(m_a)
    m_b.load_state_dict(m_a.state_dict())

    # Present slots: C3(0), EMG(2), EOG(3), FPZ(5), O1(6); absent: C4(1), F3(4), PZ(7)
    expected_present = torch.tensor([True, False, True, True, False, True, True, False])
    assert torch.equal(m_a.slot_present, expected_present)
    assert torch.equal(m_b.slot_present, expected_present)

    x_a = torch.randn(2, 5, 80, dtype=torch.float64, requires_grad=True)
    x_b = x_a.detach()[:, perm, :].clone().requires_grad_(True)
    y_a = m_a(x_a)
    y_b = m_b(x_b)
    assert torch.allclose(y_a, y_b, atol=1e-13, rtol=0.0)
    y_a.sum().backward()
    assert x_a.grad is not None and torch.isfinite(x_a.grad).all()


def test_sleepgpt_real_stft_matches_torch_stft_in_float64():
    model = SleepGPT(**_small_kwargs()).double().eval()
    # Populate float64 STFT basis for exact machine-precision comparison vs torch.stft
    win64 = torch.hann_window(model.patch_size, periodic=True, dtype=torch.float64)
    pad_l = (model.n_fft - model.patch_size) // 2
    pad_r = model.n_fft - model.patch_size - pad_l
    cwin = torch.nn.functional.pad(win64, (pad_l, pad_r))
    n = torch.arange(model.n_fft, dtype=torch.float64).unsqueeze(0)
    k = torch.arange(model.n_freq_bins, dtype=torch.float64).unsqueeze(1)
    ang = 2.0 * torch.pi * k * n / float(model.n_fft)
    basis64 = torch.cat(
        (cwin * torch.cos(ang), -cwin * torch.sin(ang)), dim=0
    ).unsqueeze(1)
    model.stft_basis.copy_(basis64)

    torch.manual_seed(3)
    epochs = torch.randn(2, 8, 80, dtype=torch.float64)
    actual = model._compute_stft_log_mag(epochs)

    ref_list = []
    for c in range(8):
        spec = torch.stft(
            epochs[:, c],
            model.n_fft,
            model.hop_length,
            model.patch_size,
            win64,
            return_complex=True,
        )
        mag = spec.abs()[:, : model.n_freq_bins, 1:]
        log_m = (10.0 * torch.log10(mag + model.stft_log_eps)).transpose(-2, -1)
        mean = log_m.mean(dim=-1, keepdim=True)
        std = log_m.std(dim=-1, keepdim=True)
        ref_list.append((log_m - mean) / std)
    expected = torch.stack(ref_list, dim=1)
    assert torch.allclose(actual, expected, atol=1e-12, rtol=0.0)


def test_sleepgpt_multiway_routing_center_bias_and_multi_epoch_mean():
    model = SleepGPT(**_small_kwargs(n_layers=2, tfffn_start_layer=1)).double().eval()
    _det_fill_(model)
    # Layer 0 uses split time/FFT FFNs; layer 1 uses shared TF FFN
    assert model.blocks[0].mlp_time is not None and model.blocks[0].mlp_fft is not None
    assert model.blocks[0].mlp_tf is None
    assert model.blocks[1].mlp_tf is not None and model.blocks[1].mlp_time is None

    # Center-bias formula check: 0.5 * y + 0.5 * y.mean(dim=1, keepdim=True)
    expert_cb = model.blocks[1].mlp_tf
    tok = torch.sin(torch.arange(2 * 7 * 32, dtype=torch.float64) * 0.29).reshape(
        2, 7, 32
    )
    with torch.no_grad():
        raw = expert_cb.fc2(expert_cb.act(expert_cb.fc1(tok)))
        expected_cb = 0.5 * raw + 0.5 * raw.mean(dim=1, keepdim=True)
        actual_cb = expert_cb(tok)
    assert torch.allclose(actual_cb, expected_cb, atol=1e-14, rtol=0.0)

    # Multi-epoch feature pooling equals exact arithmetic mean of individual epochs
    ep0 = torch.sin(torch.arange(2 * 4 * 80, dtype=torch.float64) * 0.17).reshape(
        2, 4, 80
    )
    ep1 = torch.cos(torch.arange(2 * 4 * 80, dtype=torch.float64) * 0.23).reshape(
        2, 4, 80
    )
    two_ep = torch.cat((ep0, ep1), dim=-1)
    with torch.no_grad():
        f0 = model(ep0, return_features=True)["features"]
        f1 = model(ep1, return_features=True)["features"]
        f01 = model(two_ep, return_features=True)["features"]
    assert torch.allclose(f01, 0.5 * (f0 + f1), atol=1e-13, rtol=0.0)

    # Verify token_type_embeddings[1], fft_cls_token, and absent-channel key mask are active
    ramp = torch.linspace(-1.5, 1.5, model.embed_dim, dtype=torch.float64)
    with torch.no_grad():
        base_feat = model(ep0, return_features=True)["features"]
        model.token_type_embeddings.weight[1].add_(ramp)
        after_type1 = model(ep0, return_features=True)["features"]
        model.fft_cls_token.add_(ramp)
        after_fft_cls = model(ep0, return_features=True)["features"]

        attn = model.blocks[0].attn
        seq = torch.sin(torch.arange(2 * 6 * 32, dtype=torch.float64) * 0.37).reshape(
            2, 6, 32
        )
        all_valid = torch.ones(1, 1, 1, 6, dtype=torch.bool)
        masked_last = torch.tensor([[[[True, True, True, True, False, False]]]])
        out_all = attn(seq, all_valid)
        out_masked = attn(seq, masked_last)
    assert not torch.allclose(base_feat, after_type1, atol=1e-6)
    assert not torch.allclose(
        after_type1[:, model.embed_dim :],
        after_fft_cls[:, model.embed_dim :],
        atol=1e-6,
    )
    assert not torch.allclose(out_all, out_masked, atol=1e-6)

    # Layer-scale disabled (Huge mode) vs enabled + isolated head_drop and drop_path
    m_nols = SleepGPT(
        **_small_kwargs(
            layer_scale_init=None,
            use_abs_pos_emb=False,
            qkv_bias=False,
            drop_prob=0.0,
            drop_path_prob=0.5,
        )
    ).train()
    assert m_nols.blocks[0].gamma_1 is None
    assert m_nols.pos_embed is None
    x_tr = torch.randn(3, 4, 80)
    torch.manual_seed(10)
    y1 = m_nols(x_tr)
    torch.manual_seed(20)
    y2 = m_nols(x_tr)
    assert not torch.allclose(y1, y2)

    m_hdrop = SleepGPT(**_small_kwargs(drop_prob=0.5, drop_path_prob=0.0)).train()
    torch.manual_seed(10)
    yh1 = m_hdrop(x_tr)
    torch.manual_seed(20)
    yh2 = m_hdrop(x_tr)
    assert not torch.allclose(yh1, yh2)
