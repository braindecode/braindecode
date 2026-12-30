# Authors: Braindecode developers
#
# License: BSD-3-Clause
"""Unit tests for EEG2Rep-specific mathematical behaviour and validation."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import EEG2Rep


def test_construction_and_input_validation():
    # embed_dim must be divisible by n_heads.
    with pytest.raises(ValueError, match="divisible"):
        EEG2Rep(n_chans=4, n_outputs=2, embed_dim=18, n_heads=8)

    # activation and input_activation must be nn.Module classes, not instances.
    with pytest.raises(ValueError, match="activation must be an nn.Module class"):
        EEG2Rep(n_chans=4, n_outputs=2, activation=nn.GELU())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="input_activation must be an nn.Module class"):
        EEG2Rep(n_chans=4, n_outputs=2, input_activation=nn.SiLU())  # type: ignore[arg-type]

    # Minimum window length is pool_size * (conv_kernel_size // 2 + 1).
    # For conv_kernel_size=7, pool_size=2 -> min_n_times = 8; 7 must fail at init.
    with pytest.raises(ValueError, match="8"):
        EEG2Rep(n_chans=4, n_outputs=2, n_times=7, conv_kernel_size=7, pool_size=2)
    model = EEG2Rep(
        n_chans=4, n_outputs=2, n_times=8, conv_kernel_size=7, pool_size=2
    ).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 4, 8)).shape == (2, 2)

    # Custom pool_size=3, conv_kernel_size=5 -> min_n_times = 3 * (2 + 1) = 9.
    with pytest.raises(ValueError, match="9"):
        EEG2Rep(n_chans=4, n_outputs=2, n_times=8, conv_kernel_size=5, pool_size=3)
    custom = EEG2Rep(
        n_chans=4, n_outputs=2, n_times=9, conv_kernel_size=5, pool_size=3
    ).eval()
    with torch.no_grad():
        assert custom(torch.randn(2, 4, 9)).shape == (2, 2)

    # Forward rejects non-3D tensors and wrong channel counts directly on forward().
    with pytest.raises(ValueError, match="3D"):
        model.input_embedding(torch.randn(2, 1, 4, 16))
    with pytest.raises(ValueError, match="channels"):
        model(torch.randn(2, 3, 16))


def test_tokenizer_and_positional_pipeline_matches_explicit_formula():
    """Verify the 3-layer reflection-padded conv stem and dual-LayerNorm sinusoidal
    encoding against explicit functional equations (including even kernel asymmetry)."""
    torch.manual_seed(0)
    # Use residual_scale=0.0 with 1 block so encoder norms evaluate exact identity
    # around the post-positional representations, and even conv_kernel_size=4 to
    # guard asymmetric (pad_left=1, pad_right=2) reflection padding.
    model = (
        EEG2Rep(
            n_chans=3,
            n_outputs=2,
            embed_dim=8,
            n_layers=1,
            n_heads=2,
            conv_kernel_size=4,
            pool_size=2,
            input_activation=nn.ELU,
            residual_scale=0.0,
            layer_norm_eps=1e-6,
            pos_freq_base=500.0,
            drop_prob=0.0,
        )
        .double()
        .eval()
    )
    x = torch.randn(2, 3, 14, dtype=torch.float64)

    # Independent functional reference of stem -> patch_norm -> +PE -> pos_norm -> encoder norms.
    stem = model.input_embedding
    u = F.conv2d(x.unsqueeze(1), stem.spatial_conv.weight, stem.spatial_conv.bias)
    u = u.transpose(1, 2)  # (B, 1, D, T)
    u = F.elu(
        F.conv2d(
            F.pad(u, (1, 2, 0, 0), mode="reflect"),
            stem.temporal_conv1.weight,
            stem.temporal_conv1.bias,
        )
    )
    u = F.max_pool2d(u, kernel_size=(1, 2), stride=(1, 2))  # (B, 1, D, 7)
    u = F.conv2d(
        F.pad(u, (1, 2, 0, 0), mode="reflect"),
        stem.temporal_conv2.weight,
        stem.temporal_conv2.bias,
    )
    raw_patches = F.elu(u.squeeze(1).transpose(1, 2))  # (B, 7, 8)

    normed = F.layer_norm(
        raw_patches, (8,), model.patch_norm.weight, model.patch_norm.bias, eps=1e-6
    )
    pos_idx = torch.arange(7, dtype=torch.float64).unsqueeze(1)
    div = torch.exp(torch.arange(0, 8, 2, dtype=torch.float64) * (-math.log(500.0) / 8))
    pe = torch.zeros(7, 8, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(pos_idx * div)
    pe[:, 1::2] = torch.cos(pos_idx * div)
    after_pos = F.layer_norm(
        normed + pe.unsqueeze(0),
        (8,),
        model.pos_norm.weight,
        model.pos_norm.bias,
        eps=1e-6,
    )
    blk = model.encoder[0]
    expected_tokens = F.layer_norm(
        F.layer_norm(after_pos, (8,), blk.attn_norm.weight, blk.attn_norm.bias, 1e-6),
        (8,),
        blk.ffn_norm.weight,
        blk.ffn_norm.bias,
        1e-6,
    )

    with torch.no_grad():
        feats = model(x, return_features=True)
    torch.testing.assert_close(feats["features"], expected_tokens, atol=1e-13, rtol=1e-13)


def test_scaled_residual_parameters_and_reset():
    torch.manual_seed(1)
    base_kw = dict(
        n_chans=3,
        n_outputs=2,
        embed_dim=8,
        n_layers=2,
        n_heads=2,
        hidden_dim=24,
        drop_prob=0.0,
    )
    zero_scaled = EEG2Rep(**base_kw, residual_scale=0.0).double().eval()
    active = EEG2Rep(**base_kw, residual_scale=0.75).double().eval()

    # Copy non-scale weights from active into zero_scaled so only residual_scale differs.
    state = active.state_dict()
    for k in list(state):
        if k.endswith(("attn_scale", "ffn_scale")):
            state[k] = torch.tensor(0.0, dtype=torch.float64)
    zero_scaled.load_state_dict(state)

    x = torch.randn(2, 3, 20, dtype=torch.float64)
    # Test attn_scale and ffn_scale independently so zeroing or swapping either fails.
    attn_only_state = {
        k: (
            torch.tensor(0.75, dtype=torch.float64)
            if k.endswith("attn_scale")
            else torch.tensor(0.0, dtype=torch.float64)
            if k.endswith("ffn_scale")
            else v.clone()
        )
        for k, v in active.state_dict().items()
    }
    ffn_only_state = {
        k: (
            torch.tensor(0.0, dtype=torch.float64)
            if k.endswith("attn_scale")
            else torch.tensor(0.75, dtype=torch.float64)
            if k.endswith("ffn_scale")
            else v.clone()
        )
        for k, v in active.state_dict().items()
    }
    attn_only = EEG2Rep(**base_kw, residual_scale=0.0).double().eval()
    ffn_only = EEG2Rep(**base_kw, residual_scale=0.0).double().eval()
    attn_only.load_state_dict(attn_only_state)
    ffn_only.load_state_dict(ffn_only_state)

    with torch.no_grad():
        y_zero = zero_scaled(x)
        y_attn = attn_only(x)
        y_ffn = ffn_only(x)
        y_active = active(x)
    assert not torch.allclose(y_zero, y_attn)
    assert not torch.allclose(y_zero, y_ffn)
    assert not torch.allclose(y_attn, y_active)
    assert not torch.allclose(y_ffn, y_active)

    # Verify hidden_dim is wired to the FFN linear layer and reset_parameters restores scales.
    assert active.encoder[0].ffn[0].out_features == 24
    with torch.no_grad():
        active.encoder[0].attn_scale.fill_(9.0)
        active.encoder[0].ffn_scale.fill_(-3.0)
    active.encoder[0].reset_parameters()
    assert active.encoder[0].attn_scale.item() == pytest.approx(0.75)
    assert active.encoder[0].ffn_scale.item() == pytest.approx(0.75)


def test_return_features_pooling_and_odd_length_cropping():
    torch.manual_seed(2)
    model = EEG2Rep(
        n_chans=4,
        n_outputs=3,
        embed_dim=16,
        n_layers=2,
        n_heads=4,
        pool_size=2,
        residual_scale=0.5,
        drop_prob=0.0,
    ).eval()
    # Odd n_times=25 -> MaxPool2d(stride=2, kernel=2) produces 25 // 2 = 12 patches.
    x = torch.randn(2, 4, 25)
    with torch.no_grad():
        logits = model(x)
        out = model(x, return_features=True)
        head_logits = model.final_layer(out["embedding"])

    assert out["features"].shape == (2, 12, 16)
    assert out["embedding"].shape == (2, 16)
    assert out["cls_token"] is None
    assert torch.equal(out["embedding"], out["features"].mean(dim=1))
    assert torch.equal(logits, head_logits)
