# Authors: Braindecode developers
#
# License: BSD-3-Clause
import json

import pytest
import torch
from torch import nn

from braindecode.models import CoCoTEEG

_SMALL = dict(
    n_outputs=3,
    patch_size=10,
    kernel_sizes=(3, 7, 15, 25),
    n_groups=2,
    embed_dim=16,
    n_layers=2,
    n_heads=4,
    drop_prob=0.0,
    drop_path_rate=0.0,
    head_hidden_dim=24,
    head_n_layers=2,
)


def test_multiscale_branches_and_cross_patch_receptive_field():
    """Each conv branch contributes and kernels > 1 mix across patch boundaries."""
    torch.manual_seed(0)
    model = CoCoTEEG(**_SMALL).eval()
    x = torch.randn(2, 3, 40)

    with torch.no_grad():
        base_out = model(x)

    # Zeroing any single multiscale branch changes the output.
    for idx in range(len(_SMALL["kernel_sizes"])):
        altered = CoCoTEEG(**_SMALL).eval()
        altered.load_state_dict(model.state_dict())
        with torch.no_grad():
            altered.tokenizer.conv_bank.branches[idx][0].weight.zero_()
            assert not torch.allclose(altered(x), base_out)

    # Swapping two samples inside patch 1 preserves GroupNorm global statistics
    # over time; multiscale kernels > 1 still mix into patch 0, whereas k=1 does not.
    x_swapped = x.clone()
    x_swapped[:, :, 10] = x[:, :, 19]
    x_swapped[:, :, 19] = x[:, :, 10]
    with torch.no_grad():
        tok_a = model.tokenizer(x).reshape(2, 3, 4, 16)
        tok_b = model.tokenizer(x_swapped).reshape(2, 3, 4, 16)
    assert not torch.allclose(tok_a[:, :, 0, :], tok_b[:, :, 0, :])

    iso = CoCoTEEG(**{**_SMALL, "kernel_sizes": (1, 1), "n_groups": 2}).eval()
    with torch.no_grad():
        iso_a = iso.tokenizer(x).reshape(2, 3, 4, 16)
        iso_b = iso.tokenizer(x_swapped).reshape(2, 3, 4, 16)
    torch.testing.assert_close(iso_a[:, :, 0, :], iso_b[:, :, 0, :])


def test_l2_pooling_trailing_drop_and_temporal_fourier_pe():
    """L2 pooling yields floor(T / P) patches and Fourier PE breaks temporal symmetry."""
    torch.manual_seed(1)
    model = CoCoTEEG(**_SMALL).eval()

    # Trailing samples shorter than patch_size are dropped: 35 // 10 == 3 patches.
    x = torch.randn(2, 4, 35)
    with torch.no_grad():
        feats = model(x, return_features=True)
    assert feats["features"].shape == (2, 4 * 3, 16)
    assert feats["embedding"].shape == (2, 16)
    assert feats["cls_token"] is None

    # Identical signal across all patches gets distinct temporal Fourier encodings,
    # while channel permutations preserve attention-pooled predictions.
    const = torch.ones(2, 3, 30)
    with torch.no_grad():
        toks = model.tokenizer(const).reshape(2, 3, 3, 16)
    assert not torch.allclose(toks[:, :, 0, :], toks[:, :, 1, :])
    torch.testing.assert_close(toks[:, 0, :, :], toks[:, 1, :, :])

    x_perm = x[:, [2, 0, 3, 1], :]
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(x_perm), atol=1e-5, rtol=1e-5)

    # Changing Fourier timescale range alters tokenized features.
    shifted = CoCoTEEG(
        **{**_SMALL, "fourier_min_timescale": 2.0, "fourier_max_timescale": 50.0}
    ).eval()
    shifted.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert not torch.allclose(shifted.tokenizer(x), model.tokenizer(x))


def test_variable_channels_and_times_and_silent_gradients():
    """Default attention pooling handles variable C and T and stays finite on zeros."""
    torch.manual_seed(2)
    model = CoCoTEEG(**_SMALL).eval()
    for n_chans, n_times in ((1, 10), (4, 25), (9, 53)):
        x = torch.randn(2, n_chans, n_times)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 3)
        assert torch.isfinite(out).all()

    # Silent (all-zero) input and zero conv features must both produce finite
    # gradients through L2 pooling (guards l2_pool_eps floor inside sqrt).
    model.train()
    x_zero = torch.zeros(2, 3, 30, requires_grad=True)
    model(x_zero).square().mean().backward()
    assert torch.isfinite(x_zero.grad).all()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )

    zero_stem = CoCoTEEG(**_SMALL).train()
    with torch.no_grad():
        for branch in zero_stem.tokenizer.conv_bank.branches:
            branch[0].bias.zero_()
            branch[1].bias.zero_()
    x_silent = torch.zeros(2, 3, 30, requires_grad=True)
    zero_stem(x_silent).square().mean().backward()
    assert torch.isfinite(x_silent.grad).all()
    assert all(
        torch.isfinite(p.grad).all()
        for p in zero_stem.parameters()
        if p.grad is not None
    )


def test_flatten_pooling_mode():
    """Flatten pooling builds fixed-geometry head and rejects mismatched geometry."""
    torch.manual_seed(3)
    model = CoCoTEEG(n_chans=3, n_times=30, pooling="flatten", **_SMALL).eval()
    x = torch.randn(2, 3, 30)
    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
    assert out.shape == (2, 3)
    assert feats["features"].shape == (2, 3 * 3, 16)
    assert feats["embedding"].shape == (2, 16)
    with pytest.raises(ValueError, match="built for n_chans=3"):
        model(torch.randn(2, 4, 30))
    with pytest.raises(ValueError, match="built for n_times=30"):
        model(torch.randn(2, 3, 40))


def test_layerscale_droppath_and_glu_head_scaling():
    """LayerScale, DropPath schedule, and head residual scaling are wired."""
    torch.manual_seed(4)
    model = CoCoTEEG(**{**_SMALL, "layer_scale": 1e-3, "drop_path_rate": 0.2}).eval()
    # LayerScale initialized to layer_scale in every encoder block.
    for block in model.encoder:
        torch.testing.assert_close(block.gamma_1, torch.full((16,), 1e-3))
        torch.testing.assert_close(block.gamma_2, torch.full((16,), 1e-3))
    # Linear DropPath schedule: 0.0 in block 0, 0.2 in block 1.
    assert isinstance(model.encoder[0].drop_path, nn.Identity)
    assert model.encoder[1].drop_path.drop_prob == pytest.approx(0.2)

    # Changing head_residual_scale changes logits for the same weights.
    x = torch.randn(2, 3, 30)
    scaled = CoCoTEEG(**{**_SMALL, "head_residual_scale": 2.0}).eval()
    scaled.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert not torch.allclose(scaled(x), model(x))

    # head_n_layers=0 works cleanly without residual GLU blocks.
    shallow_head = CoCoTEEG(**{**_SMALL, "head_n_layers": 0}).eval()
    with torch.no_grad():
        assert shallow_head(x).shape == (2, 3)


def test_headless_reset_head_and_config_roundtrip():
    """Headless mode, reset_head, and JSON config round-trip preserve behavior."""
    torch.manual_seed(5)
    headless = CoCoTEEG(**{**_SMALL, "n_outputs": None}).eval()
    x = torch.randn(2, 3, 30)
    with torch.no_grad():
        feats = headless(x, return_features=True)
    assert feats["embedding"].shape == (2, 16)
    with pytest.raises(ValueError, match="headless"):
        headless(x)

    headless.reset_head(5)
    assert headless.n_outputs == 5
    with torch.no_grad():
        y = headless(x)
    assert y.shape == (2, 5)

    # JSON config round-trip reproduces logits bitwise.
    cfg = json.loads(json.dumps(headless.get_config()))
    rebuilt = CoCoTEEG.from_config(cfg).eval()
    rebuilt.load_state_dict(headless.state_dict(), strict=True)
    with torch.no_grad():
        assert torch.equal(rebuilt(x), y)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"embed_dim": 18, "n_heads": 4}, r"embed_dim \(18\).*n_heads \(4\)"),
        (
            {"embed_dim": 16, "kernel_sizes": (3, 5, 7)},
            r"embed_dim \(16\).*n_branches \(3\)",
        ),
        (
            {"embed_dim": 16, "kernel_sizes": (3, 5, 7, 9), "n_groups": 3},
            r"branch_dim \(4\).*n_groups \(3\)",
        ),
        ({"kernel_sizes": (3, 4)}, r"kernel_sizes"),
        ({"kernel_sizes": ()}, r"kernel_sizes"),
        (
            {"fourier_min_timescale": 10.0, "fourier_max_timescale": 10.0},
            r"fourier_min_timescale",
        ),
        ({"n_times": 9, "patch_size": 10}, r"patch_size \(10\).*n_times \(9\)"),
        ({"activation": nn.GELU()}, r"activation"),
        ({"ffn_activation": nn.SiLU()}, r"ffn_activation"),
        ({"pooling": "flatten"}, r"pooling='flatten'"),
    ],
    ids=[
        "heads-divisibility",
        "branches-divisibility",
        "groups-divisibility",
        "even-kernel",
        "empty-kernels",
        "timescale-order",
        "short-window",
        "activation-instance",
        "ffn-activation-instance",
        "flatten-missing-geometry",
    ],
)
def test_invalid_construction_raises_value_error(overrides, match):
    """Invalid hyperparameter combinations fail loudly at construction."""
    with pytest.raises(ValueError, match=match):
        CoCoTEEG(**{**_SMALL, **overrides})


def test_paper_default_config_and_parameter_count():
    """Verify paper Table 1/2 defaults and exact parameter count on meta device."""
    with torch.device("meta"):
        model = CoCoTEEG(n_chans=22, n_outputs=4, n_times=500, sfreq=100.0)

    assert len(model.encoder) == 12
    assert len(model.tokenizer.conv_bank.branches) == 8
    assert model.tokenizer.patch_size == 50
    assert model.encoder[0].attn.num_heads == 8
    assert model.encoder[0].mlp.fc1.out_features == 2048
    assert len(model.final_layer.blocks) == 2
    assert model.final_layer.projector[0].out_features == 1024

    # Analytical parameter count for the default 12-layer D=512 paper config:
    # Tokenizer: 8 conv branches (k in 3..121, 64 ch each) + 8 GroupNorms + LayerNorm(512)
    kernels = (3, 5, 9, 15, 25, 43, 73, 121)
    branch_dim = 512 // len(kernels)
    tokenizer_params = (
        sum(branch_dim * (k + 1) + 2 * branch_dim for k in kernels) + 2 * 512
    )
    # Each PreNormBlock: 2 LayerNorms + TimmAttention (qkv + proj) + SwiGLU (3 linear) + 2 LayerScales
    block_params = (
        2 * (2 * 512)
        + (512 * 1536 + 1536 + 512 * 512 + 512)
        + (512 * 2048 + 2048) * 2
        + (2048 * 512 + 512)
        + 2 * 512
    )
    attn_pool_params = 512 + 1
    # Residual GLU head: projector + 2 GLU blocks + final LayerNorm + skip + out_proj
    head_params = (
        (512 * 1024 + 1024)
        + 2 * (2 * 1024 + 1024 * 2048 + 2048)
        + (2 * 1024)
        + (512 * 1024)
        + (1024 * 4 + 4)
    )
    expected_total = (
        tokenizer_params + 12 * block_params + attn_pool_params + head_params
    )
    actual_total = sum(p.numel() for p in model.parameters())
    assert actual_total == expected_total
