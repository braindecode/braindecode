# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral unit tests for PHASE (PHASE-T and PHASE-ST)."""

import json

import pytest
import torch

from braindecode.models import PHASE

_SMALL_KW = dict(
    n_chans=4,
    n_outputs=3,
    n_times=570,
    sfreq=1000.0,
    fine_embed_dim=32,
    embed_dim=64,
    fine_depth=2,
    coarse_depth=2,
    refinement_depth=2,
    fine_num_heads=2,
    num_heads=4,
    window_size=8,
    window_shift=4,
    spatial_embed_dim=32,
    spatial_depth=2,
    spatial_num_heads=2,
)


def _activate_spatial_outputs(model: PHASE) -> None:
    """Replace zero-init spatial residual output projections with non-zero weights."""
    assert model.spatial_blocks is not None
    with torch.no_grad():
        for block in model.spatial_blocks:
            torch.nn.init.normal_(block[0].fn[1].proj.weight, std=0.05)
            torch.nn.init.normal_(block[1].fn[1].fc2.weight, std=0.05)


def test_phase_default_parameter_counts_match_paper():
    """Default PHASE-T (106.7M) and PHASE-ST spatial module (3,016,704) match Zhang et al. (2026)."""
    with torch.device("meta"):
        model_t = PHASE(
            n_chans=4, n_outputs=2, n_times=60000, sfreq=1000.0, stage="temporal"
        )
        model_st = PHASE(
            n_chans=4, n_outputs=2, n_times=60000, sfreq=1000.0, stage="spatiotemporal"
        )

    assert model_t.spatial_blocks is None
    assert model_st.spatial_blocks is not None

    temporal_params = sum(
        p.numel()
        for name, p in model_t.named_parameters()
        if not name.startswith("final_layer")
    )
    spatial_params = sum(
        p.numel()
        for name, p in model_st.named_parameters()
        if name.startswith("spatial_")
    )
    assert round(temporal_params / 1e6, 1) == 106.7
    assert spatial_params == 3_016_704


def test_phase_zero_init_identity_and_cross_channel_mixing():
    """PHASE-ST equals PHASE-T at init (H = Z), then mixes channels once spatial weights are active."""
    torch.manual_seed(0)
    model_st = PHASE(**_SMALL_KW, stage="spatiotemporal").eval()
    model_t = PHASE(**_SMALL_KW, stage="temporal").eval()

    st_state = model_st.state_dict()
    model_t.load_state_dict(
        {k: v for k, v in st_state.items() if not k.startswith("spatial_")},
        strict=True,
    )

    x = torch.randn(2, 4, 570)
    with torch.no_grad():
        out_t = model_t(x, return_features=True)
        out_st_init = model_st(x, return_features=True)
        torch.testing.assert_close(out_st_init["tokens"], out_t["tokens"])
        torch.testing.assert_close(model_st(x), model_t(x))

        # Perturb channel 1 and verify PHASE-T keeps channel 0 strictly independent.
        x_alt = x.clone()
        x_alt[:, 1] += 5.0
        out_t_alt = model_t(x_alt, return_features=True)
        torch.testing.assert_close(
            out_t_alt["tokens"][:, 0], out_t["tokens"][:, 0], atol=0.0, rtol=0.0
        )

        # After activating spatial output weights, channel 1 influences channel 0 in PHASE-ST.
        _activate_spatial_outputs(model_st)
        out_st_active = model_st(x, return_features=True)
        out_st_active_alt = model_st(x_alt, return_features=True)
        assert not torch.allclose(out_st_active["tokens"], out_t["tokens"])
        assert not torch.allclose(
            out_st_active_alt["tokens"][:, 0], out_st_active["tokens"][:, 0]
        )


def test_phase_permutation_equivariance_and_variable_geometry():
    """PHASE-ST is permutation equivariant in channels and accepts arbitrary C and T."""
    torch.manual_seed(1)
    model = PHASE(**_SMALL_KW, stage="spatiotemporal").eval()
    _activate_spatial_outputs(model)

    x = torch.randn(2, 4, 570)
    perm = torch.tensor([2, 0, 3, 1])
    with torch.no_grad():
        orig = model(x, return_features=True)
        permuted = model(x[:, perm], return_features=True)
        torch.testing.assert_close(permuted["tokens"], orig["tokens"][:, perm])
        torch.testing.assert_close(permuted["features"], orig["features"])
        torch.testing.assert_close(model(x[:, perm]), model(x))

        # Variable channel counts and window durations match tokenizer grid arithmetic:
        # N = (T + 2 * 48 - 128) // 32 + 1 -> 17 (570 ms), 31 (1 s), 156 (5 s).
        for n_chans, n_times, expected_n in [
            (1, 570, 17),
            (7, 1000, 31),
            (3, 5000, 156),
        ]:
            feat = model(torch.randn(1, n_chans, n_times), return_features=True)
            assert feat["tokens"].shape == (1, n_chans, expected_n, 64)
            assert feat["features"].shape == (1, 64)


def test_phase_shifted_window_and_skip_connection_behavior():
    """Alternating shifts cross boundaries in fine and refinement blocks; skip_proj contributes."""
    torch.manual_seed(2)
    model = PHASE(**_SMALL_KW, stage="temporal").eval()
    x = torch.randn(1, 1, 570)
    x_perturbed = x.clone()
    # Perturb samples near token 10 (inside second unshifted window [8, 16)).
    x_perturbed[:, :, 320:384] += 10.0

    # Check fine_blocks: alternating shift=4 propagates token 10 into [4, 8).
    with torch.no_grad():
        t0 = model.tokenizer(x.reshape(1, 1, 570))
        t1 = model.tokenizer(x_perturbed.reshape(1, 1, 570))
        # Confirm token 5 is untouched before fine_blocks (receptive field < 320).
        torch.testing.assert_close(t0[:, 5], t1[:, 5], atol=0.0, rtol=0.0)
        h0, h1 = t0, t1
        for block in model.fine_blocks:
            h0 = block(h0)
            h1 = block(h1)
        assert not torch.allclose(h0[:, 5], h1[:, 5])

        # Check refinement_blocks: alternating shift=4 also propagates token 10 into [4, 8).
        r0 = torch.randn(1, 17, 64)
        r1 = r0.clone()
        r1[:, 10] += 10.0
        for block in model.refinement_blocks:
            r0 = block(r0)
            r1 = block(r1)
        assert not torch.allclose(r0[:, 5], r1[:, 5])

        # Verify skip_proj changes output (guards against dropping fine skip fusion).
        y_with_skip = model(x)
        model.skip_proj.weight.zero_()
        model.skip_proj.bias.zero_()
        y_no_skip = model(x)
        assert not torch.allclose(y_with_skip, y_no_skip)


def test_phase_rotary_window_mask_and_single_ffn_dropout():
    """RoPE is active, shifted-window padding is masked out, and FFN has no double dropout."""
    torch.manual_seed(4)
    model_default_rope = PHASE(**_SMALL_KW, stage="temporal", drop_prob=0.2).eval()
    model_alt_rope = PHASE(
        **_SMALL_KW, stage="temporal", drop_prob=0.2, rotary_base=100.0
    ).eval()
    model_alt_rope.load_state_dict(model_default_rope.state_dict(), strict=True)

    # 1. Verify no back-to-back dropout on temporal FFN output (only 1 internal + 1 residual).
    for stack in (
        model_default_rope.fine_blocks,
        model_default_rope.coarse_blocks,
        model_default_rope.refinement_blocks,
    ):
        for block in stack:
            active_ffn_dropouts = [
                m
                for m in block[1].modules()
                if isinstance(m, torch.nn.Dropout) and m.p > 0.0
            ]
            assert len(active_ffn_dropouts) == 2

    # 2. Verify RoPE is active: different rotary_base alters temporal outputs.
    x = torch.randn(1, 2, 570)
    with torch.no_grad():
        assert not torch.allclose(model_default_rope(x), model_alt_rope(x))

        # 3. Verify partial shifted window masks left-padded dummy keys:
        # In fine_blocks[1] (window_size=8, shift_size=4), window 0 holds 4 masked
        # pad positions + real tokens [0..3], so tokens [0..3] must match running
        # the same block on the unpadded 4-token slice alone.
        shifted_block = model_default_rope.fine_blocks[1]
        tokens_17 = torch.randn(1, 17, 32)
        out_17 = shifted_block(tokens_17)
        out_4 = shifted_block(tokens_17[:, :4])
        torch.testing.assert_close(out_17[:, :4], out_4)

    # 4. Windowed attention rejects an explicit external attn_mask instead of ignoring it.
    dummy_mask = torch.ones(1, 1, 1, 17, dtype=torch.bool)
    with pytest.raises(ValueError, match="attn_mask"):
        model_default_rope.fine_blocks[0].forward_masked(tokens_17, dummy_mask)


@pytest.mark.parametrize("stage", ["temporal", "spatiotemporal"])
def test_phase_config_roundtrip_reset_head_and_ch_mask(stage):
    """JSON config round-trip, reset_head, return_features, and ch_mask work for both stages."""
    torch.manual_seed(3)
    model = PHASE(**_SMALL_KW, stage=stage).eval()
    if stage == "spatiotemporal":
        _activate_spatial_outputs(model)

    config = json.loads(json.dumps(model.get_config()))
    rebuilt = PHASE.from_config(config).eval()
    rebuilt.load_state_dict(model.state_dict(), strict=True)

    x = torch.randn(2, 4, 570)
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    x_padded = x.clone()
    x_padded[~mask] = float("nan")

    with torch.no_grad():
        torch.testing.assert_close(rebuilt(x), model(x))
        feats = model(x_padded, return_features=True, ch_mask=mask)
        assert feats["cls_token"] is None
        assert feats["features"].shape == (2, 64)
        assert feats["embedding"].shape == (2, 64)
        assert torch.equal(
            feats["tokens"][~mask], torch.zeros_like(feats["tokens"][~mask])
        )
        alone = model(x[1:2, :2])
        batched = model(x_padded, ch_mask=mask)[1:2]
        torch.testing.assert_close(batched, alone)

    model.reset_head(n_outputs=5)
    with torch.no_grad():
        assert model(x).shape == (2, 5)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"stage": "invalid"},
        {"patch_size": 32, "patch_stride": 64},
        {"pool_kernel_size": 4, "pool_stride": 8},
        {"window_size": 8, "window_shift": 8},
        {"fine_embed_dim": 30, "fine_num_heads": 2},
        {"embed_dim": 60, "num_heads": 4},
        {"spatial_embed_dim": 30, "spatial_num_heads": 4},
        {"n_times": 100},
        {"num_heads": 0},
        {"fine_num_heads": 0},
        {"spatial_num_heads": 0},
    ],
)
def test_phase_invalid_configuration_raises(bad_kwargs):
    """Invalid architectural and signal parameters raise ValueError at construction."""
    kwargs = {**_SMALL_KW, **bad_kwargs}
    with pytest.raises(ValueError):
        PHASE(**kwargs)
