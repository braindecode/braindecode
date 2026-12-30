# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD-3
"""Unit tests for :class:`braindecode.models.NeuroShieldFM`."""

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import NeuroShieldFM


def _make_chs_info(n_chans: int = 4, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    chs = []
    for i in range(n_chans):
        loc = np.zeros(12, dtype=np.float64)
        loc[:3] = rng.uniform(-0.08, 0.08, size=3)
        chs.append({"ch_name": f"E{i + 1}", "kind": "eeg", "loc": loc})
    return chs


def _small_model(**kwargs) -> NeuroShieldFM:
    defaults = dict(
        n_outputs=3,
        chs_info=_make_chs_info(4),
        n_times=100,
        sfreq=500.0,
        patch_size=25,
        embed_dim=32,
        num_heads=4,
        temporal_depth=1,
        channel_depth=1,
        drop_prob=0.0,
    )
    defaults.update(kwargs)
    return NeuroShieldFM(**defaults).eval()


def test_chs_info_positions_permutation_invariance_and_coord_scale():
    torch.manual_seed(0)
    chs = _make_chs_info(4, seed=1)
    model = _small_model(chs_info=chs, coord_scale=100.0)
    pos_2d = torch.tensor(np.array([c["loc"][:3] for c in chs]), dtype=torch.float32)
    pos_3d = pos_2d.unsqueeze(0).expand(2, -1, -1).clone()
    x = torch.randn(2, 4, 100)

    with torch.no_grad():
        out_default = model(x)
        out_2d = model(x, pos=pos_2d)
        out_3d = model(x, pos=pos_3d)
        torch.testing.assert_close(out_default, out_2d)
        torch.testing.assert_close(out_default, out_3d)

        # Permuting both channels and their 3D coordinates preserves output.
        perm = torch.tensor([2, 0, 3, 1])
        out_perm = model(x[:, perm], pos=pos_2d[perm])
        torch.testing.assert_close(out_perm, out_default, atol=1e-5, rtol=1e-5)

        # Shifted coordinates must visibly change the output.
        out_shifted = model(x, pos=pos_2d + 0.05)
        assert not torch.allclose(out_shifted, out_default, atol=1e-4)

        # coord_scale=None on pre-scaled coords matches coord_scale=100.0 on raw coords.
        unscaled = _small_model(chs_info=chs, coord_scale=None)
        unscaled.load_state_dict(model.state_dict(), strict=True)
        out_unscaled = unscaled(x, pos=pos_2d * 100.0)
        torch.testing.assert_close(out_unscaled, out_default)


def test_variable_channels_variable_times_and_ch_mask():
    torch.manual_seed(1)
    model = _small_model(chs_info=None, n_chans=4)

    with torch.no_grad():
        # Variable channel counts via explicit pos.
        for n_ch in (1, 6):
            x_c = torch.randn(2, n_ch, 100)
            p_c = torch.randn(2, n_ch, 3) * 0.08
            out_c = model(x_c, pos=p_c)
            assert out_c.shape == (2, 3) and torch.isfinite(out_c).all()

        # Non-divisible length pads on the right to match explicit zero-padding.
        x_odd = torch.randn(2, 4, 63)
        p_4 = torch.randn(2, 4, 3) * 0.08
        x_padded = F.pad(x_odd, (0, 12))  # 63 -> 75 (3 patches of 25)
        out_odd = model(x_odd, pos=p_4)
        out_pad = model(x_padded, pos=p_4)
        torch.testing.assert_close(out_odd, out_pad)

    # ch_mask with NaN padding matches each sample run alone and stops gradients.
    n_real = [1, 4, 2]
    xs = [torch.randn(k, 100) for k in n_real]
    ps = [torch.randn(k, 3) * 0.08 for k in n_real]
    mask = torch.arange(4) < torch.tensor(n_real)[:, None]
    x_batch = torch.full((3, 4, 100), float("nan"))
    p_batch = torch.full((3, 4, 3), float("nan"))
    for i, (xi, pi) in enumerate(zip(xs, ps)):
        x_batch[i, : len(xi)] = xi
        p_batch[i, : len(pi)] = pi
    x_batch.requires_grad_(True)
    out = model(x_batch, pos=p_batch, ch_mask=mask)
    out.sum().backward()
    assert torch.equal(x_batch.grad[~mask], torch.zeros_like(x_batch.grad[~mask]))
    with torch.no_grad():
        expected = torch.cat(
            [model(xi[None], pos=pi[None]) for xi, pi in zip(xs, ps)], dim=0
        )
    torch.testing.assert_close(out.detach(), expected)


@pytest.mark.parametrize("num_heads", [4, 6])
def test_alibi_temporal_order_sensitivity(num_heads):
    torch.manual_seed(2)
    embed_dim = num_heads * 8
    model = _small_model(embed_dim=embed_dim, num_heads=num_heads, patch_size=25)
    assert model.alibi_slopes.shape == (num_heads,)
    assert (model.alibi_slopes > 0).all()

    # Reversing patch order changes the output because bidirectional ALiBi
    # penalizes distance from the temporal CLS token at position 0.
    x = torch.randn(2, 4, 100)
    x_rev_patches = x.view(2, 4, 4, 25).flip(dims=[2]).reshape(2, 4, 100)
    with torch.no_grad():
        out_fwd = model(x)
        out_rev = model(x_rev_patches)
    assert not torch.allclose(out_fwd, out_rev, atol=1e-4)


def test_embedding_normalization_and_return_features():
    torch.manual_seed(3)
    model_l2 = _small_model(n_outputs=0, normalize_embedding=True)
    model_raw = _small_model(n_outputs=0, normalize_embedding=False)
    model_raw.load_state_dict(model_l2.state_dict(), strict=True)
    x = torch.randn(2, 4, 100)

    with torch.no_grad():
        emb_l2 = model_l2(x)
        emb_raw = model_raw(x)
        feats = model_l2(x, return_features=True)

    assert emb_l2.shape == (2, 32)
    torch.testing.assert_close(emb_l2.norm(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5)
    assert not torch.allclose(emb_raw.norm(dim=-1), torch.ones(2), atol=1e-2)
    torch.testing.assert_close(feats["features"], emb_l2)
    torch.testing.assert_close(feats["cls_token"], emb_l2)
    torch.testing.assert_close(feats["embedding"], emb_l2)
    assert feats["tokens"].shape == (2, 4, 32)


def test_reset_head_and_config_round_trip():
    torch.manual_seed(4)
    model = _small_model(n_outputs=0)
    x = torch.randn(2, 4, 100)
    assert isinstance(model.final_layer, nn.Identity)

    model.reset_head(5)
    assert isinstance(model.final_layer, nn.Linear)
    assert model.n_outputs == 5
    cfg = json.loads(json.dumps(model.get_config()))
    rebuilt = NeuroShieldFM.from_config(cfg).eval()
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(x), model(x))

    model.reset_head(0)
    assert isinstance(model.final_layer, nn.Identity)
    cfg0 = json.loads(json.dumps(model.get_config()))
    rebuilt0 = NeuroShieldFM.from_config(cfg0).eval()
    rebuilt0.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        out0 = rebuilt0(x)
        torch.testing.assert_close(out0, model(x))
        assert out0.shape == (2, 32)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"embed_dim": 30, "num_heads": 4},
        {"patch_size": 0},
        {"embed_dim": 0},
        {"num_heads": 0},
        {"temporal_depth": 0},
        {"channel_depth": 0},
        {"mlp_ratio": 0},
        {"drop_prob": -0.1},
        {"drop_prob": 1.1},
        {"coord_scale": 0.0},
        {"norm_eps": 0.0},
        {"emb_norm_eps": 0.0},
        {"cls_init_std": 0.0},
        {"on_non_divisible": "invalid"},
        {"n_times": 63, "patch_size": 25, "on_non_divisible": "error"},
        {"n_times": 10, "patch_size": 25, "on_non_divisible": "crop"},
    ],
)
def test_invalid_construction_parameters_raise(bad_kwargs):
    with pytest.raises(ValueError):
        _small_model(**bad_kwargs)


def test_position_errors_sfreq_warning_and_meta_construction():
    # Partial chs_info positions raise at construction.
    partial_chs = _make_chs_info(3)
    partial_chs[1]["loc"] = np.zeros(12)
    with pytest.raises(ValueError, match="3D position"):
        _small_model(chs_info=partial_chs)

    # Non-500 Hz warns.
    with pytest.warns(UserWarning, match="pretrained at 500 Hz"):
        _small_model(sfreq=250.0)

    # Missing positions raise in forward; bad pos shapes raise in forward.
    no_pos = _small_model(chs_info=None, n_chans=3)
    x = torch.randn(2, 3, 100)
    with pytest.raises(ValueError, match="3D electrode positions"):
        no_pos(x)
    with pytest.raises(ValueError, match="pos must have shape"):
        no_pos(x, pos=torch.randn(2, 3, 2))
    with pytest.raises(ValueError, match="pos must have shape"):
        no_pos(x, pos=torch.randn(5, 3, 3))

    # Meta-device construction matches CPU twin after loading state_dict.
    chs = _make_chs_info(4, seed=7)
    cpu_model = _small_model(chs_info=chs)
    with torch.device("meta"):
        meta_model = _small_model(chs_info=chs)
    meta_model.to_empty(device="cpu")
    meta_model.load_state_dict(cpu_model.state_dict(), strict=True)
    # Restore non-persistent buffers rebuilt from chs_info/num_heads on CPU.
    meta_model.default_pos.copy_(cpu_model.default_pos)
    meta_model.alibi_slopes.copy_(cpu_model.alibi_slopes)
    x4 = torch.randn(2, 4, 100)
    with torch.no_grad():
        assert torch.equal(meta_model(x4), cpu_model(x4))
