# Authors: Braindecode developers
#
# License: BSD (3-clause)
"""Behavioral and reference-parity tests for DARNet."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import DARNet


def test_darnet_matches_torcheeg_forward_and_backward():
    """Float64 forward and backward parity with TorchEEG DARNet (commit 4fbe88b)
    and fchest/DARNet (commit 6254e7e).

    Reference values were generated from unmodified
    ``torcheeg.models.transformer.darnet.DARNet(num_electrodes=5, chunk_size=19,
    d_model=16, num_heads=8, attn_dropout=0.1, num_classes=3)`` in float64
    eval mode. TorchEEG precomputes its sinusoidal positional buffer in float32
    (yielding ~1e-8 difference vs float64 sinusoidal encoding; ~3e-14 when
    TorchEEG's buffer is recomputed in float64).
    """
    model = DARNet(n_chans=5, n_outputs=3).double().eval()
    ordered_keys = [
        "token_embedding.temporal_conv.0.weight",
        "token_embedding.temporal_conv.0.bias",
        "token_embedding.temporal_conv.1.weight",
        "token_embedding.temporal_conv.1.bias",
        "token_embedding.temporal_conv.1.running_mean",
        "token_embedding.temporal_conv.1.running_var",
        "token_embedding.spatial_conv.0.weight",
        "token_embedding.spatial_conv.0.bias",
        "token_embedding.spatial_conv.1.weight",
        "token_embedding.spatial_conv.1.bias",
        "token_embedding.spatial_conv.1.running_mean",
        "token_embedding.spatial_conv.1.running_var",
    ]
    for idx in range(2):
        ordered_keys.extend(
            [
                f"stages.{idx}.query.weight",
                f"stages.{idx}.key.weight",
                f"stages.{idx}.value.weight",
                f"stages.{idx}.attn_norm.weight",
                f"stages.{idx}.attn_norm.bias",
                f"stages.{idx}.refine.0.weight",
                f"stages.{idx}.refine.0.bias",
                f"stages.{idx}.refine.1.weight",
                f"stages.{idx}.refine.1.bias",
                f"stages.{idx}.refine.1.running_mean",
                f"stages.{idx}.refine.1.running_var",
                f"stages.{idx}.summary_proj.weight",
                f"stages.{idx}.summary_proj.bias",
            ]
        )
    ordered_keys.extend(["final_layer.weight", "final_layer.bias"])

    state = model.state_dict()
    with torch.no_grad():
        for i, key in enumerate(ordered_keys):
            target = state[key]
            t = torch.arange(target.numel(), dtype=torch.float64)
            vals = 0.28 * torch.sin(0.71 * t + 0.31 * (i + 1)) + 0.17 * torch.cos(
                1.13 * t - 0.19 * (i + 1)
            )
            if key.endswith("running_var") or (
                key.endswith(".weight") and ("norm" in key or ".1." in key)
            ):
                vals = 1.0 + 0.4 * vals
            state[key] = vals.reshape_as(target)
    model.load_state_dict(state, strict=True)

    t = torch.arange(2 * 5 * 19, dtype=torch.float64)
    x = (torch.sin(0.23 * t) + 0.35 * torch.cos(0.67 * t)).reshape(2, 5, 19)
    x.requires_grad_(True)
    y = model(x)
    weights = torch.linspace(-0.8, 1.3, y.numel(), dtype=torch.float64).reshape_as(y)
    (y * weights).sum().backward()

    expected_y = torch.tensor(
        [
            [2.1092794777084, -4.0104036516226, -7.6839234420157],
            [2.1810514477430, -4.0915692683940, -7.9214486187480],
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(y, expected_y, rtol=1e-7, atol=2e-8)

    def fingerprint(grad: torch.Tensor) -> torch.Tensor:
        flat = grad.flatten()
        proj = torch.linspace(-1.0, 1.0, flat.numel(), dtype=flat.dtype)
        return torch.stack([(flat * proj).sum(), flat.norm()])

    torch.testing.assert_close(
        fingerprint(x.grad),
        torch.tensor([0.5369828917605, 1.0511232985356], dtype=torch.float64),
        rtol=1e-6,
        atol=1e-7,
    )

    expected_param_grads = {
        "token_embedding.temporal_conv.0.weight": [1.3826205766383, 1.3288906114685],
        "token_embedding.temporal_conv.0.bias": [0.6640247863334, 0.9492913610231],
        "token_embedding.temporal_conv.1.weight": [0.3479273862501, 0.5255793018611],
        "token_embedding.temporal_conv.1.bias": [0.6407428859006, 0.9153711217143],
        "token_embedding.spatial_conv.0.weight": [9.2442509380716, 2.0045456514335],
        "token_embedding.spatial_conv.0.bias": [0.2229262279549, 0.3339753469122],
        "token_embedding.spatial_conv.1.weight": [0.5171689392596, 0.8943328510602],
        "token_embedding.spatial_conv.1.bias": [0.2111497584113, 0.3219808065776],
        "stages.0.query.weight": [-6.3777138620732, 3.7493560161526],
        "stages.0.key.weight": [0.2828377922930, 1.5779098787207],
        "stages.0.value.weight": [-4.7190098552342, 9.9036262747557],
        "stages.0.attn_norm.weight": [-0.3186278129407, 1.2151694632744],
        "stages.0.attn_norm.bias": [-0.0069486500900, 0.4350454770085],
        "stages.0.refine.0.weight": [0.4264894951247, 6.3418793091119],
        "stages.0.refine.0.bias": [0.8927099925684, 0.9808736399032],
        "stages.0.refine.1.weight": [1.1108342221036, 0.9352547354905],
        "stages.0.refine.1.bias": [0.9013997781477, 0.9674295850108],
        "stages.0.summary_proj.weight": [5.9890320527401, 1.7796801982061],
        "stages.0.summary_proj.bias": [0.9422907719971, 0.7120615650942],
        "stages.1.query.weight": [0.0398411012329, 0.0518821868226],
        "stages.1.key.weight": [0.0392605427884, 0.1298138532769],
        "stages.1.value.weight": [4.9529363379562, 6.6924156091429],
        "stages.1.attn_norm.weight": [2.1200327601245, 7.5368112088467],
        "stages.1.attn_norm.bias": [-0.0004776623711, 7.5248053894995],
        "stages.1.refine.0.weight": [0.1533929946644, 1.1122359608326],
        "stages.1.refine.0.bias": [-0.0026771332018, 0.2147985724250],
        "stages.1.refine.1.weight": [0.0118890287558, 0.5546905372038],
        "stages.1.refine.1.bias": [-0.0089682460210, 0.2117898970031],
        "stages.1.summary_proj.weight": [4.3928289307815, 1.9590315955271],
        "stages.1.summary_proj.bias": [-0.3658203918775, 0.5136103484156],
        "final_layer.weight": [-84.3483552705140, 44.0773012996361],
        "final_layer.bias": [1.6800000000000, 1.4701020372750],
    }
    params = dict(model.named_parameters())
    assert set(params) == set(expected_param_grads)
    for name, expected in expected_param_grads.items():
        torch.testing.assert_close(
            fingerprint(params[name].grad),
            torch.tensor(expected, dtype=torch.float64),
            rtol=1e-6,
            atol=5e-7,
            msg=lambda msg: f"{name}: {msg}",
        )


def test_darnet_published_dtu_configuration_and_free_lengths():
    """Published 64-channel DTU auditory-attention setup and arbitrary time lengths."""
    model = DARNet(n_chans=64, n_outputs=2).eval()
    assert sum(p.numel() for p in model.parameters()) == 69_674
    assert model._min_n_times == 1

    with torch.no_grad():
        for length in (1, 7, 64, 131):
            x = torch.randn(2, 64, length)
            logits = model(x)
            assert logits.shape == (2, 2)
        feats = model(x, return_features=True)
        assert feats["features"].shape == (2, 8)
        torch.testing.assert_close(model.final_layer(feats["features"]), logits)


def test_darnet_attention_dropout_active_only_in_training():
    """Attention dropout regularizes training forwards and is off in eval mode."""
    torch.manual_seed(0)
    dropped = DARNet(n_chans=4, n_outputs=2, drop_prob=0.5)
    undropped = DARNet(n_chans=4, n_outputs=2, drop_prob=0.0)
    undropped.load_state_dict(dropped.state_dict(), strict=True)

    x = torch.randn(4, 4, 24)
    dropped.eval()
    undropped.eval()
    with torch.no_grad():
        assert torch.equal(dropped(x), dropped(x))
        torch.testing.assert_close(dropped(x), undropped(x), rtol=0, atol=0)

    dropped.train()
    undropped.train()
    torch.manual_seed(11)
    train_a = dropped(x)
    train_b = dropped(x)
    assert not torch.allclose(train_a, train_b)
    assert not torch.allclose(train_a, undropped(x))


def test_darnet_custom_hyperparameters_and_stage_lengths():
    """Every configuring hyperparameter wires its target layer and output shape."""
    base_kwargs = dict(
        n_chans=3,
        n_outputs=4,
        embed_dim=12,
        token_expansion=2,
        temporal_kernel_size=5,
        n_stages=3,
        n_heads=3,
        drop_prob=0.0,
        refine_kernel_size=5,
        pool_kernel_size=5,
        pool_stride=3,
        stage_out_dim=5,
        pos_freq_base=500.0,
        batch_norm_eps=1e-2,
        layer_norm_eps=1e-2,
        activation=nn.ReLU,
        refine_activation=nn.GELU,
    )
    model = DARNet(**base_kwargs).eval()
    assert len(model.stages) == 3
    assert model.token_embedding.temporal_conv[0].out_channels == 24
    assert model.token_embedding.temporal_conv[0].kernel_size == (1, 5)
    assert isinstance(model.token_embedding.temporal_conv[2], nn.ReLU)
    assert isinstance(model.token_embedding.spatial_conv[2], nn.ReLU)
    assert isinstance(model.stages[0].refine[2], nn.GELU)
    assert model.stages[0].refine[0].kernel_size == (5,)
    assert model.stages[0].refine[3].kernel_size == 5
    assert model.stages[0].refine[3].stride == 3
    bn_layers = [
        m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]
    ln_layers = [m for m in model.modules() if isinstance(m, nn.LayerNorm)]
    assert len(bn_layers) == 2 + 3 and all(m.eps == 1e-2 for m in bn_layers)
    assert len(ln_layers) == 3 and all(m.eps == 1e-2 for m in ln_layers)

    x = torch.randn(2, 3, 19)
    with torch.no_grad():
        tokens = model.token_embedding(x)
        stage_lengths = []
        for stage in model.stages:
            tokens, summary = stage(tokens)
            stage_lengths.append(tokens.shape[1])
            assert summary.shape == (2, 5)
        # L_0=19 -> (19-1)//3+1 = 7 -> (7-1)//3+1 = 3 -> (3-1)//3+1 = 1
        assert stage_lengths == [7, 3, 1]
        out = model(x)
        feats = model(x, return_features=True)
        assert out.shape == (2, 4)
        assert feats["features"].shape == (2, 15)

        # Changing pos_freq_base, batch_norm_eps, or layer_norm_eps changes outputs
        # when weights are shared (non-zero BN/LN stats/inputs).
        for override in (
            {"pos_freq_base": 10000.0},
            {"batch_norm_eps": 1e-5},
            {"layer_norm_eps": 1e-5},
        ):
            alt = DARNet(**(base_kwargs | override)).eval()
            alt.load_state_dict(model.state_dict(), strict=True)
            assert not torch.allclose(alt(x), out)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"embed_dim": 18, "n_heads": 8}, "divisible"),
        ({"activation": nn.GELU()}, "activation must be an nn.Module subclass"),
        (
            {"refine_activation": "elu"},
            "refine_activation must be an nn.Module subclass",
        ),
    ],
)
def test_darnet_rejects_invalid_configurations(kwargs, match):
    with pytest.raises(ValueError, match=match):
        DARNet(n_chans=4, n_outputs=2, **kwargs)


def test_darnet_forward_rejects_bad_rank_and_channel_count():
    model = DARNet(n_chans=4, n_outputs=2).eval()
    with pytest.raises(ValueError, match="3D input"):
        model.forward(torch.randn(2, 4, 16, 1))
    with pytest.raises(ValueError, match="built for 4 channels"):
        model.forward(torch.randn(2, 3, 16))
