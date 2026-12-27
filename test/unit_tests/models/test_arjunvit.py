"""Offline checks against TorchEEG's raw EEG ArjunViT."""

import pytest
import torch

from braindecode import models


@pytest.mark.parametrize(
    "pool, heads, expected",
    [
        ("cls", 2, [-0.05997250551191288, 0.18150327489243906]),
        ("mean", 1, [-0.06013234502332057, 0.17259601805950683]),
    ],
)
def test_arjunvit_reference_logits(pool, heads, expected):
    """TorchEEG 4fbe88bd, float64, with and without output projection."""
    model = (
        models.ArjunViT(
            n_chans=3,
            n_times=12,
            n_outputs=2,
            patch_size=4,
            embed_dim=8,
            depth=1,
            n_heads=heads,
            head_dim=8,
            mlp_dim=16,
            pool=pool,
        )
        .double()
        .eval()
    )
    # Restart the pattern at each slice of the reference’s packed QKV.
    with torch.no_grad():
        for weight in model.parameters():
            v = torch.arange(weight.numel()).reshape(weight.shape)
            weight.copy_(((v * 5 + 1) % 13 - 6) / 25)
    x = torch.linspace(-1, 1, 36, dtype=torch.float64).view(1, 3, 12)
    torch.testing.assert_close(model(x), x.new_tensor([expected]), atol=1e-9, rtol=0)


def test_arjunvit_patch_order():
    """Each token concatenates the time samples of one electrode at a time."""
    model = models.ArjunViT(n_chans=2, n_times=6, n_outputs=2, patch_size=3)
    tokens = []
    model.patch_projection.register_forward_pre_hook(
        lambda _, args: tokens.append(args[0])
    )
    x = torch.arange(12.0).reshape(1, 2, 6)
    model(x)
    torch.testing.assert_close(
        tokens[0], x.new_tensor([[[0, 1, 2, 6, 7, 8], [3, 4, 5, 9, 10, 11]]])
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_outputs", 0),
        ("n_chans", 0),
        ("n_times", 0),
        ("patch_size", 0),
        ("patch_size", 3),
        ("embed_dim", 0),
        ("embed_dim", 1),
        ("depth", 0),
        ("depth", True),
        ("n_heads", 0),
        ("head_dim", 0),
        ("mlp_dim", 0),
        ("norm_eps", 0),
        ("pool", "sum"),
        ("drop_prob", -0.1),
        ("drop_prob", 1.0),
        ("embed_drop_prob", 1.0),
        ("embed_drop_prob", 1.1),
        ("activation", None),
    ],
)
def test_arjunvit_invalid_parameters(name, value):
    params = dict(n_outputs=2, n_chans=32, n_times=128)
    with pytest.raises(ValueError, match=name):
        models.ArjunViT(**(params | {name: value}))
