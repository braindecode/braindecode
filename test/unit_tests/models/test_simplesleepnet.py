"""SimpleSleepNet without positional features, Dreem 39286e29."""

import pytest
import torch

from braindecode.models import SimpleSleepNet


@pytest.mark.parametrize(
    "name,value",
    [
        ("sfreq", 128),
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 0),
        ("n_times", 3001),
        ("n_filters", 0),
        ("epoch_hidden_size", 0),
        ("sequence_hidden_size", 0),
        ("attention_size", 0),
        ("n_layers", 0),
        ("n_layers", True),
        ("n_layers", 1.5),
        ("drop_prob", -0.01),
        ("drop_prob", 1),
        ("activation", torch.nn.Tanh()),
        ("clip_value", 0),
        ("norm_eps", 0),
        ("power_floor", 0),
        ("power_floor", float("inf")),
    ],
)
def test_invalid_configuration(name, value):
    params = dict(n_outputs=5, n_chans=1, n_times=3000)
    with pytest.raises(ValueError, match=name):
        SimpleSleepNet(**{**params, name: value})


@torch.no_grad()
def test_simplesleepnet_reference():
    """Match all logits of Dreem ModuloNet with nonuniform training statistics."""
    model = SimpleSleepNet(
        n_outputs=2,
        n_chans=2,
        n_times=12000,
        n_filters=4,
        epoch_hidden_size=3,
        attention_size=6,
        sequence_hidden_size=4,
    ).eval()
    for p in model.parameters():
        values = torch.sin(torch.arange(p.numel()) * 0.73 + 0.8) * 0.35
        p.copy_(values.reshape_as(p))
    model.spectral_mean.copy_(torch.linspace(-9, -5, 258).reshape(2, 129))
    model.spectral_std.copy_(torch.linspace(0.5, 2, 258).reshape(2, 129))
    x = (
        (torch.cos(torch.arange(24000, dtype=torch.double).square() / 110) * 270)
        .float()
        .reshape(1, 2, -1)
    )
    expected = x.new_tensor(
        [
            [
                [0.5773398280, 0.6472823620, 0.6896817088, 0.7447564602],
                [0.6718130112, 0.7472015619, 0.7905077338, 0.8535110950],
            ]
        ]
    )
    torch.testing.assert_close(model(x), expected, atol=2e-6, rtol=0)


@pytest.mark.parametrize("std, dtype", [(0.0, torch.float32), (1e-5, torch.float16)])
def test_simplesleepnet_constant_spectral_bins(std, dtype):
    """Exclude unrepresentable bins before they reach the spectral projection."""
    model = SimpleSleepNet(n_chans=1, n_times=3000, n_outputs=5).to(dtype).eval()
    model.spectral_std[0, 0] = std
    x = torch.zeros(1, 1, 3000, dtype=dtype)
    logits = model(x)
    # Set the mean to the log-power floor so that DC contributes zero.
    model.spectral_mean[0, 0] = -20
    model.spectral_std[0, 0] = 1
    torch.testing.assert_close(logits, model(x), rtol=0, atol=0)


def test_simplesleepnet_clipping_and_silence():
    model = SimpleSleepNet(
        n_outputs=5,
        n_chans=1,
        n_times=9000,
        clip_value=20,
        power_floor=1e-12,
        norm_eps=0.5,
    ).eval()
    x = torch.randn(1, 1, 9000) * 50
    x[..., 3000:6000] = 0
    # Silence gives log10(1e-12) / (1 + 0.5) in every bin of the middle epoch.
    torch.testing.assert_close(model._spectra(x)[1], torch.full((1, 28, 129), -8.0))
    x.requires_grad_()
    logits = model(x)
    torch.testing.assert_close(logits, model(x.clamp(-20, 20)))
    (grad,) = torch.autograd.grad(logits[0, 0, 1], x)
    assert torch.isfinite(grad).all()
    assert (grad.unflatten(-1, (3, 3000)).abs().sum(-1)[0, 0, [0, 2]] > 0).all()
    with pytest.raises(ValueError, match="n_times"):
        model(x[..., :-1])
