# Authors: Younghoon Na <38518648+younghoonNa@users.noreply.github.com>
#
# License: BSD (3-clause)
"""Tests of MC2SleepNet: agreement with the released code, geometry, spectrogram."""

import pytest
import torch

from braindecode.models import MC2SleepNet


def _seeded_state(model):
    """Weights drawn in state-dict order, scaled so that both branches matter."""
    generator = torch.Generator().manual_seed(0)
    state = {}
    for key, value in model.state_dict().items():
        if not value.is_floating_point():
            state[key] = value
        elif key.endswith(("running_var", "std")) or (
            value.ndim == 1 and key.endswith("weight")
        ):
            state[key] = torch.rand(value.shape, generator=generator) + 0.5
        else:
            scale = (len(value) / value.numel()) ** 0.5
            state[key] = scale * torch.randn(value.shape, generator=generator)
    return state


def test_mc2sleepnet_matches_released_code():
    """Outputs and gradients of the released code (younghoonNa/MC2SleepNet @8c43b56)
    in float64, on the same weights and input: three epochs of 30 s at 100 Hz.

    The weights come from a seeded generator in this port's state-dict order, mapped
    to the released keys.
    Expected values are the logits in eval mode and the gradients of
    ``out.square().sum()``.
    """
    model = MC2SleepNet(n_chans=1, n_outputs=5, n_times=9000, sfreq=100, n_epochs=3)
    model.load_state_dict(_seeded_state(model))
    model.double().eval()
    noise = torch.randn(1, 3, 3000, generator=torch.Generator().manual_seed(1))
    x = (noise * torch.tensor([1.0, 10.0, 100.0])[:, None]).reshape(1, 1, 9000)

    out = model(x.double())
    out.square().sum().backward()

    expected_out = [
        [-0.069233966, -0.069090146, -0.069325153],
        [-3.545020556, -3.545273425, -3.545347796],
        [-0.786668242, -0.786290566, -0.786555815],
        [-1.459519539, -1.459648542, -1.459476364],
        [2.948838113, 2.948821042, 2.948883987],
    ]
    gradients = {
        "final_layer.weight": [0.069324530, 3.550750562, 0.787733182, 1.461827544],
        # The first layer of each branch: the gradient crosses the whole model.
        "raw_encoder.0.weight": [-16.88305579, 75.23672307, 30.63617693, 0.3656344899],
        "spec_embedding.0.weight": [
            -1.365389172e-02, -1.898563701e-02, -3.982143989e-03, 2.432931809e-02,
        ],
    }  # fmt: skip
    torch.testing.assert_close(
        out[0], torch.tensor(expected_out, dtype=torch.float64), rtol=0, atol=1e-6
    )
    for name, expected in gradients.items():
        # the first 4 outputs of the layer, input 5 of the spectrogram's 129
        grad = model.get_parameter(name).grad.flatten(1)
        grad = grad[:4, 5 if name.startswith("spec") else 0]
        torch.testing.assert_close(
            grad, torch.tensor(expected, dtype=torch.float64), rtol=1e-6, atol=1e-9
        )


def _small(**kwargs):
    """Two epochs of 60 samples, two CNN stages, one layer of each transformer."""
    params = dict(
        n_chans=1, n_outputs=3, n_times=120, sfreq=10, n_epochs=2,
        conv_widths=(8, 16), conv_depths=(1, 2), se_reduction=4, spec_win_length=20,
        spec_hop_length=10, spec_n_fft=32, n_spec_layers=1, n_fusion_layers=1,
        n_heads=2, mlp_dim=16,
    )  # fmt: skip
    return MC2SleepNet(**(params | kwargs))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(n_chans=2), "single-channel"),
        (dict(n_epochs=0), "n_epochs must be at least 1"),
        (dict(n_times=121), "must be a multiple"),
        (dict(conv_depths=(1,)), "one entry per stage"),
        (dict(conv_widths=(), conv_depths=()), "at least one stage"),
        (dict(conv_depths=(1, 0)), "conv_depths must be positive"),
        (dict(conv_kernel_size=2), "positive odd"),
        (dict(conv_pool_size=0), "conv_pool_size must be at least 1"),
        (dict(se_reduction=0), "se_reduction must be between"),
        (dict(se_reduction=9), "se_reduction must be between"),
        (dict(channel_pool_size=0), "must divide conv_widths"),
        (dict(channel_pool_size=3), "must divide conv_widths"),
        (dict(n_heads=0), "n_heads"),
        (dict(n_heads=3), "n_heads"),
        (dict(spec_win_length=1), "spec_win_length"),
        (dict(spec_win_length=33), "spec_win_length"),
        (dict(spec_win_length=61, spec_n_fft=64), "spec_win_length"),
        (dict(spec_hop_length=0), "spec_hop_length must be at least 1"),
        (dict(spec_floor=0.0), "spec_floor must be positive"),
    ],
)
def test_mc2sleepnet_rejects_bad_geometry(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _small(**kwargs)


def test_mc2sleepnet_runs_on_its_shortest_epoch():
    """An epoch as long as one window gives one frame, and the pooling rounds up."""
    model = _small(n_times=40).eval()
    assert model(torch.randn(3, 1, 40)).shape == (3, 3, 2)


def test_mc2sleepnet_spectrogram_of_a_sine():
    """A sine of amplitude A on bin k has magnitude A / 2 * sum(window) there."""
    spectrogram = MC2SleepNet(
        n_chans=1, n_outputs=5, n_times=63000, sfreq=100
    ).log_spectrogram
    time = torch.arange(3000) / 100
    spec = spectrogram(30.0 * torch.sin(2 * torch.pi * 25.0 * time)[None])
    # 25 Hz is bin 64 of 256 at 100 Hz; 3000 samples hold 29 windows of 200
    assert spec.shape == (1, 129, 29)
    assert (spec.argmax(dim=1) == 64).all()
    hamming = 0.54 - 0.46 * torch.cos(2 * torch.pi * torch.arange(200) / 199)
    expected = 20 * torch.log10(15.0 * hamming.sum())
    torch.testing.assert_close(
        spec[0, 64], expected.expand(29), atol=1e-2, rtol=0
    )
    # silence stays finite at the floor of 1e-6, then mean and std apply
    spectrogram.mean.fill_(-100.0)
    spectrogram.std.fill_(4.0)
    silent = spectrogram(torch.zeros(1, 3000))
    torch.testing.assert_close(silent, torch.full((1, 129, 29), -5.0))
