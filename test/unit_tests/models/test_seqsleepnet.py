"""Behavior of the SeqSleepNet sleep stager."""

import pytest
import torch

from braindecode.models import SeqSleepNet


@pytest.mark.parametrize(
    "name,value",
    [
        ("sfreq", 128),
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 0),
        ("n_times", 3001),
        ("n_fft", 198),
        ("n_fft", 201),
        ("n_filters", 0),
        ("n_filters", 128),
        ("epoch_hidden_size", 0),
        ("sequence_hidden_size", 0),
        ("epoch_layers", 0),
        ("sequence_layers", 0),
        ("attention_size", 0),
        ("attention_init_std", 0),
        ("activation", torch.nn.Tanh()),
        ("drop_prob", -0.1),
        ("drop_prob", 1),
    ],
)
def test_invalid_configuration(name, value):
    params = dict(n_chans=1, n_outputs=5, n_times=3000)
    with pytest.raises(ValueError, match=name):
        SeqSleepNet(**{**params, name: value})


@torch.no_grad()
def test_epoch_logits():
    """SciPy PSD then PhysioEx 3ae757ac, with deterministic shared weights."""
    model = (
        SeqSleepNet(
            n_chans=2,
            n_outputs=2,
            n_times=9000,
            n_filters=3,
            epoch_hidden_size=4,
            sequence_hidden_size=3,
            epoch_layers=1,
            sequence_layers=1,
            attention_size=3,
        )
        .double()
        .eval()
    )
    for name, param in model.named_parameters():
        # Keep the LSTM input gates responsive to sums over many PSD bins.
        scale = 0.001 if name.startswith("epoch_encoder.weight_ih") else 0.6
        indices = torch.arange(param.numel(), dtype=torch.float64)
        param.copy_(scale * torch.sin(indices * 0.683 + 0.4).view_as(param))
    x = torch.sin(torch.arange(18000, dtype=torch.float64).square() / 100).view(
        1, 2, 9000
    )
    x[:, 0, 3000:6000] *= 3
    x[:, 1, 6000:] *= 10
    expected = x.new_tensor(
        [
            [
                [-0.389051025406, -0.392462201056, -0.301440659647],
                [0.440533333488, 0.674833909819, 0.868827975401],
            ]
        ]
    )
    torch.testing.assert_close(model(x), expected, atol=1e-9, rtol=0)


def test_context_crosses_epoch_boundaries():
    """The central prediction uses both adjacent epochs."""
    torch.manual_seed(39)
    model = SeqSleepNet(n_chans=1, n_outputs=5, n_times=9000, n_fft=200).eval()
    x = torch.randn(1, 1, 9000, requires_grad=True)
    (gradient,) = torch.autograd.grad(model(x)[0, 0, 1], x)
    assert gradient[..., :3000].abs().max() > 0
    assert gradient[..., 6000:].abs().max() > 0
