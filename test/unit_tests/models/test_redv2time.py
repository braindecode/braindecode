"""Sleep event timing and training defaults of REDv2-Time."""

import pytest
import torch
from torch import nn

from braindecode.models import REDv2Time


def test_redv2time_reference():
    """Reference logits and derivatives from the TensorFlow CPU path at 24322278."""
    model = REDv2Time(
        n_chans=1,
        n_times=1064,
        n_outputs=2,
        n_filters=8,
        lstm_sizes=(6, 5),
        hidden_size=4,
    ).eval()
    with torch.no_grad():
        # Deterministic values shared with the reference, including both LSTM directions.
        for p in model.parameters():
            if p.requires_grad:
                a = torch.arange(p.numel(), dtype=torch.float64).view_as(p)
                if p.ndim > 1:
                    u = (a * 1.715 + p.numel()).sin() * 4331.43
                    p.copy_((u - u.floor() - 0.5) * (4.5 / p[0].numel() ** 0.5))
                else:
                    p.copy_(0.09 * a.cos() + 0.15)
    a = torch.arange(1064, dtype=torch.float64).view(1, 1, -1)
    x = (torch.sin(0.23 * a) + 0.3 * torch.cos(0.43 * a)).float().requires_grad_()
    scores = model(x)
    torch.testing.assert_close(
        scores[0],
        torch.tensor(
            [
                [0.143206477, 0.143398032, 0.143062085],
                [0.074333675, 0.074579649, 0.074148253],
            ]
        ),
        rtol=0,
        atol=1e-6,
    )
    scores.sum().backward()
    torch.testing.assert_close(
        x.grad[0, 0, 500:560:10],
        torch.tensor(
            [
                0.000392314,
                0.000968251,
                0.000268558,
                -0.001026517,
                0.004720664,
                -0.001269402,
            ]
        ),
        rtol=0,
        atol=1e-7,
    )


def test_redv2time_page():
    """The recurrent stages see 24 s and the loss sees the central 20 s."""
    model = REDv2Time(n_chans=1, n_outputs=2, n_times=5040, sfreq=200).eval()
    lengths = []
    model.lstm1.register_forward_pre_hook(
        lambda _, args: lengths.append(args[0].size(1))
    )
    with torch.no_grad():
        scores = model(torch.zeros(1, 1, 5040))
    assert lengths == [600]
    assert scores.shape == (1, 2, 500)
    torch.testing.assert_close(scores.softmax(1)[:, 1], torch.full((1, 500), 0.1))


def test_redv2time_attach_binary_head():
    """Attaching the binary head preserves the encoder and its configured prior."""
    model = REDv2Time(
        n_chans=1,
        n_times=1048,
        n_filters=8,
        lstm_sizes=(6, 5),
        hidden_size=4,
        positive_prior=0.3,
    ).eval()
    backbone = {k: v.clone() for k, v in model.state_dict().items()}
    model.reset_head(2)
    torch.testing.assert_close(model.final_layer.bias.softmax(0)[1], torch.tensor(0.3))
    after = model.state_dict()
    torch.testing.assert_close(
        {key: after[key] for key in backbone}, backbone, rtol=0, atol=0
    )


def test_redv2time_branches():
    """Both multi-dilation stages halve the width until the last two branches."""
    model = REDv2Time(
        n_chans=1,
        n_outputs=2,
        n_times=1048,
        n_filters=8,
        lstm_sizes=(6, 5),
        hidden_size=4,
        positive_prior=0.3,
    )
    for stage, widths in zip(model.stages, ((8, 4, 2, 2), (16, 8, 4, 4)), strict=True):
        assert [(b[0][0].out_channels, b[0][0].dilation[0]) for b in stage] == list(
            zip(widths, (1, 2, 4, 8))
        )
    assert (
        model.lstm1.hidden_size,
        model.lstm2.hidden_size,
        model.final_layer.in_channels,
    ) == (6, 5, 4)
    torch.testing.assert_close(model.final_layer.bias.softmax(0)[1], torch.tensor(0.3))
    assert model(torch.randn(1, 1, 1048)).shape == (1, 2, 1)


@pytest.mark.parametrize(
    "key,value",
    [
        ("n_chans", 2),
        ("n_outputs", 0),
        ("n_times", 1040),
        ("n_times", 1049),
        ("sfreq", 100),
        ("n_filters", 0),
        ("n_filters", 9),
        ("max_dilation", 0),
        ("max_dilation", 3),
        ("kernel_size", 0),
        ("kernel_size", 2),
        ("pool_size", 0),
        ("pool_size", 1),
        ("lstm_sizes", ()),
        ("lstm_sizes", (0, 2)),
        ("lstm_sizes", (2, 0)),
        ("hidden_size", 0),
        ("conv_crop", -1),
        ("lstm_crop", -1),
        ("positive_prior", 0),
        ("positive_prior", 1),
        ("bn_eps", 0),
        ("bn_momentum", 0),
        ("bn_momentum", 1.1),
        ("drop_prob", 1),
        ("input_drop_prob", -0.1),
        ("activation", nn.ReLU()),
    ],
)
def test_redv2time_settings(key, value):
    # A multiple of 3 isolates the power-of-two check from width divisibility.
    kwargs = dict(n_chans=1, n_outputs=2, n_times=1120, n_filters=24)
    relation_cases = {
        ("n_chans", 2),
        ("n_times", 1040),
        ("n_times", 1049),
        ("sfreq", 100),
        ("n_filters", 9),
        ("max_dilation", 3),
    }
    message = (
        key
        if key == "activation" or (key, value) in relation_cases
        else rf"REDv2Time: invalid {key}="
    )
    with pytest.raises(ValueError, match=message):
        REDv2Time(**(kwargs | {key: value}))
