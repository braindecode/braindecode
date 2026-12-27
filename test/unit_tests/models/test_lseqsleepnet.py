"""Full-sequence predictions and length constraints for L-SeqSleepNet."""

import pytest
import torch

from braindecode.models import LSeqSleepNet


@pytest.mark.parametrize(
    "name,value",
    [
        ("sfreq", 128),
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 0),
        ("n_times", 60000.0),
        ("n_times", 60001),
        ("n_times", 603000),
        ("block_size", 0),
        ("block_size", 3),
        ("block_size", True),
        ("n_fft", 198),
        ("n_fft", 201),
        ("n_filters", 0),
        ("n_filters", 128),
        ("epoch_hidden_size", 0),
        ("attention_size", 0),
        ("intra_hidden_size", 0),
        ("inter_hidden_size", 0),
        ("classifier_size", 0),
        ("drop_prob", 1),
        ("drop_prob", -0.1),
        ("activation", torch.nn.ReLU()),
        ("attention_init_std", 0),
        ("norm_eps", 0),
        ("norm_eps", float("inf")),
    ],
)
def test_invalid_configuration(name, value):
    params = dict(n_outputs=5, n_chans=1, n_times=60000)
    with pytest.raises(ValueError, match=name):
        LSeqSleepNet(**{**params, name: value})


@torch.no_grad()
def test_lseqsleepnet_reference():
    """SciPy PSD and PhysioEx 3ae757ac with two blocks of three epochs."""
    model = (
        LSeqSleepNet(
            n_outputs=2,
            n_chans=2,
            n_times=18000,
            n_filters=3,
            epoch_hidden_size=4,
            attention_size=3,
            block_size=3,
            intra_hidden_size=3,
            inter_hidden_size=5,
            classifier_size=7,
        )
        .double()
        .eval()
    )
    for name, p in model.named_parameters():
        scale = 0.001 if name.startswith("epoch_encoder.weight_ih") else 0.6
        indices = torch.arange(p.numel(), dtype=torch.double)
        values = scale * torch.sin(indices * 0.683 + 0.4)
        if name == "attention.0.weight":
            values = values.reshape(8, 3).T
        p.copy_(values.reshape_as(p))
    x = torch.sin(torch.arange(36000, dtype=torch.double).square() / 100).reshape(
        1, 2, -1
    )
    x[:, 0, 3000:6000] *= 3
    x[:, 1, 12000:] *= 10
    expected = x.new_tensor(
        [
            [
                [
                    1.3080642347999,
                    1.3039779089559,
                    1.2918457167570,
                    1.3209291778610,
                    1.3218900529686,
                    1.3194553647119,
                ],
                [
                    1.5289817113713,
                    1.5279819881149,
                    1.5136661915474,
                    1.5344359681095,
                    1.5423979633624,
                    1.5397526876985,
                ],
            ]
        ]
    )
    torch.testing.assert_close(model(x), expected, atol=1e-9, rtol=0)


def test_lseqsleepnet_longer_than_one_cycle():
    """The last prediction uses the extra block and its immediate predecessor."""
    torch.manual_seed(31)
    model = (
        LSeqSleepNet(
            n_chans=1,
            n_times=660000,
            n_outputs=5,
            n_filters=4,
            epoch_hidden_size=4,
            attention_size=3,
            intra_hidden_size=4,
            inter_hidden_size=4,
            classifier_size=16,
        )
        .double()
        .eval()
    )
    x = torch.randn(1, 1, 660000, dtype=torch.double, requires_grad=True)
    logits = model(x)
    assert logits.shape == (1, 5, 220)
    (gradient,) = torch.autograd.grad(logits[0, 0, -1], x)
    assert gradient[..., 597000:600000].abs().max() > 0
    assert gradient[..., 657000:].abs().max() > 0
    with pytest.raises(ValueError, match="n_times"):
        model(x[..., :-1])
