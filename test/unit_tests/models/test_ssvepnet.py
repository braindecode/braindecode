"""Trial boundaries and filter-major sequence layout of SSVEPNet."""

import pytest
import torch

from braindecode.models import SSVEPNet


def test_ssvepnet_trial_independence():
    model = SSVEPNet(n_chans=3, n_times=43, n_outputs=4).double().eval()
    x = torch.randn(3, 3, 43, dtype=torch.float64, requires_grad=True)
    logits = model(x)
    singles = torch.cat([model(trial[None]) for trial in x])
    torch.testing.assert_close(logits, singles)
    torch.testing.assert_close(model(x.flip(0)), logits.flip(0))
    gradient = torch.autograd.grad(logits[0].sum(), x)[0]
    assert torch.count_nonzero(gradient[1:]) == 0


def test_ssvepnet_recurrent_layout():
    model = (
        SSVEPNet(
            n_chans=2,
            n_times=17,
            n_outputs=3,
            filter_multipliers=(3, 2),
            kernel_size=3,
            stride=3,
            dense_divisors=(2, 4),
        )
        .double()
        .eval()
    )
    x = torch.randn(2, 2, 17, dtype=torch.float64)
    features = model.temporal(model.spatial(x[:, None]))
    # Five steps of four contiguous values per trial, as in ESNet run singly.
    sequence = torch.stack([torch.stack(v.flatten().split(4)) for v in features])
    inputs = []
    model.lstm.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    model(x)
    torch.testing.assert_close(inputs[0], sequence)


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("kernel_size", 0),
        ("stride", 0),
        ("filter_multipliers", ()),
        ("filter_multipliers", (0, 3)),
        ("dense_divisors", (1,)),
        ("dense_divisors", (10, 0)),
        ("max_norm", 0),
        ("drop_prob", 1),
        ("activation", torch.nn.ReLU()),
        ("n_times", 43.5),
        ("n_times", 9),
        ("n_times", 10),
    ],
)
def test_ssvepnet_invalid_configuration(name, value):
    kwargs = dict(n_chans=3, n_outputs=4, n_times=43)
    kwargs[name] = value
    pattern = (
        rf"needs at least 14 time samples and got n_times={value}"
        if name == "n_times" and isinstance(value, int)
        else rf"invalid {name}="
    )
    with pytest.raises(ValueError, match=pattern):
        SSVEPNet(**kwargs)
