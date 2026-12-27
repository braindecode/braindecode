"""Raw Myo gesture templates and padded sequences."""

import pytest
import torch

from braindecode.models import MyoCrossUser


def test_myocrossuser_valid_windows():
    """A padded prefix ends at the same GRU state as an isolated gesture."""
    torch.manual_seed(42)
    model = MyoCrossUser(n_chans=8, n_times=32, n_outputs=6).eval()
    short = MyoCrossUser(n_chans=8, n_times=20, n_outputs=6).eval()
    short.load_state_dict(model.state_dict())
    x = torch.randn(2, 8, 32)
    logits = model(x, lengths=torch.tensor([3, 5]))
    torch.testing.assert_close(logits[:1], short(x[:1, :, :20]))
    torch.testing.assert_close(logits[1:], model(x[1:]))
    # The fifth complete window covers samples 20 through 29.
    x[:, :, 30:] += 100
    torch.testing.assert_close(logits[1:], model(x[1:]))


def test_myocrossuser_padded_training():
    """No padded window can change the minibatch normalization statistics."""
    model = MyoCrossUser(n_outputs=2, n_chans=2, n_times=20, drop_prob=0)
    x = torch.randn(2, 2, 20)
    lengths = torch.tensor([1, 3])
    expected = model(x, lengths)
    x[0, :, 10:] += 100
    torch.testing.assert_close(model(x, lengths), expected)


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 9),
        ("window_size", 7),
        ("window_increment", 0),
        ("pool_size", 0),
        ("temporal_hidden_size", 0),
        ("temporal_layers", 0),
        ("conv_out_channels", ()),
        ("conv_kernel_sizes", (3,)),
        ("conv_out_channels", (16, 0, 64)),
        ("conv_kernel_sizes", (3, 0, 3)),
        ("mlp_layers", ()),
        ("mlp_layers", (128, 0, 32)),
        ("drop_prob", 1),
        ("batch_norm_eps", 0),
        ("batch_norm_momentum", -1),
        ("activation", None),
    ],
)
def test_myocrossuser_invalid_config(name, value):
    kwargs = dict(n_outputs=6, n_chans=8, n_times=30)
    kwargs[name] = value
    with pytest.raises(ValueError, match=name):
        MyoCrossUser(**kwargs)


@pytest.mark.parametrize(
    "lengths",
    [
        torch.tensor([1]),
        torch.tensor([1.0, 2.0]),
        torch.tensor([[1], [2]]),
        torch.tensor([0, 2]),
        torch.tensor([1, 3]),
        torch.empty(2, dtype=torch.long, device="meta"),
    ],
)
def test_myocrossuser_invalid_lengths(lengths):
    """Reject invalid counts before updating the batch statistics."""
    model = MyoCrossUser(n_chans=2, n_times=15, n_outputs=2)
    before = {name: buf.clone() for name, buf in model.named_buffers()}
    with pytest.raises(ValueError, match="lengths"):
        model(torch.randn(2, 2, 15), lengths)
    torch.testing.assert_close(dict(model.named_buffers()), before)


def test_myocrossuser_libemg_logits():
    """Compare with LibEMG c9b0bdc5 forward_once on five get_windows frames."""
    model = (
        MyoCrossUser(
            n_chans=2,
            n_outputs=2,
            n_times=32,
            conv_out_channels=(2, 3, 4),
            temporal_hidden_size=4,
            mlp_layers=(4, 3, 2),
        )
        .double()
        .eval()
    )
    # Fixed coefficients and fresh batch statistics in both implementations.
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(
                torch.linspace(0.05, 0.35, p.numel(), dtype=torch.float64).reshape_as(p)
            )
    x = torch.arange(64, dtype=torch.float64).reshape(1, 2, 32).sin()
    expected = x.new_tensor([[0.23825743792814902, 0.8399655484907499]])
    torch.testing.assert_close(model(x), expected, atol=1e-10, rtol=1e-10)
