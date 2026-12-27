"""Spectral, recurrent and electrode graph contracts for DCRNN."""

import numpy as np
import pytest
import torch

from braindecode import models


def _model(**kwargs):
    options = dict(
        n_chans=3,
        n_times=25,
        n_outputs=2,
        frame_size=8,
        hidden_size=5,
        adjacency=[[0, 1, 0], [1, 0, 1], [0, 1, 0]],
    )
    return models.DCRNN(**{**options, **kwargs}).eval()


def test_dcrnn_fft_and_readout():
    model = _model(n_times=16, feature_mean=[1, 2, 3], feature_std=[4, 5, 6])
    x = torch.arange(48, dtype=torch.float32).reshape(1, 3, 16)
    x[:, 0] = 0
    seen = []
    logits = []
    with (
        model.cells[0].register_forward_pre_hook(lambda _, args: seen.append(args[0])),
        model.final_layer.register_forward_hook(
            lambda m, args, out: logits.append(out)
        ),
    ):
        output = model(x)
    amplitude = np.abs(np.fft.fft(x.numpy().reshape(1, 3, 2, 8), axis=-1))[..., :4]
    feats = np.log(np.where(amplitude == 0, 1e-8, amplitude))
    expected = (feats - np.array([1, 2, 3])[:, None, None]) / np.array([4, 5, 6])[
        :, None, None
    ]
    np.testing.assert_allclose(torch.stack(seen, dim=2).numpy(), expected, atol=1e-5)
    torch.testing.assert_close(output, logits[0].amax(1))


def test_dcrnn_graph_and_time_dependence():
    torch.manual_seed(42)
    model = _model()
    x = torch.randn(2, 3, 25, requires_grad=True)
    y = model(x)
    y.sum().backward()
    assert x.grad[..., :8].abs().max() > 0
    assert x.grad[..., 24:].count_nonzero() == 0
    padded = x.detach().clone()
    padded[..., 24:] = 100.0
    torch.testing.assert_close(y, model(padded))
    with pytest.raises(ValueError, match="n_times"):
        model(torch.randn(2, 3, 48))
    assert not torch.allclose(y, model(x[:, [1, 0, 2]]))
    torch.testing.assert_close(y, model(x[:, [2, 1, 0]]))


def test_dcrnn_coordinate_graph():
    chs = [dict(ch_name=str(i), loc=np.array([i + 1.0, 0.0, 0.0])) for i in range(3)]
    model = _model(chs_info=chs, adjacency=None)
    assert model.laplacian[0, 1] < model.laplacian[0, 2]
    torch.testing.assert_close(
        torch.linalg.eigvalsh(model.laplacian)[[0, -1]], torch.tensor([-1.0, 1.0])
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_chans", 1),
        ("n_outputs", 0),
        ("frame_size", 1),
        ("hidden_size", 0),
        ("n_layers", 0),
        ("max_diffusion_step", 0),
        ("drop_prob", -0.1),
        ("drop_prob", 1.1),
        ("activation", None),
        ("log_eps", 0),
        ("log_eps", 1e-80),
        ("feature_std", [1e-50, 1, 1]),
        ("feature_mean", [1e50, 0, 0]),
        ("n_layers", True),
        ("init_gain", float("nan")),
        ("adjacency", None),
        ("adjacency", [[0, 1], [1, 0]]),
        ("adjacency", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        ("adjacency", [[0, 1, 1], [0, 0, 1], [1, 1, 0]]),
        ("adjacency", [[0, -1, 2], [-1, 0, 2], [2, 2, 0]]),
        ("feature_mean", [0]),
        ("feature_std", [1, 0, 1]),
        ("feature_mean", [0, 0, float("nan")]),
        ("n_times", 7),
    ],
)
def test_dcrnn_invalid(name, value):
    with pytest.raises(ValueError, match=name):
        _model(**{name: value})


def test_dcrnn_rejects_coincident_sensors():
    chs = [dict(ch_name=str(i), loc=np.array([1.0, 0.0, 0.0])) for i in range(3)]
    with pytest.raises(ValueError, match="distinct"):
        _model(chs_info=chs, adjacency=None)


def test_dcrnn_padded_classification():
    model = _model()
    shorter = _model(n_times=16)
    shorter.load_state_dict(model.state_dict())
    x = torch.randn(2, 3, 25)
    y = model(x, seq_lengths=torch.tensor([2, 3]))
    torch.testing.assert_close(y[:1], shorter(x[:1, :, :16]))
    torch.testing.assert_close(y[1:], model(x[1:]))
    with pytest.raises(ValueError, match="seq_lengths"):
        model(x, seq_lengths=torch.tensor([3]))
    with pytest.raises(ValueError, match="seq_lengths"):
        model(x, seq_lengths=torch.tensor([2.0, 3.0]))


def test_dcrnn_padding_gradients():
    model = _model()
    x = torch.randn(2, 3, 25)
    lengths = torch.tensor([1, 3])
    x[0, :, 8:] = 0
    ref = model(x, seq_lengths=lengths)
    grads = torch.autograd.grad(ref.sum(), tuple(model.parameters()))
    x[0, :, 8:] = torch.nan
    out = model(x, seq_lengths=lengths)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(
        torch.autograd.grad(out.sum(), tuple(model.parameters())), grads
    )


@pytest.mark.parametrize("count", [0, 4])
def test_dcrnn_invalid_lengths(count):
    with pytest.raises(ValueError, match="seq_lengths"):
        _model()(torch.randn(2, 3, 25), seq_lengths=torch.tensor([count, 3]))


def test_dcrnn_default_dtype():
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = _model()
    finally:
        torch.set_default_dtype(previous)
    x = torch.zeros(1, 3, 25, dtype=torch.float64)
    assert model(x).dtype == torch.float64
    assert _model().double()(x).dtype == torch.float64
