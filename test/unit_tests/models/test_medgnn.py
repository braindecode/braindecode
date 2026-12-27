"""MedGNN's complex projection and trial-specific graph."""

import pytest
import torch

from braindecode import models


def _make(**kwargs):
    params = dict(
        n_chans=3,
        n_times=23,
        n_outputs=2,
        resolutions=(2, 5),
        embed_dim=8,
        num_heads=2,
        num_layers=1,
        dim_feedforward=12,
        node_dim=3,
    )
    return models.MedGNN(**(params | kwargs))


@pytest.mark.parametrize(
    "key,value",
    [
        ("n_times", 0),
        ("n_chans", 0),
        ("n_outputs", 0),
        ("embed_dim", 0),
        ("embed_dim", 7),
        ("num_heads", 0),
        ("num_heads", 3),
        ("num_layers", 0),
        ("node_dim", 0),
        ("dim_feedforward", 0),
        ("drop_prob", 1.1),
        ("resolutions", ()),
        ("resolutions", (1, 0)),
        ("activation", torch.nn.GELU()),
    ],
)
def test_medgnn_guards(key, value):
    with pytest.raises(ValueError, match=key):
        _make(**{key: value})


@pytest.mark.parametrize("width", [7, 8])
def test_medgnn_frequency(width):
    model = _make(embed_dim=width, num_heads=1)
    for length, branch in zip((12, 5), model.branches, strict=True):
        projection = branch.spectrum
        with torch.no_grad():
            projection.imag.weight.normal_()
            projection.imag.bias.normal_()
        x = torch.randn(2, 3, length)
        w = torch.complex(projection.real.weight, projection.imag.weight)
        bias = torch.complex(projection.real.bias, projection.imag.bias)
        expected = torch.fft.irfft(torch.fft.rfft(x) @ w.T + bias, n=width)
        torch.testing.assert_close(projection(x), expected)


def test_medgnn_graph():
    graph = _make().graphs[0]
    x = torch.arange(48.0).view(2, 3, 8) / 48
    with torch.no_grad():
        for side in (graph.source, graph.target):
            side.base.zero_()
            side.update.weight.fill_(1 / 8)
            side.update.bias.zero_()
            side.gate[0].weight.zero_()
            side.gate[0].bias.fill_(1)
        graph.target.base.copy_(torch.diag(torch.arange(3.0)))
        graph.mix.weight.fill_(1)
        graph.mix.bias.zero_()
    source = x.mean(-1, keepdim=True).expand(-1, -1, 3) * torch.tanh(torch.tensor(1.0))
    target = source + torch.diag(torch.arange(3.0))
    a = (source @ target.transpose(1, 2)).softmax(-1)
    assert not torch.allclose(a[0], a[1])
    h = x.transpose(1, 2)
    expected = (h + h @ a + h @ a @ a).sum(1, keepdim=True).expand_as(h)
    torch.testing.assert_close(graph(x), expected)


def test_medgnn_padding_and_differences():
    m = _make()
    x = torch.arange(69.0).reshape(1, 3, 23)
    for stride, branch in zip((2, 5), m.branches, strict=True):
        freq, delta, previous = branch(x)
        padded = torch.cat([x, x[:, :, -1:].expand(-1, -1, stride)], -1)
        tokens = branch.downsample(padded)
        torch.testing.assert_close(freq, branch.spectrum(tokens))
        shift = tokens.index_select(
            -1, (torch.arange(tokens.size(-1)) - 1).clamp_min(0)
        )
        torch.testing.assert_close(previous, shift)
        torch.testing.assert_close(
            delta, branch.difference((tokens - shift).transpose(1, 2))
        )
    with pytest.raises(ValueError, match="n_times=23"):
        m(x[..., :-1])


def test_medgnn_scale_average():
    m = _make(n_outputs=1).eval()
    # The graph biases make each resolution contribute a known feature
    # independent of all incoming messages. The head reads a single channel.
    with torch.no_grad():
        for i, graph in enumerate(m.graphs):
            graph.mix.weight.zero_()
            graph.mix.bias.zero_()
            graph.mix.bias[1] = 2 + 4 * i
        m.final_layer.bias.zero_()
        m.final_layer.weight.zero_()
        m.final_layer.weight[0, 3] = 1
    torch.testing.assert_close(m(torch.ones(1, 3, 23)), torch.tensor([[4.0]]))


def test_medgnn_normalized_width():
    """Normalizing one feature would remove all input variation."""
    with pytest.raises(ValueError, match="embed_dim"):
        _make(embed_dim=1, num_heads=1)
