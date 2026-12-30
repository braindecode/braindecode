# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#
# License: BSD (3-clause)
import math

import pytest
import torch
from torch import nn

from braindecode.models import STNDT


def _spikes(batch=2, n_chans=6, n_times=12):
    generator = torch.Generator().manual_seed(0)
    return torch.poisson(
        torch.full((batch, n_chans, n_times), 0.8), generator=generator
    )


def _model(**kwargs):
    torch.manual_seed(0)
    return STNDT(**{**dict(n_chans=6, n_outputs=6, n_times=12), **kwargs}).eval()


def _position(p, i, dim):
    """Value ``i`` of the sinusoidal code of position ``p``."""
    angle = p / 10000 ** ((i - i % 2) / dim)
    return math.cos(angle) if i % 2 else math.sin(angle)


def _outputs(model, x, *modules):
    """Outputs of ``modules`` in one forward pass, in the order of ``modules``."""
    seen = {}
    handles = [
        m.register_forward_hook(lambda m, _, out: seen.__setitem__(m, out.detach()))
        for m in modules
    ]
    model(x)
    for handle in handles:
        handle.remove()
    return [seen[m] for m in modules]


def test_stndt_returns_one_log_rate_per_output_and_bin():
    x = _spikes()
    model = _model(n_outputs=4)
    rates = model(x)
    assert rates.shape == (2, 4, 12)
    # each bin of the output is the readout of that bin
    (bins,) = _outputs(model, x, model.norm)
    torch.testing.assert_close(rates[:, :, 3], model.final_layer(bins[:, 3]))


def test_stndt_temporal_attention_is_limited_to_the_window():
    # one layer: bin t attends to bins t - 2 .. t + 1
    model = _model(n_layers=1, context_forward=1, context_backward=2)
    temporal = model.layers[0].temporal
    x = _spikes()
    y = x.clone()
    y[:, 0, 8] += 3
    before, after = (_outputs(model, z, temporal)[0] for z in (x, y))
    changed = (after - before).abs().amax(dim=(0, 2)) > 1e-6
    assert changed.tolist() == [t in (7, 8, 9, 10) for t in range(12)]
    # None: every bin
    model = _model(n_layers=1, context_forward=None, context_backward=None)
    assert not model.context_mask.any()


def test_stndt_spatial_attention_mixes_neurons():
    x = _spikes()
    model = _model()
    layer = model.layers[0]
    bins, weights, normed, feed_forward, out = _outputs(
        model, x, layer.temporal, layer.spatial_attention, layer.spatial_norm,
        layer.feed_forward, layer,
    )  # fmt: skip
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 6))
    # neuron n of the output is the sum over neurons m of weights[n, m] * neuron m
    mixed = torch.stack(
        [
            sum(weights[:, n, m, None] * normed[..., m] for m in range(6))
            for n in range(6)
        ],
        dim=-1,
    )
    torch.testing.assert_close(out, bins + mixed + feed_forward)
    torch.testing.assert_close(
        feed_forward, layer.feed_forward(layer.feed_forward_norm(bins + mixed))
    )


def test_stndt_temporal_layer_is_pre_norm():
    # without attention and feed-forward outputs, only the residuals remain
    temporal = _model().layers[0].temporal
    for module in (temporal.self_attn.out_proj, temporal.linear2):
        nn.init.zeros_(module.weight)
        nn.init.zeros_(module.bias)
    x = torch.randn(2, 12, 6)
    torch.testing.assert_close(temporal(x), x)


def test_stndt_attention_map_is_the_mean_of_scaled_heads():
    attention = _model().layers[0].spatial_attention
    x = torch.randn(1, 6, 12)
    q = attention.queries(attention.norm(x))[0]
    k = attention.keys(attention.norm(x))[0]
    heads = [
        torch.softmax(q[:, half] @ k[:, half].T / 6**0.5, dim=-1)
        for half in (slice(0, 6), slice(6, 12))
    ]
    torch.testing.assert_close(attention(x)[0], sum(heads) / 2)


def test_stndt_later_layers_read_the_neurons_of_the_previous_one():
    x = _spikes()
    model = _model(n_layers=2)
    first, second = model.layers
    inputs = []
    second.register_forward_pre_hook(lambda _, args: inputs.extend(args))
    (out,) = _outputs(model, x, first)
    torch.testing.assert_close(inputs[0], out)
    torch.testing.assert_close(inputs[1], out.transpose(1, 2))


def test_stndt_scaled_tokens_and_positions():
    # an odd number of neurons keeps the frequencies 10000^(-2i / 5)
    model = _model(n_chans=5, n_outputs=5, n_heads=1)
    inputs = []
    model.layers[0].register_forward_pre_hook(lambda _, args: inputs.extend(args))
    x = _spikes(n_chans=5)
    model(x)
    bins = 5**0.5 * model.embedder(x.transpose(1, 2))[0]
    bins += torch.tensor([[_position(t, n, 5) for n in range(5)] for t in range(12)])
    neurons = 12**0.5 * model.spatial_embedder(x)[0]
    neurons += torch.tensor(
        [[_position(n, t, 12) for t in range(12)] for n in range(5)]
    )
    torch.testing.assert_close(inputs[0][0], bins)
    torch.testing.assert_close(inputs[1][0], neurons)


def test_stndt_layers_start_equal_with_the_fixup_scale():
    # 0.67 L^(-1/4): from the same draw, 16 layers start at half the weights of one
    one, sixteen = _model(n_layers=1), _model(n_layers=16)
    for name in ("linear1.weight", "linear2.weight", "self_attn.out_proj.weight"):
        a, b = (m.layers[0].temporal.get_parameter(name) for m in (one, sixteen))
        torch.testing.assert_close(a, 2 * b)
    # nn.Linear(6, 128) draws in +-1 / sqrt(6)
    assert one.layers[0].temporal.linear1.weight.abs().max() <= 0.67 * 6**-0.5
    first, last = (sixteen.layers[i].state_dict() for i in (0, 15))
    assert all(torch.equal(first[k], last[k]) for k in first)


def test_stndt_init_range_scales_the_embedder_and_the_readout():
    narrow, wide = _model(init_range=0.1), _model(init_range=0.5)
    for name in ("embedder.weight", "final_layer.1.weight"):
        a, b = (m.get_parameter(name) for m in (narrow, wide))
        assert a.abs().max() <= 0.1
        torch.testing.assert_close(5 * a, b)
    attention = narrow.layers[0].spatial_attention
    for layer in (attention.queries, attention.keys):
        # Xavier over the (36, 12) matrix of the queries, keys and values
        assert layer.weight.abs().max() <= (6 / 48) ** 0.5
    for layer in (narrow.final_layer[1], attention.queries, attention.keys):
        assert not layer.bias.any()


def test_stndt_hidden_size_activation_and_dropout_reach_every_block():
    model = _model(hidden_size=7, activation=nn.Tanh, drop_prob=0.3, n_layers=2)
    for layer in model.layers:
        assert layer.temporal.linear1.out_features == 7
        assert layer.feed_forward[0].out_features == 7
        assert sum(isinstance(m, nn.Tanh) for m in layer.modules()) == 2
        # attention, then 3 of the temporal layer, 1 of the mixing, 2 of the feed-forward
        assert layer.temporal.self_attn.dropout == 0.3
        rates = [m.p for m in layer.modules() if isinstance(m, nn.Dropout)]
        assert rates == [0.3] * 6


@pytest.mark.parametrize("name", ["drop_prob_embedding", "drop_prob_rates"])
def test_stndt_dropouts_act_in_training(name):
    off = dict(drop_prob=0.0, drop_prob_embedding=0.0, drop_prob_rates=0.0)
    x = _spikes()
    model = _model(**off).train()
    torch.testing.assert_close(model(x), model(x))
    model = _model(**{**off, name: 0.5}).train()
    assert not torch.allclose(model(x), model(x))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(n_heads=4), "n_chans"),  # 6 neurons
        (dict(n_heads=2, n_times=11), "n_times"),
    ],
)
def test_stndt_rejects_invalid_configuration(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _model(**kwargs)
