# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#
# License: BSD (3-clause)
import pytest
import torch

from braindecode.models import NDT


def _spikes(batch=2, n_chans=6, n_times=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.poisson(torch.full((batch, n_chans, n_times), 0.8), generator=g)


def test_ndt_output_is_log_rates_per_bin():
    model = NDT(n_chans=6, n_outputs=4, n_times=12, embed_dim=0).eval()
    assert model(_spikes()).shape == (2, 4, 12)


@pytest.mark.parametrize("embed_dim", [0, 2])
def test_ndt_attention_window_limits_context(embed_dim):
    # one layer: bin t sees bins t - 2 .. t + 1 only
    model = NDT(
        n_chans=6,
        n_outputs=6,
        n_times=12,
        embed_dim=embed_dim,
        n_layers=1,
        context_forward=1,
        context_backward=2,
    ).eval()
    x = _spikes()
    y = model(x)
    x2 = x.clone()
    x2[:, 0, 8] += 3  # one channel: a shift of every channel is normalized away
    y2 = model(x2)
    changed = (y2 - y).abs().amax(dim=(0, 1)) > 1e-6
    assert changed.tolist() == [t in (7, 8, 9, 10) for t in range(12)]


def test_ndt_embedding_clips_large_counts():
    model = NDT(
        n_chans=6, n_outputs=6, n_times=12, embed_dim=2, max_spike_count=3
    ).eval()
    x = _spikes()
    x[0, 0, 0] = 3
    y = model(x)
    x[0, 0, 0] = 50
    torch.testing.assert_close(model(x), y)


def test_ndt_fixup_scales_feed_forward_and_attention_output():
    torch.manual_seed(0)
    plain = NDT(n_chans=6, n_outputs=6, n_times=12, n_layers=4, fixup_init=False)
    torch.manual_seed(0)
    fixup = NDT(n_chans=6, n_outputs=6, n_times=12, n_layers=4, fixup_init=True)
    gain = 0.67 * 4 ** (-1 / 4)
    for a, b in zip(plain.encoder.layers, fixup.encoder.layers):
        torch.testing.assert_close(b.linear2.weight, gain * a.linear2.weight)
        torch.testing.assert_close(
            b.self_attn.out_proj.weight, gain * a.self_attn.out_proj.weight
        )
        torch.testing.assert_close(
            b.self_attn.in_proj_weight, a.self_attn.in_proj_weight
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_heads=4),  # d_model 6
        dict(n_heads=0),
        dict(embed_dim=-1),
        dict(n_layers=0),
        dict(context_forward=-1),
        dict(embed_dim=2, max_spike_count=0),
    ],
)
def test_ndt_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        NDT(n_chans=6, n_outputs=6, n_times=12, **kwargs)


def test_ndt_sinusoidal_positions_need_even_width():
    with pytest.raises(ValueError, match="even d_model"):
        NDT(n_chans=5, n_outputs=5, n_times=12, n_heads=1, learnable_position=False)
