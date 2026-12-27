"""Single-session HTNet on aligned time-domain signals."""

import numpy as np
import pytest
import torch
from scipy.signal import hilbert

from braindecode.models import HTNet


@pytest.mark.parametrize("n_times", [32, 33])
def test_htnet_envelope_before_spatial_filter(n_times):
    """Two opposing electrodes retain their individual analytic amplitudes."""
    model = (
        HTNet(
            n_chans=2,
            n_outputs=1,
            n_times=n_times,
            f1=1,
            d=1,
            f2=1,
            kernel_length=2,
            separable_kernel_length=2,
        )
        .double()
        .eval()
    )
    with torch.no_grad():
        model.temporal_conv.weight.fill_(1)
        model.spatial_depthwise.weight.fill_(1)
        model.separable[0].weight.fill_(1)
        model.separable[1].weight.fill_(1)
        model.final_layer.weight.fill_(1)
    trace = np.cos(2 * np.pi * 5 * np.arange(n_times) / n_times)
    x = np.stack((trace, -trace))
    # SAME padding places the unmatched sample on the right of an even kernel.
    filtered = x + np.pad(x[:, 1:], ((0, 0), (0, 1)))
    spatial = np.abs(hilbert(filtered)).sum(axis=0)
    pooled = spatial[:32].reshape(8, 4).mean(axis=1)
    # Positive activations pass through ELU. Three batch norms scale the signal.
    expected = (pooled + np.append(pooled[1:], 0)).mean() / 1.001**1.5
    assert model(torch.from_numpy(x[None])).item() == pytest.approx(expected)


def test_htnet_post_step_constraints():
    """Clip long rows independently and leave short rows unchanged."""
    model = HTNet(n_chans=2, n_outputs=2, n_times=32, f1=1, d=2, f2=2)
    rows = torch.tensor([[3.0, 4.0], [0.0, 0.125]])
    with torch.no_grad():
        model.spatial_depthwise.weight.copy_(rows[:, None, :, None])
        model.final_layer.weight.copy_(rows)
    model.apply_max_norm_constraints()
    torch.testing.assert_close(
        model.spatial_depthwise.weight.flatten(1),
        torch.tensor([[0.6, 0.8], [0.0, 0.125]]),
    )
    torch.testing.assert_close(
        model.final_layer.weight, torch.tensor([[0.15, 0.2], [0.0, 0.125]])
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 31),
        ("f1", 0),
        ("d", 0),
        ("f2", 0),
        ("kernel_length", 0),
        ("separable_kernel_length", 0),
        ("pool_sizes", (4,)),
        ("pool_sizes", (0, 1)),
        ("drop_prob", 1),
        ("batch_norm_eps", 0),
        ("batch_norm_momentum", -1),
        ("depthwise_max_norm", 0),
        ("norm_rate", 0),
        ("activation", None),
    ],
)
def test_htnet_invalid_config(name, value):
    kwargs = dict(n_chans=2, n_outputs=2, n_times=32)
    kwargs[name] = value
    with pytest.raises(ValueError, match=name):
        HTNet(**kwargs)


def test_htnet_headless_constraints():
    """Spatial limits still apply when extracting features without a head."""
    model = HTNet(n_chans=1, n_times=32, depthwise_max_norm=0.5)
    with torch.no_grad():
        model.spatial_depthwise.weight.fill_(2)
    model.apply_max_norm_constraints()
    weight = model.spatial_depthwise.weight
    torch.testing.assert_close(weight, torch.full_like(weight, 0.5))


def test_htnet_minimum_window_before_snapping():
    """A near miss still needs a complete pooling window."""
    model = HTNet(n_chans=2, n_times=6, n_outputs=2, pool_sizes=(2, 3))
    with pytest.raises(ValueError, match="at least 6"):
        model(torch.ones(1, 2, 5))
