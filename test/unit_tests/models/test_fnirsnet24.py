"""Fusion, chromophore order and geometry of FNIRSNet24."""

import math

import pytest
import torch

from braindecode import models


def test_fnirsnet24_reference_logits():
    """Detect swapped views, reversed chromophores or shifted even-kernel padding."""
    # fNIRSAtlas 1f347de3, four rows split as two HbO followed by two HbR.
    model = (
        models.FNIRSNet24(
            n_chans=4,
            n_times=39,
            n_outputs=2,
            temporal_filters=3,
            spatial_filters=4,
            fusion_filters=2,
        )
        .double()
        .eval()
    )
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(((torch.arange(p.numel()) * 5 + 2) % 17 - 8).view_as(p) * 0.01)
    x = torch.linspace(-1, 1, 156, dtype=torch.float64).sin().reshape(1, 4, 39)
    torch.testing.assert_close(
        model(x),
        x.new_tensor([[0.59977733179821, -0.07549200453042]]),
        atol=1e-10,
        rtol=0,
    )


def test_fnirsnet24_micromolar_input():
    """Micromolar windows keep both chromophores above the log-power floor."""
    torch.manual_seed(2026)
    model = models.FNIRSNet24(n_chans=4, n_times=39, n_outputs=2).eval()
    # Two sites, all HbO rows followed by all HbR rows.
    molar = 1e-6 * torch.randn(2, 4, 39)
    x = (molar * 1e6).requires_grad_()
    logits = model(x)
    assert not torch.allclose(logits[0], logits[1])
    logits.square().sum().backward()
    gradients = x.grad.reshape(2, 2, -1).norm(dim=-1)
    assert torch.isfinite(gradients).all() and (gradients > 0).all()


def test_fnirsnet24_silent_window():
    """The shortest legal window has one finite log-power value per filter."""
    model = models.FNIRSNet24(n_chans=4, n_times=29, n_outputs=2, log_eps=1e-4).eval()
    out = model(torch.zeros(1, 4, 29), return_features=True)["features"]
    torch.testing.assert_close(out, torch.full((1, 10), math.log(1e-4)))


@pytest.mark.parametrize(
    "name", ["temporal_filters", "spatial_filters", "fusion_filters"]
)
def test_fnirsnet24_scalar_normalization(name):
    """A scalar LayerNorm erases the signal from a view or the whole model."""
    with pytest.raises(ValueError, match=name):
        models.FNIRSNet24(n_chans=4, n_times=5, n_outputs=2, pool_kernel=1, **{name: 1})


@pytest.mark.parametrize(
    "name,bad",
    [
        ("n_chans", 3),
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 28),
        ("activation", None),
        ("temporal_filters", 0),
        ("spatial_filters", 0),
        ("fusion_filters", 0),
        ("temporal_kernel", 0),
        ("fusion_kernel", 0),
        ("pool_kernel", 0),
        ("pool_stride", 0),
        ("drop_prob", -0.1),
        ("drop_prob", 1.0),
        ("drop_prob", 1.1),
        ("log_eps", 0),
        ("norm_eps", 0),
        ("spatial_eps", 0),
        ("fusion_eps", 0),
        ("max_norm", 0),
        ("spatial_max_norm", 0),
        ("head_max_norm", 0),
    ],
)
def test_fnirsnet24_invalid(name, bad):
    params = dict(n_chans=4, n_times=29, n_outputs=2)
    params[name] = bad
    with pytest.raises(ValueError, match=name):
        models.FNIRSNet24(**params)
