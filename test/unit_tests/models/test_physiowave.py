"""Reference scores, active classification paths and wavelet geometry."""

import pytest
import torch

from braindecode import models


def test_physiowave_reference_logits():
    """Detect wrong subband order, patch ordering or omission of scale fusion."""
    # Original BERTWaveletTransformer 6f7bec79 with nonzero residual scales.
    model = (
        models.PhysioWave(
            n_chans=4,
            n_outputs=2,
            n_levels=2,
            patch_size=16,
            embed_dim=16,
            depth=1,
            n_heads=2,
        )
        .double()
        .eval()
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name != "filters.weight":
                p.copy_(((torch.arange(p.numel()) * 5 + 2) % 17 - 8).view_as(p) * 0.04)
    x = torch.linspace(-2, 3, 132, dtype=torch.float64).sin().reshape(1, 4, 33)
    torch.testing.assert_close(
        model(x),
        x.new_tensor([[-0.39535286613726, 0.14796816725265]]),
        rtol=0,
        atol=2e-7,
    )


def test_physiowave_active_classifier():
    """Unused masking heads or attention over absent levels leave missing gradients."""
    model = models.PhysioWave(
        n_chans=4,
        n_outputs=2,
        n_levels=2,
        patch_size=16,
        embed_dim=16,
        depth=1,
        n_heads=2,
    )
    model(torch.randn(2, 4, 32)).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_physiowave_single_gate_head():
    """A singleton softmax passes values through even if QK would overflow."""
    model = models.PhysioWave(
        n_chans=1,
        n_outputs=2,
        n_levels=1,
        patch_size=8,
        gate_heads=1,
        scale_heads=1,
        embed_dim=8,
        depth=1,
        n_heads=1,
    ).eval()
    x = torch.ones(1, 1, 8)
    expected = model(x)
    with torch.no_grad():
        model.gate[0].weight.fill_(1e25)
        model.gate[1].weight.fill_(1e25)
    actual = model(x)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert not any(p.requires_grad for p in model.gate[:2].parameters())
    assert model.gate[2].weight.grad is not None


@pytest.mark.parametrize(
    "name,bad",
    [
        ("n_chans", 0),
        ("n_chans", 5),
        ("n_outputs", 0),
        ("n_times", 63),
        ("activation", None),
        ("n_levels", 0),
        ("patch_size", 0),
        ("wave_kernel_size", 0),
        ("selector_width", 0),
        ("gate_heads", 0),
        ("scale_heads", 0),
        ("scale_heads", 3),
        ("scale_kernel", 0),
        ("scale_kernel", 2),
        ("scale_expansion", 0),
        ("embed_dim", 0),
        ("embed_dim", 12),
        ("embed_dim", 24),
        ("depth", 0),
        ("n_heads", 0),
        ("mlp_ratio", 0),
        ("drop_prob", -0.1),
        ("drop_prob", 1.0),
        ("drop_prob", 1.1),
        ("norm_eps", 0),
        ("init_std", 0),
        ("scale_init", float("nan")),
        ("sigma_init", float("nan")),
    ],
)
def test_physiowave_invalid(name, bad):
    params = dict(n_chans=4, n_times=64, n_outputs=2)
    params[name] = bad
    with pytest.raises(ValueError, match=name):
        models.PhysioWave(**params)
