"""EEGMamba's scan order, feature handling and construction checks."""

import pytest
import torch

from braindecode import models


def test_eegmamba_alternating_scan():
    """The second layer sees both the residual and the update in reverse order."""
    # wjq-learning/EEGMamba e8ffeba6, first two layers, CPU SSD reference.
    model = models.EEGMamba(
        n_outputs=2, n_chans=3, n_times=600, n_layer=2, chunk_size=4
    ).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            values = ((torch.arange(p.numel()) * 11 + 5) % 37 - 18).view_as(p) * 0.001
            if name.endswith(
                (
                    ".fn.0.weight",
                    ".norm.weight",
                    "norm_f.weight",
                    "proj_in.1.weight",
                    ".D",
                )
            ):
                values += 1
            if name.endswith("dt_bias"):
                values -= 2
            p.copy_(values)
    x = torch.linspace(-2, 4, 1800).cos().reshape(1, 3, 600)
    tokens = model(x, return_features=True)["features"]
    torch.testing.assert_close(
        tokens[0, (0, 1, 2), (0, 2, 1), (4, 63, 191)],
        x.new_tensor([0.667791724, 4.164687634, -0.090427518]),
        rtol=0,
        atol=2e-5,
    )


def test_eegmamba_mask():
    """A masked patch contributes no signal even through the positional kernel."""
    model = models.EEGMamba(n_outputs=2, n_chans=3, n_times=400, n_layer=2).eval()
    x = torch.randn(2, 3, 400, requires_grad=True)
    mask = torch.zeros(2, 3, 2, dtype=torch.bool)
    mask[0, 1, 1] = True
    model(x, mask=mask).sum().backward()
    assert x.grad[0, 1, 200:].count_nonzero() == 0
    assert x.grad[0, 1, :200].count_nonzero() > 0


@pytest.mark.parametrize(
    "name,bad",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("n_times", 0),
        ("patch_size", 0),
        ("n_layer", 0),
        ("temporal_filters", 0),
        ("temporal_kernel", 0),
        ("temporal_stride", 0),
        ("temporal_kernel", 2),
        ("pos_kernel", (3, 0)),
        ("norm_groups", 0),
        ("norm_groups", 2),
        ("pos_kernel", (4, 7)),
        ("pos_kernel", (3,)),
        ("d_state", 0),
        ("d_conv", 0),
        ("expand", 0),
        ("head_dim", 0),
        ("head_dim", 13),
        ("chunk_size", 0),
        ("dt_min", 0),
        ("dt_max", 0.0001),
        ("dt_init_floor", 0),
        ("a_init_range", (0, 1)),
        ("a_init_range", (2, 1)),
        ("norm_eps", 0),
        ("hidden_widths", (1,)),
        ("hidden_widths", (1, 0)),
        ("activation", None),
        ("drop_prob", -0.1),
        ("drop_prob", 1.1),
    ],
)
def test_eegmamba_invalid(name, bad):
    kwargs = dict(n_chans=3, n_times=400, n_outputs=2)
    kwargs[name] = bad
    with pytest.raises(ValueError, match=name):
        models.EEGMamba(**kwargs)
