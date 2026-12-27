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
        ("drop_prob", 1.0),
        ("drop_prob", 1.1),
    ],
)
def test_eegmamba_invalid(name, bad):
    kwargs = dict(n_chans=3, n_times=400, n_outputs=2)
    kwargs[name] = bad
    with pytest.raises(ValueError, match=name):
        models.EEGMamba(**kwargs)


def test_eegmamba_empty_recordings_have_finite_gradients():
    """At full depth a silent or fully masked example can poison the batch."""
    torch.manual_seed(2026)
    model = models.EEGMamba(
        n_chans=2,
        n_times=16,
        n_outputs=2,
        patch_size=8,
        temporal_filters=2,
        temporal_stride=2,
        norm_groups=1,
        head_dim=2,
        d_state=4,
        hidden_widths=(8, 4),
    )
    x = torch.randn(3, 2, 16)
    x[0].zero_()
    x.requires_grad_()
    mask = torch.zeros(3, 2, 2, dtype=torch.bool)
    mask[1] = True
    model(x, mask=mask).sum().backward()
    assert x.grad[:2].count_nonzero() == 0
    assert x.grad[2].abs().max() > 0
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad.isfinite().all()


@pytest.mark.parametrize("depth", [1, 2])
def test_eegmamba_patch_coordinates_and_readout(depth):
    """With pointwise embeddings only the first electrode's first patch is live."""
    model = models.EEGMamba(
        n_chans=2, n_times=400, n_outputs=2, n_layer=depth, pos_kernel=(1, 1)
    ).eval()
    # Keep only the spectral path and the residual.
    with torch.no_grad():
        for p in model.patch_embedding.proj_in.parameters():
            p.zero_()
        for p in model.layers.parameters():
            p.zero_()
    x = torch.zeros(1, 2, 400)
    x[0, 0, 0] = 1
    features = model(x, return_features=True)["features"]
    active = features.ne(0).any(dim=-1)
    assert torch.equal(active, torch.tensor([[[True, False], [False, False]]]))
    # The reference classifier reads the scan order, reversed at odd depths.
    inputs = []
    with model.readout.register_forward_pre_hook(
        lambda _, args: inputs.append(args[0])
    ):
        model(x)
    active = inputs[0].reshape(4, -1).ne(0).any(dim=-1)
    assert active.nonzero().flatten().tolist() == ([3] if depth == 1 else [0])


def test_eegmamba_singleton_group_rejected():
    """A single channel with one patch still needs two values per group."""
    with pytest.raises(ValueError, match="norm_groups"):
        models.EEGMamba(
            n_chans=1, n_times=20, n_outputs=2, patch_size=20, norm_groups=25
        )


@pytest.mark.parametrize(
    "mask", [torch.ones(1, 2, dtype=torch.bool), torch.ones(1, 2, 2)]
)
def test_eegmamba_invalid_mask(mask):
    """A per-channel mask must not silently replace every patch."""
    model = models.EEGMamba(n_chans=2, n_times=400, n_outputs=2, n_layer=1)
    with pytest.raises(ValueError, match="mask"):
        model(torch.randn(1, 2, 400), mask=mask)
