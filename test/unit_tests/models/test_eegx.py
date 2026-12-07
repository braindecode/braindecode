"""Offline comparisons against Emotiv's checkpoint-era EEG-X (be72d069)."""

import zlib

import pytest
import torch

from braindecode.models import EEGX


@pytest.mark.parametrize(
    "n_chans, logits, token_values, gradient",
    [
        (
            14,
            [1.1831423, -0.6057336],
            [-0.2025696, -0.4783082, -0.6633805, -0.6800154],
            -0.00398147,
        ),
        (
            19,
            [1.0516733, -0.7085403],
            [-0.6913912, -1.1375580, 0.4537764, 0.0379284],
            -0.00287215,
        ),
        (
            22,
            [0.9253799, -0.6132842],
            [0.1420919, -0.0380365, 0.2938395, 0.2035453],
            -0.00348892,
        ),
    ],
)
def test_eegx_reference(n_chans, logits, token_values, gradient):
    # Assign the same synthetic weights by name to both implementations.
    # The expected numbers above came from the authors' forward and backward.
    model = EEGX(
        n_chans=n_chans,
        n_outputs=2,
        patch_size=16,
        patch_stride=7,
        embed_dim=8,
        n_heads=2,
        n_layers=1,
        hidden_dim=12,
        drop_prob=0,
    ).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            rng = torch.Generator().manual_seed(zlib.crc32(name.encode()))
            parameter.copy_(0.3 * torch.randn(parameter.shape, generator=rng))
            if "norm" in name and name.endswith("weight"):
                parameter.add_(1)
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(1, n_chans, 35, generator=rng, requires_grad=True)
    out = model(x)
    torch.testing.assert_close(out[0], torch.tensor(logits), atol=2e-6, rtol=0)
    features = model(x, return_features=True)
    tokens = features["features"]
    torch.testing.assert_close(
        tokens[0, [0, 2, 3 * n_chans // 2, -1], 3],
        torch.tensor(token_values),
        atol=4e-6,
        rtol=0,
    )
    torch.testing.assert_close(features["embedding"], tokens.mean(1))
    out[0, 1].backward()
    torch.testing.assert_close(
        x.grad[0, 1, 0], torch.tensor(gradient), atol=1e-7, rtol=0
    )
    assert (
        x.grad[..., 30:].count_nonzero() == 0
    )  # last complete patch ends at sample 29


@pytest.mark.parametrize("size, stride", [(15, 6), (128, 32)])
def test_eegx_compiled_gradients_on_flat_channels(size, stride):
    model = EEGX(n_outputs=2, n_layers=1, patch_size=size, patch_stride=stride).eval()
    x = torch.randn(2, 14, 2 * size)
    x[:, ::2] = 0.1
    x.requires_grad_()
    expected = model(x)
    (expected_grad,) = torch.autograd.grad(expected.sum(), x)
    actual = torch.compile(model, backend="eager", fullgraph=True)(x)
    (actual_grad,) = torch.autograd.grad(actual.sum(), x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_eegx_checkpoint_follows_input_names():
    source = EEGX(n_chans=14, n_outputs=2)
    names = ["T7", "P7", "P8", "T8"]
    canonical = EEGX(
        chs_info=[{"ch_name": n} for n in names], montage="tuh", n_outputs=2
    ).eval()
    canonical.load_state_dict(source.state_dict(), strict=True)
    with torch.device("meta"):
        reordered = EEGX(
            chs_info=[{"ch_name": n} for n in ("T4", "T6", "T5", "T3")],
            montage="tuh",
            n_outputs=2,
        ).eval()
    reordered.to_empty(device="cpu").load_state_dict(source.state_dict(), strict=True)
    x = torch.randn(2, len(names), 128)
    torch.testing.assert_close(reordered(x.flip(1)), canonical(x))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"patch_size": 0}, "patch_size"),
        ({"patch_stride": 0}, "patch_stride"),
        ({"n_heads": 0}, "n_heads"),
        ({"n_layers": 0}, "n_layers"),
        ({"embed_dim": 0}, "embed_dim"),
        ({"hidden_dim": 0}, "hidden_dim"),
        ({"embed_dim": 6, "n_heads": 2}, "embed_dim"),
        ({"n_heads": 3}, "n_heads"),
        ({"drop_prob": 1.1}, "drop_prob"),
        ({"residual_scale": float("nan")}, "residual_scale"),
        ({"n_times": 127}, "at least 128"),
        ({"montage": "unknown"}, "montage"),
        ({"n_chans": 2}, "chs_info"),
        ({"chs_info": [{"ch_name": "O1"}] * 14}, "distinct"),
    ],
)
def test_eegx_rejects_invalid_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        EEGX(**({"n_chans": 14, "n_outputs": 2} | kwargs))
