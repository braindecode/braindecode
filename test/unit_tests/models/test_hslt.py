"""DEAP geometry and score checks for HSLT."""

import pytest
import torch

from braindecode import models

# LibEER dddff977, data_utils/constants/deap.py, acquisition order.
_NAMES = "Fp1 AF3 F3 F7 FC5 FC1 C3 T7 CP5 CP1 P3 P7 PO3 O1 Oz Pz Fp2 AF4 Fz F4 F8 FC6 FC2 Cz C4 T8 CP6 CP2 P4 P8 PO4 O2".split()


def _build(names=_NAMES, **options):
    params = dict(
        chs_info=[dict(ch_name=name) for name in names],
        n_outputs=2,
        n_times=5,
        electrode_depth=1,
        region_depth=1,
    )
    return models.HSLT(**(params | options))


@pytest.mark.parametrize("n_features", [4, 6])
def test_hslt_rejects_missing_or_extra_features(n_features):
    model = _build()
    with pytest.raises(ValueError, match="n_times=5"):
        model(torch.ones(1, 32, n_features))


def test_hslt_channel_order():
    """Weights are portable across montages when names follow the data."""
    model, reversed_model = _build().eval(), _build(_NAMES[::-1]).eval()
    reversed_model.load_state_dict(model.state_dict())
    x = torch.randn(2, 32, 5)
    torch.testing.assert_close(model(x), reversed_model(x.flip(1)), atol=0, rtol=0)


def test_hslt_reference_logits():
    """LibEER transfer followed by its classifier before sigmoid, CPU float64."""
    model = _build().double().eval()
    # Restart the pattern at each slice of the reference’s packed QKV.
    with torch.no_grad():
        for weight in model.parameters():
            v = torch.arange(weight.numel()).reshape(weight.shape)
            weight.copy_(((v * 5 + 1) % 13 - 6) / 25)
    x = torch.linspace(-1, 1, 160, dtype=torch.float64).view(1, 32, 5)
    torch.testing.assert_close(
        model(x),
        x.new_tensor([[5.043873938274868, -4.017965047280332]]),
        atol=1e-9,
        rtol=0,
    )


@pytest.mark.parametrize(
    "names", [_NAMES[:-1], _NAMES[:-1] + ["PZ"], _NAMES[:-1] + ["X"]]
)
def test_hslt_invalid_montage(names):
    with pytest.raises(ValueError, match="DEAP"):
        _build(names)


@pytest.mark.parametrize(
    "name,value",
    [
        ("chs_info", None),
        ("n_outputs", 0),
        ("n_times", 0),
        ("electrode_dim", 0),
        ("region_dim", 0),
        ("region_dim", 1),
        ("electrode_depth", 0),
        ("region_depth", 0),
        ("region_tokens", 0),
        ("attention_dim", 0),
        ("n_heads", 0),
        ("n_heads", 3),
        ("mlp_expansion", 0),
        ("norm_eps", 0),
        ("drop_prob", -0.1),
        ("region_drop_prob", 1.1),
        ("activation", None),
    ],
)
def test_hslt_invalid_parameters(name, value):
    with pytest.raises(ValueError, match=name):
        _build(**{name: value})
