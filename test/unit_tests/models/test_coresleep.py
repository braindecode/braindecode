"""Numerical controls for CoReSleep's spectral and cross-modal paths."""

import numpy as np
import pytest
import torch

from braindecode.models import CoReSleep


def _model(**kwargs):
    return CoReSleep(
        **(
            dict(
                n_chans=2,
                n_times=6000,
                n_outputs=5,
                d_model=8,
                n_heads=2,
                n_inner_layers=1,
                n_outer_layers=1,
                d_ff=16,
            )
            | kwargs
        )
    ).eval()


@pytest.mark.parametrize(
    "key,value",
    [
        ("n_chans", 3),
        ("n_outputs", 0),
        ("activation", torch.nn.ReLU()),
        ("init_std", float("inf")),
        ("n_times", 2999),
        ("sfreq", 99),
        ("n_fft", 198),
        ("n_fft", 201),
        ("d_model", 0),
        ("n_heads", 0),
        ("n_heads", 3),
        ("n_inner_layers", 0),
        ("n_outer_layers", 0),
        ("d_ff", 0),
        ("drop_prob", -0.1),
        ("drop_prob", 1.1),
        ("init_std", 0),
    ],
)
def test_coresleep_invalid(key, value):
    with pytest.raises(ValueError, match=key):
        _model(**{key: value})


@pytest.mark.parametrize("absent,channel", [("eog", 1), ("eeg", 0)])
def test_coresleep_absence(absent, channel):
    """A missing channel contributes neither values nor gradients."""
    torch.manual_seed(42)
    model = _model()
    x = torch.randn(1, 2, 6000, requires_grad=True)
    alone = model(x, missing=absent)
    bad = x.detach().clone()
    bad[:, channel] = float("nan")
    torch.testing.assert_close(alone, model(bad, missing=absent))
    bad[:, channel] = 0
    assert not torch.allclose(model(bad), alone)
    alone.sum().backward()
    assert x.grad[:, channel].count_nonzero() == 0
    assert x.grad[:, 1 - channel].abs().max() > 0


def test_coresleep_rejects_scalar_tokens():
    """Single-stream decoding needs more than one feature per token."""
    with pytest.raises(ValueError, match="d_model"):
        _model(d_model=1, n_heads=1)


@pytest.mark.parametrize("missing, channel", [("eeg", 0), ("eog", 1)])
def test_coresleep_missing_after_reordering(missing, channel):
    """A NaN placeholder cannot contaminate the retained channel on adaptation."""
    chs = [
        {"ch_name": "C3", "loc": np.array([-0.06, 0.0, 0.08])},
        {"ch_name": "C4", "loc": np.array([0.06, 0.0, 0.08])},
    ]
    model = _model(chs_info=chs)
    x = torch.randn(1, 2, 6000)
    x[:, channel] = float("nan")
    expected = model(x, missing=missing)
    model.adapt_input(chs_info=chs[::-1])
    torch.testing.assert_close(model(x.flip(1), missing), expected)


def test_coresleep_eeg_only():
    """A standalone EEG stream agrees with the paired model without EOG."""
    torch.manual_seed(41)
    pair = _model(n_fft=200)
    single = _model(n_fft=200, n_chans=1)
    state = pair.state_dict()
    single.load_state_dict({k: state[k] for k in single.state_dict()})
    x = torch.randn(2, 2, 6000)
    torch.testing.assert_close(single(x[:, :1]), pair(x, missing="eog"))
    with pytest.raises(ValueError, match="missing"):
        single(x[:, :1], missing="eeg")
    with pytest.raises(ValueError, match="missing"):
        pair(x, missing="emg")


def test_coresleep_fused_context():
    """Both signals in the next epoch influence the preceding prediction."""
    torch.manual_seed(13)
    model = _model().double()
    x = torch.randn(2, 2, 6000, dtype=torch.float64, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 5, 2)
    y[0, :, 0].square().sum().backward()
    assert x.grad[1].count_nonzero() == 0
    assert (x.grad[0, :, 3000:].abs().amax(dim=-1) > 0).all()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


@pytest.mark.parametrize("length", [5999, 6001])
def test_incomplete_epoch(length):
    """The model must not crop or pad a partial epoch before spectral estimation."""
    with pytest.raises(ValueError, match="n_times"):
        _model()(torch.zeros(1, 2, length))
