"""Aligned EEG and peripheral feature sequences."""

import pytest
import torch

from braindecode.models import BimodalLSTM


@pytest.mark.parametrize("n_times", [4, 5])
def test_bimodallstm_feature_order(n_times):
    """A peripheral time shift changes only the peripheral state."""
    torch.manual_seed(43)
    model = BimodalLSTM(
        n_chans=5,
        n_outputs=2,
        n_times=n_times,
        eeg_feature_dim=3,
        eeg_hidden_size=3,
        bio_hidden_size=2,
    ).eval()
    x = torch.randn(2, 5, n_times)
    shifted = x.clone()
    shifted[:, 3:] = x[:, 3:].roll(1, -1)
    features = model(x, return_features=True)["features"]
    other = model(shifted, return_features=True)["features"]
    torch.testing.assert_close(features[:, :3], other[:, :3], atol=0, rtol=0)
    assert not torch.allclose(features[:, 3:], other[:, 3:])
    torch.testing.assert_close(model.final_layer(features), model(x))


@pytest.mark.parametrize("expected,actual", [(1, 0), (5, 4), (5, 6)])
def test_bimodallstm_rejects_missing_or_extra_frames(expected, actual):
    model = BimodalLSTM(n_outputs=2, n_chans=5, eeg_feature_dim=3, n_times=expected)
    with pytest.raises(ValueError, match=f"n_times={expected} and got {actual}"):
        model(torch.zeros(1, 5, actual))


@pytest.mark.parametrize(
    "name,value,match",
    [
        ("n_outputs", 0, "invalid n_outputs=0"),
        ("n_times", 0, "invalid n_times=0"),
        ("n_chans", 3, r"eeg_feature_dim \(3\) must be < n_chans \(3\)"),
        ("eeg_feature_dim", 0, "invalid eeg_feature_dim=0"),
        ("eeg_feature_dim", 5, r"eeg_feature_dim \(5\) must be < n_chans \(5\)"),
        ("eeg_hidden_size", 0, "invalid eeg_hidden_size=0"),
        ("bio_hidden_size", 0, "invalid bio_hidden_size=0"),
        ("n_layers", 0, "invalid n_layers=0"),
        ("eeg_drop_prob", 1, "invalid eeg_drop_prob=1.*less than 1"),
        ("bio_drop_prob", -1, "invalid bio_drop_prob=-1"),
        ("activation", None, "activation.*None"),
    ],
)
def test_bimodallstm_invalid_config(name, value, match):
    kwargs = dict(n_chans=5, n_outputs=2, n_times=4, eeg_feature_dim=3)
    kwargs[name] = value
    with pytest.raises(ValueError, match=match):
        BimodalLSTM(**kwargs)
