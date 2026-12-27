"""Single-epoch and recurrent sleep staging with TinySleepNet."""

import numpy as np
import pytest
import torch

from braindecode import EEGClassifier, models


def test_tinysleepnet_registered():
    assert "TinySleepNet" in models.__all__


def test_tinysleepnet_native_epoch():
    """The reference encoder yields 16 temporal positions per filter at 100 Hz."""
    model = models.TinySleepNet(n_chans=1, n_outputs=5, n_times=3000).eval()
    x = torch.ones(1, 1, 3000)
    assert model.feature_extractor(x).shape == (1, 2048)
    assert model(x).shape == (1, 5)


def test_tinysleepnet_context_and_reset():
    """Only earlier epochs of the same night influence an epoch in eval mode."""
    model = models.TinySleepNet(
        n_chans=2, n_outputs=3, n_times=193, n_filters=4, n_rnn_units=4
    ).eval()
    # Both nights end with silence. Only the first night starts with a signal.
    x = torch.zeros(2, 2, 2, 193)
    x[0, 0] = 1
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.1)
        logits = model(x)
        first = model(x[:, 0])
        silent = model(x[1:])
    assert logits.shape == (2, 3, 2)
    torch.testing.assert_close(logits[:, :, 0], first)
    torch.testing.assert_close(logits[1:], silent)
    assert torch.all(logits[0, :, 1] > logits[1, :, 1])


def test_tinysleepnet_sequence_training():
    """A single night with multiple epochs contributes batch statistics."""
    torch.manual_seed(7)
    model = models.TinySleepNet(
        n_chans=1, n_outputs=3, n_times=193, n_filters=4, n_rnn_units=4, drop_prob=0
    )
    x = torch.randn(1, 2, 1, 193)
    torch.testing.assert_close(model(x), model(x.repeat(2, 1, 1, 1))[:1])


def test_tinysleepnet_sequence_classifier():
    """Classifier probabilities and labels refer to stages at each epoch."""
    model = models.TinySleepNet(
        n_chans=1, n_outputs=3, n_times=193, n_filters=4, n_rnn_units=4
    ).eval()
    clf = EEGClassifier(model, classes=np.arange(3), verbose=0).initialize()
    x = torch.randn(2, 4, 1, 193)
    probs = clf.predict_proba(x)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones((2, 4)), atol=1e-6)
    labels = torch.arange(4).repeat(2, 1) % 3
    loss = clf.get_loss(model(x), labels)
    target = torch.from_numpy(probs).gather(1, labels.unsqueeze(1))
    torch.testing.assert_close(loss, -target.log().mean())


@pytest.mark.parametrize(
    "name, value",
    [
        ("n_times", 0),
        ("n_chans", 0),
        ("n_outputs", 0),
        ("activation", None),
        ("n_filters", 0),
        ("first_stride", 1.2),
        ("pool_sizes", (2.5, 4)),
        ("kernel_sizes", (True, 8, 8, 8)),
        ("n_rnn_units", 1.5),
        ("batch_norm_eps", float("inf")),
        ("kernel_sizes", ()),
        ("kernel_sizes", (50, 0, 8, 8)),
        ("first_stride", 0),
        ("pool_sizes", (8,)),
        ("pool_sizes", (0, 4)),
        ("n_rnn_units", 0),
        ("drop_prob", 1.0),
        ("batch_norm_eps", 0.0),
        ("batch_norm_momentum", 1.1),
    ],
)
def test_tinysleepnet_invalid_parameters(name, value):
    with pytest.raises(ValueError, match=name):
        models.TinySleepNet(
            **{"n_chans": 1, "n_outputs": 5, "n_times": 3000, name: value}
        )


def test_tinysleepnet_adapt_input_maps_channels_per_epoch():
    """A new montage changes channel order within each epoch of a night."""
    chs = [
        {"ch_name": "C3", "loc": np.array([-0.06, 0.0, 0.08])},
        {"ch_name": "C4", "loc": np.array([0.06, 0.0, 0.08])},
    ]
    model = models.TinySleepNet(
        chs_info=chs, n_outputs=3, n_times=193, n_filters=4, n_rnn_units=4
    ).eval()
    x = torch.randn(2, 3, 2, 193)
    expected = model(x)
    model.adapt_input(chs_info=chs[::-1])
    torch.testing.assert_close(model(x.flip(2)), expected)
    torch.testing.assert_close(model(x[:, 0].flip(1)), expected[:, :, 0])


def test_tinysleepnet_asymmetric_padding():
    """An impulse reaches the first three bins when odd padding ends on the right."""
    model = models.TinySleepNet(
        n_chans=1, n_outputs=2, n_times=3000, n_filters=1
    ).eval()
    x = torch.zeros(1, 1, 3000)
    x[0, 0, 74] = 1
    with torch.no_grad():
        for name, parameter in model.feature_extractor.named_parameters():
            parameter.fill_(0 if name.endswith("bias") else 1)
        encoded = model.feature_extractor(x)
    # First pool bins 1 and 2 respond. The next three convolutions extend the
    # last active bin to 5, 8 and 11 before the final four-fold pooling.
    assert encoded[0].nonzero().flatten().tolist() == [0, 1, 2]


def test_tinysleepnet_adapt_input_resamples_each_epoch():
    """Decimation keeps the boundary between consecutive epochs."""
    model = models.TinySleepNet(
        n_chans=2, n_outputs=3, n_times=193, sfreq=128, n_filters=4, n_rnn_units=4
    ).eval()
    x = torch.randn(2, 3, 2, 386)
    with pytest.warns(UserWarning, match="resampled"):
        model.adapt_input(sfreq=256)
    torch.testing.assert_close(model(x)[:, :, 0], model(x[:, 0]))
