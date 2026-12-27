"""ConvCA reference, fold isolation and numerical checks."""

import pytest
import torch

from braindecode import models


def _model(**kwargs):
    return models.ConvCA(**{"n_outputs": 2, "n_chans": 2, "n_times": 6, **kwargs})


def test_convca_reference_logits():
    """MetaBCI 83a9fe4 in float64, with even-channel asymmetric padding."""
    model = _model().double().eval()
    with torch.no_grad():
        for w in model.parameters():
            v = torch.arange(w.numel(), dtype=torch.double).reshape(w.shape)
            w.copy_(((v * 5 + 1) % 13 - 6) / 25)
    x = torch.arange(24, dtype=torch.double).reshape(2, 2, 6) - 10
    model.fit_templates(x, [1, 0])
    expected = x.new_tensor(
        [
            [-0.24232768722856043, -0.013761017946592157],
            [-0.24642007813835337, 0.03215009478008096],
        ]
    )
    torch.testing.assert_close(model(x), expected, rtol=0, atol=1e-12)


def test_convca_fold():
    """A checkpoint carries detached training means, even after inference."""
    model = _model().eval()
    x = torch.arange(36.0).view(3, 2, 6).requires_grad_()
    with pytest.raises(RuntimeError, match="fit_templates"):
        model(x)
    model.fit_templates(x, [1, 1, 0])
    assert not model.templates.requires_grad
    restored = _model().eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    restored(-x)
    torch.testing.assert_close(
        restored.templates, torch.stack([x[2], (x[0] + x[1]) / 2])
    )
    torch.testing.assert_close(restored(x[:1]), model(x)[:1])


@pytest.mark.parametrize("reset", ["reset_parameters", "reset_head"])
def test_convca_refit(reset):
    model = _model().double().eval()
    x = torch.randn(3, 2, 6, dtype=torch.double)
    model.fit_templates(x[:2], [0, 1])
    if reset == "reset_head":
        model.reset_head(3)
    else:
        model.reset_parameters()
    with pytest.raises(RuntimeError, match="fit_templates"):
        model(x)
    model.fit_templates(x[: model.n_outputs], torch.arange(model.n_outputs))
    assert model(x).shape == (3, 3 if reset == "reset_head" else 2)


def test_convca_sines():
    """The order of the supplied frequencies determines the score order."""
    model = _model(
        reference_frequencies=(2.0, 1.0), sfreq=8.0, identity_init=True
    ).eval()
    t = torch.arange(6) * torch.pi / 4
    torch.testing.assert_close(
        model.templates,
        torch.stack([(2 * t).sin(), t.sin()])[:, None].expand(-1, 2, -1),
    )
    x = torch.randn(2, 2, 6)
    torch.testing.assert_close(model(x), model(x, return_features=True)["features"])
    with pytest.raises(ValueError, match="reference_frequencies"):
        model.fit_templates(x, [0, 1])


def test_convca_zero_projection():
    """A zero projected trial has zero cosine and finite derivatives."""
    model = _model(identity_init=True).eval()
    model.fit_templates(torch.randn(2, 2, 6), [0, 1])
    x = torch.zeros(1, 2, 6, requires_grad=True)
    logits = model(x)
    torch.testing.assert_close(logits, torch.zeros(1, 2))
    logits.sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("y", [[0, 0], [1, 2], [-1, 0], [0.0, 1.0], [0], [[0], [1]]])
def test_convca_labels(y):
    with pytest.raises(ValueError, match="labels"):
        _model().fit_templates(torch.randn(2, 2, 6), y)


@pytest.mark.parametrize("issue", ["shape", "flat", "nonfinite", "cancelled"])
def test_convca_bad_trials(issue):
    x = torch.randn(4, 2, 6)
    if issue == "shape":
        x = x[:, :, :5]
    elif issue == "flat":
        x[0, 0] = 0
    elif issue == "nonfinite":
        x[0, 0, 0] = torch.inf
    else:
        x[0] = -x[1]
    with pytest.raises(
        ValueError, match="templates" if issue == "cancelled" else "trials"
    ):
        _model().fit_templates(x, [0, 0, 1, 1])


@pytest.mark.parametrize(
    "key,value",
    [
        ("n_chans", 0),
        ("n_times", 1),
        ("n_outputs", 0),
        ("n_filters_signal", 0),
        ("n_filters_template", 0),
        ("kernel_size", 0),
        ("kernel_size", 2),
        ("drop_prob", -0.1),
        ("template_drop_prob", 1.1),
        ("norm_eps", 0),
        ("norm_eps", torch.inf),
        ("identity_init", 1),
        ("activation", torch.nn.ReLU()),
        ("reference_frequencies", ()),
        ("reference_frequencies", (1.0, 1.0)),
        ("reference_frequencies", (0.0, 2.0)),
        ("reference_frequencies", (4.0,)),
    ],
)
def test_convca_invalid(key, value):
    with pytest.raises(ValueError, match=key):
        _model(sfreq=8.0, **{key: value})


def test_convca_mode_mismatch():
    model = _model(reference_frequencies=(1.0, 2.0), sfreq=8.0)
    with pytest.raises(RuntimeError, match="reference_frequencies"):
        model.load_state_dict(_model().state_dict(), strict=True)


def test_convca_failed_refit():
    model = _model()
    x = torch.randn(2, 2, 6)
    model.fit_templates(x, [0, 1])
    with pytest.raises(ValueError, match="trials"):
        # Direct calls and scripted modules bypass the mixin input checks.
        model.forward(x[:, :1])
    with pytest.raises(ValueError, match="labels"):
        model.fit_templates(x, [0, 0])
    with pytest.raises(RuntimeError, match="fit_templates"):
        model(x)


@pytest.mark.parametrize(
    "change", [{"reference_frequencies": (2.0, 1.0)}, {"sfreq": 16.0}]
)
def test_convca_sine_checkpoint(change):
    """The order and sampling rate determine the meaning of the learned scores."""
    config = dict(reference_frequencies=(1.0, 2.0), sfreq=8.0)
    source = _model(**config)
    target = _model(**(config | change))
    expected = target.templates.clone()
    with pytest.raises(RuntimeError, match="reference_frequencies"):
        target.load_state_dict(source.state_dict(), strict=True)
    torch.testing.assert_close(target.templates, expected)


def test_convca_mode_mismatch_keeps_sines():
    """A rejected empirical checkpoint cannot overwrite a synthetic bank."""
    source = _model().fit_templates(torch.randn(2, 2, 6), [0, 1])
    target = _model(reference_frequencies=(1.0, 2.0), sfreq=8.0)
    expected = target.templates.clone()
    with pytest.raises(RuntimeError, match="reference_frequencies"):
        target.load_state_dict(source.state_dict(), strict=True)
    torch.testing.assert_close(target.templates, expected)


def test_convca_unfitted_checkpoint():
    """Reloading a fresh model must erase means from an earlier fold."""
    x = torch.randn(2, 2, 6)
    model = _model().fit_templates(x, [0, 1])
    model.load_state_dict(_model().state_dict(), strict=True)
    assert torch.count_nonzero(model.templates) == 0
    with pytest.raises(RuntimeError, match="fit_templates"):
        model(x)


@pytest.mark.parametrize("frequencies", [None, (1.0, 2.0)])
def test_convca_legacy_checkpoint_rejected(frequencies):
    """The two flags in the draft format cannot establish the reference order."""
    model = _model(reference_frequencies=frequencies, sfreq=8.0).eval()
    x = torch.randn(2, 2, 6)
    if frequencies is None:
        model.fit_templates(x, [0, 1])
    before = model(x)
    old = _model().state_dict()
    old["templates"] = torch.zeros_like(model.templates)
    old["_extra_state"] = torch.tensor([frequencies is not None, frequencies is None])
    with pytest.raises(RuntimeError, match="checkpoint"):
        model.load_state_dict(old, strict=False)
    torch.testing.assert_close(model(x), before)


@pytest.mark.parametrize("frequencies", [None, (1.0, 2.0)])
def test_convca_checkpoint_round_trip(tmp_path, frequencies):
    """Rebuild both banks via a meta-device load and a local safetensors save."""
    args = dict(reference_frequencies=frequencies, sfreq=8.0)
    model = _model(**args).eval()
    x = torch.randn(2, 2, 6)
    if frequencies is None:
        model.fit_templates(x, [0, 1])
    with torch.device("meta"):
        rebuilt = _model(**args).eval()
    rebuilt.to_empty(device="cpu")
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(rebuilt(x), model(x))
    model.save_pretrained(tmp_path)
    assert (tmp_path / "model.safetensors").is_file()
    restored = models.ConvCA.from_pretrained(tmp_path, strict=True).eval()
    torch.testing.assert_close(restored(x), model(x))


def test_convca_template_count():
    source = _model().fit_templates(torch.randn(2, 2, 6), [0, 1])
    target = _model(n_outputs=3)
    with pytest.raises(RuntimeError, match="template count"):
        target.load_state_dict(source.state_dict(), strict=True)
