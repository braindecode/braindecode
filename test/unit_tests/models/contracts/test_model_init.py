"""Every registered model initializes reproducibly and the same way through its
constructor and :meth:`~braindecode.models.base.EEGModuleMixin.reset_parameters`."""

from functools import partial

import mne
import pytest
import torch

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import models_dict, models_mandatory_parameters
from test.unit_tests.models._fixtures import _get_signal_params

_TRAINED = 7.25  # stands for a trained value; no model starts with it
_MONTAGE = mne.create_info(
    mne.channels.make_standard_montage("biosemi32").ch_names, 200, "eeg"
).set_montage("biosemi32")


def _build(name, required, signal_params, seed):
    torch.manual_seed(seed)
    return models_dict[name](**_get_signal_params(signal_params, required))


def _state(model, params_only=False):
    tensors = model.named_parameters() if params_only else model.state_dict().items()
    return {
        k: v.detach().clone()
        for k, v in tensors
        if not isinstance(v, torch.nn.parameter.UninitializedParameter)
    }


@torch.no_grad()
def _fill_trainable(model):
    """Set every trainable parameter to a constant, and return their names."""
    keys = [
        k
        for k, p in model.named_parameters()
        if p.requires_grad and not isinstance(p, torch.nn.UninitializedParameter)
    ]
    for key in keys:
        model.get_parameter(key).fill_(_TRAINED)
    return keys


def _assert_reset_like_constructor(name, build):
    """Fill every trainable parameter with a constant, reset the model, and compare
    it with a new one: no value is kept, and what does not depend on the seed
    (constants, fixed filters) is as constructed."""
    constructed = _state(build(seed=0), True)
    model = build(seed=1)
    fixed = {
        k for k, v in _state(model, True).items() if torch.equal(v, constructed[k])
    }
    trainable = _fill_trainable(model)
    model.reset_parameters()
    after = _state(model, True)
    kept = [k for k in trainable if (after[k] == _TRAINED).any()]
    assert not kept, f"{name}: reset_parameters() keeps trained values in {kept}"
    changed = [k for k in fixed if not torch.equal(after[k], constructed[k])]
    assert not changed, f"{name}: reset_parameters() changes the constants {changed}"
    _assert_same_distribution(name, constructed, after)
    return model


def _assert_same_distribution(name, expected, actual):
    for key, a in expected.items():
        b = actual[key]
        if not a.is_floating_point() or a.numel() == 0:
            continue
        assert torch.isfinite(b).all(), f"{name}.{key}: non-finite after reset"
        if a.numel() > 1 and torch.all(a == a.flatten()[0]):  # zeros, ones, fill values
            assert torch.equal(a, b), f"{name}.{key}: constant {a.flatten()[0]} changed"
        elif a.numel() >= 32:
            ratio = float(b.double().std() / a.double().std())
            # with fewer values the ratio varies more by chance
            low, high = (0.85, 1.18) if a.numel() >= 512 else (0.25, 4)
            assert low < ratio < high, (
                f"{name}.{key}: std {float(a.std()):.4g} at construction, "
                f"{float(b.std()):.4g} after reset_parameters()"
            )


@pytest.mark.parametrize(
    "name,required,signal_params", models_mandatory_parameters, ids=lambda x: x if isinstance(x, str) else ""
)
def test_seeded_initialization_is_reproducible_and_finite(name, required, signal_params):
    first = _state(_build(name, required, signal_params, seed=0))
    second = _state(_build(name, required, signal_params, seed=0))
    assert first.keys() == second.keys()
    for key, value in first.items():
        assert torch.equal(value, second[key]), f"{name}.{key} depends on more than the torch seed"
        if value.is_floating_point():
            assert torch.isfinite(value).all(), f"{name}.{key} is not finite"


@pytest.mark.parametrize(
    "name,required,signal_params", models_mandatory_parameters, ids=lambda x: x if isinstance(x, str) else ""
)
def test_reset_parameters_initializes_like_the_constructor(name, required, signal_params):
    """``reset_parameters`` discards every trained value and draws new weights with
    the constructor's scheme, and a model-specific ``_init_parameters`` really
    changes weights."""
    model = _assert_reset_like_constructor(
        name, partial(_build, name, required, signal_params)
    )

    if type(model)._init_parameters is not EEGModuleMixin._init_parameters:
        # from PyTorch's layer defaults (and trained values in the parameters no
        # layer resets), the model's own initialization must change some weight
        # (it is not a no-op)
        _fill_trainable(model)
        model.apply(_reset_layer)
        before = _state(model)
        model._init_parameters()
        after = _state(model)
        assert any(not torch.equal(before[k], after[k]) for k in before), (
            f"{name}._init_parameters() changes no weight"
        )


@pytest.mark.parametrize(
    "name, kwargs",
    [
        ("AttentionBaseNet", {"attention_mode": "encnet"}),
        ("AttentionBaseNet", {"attention_mode": "gct"}),
        ("AttentionBaseNet", {"attention_mode": "cat"}),
        ("AttentionBaseNet", {"attention_mode": "catlite"}),
        (
            "BrainModule",
            {"subject_dim": 16, "subject_layers": True, "embedding_scale": 10.0},
        ),
        (
            "BrainModule",
            {"subject_dim": 16, "subject_layers": True, "subject_layers_id": True},
        ),
        ("BrainModule", {"use_merger": True}),
        ("DGCNN", {"chs_info": _MONTAGE["chs"]}),
        ("Labram", {"neural_tokenizer": False, "qkv_bias": True}),
        (
            "PBT",
            {
                "bias_transformer": True,
                "channel_strategy": "source",
                "channel_strategy_kwargs": {"trainable": True, "n_parcels": 8},
            },
        ),
    ],
)
def test_reset_parameters_discards_trained_weights(name, kwargs):
    """The same with options that add parameters to the default configuration."""
    signal = _get_signal_params(None, ["chs_info", "n_outputs", "n_times", "sfreq"])

    def build(seed):
        torch.manual_seed(seed)
        return models_dict[name](**{**signal, **kwargs})

    _assert_reset_like_constructor(name, build)


def test_reset_parameters_discards_codebrain_kernel_norm():
    """The first forward stores the norm of the kernels; a reset drops it."""
    signal = _get_signal_params(None, ["chs_info", "n_outputs", "n_times", "sfreq"])
    x = torch.randn(1, len(signal["chs_info"]), signal["n_times"])
    outputs = []
    for forward_first in (True, False):
        torch.manual_seed(0)
        model = models_dict["CodeBrain"](**signal).eval()
        with torch.no_grad():
            if forward_first:
                model(x)
            torch.manual_seed(1)
            model.reset_parameters()
            outputs.append(model(x))
    assert torch.equal(*outputs)


def _reset_layer(module):
    if isinstance(module, EEGModuleMixin):
        return
    for name in ("reset_parameters", "_reset_parameters"):
        if callable(getattr(module, name, None)):
            getattr(module, name)()
            break
