"""Documented parameters across Braindecode subpackages must match ``__init__``."""

import inspect

import pytest

from braindecode import (
    augmentation,
    datasets,
    modules,
    preprocessing,
    samplers,
    training,
)

from .models.test_models import _documented_parameters

_ALL_SUBPACKAGES = (
    augmentation,
    datasets,
    modules,
    preprocessing,
    samplers,
    training,
)
_TWO_WAY_SUBPACKAGES = (augmentation, samplers)


def _public_classes(*subpackages):
    classes = []
    for module in subpackages:
        found = [
            obj
            for name in getattr(module, "__all__", ())
            if inspect.isclass(obj := getattr(module, name))
            and obj.__module__.startswith("braindecode")
        ]
        classes.extend(sorted(found, key=lambda c: c.__qualname__))
    return classes


@pytest.mark.parametrize(
    "cls",
    _public_classes(*_ALL_SUBPACKAGES),
    ids=lambda cls: f"{cls.__module__}.{cls.__qualname__}",
)
def test_documented_parameters_exist_in_signature(cls):
    parameters = inspect.signature(cls.__init__).parameters
    if any(p.kind == p.VAR_KEYWORD for p in parameters.values()):
        pytest.skip(f"{cls.__name__} forwards **kwargs, any name is accepted")

    unknown = sorted(set(_documented_parameters(cls)) - set(parameters))
    assert not unknown, (
        f"{cls.__name__} documents parameters its constructor does not accept: "
        f"{unknown}"
    )


@pytest.mark.parametrize(
    "cls",
    _public_classes(*_TWO_WAY_SUBPACKAGES),
    ids=lambda cls: f"{cls.__module__}.{cls.__qualname__}",
)
def test_signature_parameters_are_documented(cls):
    if "__init__" not in cls.__dict__:
        return
    parameters = inspect.signature(cls.__init__).parameters
    if any(p.kind == p.VAR_KEYWORD for p in parameters.values()):
        pytest.skip(f"{cls.__name__} forwards **kwargs")

    expected = {name for name in parameters if name != "self"}
    missing = sorted(expected - set(_documented_parameters(cls)))
    assert not missing, (
        f"{cls.__name__} has undocumented __init__ parameters: {missing}"
    )
