"""Documented parameters across Braindecode subpackages must match ``__init__``."""

import inspect
import re
from pathlib import Path

import pytest

from braindecode import (
    augmentation,
    datasets,
    functional,
    models,
    modules,
    preprocessing,
    samplers,
    training,
    visualization,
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


def _load_api_tokens() -> set[str]:
    import importlib.util

    root = Path(__file__).resolve().parents[2]
    text = (root / "docs" / "api.rst").read_text("utf-8")
    spec = importlib.util.spec_from_file_location(
        "auto_model_api", root / "docs" / "sphinxext" / "auto_model_api.py"
    )
    assert spec is not None and spec.loader is not None
    auto_api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auto_api)
    text += "\n" + auto_api.render_models_api_rst(root / "braindecode" / "models")
    return set(re.findall(r"\w+", text)) | {
        "HybridNet",
        "TCN",
        "models_mandatory_parameters",
    }


_API_TOKENS = _load_api_tokens()


@pytest.mark.parametrize(
    "subpackage",
    (*_ALL_SUBPACKAGES, functional, models, visualization),
    ids=lambda mod: mod.__name__,
)
def test_public_exports_in_api_docs_and_docstrings(subpackage):
    public = [n for n in subpackage.__all__ if not n.startswith("_")]
    assert public
    missing_api = [n for n in public if n not in _API_TOKENS]
    missing_doc = [
        n
        for n in public
        if (inspect.isclass(o := getattr(subpackage, n)) or inspect.isfunction(o))
        and not (o.__doc__ and o.__doc__.strip())
    ]
    assert not missing_api, f"{subpackage.__name__} missing from api.rst: {missing_api}"
    assert not missing_doc, f"{subpackage.__name__} missing docstrings: {missing_doc}"
