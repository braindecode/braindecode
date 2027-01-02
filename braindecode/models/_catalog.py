# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD-3

"""Pure-stdlib docstring catalog metadata parser for Braindecode models."""

from __future__ import annotations

import ast
import functools
import re
from pathlib import Path
from typing import Any

from . import _discover_models as discover_models
from . import _extract_model_docs, _iter_model_sources

__all__ = [
    "BADGE_RE",
    "BADGE_TO_CATEGORY",
    "discover_catalog_metadata",
    "discover_models",
    "parse_catalog_fields",
    "parse_categorization",
    "parse_example_kwargs",
]

_EEG_PARAM_NAMES: frozenset[str] = frozenset(
    {"n_chans", "n_outputs", "n_times", "sfreq", "chs_info", "input_window_seconds"}
)
_CHS_FIXTURES: frozenset[str] = frozenset(
    {"eeg", "meg", "seeg", "ecog", "fnirs", "labram"}
)

BADGE_TO_CATEGORY: dict[str, str] = {
    ":bdg-success:`Convolution`": "Convolution",
    ":bdg-secondary:`Recurrent`": "Recurrent",
    ":bdg-info:`Attention/Transformer`": "Attention/Transformer",
    ":bdg-primary:`Filterbank`": "Filterbank",
    ":bdg-warning:`Interpretability`": "Interpretability",
    ":bdg-danger:`Foundation Model`": "Foundation Model",
    ":bdg-dark-line:`Channel`": "Channel",
    ":bdg-light:`Graph Neural Network`": "Graph Neural Network",
}
BADGE_RE = re.compile(r":bdg-[\w-]+:`[^`]+`")
_CATALOG_FIELD_RE = re.compile(
    r"^ *:(Application|Task|Modality|Sampling rate|Inputs|Example): *(.+)$",
    re.MULTILINE,
)


def parse_catalog_fields(doc: str) -> dict[str, str]:
    """Parse ``:Application:`` / ``:Modality:`` / ``:Task:`` / ``:Inputs:`` / ``:Example:`` fields."""
    fields: dict[str, str] = {}
    for key, value in _CATALOG_FIELD_RE.findall(doc):
        if key in fields:
            raise ValueError(f"Duplicate catalogue field {key!r}")
        fields[key] = value.strip()
    return fields


def parse_example_kwargs(name: str, example: str) -> dict[str, Any]:
    """Read a keyword-only example constructor call without executing code."""
    if not example:
        return {}
    call = ast.parse(example.strip("`"), mode="eval").body
    if not (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == name
        and not call.args
    ):
        raise ValueError(f"Expected {name}(...) with keyword arguments")
    kwargs: dict[str, Any] = {}
    for key in call.keywords:
        if key.arg is None or key.arg in kwargs:
            raise ValueError(f"Invalid keyword in {name} example")
        if key.arg == "chs_info" and isinstance(key.value, ast.Name):
            kind = key.value.id.removesuffix("_chs_info")
            if not key.value.id.endswith("_chs_info") or kind not in _CHS_FIXTURES:
                raise ValueError(f"Unknown channel fixture {key.value.id}")
            if "n_chans" not in kwargs:
                raise ValueError(f"{name} needs n_chans before chs_info")
            kwargs[key.arg] = ("_chs", kind, kwargs["n_chans"])
        else:
            kwargs[key.arg] = ast.literal_eval(key.value)
    return kwargs


def parse_categorization(name: str, doc: str) -> str:
    """Return comma-separated categories parsed from ``:bdg-...:`` docstring badges."""
    found = list(
        dict.fromkeys(
            cat for b in BADGE_RE.findall(doc) if (cat := BADGE_TO_CATEGORY.get(b))
        )
    )
    if not found:
        raise ValueError(f"{name} has no categorization badges in its docstring.")
    return ",".join(found)


def _scan_catalog_metadata(directory: Path | None = None) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for stem, source in _iter_model_sources(directory):
        if ":Application:" not in source and ":bdg-" not in source:
            continue
        for name, doc in _extract_model_docs(source, f"{stem}.py"):
            if name in metadata:
                raise ValueError(f"Duplicate model {name} in {stem}.py")
            fields = parse_catalog_fields(doc)
            if "Inputs" in fields:
                req = [v.strip() for v in fields["Inputs"].split(",") if v.strip()]
            elif "Example" in fields:
                req = [
                    k
                    for k in parse_example_kwargs(name, fields["Example"])
                    if k in _EEG_PARAM_NAMES
                ]
            else:
                req = []
            cats = list(
                dict.fromkeys(
                    cat
                    for b in BADGE_RE.findall(doc)
                    if (cat := BADGE_TO_CATEGORY.get(b))
                )
            )
            metadata[name] = {
                "Model": name,
                "module": stem,
                "Application": fields.get("Application", ""),
                "Type": fields.get("Task", ""),
                "Modality": fields.get("Modality", ""),
                "Sampling Frequency (Hz)": fields.get("Sampling rate", "").removesuffix(
                    " Hz"
                ),
                "Hyperparameters": ", ".join(req),
                "required_params": req,
                "Categorization": ",".join(cats),
                "categories": cats,
                "Example": fields.get("Example", ""),
            }
    return metadata


_cached_catalog_metadata = functools.lru_cache(maxsize=1)(
    lambda: _scan_catalog_metadata(None)
)


def discover_catalog_metadata(
    directory: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Return lightweight docstring-parsed catalog metadata keyed by model name."""
    return (
        _cached_catalog_metadata()
        if directory is None
        else _scan_catalog_metadata(directory)
    )
