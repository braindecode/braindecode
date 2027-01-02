# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD-3

"""Pure-stdlib AST discovery of Braindecode models and docstring catalog metadata.

Runs without importing ``torch``, ``mne``, or ``pandas``, and works from both
filesystem checkouts and zip/wheel archives via :mod:`importlib.resources`.
"""

from __future__ import annotations

import ast
import functools
import re
from importlib.resources import files
from pathlib import Path
from typing import Any

_SKIP_MODULES: frozenset[str] = frozenset({"base", "config", "hybrid", "util"})

_EEG_PARAM_NAMES: frozenset[str] = frozenset(
    {
        "n_chans",
        "n_outputs",
        "n_times",
        "sfreq",
        "chs_info",
        "input_window_seconds",
    }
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

_PUBLIC_CLASS_RE = re.compile(r"^class\s+[A-Z][A-Za-z0-9_]*\b", re.MULTILINE)
# Fast top-level class + docstring scanner (handles comments on the header line).
_CLASS_DOC_RE = re.compile(
    r"^class\s+([A-Z][A-Za-z0-9_]*)\b[^:]*:(?:[ \t]*#[^\n]*)?[ \t]*\n"
    r'[ \t]*[rRuU]{0,2}("""|\'\'\')(.*?)\2',
    re.MULTILINE | re.DOTALL,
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
            if not key.value.id.endswith("_chs_info") or kind not in {
                "eeg",
                "meg",
                "seeg",
                "ecog",
                "fnirs",
                "labram",
            }:
                raise ValueError(f"Unknown channel fixture {key.value.id}")
            if "n_chans" not in kwargs:
                raise ValueError(f"{name} needs n_chans before chs_info")
            kwargs[key.arg] = ("_chs", kind, kwargs["n_chans"])
        else:
            kwargs[key.arg] = ast.literal_eval(key.value)
    return kwargs


def parse_categorization(name: str, doc: str) -> str:
    """Return comma-separated categories parsed from ``:bdg-...:`` docstring badges."""
    found: list[str] = []
    for badge in BADGE_RE.findall(doc):
        category = BADGE_TO_CATEGORY.get(badge)
        if category is not None and category not in found:
            found.append(category)
    if not found:
        raise ValueError(f"{name} has no categorization badges in its docstring.")
    return ",".join(found)


def _iter_model_sources(directory: Path | None = None):
    """Yield ``(module_stem, source_text)`` pairs from a directory or package archive."""
    if directory is not None:
        entries = sorted(directory.glob("*.py"), key=lambda p: p.name)
        for path in entries:
            stem = path.stem
            if path.name.startswith("_") or stem in _SKIP_MODULES:
                continue
            yield stem, path.read_text(encoding="utf-8")
        return

    pkg = files(__package__)
    entries = sorted(
        (p for p in pkg.iterdir() if p.name.endswith(".py")),
        key=lambda p: p.name,
    )
    for resource in entries:
        stem = resource.name[:-3]
        if resource.name.startswith("_") or stem in _SKIP_MODULES:
            continue
        yield stem, resource.read_text(encoding="utf-8")


def _extract_class_docs(source: str, filename: str) -> list[tuple[str, str]]:
    """Return ``(class_name, docstring)`` for documented top-level model classes."""
    matches = _CLASS_DOC_RE.findall(source)
    if len(matches) == len(_PUBLIC_CLASS_RE.findall(source)):
        return [
            (name, doc)
            for name, _, doc in matches
            if ":Application:" in doc or ":bdg-" in doc
        ]
    # Fallback to full AST parse whenever any top-level class header has unusual syntax.
    found: list[tuple[str, str]] = []
    for node in ast.parse(source, filename=filename).body:
        if not isinstance(node, ast.ClassDef) or node.name.startswith("_"):
            continue
        doc = ast.get_docstring(node) or ""
        if ":Application:" in doc or ":bdg-" in doc:
            found.append((node.name, doc))
    return found


def discover_models(directory: Path | None = None) -> dict[str, str]:
    """Return ``{ClassName: module_stem}`` for every documented model in ``braindecode.models``."""
    modules: dict[str, str] = {}
    for stem, source in _iter_model_sources(directory):
        if ":Application:" not in source and ":bdg-" not in source:
            continue
        if not stem.isidentifier():
            raise ValueError(f"Invalid model module name: {stem}.py")
        for name, _ in _extract_class_docs(source, f"{stem}.py"):
            if name in modules:
                raise ValueError(f"Duplicate model {name} in {stem}.py")
            modules[name] = stem
    return modules


@functools.lru_cache(maxsize=1)
def _cached_discover_catalog_metadata() -> dict[str, dict[str, Any]]:
    return _scan_catalog_metadata(None)


def _scan_catalog_metadata(directory: Path | None = None) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for stem, source in _iter_model_sources(directory):
        if ":Application:" not in source and ":bdg-" not in source:
            continue
        for name, doc in _extract_class_docs(source, f"{stem}.py"):
            if name in metadata:
                raise ValueError(f"Duplicate model {name} in {stem}.py")
            fields = parse_catalog_fields(doc)
            if "Inputs" in fields:
                req = [v.strip() for v in fields["Inputs"].split(",") if v.strip()]
            elif "Example" in fields:
                spec = parse_example_kwargs(name, fields["Example"])
                req = [k for k in spec if k in _EEG_PARAM_NAMES]
            else:
                req = []
            cats = []
            for badge in BADGE_RE.findall(doc):
                cat = BADGE_TO_CATEGORY.get(badge)
                if cat is not None and cat not in cats:
                    cats.append(cat)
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


def discover_catalog_metadata(
    directory: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Return lightweight docstring-parsed catalog metadata keyed by model name."""
    if directory is None:
        return _cached_discover_catalog_metadata()
    return _scan_catalog_metadata(directory)
