"""Some predefined network architectures for EEG decoding."""

from __future__ import annotations

import ast
import importlib
import re
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Static utility/helper exports; model classes are discovered automatically from
# ``braindecode/models/*.py`` via their docstring metadata.
_STATIC_EXPORTS: dict[str, str] = {
    "EEGModuleMixin": "base",
    "HybridNet": "hybrid",
    "TCN": "tcn",
    "TFMTokenizerOutput": "tfm_tokenizer",
    "export_onnx": "_onnx",
    "_init_models_dict": "util",
    "build_model_config": "util",
    "extract_channel_locations_from_chs_info": "util",
    "models_mandatory_parameters": "util",
    "positions_from_chs_info": "util",
}

_SKIP_DISCOVERY_MODULES: frozenset[str] = frozenset(
    {"base", "config", "hybrid", "util"}
)
_PUBLIC_CLASS_RE = re.compile(r"^class\s+[A-Z][A-Za-z0-9_]*\b", re.MULTILINE)
_CLASS_DOC_RE = re.compile(
    r"^class\s+([A-Z][A-Za-z0-9_]*)\b[^:]*:(?:[ \t]*#[^\n]*)?[ \t]*\n"
    r'[ \t]*[rRuU]{0,2}("""|\'\'\')(.*?)\2',
    re.MULTILINE | re.DOTALL,
)

if TYPE_CHECKING:
    from ._onnx import export_onnx as export_onnx
    from .base import EEGModuleMixin as EEGModuleMixin
    from .hybrid import HybridNet as HybridNet
    from .tcn import TCN as TCN
    from .tfm_tokenizer import TFMTokenizerOutput as TFMTokenizerOutput
    from .util import (
        _init_models_dict as _init_models_dict,
    )
    from .util import (
        build_model_config as build_model_config,
    )
    from .util import (
        extract_channel_locations_from_chs_info as extract_channel_locations_from_chs_info,
    )
    from .util import (
        models_mandatory_parameters as models_mandatory_parameters,
    )
    from .util import (
        positions_from_chs_info as positions_from_chs_info,
    )


def _iter_model_sources(directory: Path | None = None):
    """Yield ``(module_stem, source_text)`` from a directory or package archive."""
    entries = (
        sorted(directory.glob("*.py"), key=lambda p: p.name)
        if directory is not None
        else sorted(
            (p for p in files(__package__).iterdir() if p.name.endswith(".py")),
            key=lambda p: p.name,
        )
    )
    for entry in entries:
        stem = entry.name[:-3]
        if entry.name.startswith("_") or stem in _SKIP_DISCOVERY_MODULES:
            continue
        yield stem, entry.read_text(encoding="utf-8")


def _extract_model_docs(source: str, filename: str) -> list[tuple[str, str]]:
    """Return ``(class_name, docstring)`` for documented top-level model classes."""
    matches = _CLASS_DOC_RE.findall(source)
    if len(matches) == len(_PUBLIC_CLASS_RE.findall(source)):
        return [
            (name, doc)
            for name, _, doc in matches
            if ":Application:" in doc or ":bdg-" in doc
        ]
    return [
        (node.name, doc)
        for node in ast.parse(source, filename=filename).body
        if isinstance(node, ast.ClassDef)
        and not node.name.startswith("_")
        and (
            ":Application:" in (doc := ast.get_docstring(node) or "") or ":bdg-" in doc
        )
    ]


def _discover_models(directory: Path | None = None) -> dict[str, str]:
    """Discover documented model classes without importing any submodule."""
    modules: dict[str, str] = {}
    for stem, source in _iter_model_sources(directory):
        if ":Application:" not in source and ":bdg-" not in source:
            continue
        if not stem.isidentifier():
            raise ValueError(f"Invalid model module name: {stem}.py")
        for name, _ in _extract_model_docs(source, f"{stem}.py"):
            if name in modules:
                raise ValueError(f"Duplicate model {name} in {stem}.py")
            modules[name] = stem
    return modules


# Each submodule is imported on first attribute access (PEP 562), so
# ``import braindecode`` does not load every model.
_LAZY: dict[str, str] = {**_STATIC_EXPORTS, **_discover_models()}
__all__: list[str] = list(_LAZY)


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
    elif name in _LAZY.values():
        value = importlib.import_module(f".{name}", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
