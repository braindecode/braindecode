"""Shared PEP 562 lazy-export helpers for Braindecode subpackages."""

from __future__ import annotations

import ast
import importlib
from typing import Any


def type_checking_imports(package_name: str, spec: Any) -> dict[str, str]:
    """Parse relative ``if TYPE_CHECKING:`` imports into ``{name: submodule}``."""
    tree = ast.parse(spec.loader.get_source(package_name))
    block = next(node for node in tree.body if isinstance(node, ast.If))
    mapping: dict[str, str] = {}
    for imp in block.body:
        if not isinstance(imp, ast.ImportFrom):
            continue
        for alias in imp.names:
            exported = alias.asname or alias.name
            mapping[exported] = imp.module or ""
    return mapping


def lazy_getattr(
    package_name: str,
    name: str,
    lazy: dict[str, str],
    globals_dict: dict[str, Any],
) -> Any:
    """Resolve a lazy export or submodule and cache it in ``globals_dict``."""
    if name in lazy:
        submod = lazy[name]
        if submod == "":
            value = importlib.import_module(f".{name}", package_name)
        else:
            mod = importlib.import_module(f".{submod}", package_name)
            # Python's import machinery binds the submodule on the parent
            # package; drop that shadow when a lazy export shares its name
            # (e.g. braindecode.preprocessing.preprocess).
            if submod in lazy and submod != name and globals_dict.get(submod) is mod:
                del globals_dict[submod]
            value = getattr(mod, name)
    elif name in lazy.values():
        value = importlib.import_module(f".{name}", package_name)
    else:
        raise AttributeError(f"module {package_name!r} has no attribute {name!r}")
    globals_dict[name] = value
    return value
