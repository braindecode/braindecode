"""Regenerate model exports, API index, release entries and summary from source."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "braindecode" / "models"


def discover(directory):
    """Discover documented models without importing the package being generated."""
    modules = {}
    for path in sorted(directory.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        if ":Application:" not in source and ":bdg-" not in source:
            continue
        for node in ast.parse(source, filename=str(path)).body:
            if not isinstance(node, ast.ClassDef) or node.name.startswith("_"):
                continue
            doc = ast.get_docstring(node) or ""
            if ":Application:" not in doc and ":bdg-" not in doc:
                continue
            if not path.stem.isidentifier():
                raise ValueError(f"Invalid model module name: {path.name}")
            if node.name in modules:
                raise ValueError(f"Duplicate model {node.name} in {path}")
            modules[node.name] = path.stem
    return modules


def generated_files(modules):
    groups = {}
    for name, module in modules.items():
        groups.setdefault(module, []).append(name)
    imports = []
    for module, names in groups.items():
        prefix = f"    from .{module} import "
        names.sort(key=lambda name: (not name.isupper(), name.casefold()))
        line = prefix + ", ".join(names)
        if len(line) > 88:
            line = prefix + "(\n        " + ",\n        ".join(names) + ",\n    )"
        imports.append(line)

    init = MODELS / "__init__.py"
    before, after = init.read_text(encoding="utf-8").split(
        "    # Generated model exports\n"
    )
    _, after = after.split("\nelse:", 1)
    exports = (
        before
        + "    # Generated model exports\n"
        + "\n".join(imports)
        + "\nelse:"
        + after
    )

    api = ROOT / "docs/api.rst"
    start, rest = api.read_text(encoding="utf-8").split(".. start-model-list\n")
    _, end = rest.split(".. end-model-list\n")
    names = sorted([*modules, "TFMTokenizerOutput"], key=str.casefold)
    listing = "\n".join(f"     {name}" for name in names)
    page = (
        start
        + ".. start-model-list\n\n.. autosummary::\n    :toctree: generated/\n\n"
        + listing
        + "\n\n.. end-model-list\n"
        + end
    )
    return {init: exports, api: page}


def main():
    from braindecode import models
    from braindecode.models._summary import update_summary_csv

    modules = discover(MODELS)
    updates = generated_files(modules)
    init = MODELS / "__init__.py"
    # Run against the proposed registry before writing generated source files.
    registry = models._type_checking_imports(updates[init])
    added = modules.keys() - models._LAZY.keys()
    if added:
        news = ROOT / "docs/whats_new.rst"
        text = news.read_text(encoding="utf-8")
        heading = "Enhancements\n============\n\n"
        before, after = text.split(heading, 1)
        entries = "".join(
            f"- Add :class:`braindecode.models.{name}`.\n"
            for name in sorted(added)
            if f"`braindecode.models.{name}`" not in after
        )
        updates[news] = before + heading + entries + after
    models._LAZY = registry
    update_summary_csv()
    for path, content in updates.items():
        if path.read_text(encoding="utf-8") != content:
            path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
