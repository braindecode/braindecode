# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD-3

"""Enforce that models, modules and functional check conditions instead of catching errors."""

import ast
from pathlib import Path

import braindecode

_ALLOWED_EXCEPT = {
    ("braindecode/models/config.py", "ImportError"),
    ("braindecode/functional/_lfilter.py", "ImportError"),
    ("braindecode/models/base.py", "ImportError"),
    # The model card is metadata only: a broken YAML header must not block the weights.
    ("braindecode/models/base.py", "yaml.YAMLError"),
    # Same for the card download: a network failure warns, the weights still load.
    ("braindecode/models/base.py", "OSError"),
    ("braindecode/models/base.py", "NotImplementedError"),  # removed by Task 9
    # pydantic reports range violations by raising ValidationError.
    ("braindecode/models/util.py", "pydantic.ValidationError"),
    # A user's subclass may import annotations only under TYPE_CHECKING.
    ("braindecode/models/util.py", "(NameError, AttributeError)"),
}


def test_no_error_catching_outside_optional_imports():
    repo = Path(braindecode.__file__).parent.parent
    found = set()
    for package in ("models", "modules", "functional"):
        for path in (repo / "braindecode" / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ExceptHandler):
                    kind = ast.unparse(node.type) if node.type else "bare"
                    found.add((path.relative_to(repo).as_posix(), kind))
    assert found <= _ALLOWED_EXCEPT, sorted(found - _ALLOWED_EXCEPT)
    assert not (_ALLOWED_EXCEPT - found), (
        f"Stale _ALLOWED_EXCEPT entries: {sorted(_ALLOWED_EXCEPT - found)}"
    )
