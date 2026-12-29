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
    ("braindecode/models/_hub.py", "ImportError"),
    # The model card is metadata only: a broken YAML header must not block the weights.
    ("braindecode/models/_hub.py", "yaml.YAMLError"),
    # Same for the card download: a network failure warns, the weights still load.
    ("braindecode/models/_hub.py", "OSError"),
    ("braindecode/models/_hub.py", "NotImplementedError"),  # removed by Task 9
    # Numerical fallback for singular covariance matrices in SensorsRotation.
    ("braindecode/augmentation/functional.py", "torch.linalg.LinAlgError"),
    # Optional eegprep/iclabel dependencies and I/O / JSON parsing in preprocessing.
    ("braindecode/preprocessing/eegprep_preprocess.py", "ImportError"),
    ("braindecode/preprocessing/iclabel.py", "ImportError"),
    ("braindecode/preprocessing/preprocess.py", "RuntimeError"),
    ("braindecode/preprocessing/preprocess.py", "(BufferError, ValueError, OSError)"),
    ("braindecode/preprocessing/util.py", "(ValueError, json.JSONDecodeError)"),
}


def test_no_error_catching_outside_optional_imports():
    repo = Path(braindecode.__file__).parent.parent
    found = set()
    for package in (
        "models",
        "modules",
        "functional",
        "augmentation",
        "preprocessing",
        "samplers",
        "training",
    ):
        for path in (repo / "braindecode" / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ExceptHandler):
                    kind = ast.unparse(node.type) if node.type else "bare"
                    found.add((path.relative_to(repo).as_posix(), kind))
    assert found <= _ALLOWED_EXCEPT, sorted(found - _ALLOWED_EXCEPT)
    assert not (_ALLOWED_EXCEPT - found), (
        f"Stale _ALLOWED_EXCEPT entries: {sorted(_ALLOWED_EXCEPT - found)}"
    )
