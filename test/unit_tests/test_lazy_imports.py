import importlib
import pkgutil
import subprocess  # nosec B404 - runs constant snippets with sys.executable
import sys
from pathlib import Path
from zipfile import ZipFile

import braindecode
from braindecode import models

CODE = """
import sys
import braindecode
assert "braindecode.models.labram" not in sys.modules
import braindecode.models
assert not [m for m in sys.modules if m.startswith("braindecode.models.")]
from braindecode.models import Labram
assert Labram.__module__ == "braindecode.models.labram"
assert "braindecode.models.labram" in sys.modules
assert "braindecode.models.eegnet" not in sys.modules
assert "sklearn" not in sys.modules and "pandas" not in sys.modules
assert not {
    "huggingface_hub",
    "scipy",
    "torchaudio",
    "braindecode.modules.channels",
}.intersection(sys.modules)
from braindecode.models import export_onnx
assert not {"onnx", "onnxscript", "onnxruntime"}.intersection(sys.modules)
from braindecode.augmentation import AugmentedDataLoader, TimeReverse
assert not {"sklearn", "mne", "scipy", "pandas"}.intersection(sys.modules)
from braindecode.samplers import RecordingSampler
assert not {"sklearn", "mne", "scipy"}.intersection(sys.modules)
"""

# Every subpackage stays reachable as an attribute after a bare ``import braindecode``.
SUBMODULES_CODE = """
import importlib, pkgutil, sys
import braindecode
assert "braindecode.models" not in sys.modules
for m in pkgutil.iter_modules(braindecode.__path__):
    if m.name.startswith("_"):
        continue
    assert getattr(braindecode, m.name) is importlib.import_module("braindecode." + m.name), m.name
assert braindecode.models.EEGNet.__name__ == "EEGNet"
"""

# The registry is published in one step: no line of _init_models_dict runs
# while models_dict is partly filled (another thread could read it then).
ATOMIC_CODE = """
import sys
import braindecode.models.util as util
seen = []
def tracer(frame, event, arg):
    if frame.f_code is util._init_models_dict.__code__:
        if event == "line":
            seen.append(len(util._models_dict))
        return tracer
sys.settrace(tracer)
registry = util.models_dict
sys.settrace(None)
assert registry and set(seen) == {0}, sorted(set(seen))
"""


def _run(code, *args):
    # Fresh interpreter: the test session has already imported every model.
    subprocess.run([sys.executable, "-c", code, *args], check=True)  # nosec B603 - own code


def test_import_braindecode_does_not_load_models():
    _run(CODE)


# zipimport: neither the registry source nor summary.csv is a file on disk.
ZIP_CODE = """
import sys
sys.path.insert(0, sys.argv[1])
from braindecode import models
from braindecode.models.util import get_summary_table
assert models.__file__.startswith(sys.argv[1]), models.__file__
assert "EEGNet" in models.__all__ and "EEGNet" in get_summary_table().index
"""


def test_models_import_from_zip(tmp_path):
    package = Path(braindecode.__file__).parent
    archive = tmp_path / "braindecode.zip"
    with ZipFile(archive, "w") as zipped:
        for path in package.rglob("*"):
            if path.suffix in {".py", ".csv"}:
                zipped.write(path, path.relative_to(package.parent))
    _run(ZIP_CODE, str(archive))


def test_subpackages_load_on_attribute_access():
    _run(SUBMODULES_CODE)
    names = {
        m.name
        for m in pkgutil.iter_modules(braindecode.__path__)
        if not m.name.startswith("_")
    }
    assert names - {"version"} == braindecode._SUBMODULES


def test_models_dict_is_published_at_once():
    _run(ATOMIC_CODE)


def test_every_public_name_resolves_from_its_submodule():
    # __all__ and _LAZY are read from the TYPE_CHECKING imports of models/__init__.py.
    assert {"EEGNet", "Labram", "_init_models_dict"} <= set(models._LAZY)
    for name, module in models._LAZY.items():
        submodule = importlib.import_module(f"braindecode.models.{module}")
        assert getattr(models, name) is getattr(submodule, name), name


# wfdb is only needed to read PhysioNet Challenge 2018 files; with pandas >= 3.1
# its import emits a DeprecationWarning, which ``-W error`` turned into an error.
WFDB_CODE = """
import sys
import braindecode.datasets
assert "wfdb" not in sys.modules
"""


def test_import_datasets_does_not_load_wfdb():
    _run(WFDB_CODE)


ALL_SUBPACKAGES_LAZY_CODE = """
import importlib, sys
for subpkg in (
    "augmentation",
    "datasets",
    "datautil",
    "functional",
    "models",
    "modules",
    "preprocessing",
    "samplers",
    "training",
    "visualization",
):
    importlib.import_module(f"braindecode.{subpkg}")
heavy = {
    "torch",
    "scipy",
    "sklearn",
    "pandas",
    "mne",
    "mne_bids",
    "matplotlib",
    "skorch",
    "h5py",
    "huggingface_hub",
}
loaded = heavy.intersection(sys.modules)
assert not loaded, f"Eager heavy imports on subpackage import: {sorted(loaded)}"
"""


def test_subpackage_imports_are_lazy():
    _run(ALL_SUBPACKAGES_LAZY_CODE)


def test_lazy_export_not_shadowed_by_same_name_submodule():
    _run(
        "from braindecode.preprocessing import Preprocessor; "
        "from braindecode.preprocessing import preprocess; "
        "assert callable(preprocess)"
    )


def test_model_config_and_string_lookup_import_only_requested_model():
    _run(
        "import sys; "
        "from braindecode.models.config import EEGNetConfig; "
        "assert 'braindecode.models.eegnet' in sys.modules; "
        "assert 'braindecode.models.labram' not in sys.modules; "
        "assert 'braindecode.models.atcnet' not in sys.modules"
    )


def test_public_type_hints_resolve_classes():
    from typing import get_type_hints

    from pandas import DataFrame

    from braindecode.datasets import BaseConcatDataset
    from braindecode.datasets.bids import BIDSIterableDataset
    from braindecode.models.util import get_summary_table

    assert get_type_hints(get_summary_table)["return"] is DataFrame
    assert get_type_hints(BIDSIterableDataset.__add__)["return"] is BIDSIterableDataset
    assert get_type_hints(BaseConcatDataset.pull_from_hub)["return"] is BaseConcatDataset


def test_public_signatures_have_annotations():
    """All source-defined public functions and methods expose their signature."""
    import ast

    root = Path(braindecode.__file__).parent
    missing = []
    for path in root.rglob("*.py"):
        if any(
            part.startswith("_") and part != "__init__"
            for part in path.relative_to(root).with_suffix("").parts
        ):
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if getattr(node, "name", "_").startswith("_"):
                continue
            functions = node.body if isinstance(node, ast.ClassDef) else [node]
            for fn in functions:
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if fn.name.startswith("_") and not fn.name.endswith("__"):
                    continue
                args = fn.args
                params = [
                    *args.posonlyargs,
                    *args.args,
                    *args.kwonlyargs,
                    args.vararg,
                    args.kwarg,
                ]
                gaps = [
                    p.arg
                    for p in params
                    if p and p.arg not in {"self", "cls"} and p.annotation is None
                ]
                if fn.returns is None:
                    gaps.append("return")
                if gaps:
                    missing.append(
                        (str(path.relative_to(root)), fn.lineno, fn.name, gaps)
                    )
    assert not missing, missing


def test_bids_first_imports():
    for statement in (
        "from braindecode.datasets import BIDSDataset, BIDSEpochsDataset",
        "import sys; from braindecode.datasets.bids.hub import HubDatasetMixin; "
        "assert 'braindecode.datasets.base' not in sys.modules",
        "from braindecode.datasets.bids import BIDSIterableDataset",
    ):
        _run(statement)


def test_generated_catalog_matches_sources():
    import importlib.util

    from braindecode.models._catalog import discover_models
    from braindecode.models.util import models_dict

    modules = discover_models()
    assert modules == {name: models._LAZY[name] for name in models_dict}

    root = Path(braindecode.__file__).resolve().parents[1]
    api_rst = (root / "docs" / "api.rst").read_text(encoding="utf-8")
    assert ".. start-model-list" in api_rst and ".. end-model-list" in api_rst

    spec = importlib.util.spec_from_file_location(
        "auto_model_api", root / "docs" / "sphinxext" / "auto_model_api.py"
    )
    assert spec is not None and spec.loader is not None
    auto_api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auto_api)
    rendered = auto_api.render_models_api_rst(root / "braindecode" / "models")
    for name in modules:
        assert f"     {name}\n" in rendered
