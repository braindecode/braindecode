"""The core dependencies in pyproject.toml and downstream ecosystem contracts hold."""

import ast
import re
import subprocess
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from braindecode import EEGClassifier
from braindecode.datasets.base import (
    BaseConcatDataset,
    RawDataset,
    RecordDataset,
    _build_windowed_repr,
    _ReprBuilder,
)
from braindecode.datautil.serialization import _load_kwargs_json
from braindecode.models import Labram
from braindecode.models.eegpt import EEGPT_CHANNELS
from braindecode.models.labram import LABRAM_CHANNEL_ORDER
from braindecode.models.reve import RevePositionBank

ROOT = Path(__file__).parents[2]


def _name(requirement):
    return (
        re.split(r"[\s<>=!~;\[]", requirement, maxsplit=1)[0].lower().replace("_", "-")
    )


def _imports(lazy):
    """Third-party top-level modules imported by ``braindecode`` (module level
    only, or anywhere with ``lazy``)."""
    found = set()
    for path in (ROOT / "braindecode").rglob("*.py"):
        tree = ast.parse(path.read_text())
        nodes = ast.walk(tree) if lazy else tree.body
        for node in nodes:
            if isinstance(node, ast.Import):
                found |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                found.add(node.module.split(".")[0])
    return {m for m in found if m != "braindecode" and m not in sys.stdlib_module_names}


@pytest.fixture(scope="module")
def project():
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def test_module_level_imports_are_directly_declared(project):
    """Every module-level third-party import is directly declared in
    ``project.dependencies`` (never relying on undocumented transitive luck)."""
    core = {_name(r) for r in project["dependencies"]}
    dists = packages_distributions()
    undeclared = {
        module
        for module in _imports(lazy=False)
        if not {_name(d) for d in dists.get(module, [module])} & core
    }
    assert not undeclared, f"imported at module level but not declared: {undeclared}"


def test_core_dependencies_are_imported(project):
    """Every core dependency is imported somewhere in ``braindecode``."""
    imported = set()
    modules = _imports(lazy=True)
    for module, dists in packages_distributions().items():
        if module in modules:
            imported |= {_name(d) for d in dists}
    unused = {_name(r) for r in project["dependencies"]} - imported
    assert not unused, f"core dependencies never imported: {unused}"


def test_core_workflows_work_without_optional_extras(tmp_path):
    """Core models, Pydantic configs, Hub save/load, datasets, and classifier
    run when every optional extra package is unavailable."""
    code = f"""
import sys
from pathlib import Path

for extra in (
    "bids_validator",
    "captum",
    "eegprep",
    "exca",
    "moabb",
    "numpydantic",
    "onnx",
    "onnxruntime",
    "onnxscript",
    "sae_lens",
    "transformers",
    "zarr",
):
    sys.modules[extra] = None

import mne
import numpy as np
import torch

from braindecode import EEGClassifier
from braindecode.datasets import BaseConcatDataset, RawDataset
from braindecode.models import EEGNet
from braindecode.preprocessing import create_fixed_length_windows

model = EEGNet(n_chans=2, n_outputs=2, n_times=128).eval()
out = model(torch.randn(2, 2, 128))
assert out.shape == (2, 2)

save_dir = Path({str(tmp_path)!r}) / "ckpt"
model.save_pretrained(save_dir)
reloaded = EEGNet.from_pretrained(save_dir, local_files_only=True).eval()
x_probe = torch.randn(1, 2, 128)
torch.testing.assert_close(reloaded(x_probe), model(x_probe))
assert "braindecode.models._examples" not in sys.modules

from braindecode.models.config import EEGNetConfig

cfg = EEGNetConfig(n_chans=2, n_outputs=2, n_times=128)
assert cfg.create_instance().eval()(x_probe).shape == (1, 2)

info = mne.create_info(["C3", "C4"], sfreq=64.0, ch_types="eeg")
raw = mne.io.RawArray(np.zeros((2, 256), dtype=np.float32), info, verbose=False)
concat = BaseConcatDataset([RawDataset(raw, description={{"target": 0}}, target_name="target")])
windows = create_fixed_length_windows(
    concat,
    window_size_samples=128,
    window_stride_samples=128,
    on_last_window="drop",
    preload=True,
)
assert len(windows) == 2
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


class _LazyRemoteRawDataset(RawDataset):
    """Downstream lazy-download subclass contract (as used by EEGDashRaw)."""

    def __init__(self, deferred_raw: mne.io.BaseRaw, description: dict):
        super().__init__(None, description=description)
        self._deferred_raw = deferred_raw

    @property
    def raw(self):
        if self._raw is None:
            self._raw = self._deferred_raw
        return self._raw

    @raw.setter
    def raw(self, value):
        self._raw = value

    def __len__(self) -> int:
        return len(self.raw)

    def _build_repr(self):
        if self._raw is not None:
            return super()._build_repr()
        builder = _ReprBuilder(type(self).__name__)
        builder.add_row("state", "remote")
        return builder


class _DynamicLazyConcat(BaseConcatDataset):
    """Downstream dynamic cumulative_sizes subclass contract (as in EEGDashDataset)."""

    def __init__(self, datasets):
        super().__init__(datasets, lazy=True)

    @property
    def cumulative_sizes(self) -> list[int]:
        return BaseConcatDataset.cumsum(self.datasets)

    @cumulative_sizes.setter
    def cumulative_sizes(self, value) -> None:
        self._cumulative_sizes = value


class _TabularFeatureRecord(RecordDataset):
    """Downstream tabular RecordDataset contract (as in EEGDash FeaturesDataset)."""

    def __init__(self, frame: pd.DataFrame, description: dict):
        super().__init__(description=description)
        self.features = frame

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        return self.features.iloc[idx].to_numpy(dtype=np.float32), 0


class _PlainTorchModule(nn.Module):
    """External non-EEGModuleMixin PyTorch module contract (as in spd_learn)."""

    def __init__(self, n_chans: int = 2, n_times: int = 32, n_outputs: int = 2):
        super().__init__()
        self.head = nn.Linear(n_chans * n_times, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x.flatten(1))


class _WrappedLabram(Labram):
    """Downstream __call__/forward wrapper contract (as in aeon-neuro)."""

    default_ch_names: list[str] | None = None

    def __call__(self, *args, **kwargs):
        if self.default_ch_names is not None and "ch_names" not in kwargs:
            kwargs["ch_names"] = self.default_ch_names
        return super().__call__(*args, **kwargs)

    def forward(self, x, *args, return_features=False, ch_names=None, **kwargs):
        ch_names = self.default_ch_names if ch_names is None else ch_names
        return super().forward(
            x, *args, return_features=return_features, ch_names=ch_names, **kwargs
        )


def test_downstream_ecosystem_contracts(tmp_path):
    """Guard integration surfaces relied upon by EEGDash, aeon-neuro, spd_learn,
    and neuralbench."""
    # 1. EEGDash lazy RawDataset + dynamic BaseConcatDataset + private repr/json shims
    info = mne.create_info(["C3", "C4"], sfreq=64.0, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((2, 128), dtype=np.float32), info, verbose=False)
    lazy_ds = _LazyRemoteRawDataset(raw, {"subject": "01"})
    assert "remote" in repr(lazy_ds)
    concat = _DynamicLazyConcat([lazy_ds])
    assert callable(concat.plot)
    assert len(concat) == 128
    assert "2 ch (2 EEG)" in repr(lazy_ds)

    feat_ds = _TabularFeatureRecord(pd.DataFrame({"f0": [1.0, 2.0]}), {"subject": "01"})
    assert len(feat_ds) == 2
    assert "2 windows" in (
        _build_windowed_repr(
            "FeaturesDataset", 2, raw, [], feat_ds.description, None
        ).to_repr()
    )
    assert _load_kwargs_json("missing_kwargs", tmp_path) is None

    # 2. EEGDash & aeon-neuro foundation-model constants and wrapper hooks
    bank = RevePositionBank()
    assert bank(["Cz"]).shape == (1, 3)
    assert len(LABRAM_CHANNEL_ORDER) >= 128
    assert len(EEGPT_CHANNELS) > 0

    wrapped = _WrappedLabram(
        n_times=400,
        n_outputs=2,
        n_layers=1,
        chs_info=[{"ch_name": n} for n in LABRAM_CHANNEL_ORDER],
    ).eval()
    wrapped.patch_embed[0].n_patchs = 2
    wrapped.default_ch_names = list(LABRAM_CHANNEL_ORDER[:3])
    with torch.no_grad():
        x_sub = torch.randn(2, 3, 400)
        assert wrapped(x_sub).shape == (2, 2)
        feats = wrapped(x_sub, return_features=True)
        assert feats["features"].shape[0] == 2

    # 3. spd_learn external nn.Module inside EEGClassifier
    X = np.random.default_rng(0).standard_normal((8, 2, 32)).astype(np.float32)
    y = np.array([0, 1] * 4, dtype=np.int64)
    clf = EEGClassifier(
        _PlainTorchModule,
        module__n_chans=2,
        module__n_times=32,
        module__n_outputs=2,
        max_epochs=1,
        batch_size=4,
        train_split=None,
        verbose=0,
    )
    clf.fit(X, y)
    assert clf.predict(X).shape == (8,)

    # 4. dynamic model catalog discovery works without committed summary.csv
    from braindecode.models._catalog import discover_catalog_metadata

    catalog = discover_catalog_metadata()
    assert "EEGNet" in catalog and catalog["EEGNet"]["Modality"] == "EEG"
