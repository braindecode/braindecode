# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD-3

"""Deterministic generator and drift check for ``braindecode/models/summary.csv``."""

from __future__ import annotations

import argparse
import ast
import csv
import difflib
import functools
import inspect
import io
import re
import sys
import warnings
from collections.abc import Iterable, Sequence
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from braindecode.models.base import _can_reset_head

if TYPE_CHECKING:
    from braindecode.models.base import EEGModuleMixin


def get_summary_table(dir_name: str | Path | None = None) -> pd.DataFrame:
    """Read the packaged model summary or the table in dir_name."""

    # Package data rather than a file path, so a zip archive works too.
    root = files(__package__) if dir_name is None else Path(dir_name)
    with root.joinpath("summary.csv").open("rb") as table:
        return pd.read_csv(table, index_col="Model", skipinitialspace=True)


SUMMARY_CSV_PATH = Path(__file__).resolve().with_name("summary.csv")

SUMMARY_COLUMNS: tuple[str, ...] = (
    "Model",
    "Application",
    "Type",
    "Sampling Frequency (Hz)",
    "Hyperparameters",
    "#Parameters",
    "get_#Parameters",
    "Categorization",
    "Modality",
    "Time axis",
    "Channel axis",
    "Output",
    "Cropped decoding",
    "adapt_input",
    "reset_head",
    "return_features",
)

_BADGE_TO_CATEGORY: dict[str, str] = {
    ":bdg-success:`Convolution`": "Convolution",
    ":bdg-secondary:`Recurrent`": "Recurrent",
    ":bdg-info:`Attention/Transformer`": "Attention/Transformer",
    ":bdg-primary:`Filterbank`": "Filterbank",
    ":bdg-warning:`Interpretability`": "Interpretability",
    ":bdg-danger:`Foundation Model`": "Foundation Model",
    ":bdg-dark-line:`Channel`": "Channel",
    ":bdg-light:`Graph Neural Network`": "Graph Neural Network",
}
_BADGE_RE = re.compile(r":bdg-[\w-]+:`[^`]+`")

_TOKENIZERS: frozenset[str] = frozenset(
    {"BrainTokenizer", "NeuroRVQTokenizer", "TFMTokenizer"}
)
_OUTPUT_B_OUT_TIME: frozenset[str] = frozenset(
    {"CareSleepNet", "DeepSOZ", "MC2SleepNet", "SeizureTransformer", "SleepFMStager"}
)
_OUTPUT_B_TIME_OUT: frozenset[str] = frozenset(
    {
        "DANCE",
        "EMG2QwertyNet",
        "MetaNeuromotorHand",
        "NeuroPose",
        "SensingDynamics",
        "VEMG2Pose",
    }
)

# Models whose __init__ (or lazy-head materialization) executes data-dependent
# host ops (.item(), _unique2, CPU-only tensor copies) that cannot run on meta.
_CPU_SUMMARY_MODELS: frozenset[str] = frozenset(
    {
        "BaRISTA",
        "CORTEG",
        "DGCNN",
        "EEGPT",
        "GCNsNet",
        "GeoNIRS",
        "Labram",
        "MAPA",
        "MetaNeuromotorHand",
        "NeuroRVQ",
        "NeuroRVQTokenizer",
        "SAMBA",
        "STEEGFormer",
        "TCFormer",
        "ZUNA",
    }
)

_ALL_MODELS_FILES: frozenset[str] = frozenset(
    {"__init__", "_summary", "_examples", "base", "util"}
)
_TEN_TWENTY_19: tuple[str, ...] = (
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "O2",
)


@functools.lru_cache(maxsize=None)
def _build_chs_info(kind: str, n_chans: int) -> list[dict[str, Any]]:
    import numpy as np
    from mne.io.constants import FIFF

    from braindecode.models.util import (
        _canonical_example_channels,
        _draw_chs_info,
        _fixture_montage_chs,
        _fnirs_chs_info,
    )

    if kind == "labram":
        from braindecode.models.labram import LABRAM_TARGET_CHS_INFO

        return _canonical_example_channels(LABRAM_TARGET_CHS_INFO)
    if kind == "fnirs":
        return _fnirs_chs_info(n_chans // 2)
    if kind == "seeg":
        return [
            {
                "ch_name": f"LA{i + 1}",
                "kind": "seeg",
                "loc": np.array([0.004 * (i + 1), 0.02, 0.01, *([0.0] * 9)]),
            }
            for i in range(n_chans)
        ]
    if kind == "ecog":
        return [
            {
                "ch_name": f"G{i + 1}",
                "kind": "ecog",
                "loc": np.array([0.005 * (i + 1), 0.02, 0.03, *([0.0] * 9)]),
            }
            for i in range(n_chans)
        ]
    if kind == "meg":
        return [
            {
                "ch_name": f"MEG{i + 1:04d}",
                "kind": FIFF.FIFFV_MEG_CH,
                "coil_type": FIFF.FIFFV_COIL_VV_MAG_T1,
                "loc": np.array(
                    [0.08 * np.cos(i), 0.08 * np.sin(i), 0.05, *([0.0] * 8), 1.0]
                ),
            }
            for i in range(n_chans)
        ]
    if n_chans == 3:
        montage_map = dict(_fixture_montage_chs())
        return [
            {"ch_name": name, "kind": "eeg", "loc": np.array(montage_map[name])}
            for name in ("F3", "F4", "Cz")
        ]
    if n_chans <= len(_TEN_TWENTY_19):
        montage_map = dict(_fixture_montage_chs())
        return [
            {"ch_name": name, "kind": "eeg", "loc": np.array(montage_map[name])}
            for name in _TEN_TWENTY_19[:n_chans]
        ]
    return _draw_chs_info(n_chans, np.random.default_rng(n_chans))


def _fallback_kwargs(
    required_params: Sequence[str], signal_params: Any
) -> dict[str, Any]:
    from braindecode.models.util import _EEG_PARAMS

    raw = signal_params() if callable(signal_params) else (signal_params or {})
    defaults: dict[str, Any] = {
        "n_chans": 22,
        "n_outputs": 4,
        "n_times": 1000,
        "sfreq": 250,
    }
    for key in ("n_chans", "n_outputs", "n_times", "sfreq"):
        if key in raw:
            defaults[key] = raw[key]
    if "chs_info" in raw and "n_chans" not in raw:
        defaults["n_chans"] = len(raw["chs_info"])

    needed = set(required_params) | (
        set(raw) & set(_EEG_PARAMS) - {"input_window_seconds"}
    )
    out: dict[str, Any] = {}
    if "n_chans" in needed or "chs_info" in needed:
        out["n_chans"] = int(defaults["n_chans"])
    if "chs_info" in needed:
        out["chs_info"] = raw.get("chs_info") or ("_chs", "eeg", out["n_chans"])
    for key in ("n_outputs", "n_times", "sfreq"):
        if key in needed:
            out[key] = defaults[key]
    return out


def _catalog_fields(doc: str) -> dict[str, str]:
    fields = {}
    for key, value in re.findall(
        r"^ *:(Application|Task|Modality|Sampling rate|Inputs|Example): *(.+)$",
        doc,
        re.MULTILINE,
    ):
        if key in fields:
            raise ValueError(f"Duplicate catalogue field {key!r}")
        fields[key] = value.strip()
    return fields


def _example_kwargs(name: str, example: str) -> dict[str, Any]:
    """Read a keyword-only example without evaluating documentation as code."""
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


def _resolve_kwargs(
    name: str, required_params: Sequence[str], signal_params: Any
) -> tuple[dict[str, Any], str, tuple[int, int]]:
    from .util import _get_model_class

    fields = _catalog_fields(_get_model_class(name).__doc__ or "")
    return _prepare_kwargs(
        name,
        _example_kwargs(name, fields.get("Example", ""))
        or _fallback_kwargs(required_params, signal_params),
    )


def _prepare_kwargs(
    name: str, spec: dict[str, Any]
) -> tuple[dict[str, Any], str, tuple[int, int]]:
    init_kwargs: dict[str, Any] = {}
    parts: list[str] = []
    for key, val in spec.items():
        if isinstance(val, tuple) and len(val) == 3 and val[0] == "_chs":
            init_kwargs[key] = _build_chs_info(val[1], val[2])
            parts.append(f"{key}=chs_info")
        elif key == "chs_info":
            init_kwargs[key] = val
            parts.append("chs_info=chs_info")
        else:
            init_kwargs[key] = val
            parts.append(f"{key}={val!r}")
    n_chans = int(
        init_kwargs.get("n_chans")
        or (len(init_kwargs["chs_info"]) if "chs_info" in init_kwargs else 22)
    )
    n_times = int(init_kwargs.get("n_times", 1000))
    return init_kwargs, f"{name}({', '.join(parts)})", (n_chans, n_times)


def _parse_categorization(name: str, cls: type[EEGModuleMixin]) -> str:
    doc = cls.__doc__ or ""
    found: list[str] = []
    for badge in _BADGE_RE.findall(doc):
        category = _BADGE_TO_CATEGORY.get(badge)
        if category is not None and category not in found:
            found.append(category)
    if not found:
        raise ValueError(f"{name} has no categorization badges in its docstring.")
    return ",".join(found)


def _output_kind(name: str) -> str:
    if name in _TOKENIZERS:
        return "reconstruction"
    if name == "SignalJEPA":
        return "(batch, tokens, dim)"
    if name in _OUTPUT_B_OUT_TIME:
        return "(batch, outputs, time)"
    if name in _OUTPUT_B_TIME_OUT:
        return "(batch, time, outputs)"
    return "(batch, outputs)"


def _capabilities(
    name: str,
    cls: type[EEGModuleMixin],
    modality: str,
    model: Any = None,
) -> dict[str, str]:
    """The capability columns of a model; ``reset_head`` is read from the built
    ``model`` when one is given."""
    head = name not in _TOKENIZERS
    flags = {
        "Cropped decoding": cls._dense_conversion,
        # the rule adapt_input applies: one input of EEG electrodes
        "adapt_input": (
            "EEG" in {m.strip() for m in modality.split(",")}
            and len(cls._time_inputs) == 1
        ),
        "reset_head": head and model is not None and _can_reset_head(model),
        # every model but a tokenizer; test_return_features checks each one
        "return_features": head,
    }
    return {col: "yes" if flag else "no" for col, flag in flags.items()}


def _count_parameters(
    name: str,
    cls: type[EEGModuleMixin],
    init_kwargs: dict[str, Any],
    probe_shape: tuple[int, int],
) -> tuple[int, Any]:
    import torch
    from torch import nn

    device = "cpu" if name in _CPU_SUMMARY_MODELS else "meta"
    with warnings.catch_warnings(), torch.device(device):
        warnings.simplefilter("ignore")
        model = cls(**init_kwargs)
        if any(isinstance(p, nn.UninitializedParameter) for p in model.parameters()):
            with torch.no_grad():
                model.eval()(torch.zeros(1, *probe_shape))
    return sum(p.numel() for p in model.parameters()), model


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        return []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, skipinitialspace=True)
        return [
            {k: (v or "").strip() for k, v in row.items() if k is not None}
            for row in reader
            if (row.get("Model") or "").strip()
        ]


def _serialize_csv(rows: Sequence[dict[str, str]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=SUMMARY_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows({col: row.get(col, "") for col in SUMMARY_COLUMNS} for row in rows)
    return buf.getvalue()


def generate_summary_rows(
    names: Iterable[str] | None = None,
    *,
    csv_path: Path = SUMMARY_CSV_PATH,
) -> list[dict[str, str]]:
    """Compute canonical ``summary.csv`` rows for registered models."""
    from ._examples import _SIGNAL_PARAMS
    from .util import _EEG_PARAMS, models_dict

    if names is None:
        # Preserve published row order, never use existing cells as model metadata.
        names = list(
            dict.fromkeys(
                r["Model"] for r in _read_rows(csv_path) if r["Model"] in models_dict
            )
        )
        names += sorted(models_dict.keys() - set(names))

    generated: list[dict[str, str]] = []
    for name in names:
        cls = models_dict[name]
        if cls._time_axis is None or cls._channel_axis is None:
            raise ValueError(f"{name} must declare _time_axis and _channel_axis.")
        fields = _catalog_fields(cls.__doc__ or "")
        spec = _example_kwargs(name, fields.get("Example", ""))
        req = (
            [v.strip() for v in fields["Inputs"].split(",")]
            if "Inputs" in fields
            else list(spec)
        )
        if not req or set(req) - _EEG_PARAMS or len(req) != len(set(req)):
            raise ValueError(f"{name} needs valid :Inputs: or a signal-only :Example:")
        init_kwargs, expr, probe_shape = _prepare_kwargs(
            name, spec or _fallback_kwargs(req, _SIGNAL_PARAMS.get(name))
        )
        sfreq = spec.get(
            "sfreq", inspect.signature(cls.__init__).parameters["sfreq"].default
        )
        rate = fields.get("Sampling rate", "").removesuffix(" Hz")
        if not rate and sfreq is not None:
            rate = f"{sfreq:g}"
        for key in ("Application", "Task", "Modality"):
            if not fields.get(key):
                raise ValueError(f"{name} is missing :{key}:")
        if not rate:
            raise ValueError(f"{name} needs a sampling rate")
        n_params, model = _count_parameters(name, cls, init_kwargs, probe_shape)
        generated.append(
            {
                "Application": fields["Application"],
                "Type": fields["Task"],
                "Modality": fields["Modality"],
                "Sampling Frequency (Hz)": rate,
                "Model": name,
                "Hyperparameters": ", ".join(req),
                "#Parameters": str(n_params),
                "get_#Parameters": expr,
                "Categorization": _parse_categorization(name, cls),
                "Time axis": cls._time_axis,
                "Channel axis": cls._channel_axis,
                "Output": _output_kind(name),
                **_capabilities(name, cls, fields["Modality"], model),
            }
        )
    return generated


def check_summary_csv(csv_path: Path = SUMMARY_CSV_PATH) -> list[str]:
    """Diff lines between ``csv_path`` and a fresh generation, empty if equal."""
    text = csv_path.read_text(encoding="utf-8") if csv_path.is_file() else ""
    expected = _serialize_csv(generate_summary_rows(csv_path=csv_path))
    if text == expected:
        return []
    return list(
        difflib.unified_diff(
            text.splitlines(),
            expected.splitlines(),
            "summary.csv on disk",
            "generated",
            lineterm="",
        )
    )


def _models_for_files(files: Sequence[str]) -> list[str] | None:
    """Return model names affected by ``files``, ``[]`` if none, or ``None`` for all."""
    from braindecode import models as bd_models
    from braindecode.models.util import models_dict

    models_dir = SUMMARY_CSV_PATH.parent
    selected: list[str] = []
    for raw_file in files:
        path = Path(raw_file)
        if not path.is_absolute():
            repo_path = SUMMARY_CSV_PATH.parents[2] / path
            path = repo_path if repo_path.exists() else Path.cwd() / path
        path = path.resolve()
        if path.parent != models_dir or path.suffix != ".py":
            continue
        if path.stem in _ALL_MODELS_FILES:
            return None
        selected += [
            sym
            for sym, module in bd_models._LAZY.items()
            if module == path.stem and sym in models_dict and sym not in selected
        ]
    return selected


def update_summary_csv(
    files: Sequence[str] | None = None,
    *,
    csv_path: Path = SUMMARY_CSV_PATH,
) -> bool:
    """Regenerate all or touched model rows in ``csv_path``. Return True if modified."""
    targets = None if files is None else _models_for_files(files)
    if targets == []:
        return False
    rows = _read_rows(csv_path)
    if targets is not None and set(targets) <= {r["Model"] for r in rows}:
        fresh = {
            r["Model"]: r for r in generate_summary_rows(targets, csv_path=csv_path)
        }
        rows = [fresh.get(r["Model"], r) for r in rows]
    else:
        rows = generate_summary_rows(csv_path=csv_path)
    rendered = _serialize_csv(rows)
    if csv_path.is_file() and csv_path.read_text(encoding="utf-8") == rendered:
        return False
    csv_path.write_text(rendered, encoding="utf-8")
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m braindecode.models._summary",
        description="Regenerate or check braindecode/models/summary.csv.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify summary.csv matches generated metadata without modifying disk.",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Only update models defined in the given braindecode/models/*.py files.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=SUMMARY_CSV_PATH,
        help="Override path to summary.csv (for testing).",
    )
    args = parser.parse_args(argv)

    if args.check:
        diffs = check_summary_csv(args.csv)
        print("\n".join(diffs), file=sys.stderr, end="\n" if diffs else "")
        return 1 if diffs else 0

    update_summary_csv(args.files, csv_path=args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
