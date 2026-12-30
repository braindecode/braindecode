# Authors: Pierre Guetschel
#          Maciej Sliwowski
#
# License: BSD-3
"""Hugging Face Hub serialization, safetensors, and model-card mixin for Braindecode."""

from __future__ import annotations

import contextvars
import functools
import json
import logging
import re
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Annotated, Any, Optional, Self, Union

import numpy as np
import torch
from torch.nn.parameter import UninitializedParameter

from braindecode.models.util import (
    build_model_config,
    resolve_config_type,
    resolve_type_kwargs,
)
from braindecode.version import __version__

if TYPE_CHECKING:
    import huggingface_hub


log = logging.getLogger(__name__)

# Set while from_pretrained runs: load_state_dict then records on the model
# which parameters came from the checkpoint (``_pretrained_provenance``).
_RECORD_LOADED_KEYS = contextvars.ContextVar("_RECORD_LOADED_KEYS", default=False)

# __init__ args that from_pretrained fills from config.json when not given.
_GEOMETRY_KWARGS = (
    "n_outputs",
    "n_chans",
    "chs_info",
    "n_times",
    "input_window_seconds",
    "sfreq",
)

# Vocabularies and allowed YAML keys for structured model-card training data.
_VALID_TRAINING_STAGES = frozenset(
    {
        "pretraining",
        "finetuning",
        "training",
        "validation",
        "tokenizer",
        "posttraining",
    }
)
_VALID_SPLIT_ROLES = frozenset({"train", "validation", "test", "excluded"})
_TRAINING_ENTRY_KEYS = frozenset({"id", "stage", "subjects", "sessions", "split_role"})
_TRAINING_DATA_MARKER = "<!-- braindecode:training-data -->"
_TRAINING_DATA_SECTION_RE = re.compile(
    r"<!-- braindecode:training-data -->"
    r"(?:\r?\n(?:[ \t]*\r?\n)*#{1,2}[ \t]+(?i:training[ \t]+data)[^\n]*)?"
    r".*?(?=\r?\n#{1,2}\s|\Z)",
    re.DOTALL,
)


def _check_clean_str(name: str, value: Any) -> Optional[str]:
    """Return an error message unless ``value`` is a single-line non-empty stripped str."""
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or "\n" in value
        or "\r" in value
    ):
        return (
            f"{name} must be a non-empty single-line string without "
            f"leading/trailing whitespace; got {value!r}."
        )
    return None


def _parse_subset_spec(
    name: str, value: Any
) -> tuple[Optional[Union[str, tuple[str, ...]]], Optional[str]]:
    """Validate and normalize an optional subject or session subset specifier."""
    if value is None:
        return None, None
    if isinstance(value, str):
        err = _check_clean_str(name, value)
        return (None, err) if err is not None else (value, None)
    if isinstance(value, Sequence) and not isinstance(
        value, (bytes, bytearray, Mapping)
    ):
        items = tuple(value)
        if not items:
            return (
                None,
                f"{name} must be a non-empty sequence of strings; got empty sequence.",
            )
        for item in items:
            err = _check_clean_str(f"{name} entries", item)
            if err is not None:
                return None, err
        return items, None
    return (
        None,
        f"{name} must be a string, sequence of strings, or None; got {value!r}.",
    )


def _card_mapping(card_data: Any) -> tuple[Optional[Mapping[str, Any]], Optional[str]]:
    """Return a plain mapping view of a ``ModelCardData`` or dict-like object."""
    if isinstance(card_data, Mapping):
        return card_data, None
    to_dict = getattr(card_data, "to_dict", None)
    if callable(to_dict):
        data = to_dict()
        if isinstance(data, Mapping):
            return data, None
    return (
        None,
        f"card_data must be a ModelCardData or mapping; got {type(card_data).__name__}.",
    )


def _parse_entry_values(
    id_val: Any,
    stage: Any,
    subjects: Any,
    sessions: Any,
    split_role: Any,
) -> tuple[
    Optional[Union[str, tuple[str, ...]]],
    Optional[Union[str, tuple[str, ...]]],
    Optional[str],
]:
    """Validate fields of a ``TrainingDataEntry`` without raising."""
    err = _check_clean_str("id", id_val)
    if err is not None:
        return None, None, err
    if id_val.startswith("private:"):
        suffix = id_val.removeprefix("private:")
        if not suffix or suffix != suffix.strip():
            return (
                None,
                None,
                "private dataset id must have a non-empty name after "
                f"'private:'; got {id_val!r}.",
            )
    if not isinstance(stage, str) or stage not in _VALID_TRAINING_STAGES:
        return (
            None,
            None,
            f"stage must be one of {sorted(_VALID_TRAINING_STAGES)}; got {stage!r}.",
        )
    if split_role is not None and (
        not isinstance(split_role, str) or split_role not in _VALID_SPLIT_ROLES
    ):
        return (
            None,
            None,
            f"split_role must be one of {sorted(_VALID_SPLIT_ROLES)} or None; "
            f"got {split_role!r}.",
        )
    norm_subj, err = _parse_subset_spec("subjects", subjects)
    if err is not None:
        return None, None, err
    norm_sess, err = _parse_subset_spec("sessions", sessions)
    if err is not None:
        return None, None, err
    return norm_subj, norm_sess, None


def _parse_entry_dict(data: Any) -> tuple[Optional[TrainingDataEntry], Optional[str]]:
    """Parse and validate a raw ``training_data`` entry without raising."""
    if isinstance(data, TrainingDataEntry):
        return data, None
    if not isinstance(data, Mapping):
        return (
            None,
            f"training_data entry must be a mapping; got {type(data).__name__}.",
        )
    unknown = sorted(set(data) - _TRAINING_ENTRY_KEYS, key=repr)
    if unknown:
        return (
            None,
            f"training_data entry has unknown field(s) {unknown}; "
            f"allowed fields are {sorted(_TRAINING_ENTRY_KEYS)}.",
        )
    for required in ("id", "stage"):
        if required not in data:
            return (
                None,
                f"training_data entry is missing required field {required!r}.",
            )
    norm_subj, norm_sess, err = _parse_entry_values(
        data["id"],
        data["stage"],
        data.get("subjects"),
        data.get("sessions"),
        data.get("split_role"),
    )
    if err is not None:
        return None, err
    return (
        TrainingDataEntry(
            id=data["id"],
            stage=data["stage"],
            subjects=norm_subj,
            sessions=norm_sess,
            split_role=data.get("split_role"),
        ),
        None,
    )


def _parse_card_training_data(
    card_data: Any,
) -> tuple[Optional[TrainingDataBlock], Optional[str]]:
    """Parse a ``TrainingDataBlock`` from card metadata without raising."""
    if card_data is None:
        return None, None
    mapping, err = _card_mapping(card_data)
    if err is not None or mapping is None:
        return None, err
    raw_entries = mapping.get("training_data")
    raw_complete = mapping.get("training_data_complete")
    if raw_entries is None and raw_complete is None:
        return None, None
    if raw_entries is None:
        return None, "training_data_complete requires a non-empty training_data list."
    if not isinstance(raw_entries, Sequence) or isinstance(
        raw_entries, (str, bytes, bytearray, Mapping)
    ):
        return (
            None,
            "training_data must be a sequence of entries; "
            f"got {type(raw_entries).__name__}.",
        )
    if len(raw_entries) == 0:
        return (
            None,
            "entries must be a non-empty sequence of TrainingDataEntry; "
            "got empty sequence.",
        )
    if raw_complete is not None and not isinstance(raw_complete, bool):
        return None, f"complete must be a bool or None; got {raw_complete!r}."
    parsed: list[TrainingDataEntry] = []
    for item in raw_entries:
        entry, err = _parse_entry_dict(item)
        if err is not None or entry is None:
            return None, err
        parsed.append(entry)
    return TrainingDataBlock(entries=tuple(parsed), complete=raw_complete), None


def _escape_md_cell(text: str) -> str:
    """Escape pipe and backtick characters in plain markdown table cells."""
    return text.replace("|", r"\|").replace("`", r"\`")


def _md_code_span(text: str) -> str:
    """Format ``text`` as a pipe-safe CommonMark inline code span."""
    escaped = text.replace("|", r"\|")
    if "`" not in escaped:
        return f"`{escaped}`"
    longest = max(len(run) for run in re.findall(r"`+", escaped))
    fence = "`" * (longest + 1)
    pad = " " if escaped.startswith("`") or escaped.endswith("`") else ""
    return f"{fence}{pad}{escaped}{pad}{fence}"


def _upsert_training_data_section(text: str, section: str) -> str:
    """Replace an existing marked training-data section or append a new one."""
    match = _TRAINING_DATA_SECTION_RE.search(text)
    if match is None:
        return f"{text.rstrip()}\n\n{section}\n"
    before = text[: match.start()].rstrip()
    after = text[match.end() :].strip("\r\n")
    parts = [part for part in (before, section, after) if part]
    return "\n\n".join(parts) + "\n"


@dataclass(frozen=True)
class TrainingDataEntry:
    """One structured training-data declaration on a Hugging Face model card.

    Parameters
    ----------
    id : str
        Dataset identifier in the same id space as the card's ``datasets:``
        field (e.g., ``"nm000338"``, ``"BNCI2014_001"``, ``"org/dataset"``),
        or ``"private:<name>"`` for an undisclosed corpus.
    stage : str
        Training stage: one of ``"pretraining"``, ``"finetuning"``,
        ``"training"``, ``"validation"``, ``"tokenizer"``, or
        ``"posttraining"``.
    subjects : str or tuple of str or None, default=None
        Optional subject subset (e.g., range ``"1-40"`` or explicit subject
        ids). Numeric ids in YAML must be quoted strings (e.g., ``"1-40"`` or
        ``["1", "2"]``). ``None`` means all subjects.
    sessions : str or tuple of str or None, default=None
        Optional session subset (e.g., ``"train"`` or explicit session ids).
        Numeric ids in YAML must be quoted strings. ``None`` means all
        sessions.
    split_role : str or None, default=None
        Optional split role: ``"train"``, ``"validation"``, ``"test"``, or
        ``"excluded"``.
    """

    id: str
    stage: str
    subjects: Optional[Union[str, tuple[str, ...]]] = None
    sessions: Optional[Union[str, tuple[str, ...]]] = None
    split_role: Optional[str] = None

    def __post_init__(self) -> None:
        norm_subj, norm_sess, err = _parse_entry_values(
            self.id, self.stage, self.subjects, self.sessions, self.split_role
        )
        if err is not None:
            raise ValueError(err)
        object.__setattr__(self, "subjects", norm_subj)
        object.__setattr__(self, "sessions", norm_sess)

    @property
    def is_private(self) -> bool:
        """Whether this entry denotes an undisclosed ``private:<name>`` corpus."""
        return self.id.startswith("private:")

    def to_dict(self) -> dict[str, Any]:
        """Return a YAML-serializable dict for model-card frontmatter."""
        out: dict[str, Any] = {"id": self.id, "stage": self.stage}
        if self.subjects is not None:
            out["subjects"] = (
                list(self.subjects)
                if isinstance(self.subjects, tuple)
                else self.subjects
            )
        if self.sessions is not None:
            out["sessions"] = (
                list(self.sessions)
                if isinstance(self.sessions, tuple)
                else self.sessions
            )
        if self.split_role is not None:
            out["split_role"] = self.split_role
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainingDataEntry:
        """Parse and validate a single ``training_data`` YAML entry."""
        if not isinstance(data, Mapping):
            raise ValueError(
                f"training_data entry must be a mapping; got {type(data).__name__}."
            )
        entry, err = _parse_entry_dict(data)
        if err is not None or entry is None:
            raise ValueError(err)
        return entry


@dataclass(frozen=True)
class TrainingDataBlock:
    """Structured ``training_data`` frontmatter block on a Hugging Face model card.

    Parameters
    ----------
    entries : tuple of TrainingDataEntry
        Non-empty sequence of :class:`TrainingDataEntry` records.
    complete : bool or None, default=None
        Maps to ``training_data_complete`` in YAML frontmatter. ``True`` when
        the list is complete, ``False`` when known partial, or ``None`` when
        omitted.
    """

    entries: tuple[TrainingDataEntry, ...]
    complete: Optional[bool] = None

    def __post_init__(self) -> None:
        if not isinstance(self.entries, Sequence) or isinstance(
            self.entries, (str, bytes, bytearray, Mapping)
        ):
            raise ValueError(
                "entries must be a non-empty sequence of TrainingDataEntry; "
                f"got {type(self.entries).__name__}."
            )
        items = tuple(self.entries)
        if not items:
            raise ValueError(
                "entries must be a non-empty sequence of TrainingDataEntry; "
                "got empty sequence."
            )
        for item in items:
            if not isinstance(item, TrainingDataEntry):
                raise ValueError(
                    "every item in entries must be a TrainingDataEntry; "
                    f"got {type(item).__name__}."
                )
        if self.complete is not None and not isinstance(self.complete, bool):
            raise ValueError(f"complete must be a bool or None; got {self.complete!r}.")
        object.__setattr__(self, "entries", items)

    def to_card_dict(self) -> dict[str, Any]:
        """Return YAML frontmatter keys for ``ModelCardData``."""
        out: dict[str, Any] = {}
        if self.complete is not None:
            out["training_data_complete"] = self.complete
        out["training_data"] = [entry.to_dict() for entry in self.entries]
        return out

    def to_markdown(self) -> str:
        """Render the human-readable ``## Training data`` markdown section."""
        lines = [
            _TRAINING_DATA_MARKER,
            "## Training data",
            "",
            "| Dataset | Stage | Split role | Subset |",
            "| --- | --- | --- | --- |",
        ]
        for entry in self.entries:
            parts = []
            if entry.subjects is not None:
                val = (
                    entry.subjects
                    if isinstance(entry.subjects, str)
                    else ", ".join(entry.subjects)
                )
                parts.append(f"subjects: {val}")
            if entry.sessions is not None:
                val = (
                    entry.sessions
                    if isinstance(entry.sessions, str)
                    else ", ".join(entry.sessions)
                )
                parts.append(f"sessions: {val}")
            subset = _escape_md_cell("; ".join(parts)) if parts else "—"
            role = entry.split_role or "—"
            lines.append(
                f"| {_md_code_span(entry.id)} | {entry.stage} | {role} | {subset} |"
            )
        if self.complete is False:
            lines.extend(
                [
                    "",
                    "**Incomplete list.** Additional undisclosed or unlisted "
                    "training data was used.",
                ]
            )
        return "\n".join(lines)

    @classmethod
    def from_card_data(cls, card_data: Any) -> Optional[TrainingDataBlock]:
        """Parse a :class:`TrainingDataBlock` from model-card metadata, or ``None``."""
        block, err = _parse_card_training_data(card_data)
        if err is not None:
            raise ValueError(err)
        return block


def validate_training_data(
    card_data: Any,
    *,
    require_block: bool = False,
) -> Optional[TrainingDataBlock]:
    """Validate structured training-data metadata and agreement with ``datasets:``.

    Checks that the ``training_data`` and ``training_data_complete`` frontmatter
    fields conform to :class:`TrainingDataBlock` and that every non-private,
    non-excluded dataset id matches ``card_data.datasets`` with no drift.

    Parameters
    ----------
    card_data : huggingface_hub.ModelCardData or Mapping or None
        Model card metadata to validate.
    require_block : bool, default=False
        When ``True``, raise :class:`ValueError` if no ``training_data`` block
        is present (for cards that ship weights). When ``False``, cards without
        a block return ``None``.

    Returns
    -------
    TrainingDataBlock or None
        The validated block, or ``None`` when absent and ``require_block=False``.

    Raises
    ------
    ValueError
        If the block is invalid, missing when required, or disagrees with
        ``datasets:``.
    """
    if not isinstance(require_block, bool):
        raise ValueError(f"require_block must be a bool; got {require_block!r}.")
    if card_data is None:
        if require_block:
            raise ValueError("Model card is missing required 'training_data' block.")
        return None
    mapping, err = _card_mapping(card_data)
    if err is not None or mapping is None:
        raise ValueError(err)
    block = TrainingDataBlock.from_card_data(mapping)
    if block is None:
        if require_block:
            raise ValueError("Model card is missing required 'training_data' block.")
        return None

    raw_datasets = mapping.get("datasets")
    if raw_datasets is None:
        declared_datasets: set[str] = set()
    elif isinstance(raw_datasets, str):
        err = _check_clean_str("card_data.datasets", raw_datasets)
        if err is not None:
            raise ValueError(err)
        declared_datasets = {raw_datasets}
    elif isinstance(raw_datasets, Sequence) and not isinstance(
        raw_datasets, (bytes, bytearray, Mapping)
    ):
        for item in raw_datasets:
            err = _check_clean_str("card_data.datasets entries", item)
            if err is not None:
                raise ValueError(err)
        declared_datasets = set(raw_datasets)
    else:
        raise ValueError(
            "card_data.datasets must be a string, sequence of strings, or None; "
            f"got {type(raw_datasets).__name__}."
        )

    private_in_datasets = sorted(
        d for d in declared_datasets if d.startswith("private:")
    )
    if private_in_datasets:
        raise ValueError(
            "Private corpora must not appear in card_data.datasets: "
            f"{private_in_datasets}."
        )
    used_public_ids = {
        e.id for e in block.entries if not e.is_private and e.split_role != "excluded"
    }
    only_excluded_ids = {
        e.id for e in block.entries if not e.is_private and e.split_role == "excluded"
    } - used_public_ids
    excluded_in_datasets = sorted(declared_datasets & only_excluded_ids)
    if excluded_in_datasets:
        raise ValueError(
            "Excluded datasets must not appear in card_data.datasets: "
            f"{excluded_in_datasets}."
        )
    missing_from_datasets = sorted(used_public_ids - declared_datasets)
    if missing_from_datasets:
        raise ValueError(
            "training_data entries missing from card_data.datasets: "
            f"{missing_from_datasets}."
        )
    extra_in_datasets = sorted(declared_datasets - used_public_ids)
    if extra_in_datasets:
        raise ValueError(
            "card_data.datasets entries missing from training_data: "
            f"{extra_in_datasets}."
        )
    return block


class _LazyHubBase:
    """Placeholder base swapped to ``PyTorchModelHubMixin`` on first Hub call."""


def _init_hub_subclass(hf_hub, cls: type) -> None:
    """Initialize ``PyTorchModelHubMixin`` metadata on ``cls`` and its subclasses."""
    if "_hub_mixin_meta" in cls.__dict__ and "_hub_mixin_info" not in cls.__dict__:
        hf_hub.PyTorchModelHubMixin.__init_subclass__.__func__(
            cls, **dict(cls._hub_mixin_meta)
        )
    for sub in cls.__subclasses__():
        _init_hub_subclass(hf_hub, sub)


def _ensure_hub(cls: type):
    """Lazily attach ``PyTorchModelHubMixin`` on first Hub use (0 ms cold import)."""
    if _BraindecodeHubMixin.__bases__ != (_LazyHubBase,):
        hf_hub = sys.modules["huggingface_hub"]
        if "_hub_mixin_info" not in cls.__dict__:
            _init_hub_subclass(hf_hub, cls)
        return hf_hub
    import huggingface_hub as hf_hub

    _BraindecodeHubMixin.__bases__ = (hf_hub.PyTorchModelHubMixin,)
    _init_hub_subclass(hf_hub, _BraindecodeHubMixin)
    return hf_hub


def _validate_weights_filename(filename):
    """Accept portable relative weight paths, including nested subfolders."""
    if (
        not isinstance(filename, str)
        or not filename
        or "\x00" in filename
        or "\\" in filename
        or PurePosixPath(filename).is_absolute()
        or PureWindowsPath(filename).drive
        or any(part in ("", ".", "..") for part in filename.split("/"))
    ):
        raise ValueError("filename must be a relative weight path without traversal")


def _load_card_data(pretrained_model_name_or_path, **kwargs):
    """Metadata of a checkpoint's model card (``README.md``), or None.

    The card is read only where it is already on disk, with no network request
    of its own: in the checkpoint folder, or in the local Hugging Face cache
    (``cache_dir`` and ``revision`` as given to ``from_pretrained``). For a Hub
    checkpoint, ``from_pretrained`` downloads ``README.md`` with the weights
    (``huggingface_hub.snapshot_download``), unless ``local_files_only`` or
    ``HF_HUB_OFFLINE`` is set. When the card is not there, the result is None and
    the weights load as usual.
    """
    import huggingface_hub as hf_hub

    local_dir = Path(pretrained_model_name_or_path)
    if local_dir.is_dir():
        card = local_dir / "README.md"
        if not card.is_file():
            return None
    else:
        cached = hf_hub.try_to_load_from_cache(
            str(pretrained_model_name_or_path),
            "README.md",
            cache_dir=kwargs.get("cache_dir"),
            revision=kwargs.get("revision"),
        )
        # A path when cached; None, or a marker for "known absent", otherwise.
        if not isinstance(cached, str):
            return None
        card = Path(cached)
    import yaml

    try:
        return hf_hub.ModelCard.load(card, ignore_metadata_errors=True).data
    except yaml.YAMLError:  # an unparsable YAML header must not block the weights
        return None


def _checkpoint_source(pretrained_model_name_or_path, **kwargs):
    """Repository (or folder) and revision a checkpoint was loaded from.

    The commit is read from the local Hub cache, without network access.
    """
    source = str(pretrained_model_name_or_path)
    if Path(source).is_dir():
        return {"repo_id": source, "local": True}
    import huggingface_hub as hf_hub

    info = {"repo_id": source, "revision": kwargs.get("revision")}
    for filename in (
        kwargs.get("filename") or "model.safetensors",
        "pytorch_model.bin",
        "config.json",
    ):
        cached = hf_hub.try_to_load_from_cache(
            source,
            filename,
            cache_dir=kwargs.get("cache_dir"),
            revision=kwargs.get("revision"),
        )
        if isinstance(cached, str):
            snapshot = Path(cached).parent
            if snapshot.parent.name == "snapshots":
                info["commit"] = snapshot.name
                break
    return info


def _local_weights_path(model_id, filename):
    """Reject local weight paths (including symlinks) outside the model folder."""
    root = Path(model_id).resolve()
    path = (root / filename).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Weights file must resolve inside the model directory")
    return path


def _pretrained_summary(model) -> dict[str, Any]:
    """Display data shared by the text and notebook representations."""
    provenance = model.__dict__.get("_pretrained_provenance", {})
    loaded = provenance.get("loaded", set())
    # Tied parameters may be saved under only one of their names.
    loaded_ids = {
        id(p) for n, p in model.named_parameters(remove_duplicate=False) if n in loaded
    }
    unbuilt = [
        n for n, p in model.named_parameters() if isinstance(p, UninitializedParameter)
    ]
    rows, seen = [], set()
    for name, module in model.named_modules():
        params = [
            (n, p)
            for n, p in module.named_parameters(recurse=False)
            if id(p) not in seen and not isinstance(p, UninitializedParameter)
        ]
        seen.update(id(p) for _, p in params)
        if params:
            total = sum(p.numel() for _, p in params)
            count = sum(p.numel() for _, p in params if id(p) in loaded_ids)
            rows.append(
                (name or type(model).__name__, type(module).__name__, total, count)
            )
    total = sum(row[2] for row in rows)
    count = sum(row[3] for row in rows)
    datasets = getattr(model.card_data, "datasets", None) or []
    if isinstance(datasets, str):
        datasets = [datasets]
    # A malformed or forward-schema card must not break str() or _repr_html_().
    training_data, _ = _parse_card_training_data(model.card_data)
    geometry = {}
    for attr in ("n_chans", "n_times", "sfreq", "n_outputs"):
        val = model._signal_param(attr)
        if val is not None:
            geometry[attr] = val
    if hasattr(model, "channel_layer"):
        channels = model.channel_layer.chs_info
        geometry["n_chans"] = (
            len(channels) if channels is not None else "set at forward"
        )
    return dict(
        source=provenance,
        datasets=datasets,
        training_data=training_data,
        rows=rows,
        unbuilt=unbuilt,
        geometry=geometry,
        total=total,
        loaded=count,
        percent=100.0 if count == total else min(99.9, 100 * count / max(total, 1)),
        new=[name for name, _, n, k in rows if k < n],
    )


def _to_ndarray(val: Any) -> Any:
    return (
        np.asarray(val) if val is not None and not isinstance(val, np.ndarray) else val
    )


@functools.lru_cache(maxsize=1)
def _chs_info_adapter():
    import pydantic

    loc_field = Optional[
        Annotated[
            np.ndarray,
            pydantic.BeforeValidator(_to_ndarray),
            pydantic.PlainSerializer(
                lambda v: v.tolist(), return_type=list[float], when_used="json"
            ),
        ]
    ]
    item_model = pydantic.create_model(
        "_ChsInfoItem",
        __config__=pydantic.ConfigDict(arbitrary_types_allowed=True, extra="ignore"),
        ch_name=(str, ""),
        ch_type=(Optional[str], None),
        kind=(Optional[Union[str, int]], None),
        coil_type=(Optional[Union[str, int]], None),
        unit=(Optional[Union[str, int]], None),
        coord_frame=(Optional[Union[str, int]], None),
        cal=(Optional[float], None),
        range=(Optional[float], None),
        loc=(loc_field, None),
    )
    return pydantic.TypeAdapter(list[item_model])


def _serialize_chs_info(chs_info):
    """Serialize MNE channel info (``info["chs"]``) to JSON-compatible dicts."""
    if chs_info is None:
        return None
    adapter = _chs_info_adapter()
    return adapter.dump_python(
        adapter.validate_python(chs_info), mode="json", exclude_none=True
    )


def _deserialize_chs_info(chs_info_dict):
    """Deserialize JSON channel dicts back to MNE-compatible format."""
    if chs_info_dict is None:
        return None
    adapter = _chs_info_adapter()
    return adapter.dump_python(
        adapter.validate_python(chs_info_dict), mode="python", exclude_none=True
    )


def _warn_if_unloaded(cls, model, provenance):
    params = list(model.named_parameters(remove_duplicate=False))
    loaded = provenance.get("loaded") or set()
    # Tied parameters may be saved under only one of their names.
    loaded_ids = {id(p) for n, p in params if n in loaded}
    # A new head is initialised here: only the rest must load.
    body = [n for n, _ in params if not n.startswith("final_layer.")]
    unloaded = [
        n
        for n, p in params
        if id(p) not in loaded_ids and not n.startswith("final_layer.")
    ]
    # Most of the body unloaded: the checkpoint is in another format.
    # A few fresh layers (Labram's fc_norm, CORTEG's channel_adapter)
    # are by design and stay silent.
    if 2 * len(unloaded) > len(body):
        more = ", ..." if len(unloaded) > 10 else ""
        warnings.warn(
            f"{len(unloaded)} of {len(params)} parameters of "
            f"{cls.__name__} were not loaded from "
            f"{provenance['repo_id']} (the checkpoint keys do not "
            f"match the model): {', '.join(unloaded[:10])}{more}",
            UserWarning,
            stacklevel=2,
        )


class _BraindecodeHubMixin(_LazyHubBase):
    """Lazy Hugging Face Hub serialization and safetensors mixin."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        license = kwargs.pop("license", "bsd-3-clause")
        base_tags = ["braindecode", cls.__name__]
        tags = list(kwargs.pop("tags", None) or [])
        for tag in base_tags:
            if tag not in tags:
                tags.append(tag)
        coders = dict(kwargs.pop("coders", None) or {})
        coders.setdefault(
            type,
            (
                lambda t: f"{t.__module__}.{t.__qualname__}",
                resolve_config_type,
            ),
        )
        meta = dict(
            tags=tags,
            docs_url=kwargs.pop(
                "docs_url",
                f"https://braindecode.org/stable/generated/braindecode.models.{cls.__name__}.html",
            ),
            repo_url=kwargs.pop("repo_url", "https://braindecode.org"),
            library_name=kwargs.pop("library_name", "braindecode"),
            license=license,
            coders=coders,
            **kwargs,
        )
        cls._hub_mixin_meta = meta
        cls._hub_mixin_coders = coders
        bound = _BraindecodeHubMixin.__bases__ != (_LazyHubBase,)
        super().__init_subclass__(**(meta if bound else {}))

    def save_pretrained(self, *args: Any, **kwargs: Any) -> Optional[str]:
        _ensure_hub(type(self))
        return super().save_pretrained(*args, **kwargs)

    def push_to_hub(self, *args: Any, **kwargs: Any) -> str:
        _ensure_hub(type(self))
        return super().push_to_hub(*args, **kwargs)

    def _save_pretrained(self, save_directory):
        """Save ``config.json`` and ``model.safetensors`` (falling back to ``pytorch_model.bin`` only for partial shared views)."""
        _ensure_hub(type(self))
        save_directory = Path(save_directory)

        config = build_model_config(self)
        config["braindecode_version"] = __version__
        with open(save_directory / "config.json", "w") as f:
            json.dump(config, f, indent=2)

        from safetensors.torch import _find_shared_tensors, _is_complete

        state_dict = self.state_dict()
        incomplete = next(
            (
                shared
                for shared in _find_shared_tensors(state_dict)
                if not any(_is_complete(state_dict[name]) for name in shared)
            ),
            None,
        )
        if incomplete is not None:
            # Fall back to pytorch_model.bin, and drop the model.safetensors of a
            # previous save, which would be loaded in its place.
            (save_directory / "model.safetensors").unlink(missing_ok=True)
            torch.save(state_dict, save_directory / "pytorch_model.bin")
            warnings.warn(
                "Could not save model in safetensors format: "
                "found shared tensors with no complete storage amongst "
                f"{sorted(incomplete)}. "
                "Model weights saved in pytorch_model.bin instead.",
                stacklevel=2,
            )
            return

        (save_directory / "pytorch_model.bin").unlink(missing_ok=True)
        super()._save_pretrained(save_directory)

    @classmethod
    def _decode_arg(cls, expected_type, value):
        # Hub eagerly decodes plain/optional type fields before overrides.
        # Defer only our default decoder to the effective-kwargs resolver;
        # explicitly registered application coders retain Hub's behavior.
        if (
            expected_type in (type, Optional[type])
            and next(
                decoder
                for coder_type, (_, decoder) in cls._hub_mixin_coders.items()
                if issubclass(type, coder_type)
            )
            is resolve_config_type
        ):
            return value
        _ensure_hub(cls)
        return super()._decode_arg(expected_type, value)

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Self:
        _ensure_hub(cls)
        if kwargs.get("filename") is not None:
            _validate_weights_filename(kwargs["filename"])
        # The Hub mixin fills only the __init__ args whose keys are absent,
        # so drop explicit Nones (e.g. forwarded by a wrapper) to let the
        # saved values fill them. Then pin the derived geometry arg so it
        # cannot clash with the caller's one (e.g. caller chs_info vs saved
        # n_chans) in __init__'s checks.
        for key in _GEOMETRY_KWARGS:
            if key in kwargs and kwargs[key] is None:
                del kwargs[key]
        if "chs_info" in kwargs:
            kwargs.setdefault("n_chans", len(kwargs["chs_info"]))
        elif "n_chans" in kwargs:
            kwargs.setdefault("chs_info", None)
        if "input_window_seconds" in kwargs:
            # Keep a new duration from clashing with the saved n_times (or the
            # saved sfreq, when the caller gives n_times); _from_pretrained
            # completes the window from what the save holds.
            kwargs.setdefault("sfreq" if "n_times" in kwargs else "n_times", None)
        elif "n_times" in kwargs or "sfreq" in kwargs:
            kwargs.setdefault("input_window_seconds", None)
        token = _RECORD_LOADED_KEYS.set(True)
        try:
            model = super().from_pretrained(*args, **kwargs)
        finally:
            _RECORD_LOADED_KEYS.reset(token)
        if isinstance(model, torch.nn.Module):
            provenance = model.__dict__.setdefault("_pretrained_provenance", {})
            provenance.update(_checkpoint_source(*args, **kwargs))
            if not model.__dict__.get("_missing_encoder_keys"):
                _warn_if_unloaded(cls, model, provenance)
        card_data = _load_card_data(*args, **kwargs)
        if card_data is not None:
            model.card_data = card_data
            if card_data.datasets:
                log.info(
                    "%s weights were trained on (model card): %s",
                    cls.__name__,
                    card_data.datasets,
                )
        return model

    @classmethod
    def _load_supplementary_safetensors(
        cls,
        model,
        source,
        keys,
        *,
        revision=None,
        cache_dir=None,
        local_files_only=False,
        token=None,
    ):
        hf_hub = _ensure_hub(cls)
        from safetensors.torch import load_file

        source = str(source)
        if Path(source).is_dir():
            path = _local_weights_path(source, "model.safetensors")
        else:
            path = hf_hub.hf_hub_download(
                source,
                "model.safetensors",
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                token=token,
            )
        state_dict = load_file(path)
        to_load = {k: state_dict[k] for k in keys if k in state_dict}
        rec_token = _RECORD_LOADED_KEYS.set(True)
        try:
            model.load_state_dict(to_load, strict=False)
        finally:
            _RECORD_LOADED_KEYS.reset(rec_token)
        provenance = model.__dict__.setdefault("_pretrained_provenance", {})
        supplementary = {
            **_checkpoint_source(source, revision=revision, cache_dir=cache_dir),
            "loaded": set(to_load),
        }
        snapshot = Path(path).parent
        if not supplementary.get("local") and snapshot.parent.name == "snapshots":
            supplementary["commit"] = snapshot.name
        provenance["supplementary"] = supplementary
        _warn_if_unloaded(cls, model, provenance)
        return model

    def generate_model_card(
        self, *args: Any, **kwargs: Any
    ) -> huggingface_hub.ModelCard:
        _ensure_hub(type(self))
        has_block_arg = "training_data" in kwargs or "training_data_complete" in kwargs
        raw_training_data = kwargs.pop("training_data", None)
        raw_complete = kwargs.pop("training_data_complete", None)
        block: Optional[TrainingDataBlock] = None
        if has_block_arg:
            if raw_complete is not None and not isinstance(raw_complete, bool):
                raise ValueError(
                    f"complete must be a bool or None; got {raw_complete!r}."
                )
            if isinstance(raw_training_data, TrainingDataBlock):
                if (
                    raw_complete is not None
                    and raw_training_data.complete is not None
                    and raw_complete != raw_training_data.complete
                ):
                    raise ValueError(
                        "training_data_complete conflicts with "
                        f"TrainingDataBlock.complete ({raw_complete!r} != "
                        f"{raw_training_data.complete!r})."
                    )
                block = (
                    TrainingDataBlock(
                        entries=raw_training_data.entries,
                        complete=raw_complete,
                    )
                    if raw_complete is not None
                    else raw_training_data
                )
            else:
                block = TrainingDataBlock.from_card_data(
                    {
                        "training_data": raw_training_data,
                        "training_data_complete": raw_complete,
                    }
                )
        # ``model_card_kwargs`` only fill the card's Jinja template; also
        # write these fields to its YAML header so the Hub indexes them.
        card = super().generate_model_card(*args, **kwargs)
        for key in ("datasets", "base_model"):
            if key in kwargs:
                setattr(card.data, key, kwargs[key])
        if block is not None:
            for key, value in block.to_card_dict().items():
                card.data[key] = value
            if "datasets" not in kwargs or kwargs["datasets"] is None:
                derived = list(
                    dict.fromkeys(
                        e.id
                        for e in block.entries
                        if not e.is_private and e.split_role != "excluded"
                    )
                )
                if derived:
                    card.data.datasets = derived
            validate_training_data(card.data, require_block=True)
            card.text = _upsert_training_data_section(card.text, block.to_markdown())
        return card

    @classmethod
    def _load_as_safetensor(cls, model, model_file, map_location, strict):
        _ensure_hub(cls)
        if not any(isinstance(p, UninitializedParameter) for p in model.parameters()):
            return super()._load_as_safetensor(model, model_file, map_location, strict)
        # safetensors' load_model reads the storage of every parameter, and a
        # lazy one (a LazyLinear head, GCNsNet's graph layers) has none until
        # its first forward; load_state_dict gives it the checkpoint's shape.
        from safetensors.torch import load_file

        state_dict = load_file(model_file, device=map_location)
        model.load_state_dict(state_dict, strict=False)
        if strict:
            if any(isinstance(p, UninitializedParameter) for p in model.parameters()):
                model.load_state_dict(state_dict, strict=True)
            else:
                return super()._load_as_safetensor(
                    model, model_file, map_location, strict
                )
        return model

    @classmethod
    def _from_pretrained(
        cls,
        *,
        model_id: str,
        revision: Optional[str],
        cache_dir: Optional[Union[str, Path]],
        force_download: bool,
        local_files_only: bool,
        token: Union[str, bool, None],
        map_location: str = "cpu",
        strict: bool = False,
        config: Optional[dict] = None,
        **model_kwargs,
    ):
        hf_hub = _ensure_hub(cls)
        if (
            config is not None
            and "config" in cls._hub_mixin_init_parameters
            and "config" not in model_kwargs
        ):
            model_kwargs["config"] = config
        model_kwargs.pop("braindecode_version", None)
        adaptation = model_kwargs.pop("input_adaptation", None)
        filename = model_kwargs.pop("filename", None)
        if filename is None and config is not None:
            filename = config.get("filename")
        if filename is not None:
            _validate_weights_filename(filename)
        # The Hub mixin passes only the keys of config.json (plus the
        # caller's), so a missing key means a pre-on_non_divisible save.
        if config is not None:
            cls._fill_legacy_defaults(config)
            for key, val in config.items():
                if key in cls._hub_mixin_init_parameters and key not in model_kwargs:
                    model_kwargs[key] = val
        cls._fill_legacy_defaults(model_kwargs)
        resolve_type_kwargs(cls, model_kwargs)

        # The Hub mixin read config.json (local or Hub) and passed it as
        # ``config``: it gives n_outputs (to detect a head swap) and the
        # saved time geometry.
        is_local = Path(model_id).is_dir()
        saved_config = config or {}
        adaptation = adaptation or saved_config.get("input_adaptation")

        # A save spells its window with any two of these three quantities.
        # When only one is known, complete the pair from the save, preferring
        # its sample count.
        time_keys = ("n_times", "sfreq", "input_window_seconds")
        if sum(model_kwargs.get(k) is not None for k in time_keys) == 1:
            samples, rate, duration = (saved_config.get(k) for k in time_keys)
            if duration:
                if samples is None and rate is not None:
                    samples = round(duration * rate)
                elif rate is None and samples is not None:
                    rate = samples / duration
            for key, value in zip(time_keys, (samples, rate, duration)):
                if model_kwargs.get(key) is None and value is not None:
                    model_kwargs[key] = value
                    break

        saved_n_outputs = saved_config.get("n_outputs")
        requested_n_outputs = model_kwargs.get("n_outputs")

        # If the user requests different n_outputs, load with the
        # saved value first (so weights match), then swap the head.
        if (
            saved_n_outputs is not None
            and requested_n_outputs is not None
            and requested_n_outputs != saved_n_outputs
        ):
            model_kwargs["n_outputs"] = saved_n_outputs

        # The parent loads only model.safetensors from a local directory; use
        # the pytorch_model.bin that save_pretrained writes when there is none.
        if filename is None and is_local:
            preferred = _local_weights_path(model_id, "model.safetensors")
            if (
                not preferred.exists()
                and (Path(model_id) / "pytorch_model.bin").is_file()
            ):
                filename = "pytorch_model.bin"

        # Bring the model card next to the weights. A repo without README.md
        # matches no file: nothing is downloaded and nothing is raised. The card
        # is metadata only, so a failed download (network down, rate limit)
        # warns and the weights load anyway; a missing repo or revision is
        # raised again by the weight download right below.
        if (
            not is_local
            and not local_files_only
            and not hf_hub.constants.HF_HUB_OFFLINE
        ):
            try:
                hf_hub.snapshot_download(
                    model_id,
                    allow_patterns=["README.md"],
                    revision=revision,
                    cache_dir=cache_dir,
                    token=token,
                    force_download=force_download,
                )
            except OSError as exc:
                warnings.warn(
                    f"Could not download the model card of {model_id} "
                    f"({exc}); loading the weights without it, so "
                    "model.card_data stays None.",
                    UserWarning,
                    stacklevel=2,
                )

        if filename is None:
            model = super()._from_pretrained(  # type: ignore
                model_id=model_id,
                revision=revision,
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
                map_location=map_location,
                strict=strict,
                **model_kwargs,
            )
        else:
            # Hub <1.0 forwards these download options to _from_pretrained.
            # They are not constructor kwargs; only pass them to versions
            # of hf_hub_download that supplied them in the first place.
            download_kwargs = {
                key: model_kwargs.pop(key)
                for key in ("proxies", "resume_download")
                if key in model_kwargs
            }
            if is_local:
                model_file = str(_local_weights_path(model_id, filename))
            else:
                model_file = hf_hub.hf_hub_download(
                    repo_id=model_id,
                    filename=filename,
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    token=token,
                    local_files_only=local_files_only,
                    **download_kwargs,
                )
            # save_pretrained falls back to a pickle when safetensors fails.
            is_pickle = is_local and filename == "pytorch_model.bin"
            load = cls._load_as_pickle if is_pickle else cls._load_as_safetensor
            model = load(cls(**model_kwargs), model_file, map_location, strict)

        if (
            saved_n_outputs is not None
            and requested_n_outputs is not None
            and requested_n_outputs != saved_n_outputs
        ):
            try:
                model.reset_head(requested_n_outputs)
            except NotImplementedError:
                raise ValueError(
                    f"{type(model).__name__} does not support changing "
                    f"n_outputs after loading. Saved model has "
                    f"n_outputs={saved_n_outputs}, but "
                    f"n_outputs={requested_n_outputs} was requested."
                ) from None

        return model.adapt_input(**adaptation) if adaptation else model
