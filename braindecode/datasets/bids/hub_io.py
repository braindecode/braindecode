# mypy: ignore-errors
"""
Low-level Zarr I/O helpers for Hub integration.

These functions keep the Zarr serialization details isolated from hub.py.
"""

from __future__ import annotations

from datetime import datetime
from numbers import Real
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.utils import _soft_import


def _get_zarr():
    if "zarr" in globals():
        return globals()["zarr"]
    return _soft_import("zarr", purpose="hugging face integration", strict=False)


def __getattr__(name: str):
    if name == "zarr":
        return _get_zarr()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _is_non_bool_real(value):
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (Real, np.integer, np.floating)
    )


def _prepare_info_for_json(obj, path="info", *, _in_numeric_sequence=False):
    """Normalize an MNE Info value to strict JSON without losing sequence NaNs."""
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()

    if isinstance(obj, dict):
        return {
            key: _prepare_info_for_json(value, f"{path}.{key}")
            for key, value in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        values = list(obj)
        has_none = any(value is None for value in values)
        has_number = any(_is_non_bool_real(value) for value in values)
        all_none = bool(values) and all(value is None for value in values)
        if all_none or (has_none and has_number):
            raise ValueError(
                f"{path} is ambiguous: numeric sequences cannot contain JSON null"
            )

        is_numeric_sequence = bool(values) and all(
            _is_non_bool_real(value) for value in values
        )
        return [
            _prepare_info_for_json(
                value,
                f"{path}[{index}]",
                _in_numeric_sequence=is_numeric_sequence,
            )
            for index, value in enumerate(values)
        ]

    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if _is_non_bool_real(obj):
        value = float(obj)
        if np.isnan(value):
            if _in_numeric_sequence:
                return None
            raise ValueError(f"{path} contains unsupported NaN")
        if np.isposinf(value):
            raise ValueError(f"{path} contains positive infinity")
        if np.isneginf(value):
            raise ValueError(f"{path} contains negative infinity")
        return value
    if obj is None or isinstance(obj, str):
        return obj
    raise ValueError(f"{path} contains a non-JSON-serializable value")


def _restore_nan_from_json(obj):
    """Restore NaN values from None in JSON-loaded attributes.

    JSON null is reserved for NaN only in non-boolean numeric sequences.
    All-null lists are therefore the representation of validated all-NaN
    sequences, while ordinary null values elsewhere remain unchanged.
    """
    if isinstance(obj, dict):
        return {k: _restore_nan_from_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        if len(obj) > 0 and all(
            value is None or _is_non_bool_real(value) for value in obj
        ):
            return [np.nan if x is None else x for x in obj]
        return [_restore_nan_from_json(v) for v in obj]
    return obj


def _annotations_to_json(annotations):
    """Return the annotations of a recording as JSON.

    Steps:

    1. ``onset``, ``duration`` and ``description``: one list entry per
       annotation, shape (n_annotations,), with onsets and durations in seconds.
    2. ``ch_names``: the channel names of each annotation, shape
       (n_annotations, n_names), empty for an annotation on every channel.
    3. ``orig_time``: the time the onsets are counted from, as an ISO string, or
       None for onsets on the acquisition clock of an undated recording.
    """
    orig_time = annotations.orig_time
    return {
        "onset": annotations.onset.tolist(),
        "duration": annotations.duration.tolist(),
        "description": annotations.description.tolist(),
        "ch_names": [list(names) for names in annotations.ch_names],
        "orig_time": None if orig_time is None else orig_time.isoformat(),
    }


def _save_windows_to_zarr(grp, epochs, compressor):
    """Save the windows of an :class:`mne.Epochs` to Zarr group.

    Uses 1 window per chunk so the one-time decompression to memmap
    (on lazy load) stays fast per recording.

    Steps:

    1. ``data``: the windows as float32, shape (n_windows, n_channels, n_times).
    2. ``metadata.tsv``: the window metadata, one row per window.
    3. ``events``: the events of the epochs, shape (n_windows, 3), on the sample
       clock of the recording. The ``mne`` attribute holds their ``event_id`` and
       ``tmin``.
    """
    data_array = epochs.get_data().astype(np.float32)
    compressors_list = [compressor] if compressor is not None else None

    # 1 window per chunk: aligned with __getitem__(index) access pattern.
    # Each chunk is (1, n_ch, n_t) — typically 50-300 KB, fast to decompress.
    n_windows_per_chunk = 1

    grp.create_array(
        "data",
        data=data_array,
        chunks=(
            n_windows_per_chunk,
            data_array.shape[1],
            data_array.shape[2],
        ),
        compressors=compressors_list,
    )

    store_path = getattr(grp.store, "path", getattr(grp.store, "root", None))
    metadata_path = Path(store_path) / grp.path / "metadata.tsv"
    epochs.metadata.to_csv(metadata_path, sep="\t", index=True)

    # events: (n_windows, 3), kept so that each window keeps its sample position
    grp.create_array("events", data=epochs.events)
    # event_id maps the event names to the codes of events; tmin is the time of
    # the first sample of a window relative to its event, in seconds
    grp.attrs["mne"] = {
        "event_id": {name: int(code) for name, code in epochs.event_id.items()},
        "tmin": float(epochs.tmin),
    }


def _save_eegwindows_to_zarr(
    grp, raw, metadata, targets_from, last_target_only, compressor, chunk_size
):
    """Save EEG continuous raw data and the window metadata to Zarr group.

    Steps:

    1. The continuous recording, with its first sample and annotations, as in
       :func:`_save_raw_to_zarr`.
    2. ``metadata.tsv``: the window metadata, one row per window.
    3. The ``targets_from`` and ``last_target_only`` attributes.
    """
    _save_raw_to_zarr(grp, raw, compressor, chunk_size)

    store_path = getattr(grp.store, "path", getattr(grp.store, "root", None))
    metadata_path = Path(store_path) / grp.path / "metadata.tsv"
    metadata.to_csv(metadata_path, sep="\t", index=True)

    grp.attrs["targets_from"] = targets_from
    grp.attrs["last_target_only"] = last_target_only


def _load_windows_from_zarr(grp, preload):
    """Load windowed data from Zarr group (low-level function)."""
    store_path = getattr(grp.store, "path", getattr(grp.store, "root", None))
    metadata_path = Path(store_path) / grp.path / "metadata.tsv"
    metadata = pd.read_csv(metadata_path, sep="\t", index_col=0)

    description = pd.Series(grp.attrs["description"])
    info_dict = _restore_nan_from_json(grp.attrs["info"])

    if preload:
        data = grp["data"][:]
    else:
        data = grp["data"]  # lazy zarr.Array reference

    target_name = grp.attrs.get("target_name", None)

    return data, metadata, description, info_dict, target_name


def _load_eegwindows_from_zarr(grp, preload):
    """Load EEG continuous raw data from Zarr group (low-level function)."""
    store_path = getattr(grp.store, "path", getattr(grp.store, "root", None))
    metadata_path = Path(store_path) / grp.path / "metadata.tsv"
    metadata = pd.read_csv(metadata_path, sep="\t", index_col=0)

    description = pd.Series(grp.attrs["description"])
    info_dict = _restore_nan_from_json(grp.attrs["info"])

    if preload:
        data = grp["data"][:]
    else:
        data = grp["data"]  # lazy zarr.Array reference

    targets_from = grp.attrs.get("targets_from", "metadata")
    last_target_only = grp.attrs.get("last_target_only", True)

    return data, metadata, description, info_dict, targets_from, last_target_only


def _save_raw_to_zarr(grp, raw, compressor, chunk_size):
    """Save continuous raw data to Zarr group (low-level function).

    Steps:

    1. ``data``: the signal as float32, shape (n_channels, n_times).
    2. The ``mne`` attribute holds the ``first_samp`` of the recording and its
       annotations, so that events keep their position on the acquisition clock.
    """
    continuous_data = raw.get_data()
    continuous_float = continuous_data.astype(np.float32)
    compressors_list = [compressor] if compressor is not None else None

    max_samples_per_chunk = max(1, chunk_size // continuous_float.shape[0])
    n_samples_per_chunk = min(continuous_float.shape[1], max_samples_per_chunk)

    grp.create_array(
        "data",
        data=continuous_float,
        chunks=(continuous_float.shape[0], n_samples_per_chunk),
        compressors=compressors_list,
    )

    # first_samp: sample index of the recording's first sample on the acquisition
    # clock; annotations: JSON with one entry per annotation
    grp.attrs["mne"] = {
        "first_samp": int(raw.first_samp),
        "annotations": _annotations_to_json(raw.annotations),
    }


def _load_raw_from_zarr(grp, preload):
    """Load RawDataset continuous raw data from Zarr group (low-level function)."""
    description = pd.Series(grp.attrs["description"])
    info_dict = _restore_nan_from_json(grp.attrs["info"])

    if preload:
        data = grp["data"][:]
    else:
        data = grp["data"]  # lazy zarr.Array reference

    target_name = grp.attrs.get("target_name", None)

    return data, description, info_dict, target_name


def _raw_from_zarr(data, info, state):
    """Rebuild a continuous recording from its signal and its ``mne`` state.

    Steps:

    1. ``data``, shape (n_channels, n_times), becomes a RawArray that starts at
       the stored ``first_samp`` (0 for stores that did not keep it).
    2. The stored annotations are set on it. Undated onsets are stored on the
       acquisition clock, but ``set_annotations`` reads them from the first
       sample, so ``raw.first_time`` is subtracted from them.
    """
    # raw: (n_channels, n_times), whose first sample is the stored first_samp
    raw = mne.io.RawArray(data, info, first_samp=state.get("first_samp", 0))
    stored = state.get("annotations")
    if stored is not None:
        orig_time = stored["orig_time"]
        onset = np.asarray(stored["onset"], dtype=float)
        if orig_time is None:
            # onset: seconds from the acquisition clock to seconds from the first sample
            onset = onset - raw.first_time
        else:
            orig_time = datetime.fromisoformat(orig_time)
        # one annotation per entry: onset, duration, description and channel names
        raw.set_annotations(
            mne.Annotations(
                onset,
                stored["duration"],
                stored["description"],
                orig_time=orig_time,
                ch_names=stored["ch_names"],
            )
        )
    return raw


def _epochs_from_zarr(data, info, metadata, state):
    """Rebuild epochs from their signal, window metadata and ``mne`` state.

    Steps:

    1. The events, shape (n_windows, 3), are the stored ones with their
       ``event_id`` and ``tmin``. Stores that did not keep them take the events
       from the metadata: ``i_start_in_trial`` of each window, with integer
       targets as event codes.
    2. ``data``, shape (n_windows, n_channels, n_times), becomes an EpochsArray.
       ``proj=False`` keeps the samples as stored, so a projector that was not
       applied stays unapplied. ``on_missing="ignore"`` keeps an ``event_id``
       whose epochs were all dropped.
    """
    if "events" in state:
        # events: (n_windows, 3), sample on the clock of the recording, 0, event code
        events, event_id, tmin = state["events"], state["event_id"], state["tmin"]
    else:
        # events: (n_windows, 3), rebuilt from the window starts of the metadata
        targets = metadata["target"].values
        event_ids = (
            targets
            if np.issubdtype(targets.dtype, np.integer)
            else np.ones(len(metadata), dtype=int)
        )
        events = np.column_stack(
            [
                metadata["i_start_in_trial"].values.astype(int),
                np.zeros(len(metadata), dtype=int),
                event_ids,
            ]
        )
        event_id, tmin = None, 0.0
    return mne.EpochsArray(
        data,
        info,
        events=events,
        event_id=event_id,
        tmin=tmin,
        metadata=metadata,
        proj=False,
        on_missing="ignore",
    )


def _create_compressor(compression, compression_level):
    """Create a Zarr v3 compressor codec."""
    zarr = _get_zarr()
    if zarr is False:
        raise ImportError(
            "Zarr is not installed. Install with: pip install braindecode[hub]"
        )

    if compression is None or compression not in ("blosc", "zstd", "gzip"):
        return None

    name = "zstd" if compression == "blosc" else compression
    return {"name": name, "configuration": {"level": compression_level}}
