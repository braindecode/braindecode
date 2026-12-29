"""Convenience functions for storing and loading of windows datasets."""

# Authors: Lukas Gemein <l.gemein@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#
# License: BSD (3-clause)

import json
import os
import pickle
import re
import shutil
import tempfile
import warnings
from collections.abc import Sequence
from glob import glob
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..datasets.base import (
    BaseConcatDataset,
    EEGWindowsDataset,
    RawDataset,
    WindowsDataset,
    _compact_fif_tags,
)

# pandas 3.1 deprecates ``read_json(convert_dates=...)``: there, ``dtype=False``
# also leaves date-like strings alone, so the keyword is only needed before 3.1.
_PANDAS_VERSION = tuple(int(part) for part in re.findall(r"\d+", pd.__version__)[:2])
_NO_DATE_CONVERSION = {} if _PANDAS_VERSION >= (3, 1) else {"convert_dates": False}


def save_concat_dataset(
    path: str | Path, concat_dataset: BaseConcatDataset, overwrite: bool = False
) -> None:
    warnings.warn(
        '"save_concat_dataset()" is deprecated and will be removed in'
        " the future. Use dataset.save() instead.",
        UserWarning,
    )
    concat_dataset.save(path=path, overwrite=overwrite)


def _outdated_load_concat_dataset(path, preload, ids_to_load=None, target_name=None):
    """Load a stored BaseConcatDataset from.

    files.

    Parameters
    ----------
    path : pathlib.Path
        Path to the directory of the .fif / -epo.fif and .json files.
    preload : bool
        Whether to preload the data.
    ids_to_load : None | list(int)
        Ids of specific files to load.
    target_name : None or str
        Load specific description column as target. If not given, take saved
        target name.

    Returns
    -------
    concat_dataset : BaseConcatDataset
    """
    # assume we have a single concat dataset to load
    is_raw = (path / "0-raw.fif").is_file()
    assert not (not is_raw and target_name is not None), (
        "Setting a new target is only supported for raws."
    )
    is_epochs = (path / "0-epo.fif").is_file()
    paths = [path]
    # assume we have multiple concat datasets to load
    if not (is_raw or is_epochs):
        is_raw = (path / "0" / "0-raw.fif").is_file()
        is_epochs = (path / "0" / "0-epo.fif").is_file()
        paths = path.glob("*/")
        paths = sorted(paths, key=lambda p: int(p.name))
        if ids_to_load is not None:
            paths = [paths[i] for i in ids_to_load]
        ids_to_load = None
    # if we have neither a single nor multiple datasets, something went wrong
    assert is_raw or is_epochs, (
        f"Expect either raw or epo to exist in {path} or in {path / '0'}"
    )

    datasets = []
    for path in paths:
        if is_raw and target_name is None:
            target_file_name = path / "target_name.json"
            with open(target_file_name) as f:
                target_name = json.load(f)["target_name"]

        all_signals, description = _load_signals_and_description(
            path=path, preload=preload, is_raw=is_raw, ids_to_load=ids_to_load
        )
        for i_signal, signal in enumerate(all_signals):
            if is_raw:
                datasets.append(
                    RawDataset(
                        signal, description.iloc[i_signal], target_name=target_name
                    )
                )
            else:
                datasets.append(WindowsDataset(signal, description.iloc[i_signal]))
    concat_ds = BaseConcatDataset(datasets)
    for kwarg_name in ["raw_preproc_kwargs", "window_kwargs", "window_preproc_kwargs"]:
        kwarg_path = path / ".".join([kwarg_name, "json"])
        if kwarg_path.exists():
            with open(kwarg_path, "r") as f:
                kwargs = json.load(f)
            kwargs = [tuple(kwarg) for kwarg in kwargs]
            setattr(concat_ds, kwarg_name, kwargs)
    return concat_ds


def _load_signals_and_description(path, preload, is_raw, ids_to_load=None):
    all_signals = []
    file_name = "{}-raw.fif" if is_raw else "{}-epo.fif"
    description_df = pd.read_json(
        path / "description.json", typ="series", **_NO_DATE_CONVERSION
    )

    if "timestamp" in description_df.index:
        timestamp_numeric = pd.to_numeric(description_df["timestamp"])
        description_df["timestamp"] = pd.to_datetime(timestamp_numeric)

    if ids_to_load is None:
        file_names = path.glob(f"*{file_name.lstrip('{}')}")
        # Extract ids, e.g.,
        # '/home/schirrmr/data/preproced-tuh/all-sensors/11-raw.fif' ->
        # '11-raw.fif' -> 11
        ids_to_load = sorted(
            [int(os.path.split(f)[-1].split("-")[0]) for f in file_names]
        )
    for i in ids_to_load:
        fif_file = path / file_name.format(i)
        all_signals.append(_load_signals(fif_file, preload, is_raw))
    description_df = description_df.iloc[ids_to_load]
    return all_signals, description_df


def _load_signals(fif_file, preload, is_raw):
    # Reading the raw file from pickle if it has been save before.
    # The pickle file only contain the raw object without the data.
    pkl_file = fif_file.with_suffix(".pkl")
    if pkl_file.exists():
        try:
            with open(pkl_file, "rb") as f:
                signals = pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError):
            signals = None
        # The pickle stores absolute paths: check that they exist and point to
        # this fif file, not to the folder the dataset was copied from.
        if (
            signals is not None
            and all(Path(f).exists() for f in signals.filenames)
            and (Path(signals.filenames[0]).resolve() == fif_file.resolve())
        ):
            if preload:
                signals.load_data()
            return _compact_fif_tags(signals)
        elif signals is not None:
            # This may happen if the file has been moved together with the pickle file.
            warnings.warn(
                f"Pickle file {pkl_file} exists, but the referenced fif "
                "file(s) do not exist or are not next to it. Will read the "
                "fif file(s) directly and re-create the pickle file.",
                UserWarning,
            )

    # If pickle didn't exist read via mne (likely slower) and save pkl after
    if is_raw:
        signals = mne.io.read_raw_fif(fif_file, preload=preload)
    elif fif_file.name.endswith("-epo.fif"):
        signals = mne.read_epochs(fif_file, preload=preload)
    else:
        raise ValueError("fif_file must end with raw.fif or epo.fif.")

    # Only do this for raw objects. Epoch objects are not picklable as they
    # hold references to open files in `signals._raw[0].fid`.
    if is_raw:
        # Saving the raw file without data into a pickle file, so it can be
        # retrieved faster on the next use of this dataset.
        if preload:
            data = signals._data
            signals._data, signals.preload = None, False
        try:
            with tempfile.TemporaryDirectory(dir=pkl_file.parent) as tmp_dir:
                tmp_file = Path(tmp_dir) / pkl_file.name
                with open(tmp_file, "wb") as f:
                    pickle.dump(signals, f)
                os.replace(tmp_file, pkl_file)
        except OSError:
            pass  # The pickle is optional, including on read-only datasets.
        finally:
            if preload:
                signals._data, signals.preload = data, True

    # after the pickle above, which keeps mne's own layout on disk
    return _compact_fif_tags(signals)


def load_concat_dataset(
    path: str | Path,
    preload: bool,
    ids_to_load: Sequence[int] | None = None,
    target_name: str | Sequence[str] | None = None,
    n_jobs: int = 1,
) -> BaseConcatDataset:
    """Load a stored BaseConcatDataset from.

    files.

    Parameters
    ----------
    path : str | pathlib.Path
        Path to the directory of the .fif / -epo.fif and .json files.
    preload : bool
        Whether to preload the data.
    ids_to_load : list of int | None
        Ids of specific files to load.
    target_name : str | list | None
        Load specific description column as target. If not given, take saved
        target name. Only for datasets of raws.
    n_jobs : int
        Number of jobs to be used to read files in parallel.

    Returns
    -------
    concat_dataset : BaseConcatDataset
    """
    # Make sure we always work with a pathlib.Path
    path = Path(path)

    # if we encounter a dataset that was saved in 'the old way', call the
    # corresponding 'old' loading function
    if _is_outdated_saved(path):
        warnings.warn(
            "The way your dataset was saved is deprecated by now. "
            "Please save it again using dataset.save().",
            UserWarning,
        )
        return _outdated_load_concat_dataset(
            path=path, preload=preload, ids_to_load=ids_to_load, target_name=target_name
        )

    # else we have a dataset saved in the new way with subdirectories in path
    # for every dataset with description.json and -epo.fif or -raw.fif,
    # target_name.json, raw_preproc_kwargs.json, window_kwargs.json,
    # window_preproc_kwargs.json
    if ids_to_load is None:
        # skip stray entries such as .DS_Store or a README next to the datasets
        ids_to_load = [
            p.name for p in path.iterdir() if p.is_dir() and p.name.isdigit()
        ]
        ids_to_load = sorted(ids_to_load, key=lambda i: int(i))
    ids_to_load = [str(i) for i in ids_to_load]
    first_raw_fif_path = path / ids_to_load[0] / f"{ids_to_load[0]}-raw.fif"
    is_raw = first_raw_fif_path.exists()
    metadata_path = path / ids_to_load[0] / "metadata_df.pkl"
    has_stored_windows = metadata_path.exists()

    # Parallelization of mne.read_epochs with preload=False fails with
    # 'TypeError: cannot pickle '_io.BufferedReader' object'.
    # So ignore n_jobs in that case and load with a single job.
    if not is_raw and n_jobs != 1:
        warnings.warn(
            "Parallelized reading with `preload=False` is not supported for "
            "windowed data. Will use `n_jobs=1`.",
            UserWarning,
        )
        n_jobs = 1
    if target_name is not None and (has_stored_windows or not is_raw):
        raise ValueError(
            "target_name can only be given for datasets of raws; for windowed "
            "datasets, use BaseConcatDataset.set_target after loading."
        )
    # Header-only reloads (preload=False) perform small file reads and avoid
    # process startup and IPC pickling overhead when dispatched across threads.
    prefer = "threads" if not preload else None
    datasets = Parallel(n_jobs, prefer=prefer)(
        delayed(_load_parallel)(path, i, preload, is_raw, has_stored_windows)
        for i in ids_to_load
    )
    if target_name is not None:
        for ds in datasets:
            ds.target_name = ds._target_name(target_name)
    return BaseConcatDataset(datasets)


def _load_parallel(path, i, preload, is_raw, has_stored_windows):
    sub_dir = path / i
    file_name_patterns = ["{}-raw.fif", "{}-epo.fif"]
    if all([(sub_dir / p.format(i)).exists() for p in file_name_patterns]):
        raise FileExistsError("Found -raw.fif and -epo.fif in directory.")

    fif_name_pattern = file_name_patterns[0] if is_raw else file_name_patterns[1]
    fif_file_name = fif_name_pattern.format(i)
    fif_file_path = sub_dir / fif_file_name

    signals = _load_signals(fif_file_path, preload, is_raw)

    description_file_path = sub_dir / "description.json"
    with open(description_file_path) as f:
        raw_desc = json.load(f)
    # Keep strings such as subject "01" or ISO dates as strings, without
    # invoking pandas' JSON parser per recording.
    if not raw_desc:
        description = pd.Series(dtype=object)
    elif any(v is None for v in raw_desc.values()):
        description = pd.Series(
            {k: (np.nan if v is None else v) for k, v in raw_desc.items()},
            dtype=object,
        )
    else:
        description = pd.Series(raw_desc)

    # if 'timestamp' in description.index:
    #     timestamp_numeric = pd.to_numeric(description['timestamp'])
    #     description['timestamp'] = pd.to_datetime(timestamp_numeric, unit='s')

    target_file_path = sub_dir / "target_name.json"
    target_name = None
    if target_file_path.exists():
        with open(target_file_path) as f:
            target_name = json.load(f)["target_name"]

    if is_raw and (not has_stored_windows):
        dataset = RawDataset(signals, description, target_name)
    else:
        window_kwargs = _load_kwargs_json("window_kwargs", sub_dir) or []
        windows_ds_kwargs = [
            kwargs[1]
            for kwargs in window_kwargs
            if kwargs[0] in ("WindowsDataset", "EEGWindowsDataset")
        ]
        if not windows_ds_kwargs:
            # Older fixed-length Epochs stores only recorded the windower arguments.
            windows_ds_kwargs = [
                params
                for name, params in window_kwargs
                if name == "create_fixed_length_windows"
            ]
        windows_ds_kwargs = windows_ds_kwargs[0] if len(windows_ds_kwargs) == 1 else {}
        if is_raw:
            metadata = pd.read_pickle(path / i / "metadata_df.pkl")
            dataset = EEGWindowsDataset(
                signals,
                metadata=metadata,
                description=description,
                targets_from=windows_ds_kwargs.get("targets_from", "metadata"),
                last_target_only=windows_ds_kwargs.get("last_target_only", True),
            )
        else:
            # MNE epochs dataset
            dataset = WindowsDataset(
                signals,
                description,
                targets_from=windows_ds_kwargs.get("targets_from", "metadata"),
                last_target_only=windows_ds_kwargs.get("last_target_only", True),
            )
        setattr(dataset, "window_kwargs", window_kwargs)
    for kwargs_name in ["raw_preproc_kwargs", "window_preproc_kwargs"]:
        kwargs = _load_kwargs_json(kwargs_name, sub_dir)
        setattr(dataset, kwargs_name, kwargs)
    return dataset


def _load_kwargs_json(kwargs_name, sub_dir):
    kwargs_file_name = ".".join([kwargs_name, "json"])
    kwargs_file_path = os.path.join(sub_dir, kwargs_file_name)
    if os.path.exists(kwargs_file_path):
        with open(kwargs_file_path) as f:
            return json.load(f)


_OUTDATED_ROOT_ENTRIES = frozenset(
    {
        "description.json",
        "0-raw.fif",
        "0-epo.fif",
        "raw_preproc_kwargs",
        "window_kwargs",
        "window_preproc_kwargs",
    }
)


def _is_outdated_saved(path):
    """Data was saved in the old way if there are 'description.json', '-raw.fif'.

    or '-epo.fif' in path (no subdirectories) OR if there are more 'fif' files
    than 'description.json' files.
    """
    n_desc = 0
    n_fif = 0
    with os.scandir(path) as root_it:
        for entry in root_it:
            if entry.name in _OUTDATED_ROOT_ENTRIES:
                return True
            if entry.is_dir():
                with os.scandir(entry.path) as sub_it:
                    for sub in sub_it:
                        name = sub.name
                        if name == "description.json":
                            n_desc += 1
                        elif name.endswith(("-raw.fif", "-epo.fif")):
                            n_fif += 1
    return n_desc != n_fif


def _check_save_dir_empty(save_dir):
    """Make sure a BaseConcatDataset can be saved under a given directory.

    Parameters
    ----------
    save_dir : str
        Directory under which a `BaseConcatDataset` will be saved.

    Raises
    ------
    FileExistsError
        If ``save_dir`` is not a valid directory for saving.
    """
    sub_dirs = [
        os.path.basename(s).isdigit() for s in glob(os.path.join(save_dir, "*"))
    ]
    if any(sub_dirs):
        raise FileExistsError(
            f"Directory {save_dir} already contains subdirectories. Please "
            "select a different directory, set overwrite=True, or resolve "
            "manually."
        )


def _lazy_source_files(ds) -> list:
    """Return the files ``ds`` still reads its signal from (none once preloaded)."""
    signal = ds.raw if hasattr(ds, "raw") else getattr(ds, "windows", None)
    if signal is None or getattr(signal, "preload", True):
        return []
    files = list(
        getattr(signal, "filenames", None) or [getattr(signal, "filename", None)]
    )
    raw = getattr(signal, "_raw", None)
    if isinstance(raw, mne.io.BaseRaw) and not raw.preload:
        files += raw.filenames  # mne.Epochs of a lazily read Raw read through it
    return [f for f in files if f is not None]


def _dir_key(directory):
    """Identify a directory by device and inode, whatever its spelling."""
    stat = os.stat(directory)
    return stat.st_dev, stat.st_ino


def _overwrite_conflicts(datasets, path, offset):
    """Yield ``(i_ds, i_target, target_dir)`` for each dataset ``i_ds`` that
    lazily reads from inside ``target_dir = path/<i_target + offset>``, which
    ``save(overwrite=True)`` deletes before writing dataset ``i_target``.
    """
    targets = {}
    for i in range(len(datasets)):
        target_dir = os.path.join(path, str(i + offset))
        if os.path.isdir(target_dir):
            targets[_dir_key(target_dir)] = (i, target_dir)
    if not targets:
        return
    for i_ds, ds in enumerate(datasets):
        for file in _lazy_source_files(ds):
            # ancestors of the name and of the file it links to (DataLad)
            parents = {
                *Path(os.path.abspath(file)).parents,
                *Path(os.path.realpath(file)).parents,
            }
            for key in {_dir_key(p) for p in parents if p.is_dir()} & targets.keys():
                yield (i_ds, *targets[key])


def _json_default(obj):
    """Store numpy scalars and arrays in a kwargs JSON file as Python values."""
    if isinstance(obj, (np.generic, np.ndarray)):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _save_metadata(sub_dir, ds):
    if hasattr(ds, "metadata"):
        metadata_file_path = os.path.join(sub_dir, "metadata_df.pkl")
        # lazy metadata is not a DataFrame and has no ``to_pickle`` method
        pd.to_pickle(ds.metadata, metadata_file_path)


def _save_description(sub_dir, description):
    description_file_path = os.path.join(sub_dir, "description.json")
    data = {}
    if description is not None and not description.empty:
        for k, v in description.items():
            if isinstance(v, np.generic):
                v = v.item()
            if (
                v is None
                or v is pd.NA
                or v is pd.NaT
                or (isinstance(v, float) and (np.isnan(v) or np.isinf(v)))
            ):
                v = None
            elif isinstance(v, np.ndarray):
                v = v.tolist()
            data[str(k)] = v
    with open(description_file_path, "w") as f:
        json.dump(data, f, default=str)


def _save_kwargs(sub_dir, ds):
    for kwargs_name in [
        "raw_preproc_kwargs",
        "window_kwargs",
        "window_preproc_kwargs",
    ]:
        kwargs = getattr(ds, kwargs_name, None)
        if (
            kwargs_name == "window_kwargs"
            and not kwargs
            and isinstance(ds, (EEGWindowsDataset, WindowsDataset))
        ):
            # Directly constructed windows have no windower history.
            cls = (
                EEGWindowsDataset
                if isinstance(ds, EEGWindowsDataset)
                else WindowsDataset
            )
            settings = dict(
                targets_from=ds.targets_from, last_target_only=ds.last_target_only
            )
            kwargs = [(cls.__name__, settings)]
        if kwargs is not None:
            with open(os.path.join(sub_dir, f"{kwargs_name}.json"), "w") as f:
                json.dump(kwargs, f, indent=2, default=_json_default)


def _save_target_name(sub_dir, ds):
    if hasattr(ds, "target_name"):
        target_file_path = os.path.join(sub_dir, "target_name.json")
        with open(target_file_path, "w") as f:
            json.dump({"target_name": ds.target_name}, f)


def _save_concat_dataset(
    concat_ds: BaseConcatDataset,
    path: str,
    overwrite: bool = False,
    offset: int = 0,
    _check_subdirs: bool = True,
) -> None:
    """Implementation of :meth:`BaseConcatDataset.save`."""
    if len(concat_ds.datasets) == 0:
        raise ValueError("Expect at least one dataset")
    if concat_ds._save_signals is BaseConcatDataset._save_signals and not (
        hasattr(concat_ds.datasets[0], "raw")
        or hasattr(concat_ds.datasets[0], "windows")
    ):
        raise ValueError("dataset should have either raw or windows attribute")
    if overwrite:
        for _, _, target_dir in _overwrite_conflicts(concat_ds.datasets, path, offset):
            raise ValueError(
                f"Saving with overwrite=True would delete {target_dir} while "
                "a dataset still reads its data from it. Load the data into "
                "memory first (preload=True) or save to another directory."
            )

    os.makedirs(path, exist_ok=True)
    path_contents = os.listdir(path) if (offset == 0 and _check_subdirs) else []
    n_sub_dirs = len([e for e in path_contents if os.path.isdir(os.path.join(path, e))])
    for i_ds, ds in enumerate(concat_ds.datasets):
        if str(i_ds + offset) in path_contents:
            path_contents.remove(str(i_ds + offset))
        sub_dir = os.path.join(path, str(i_ds + offset))
        if os.path.exists(sub_dir):
            if overwrite:
                shutil.rmtree(sub_dir)
            else:
                raise FileExistsError(
                    f"Subdirectory {sub_dir} already exists. Please select"
                    " a different directory, set overwrite=True, or "
                    "resolve manually."
                )
        os.makedirs(sub_dir)
        concat_ds._save_signals(sub_dir, ds, i_ds, offset)
        _save_metadata(sub_dir, ds)
        _save_description(sub_dir, ds.description)
        _save_kwargs(sub_dir, ds)
        _save_target_name(sub_dir, ds)
    if overwrite and i_ds + 1 + offset < n_sub_dirs:
        warnings.warn(
            f"The number of saved datasets ({i_ds + 1 + offset}) "
            f"does not match the number of existing "
            f"subdirectories ({n_sub_dirs}). You may now "
            f"encounter a mix of differently preprocessed "
            f"datasets!",
            UserWarning,
        )
    if path_contents:
        warnings.warn(
            f"Chosen directory {path} contains other "
            f"subdirectories or files {path_contents}."
        )


def _outdated_save_concat_dataset(
    concat_ds: BaseConcatDataset, path: str, overwrite: bool = False
) -> None:
    """Legacy save format kept only for backwards-compatibility tests."""
    warnings.warn(
        "This function only exists for backwards compatibility purposes. DO NOT USE!",
        UserWarning,
    )
    if isinstance(concat_ds.datasets[0], EEGWindowsDataset):
        raise NotImplementedError(
            "Outdated save not implemented for new window datasets."
        )
    if len(concat_ds.datasets) == 0:
        raise ValueError("Expect at least one dataset")
    if not (
        hasattr(concat_ds.datasets[0], "raw")
        or hasattr(concat_ds.datasets[0], "windows")
    ):
        raise ValueError("dataset should have either raw or windows attribute")
    file_name_templates = ["{}-raw.fif", "{}-epo.fif"]
    description_file_name = os.path.join(path, "description.json")
    target_file_name = os.path.join(path, "target_name.json")
    if not overwrite:
        _check_save_dir_empty(path)
    else:
        for file_name_template in file_name_templates:
            file_names = glob(os.path.join(path, f"*{file_name_template.lstrip('{}')}"))
            for f in file_names:
                os.remove(f)
        if os.path.isfile(target_file_name):
            os.remove(target_file_name)
        if os.path.isfile(description_file_name):
            os.remove(description_file_name)
        for kwarg_name in [
            "raw_preproc_kwargs",
            "window_kwargs",
            "window_preproc_kwargs",
        ]:
            kwarg_path = os.path.join(path, f"{kwarg_name}.json")
            if os.path.exists(kwarg_path):
                os.remove(kwarg_path)

    is_raw = hasattr(concat_ds.datasets[0], "raw")
    file_name_template = file_name_templates[0] if is_raw else file_name_templates[1]
    for i_ds, ds in enumerate(concat_ds.datasets):
        full_file_path = os.path.join(path, file_name_template.format(i_ds))
        if is_raw:
            ds.raw.save(full_file_path, overwrite=overwrite)
        else:
            ds.windows.save(full_file_path, overwrite=overwrite)

    concat_ds.description.to_json(description_file_name)
    for kwarg_name in [
        "raw_preproc_kwargs",
        "window_kwargs",
        "window_preproc_kwargs",
    ]:
        if hasattr(concat_ds, kwarg_name):
            kwargs = getattr(concat_ds, kwarg_name)
            if kwargs is not None:
                with open(os.path.join(path, f"{kwarg_name}.json"), "w") as f:
                    json.dump(kwargs, f, default=_json_default)
