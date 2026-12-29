"""Get epochs from mne.Raw"""

# Authors: Hubert Banville <hubert.jbanville@gmail.com>
#          Lukas Gemein <l.gemein@gmail.com>
#          Simon Brandt <simonbrandt@protonmail.com>
#          David Sabbagh <dav.sabbagh@gmail.com>
#          Henrik Bonsmann <henrikbons@gmail.com>
#          Ann-Kathrin Kiessner <ann-kathrin.kiessner@gmx.de>
#          Vytautas Jankauskas <vytauto.jankausko@gmail.com>
#          Dan Wilson <dan.c.wil@gmail.com>
#          Maciej Sliwowski <maciek.sliwowski@gmail.com>
#          Mohammed Fattouh <mo.fattouh@gmail.com>
#          Robin Schirrmeister <robintibor@gmail.com>
#          Matthew Chen <matt.chen42601@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#          Anton Soloviev <anton@praviel.com>
#
# License: BSD (3-clause)

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Callable, Literal

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import ArrayLike

from ..datasets.base import (
    BaseConcatDataset,
    EEGWindowsDataset,
    RawDataset,
    WindowsDataset,
    _misc_mask,
)


class _LazyDataFrame:
    """
    DataFrame-like object that lazily computes values (experimental).

    This class emulates some features of a pandas DataFrame, but computes
    the values on-the-fly when they are accessed. This is useful for
    very long DataFrames with repetitive values.
    Only the methods used by EEGWindowsDataset on its metadata are implemented.

    Parameters:
    -----------
    length: int
        The length of the dataframe.
    functions: dict[str, Callable[[int], Any]]
        A dictionary mapping column names to functions that take an index and
        return the value of the column at that index.
    columns: list[str]
        The names of the columns in the dataframe.
    series: bool
        Whether the object should emulate a series or a dataframe.
    """

    def __init__(
        self,
        length: int,
        functions: dict[str, Callable[[int], Any]],
        columns: list[str],
        series: bool = False,
    ):
        if not (isinstance(length, int) and length >= 0):
            raise ValueError("Length must be a positive integer.")
        if not all(c in functions for c in columns):
            raise ValueError("All columns must have a corresponding function.")
        if series and len(columns) != 1:
            raise ValueError("Series must have exactly one column.")
        self.length = length
        self.functions = functions
        self.columns = columns
        self.series = series

    @property
    def loc(self):
        return self

    def __len__(self):
        return self.length

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key, self.columns)
        if len(key) == 1:
            key = (key[0], self.columns)
        if not len(key) == 2:
            raise IndexError(
                f"index must be either [row] or [row, column], got [{', '.join(map(str, key))}]."
            )
        row, col = key
        if col == slice(None):  # all columns (i.e., call to df[row, :])
            col = self.columns
        one_col = False
        if isinstance(col, str):  # one column
            one_col = True
            col = [col]
        else:  # multiple columns
            col = list(col)
        if not all(c in self.columns for c in col):
            raise IndexError(
                f"All columns must be present in the dataframe with columns {self.columns}. Got {col}."
            )
        if row == slice(None):  # all rows (i.e., call to df[:] or df[:, col])
            return _LazyDataFrame(self.length, self.functions, col)
        if isinstance(row, np.integer):  # samplers draw rows with rng.choice
            row = int(row)
        if not isinstance(row, int):
            raise NotImplementedError(
                "Row indexing only supports either a single integer or a null slice (i.e., df[:])."
            )
        if -self.length <= row < 0:  # negative index counts from the end
            row += self.length
        if not (0 <= row < self.length):
            raise IndexError(f"Row index {row} is out of bounds.")
        if self.series or one_col:
            return self.functions[col[0]](row)
        return pd.Series({c: self.functions[c](row) for c in col})

    def to_numpy(self):
        return _LazyDataFrame(
            length=self.length,
            functions=self.functions,
            columns=self.columns,
            series=len(self.columns) == 1,
        )

    def to_list(self):
        return self.to_numpy()


class _FixedLengthWindowFunctions:
    """Class defining functions for lazy metadata generation in fixed length windowing
    to be used in combination with _LazyDataFrame (experimental)."""

    def __init__(
        self,
        start_offset_samples: int,
        last_potential_start: int,
        window_stride_samples: int,
        window_size_samples: int,
        target: Any,
    ):
        self.start_offset_samples = start_offset_samples
        self.last_potential_start = last_potential_start
        self.window_stride_samples = window_stride_samples
        self.window_size_samples = window_size_samples
        self.target_val = target

    @property
    def length(self) -> int:
        return int(
            np.ceil(
                (self.last_potential_start + 1 - self.start_offset_samples)
                / self.window_stride_samples
            )
        )

    def i_window_in_trial(self, i: int) -> int:
        return i

    def i_start_in_trial(self, i: int) -> int:
        return self.start_offset_samples + i * self.window_stride_samples

    def i_stop_in_trial(self, i: int) -> int:
        return (
            self.start_offset_samples
            + i * self.window_stride_samples
            + self.window_size_samples
        )

    def target(self, i: int) -> Any:
        return self.target_val


def _get_use_mne_epochs(use_mne_epochs, reject, picks, flat, drop_bad_windows):
    should_use_mne_epochs = (
        (reject is not None)
        or (picks is not None)
        or (flat is not None)
        or (drop_bad_windows is True)
    )
    if use_mne_epochs is None:
        if should_use_mne_epochs:
            warnings.warn(
                "Using reject or picks or flat or dropping bad windows means "
                "mne Epochs are created, "
                "which will be substantially slower and may be deprecated in the future."
            )
        return should_use_mne_epochs
    if not use_mne_epochs and should_use_mne_epochs:
        raise ValueError(
            "Cannot set use_mne_epochs=False when using reject, picks, flat, or dropping bad windows."
        )
    return use_mne_epochs


_LastWindowStrategy = Literal["overlap", "drop"]
_VALID_LAST_WINDOW_STRATEGIES = ("overlap", "drop")


def _resolve_on_last_window(
    drop_last_window: object,
    on_last_window: _LastWindowStrategy | None,
    *,
    default: _LastWindowStrategy | None,
) -> _LastWindowStrategy | None:
    """Validate ``on_last_window`` and reject the removed ``drop_last_window``."""
    if drop_last_window is not None:
        raise TypeError(
            "`drop_last_window` was removed. Use `on_last_window='drop'` if it "
            "was True or `on_last_window='overlap'` if it was False."
        )
    if (
        on_last_window is not None
        and on_last_window not in _VALID_LAST_WINDOW_STRATEGIES
    ):
        raise ValueError(
            "on_last_window must be one of 'overlap' or 'drop', "
            f"got {on_last_window!r}."
        )
    return default if on_last_window is None else on_last_window


# XXX it's called concat_ds...
def create_windows_from_events(
    concat_ds: BaseConcatDataset[RawDataset],
    trial_start_offset_samples: int | dict[str, int] = 0,
    trial_stop_offset_samples: int | dict[str, int] = 0,
    window_size_samples: int | None = None,
    window_stride_samples: int | dict[str, int] | None = None,
    drop_last_window: None = None,
    mapping: dict[str, int] | None = None,
    preload: bool = False,
    drop_bad_windows: bool | None = None,
    picks: str | ArrayLike | slice | None = None,
    reject: dict[str, float] | None = None,
    flat: dict[str, float] | None = None,
    on_missing: str = "error",
    accepted_bads_ratio: float = 0.0,
    use_mne_epochs: bool | None = None,
    on_overlapping_events: Literal["raise", "warn", "ignore"] = "raise",
    n_jobs: int = 1,
    verbose: bool | str | int | None = "error",
    *,
    on_last_window: _LastWindowStrategy | None = None,
) -> BaseConcatDataset[WindowsDataset | EEGWindowsDataset]:
    """Create windows based on events in mne.Raw.

    This function extracts windows of size window_size_samples in the interval
    [trial onset + trial_start_offset_samples, trial onset + trial duration +
    trial_stop_offset_samples] around each trial, with a separation of
    window_stride_samples between consecutive windows. If the last window
    around an event does not end at trial_stop_offset_samples and
    ``on_last_window`` is ``'overlap'``, an additional overlapping window that
    ends at trial_stop_offset_samples is created.

    Windows are extracted from the interval defined by the following::

                                                trial onset +
                        trial onset                duration
        |--------------------|------------------------|-----------------------|
        trial onset -                                             trial onset +
        trial_start_offset_samples                                   duration +
                                                    trial_stop_offset_samples

    Parameters
    ----------
    concat_ds: BaseConcatDataset[RawDataset]
        A concat of base datasets each holding raw and description.
    trial_start_offset_samples: int | dict[str, int]
        Start offset from original trial onsets, in samples. Defaults to zero.
        If a dict, keys must match the keys of ``mapping`` and different
        offsets are applied per event type.
    trial_stop_offset_samples: int | dict[str, int]
        Stop offset from original trial stop, in samples. Defaults to zero.
        If a dict, keys must match the keys of ``mapping`` and different
        offsets are applied per event type.
    window_size_samples: int | None
        Window size. If None, the window size is inferred from the original
        trial size of the first trial and trial_start_offset_samples and
        trial_stop_offset_samples.
    window_stride_samples: int | dict[str, int] | None
        Stride between windows, in samples. If None, the window stride is
        inferred from the original trial size of the first trial and
        trial_start_offset_samples and trial_stop_offset_samples.
        If a dict, keys must match the keys of ``mapping`` and different
        strides are applied per event type.
    mapping: dict(str: int)
        Mapping from event description to numerical target value. If None, the
        event descriptions of all datasets are numbered from 0 in dataset
        order, with descriptions sorted within each dataset. This mapping is
        shared by every dataset regardless of ``n_jobs``. Must be provided
        when any of ``trial_start_offset_samples``,
        ``trial_stop_offset_samples``, or ``window_stride_samples`` is a dict.
        Multiple descriptions may share a target. In that case, MNE event IDs
        are distinct from the class targets stored in window metadata.
    preload: bool
        If True, preload the data of the Epochs objects. This is useful to
        reduce disk reading overhead when returning windows in a training
        scenario, however very large data might not fit into memory.
    drop_bad_windows: bool
        If True, call `.drop_bad()` on the resulting mne.Epochs object. This
        step allows identifying e.g., windows that fall outside of the
        continuous recording. It is suggested to run this step here as otherwise
        the BaseConcatDataset has to be updated as well.
    picks: str | list | slice | None
        Channels to include. If None, all available channels are used. See
        mne.Epochs.
    reject: dict | None
        Epoch rejection parameters based on peak-to-peak amplitude. If None, no
        rejection is done based on peak-to-peak amplitude. See mne.Epochs.
    flat: dict | None
        Epoch rejection parameters based on flatness of signals. If None, no
        rejection based on flatness is done. See mne.Epochs.
    on_missing: str
        What to do if one or several event ids are not found in the recording.
        Valid keys are ‘error' | ‘warning' | ‘ignore'. See mne.Epochs.
    accepted_bads_ratio: float, optional
        Acceptable proportion of trials with inconsistent length in a raw. If
        the number of trials whose length is exceeded by the window size is
        smaller than this, then only the corresponding trials are dropped, but
        the computation continues. Otherwise, an error is raised. Defaults to
        0.0 (raise an error). All trials of the raw count, whatever their event
        type; an event type that loses all its trials gives a warning.
    use_mne_epochs: bool
        If False, return EEGWindowsDataset objects.
        If True, return mne.Epochs objects encapsulated in WindowsDataset objects,
        which is substantially slower that EEGWindowsDataset.
    on_overlapping_events: Literal['raise', 'warn', 'ignore']
        Behavior when overlapping events are detected. Valid keys are
        'raise' | 'warn' | 'ignore'. 'raise' (default) raises
        NotImplementedError; 'warn' issues a warning and drops non-increasing
        window starts; 'ignore' keeps overlapping starts.
    n_jobs: int
        Number of jobs to use to parallelize the windowing.
    verbose: bool | str | int | None
        Control verbosity of the logging output when calling mne.Epochs.
    on_last_window: {'overlap', 'drop'} | None
        Behavior when the final regular window does not end exactly at the
        trial boundary. ``'overlap'`` adds a final overlapping window ending
        at the boundary; ``'drop'`` does not. Defaults to ``'overlap'``.

    Returns
    -------
    windows_datasets: BaseConcatDataset[WindowsDataset | EEGWindowsDataset]
        Concatenated datasets of WindowsDataset containing the extracted windows.

    Notes
    -----
    Event-window metadata contains the recording-local annotation row
    ``i_trial_in_dataset``. This name is reserved: a same-named annotation
    extra is discarded with a warning, and a same-named dataset description
    cannot be combined by :meth:`BaseConcatDataset.get_metadata`.

    ``i_start_in_trial`` and ``i_stop_in_trial`` count from the first sample of the
    raw. With mne.Epochs (``use_mne_epochs=True``, or ``reject``, ``picks``, ``flat`` or
    ``drop_bad_windows=True``) they are MNE event samples, which add ``raw.first_samp``.
    """
    on_last_window = _resolve_on_last_window(
        drop_last_window,
        on_last_window,
        default="overlap",
    )
    assert on_last_window is not None
    drop_last_window_for_internal = on_last_window == "drop"

    _check_windowing_arguments(
        trial_start_offset_samples,
        trial_stop_offset_samples,
        window_size_samples,
        window_stride_samples,
    )
    # The shared check allows None for the fixed-length windower only.
    if trial_stop_offset_samples is None:
        raise ValueError(
            "trial_stop_offset_samples must be an int or a dict[str, int]."
        )
    if on_overlapping_events not in ["raise", "warn", "ignore"]:
        raise ValueError(
            f"Invalid value {on_overlapping_events} for on_overlapping_events."
        )

    # Validate per-event-type dict parameters
    has_dict_params = any(
        isinstance(p, dict)
        for p in [
            trial_start_offset_samples,
            trial_stop_offset_samples,
            window_stride_samples,
        ]
    )
    if has_dict_params:
        if mapping is None:
            raise ValueError(
                "mapping must be provided when any of "
                "trial_start_offset_samples, trial_stop_offset_samples, "
                "or window_stride_samples is a dict."
            )
        if window_size_samples is None:
            raise ValueError(
                "window_size_samples must be provided (not None) when any of "
                "trial_start_offset_samples, trial_stop_offset_samples, "
                "or window_stride_samples is a dict."
            )
        mapping_keys = set(mapping.keys())
        for param_name, param_val in [
            ("trial_start_offset_samples", trial_start_offset_samples),
            ("trial_stop_offset_samples", trial_stop_offset_samples),
            ("window_stride_samples", window_stride_samples),
        ]:
            if isinstance(param_val, dict) and set(param_val.keys()) != mapping_keys:
                raise ValueError(
                    f"Keys of {param_name} ({set(param_val.keys())}) must "
                    f"match keys of mapping ({mapping_keys})."
                )
        # Normalize int params to dicts so downstream always gets dicts
        if not isinstance(trial_start_offset_samples, dict):
            trial_start_offset_samples = {
                k: trial_start_offset_samples for k in mapping
            }
        if not isinstance(trial_stop_offset_samples, dict):
            trial_stop_offset_samples = {k: trial_stop_offset_samples for k in mapping}
        if not isinstance(window_stride_samples, dict):
            window_stride_samples = {k: window_stride_samples for k in mapping}  # type: ignore

    # If user did not specify mapping, we extract all events from all datasets
    # and map them to increasing integers starting from 0
    infer_mapping = mapping is None
    if infer_mapping:
        mapping = _infer_mapping(concat_ds)
    infer_window_size_stride = window_size_samples is None

    if drop_bad_windows is not None:
        warnings.warn(
            "Drop bad windows only has an effect if mne epochs are created, "
            "and this argument may be removed in the future."
        )

    use_mne_epochs = _get_use_mne_epochs(
        use_mne_epochs, reject, picks, flat, drop_bad_windows
    )
    if use_mne_epochs and drop_bad_windows is None:
        drop_bad_windows = True

    list_of_windows_ds = Parallel(n_jobs=n_jobs)(
        delayed(_create_windows_from_events)(
            ds,
            infer_mapping,
            infer_window_size_stride,
            trial_start_offset_samples,
            trial_stop_offset_samples,
            window_size_samples,
            window_stride_samples,
            drop_last_window_for_internal,
            mapping,
            preload,
            drop_bad_windows,
            picks,
            reject,
            flat,
            on_missing,
            accepted_bads_ratio,
            verbose,
            use_mne_epochs,
            on_overlapping_events,
        )
        for ds in concat_ds.datasets
    )
    return BaseConcatDataset(list_of_windows_ds)


def create_fixed_length_windows(
    concat_ds: BaseConcatDataset[RawDataset],
    start_offset_samples: int = 0,
    stop_offset_samples: int | None = None,
    window_size_samples: int | None = None,
    window_stride_samples: int | None = None,
    drop_last_window: None = None,
    mapping: dict[str, int] | None = None,
    preload: bool = False,
    drop_bad_windows: bool | None = None,
    picks: str | ArrayLike | slice | None = None,
    reject: dict[str, float] | None = None,
    flat: dict[str, float] | None = None,
    targets_from: str = "metadata",
    last_target_only: bool = True,
    lazy_metadata: bool = False,
    on_missing: str = "error",
    use_mne_epochs: bool | None = None,
    n_jobs: int = 1,
    verbose: bool | str | int | None = "error",
    *,
    on_last_window: _LastWindowStrategy | None = None,
) -> BaseConcatDataset[WindowsDataset | EEGWindowsDataset]:
    """Windower that creates sliding windows.

    Parameters
    ----------
    concat_ds: ConcatDataset[RawDataset]
        A concat of base datasets each holding raw and description.
    start_offset_samples: int
        Start offset from beginning of recording in samples.
    stop_offset_samples: int | None
        Stop offset from beginning of recording in samples. If None, set to be
        the end of the recording.
    window_size_samples: int | None
        Window size in samples. If None, set to be the maximum possible window size, ie length of
        the recording, once offsets are accounted for.
    window_stride_samples: int | None
        Stride between windows in samples. If None, set to be equal to winddow_size_samples, so
        windows will not overlap.
    mapping: dict(str: int)
        Mapping from event description to target value.
    preload: bool
        If True, preload the data of the Epochs objects.
    drop_bad_windows: bool | None
        If True, call `.drop_bad()` on the resulting mne.Epochs object. This
        step allows identifying e.g., windows that fall outside of the
        continuous recording. It is suggested to run this step here as otherwise
        the BaseConcatDataset has to be updated as well. Only has an effect if
        mne Epochs are created (i.e. ``use_mne_epochs=True``).
    picks: str | list | slice | None
        Channels to include. If None, all available channels are used. See
        mne.Epochs.
    reject: dict | None
        Epoch rejection parameters based on peak-to-peak amplitude. If None, no
        rejection is done based on peak-to-peak amplitude. See mne.Epochs.
    flat: dict | None
        Epoch rejection parameters based on flatness of signals. If None, no
        rejection based on flatness is done. See mne.Epochs.
    targets_from : {"metadata", "channels"}
        Read targets from the recording description or from the selected
        channels of type ``misc``. The latter are removed from the inputs.
    last_target_only : bool
        When reading targets from channels, return the last sample of each
        target channel. If False, return the full target time series.
    lazy_metadata: bool
        If True, metadata is not computed immediately, but only when accessed
        by using the _LazyDataFrame (experimental). Cannot be used together
        with ``use_mne_epochs=True``.
    on_missing: str
        What to do if one or several event ids are not found in the recording.
        Valid keys are ‘error' | ‘warning' | ‘ignore'. See mne.Epochs.
    use_mne_epochs: bool | None
        If False, return EEGWindowsDataset objects.
        If True, return mne.Epochs objects encapsulated in WindowsDataset
        objects, which is substantially slower than EEGWindowsDataset.
        If None, it will be inferred from the other parameters: True if any
        of ``reject``, ``picks``, or ``flat`` is set, or if
        ``drop_bad_windows`` is True; False otherwise. If ``use_mne_epochs``
        is inferred as True and ``drop_bad_windows`` is None, it is treated
        as True.
    n_jobs: int
        Number of jobs to use to parallelize the windowing.
    verbose: bool | str | int | None
        Control verbosity of the logging output when calling mne.Epochs.
    on_last_window: {'overlap', 'drop'} | None
        Behavior when the final regular window does not end exactly at the
        recording boundary. ``'overlap'`` adds a final overlapping window
        ending at the boundary; ``'drop'`` does not. A policy is required when
        both an explicit window size and stride are supplied. A size without a
        stride defaults to non-overlapping windows and ``'drop'``. With no
        explicit size or stride, the policy is immaterial and normalizes to
        the existing single full-recording window. ``'overlap'`` is
        incompatible with ``lazy_metadata=True``.

    Returns
    -------
    windows_datasets: BaseConcatDataset[WindowsDataset | EEGWindowsDataset]
        Concatenated dataset containing either WindowsDataset or
        EEGWindowsDataset objects with the extracted windows, depending on
        the value of ``use_mne_epochs``.
    """
    on_last_window = _resolve_on_last_window(
        drop_last_window,
        on_last_window,
        default=None,
    )
    stop_offset_samples, window_stride_samples, on_last_window = (
        _check_and_set_fixed_length_window_arguments(
            start_offset_samples,
            stop_offset_samples,
            window_size_samples,
            window_stride_samples,
            on_last_window,
            lazy_metadata,
        )
    )
    drop_last_window_for_internal = (
        None if on_last_window is None else on_last_window == "drop"
    )

    if drop_bad_windows is not None:
        warnings.warn(
            "Drop bad windows only has an effect if mne epochs are created, "
            "and this argument may be removed in the future."
        )

    use_mne_epochs = _get_use_mne_epochs(
        use_mne_epochs, reject, picks, flat, drop_bad_windows
    )
    if use_mne_epochs and drop_bad_windows is None:
        drop_bad_windows = True
    if use_mne_epochs and lazy_metadata:
        raise ValueError("Cannot use lazy_metadata=True with use_mne_epochs=True.")

    # check if recordings are of different lengths
    lengths = np.array([ds.raw.n_times for ds in concat_ds.datasets])
    if (np.diff(lengths) != 0).any() and window_size_samples is None:
        warnings.warn("Recordings have different lengths, they will not be batch-able!")
    if (window_size_samples is not None) and any(window_size_samples > lengths):
        raise ValueError(
            f"Window size {window_size_samples} exceeds trial duration {lengths.min()}."
        )

    # Threads: each recording costs well under a millisecond, while worker
    # processes would pickle every raw there and every windowed dataset back.
    list_of_windows_ds = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_create_fixed_length_windows)(
            ds,
            start_offset_samples,
            stop_offset_samples,
            window_size_samples,
            window_stride_samples,
            drop_last_window_for_internal,
            mapping,
            preload,
            drop_bad_windows,
            picks,
            reject,
            flat,
            targets_from,
            last_target_only,
            lazy_metadata,
            on_missing,
            use_mne_epochs,
            verbose,
        )
        for ds in concat_ds.datasets
    )
    return BaseConcatDataset(list_of_windows_ds)


def _event_names(annotations):
    """Sorted descriptions that can be events: MNE never makes events of ``BAD`` and
    ``EDGE`` annotations."""
    names = np.unique(annotations.description)
    return [n for n in names if not n.upper().startswith(("BAD", "EDGE"))]


def _infer_mapping(concat_ds):
    # built once here so parallel workers do not each start counting from 0
    mapping: dict[str, int] = dict()
    for ds in concat_ds.datasets:
        for event_name in _event_names(ds.raw.annotations):
            if event_name not in mapping:
                mapping[event_name] = len(mapping)
    return mapping


def _create_windows_from_events(
    ds,
    infer_mapping,
    infer_window_size_stride,
    trial_start_offset_samples,
    trial_stop_offset_samples,
    window_size_samples=None,
    window_stride_samples=None,
    drop_last_window=False,
    mapping=None,
    preload=False,
    drop_bad_windows=True,
    picks=None,
    reject=None,
    flat=None,
    on_missing="error",
    accepted_bads_ratio=0.0,
    verbose="error",
    use_mne_epochs=False,
    on_overlapping_events: Literal["raise", "warn", "ignore"] = "raise",
):
    """Create WindowsDataset from RawDataset based on events.

    Parameters
    ----------
    ds : RawDataset
        Dataset containing continuous data and description.
    infer_mapping : bool
        If True, add the event descriptions of ``ds`` missing from ``mapping``
        to it with increasing integers. `create_windows_from_events` already
        fills the mapping from all datasets before calling this function.
    infer_window_size_stride : bool
        If True, infer the stride from the original trial size of the first
        trial and trial_start_offset_samples and trial_stop_offset_samples.

    See `create_windows_from_events` for description of other parameters.

    Returns
    -------
    EEGWindowsDataset :
        Windowed dataset.
    """
    # catch window_kwargs to store to dataset
    window_kwargs = [
        (create_windows_from_events.__name__, _get_windowing_kwargs(locals())),
    ]
    if infer_mapping:
        unique_events = _event_names(ds.raw.annotations)
        new_unique_events = [x for x in unique_events if x not in mapping]
        # mapping event descriptions to integers from 0 on
        max_id_existing_mapping = len(mapping)
        mapping.update(
            {
                event_name: i_event_type + max_id_existing_mapping
                for i_event_type, event_name in enumerate(new_unique_events)
            }
        )

    # MNE requires unique event IDs even when annotations share a training target.
    event_mapping = mapping
    if len(set(mapping.values())) < len(mapping):
        event_mapping = {name: i for i, name in enumerate(mapping)}
    events, events_id = mne.events_from_annotations(
        ds.raw, event_mapping, verbose=verbose
    )
    targets = {code: mapping[name] for name, code in events_id.items()}
    onsets = events[:, 0]
    ann = ds.raw.annotations
    filtered_annotations = [
        (i, annotation)
        for i, annotation in enumerate(ann)
        if annotation["description"] in events_id
    ]
    source_annotation_rows = np.array([i for i, _ in filtered_annotations], dtype=int)
    # Onsets are relative to the beginning of the recording
    filtered_durations = np.array(
        [annotation["duration"] for _, annotation in filtered_annotations]
    )

    extras = None
    if hasattr(ann, "extras"):
        extras = [annotation["extras"] for _, annotation in filtered_annotations]
        if not any(extras):
            extras = None

    stops = onsets + np.round(filtered_durations * ds.raw.info["sfreq"]).astype(int)
    # XXX This could probably be simplified by using chunk_duration in
    #     `events_from_annotations`

    last_samp = ds.raw.first_samp + ds.raw.n_times - 1
    # Check every trial, not only the last one: an earlier, longer trial can
    # also run past the end. With per-event-type offsets, each trial gets the
    # offset of its own event type.
    if isinstance(trial_stop_offset_samples, dict):
        code_to_name = {code: name for name, code in events_id.items()}
        stop_offsets = np.array(
            [trial_stop_offset_samples[code_to_name[code]] for code in events[:, 2]],
            dtype=int,
        )
    else:
        stop_offsets = np.full(len(stops), trial_stop_offset_samples, dtype=int)
    # `stops` is used exclusively (i.e. `start:stop`), so add back 1
    too_late = np.flatnonzero(stops + stop_offsets > last_samp + 1)
    if len(too_late):
        i_trial = too_late[0]
        trial = "last trial" if i_trial == len(stops) - 1 else f"trial {i_trial}"
        raise ValueError(
            f'"trial_stop_offset_samples" too large. Stop of {trial} '
            f'({stops[i_trial]}) + "trial_stop_offset_samples" '
            f"({stop_offsets[i_trial]}) must be smaller than length of"
            f" recording ({len(ds)})."
        )

    if isinstance(trial_start_offset_samples, dict):
        # Per-event-type windowing: skip inference, group by event type
        description = events[:, -1]

        if not use_mne_epochs:
            onsets = onsets - ds.raw.first_samp
            stops = stops - ds.raw.first_samp

        # As with scalar parameters, the ratio counts all trials of the recording.
        start_offsets = np.array(
            [trial_start_offset_samples[code_to_name[code]] for code in description],
            dtype=int,
        )
        _check_short_trials(
            (stops + stop_offsets) - (onsets + start_offsets),
            window_size_samples,
            accepted_bads_ratio,
        )

        all_i_trials = []
        all_i_window_in_trials = []
        all_starts: list[int] = []
        all_stops: list[int] = []

        for event_name, event_code in events_id.items():
            mask = description == event_code
            if not np.any(mask):
                continue
            type_onsets = onsets[mask]
            type_stops = stops[mask]
            orig_indices = np.where(mask)[0]

            start_off = trial_start_offset_samples[event_name]
            stop_off = trial_stop_offset_samples[event_name]
            stride = window_stride_samples[event_name]

            # _compute_window_inds drops trials whose effective duration is
            # smaller than window_size_samples (subject to accepted_bads_ratio).
            # Its returned i_trials index into the *post-filter* array, so we
            # must apply the same mask to orig_indices before mapping.
            eff_starts = type_onsets + start_off
            eff_stops = type_stops + stop_off
            good_mask = ~(window_size_samples > (eff_stops - eff_starts))
            orig_indices_good = orig_indices[good_mask]

            type_i_trials, type_i_win, type_starts, type_stops = _compute_window_inds(
                type_onsets.copy(),
                type_stops.copy(),
                start_off,
                stop_off,
                window_size_samples,
                stride,
                drop_last_window,
                accepted_bads_ratio=1.0,  # checked above
            )
            # Map local trial indices back to global event indices.
            # type_i_trials index into orig_indices_good (bad trials removed).
            mapped_i_trials = [orig_indices_good[i] for i in type_i_trials]
            all_i_trials.extend(mapped_i_trials)
            all_i_window_in_trials.extend(type_i_win)
            all_starts.extend(
                type_starts if isinstance(type_starts, list) else type_starts.tolist()
            )
            all_stops.extend(
                type_stops if isinstance(type_stops, list) else type_stops.tolist()
            )

        # Sort trials by their first window, keeping each trial's windows together
        first_starts = pd.Series(all_starts).groupby(all_i_trials).transform("min")
        sort_order = np.lexsort((all_i_trials, first_starts))
        i_trials = [all_i_trials[i] for i in sort_order]
        i_window_in_trials = [all_i_window_in_trials[i] for i in sort_order]
        starts = [all_starts[i] for i in sort_order]
        stops = np.array([all_stops[i] for i in sort_order])
    else:
        if infer_window_size_stride:
            # window size is trial size
            if window_size_samples is None:
                window_size_samples = (
                    stops[0]
                    + trial_stop_offset_samples
                    - (onsets[0] + trial_start_offset_samples)
                )
                window_stride_samples = window_size_samples
            this_trial_sizes = (stops + trial_stop_offset_samples) - (
                onsets + trial_start_offset_samples
            )
            # Maybe actually this is not necessary?
            # We could also just say we just assume window size=trial size
            # in case not given, without this condition...
            # but then would have to change functions overall
            checker_trials_size = this_trial_sizes == window_size_samples

            if not np.all(checker_trials_size):
                trials_drops = int(len(this_trial_sizes) - sum(checker_trials_size))
                warnings.warn(
                    f"Dropping trials with different windows size {trials_drops}",
                )
                events = events[checker_trials_size]
                onsets = onsets[checker_trials_size]
                stops = stops[checker_trials_size]
                source_annotation_rows = source_annotation_rows[checker_trials_size]
                if extras is not None:
                    extras = [e for i, e in enumerate(extras) if checker_trials_size[i]]
        description = events[:, -1]

        if not use_mne_epochs:
            onsets = onsets - ds.raw.first_samp
            stops = stops - ds.raw.first_samp
        good_event_indices = np.flatnonzero(
            window_size_samples
            <= (stops + trial_stop_offset_samples)
            - (onsets + trial_start_offset_samples)
        )
        i_trials, i_window_in_trials, starts, stops = _compute_window_inds(
            onsets,
            stops,
            trial_start_offset_samples,
            trial_stop_offset_samples,
            window_size_samples,
            window_stride_samples,
            drop_last_window,
            accepted_bads_ratio,
        )
        i_trials = [good_event_indices[i_trial] for i_trial in i_trials]

    # If every trial was shorter than the requested window, the accepted
    # bad-trial ratio may have allowed _compute_window_inds to drop them all.
    # Fail here with the relevant windowing parameters instead of building a
    # malformed one-dimensional empty events array below.
    if len(events) and not len(starts):
        raise ValueError(
            "No windows could be created because all trials were dropped: "
            f"window_size_samples={window_size_samples} exceeds every trial's "
            f"effective duration and accepted_bads_ratio={accepted_bads_ratio}."
        )

    # A window starting before the recording would be empty; mne.Epochs
    # instead drops such windows (``NO_DATA`` in its drop log), as before.
    if not use_mne_epochs and len(starts) and np.min(starts) < 0:
        raise ValueError(
            '"trial_start_offset_samples" too small. A window would start '
            f"{-np.min(starts)} samples before the start of the recording."
        )

    if (on_overlapping_events != "ignore") and any(np.diff(starts) <= 0):
        msg = "Overlapping trials detected. You can ignore, warn, or raise an error, using the on_overlapping_events argument."
        if on_overlapping_events == "raise":
            raise ValueError(msg)
        if on_overlapping_events == "warn":
            warnings.warn(msg)

    events = [
        [start, window_size_samples, description[i_trials[i_start]]]
        for i_start, start in enumerate(starts)
    ]
    events = np.array(events)

    description = events[:, -1]
    emptied = [name for name, code in events_id.items() if code not in description]
    if emptied:
        warnings.warn(f"All trials of {emptied} were dropped: they are too short.")
        # mne.Epochs would look for these events and not find them
        events_id = {k: v for k, v in events_id.items() if k not in emptied}

    if extras is not None:
        extras = [extras[i_trials[i_start]] for i_start in range(len(starts))]

    metadata = pd.DataFrame(
        {
            "i_window_in_trial": i_window_in_trials,
            "i_trial_in_dataset": source_annotation_rows[
                np.asarray(i_trials, dtype=int)
            ],
            "i_start_in_trial": starts,
            "i_stop_in_trial": stops,
            "target": [targets[code] for code in description],
        }
    )
    if extras is not None:
        extras_df = pd.DataFrame([dict(extra) for extra in extras])
        if forbidden_cols := set(metadata.columns).intersection(extras_df.columns):
            warnings.warn(
                f"Dropping extra columns that conflict with windowing metadata: {forbidden_cols}"
            )
            extras_df = extras_df.drop(columns=forbidden_cols)
        metadata = pd.concat([metadata, extras_df.reset_index(drop=True)], axis=1)

    if use_mne_epochs:
        # window size - 1, since tmax is inclusive
        mne_epochs = mne.Epochs(
            ds.raw,
            events,
            events_id,
            baseline=None,
            tmin=0,
            tmax=(window_size_samples - 1) / ds.raw.info["sfreq"],
            metadata=metadata,
            preload=preload,
            picks=picks,
            reject=reject,
            flat=flat,
            on_missing=on_missing,
            verbose=verbose,
        )
        if drop_bad_windows:
            mne_epochs.drop_bad()
        windows_ds = WindowsDataset(
            mne_epochs,
            ds.description,
        )
    else:
        windows_ds = EEGWindowsDataset(
            ds.raw,
            metadata=metadata,
            description=ds.description,
        )
    # add window_kwargs and raw_preproc_kwargs to windows dataset
    setattr(windows_ds, "window_kwargs", window_kwargs)
    kwargs_name = "raw_preproc_kwargs"
    if hasattr(ds, kwargs_name):
        setattr(windows_ds, kwargs_name, getattr(ds, kwargs_name))
    return windows_ds


def _create_fixed_length_windows(
    ds,
    start_offset_samples,
    stop_offset_samples,
    window_size_samples,
    window_stride_samples,
    drop_last_window,
    mapping=None,
    preload=False,
    drop_bad_windows=True,
    picks=None,
    reject=None,
    flat=None,
    targets_from="metadata",
    last_target_only=True,
    lazy_metadata=False,
    on_missing="error",
    use_mne_epochs=False,
    verbose="error",
):
    """Create WindowsDataset from RawDataset with sliding windows.

    Parameters
    ----------
    ds : RawDataset
        Dataset containing continuous data and description.

    See `create_fixed_length_windows` for description of other parameters.

    Returns
    -------
    WindowsDataset :
        Windowed dataset.
    """
    # catch window_kwargs to store to dataset
    window_kwargs = [
        (create_fixed_length_windows.__name__, _get_windowing_kwargs(locals())),
    ]
    stop = ds.raw.n_times if stop_offset_samples is None else stop_offset_samples
    # A window outside the recording would be empty or truncated; mne.Epochs
    # instead drops the windows that start before the recording, as before.
    if start_offset_samples < 0 and not use_mne_epochs:
        raise ValueError(
            f"start_offset_samples ({start_offset_samples}) must be at least 0 "
            "with use_mne_epochs=False."
        )
    if stop > ds.raw.n_times:
        raise ValueError(
            f"stop_offset_samples ({stop}) must not exceed the length of the "
            f"recording ({ds.raw.n_times} samples)."
        )

    # assume window should be whole recording
    if window_size_samples is None:
        window_size_samples = stop - start_offset_samples
    if window_stride_samples is None:
        window_stride_samples = window_size_samples

    last_potential_start = stop - window_size_samples
    # The caller only compares the window size with the whole recording. A
    # window that does not fit between the offsets leaves no valid start.
    if last_potential_start < start_offset_samples:
        raise ValueError(
            f"Window size {window_size_samples} exceeds the "
            f"{stop - start_offset_samples} samples between "
            f"start_offset_samples ({start_offset_samples}) and "
            f"stop_offset_samples ({stop})."
        )

    # get targets from dataset description if they exist
    target = -1 if ds.target_name is None else ds.description[ds.target_name]
    # in case of multiple targets: a list, as RawDataset returns, which the
    # DataLoader can collate (a pandas Series cannot)
    if isinstance(target, pd.Series):
        target = target.to_list()
        if mapping is not None:
            # Plain comprehension instead of Series.replace(mapping):
            # replace() emits a pandas FutureWarning about silent downcasting.
            target = [mapping.get(v, v) for v in target]
    # in case of single value target
    elif mapping is not None:
        target = mapping[target]

    if lazy_metadata:
        factory = _FixedLengthWindowFunctions(
            start_offset_samples,
            last_potential_start,
            window_stride_samples,
            window_size_samples,
            target,
        )
        metadata = _LazyDataFrame(
            length=factory.length,
            functions={
                "i_window_in_trial": factory.i_window_in_trial,
                "i_start_in_trial": factory.i_start_in_trial,
                "i_stop_in_trial": factory.i_stop_in_trial,
                "target": factory.target,
            },
            columns=[
                "i_window_in_trial",
                "i_start_in_trial",
                "i_stop_in_trial",
                "target",
            ],
        )
    else:
        # already includes last incomplete window start
        starts = np.arange(
            start_offset_samples, last_potential_start + 1, window_stride_samples
        )

        if not drop_last_window and starts[-1] < last_potential_start:
            # if last window does not end at trial stop, make it stop there
            starts = np.append(starts, last_potential_start)

        metadata = pd.DataFrame(
            {
                "i_window_in_trial": np.arange(len(starts)),
                "i_start_in_trial": starts,
                "i_stop_in_trial": starts + window_size_samples,
                "target": len(starts) * [target],
            }
        )

    if use_mne_epochs:
        # Construct synthetic events for mne.Epochs
        events = np.column_stack(
            [
                starts + ds.raw.first_samp,
                np.zeros(len(starts), dtype=int),
                np.ones(len(starts), dtype=int),
            ]
        )
        events_id = {"window": 1}
        # window size - 1, since tmax is inclusive
        mne_epochs = mne.Epochs(
            ds.raw,
            events,
            events_id,
            baseline=None,
            tmin=0,
            tmax=(window_size_samples - 1) / ds.raw.info["sfreq"],
            metadata=metadata,
            preload=preload,
            picks=picks,
            reject=reject,
            flat=flat,
            on_missing=on_missing,
            verbose=verbose,
        )
        if drop_bad_windows:
            mne_epochs.drop_bad()
        windows_ds = WindowsDataset(
            mne_epochs,
            ds.description,
            targets_from=targets_from,
            last_target_only=last_target_only,
        )
    else:
        windows_ds = EEGWindowsDataset(
            ds.raw,
            metadata=metadata,
            description=ds.description,
            targets_from=targets_from,
            last_target_only=last_target_only,
        )
    window_kwargs.append(
        (
            type(windows_ds).__name__,
            {"targets_from": targets_from, "last_target_only": last_target_only},
        )
    )
    # add window_kwargs and raw_preproc_kwargs to windows dataset
    setattr(windows_ds, "window_kwargs", window_kwargs)
    kwargs_name = "raw_preproc_kwargs"
    if hasattr(ds, kwargs_name):
        setattr(windows_ds, kwargs_name, getattr(ds, kwargs_name))
    return windows_ds


def create_windows_from_target_channels(
    concat_ds: BaseConcatDataset[RawDataset],
    window_size_samples: int | None = None,
    preload: bool = False,
    picks: str | Sequence[int] | Sequence[str] | None = None,
    reject: dict | None = None,
    flat: dict | None = None,
    n_jobs: int = 1,
    last_target_only: bool = True,
    verbose: bool | str | int | None = "error",
) -> BaseConcatDataset[EEGWindowsDataset]:
    """Create windows ending at non-``NaN`` samples in ``misc`` target channels.

    Parameters
    ----------
    concat_ds : BaseConcatDataset[RawDataset]
        Concatenated raw datasets containing ``misc`` target channels.
    window_size_samples : int | None
        Window length in samples. Must be an integer; ``None`` raises an error.
    preload, picks, reject, flat, verbose
        Recorded in ``window_kwargs`` for serialization; unused during windowing.
    n_jobs : int
        Number of parallel jobs across recordings.
    last_target_only : bool
        If ``True``, use only the final target sample of each window; otherwise
        return the full target time series of the window.

    Returns
    -------
    BaseConcatDataset[EEGWindowsDataset]
        Windowed datasets reading targets from ``misc`` channels.
    """
    # Every window ends at a target, so there is no size to infer from None.
    if window_size_samples is None:
        raise ValueError("window_size_samples must be an int, got None.")
    _check_windowing_arguments(0, 0, window_size_samples, window_size_samples)
    list_of_windows_ds = Parallel(n_jobs=n_jobs)(
        delayed(_create_windows_from_target_channels)(
            ds,
            window_size_samples,
            preload,
            picks,
            reject,
            flat,
            last_target_only,
            "error",
            verbose,
        )
        for ds in concat_ds.datasets
    )
    return BaseConcatDataset(list_of_windows_ds)


def _create_windows_from_target_channels(
    ds,
    window_size_samples,
    preload=False,
    picks=None,
    reject=None,
    flat=None,
    last_target_only=True,
    on_missing="error",
    verbose="error",
):
    """Create WindowsDataset from RawDataset using targets `misc` channels from mne.Raw.

    Parameters
    ----------
    ds : RawDataset
        Dataset containing continuous data and description.

    See `create_fixed_length_windows` for description of other parameters.

    Returns
    -------
    WindowsDataset :
        Windowed dataset.
    """
    window_kwargs = [
        (create_windows_from_target_channels.__name__, _get_windowing_kwargs(locals())),
    ]
    # picks="misc" raises for an EEG channel that is named "misc"
    target = ds.raw.get_data(picks=np.flatnonzero(_misc_mask(ds.raw.info)))

    # check all misc channels for valid targets, not just the first one.
    # when multiple target channels exist, some may have values at timepoints
    # where others are nan. using any() across channels catches all of them.
    has_target = np.any(~np.isnan(target), axis=0)
    stops = np.nonzero(has_target)[0] + 1
    stops = stops[stops >= window_size_samples]
    stops = stops.astype(int)
    metadata = pd.DataFrame(
        {
            "i_window_in_trial": np.arange(len(stops)),
            "i_start_in_trial": stops - window_size_samples,
            "i_stop_in_trial": stops,
            "target": len(stops) * [target],
        }
    )

    targets_from = "channels"
    window_kwargs.append(
        (
            EEGWindowsDataset.__name__,
            {"targets_from": targets_from, "last_target_only": last_target_only},
        )
    )
    windows_ds = EEGWindowsDataset(
        ds.raw,
        metadata=metadata,
        description=ds.description,
        targets_from=targets_from,
        last_target_only=last_target_only,
    )
    setattr(windows_ds, "window_kwargs", window_kwargs)
    kwargs_name = "raw_preproc_kwargs"
    if hasattr(ds, kwargs_name):
        setattr(windows_ds, kwargs_name, getattr(ds, kwargs_name))
    return windows_ds


def _check_short_trials(durations, size, accepted_bads_ratio):
    """Mask of the trials shorter than ``size``; raise if there are too many."""
    bads_mask = size > durations
    if sum(bads_mask) > accepted_bads_ratio * len(durations):
        current_ratio = sum(bads_mask) / len(durations)
        raise ValueError(
            f"Window size {size} exceeds trial duration "
            f"({durations.min()}) for too many trials "
            f"({current_ratio * 100}%). Set "
            f"accepted_bads_ratio to at least {current_ratio} "
            "and restart training to be able to continue."
        )
    return bads_mask


def _compute_window_inds(
    starts,
    stops,
    start_offset,
    stop_offset,
    size,
    stride,
    drop_last_window,
    accepted_bads_ratio,
):
    """Compute window start and stop indices.

    Create window starts from trial onsets (shifted by start_offset) to trial
    end (shifted by stop_offset) separated by stride, as long as window size
    fits into trial.

    Parameters
    ----------
    starts: array-like
        Trial starts in samples.
    stops: array-like
        Trial stops in samples.
    start_offset: int
        Start offset from original trial onsets in samples.
    stop_offset: int
        Stop offset from original trial stop in samples.
    size: int
        Window size.
    stride: int
        Stride between windows.
    drop_last_window: bool
        Toggles of shifting last window within range or dropping last samples.
    accepted_bads_ratio: float
        Acceptable proportion of bad trials within a raw. If the number of
        trials whose length is exceeded by the window size is smaller than
        this, then only the corresponding trials are dropped, but the
        computation continues. Otherwise, an error is raised.

    Returns
    -------
    result_lists: (list, list, list, list)
        Trial, i_window_in_trial, start sample and stop sample of windows.
    """
    starts = np.array([starts]) if isinstance(starts, int) else starts
    stops = np.array([stops]) if isinstance(stops, int) else stops

    starts += start_offset
    stops += stop_offset
    bads_mask = _check_short_trials(stops - starts, size, accepted_bads_ratio)
    if any(bads_mask):
        min_duration = (stops - starts).min()
        starts = starts[np.logical_not(bads_mask)]
        stops = stops[np.logical_not(bads_mask)]
        warnings.warn(
            f"Trials {np.where(bads_mask)[0]} are being dropped as the "
            f"window size ({size}) exceeds their duration {min_duration}."
        )

    i_window_in_trials, i_trials, window_starts = [], [], []
    for start_i, (start, stop) in enumerate(zip(starts, stops)):
        # Generate possible window starts, with given stride, between original
        # trial onsets and stops (shifted by start_offset and stop_offset,
        # respectively)
        possible_starts = np.arange(start, stop, stride)

        # Possible window start is actually a start, if window size fits in
        # trial start and stop
        for i_window, s in enumerate(possible_starts):
            if (s + size) <= stop:
                window_starts.append(s)
                i_window_in_trials.append(i_window)
                i_trials.append(start_i)

        # If the last window start + window size is not the same as
        # stop + stop_offset, create another window that overlaps and stops
        # at onset + stop_offset
        if not drop_last_window:
            if window_starts[-1] + size != stop:
                window_starts.append(stop - size)
                i_window_in_trials.append(i_window_in_trials[-1] + 1)
                i_trials.append(start_i)

    # Set window stops to be event stops (rather than trial stops)
    window_stops = np.array(window_starts) + size
    if not (len(i_window_in_trials) == len(window_starts) == len(window_stops)):
        raise ValueError(
            f"{len(i_window_in_trials)} == {len(window_starts)} == {len(window_stops)}"
        )

    return i_trials, i_window_in_trials, window_starts, window_stops


def _check_windowing_arguments(
    trial_start_offset_samples,
    trial_stop_offset_samples,
    window_size_samples,
    window_stride_samples,
):
    def _is_int_or_none(v, allow_none=False):
        if allow_none and v is None:
            return True
        # bool is an int subclass, but True is not a sample count.
        return isinstance(v, (int, np.integer)) and not isinstance(v, bool)

    def _is_int_or_dict(v, allow_none=False):
        if isinstance(v, dict):
            return all(_is_int_or_none(val) for val in v.values())
        return _is_int_or_none(v, allow_none=allow_none)

    # ValueError rather than assert: python -O would drop these checks.
    if not _is_int_or_dict(trial_start_offset_samples):
        raise ValueError(
            "trial_start_offset_samples must be an int or a dict[str, int], "
            f"got {trial_start_offset_samples!r}."
        )
    if not _is_int_or_dict(trial_stop_offset_samples, allow_none=True):
        raise ValueError(
            "trial_stop_offset_samples must be an int, None, or a dict[str, int], "
            f"got {trial_stop_offset_samples!r}."
        )
    if not _is_int_or_none(window_size_samples, allow_none=True):
        raise ValueError(
            f"window_size_samples must be an int or None, got {window_size_samples!r}."
        )
    if not _is_int_or_dict(window_stride_samples, allow_none=True):
        raise ValueError(
            "window_stride_samples must be an int, None, or a dict[str, int], "
            f"got {window_stride_samples!r}."
        )

    # When stride is a dict, window_size_samples must be provided
    stride_is_none = (
        window_stride_samples is None
        if not isinstance(window_stride_samples, dict)
        else False
    )
    if (window_size_samples is None) != stride_is_none:
        raise ValueError(
            "window_size_samples and window_stride_samples must both be None or both "
            f"be set (a dict stride needs a window size), got {window_size_samples!r} "
            f"and {window_stride_samples!r}."
        )

    if window_size_samples is not None:
        if window_size_samples <= 0:
            raise ValueError(
                f"window_size_samples must be > 0, got {window_size_samples}."
            )
        strides = (
            window_stride_samples.values()
            if isinstance(window_stride_samples, dict)
            else [window_stride_samples]
        )
        if any(v <= 0 for v in strides):
            raise ValueError(
                f"window_stride_samples must be > 0, got {window_stride_samples}."
            )


def _check_and_set_fixed_length_window_arguments(
    start_offset_samples,
    stop_offset_samples,
    window_size_samples,
    window_stride_samples,
    on_last_window,
    lazy_metadata,
):
    """Raises warnings for incorrect input arguments and will set correct default values for
    stop_offset_samples, window_stride_samples & on_last_window, if necessary.
    """
    # default stride to window size for non-overlapping windows
    if window_size_samples is not None and window_stride_samples is None:
        window_stride_samples = window_size_samples
        if on_last_window is None:
            on_last_window = "drop"

    _check_windowing_arguments(
        start_offset_samples,
        stop_offset_samples,
        window_size_samples,
        window_stride_samples,
    )
    # The shared check allows dicts for the events windower only.
    for name, value in [
        ("start_offset_samples", start_offset_samples),
        ("stop_offset_samples", stop_offset_samples),
        ("window_stride_samples", window_stride_samples),
    ]:
        if isinstance(value, dict):
            raise ValueError(
                f"{name} must be an int for fixed-length windows, got {value!r}."
            )

    if stop_offset_samples == 0:
        warnings.warn(
            "Meaning of `trial_stop_offset_samples`=0 has changed, use `None` "
            "to indicate end of trial/recording. Using `None`."
        )
        stop_offset_samples = None

    if start_offset_samples != 0 or stop_offset_samples is not None:
        warnings.warn(
            "Usage of offset_sample args in create_fixed_length_windows is deprecated and"
            " will be removed in future versions. Please use "
            'braindecode.preprocessing.preprocess.Preprocessor("crop", tmin, tmax)'
            " instead."
        )

    if (
        window_size_samples is not None
        and window_stride_samples is not None
        and on_last_window is None
    ):
        raise ValueError(
            "on_last_window must be set if both window_size_samples & "
            "window_stride_samples have also been set. "
            "Use 'drop' or 'overlap'."
        )
    if (
        window_size_samples is None
        and window_stride_samples is None
        and on_last_window is not None
    ):
        on_last_window = None

    assert (
        (window_size_samples is None)
        == (window_stride_samples is None)
        == (on_last_window is None)
    )
    if on_last_window != "drop" and lazy_metadata:
        raise ValueError(
            "Cannot use on_last_window other than 'drop' with lazy_metadata=True."
        )
    return stop_offset_samples, window_stride_samples, on_last_window


def _get_windowing_kwargs(windowing_func_locals):
    input_kwargs = windowing_func_locals
    input_kwargs.pop("ds")
    windowing_kwargs = {k: v for k, v in input_kwargs.items()}
    return windowing_kwargs
