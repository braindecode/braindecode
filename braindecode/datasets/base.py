"""Dataset classes."""

# Authors: Hubert Banville <hubert.jbanville@gmail.com>
#          Lukas Gemein <l.gemein@gmail.com>
#          Simon Brandt <simonbrandt@protonmail.com>
#          David Sabbagh <dav.sabbagh@gmail.com>
#          Robin Schirrmeister <robintibor@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#
# License: BSD (3-clause)

from __future__ import annotations

import bisect
import json
import operator
import os
import shutil
import warnings
from abc import abstractmethod
from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from glob import glob
from operator import attrgetter
from pathlib import Path
from typing import Any, Generic, Iterable, no_type_check

import mne
import mne.io
import numpy as np
import pandas as pd
from mne.io.constants import FIFF
from mne.utils.docs import deprecated
from numpy.typing import NDArray
from torch.utils.data import ConcatDataset, Dataset, IterableDataset
from typing_extensions import TypeVar

from ._io import (  # noqa: F401
    _COALESCED_MAX_BYTES,
    _compact_fif_tags,
    _FifTagTable,
    _get_zarr,
    _read_fif_window,
    _zarr_to_memmap,
    _ZarrMixin,
)
from ._notebook_viewer import plot as _viewer_plot
from ._repr import (  # noqa: F401
    _build_windowed_repr,
    _concat_metadata_summary,
    _metadata_summary,
    _ReprBuilder,
)
from .bids.hub import HubDatasetMixin
from .bids.hub_io import _epochs_from_zarr, _raw_from_zarr
from .registry import register_dataset


def _create_description(description) -> pd.Series:
    if description is not None:
        if not isinstance(description, pd.Series) and not isinstance(description, dict):
            raise ValueError(
                f"'{description}' has to be either a pandas.Series or a dict."
            )
        if isinstance(description, dict):
            description = pd.Series(description)
    return description


def _channel_info(mne_obj):
    """Extract (n_ch, type_str, sfreq) from an mne object or mne.Info."""
    info = mne_obj if isinstance(mne_obj, mne.Info) else mne_obj.info
    n_ch = info["nchan"]
    sfreq = info["sfreq"]
    ch_types = info.get_channel_types()
    type_counts = Counter(ch_types)
    type_str = ", ".join(f"{cnt} {t.upper()}" for t, cnt in sorted(type_counts.items()))
    return n_ch, type_str, sfreq


def _misc_mask(info):
    """Boolean mask ``(n_chans,)`` of the ``misc`` channels, which hold the targets.

    Reads the FIFF kind of each channel, ``FIFFV_MISC_CH`` being the only kind of
    type ``misc``, from an ``mne.Info`` or from the JSON form of Info that lazy Zarr
    stores hold, so no Info is built. There a kind is a ``{"value": int, ...}``
    dict, or a bare int when it was not an mne ``NamedInt``.
    """
    kinds = [ch["kind"] for ch in info["chs"]]
    kinds = [kind["value"] if isinstance(kind, dict) else kind for kind in kinds]
    return np.asarray(kinds) == FIFF.FIFFV_MISC_CH


def _split_channel_targets(X, info, last_target_only):
    """Split a window ``X: (n_chans, n_times)`` into its signal and its targets.

    The targets are the ``misc`` channels of ``info`` (an ``mne.Info`` or the stored
    one, so a lazy recording is not read): their last sample ``(n_misc,)`` if
    ``last_target_only``, else all of them ``(n_misc, n_times)``. The signal keeps
    the other rows ``(n_chans - n_misc, n_times)``. Raises ``ValueError`` if
    ``info`` has no ``misc`` channel.

    Returns
    -------
    X, y
        Signal and targets.
    """
    misc_mask = _misc_mask(info)
    y = X[misc_mask, -1] if last_target_only else X[misc_mask]
    if not len(y):
        raise ValueError(
            "targets_from='channels' needs a misc channel, but this window has "
            "none (was it removed by preprocessing?)"
        )
    return X[~misc_mask], y


def _check_window_targets(targets_from, info):
    if targets_from not in ("metadata", "channels"):
        raise ValueError("Wrong value for parameter `targets_from`.")
    if targets_from == "channels" and not _misc_mask(info).any():
        raise ValueError(
            "targets_from='channels' requires a misc channel in the selected channels."
        )
    return targets_from


def _compute_ch_pos(info, targets_from):
    """Return ``(n_ch, 3)`` float32 electrode positions aligned to ``X``'s rows.

    Positions are the MNE head-frame coordinates ``info["chs"][i]["loc"][:3]``
    (meters) -- the same representation braindecode models already consume (see
    e.g. ``signal_jepa``/``REVE``). When ``targets_from != "metadata"`` the
    window's misc channels are dropped from ``X`` in ``__getitem__``, so the
    matching misc rows are dropped here too. ``info`` is an ``mne.Info`` or the
    stored one of a lazy dataset. Emits a one-time ``UserWarning`` if no channel
    carries a real position (no montage set).
    """
    pos = np.asarray([ch["loc"][:3] for ch in info["chs"]], dtype="float32")
    if targets_from != "metadata":
        pos = pos[~_misc_mask(info)]
    has_pos = np.isfinite(pos).all(axis=1) & np.any(pos != 0, axis=1)
    if pos.size and not has_pos.any():
        warnings.warn(
            "Returning channel positions but no montage is set: all positions "
            "are zero/non-finite. Call ``raw.set_montage(...)`` (or set a "
            "montage during preprocessing) before enabling ``return_ch_pos``.",
            UserWarning,
        )
    return pos


_TAG_ROW = attrgetter("kind", "type", "size", "next", "pos")


def _window_info(crop_inds, sfreq):
    """Extract window size from crop indices.

    Returns (win_samples, win_secs) or None if crop_inds is empty.
    """
    if len(crop_inds) == 0:
        return None
    # np.asarray: with lazy_metadata=True, a row of crop_inds is a pd.Series
    # labelled by column name, so first[2] would look up a label, not a position
    first = np.asarray(crop_inds[0])
    win_samples = int(first[2] - first[1])
    win_secs = win_samples / sfreq
    return win_samples, win_secs


def _metadata_frame(metadata):
    """Window metadata as a DataFrame, built row by row if it is lazy."""
    if isinstance(metadata, pd.DataFrame):
        return metadata
    # lazy_metadata=True windows hold a _LazyDataFrame
    return pd.DataFrame(
        {
            col: [metadata.loc[i, col] for i in range(len(metadata))]
            for col in metadata.columns
        }
    )


class RecordDataset(Dataset[tuple[np.ndarray, int | str, tuple[int, int, int]]]):
    """Base class for single-recording Braindecode datasets.

    Parameters
    ----------
    description : dict | pandas.Series | None
        Recording or subject metadata.
    transform : callable | None
        On-the-fly transform applied to each sample or window.
    """

    def __init__(
        self,
        description: dict | pd.Series | None = None,
        transform: Callable | None = None,
    ) -> None:
        self._description = _create_description(description)
        self.transform = transform
        # Opt-in: when True, ``__getitem__`` appends channel positions (n_ch, 3).
        # Default off keeps the public ``(X, y, crop_inds)`` contract intact.
        self.return_ch_pos = False
        self._ch_pos = None

    @abstractmethod
    def __len__(self) -> int:
        pass

    @property
    def description(self) -> pd.Series:
        return self._description

    def set_description(
        self, description: dict | pd.Series, overwrite: bool = False
    ) -> None:
        """Update (add or overwrite) the dataset description.

        Parameters
        ----------
        description : dict | pd.Series
            Description in the form key: value.
        overwrite : bool
            Has to be True if a key in description already exists in the
            dataset description.
        """
        description = _create_description(description)
        if self.description is None:
            self._description = description
        else:
            for key, value in description.items():
                # if the key is already in the existing description, drop it
                if key in self._description:
                    assert overwrite, (
                        f"'{key}' already in description. Please "
                        f"rename or set overwrite to True."
                    )
                    # drop on a copy: windows datasets share the description
                    # Series of the dataset they were created from
                    self._description = self._description.drop(key)
            self._description = pd.concat([self.description, description])

    @property
    def transform(self) -> Callable | None:
        return self._transform

    @transform.setter
    def transform(self, value: Callable | None) -> None:
        if value is not None and not callable(value):
            raise ValueError("Transform needs to be a callable.")
        self._transform = value

    def _build_repr(self):
        return _ReprBuilder(type(self).__name__)

    def __repr__(self) -> str:
        return self._build_repr().to_repr()

    def _repr_html_(self):
        return self._build_repr().to_html()


# Type of the datasets contained in BaseConcatDataset
T = TypeVar("T", bound=RecordDataset)


@register_dataset
class RawDataset(_ZarrMixin, RecordDataset):
    """Returns samples from an mne.io.Raw object along with a target.

    Dataset which serves samples from an mne.io.Raw object along with a target.
    The target is unique for the dataset, and is obtained through the
    `description` attribute.

    Parameters
    ----------
    raw : mne.io.Raw
        Continuous data.
    description : dict | pandas.Series | None
        Holds additional description about the continuous signal / subject.
    target_name : str | tuple | None
        Name(s) of the index in `description` that should be used to provide the
        target (e.g., to be used in a prediction task later on).
    transform : callable | None
        On-the-fly transform applied to the example before it is returned.
    """

    _raw = None  # Older lazy pickles omit the unmaterialized MNE object.

    def __init__(
        self,
        raw: mne.io.BaseRaw,
        description: dict | pd.Series | None = None,
        target_name: str | tuple[str, ...] | None = None,
        transform: Callable | None = None,
    ) -> None:
        super().__init__(description, transform)
        self.raw = raw

        # save target name for load/save later
        self.target_name = self._target_name(target_name)
        self.raw_preproc_kwargs: list[dict[str, Any]] = []

    @classmethod
    def _from_zarr(
        cls,
        zarr_path,
        group_name,
        description,
        info_dict,
        target_name=None,
        transform=None,
        mne_state=None,
    ):
        """Create a lazy Zarr-backed RawDataset (internal API)."""
        obj = cls._init_zarr_base(
            zarr_path, group_name, description, info_dict, transform, mne_state
        )
        obj.target_name = cls._target_name(obj, target_name)
        obj.raw_preproc_kwargs = []
        obj._open_zarr()
        return obj

    @property
    def raw(self) -> mne.io.BaseRaw | None:
        if self._raw is None and self._zarr_data is not None:
            self.raw = _raw_from_zarr(
                self._zarr_data, self._make_mne_info(), self._mne_state or {}
            )
        return self._raw

    @raw.setter
    def raw(self, value: mne.io.BaseRaw) -> None:
        self._raw = value
        self._zarr_data = None

    def __getitem__(self, index: int) -> tuple:
        if self._zarr_data is not None:
            X = self._zarr_data[:, index]
            if X.ndim == 1:
                X = X[:, np.newaxis]
        else:
            X = self._raw[:, index][0]
        if hasattr(self, "_zarr_path"):
            X = np.asarray(X, dtype="float32")
        y = None
        if self.target_name is not None:
            y = self.description[self.target_name]
        if isinstance(y, pd.Series):
            y = y.to_list()
        if self.transform is not None:
            X = self.transform(X)
        return X, y

    def __len__(self) -> int:
        if self._raw is not None:
            return len(self._raw)
        return self._zarr_data.shape[1]

    def _build_repr(self):
        b = _ReprBuilder(type(self).__name__)
        if self._raw is not None:
            n_ch, type_str, sfreq = _channel_info(self._raw)
            n_times = len(self._raw.times)
        else:
            n_ch, type_str, sfreq = _channel_info(self._make_mne_info())
            n_times = self._zarr_data.shape[1]
        duration = n_times / sfreq if sfreq > 0 else 0
        b.add_header(f"{n_ch} ch ({type_str})", "Channels", f"{n_ch} ({type_str})")
        b.add_header(f"{sfreq:.1f} Hz", "Sfreq", f"{sfreq:.1f} Hz")
        b.add_header(
            f"{n_times} samples ({duration:.1f} s)",
            "Samples",
            f"{n_times} ({duration:.1f} s)",
        )
        if self.description is not None:
            desc_items = ", ".join(f"{k}={v}" for k, v in self.description.items())
            b.add_row("description", desc_items)
        if self._zarr_data is not None:
            b.add_footnote("Data loaded lazily from Zarr")
        return b

    def _target_name(self, target_name):
        if target_name is not None and not isinstance(target_name, (str, tuple, list)):
            raise ValueError("target_name has to be None, str, tuple or list")
        if target_name is None:
            return target_name
        else:
            # convert tuple of names or single name to list
            if isinstance(target_name, tuple):
                target_name = [name for name in target_name]
            elif not isinstance(target_name, list):
                assert isinstance(target_name, str)
                target_name = [target_name]
            assert isinstance(target_name, list)
            # check if target name(s) can be read from description
            for name in target_name:
                if self.description is None or name not in self.description:
                    warnings.warn(
                        f"'{name}' not in description. '__getitem__'"
                        f"will fail unless an appropriate target is"
                        f" added to description.",
                        UserWarning,
                    )
        # return a list of str if there are multiple targets and a str otherwise
        return target_name if len(target_name) > 1 else target_name[0]


@deprecated(
    "The BaseDataset class is deprecated. "
    "If you want to instantiate a dataset containing raws, use RawDataset instead. "
    "If you want to type a Braindecode dataset (i.e. RawDataset|EEGWindowsDataset|WindowsDataset), "
    "use the RecordDataset class instead."
)
@register_dataset
class BaseDataset(RawDataset):
    pass


@register_dataset
class EEGWindowsDataset(_ZarrMixin, RecordDataset):
    """Returns windows from an mne.Raw object, its window indices, along with a target.

    Dataset which serves windows from an mne.Epochs object along with their
    target and additional information. The `metadata` attribute of the Epochs
    object must contain a column called `target`, which will be used to return
    the target that corresponds to a window. Additional columns
    `i_window_in_trial`, `i_start_in_trial`, `i_stop_in_trial` are also
    required to serve information about the windowing (e.g., useful for cropped
    training).
    See `braindecode.datautil.windowers` to directly create a `WindowsDataset`
    from a `RawDataset` object.

    Parameters
    ----------
    raw : mne.Raw or mne.Epochs (Epochs is outdated)
        Windows obtained through the application of a windower to a ``RawDataset``
        (see `braindecode.datautil.windowers`).
    description : dict | pandas.Series | None
        Holds additional info about the windows.
    transform : callable | None
        On-the-fly transform applied to a window before it is returned.
    targets_from : str
        Defines whether targets will be extracted from  metadata or from `misc`
        channels (time series targets). It can be `metadata` (default) or `channels`.
    last_target_only : bool
        If targets are obtained from misc channels whether all targets if the entire
        (compute) window will be returned or only the last target in the window.
    metadata : pandas.DataFrame
        Dataframe with crop indices, so `i_window_in_trial`, `i_start_in_trial`, `i_stop_in_trial`
        as well as `targets`.
    """

    _raw = None

    def __init__(
        self,
        raw: mne.io.BaseRaw,
        metadata: pd.DataFrame,
        description: dict | pd.Series | None = None,
        transform: Callable | None = None,
        targets_from: str = "metadata",
        last_target_only: bool = True,
    ) -> None:
        super().__init__(description, transform)
        self.raw = raw
        self.metadata = metadata

        self.last_target_only = last_target_only
        self.targets_from = _check_window_targets(targets_from, raw.info)
        self.crop_inds = metadata.loc[
            :, ["i_window_in_trial", "i_start_in_trial", "i_stop_in_trial"]
        ].to_numpy()
        if self.targets_from == "metadata":
            self.y = metadata.loc[:, "target"].to_list()
        self.raw_preproc_kwargs: list[dict[str, Any]] = []

    @classmethod
    def _from_zarr(
        cls,
        zarr_path,
        group_name,
        metadata,
        description,
        info_dict,
        targets_from="metadata",
        last_target_only=True,
        transform=None,
        mne_state=None,
    ):
        """Create a lazy Zarr-backed EEGWindowsDataset (internal API)."""
        obj = cls._init_zarr_base(
            zarr_path, group_name, description, info_dict, transform, mne_state
        )
        obj.metadata = metadata
        obj.last_target_only = last_target_only
        obj.targets_from = _check_window_targets(targets_from, info_dict)
        obj.crop_inds = metadata.loc[
            :, ["i_window_in_trial", "i_start_in_trial", "i_stop_in_trial"]
        ].to_numpy()
        if obj.targets_from == "metadata":
            obj.y = metadata.loc[:, "target"].to_list()
        obj.raw_preproc_kwargs = []
        obj._open_zarr()
        return obj

    @property
    def raw(self) -> mne.io.BaseRaw | None:
        if self._raw is None and self._zarr_data is not None:
            self.raw = _raw_from_zarr(
                self._zarr_data, self._make_mne_info(), self._mne_state or {}
            )
        return self._raw

    @raw.setter
    def raw(self, value: mne.io.BaseRaw) -> None:
        self._raw = value
        self._zarr_data = None
        self._ch_pos = None  # invalidate cached positions

    @property
    def ch_pos(self) -> NDArray[np.float32]:
        """Electrode positions ``(n_ch, 3)`` (x, y, z) aligned to ``X``'s channels.

        Cached MNE head-frame coordinates in meters. Rows match the channels
        returned by :meth:`__getitem__` (misc target channels excluded when
        ``targets_from="channels"``). All-zero/NaN when no montage is set.
        """
        if self._ch_pos is None:
            info = self._raw.info if self._raw is not None else self._info_dict
            self._ch_pos = _compute_ch_pos(info, self.targets_from)
        return self._ch_pos

    def __getitem__(self, index: int) -> tuple:
        """Get a window and its target.

        Parameters
        ----------
        index : int
            Index to the window (and target) to return.

        Returns
        -------
        np.ndarray
            Window of shape (n_channels, n_times).
        int
            Target for the windows.
        np.ndarray
            Crop indices.
        """

        # necessary to cast as list to get list of three tensors from batch,
        # otherwise get single 2d-tensor...
        crop_inds = self.crop_inds[index].tolist()

        i_window_in_trial, i_start, i_stop = crop_inds
        if self._zarr_data is not None:
            X = self._zarr_data[:, i_start:i_stop]
        elif isinstance(self.raw, mne.io.BaseRaw) and self.raw.preload:
            # what raw._getitem returns, without parsing the picks on every call
            # (an Epochs' 3-D _data must not be sliced as channels x times)
            X = self.raw._data[:, i_start:i_stop]
        else:
            X = _read_fif_window(self.raw, i_start, i_stop)
            if X is None:
                X = self.raw._getitem(
                    (slice(None), slice(i_start, i_stop)), return_times=False
                )
        return self._finish_window(index, crop_inds, X)

    def _finish_window(self, index, crop_inds, X):
        """Item ``index`` from its raw samples ``X``, copied before the transform."""
        X = np.array(X, dtype="float32")
        if self.transform is not None:
            X = self.transform(X)
        if self.targets_from == "metadata":
            y = self.y[index]
        else:
            info = self._raw.info if self._raw is not None else self._info_dict
            X, y = _split_channel_targets(X, info, self.last_target_only)
        if self.return_ch_pos:
            return X, y, crop_inds, self.ch_pos
        return X, y, crop_inds

    def __len__(self) -> int:
        return len(self.crop_inds)

    def _build_repr(self):
        mne_obj = self._raw if self._raw is not None else self._make_mne_info()
        return _build_windowed_repr(
            type(self).__name__,
            len(self),
            mne_obj,
            self.crop_inds,
            self.description,
            self.metadata,
        )

    def to_epochs_dataset(self) -> WindowsDataset:
        """Converts this :class:`EEGWindowsDataset` to :class:`WindowsDataset` with ``mne.Epochs``.

        In Braindecode, the data can either be stored as ``mne.io.Raw`` (in :class:`EEGWindowsDataset`)
        or as ``mne.Epochs`` (in :class:`WindowsDataset`). This function converts from the first type to the second,
        which can be useful for reducing disk space when you want to save a dataset.

        Returns
        -------
        WindowsDataset
            A new :class:`WindowsDataset` with ``mne.Epochs``.

        Raises
        ------
        ValueError
            If the dataset is not compatible with conversion. This includes:
            - If targets are not obtained from metadata
            - If windows have inconsistent sizes or there are no windows to convert
            - If raw.first_samp!=0 (not supported for simplicity)
        """
        # Check the targets:
        if self.targets_from != "metadata":
            raise ValueError(
                "to_epochs_dataset only works if targets are obtained from metadata."
            )

        # Check and get window sizes:
        i_start_in_trial = self.crop_inds[:, 1]
        i_stop_in_trial = self.crop_inds[:, 2]
        sizes = np.unique(i_stop_in_trial - i_start_in_trial)
        if len(sizes) > 1:
            raise ValueError("Windows have inconsistent sizes.")
        if len(sizes) != 1:
            raise ValueError("No windows to convert.")
        input_window_seconds = (sizes[0] - 1) / self.raw.info["sfreq"]

        # Check raw.first_samp:
        if self.raw.first_samp != 0:
            raise ValueError(
                f"to_epochs_dataset only works if raw.first_samp is 0, found {self.raw.first_samp=}"
            )

        # Create events and epochs:
        events = np.zeros((len(self), 3), dtype=int)
        events[:, 0] = i_start_in_trial
        events[:, 2] = 1
        epochs = mne.Epochs(
            raw=self.raw,
            events=events,
            event_id={"window": 1},
            tmin=0,
            tmax=input_window_seconds,
            metadata=self.metadata.copy(),
            baseline=None,
            reject_by_annotation=False,
        )
        # we skip dropping bads to be consistent with EEGWindowsDataset:
        epochs._bad_dropped = True

        # Populate new WindowsDataset:
        windows = WindowsDataset(
            epochs,
            description=self.description,
            transform=self.transform,
            targets_from=self.targets_from,
            last_target_only=self.last_target_only,
        )

        window_kwargs = list(getattr(self, "window_kwargs", []))
        window_kwargs.append((self.to_epochs_dataset.__name__, {}))
        setattr(windows, "window_kwargs", window_kwargs)
        if hasattr(self, "raw_preproc_kwargs"):
            setattr(
                windows, "raw_preproc_kwargs", list(getattr(self, "raw_preproc_kwargs"))
            )
        if hasattr(self, "window_preproc_kwargs"):
            setattr(
                windows,
                "window_preproc_kwargs",
                list(getattr(self, "window_preproc_kwargs")),
            )

        return windows


@register_dataset
class WindowsDataset(_ZarrMixin, RecordDataset):
    """Returns windows from an mne.Epochs object along with a target.

    Dataset which serves windows from an mne.Epochs object along with their
    target and additional information. The `metadata` attribute of the Epochs
    object must contain a column called `target`, which will be used to return
    the target that corresponds to a window. Additional columns
    `i_window_in_trial`, `i_start_in_trial`, `i_stop_in_trial` are also
    required to serve information about the windowing (e.g., useful for cropped
    training).
    See `braindecode.datautil.windowers` to directly create a `WindowsDataset`
    from a ``RawDataset`` object.

    Parameters
    ----------
    windows : mne.Epochs
        Windows obtained through the application of a windower to a RawDataset
        (see `braindecode.datautil.windowers`).
    description : dict | pandas.Series | None
        Holds additional info about the windows.
    transform : callable | None
        On-the-fly transform applied to a window before it is returned.
    targets_from : str
        Defines whether targets will be extracted from mne.Epochs metadata or mne.Epochs `misc`
        channels (time series targets). It can be `metadata` (default) or `channels`.
    """

    _windows = None

    def __init__(
        self,
        windows: mne.BaseEpochs,
        description: dict | pd.Series | None = None,
        transform: Callable | None = None,
        targets_from: str = "metadata",
        last_target_only: bool = True,
    ) -> None:
        super().__init__(description, transform)
        self._fast_disk = self._can_use_fast_get_epoch_from_raw(windows)
        if not (self._fast_disk or windows.preload):
            warnings.warn(
                "The provided mne.Epochs object does not meet the requirements for "
                "fast epoch access. This may lead to slow data loading from disk. "
                "Consider preloading the epochs or checking the conditions in "
                "WindowsDataset._can_use_fast_get_epoch_from_raw.",
                UserWarning,
            )
        self.windows = windows
        self.last_target_only = last_target_only
        self.targets_from = _check_window_targets(targets_from, windows.info)

        self._sync_with_windows()
        self.raw_preproc_kwargs: list[dict[str, Any]] = []
        self.window_preproc_kwargs: list[dict[str, Any]] = []

    def _sync_with_windows(self):
        """Re-derive ``metadata``, ``crop_inds`` and ``y`` from ``self.windows``."""
        metadata = self.windows.metadata
        assert metadata is not None, "WindowsDataset requires windows with metadata."
        # A later drop can flip _bad_dropped, which gates the fast path.
        self._fast_disk = self._can_use_fast_get_epoch_from_raw(self.windows)
        self._synced_once = True
        self.metadata = metadata
        self.crop_inds = metadata.loc[
            :, ["i_window_in_trial", "i_start_in_trial", "i_stop_in_trial"]
        ].to_numpy()
        if self.targets_from == "metadata":
            self.y = metadata.loc[:, "target"].to_list()

    @classmethod
    def _from_zarr(
        cls,
        zarr_path,
        group_name,
        metadata,
        description,
        info_dict,
        target_name=None,
        transform=None,
        targets_from="metadata",
        last_target_only=True,
        mne_state=None,
    ):
        """Create a lazy Zarr-backed WindowsDataset (internal API)."""
        obj = cls._init_zarr_base(
            zarr_path, group_name, description, info_dict, transform, mne_state
        )
        obj.target_name = target_name
        obj._fast_disk = False
        obj.last_target_only = last_target_only
        obj.targets_from = _check_window_targets(targets_from, info_dict)
        obj.metadata = metadata
        obj.crop_inds = metadata.loc[
            :, ["i_window_in_trial", "i_start_in_trial", "i_stop_in_trial"]
        ].to_numpy()
        if obj.targets_from == "metadata":
            obj.y = metadata.loc[:, "target"].to_list()
        obj.raw_preproc_kwargs = []
        obj.window_preproc_kwargs = []
        obj._open_zarr()
        return obj

    @property
    def windows(self) -> mne.BaseEpochs | None:
        if self._windows is None and self._zarr_data is not None:
            self.windows = _epochs_from_zarr(
                self._zarr_data,
                self._make_mne_info(),
                self.metadata,
                self._mne_state or {},
            )
        return self._windows

    @windows.setter
    def windows(self, value: mne.BaseEpochs) -> None:
        self._windows = value
        self._zarr_data = None
        self._ch_pos = None  # invalidate cached positions
        # Reassigning windows (e.g. a dropped copy) must not leave the
        # cached metadata, crop_inds and y pointing at the old epochs.
        if getattr(self, "_synced_once", False):
            self._sync_with_windows()

    @property
    def ch_pos(self) -> NDArray[np.float32]:
        """Electrode positions ``(n_ch, 3)`` (x, y, z) aligned to ``X``'s channels.

        Cached MNE head-frame coordinates in meters. Rows match the channels
        returned by :meth:`__getitem__` (misc target channels excluded when
        ``targets_from="channels"``). All-zero/NaN when no montage is set.
        """
        if self._ch_pos is None:
            info = self._windows.info if self._windows is not None else self._info_dict
            self._ch_pos = _compute_ch_pos(info, self.targets_from)
        return self._ch_pos

    @staticmethod
    def _can_use_fast_get_epoch_from_raw(epochs: mne.BaseEpochs) -> bool:
        """Check if we can use the fast _get_epoch_from_raw method,
        or if we need to use the slow get_data method."""
        return (
            not epochs.preload
            and epochs._bad_dropped
            and epochs.detrend is None
            and not epochs._do_baseline  # baseline is None
            and (epochs._decim == 1)
            and epochs._offset is None
            and epochs._projector is None
        )

    def __getitem__(self, index: int) -> tuple:
        """Get a window and its target.

        Parameters
        ----------
        index : int
            Index to the window (and target) to return.

        Returns
        -------
        np.ndarray
            Window of shape (n_channels, n_times).
        int
            Target for the windows.
        np.ndarray
            Crop indices.
        """
        if self._zarr_data is not None:
            X = self._zarr_data[index].astype("float32")
        elif self._fast_disk:
            X = self.windows._get_epoch_from_raw(index).astype("float32")
        else:
            X = self.windows.get_data(item=index)[0].astype("float32")
        if self.transform is not None:
            X = self.transform(X)
        if self.targets_from == "metadata":
            y = self.y[index]
        else:
            info = self._windows.info if self._windows is not None else self._info_dict
            X, y = _split_channel_targets(X, info, self.last_target_only)
        # necessary to cast as list to get list of three tensors from batch,
        # otherwise get single 2d-tensor...
        crop_inds = self.crop_inds[index].tolist()
        if self.return_ch_pos:
            return X, y, crop_inds, self.ch_pos
        return X, y, crop_inds

    def __len__(self) -> int:
        if self._windows is not None:
            return len(self._windows.events)
        return len(self.crop_inds)

    def _build_repr(self):
        mne_obj = self._windows if self._windows is not None else self._make_mne_info()
        md = self._windows.metadata if self._windows is not None else self.metadata
        return _build_windowed_repr(
            type(self).__name__,
            len(self),
            mne_obj,
            self.crop_inds,
            self.description,
            md,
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


@register_dataset
class BaseConcatDataset(ConcatDataset, HubDatasetMixin, Generic[T]):
    """A base class for concatenated datasets.

    Holds either mne.Raw or mne.Epoch in self.datasets and has
    a pandas DataFrame with additional description.

    Includes Hugging Face Hub integration via HubDatasetMixin for
    uploading and downloading datasets.

    Parameters
    ----------
    list_of_ds : list
        list of RecordDataset
    target_transform : callable | None
        Optional function to call on targets before returning them.
    lazy : bool, default False
        If True, defer computing cumulative sizes until length or item access.
    coalesce_reads : bool, default False
        Opt in to reading a :class:`~torch.utils.data.DataLoader` batch of
        consecutive, overlapping windows of one lazy (``preload=False``) FIF
        recording as one union of samples instead of one read per window.
        Only a batch of consecutive ascending indices into one
        :class:`~braindecode.datasets.EEGWindowsDataset` (not a subclass)
        whose union is at most a third of the summed window samples and at
        most 2 MiB as float64 is read this way; every other batch takes the
        default path. Outputs, order and random number use equal the
        default's. It was faster only for heavily overlapping windows and
        slower for some other layouts (numbers in :ref:`whats_new`), so it is off
        by default. Containers returned by ``split`` default to ``False``.
    """

    plot = _viewer_plot  # eegdash-viewer embed; a direct member so the API docs list it

    datasets: list[T]
    coalesce_reads: bool = False  # default for pickles made before this option

    def __init__(
        self,
        list_of_ds: (
            list[T] | list[BaseConcatDataset[T]] | list[T | BaseConcatDataset[T]]
        ),
        target_transform: Callable | None = None,
        *,
        lazy: bool = False,
        coalesce_reads: bool = False,
    ) -> None:
        # Adapted from torch.utils.data.ConcatDataset:
        # added lazy init to defer cumulative size computation until access,
        # plus _ensure_cumulative_sizes/_get_single_item helpers and __len__ changes.
        # if we get a list of BaseConcatDataset, get all the individual datasets
        flattened_list_of_ds: list[T] = []
        for ds in list_of_ds:
            if isinstance(ds, BaseConcatDataset):
                flattened_list_of_ds.extend(ds.datasets)
            else:
                flattened_list_of_ds.append(ds)

        # Validate inputs (same validation for both lazy and non-lazy)
        if len(flattened_list_of_ds) == 0:
            raise ValueError("datasets should not be an empty iterable")
        for ds in flattened_list_of_ds:
            if isinstance(ds, IterableDataset):
                raise TypeError("ConcatDataset does not support IterableDataset")

        if lazy:
            Dataset.__init__(self)
            self.datasets = flattened_list_of_ds
            # Defer cumulative size computation until first access.
            self._cumulative_sizes: list[int] | None = None
        else:
            super().__init__(flattened_list_of_ds)

        self.target_transform = target_transform
        self._lazy = lazy
        if type(coalesce_reads) is not bool:
            raise TypeError("coalesce_reads must be a bool.")
        self.coalesce_reads = coalesce_reads

    @property
    def cumulative_sizes(self) -> list[int]:
        """Cumulative sizes of the underlying datasets.

        When the dataset is created with ``lazy=True``, the cumulative sizes
        are computed on first access and then cached.
        """
        return self._ensure_cumulative_sizes()

    @cumulative_sizes.setter
    def cumulative_sizes(self, value: list[int] | None) -> None:
        # Keep compatibility with torch.utils.data.ConcatDataset, which assigns
        # to ``self.cumulative_sizes`` in its __init__.
        self._cumulative_sizes = value

    def _ensure_cumulative_sizes(self) -> list[int]:
        if self._cumulative_sizes is None:
            self._cumulative_sizes = ConcatDataset.cumsum(self.datasets)
        return self._cumulative_sizes

    def _get_sequence(self, indices):
        X, y = list(), list()
        for ind in indices:
            out_i = self._get_single_item(ind)
            X.append(out_i[0])
            y.append(out_i[1])

        X = np.stack(X, axis=0)
        y = np.array(y)

        return X, y

    def __len__(self) -> int:
        return self._ensure_cumulative_sizes()[-1]

    def _locate(self, idx: int):
        """The dataset that holds item ``idx`` and the item's index in it."""
        if idx < 0:
            if -idx > len(self):
                raise ValueError(
                    "absolute value of index should not exceed dataset length"
                )
            idx = len(self) + idx

        cumulative_sizes = self._ensure_cumulative_sizes()
        dataset_idx = bisect.bisect_right(cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - cumulative_sizes[dataset_idx - 1]
        return self.datasets[dataset_idx], sample_idx

    def _get_single_item(self, idx: int):
        ds, i = self._locate(idx)
        return ds[i]

    def __getitems__(self, indices: Sequence[int]) -> list:
        """Items ``indices``, as ``[self[i] for i in indices]``.

        A :class:`~torch.utils.data.DataLoader` fetches each batch through
        this. The lazy FIF windows of the batch are first requested from the
        OS all at once (``posix_fadvise(POSIX_FADV_WILLNEED)``, where it
        exists), so their reads from disk overlap instead of running one after
        another: on a network file system a batch read from cold files then
        costs about one round trip, not one per window.
        """
        if self.coalesce_reads:
            coalesced = self._get_coalesced_items(indices)
            if coalesced is not None:
                return coalesced
        # ponytail: advises the whole batch at once; chunk it if a batch's
        # windows ever outgrow the page cache
        if hasattr(os, "posix_fadvise"):
            for idx in indices:
                if not isinstance(idx, (int, np.integer)):
                    continue  # e.g. a SequenceSampler tuple: read, not advised
                ds, i = self._locate(idx)
                if isinstance(ds, EEGWindowsDataset) and ds._zarr_data is None:
                    _, start, stop = ds.crop_inds[i].tolist()
                    _read_fif_window(ds.raw, start, stop, willneed=True)
        return [self[idx] for idx in indices]

    def _get_coalesced_items(self, indices):
        """The items cut from one read of their union, or None if not eligible."""
        n = len(indices)
        if (
            type(self) is not BaseConcatDataset  # subclasses may override items
            or n < 2
            or type(indices[0]) is not int
            or indices[0] < 0
            or indices != list(range(indices[0], indices[0] + n))
        ):
            return None
        sizes = self._ensure_cumulative_sizes()
        k = bisect.bisect_right(sizes, indices[0])
        if k == len(sizes) or indices[-1] >= sizes[k]:
            return None  # past the end, or across recordings
        ds = self.datasets[k]
        if (
            type(ds) is not EEGWindowsDataset
            or ds._zarr_data is not None
            or not isinstance(ds.crop_inds, np.ndarray)  # lazy metadata
            or ds.raw.preload
        ):
            return None
        first = indices[0] - (sizes[k - 1] if k else 0)
        crops = ds.crop_inds[first : first + n]
        start, stop = int(crops[:, 1].min()), int(crops[:, 2].max())
        if (
            start < 0
            or stop > ds.raw.n_times
            or (crops[:, 2] <= crops[:, 1]).any()
            or 3 * (stop - start) > (crops[:, 2] - crops[:, 1]).sum()
            or (stop - start) * ds.raw.info["nchan"] * 8 > _COALESCED_MAX_BYTES
        ):
            return None
        union = _read_fif_window(ds.raw, start, stop)
        if union is None:
            return None
        items = []
        for i, crop in enumerate(crops.tolist(), first):
            X = union[:, crop[1] - start : crop[2] - start]
            item = ds._finish_window(i, crop, X)
            if self.target_transform is not None:
                item = item[:1] + (self.target_transform(item[1]),) + item[2:]
            items.append(item)
        return items

    def __getitem__(self, idx: int | list) -> tuple:
        """
        ---

        idx : int | list
            Index of window and target to return. If provided as a list of
            ints, multiple windows and targets will be extracted and
            concatenated. The target output can be modified on the
            fly by the ``traget_transform`` parameter.
        """
        if isinstance(idx, Iterable) and getattr(idx, "ndim", None) != 0:
            item = self._get_sequence(idx)
        else:  # 0-d tensors and arrays are scalars, e.g. from Subset(ds, randperm)
            item = self._get_single_item(operator.index(idx))
        if self.target_transform is not None:
            item = item[:1] + (self.target_transform(item[1]),) + item[2:]
        return item

    @no_type_check  # TODO, it's a mess
    def split(
        self,
        by: str | list[int] | list[list[int]] | dict[str, list[int]] | None = None,
        property: str | None = None,
        split_ids: list[int] | list[list[int]] | dict[str, list[int]] | None = None,
    ) -> dict[str, BaseConcatDataset]:
        """Split the dataset based on information listed in its description.

        The format could be based on a DataFrame or based on indices.

        Parameters
        ----------
        by : str | list | dict
            If ``by`` is a string, splitting is performed based on the
            description DataFrame column with this name.
            If ``by`` is a (list of) sequence of integers (lists, NumPy arrays or
            ranges), the position in the first list corresponds to the split id
            and the integers to the datapoints of that split.
            If a dict then each key will be used in the returned
            splits dict and each value should be a list of int.
        property : str
            :bdg-warning:`Deprecated`

            Some property which is listed in the info DataFrame.
        split_ids : list | dict
            :bdg-warning:`Deprecated`

            List of indices to be combined in a subset.
            It can be a list of int or a list of list of int.

        Returns
        -------
        splits : dict
            A dictionary with the name of the split (a string) as key and the
            dataset as value.
        """

        args_not_none = [by is not None, property is not None, split_ids is not None]
        if sum(args_not_none) != 1:
            raise ValueError("Splitting requires exactly one argument.")

        if property is not None or split_ids is not None:
            warnings.warn(
                "Keyword arguments `property` and `split_ids` "
                "are deprecated and will be removed in the future. "
                "Use `by` instead.",
                DeprecationWarning,
            )
            by = property if property is not None else split_ids
        if isinstance(by, str):
            # groupby drops the rows whose key is missing: these recordings
            # would silently end up in no split at all.
            missing = self.description[by].isna()
            if missing.any():
                raise ValueError(
                    f"Cannot split by '{by}': the description has no value "
                    f"for the datasets at positions "
                    f"{np.flatnonzero(missing).tolist()}. Fill in the missing "
                    f"values, or pass the indices of each split explicitly."
                )
            split_ids = {
                k: list(v) for k, v in self.description.groupby(by).groups.items()
            }
        elif isinstance(by, dict):
            split_ids = by
        else:
            # assume list(int)
            if isinstance(by[0], (int, np.integer)):
                by = [by]
            # assume list(list(int))
            split_ids = {split_i: split for split_i, split in enumerate(by)}

        return {
            str(split_name): BaseConcatDataset(
                [self.datasets[ds_ind] for ds_ind in ds_inds],
                target_transform=self.target_transform,
            )
            for split_name, ds_inds in split_ids.items()
        }

    def get_metadata(self) -> pd.DataFrame:
        """Concatenate the metadata and description of the wrapped Epochs.

        Every dataset is a :class:`WindowsDataset` or an
        :class:`EEGWindowsDataset`, or has a ``metadata`` DataFrame with one
        row per item.

        Returns
        -------
        metadata : pd.DataFrame
            DataFrame containing as many rows as there are windows in the
            BaseConcatDataset, with the metadata and description information
            for each window, and an ``i_dataset`` column giving the position
            in ``datasets`` of the dataset (recording) each window comes from.
            Samplers use it to keep recordings apart. If a recording description
            and a window have a column with the same name, the window value is
            retained. The recording value remains accessible on the dataset's
            description. For lazy fixed windows this accessor materializes the
            table. It reports the stored labels before any ``target_transform``.
        """
        if not all(
            isinstance(ds, (WindowsDataset, EEGWindowsDataset))
            or (
                isinstance(getattr(ds, "metadata", None), pd.DataFrame)
                and len(ds.metadata) == len(ds)
            )
            for ds in self.datasets
        ):
            raise TypeError(
                "Metadata dataframe can only be computed when all "
                "datasets are WindowsDataset or have a metadata DataFrame "
                "with one row per item."
            )

        all_dfs = []
        for i_ds, ds in enumerate(self.datasets):
            if hasattr(ds, "_windows") and ds._windows is not None:
                df = ds._windows.metadata
            else:
                df = ds.metadata
            # a dataset built without description has description None
            description = ds.description if ds.description is not None else {}
            if (
                "i_trial_in_dataset" in df.columns
                and "i_trial_in_dataset" in description
            ):
                raise ValueError(
                    "Dataset descriptions cannot contain the reserved window "
                    "metadata key 'i_trial_in_dataset'."
                )
            if "i_dataset" in df.columns or "i_dataset" in description:
                raise ValueError(
                    "Window metadata and dataset descriptions cannot contain the "
                    "key 'i_dataset', which get_metadata() reserves for the "
                    "position of the dataset each window comes from. Rename it."
                )

            if isinstance(df, pd.DataFrame):
                df = df.copy()
            else:
                df = _metadata_frame(df)
            for k, v in description.items():
                if k not in df.columns:
                    df[k] = v
            df["i_dataset"] = i_ds
            all_dfs.append(df)

        return pd.concat(all_dfs)

    @property
    def transform(self) -> list[Callable | None]:
        return [ds.transform for ds in self.datasets]

    @transform.setter
    def transform(self, fn: Callable | None) -> None:
        for i in range(len(self.datasets)):
            self.datasets[i].transform = fn

    @property
    def target_transform(self) -> Callable | None:
        return self._target_transform

    @target_transform.setter
    def target_transform(self, fn: Callable | None) -> None:
        if not (callable(fn) or fn is None):
            raise TypeError("target_transform must be a callable.")
        self._target_transform = fn

    def set_target(self, column: Hashable) -> BaseConcatDataset:
        """Use ``column`` as the target ``y`` for every subdataset.

        Dispatches on the subdataset type:

        * For :class:`WindowsDataset` / :class:`EEGWindowsDataset`,
          ``column`` is looked up in per-window ``metadata`` first, then in
          the per-record ``description`` (broadcast to every window). The
          resolved values overwrite ``ds.metadata['target']`` and ``ds.y``.
          For :class:`WindowsDataset`, the underlying ``ds.windows.metadata``
          is kept in sync so ``get_metadata()`` and the repr reflect the
          new target.
        * For :class:`RawDataset`, ``column`` must exist on the
          ``description``. ``ds.target_name`` is set to ``column`` so
          ``__getitem__`` reads ``description[column]`` as ``y`` on every
          access — no rebuild needed.

        Parameters
        ----------
        column : Hashable
            Name of a metadata column or description field (BIDS entity,
            participants.tsv extra, ...). Typically a string, but any
            hashable that pandas accepts as a column label is allowed.

        Returns
        -------
        self : BaseConcatDataset

        Raises
        ------
        TypeError
            If any subdataset is not a :class:`WindowsDataset`,
            :class:`EEGWindowsDataset`, or :class:`RawDataset`, or if a
            windowed subdataset has lazy (non-DataFrame) metadata.
        ValueError
            If ``column`` is not present on a subdataset's metadata or
            description, or if a windowed subdataset has
            ``targets_from='channels'`` (which would make this a silent
            no-op since ``__getitem__`` reads y from misc channels, not
            from ``metadata['target']``).
        """
        windows_to_update = []
        raw_to_update = []
        for i, ds in enumerate(self.datasets):
            if isinstance(ds, (WindowsDataset, EEGWindowsDataset)):
                if not isinstance(ds.metadata, pd.DataFrame):
                    # _LazyDataFrame (lazy_metadata=True) does not implement
                    # .copy()/__setitem__, so the in-place write below would
                    # raise AttributeError. Surface the precondition cleanly.
                    raise TypeError(
                        "set_target requires a materialized metadata "
                        f"DataFrame; datasets[{i}].metadata is "
                        f"{type(ds.metadata).__name__}. Re-window with "
                        "lazy_metadata=False to use set_target."
                    )
                if getattr(ds, "targets_from", "metadata") != "metadata":
                    # __getitem__ would read y from misc channels; writing
                    # metadata['target']/ds.y would be a silent no-op.
                    raise ValueError(
                        f"datasets[{i}] has targets_from="
                        f"{ds.targets_from!r}; set_target only applies when "
                        "targets_from='metadata' (otherwise __getitem__ "
                        "derives y from misc channels and would ignore the "
                        "rewritten target column)."
                    )
                n = len(ds)
                md = ds.metadata
                if column in md.columns:
                    values = md[column].iloc[:n].to_list()
                elif (
                    isinstance(ds.description, pd.Series)
                    and column in ds.description.index
                ):
                    values = [ds.description[column]] * n
                else:
                    desc_keys = (
                        list(ds.description.index)
                        if isinstance(ds.description, pd.Series)
                        else []
                    )
                    raise ValueError(
                        f"Column {column!r} not found on datasets[{i}]: "
                        f"metadata cols={list(md.columns)}, "
                        f"description keys={desc_keys}."
                    )
                frames = [md]
                epochs = getattr(ds, "_windows", None)
                if epochs is not None and epochs.metadata is not md:
                    frames.append(epochs.metadata)
                if any(frame is None or len(frame) != len(values) for frame in frames):
                    raise ValueError(
                        f"Window metadata must have one row per window in datasets[{i}]."
                    )
                windows_to_update.append((ds, frames, values))
            elif isinstance(ds, RawDataset):
                if (
                    not isinstance(ds.description, pd.Series)
                    or column not in ds.description.index
                ):
                    desc_keys = (
                        list(ds.description.index)
                        if isinstance(ds.description, pd.Series)
                        else []
                    )
                    raise ValueError(
                        f"Column {column!r} not found on datasets[{i}] "
                        f"description (keys={desc_keys})."
                    )
                raw_to_update.append(ds)
            else:
                raise TypeError(
                    "set_target requires WindowsDataset, EEGWindowsDataset, "
                    f"or RawDataset; datasets[{i}] is {type(ds).__name__}."
                )
        # Preserve shared DataFrame objects while changing all recordings together.
        for ds, frames, values in windows_to_update:
            for frame in frames:
                frame["target"] = values
            ds.y = values
        for ds in raw_to_update:
            ds.target_name = column
        return self

    def set_return_ch_pos(self, value: bool = True) -> BaseConcatDataset:
        """Toggle returning electrode positions from every subdataset.

        When enabled, each windowed subdataset's ``__getitem__`` appends a
        ``(n_ch, 3)`` array of electrode positions (x, y, z), so a batch yields
        ``(X, y, crop_inds, ch_pos)``. Heterogeneous (variable-channel)
        collections additionally need
        :func:`braindecode.datasets.pad_channels_collate` as the DataLoader
        ``collate_fn``. Default-off: leaves the ``(X, y, crop_inds)`` contract
        untouched.

        Parameters
        ----------
        value : bool
            Whether to return channel positions (default ``True``).

        Returns
        -------
        self : BaseConcatDataset
        """
        for ds in self.datasets:
            ds.return_ch_pos = value
        return self

    @property
    def ch_pos(self) -> NDArray[np.float32]:
        """Electrode positions ``(n_ch, 3)`` from the first recording.

        Convenience accessor mirroring how the repr reports channel info "from
        first recording". For per-sample positions in a heterogeneous
        collection, enable :meth:`set_return_ch_pos` and read them from the
        batch instead.
        """
        if not self.datasets:
            raise ValueError("Empty BaseConcatDataset has no channel positions.")
        first = self.datasets[0]
        if not hasattr(first, "ch_pos"):
            raise AttributeError(
                f"{type(first).__name__} does not expose channel positions; "
                "ch_pos is available on windowed datasets (EEGWindowsDataset / "
                "WindowsDataset)."
            )
        return first.ch_pos

    def _outdated_save(self, path, overwrite=False):
        """This is a copy of the old saving function, that had inconsistent.

        functionality for BaseDataset and WindowsDataset. It only exists to
        assure backwards compatibility by still being able to run the old tests.

        Save dataset to files.

        Parameters
        ----------
        path : str
            Directory to which .fif / -epo.fif and .json files are stored.
        overwrite : bool
            Whether to delete old files (.json, .fif, -epo.fif) in specified
            directory prior to saving.
        """
        warnings.warn(
            "This function only exists for backwards compatibility "
            "purposes. DO NOT USE!",
            UserWarning,
        )
        if isinstance(self.datasets[0], EEGWindowsDataset):
            raise NotImplementedError(
                "Outdated save not implemented for new window datasets."
            )
        if len(self.datasets) == 0:
            raise ValueError("Expect at least one dataset")
        if not (
            hasattr(self.datasets[0], "raw") or hasattr(self.datasets[0], "windows")
        ):
            raise ValueError("dataset should have either raw or windows attribute")
        file_name_templates = ["{}-raw.fif", "{}-epo.fif"]
        description_file_name = os.path.join(path, "description.json")
        target_file_name = os.path.join(path, "target_name.json")
        if not overwrite:
            from braindecode.datautil.serialization import (  # Import here to avoid circular import
                _check_save_dir_empty,
            )

            _check_save_dir_empty(path)
        else:
            for file_name_template in file_name_templates:
                file_names = glob(
                    os.path.join(path, f"*{file_name_template.lstrip('{}')}")
                )
                _ = [os.remove(f) for f in file_names]
            if os.path.isfile(target_file_name):
                os.remove(target_file_name)
            if os.path.isfile(description_file_name):
                os.remove(description_file_name)
            for kwarg_name in [
                "raw_preproc_kwargs",
                "window_kwargs",
                "window_preproc_kwargs",
            ]:
                kwarg_path = os.path.join(path, ".".join([kwarg_name, "json"]))
                if os.path.exists(kwarg_path):
                    os.remove(kwarg_path)

        is_raw = hasattr(self.datasets[0], "raw")

        if is_raw:
            file_name_template = file_name_templates[0]
        else:
            file_name_template = file_name_templates[1]

        for i_ds, ds in enumerate(self.datasets):
            full_file_path = os.path.join(path, file_name_template.format(i_ds))
            if is_raw:
                ds.raw.save(full_file_path, overwrite=overwrite)
            else:
                ds.windows.save(full_file_path, overwrite=overwrite)

        self.description.to_json(description_file_name)
        for kwarg_name in [
            "raw_preproc_kwargs",
            "window_kwargs",
            "window_preproc_kwargs",
        ]:
            if hasattr(self, kwarg_name):
                kwargs_path = os.path.join(path, ".".join([kwarg_name, "json"]))
                kwargs = getattr(self, kwarg_name)
                if kwargs is not None:
                    with open(kwargs_path, "w") as f:
                        json.dump(kwargs, f, default=_json_default)

    @property
    def description(self) -> pd.DataFrame:
        df = pd.DataFrame(
            [
                ds.description
                if ds.description is not None
                else pd.Series(dtype=object)
                for ds in self.datasets
            ]
        )
        return df.reset_index(drop=True)

    def set_description(
        self, description: dict | pd.DataFrame, overwrite: bool = False
    ) -> None:
        """Update (add or overwrite) the dataset description.

        Parameters
        ----------
        description : dict | pd.DataFrame
            Description in the form key: value where the length of the value
            has to match the number of datasets.
        overwrite : bool
            Has to be True if a key in description already exists in the
            dataset description.
        """
        description = pd.DataFrame(description)
        if len(description.columns) and len(description) != len(self.datasets):
            raise ValueError(
                f"Length of values ({len(description)}) does not match "
                f"number of datasets ({len(self.datasets)})."
            )
        for key, value in description.items():
            for ds, value_ in zip(self.datasets, value):
                ds.set_description({key: value_}, overwrite=overwrite)

    def save(
        self,
        path: str,
        overwrite: bool = False,
        offset: int = 0,
        _check_subdirs: bool = True,
    ) -> None:
        """Save datasets to files by creating one subdirectory for each dataset::

            path/
                0/
                    0-raw.fif | 0-epo.fif
                    description.json
                    raw_preproc_kwargs.json (if raws were preprocessed)
                    window_kwargs.json (if this is a windowed dataset)
                    window_preproc_kwargs.json  (if windows were preprocessed)
                    target_name.json (if target_name is not None and dataset is raw)
                1/
                    1-raw.fif | 1-epo.fif
                    description.json
                    raw_preproc_kwargs.json (if raws were preprocessed)
                    window_kwargs.json (if this is a windowed dataset)
                    window_preproc_kwargs.json  (if windows were preprocessed)
                    target_name.json (if target_name is not None and dataset is raw)

        Parameters
        ----------
        path : str
            Directory in which subdirectories are created to store
             -raw.fif | -epo.fif and .json files to.
        overwrite : bool
            Whether to delete old subdirectories that will be saved to in this
            call. If a dataset still reads its data lazily from one of them, a
            ``ValueError`` is raised before anything is deleted: load the data
            into memory first (``preload=True``) or save to another directory.
        offset : int
            If provided, the integer is added to the id of the dataset in the
            concat. This is useful in the setting of very large datasets, where
            one dataset has to be processed and saved at a time to account for
            its original position.

        Notes
        -----
        ``_save_signals(sub_dir, ds, i_ds, offset)`` writes the signal file;
        override it for datasets with neither ``raw`` nor ``windows`` (the
        override handles every dataset it is given, including any it passes on
        to the base writer). ``load_concat_dataset`` and the ``overwrite=True``
        lazy-source check cover raw and windows only.
        ``split()`` and ``BaseConcatDataset([...])`` of such a subclass are
        plain ``BaseConcatDataset``: save them through the subclass.
        """
        if len(self.datasets) == 0:
            raise ValueError("Expect at least one dataset")
        if self._save_signals is BaseConcatDataset._save_signals and not (
            hasattr(self.datasets[0], "raw") or hasattr(self.datasets[0], "windows")
        ):
            raise ValueError("dataset should have either raw or windows attribute")
        if overwrite:
            for _, _, target_dir in _overwrite_conflicts(self.datasets, path, offset):
                raise ValueError(
                    f"Saving with overwrite=True would delete {target_dir} while "
                    "a dataset still reads its data from it. Load the data into "
                    "memory first (preload=True) or save to another directory."
                )

        # Create path if it doesn't exist
        os.makedirs(path, exist_ok=True)

        # With an offset (or when preprocess() writes each recording at its index)
        # the caller fills one directory piece by piece, so sibling entries are
        # expected: skip scanning them or warning about concurrent worker writes.
        path_contents = os.listdir(path) if (offset == 0 and _check_subdirs) else []
        n_sub_dirs = len(
            [e for e in path_contents if os.path.isdir(os.path.join(path, e))]
        )
        for i_ds, ds in enumerate(self.datasets):
            # remove subdirectory from list of untouched files / subdirectories
            if str(i_ds + offset) in path_contents:
                path_contents.remove(str(i_ds + offset))
            # save_dir/i_ds/
            sub_dir = os.path.join(path, str(i_ds + offset))
            if os.path.exists(sub_dir):
                if overwrite:
                    shutil.rmtree(sub_dir)
                else:
                    raise FileExistsError(
                        f"Subdirectory {sub_dir} already exists. Please select"
                        f" a different directory, set overwrite=True, or "
                        f"resolve manually."
                    )
            # save_dir/{i_ds+offset}/
            os.makedirs(sub_dir)
            # save_dir/{i_ds+offset}/{i_ds+offset}-{raw_or_epo}.fif
            self._save_signals(sub_dir, ds, i_ds, offset)
            # save_dir/{i_ds+offset}/metadata_df.pkl
            self._save_metadata(sub_dir, ds)
            # save_dir/{i_ds+offset}/description.json
            self._save_description(sub_dir, ds.description)
            # save_dir/{i_ds+offset}/raw_preproc_kwargs.json
            # save_dir/{i_ds+offset}/window_kwargs.json
            # save_dir/{i_ds+offset}/window_preproc_kwargs.json
            self._save_kwargs(sub_dir, ds)
            # save_dir/{i_ds+offset}/target_name.json
            self._save_target_name(sub_dir, ds)
        if overwrite:
            # the following will be True for all datasets preprocessed and
            # stored in parallel with braindecode.preprocessing.preprocess
            if i_ds + 1 + offset < n_sub_dirs:
                warnings.warn(
                    f"The number of saved datasets ({i_ds + 1 + offset}) "
                    f"does not match the number of existing "
                    f"subdirectories ({n_sub_dirs}). You may now "
                    f"encounter a mix of differently preprocessed "
                    f"datasets!",
                    UserWarning,
                )
        # if path contains files or directories that were not touched, raise
        # warning
        if path_contents:
            warnings.warn(
                f"Chosen directory {path} contains other "
                f"subdirectories or files {path_contents}."
            )

    @staticmethod
    def _save_signals(sub_dir, ds, i_ds, offset):
        raw_or_epo = "raw" if hasattr(ds, "raw") else "epo"
        fif_file_name = f"{i_ds + offset}-{raw_or_epo}.fif"
        fif_file_path = os.path.join(sub_dir, fif_file_name)
        raw_or_windows = "raw" if raw_or_epo == "raw" else "windows"

        # The following appears to be necessary to avoid a CI failure when
        # preprocessing WindowsDatasets with serialization enabled. The failure
        # comes from `mne.epochs._check_consistency` which ensures the Epochs's
        # object `times` attribute is not writeable.
        getattr(ds, raw_or_windows).times.flags["WRITEABLE"] = False

        getattr(ds, raw_or_windows).save(fif_file_path)

    @staticmethod
    def _save_metadata(sub_dir, ds):
        if hasattr(ds, "metadata"):
            metadata_file_path = os.path.join(sub_dir, "metadata_df.pkl")
            # lazy metadata is not a DataFrame and has no ``to_pickle`` method
            pd.to_pickle(ds.metadata, metadata_file_path)

    @staticmethod
    def _save_description(sub_dir, description):
        description_file_path = os.path.join(sub_dir, "description.json")
        if description is None or description.empty:
            data = {}
        else:
            data = {}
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

    @staticmethod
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

    @staticmethod
    def _save_target_name(sub_dir, ds):
        if hasattr(ds, "target_name"):
            target_file_path = os.path.join(sub_dir, "target_name.json")
            with open(target_file_path, "w") as f:
                json.dump({"target_name": ds.target_name}, f)

    @staticmethod
    def _signal_summary(ds):
        """Return channel info and whether the dataset contains windows."""
        if getattr(ds, "_zarr_data", None) is not None:
            info = ds._make_mne_info()
        elif hasattr(ds, "windows"):
            info = ds.windows.info
        elif hasattr(ds, "raw"):
            info = ds.raw.info
        else:
            return None, False
        return info, hasattr(ds, "crop_inds")

    def _build_repr(self):
        n_ds = len(self.datasets)
        b = _ReprBuilder("BaseConcatDataset")
        if n_ds == 0:
            b.add_header("0 datasets", "Recordings", 0)
            return b

        n_total = len(self)
        ds_type = type(self.datasets[0]).__name__
        first_ds = self.datasets[0]
        info, is_windowed = self._signal_summary(first_ds)

        b._type_display = f"BaseConcatDataset of {ds_type}"
        b.add_header(f"{n_ds} {ds_type}(s)", "Recordings", n_ds)
        b.add_header(f"{n_total} total samples", "Total samples", n_total)

        if info is not None:
            n_ch, type_str, sfreq = _channel_info(info)
            b.add_row("Sfreq*", f"{sfreq:.1f} Hz")
            b.add_row("Channels*", f"{n_ch} ({type_str})")

            ch_names = info["ch_names"]
            if len(ch_names) <= 10:
                ch_str = ", ".join(ch_names)
            else:
                ch_str = (
                    ", ".join(ch_names[:10]) + f", ... (+{len(ch_names) - 10} more)"
                )
            b.add_row("Ch. names*", ch_str)

            montage = info.get_montage()
            if montage is not None:
                b.add_row("Montage*", montage.get_positions()["coord_frame"])

            if not is_windowed:
                n_times = len(first_ds)
                duration = n_times / sfreq
                b.add_row("Duration*", f"{duration:.1f} s")

            b.add_footnote("* from first recording")

        desc = self.description
        if desc is not None and not desc.empty:
            col_str = ", ".join(str(c) for c in desc.columns)
            b.add_row(
                "Description",
                f"{desc.shape[0]} recordings × {desc.shape[1]} columns [{col_str}]",
            )

        if is_windowed:
            try:
                summary = _concat_metadata_summary(self.datasets)
                if summary["window_info"] is not None and info is not None:
                    wi = summary["window_info"]
                    if wi["uniform"]:
                        win_secs = wi["min"] / sfreq
                        b.add_row(
                            "Window",
                            f"{wi['min']} samples ({win_secs:.3f} s)",
                        )
                    else:
                        min_secs = wi["min"] / sfreq
                        max_secs = wi["max"] / sfreq
                        b.add_row(
                            "Window",
                            f"{wi['min']}-{wi['max']} samples"
                            f" ({min_secs:.3f}-{max_secs:.3f} s)",
                        )
                if summary["target_info"]:
                    b.add_row("Targets", summary["target_info"])
                if summary["extra_columns"]:
                    b.add_row(
                        "Extra meta",
                        ", ".join(summary["extra_columns"]),
                    )
            except (TypeError, AttributeError):
                pass

        return b

    def __repr__(self) -> str:
        return self._build_repr().to_repr()

    def _repr_html_(self):
        return self._build_repr().to_html()

    def to_epochs_dataset(self) -> BaseConcatDataset[WindowsDataset]:
        """Converts this :class:`BaseConcatDataset` such that all datasets are :class:`WindowsDataset` with ``mne.Epochs``.

        In Braindecode, the data can either be stored as ``mne.io.Raw`` (in :class:`EEGWindowsDataset`)
        or as ``mne.Epochs`` (in :class:`WindowsDataset`). This function converts all the underlying datasets to
        :class:`WindowsDataset` with ``mne.Epochs``.
        This can be useful for reducing disk space when you want to save a dataset.

        Returns
        -------
        BaseConcatDataset[WindowsDataset]
            A new :class:`BaseConcatDataset` where all datasets are :class:`WindowsDataset` with ``mne.Epochs``.

        Raises
        ------
        ValueError
            If any of the underlying datasets is a :class:`RawDataset` or any other type that is not
            :class:`EEGWindowsDataset` or :class:`WindowsDataset`, as they cannot be converted to epochs.
        """
        datasets = self.datasets
        if not all(
            isinstance(ds, (EEGWindowsDataset, WindowsDataset)) for ds in datasets
        ):
            raise ValueError(
                "All datasets must be EEGWindowsDataset or WindowsDataset to convert to WindowsDataset."
            )
        new_datasets: list[WindowsDataset] = []
        for ds in datasets:
            if isinstance(ds, EEGWindowsDataset):
                new_ds = ds.to_epochs_dataset()
                new_datasets.append(new_ds)
            elif isinstance(ds, WindowsDataset):
                new_datasets.append(ds)
        return BaseConcatDataset(
            new_datasets, target_transform=self.target_transform, lazy=self._lazy
        )
