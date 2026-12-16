# Authors: Lukas Gemein <l.gemein@gmail.com>
#          Robin Schirrmeister <robintibor@gmail.com>
#
# License: BSD (3-clause)

from __future__ import annotations

from typing import Literal

import mne
import numpy as np
import pandas as pd

from .base import BaseConcatDataset, RawDataset, WindowsDataset


def create_from_mne_raw(
    raws: list[mne.io.BaseRaw],
    trial_start_offset_samples: int,
    trial_stop_offset_samples: int,
    window_size_samples: int,
    window_stride_samples: int,
    drop_last_window: bool,
    descriptions: list[dict | pd.Series] | None = None,
    mapping: dict[str, int] | None = None,
    preload: bool = False,
    drop_bad_windows: bool = True,
    accepted_bads_ratio: float = 0.0,
) -> BaseConcatDataset:
    """Create WindowsDatasets from mne.RawArrays.

    Parameters
    ----------
    raws : array-like
        list of mne.RawArrays
    trial_start_offset_samples : int
        start offset from original trial onsets in samples
    trial_stop_offset_samples : int
        stop offset from original trial stop in samples
    window_size_samples : int
        window size
    window_stride_samples : int
        stride between windows
    drop_last_window : bool
        whether or not have a last overlapping window, when
        windows do not equally divide the continuous signal
    descriptions : array-like
        list of dicts or pandas.Series with additional information about the raws
    mapping : dict(str: int)
        mapping from event description to target value
    preload : bool
        if True, preload the data of the Epochs objects.
    drop_bad_windows : bool
        If True, call `.drop_bad()` on the resulting mne.Epochs object. This
        step allows identifying e.g., windows that fall outside of the
        continuous recording. It is suggested to run this step here as otherwise
        the BaseConcatDataset has to be updated as well.
    accepted_bads_ratio : float, optional
        Acceptable proportion of trials withinconsistent length in a raw. If
        the number of trials whose length is exceeded by the window size is
        smaller than this, then only the corresponding trials are dropped, but
        the computation continues. Otherwise, an error is raised. Defaults to
        0.0 (raise an error).

    Returns
    -------
    windows_datasets : BaseConcatDataset
        X and y transformed to a dataset format that is compatible with skorch
        and braindecode
    """
    # Prevent circular import
    from ..preprocessing.windowers import create_windows_from_events

    if descriptions is not None:
        if len(descriptions) != len(raws):
            raise ValueError(
                f"length of 'raws' ({len(raws)}) and 'description' "
                f"({len(descriptions)}) has to match"
            )
        base_datasets = [RawDataset(raw, desc) for raw, desc in zip(raws, descriptions)]
    else:
        base_datasets = [RawDataset(raw) for raw in raws]

    base_datasets = BaseConcatDataset(base_datasets)
    # Map the bool here: passing drop_last_window on would emit a deprecation
    # warning that callers of this function cannot act on.
    on_last_window: Literal["overlap", "drop"] | None = None
    if drop_last_window is not None:
        on_last_window = "drop" if drop_last_window else "overlap"
    windows_datasets = create_windows_from_events(
        base_datasets,
        trial_start_offset_samples=trial_start_offset_samples,
        trial_stop_offset_samples=trial_stop_offset_samples,
        window_size_samples=window_size_samples,
        window_stride_samples=window_stride_samples,
        on_last_window=on_last_window,
        mapping=mapping,
        drop_bad_windows=drop_bad_windows,
        preload=preload,
        accepted_bads_ratio=accepted_bads_ratio,
    )
    return windows_datasets


def create_from_mne_epochs(
    list_of_epochs: list[mne.BaseEpochs],
    window_size_samples: int,
    window_stride_samples: int,
    drop_last_window: bool,
    descriptions: list[dict | pd.Series] | None = None,
    mapping: dict[str | int, int] | None = None,
    preload: bool = False,
    picks: str | list | slice | None = None,
    drop_bad_windows: bool = True,
) -> BaseConcatDataset:
    """Create WindowsDatasets from mne.Epochs.

    Parameters
    ----------
    list_of_epochs : array-like
        list of mne.Epochs
    window_size_samples : int
        window size, at most the number of samples of every epoch; a longer
        window raises ``ValueError``
    window_stride_samples : int
        stride between windows
    drop_last_window : bool
        whether or not have a last overlapping window, when
        windows do not equally divide the continuous signal
    descriptions : array-like | None
        list of dicts or pandas.Series with additional information about
        the epochs. If None, no description is added. Length must match
        ``list_of_epochs``. Each description is applied to all windows
        generated from the corresponding Epochs object.
    mapping : dict(str | int: int) | None
        Mapping from event description to target value. Keys can be integer
        event codes (matching ``epochs.events[:, 2]``), their string
        representations, or event names (the keys of ``epochs.event_id``),
        looked up in that order. If None, targets are set to the raw integer
        event codes. If a mapping is provided and an event is not found in the
        mapping, the original event code is kept as-is.
    preload : bool
        if True, preload the data of the Epochs objects.
    picks : str | list | slice | None
        channels to include. If None, all available channels are used.
    drop_bad_windows : bool
        If True, call `.drop_bad()` on the resulting mne.Epochs object.
        This allows identifying windows that fall outside of the valid
        signal range. Defaults to True.

    Notes
    -----
    ``i_start_in_trial`` and ``i_stop_in_trial`` count from ``epochs.events``
    plus ``tmin``. They are recording positions only for epochs cut from one raw
    with ``first_samp`` 0 and not decimated, resampled, time-shifted or
    concatenated; ``mne.EpochsArray`` events are not recording positions.

    Returns
    -------
    windows_datasets : BaseConcatDataset
        X and y transformed to a dataset format that is compatible with skorch
        and braindecode
    """
    # Prevent circular import
    from ..preprocessing.windowers import _check_windowing_arguments

    _check_windowing_arguments(0, 0, window_size_samples, window_stride_samples)
    # Unlike the other windowers, a window here needs a fixed size and stride.
    if not all(
        isinstance(v, (int, np.integer))
        for v in (window_size_samples, window_stride_samples)
    ):
        raise ValueError(
            "create_from_mne_epochs needs int window_size_samples and "
            f"window_stride_samples, got {window_size_samples!r} and "
            f"{window_stride_samples!r}."
        )

    if descriptions is not None:
        if len(descriptions) != len(list_of_epochs):
            raise ValueError(
                f"length of 'list_of_epochs' ({len(list_of_epochs)}) and "
                f"'descriptions' ({len(descriptions)}) has to match"
            )

    # Before any data is copied or windowed. Compared rather than subtracted:
    # an unsigned integer would wrap around.
    for i, epochs in enumerate(list_of_epochs):
        if window_size_samples > len(epochs.times):
            raise ValueError(
                f"window_size_samples ({window_size_samples}) exceeds the "
                f"epoch length of list_of_epochs[{i}] ({len(epochs.times)})"
            )

    list_of_windows_ds = []
    for i, epochs in enumerate(list_of_epochs):
        # drop rejected epochs first (on a copy) so that iterating over the
        # epochs stays aligned with ``epochs.events``; preloaded epochs have
        # already dropped them, so skip copying their data
        if not epochs.preload:
            epochs = epochs.copy().drop_bad()
        event_descriptions = epochs.events[:, 2]
        event_names = {code: name for name, code in epochs.event_id.items()}
        # An epoch's data starts tmin after its event, at the sample MNE rounds to.
        original_trial_starts = epochs.events[:, 0] + round(
            epochs.times[0] * epochs.info["sfreq"]
        )
        stop = len(epochs.times) - window_size_samples

        # already includes last incomplete window start
        starts = np.arange(0, stop + 1, window_stride_samples)

        if not drop_last_window and starts[-1] < stop:
            # if last window does not end at trial stop, make it stop there
            starts = np.append(starts, stop)

        fake_events = [[start, window_size_samples, -1] for start in starts]

        for trial_i, trial in enumerate(epochs):
            # resolve target using mapping if provided
            event_code = event_descriptions[trial_i]
            if mapping is not None:
                target = mapping.get(
                    event_code,
                    mapping.get(
                        str(event_code),
                        mapping.get(event_names.get(event_code), event_code),
                    ),
                )
            else:
                target = event_code

            metadata = pd.DataFrame(
                {
                    "i_window_in_trial": np.arange(len(fake_events)),
                    "i_start_in_trial": starts + original_trial_starts[trial_i],
                    "i_stop_in_trial": starts
                    + original_trial_starts[trial_i]
                    + window_size_samples,
                    "target": len(fake_events) * [target],
                }
            )
            # window size - 1, since tmax is inclusive
            mne_epochs = mne.Epochs(
                mne.io.RawArray(trial, epochs.info),
                fake_events,
                baseline=None,
                tmin=0,
                tmax=(window_size_samples - 1) / epochs.info["sfreq"],
                metadata=metadata,
                preload=preload,
                picks=picks,
            )

            if drop_bad_windows:
                mne_epochs.drop_bad(reject=None, flat=None)

            desc = descriptions[i] if descriptions is not None else None
            windows_ds = WindowsDataset(mne_epochs, description=desc)
            list_of_windows_ds.append(windows_ds)

    return BaseConcatDataset(list_of_windows_ds)
