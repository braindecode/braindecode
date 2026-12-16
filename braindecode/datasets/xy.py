# Authors: Lukas Gemein <l.gemein@gmail.com>
#          Robin Schirrmeister <robintibor@gmail.com>
#
# License: BSD (3-clause)

from __future__ import annotations

import logging
from typing import Literal

import mne
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .base import BaseConcatDataset, RawDataset

log = logging.getLogger(__name__)


def create_from_X_y(
    X: NDArray,
    y: ArrayLike,
    drop_last_window: bool,
    sfreq: float,
    ch_names: ArrayLike | None = None,
    window_size_samples: int | None = None,
    window_stride_samples: int | None = None,
) -> BaseConcatDataset:
    """Create a BaseConcatDataset of WindowsDatasets from X and y to be used for.

    decoding with skorch and braindecode, where X is a list of pre-cut trials
    and y are corresponding targets.

    Parameters
    ----------
    X : array-like
        list of pre-cut trials as n_trials x n_channels x n_times
    y : array-like
        targets corresponding to the trials
    drop_last_window : bool
        whether or not have a last overlapping window, when
        windows/windows do not equally divide the continuous signal
    sfreq : float
        Sampling frequency of signals.
    ch_names : array-like
        Names of the channels.
    window_size_samples : int
        window size
    window_stride_samples : int
        stride between windows

    Returns
    -------
    windows_datasets : BaseConcatDataset
        X and y transformed to a dataset format that is compatible with skorch
        and braindecode
    """
    # Prevent circular import
    from ..preprocessing.windowers import (
        create_fixed_length_windows,
    )

    # zip() below would silently drop the trials or targets without a partner
    if len(X) != len(y):
        raise ValueError(
            f"X and y must have the same length, got {len(X)} trials and "
            f"{len(y)} targets."
        )

    n_samples_per_x = []
    base_datasets = []
    if ch_names is None:
        n_chans = len(X[0])
        ch_names = [str(i) for i in range(n_chans)]
        log.info(f"No channel names given, set to 0-{n_chans}).")
    elif not isinstance(ch_names, (list, tuple, int, str, bytes)):
        ch_names = list(ch_names)

    for x, target in zip(X, y):
        n_samples_per_x.append(x.shape[1])
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq)
        raw = mne.io.RawArray(x, info)
        base_dataset = RawDataset(
            raw, pd.Series({"target": target}), target_name="target"
        )
        base_datasets.append(base_dataset)
    base_datasets = BaseConcatDataset(base_datasets)

    if window_size_samples is None and window_stride_samples is None:
        if not len(np.unique(n_samples_per_x)) == 1:
            raise ValueError(
                "if 'window_size_samples' and "
                "'window_stride_samples' are None, "
                "all trials have to have the same length"
            )
        window_size_samples = n_samples_per_x[0]
        window_stride_samples = n_samples_per_x[0]
    # Map the bool here: passing drop_last_window on would emit a deprecation
    # warning that callers of this function cannot act on.
    on_last_window: Literal["overlap", "drop"] | None = None
    if drop_last_window is not None:
        on_last_window = "drop" if drop_last_window else "overlap"
    windows_datasets = create_fixed_length_windows(
        base_datasets,
        start_offset_samples=0,
        stop_offset_samples=None,
        window_size_samples=window_size_samples,
        window_stride_samples=window_stride_samples,
        on_last_window=on_last_window,
    )
    return windows_datasets
