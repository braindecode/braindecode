"""
Sampler classes.
"""

# Authors: Hubert Banville <hubert.jbanville@gmail.com>
#          Theo Gnassounou <>
#          Young Truong <dt.young112@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#
# License: BSD (3-clause)

from __future__ import annotations

import operator
import random
from collections.abc import Hashable, Iterable, Iterator, Mapping
from numbers import Integral
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from pydantic import NonNegativeInt, PositiveInt
from sklearn.utils import check_random_state
from torch import Tensor
from torch.utils.data import BatchSampler
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data.sampler import Sampler

from braindecode._validation import validate_ranges

_Group = TypeVar("_Group", bound=Hashable)


class GroupedBatchSampler(Sampler[list[int]]):
    """Yield shuffled batches of dataset indices sharing a metadata value.

    Parameters
    ----------
    groups : iterable of hashable
        One group label per sample, in dataset order. For a windowed dataset,
        this can be a metadata column such as the channel count.
    batch_sizes : mapping
        Number of samples per batch for each included group. A group omitted
        from the mapping is skipped. Incomplete batches are dropped per group.
    seed : int, default=0
        Seed shared across ranks. Use the same mapping order on every rank
        and call ``set_epoch(epoch)`` before iterating each epoch to reshuffle.
    num_replicas : int, default=1
        Number of processes sharing the batches. Up to ``num_replicas - 1``
        complete batches are dropped after shuffling for equal step counts.
    rank : int, default=0
        Zero-based process index. Each retained batch goes to one rank.

    Examples
    --------
    For fixed-length REVE windows, budget 4800 channel-windows per batch and
    include recordings with more than six channels:

    >>> from torch.utils.data import DataLoader
    >>> counts = [6, 19, 64] * 300
    >>> sizes = {c: max(1, 4800 // c) for c in sorted(set(counts)) if c > 6}
    >>> sampler = GroupedBatchSampler(counts, sizes, seed=42)
    >>> loader = DataLoader(counts, batch_sampler=sampler)
    >>> sampler.set_epoch(1)
    >>> sorted(len(batch) for batch in loader)
    [75, 75, 75, 75, 252]
    """

    @validate_ranges
    def __init__(
        self,
        groups: Iterable[Hashable] | Tensor,
        batch_sizes: Mapping[_Group, int | np.integer],
        *,
        seed: int = 0,
        num_replicas: PositiveInt = 1,
        rank: NonNegativeInt = 0,
    ) -> None:
        self.seed = operator.index(seed)
        self.epoch = 0
        indices = {group: [] for group in batch_sizes}
        if isinstance(groups, Tensor):
            groups = groups.tolist()
        for index, group in enumerate(groups):
            if group in indices:
                indices[group].append(index)

        self._groups = []
        n_batches = 0
        for group, size in batch_sizes.items():
            if not isinstance(size, Integral) or isinstance(size, bool) or size < 1:
                raise ValueError(
                    f"batch_sizes[{group!r}] must be a positive integer, got {size!r}"
                )
            size = int(size)
            self._groups.append((indices[group], size))
            n_batches += len(indices[group]) // size
        self._batch_indices = DistributedSampler(
            range(n_batches),
            num_replicas=operator.index(num_replicas),
            rank=operator.index(rank),
            shuffle=False,
            drop_last=True,
        )

    def __len__(self) -> int:
        return len(self._batch_indices)

    def set_epoch(self, epoch: int) -> None:
        """Select the epoch to shuffle, including when resuming training."""
        self.epoch = operator.index(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        # Match the REVE recipe's independent random stream for each seed/epoch.
        rng = random.Random(f"{self.seed}-{self.epoch}")  # nosec B311
        batches = []
        for indices, size in self._groups:
            shuffled = indices.copy()
            rng.shuffle(shuffled)
            batches.extend(BatchSampler(shuffled, size, drop_last=True))
        rng.shuffle(batches)
        return (batches[i] for i in self._batch_indices)


def _group_windows_by_recording(
    metadata: pd.DataFrame, required_keys: list[str] | None = None
) -> pd.DataFrame:
    """Return one row per recording, with the positions (``index``) and start
    samples (``i_start_in_trial``) of its windows, sorted by subject, session
    and run.

    A recording is a dataset of the BaseConcatDataset, marked by the
    ``i_dataset`` column of ``get_metadata()``; an integer index starting
    again also starts one, for metadata concatenated from several
    ``get_metadata()`` calls. Without ``i_dataset``, the windows sharing
    subject, session and run form a recording. With ``required_keys``, rows
    are indexed by recording position and those keys.
    """
    keys = [k for k in ["subject", "session", "run"] if k in metadata.columns]
    windows = pd.DataFrame({k: metadata[k].to_numpy() for k in keys})
    if "i_dataset" in metadata.columns:
        new = metadata["i_dataset"].diff().ne(0).to_numpy()
        if pd.api.types.is_integer_dtype(metadata.index):
            new = new | (metadata.index.to_series().diff() <= 0).to_numpy()
        windows["recording"] = new.cumsum()
        keys.append("recording")
    elif not keys:
        raise ValueError(
            "metadata must contain the i_dataset column of "
            "BaseConcatDataset.get_metadata() or at least one of the "
            "columns subject, session or run."
        )
    windows["index"] = np.arange(len(metadata))
    # every window is kept, so that positions and start samples stay aligned
    windows["i_start_in_trial"] = metadata["i_start_in_trial"].to_numpy()
    if required_keys is not None:
        missing_keys = [k for k in required_keys if k not in metadata.columns]
        if len(missing_keys) > 0:
            raise ValueError(f"Columns {missing_keys} were not found in metadata.")
        # recordings by position: label lookups fail on a missing session or run
        windows["i_recording"] = windows.groupby(keys, dropna=False).ngroup()
        for k in required_keys:
            windows[k] = metadata[k].to_numpy()
        keys = ["i_recording", *required_keys]
    info = windows.groupby(keys, dropna=False)[["index", "i_start_in_trial"]].agg(list)
    for col in info:
        info[col] = info[col].map(np.array)
    return info


class RecordingSampler(Sampler):
    """Base sampler simplifying sampling from recordings.

    Parameters
    ----------
    metadata : pd.DataFrame
        DataFrame with at least one of {subject, session, run} columns for each
        window in the BaseConcatDataset to sample examples from. Normally
        obtained with `BaseConcatDataset.get_metadata()`, whose ``i_dataset``
        column makes each dataset one recording; without it, the windows
        sharing subject, session and run form one recording. For instance,
        `metadata.head()` might look like this:
        +-------------------+-----------------+-----------------+--------+----------+-----------+-------+
        | i_window_in_trial | i_start_in_trial| i_stop_in_trial | target | subject  | session   | run   |
        +===================+=================+=================+========+==========+===========+=======+
        | 0                 | 0               | 500             | -1     | 4        | session_T | run_0 |
        +-------------------+-----------------+-----------------+--------+----------+-----------+-------+
        | 1                 | 500             | 1000            | -1     | 4        | session_T | run_0 |
        +-------------------+-----------------+-----------------+--------+----------+-----------+-------+
        | 2                 | 1000            | 1500            | -1     | 4        | session_T | run_0 |
        +-------------------+-----------------+-----------------+--------+----------+-----------+-------+
        | 3                 | 1500            | 2000            | -1     | 4        | session_T | run_0 |
        +-------------------+-----------------+-----------------+--------+----------+-----------+-------+
        | 4                 | 2000            | 2500            | -1     | 4        | session_T | run_0 |
        +-------------------+-----------------+-----------------+--------+----------+-----------+-------+

    random_state : np.RandomState | int | None
        Random state.

    Attributes
    ----------
    info : pd.DataFrame
        Series with MultiIndex index which contains the subject, session, run,
        recording and window indices information in an easily accessible
        structure for quick sampling of windows.
    n_recordings : int
        Number of recordings available.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "__init__" in cls.__dict__:
            setattr(cls, "__init__", validate_ranges(cls.__init__))

    def __init__(
        self,
        metadata: pd.DataFrame,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.metadata = metadata
        self.info = self._init_info(metadata)
        self.rng = check_random_state(random_state)

    def _init_info(
        self, metadata: pd.DataFrame, required_keys: list[str] | None = None
    ) -> pd.DataFrame:
        """Initialize ``info`` DataFrame.

        Parameters
        ----------
        required_keys : list(str) | None
            List of additional columns of the metadata DataFrame that we should
            groupby when creating ``info``.

        Returns
        -------
            See class attributes.
        """
        return _group_windows_by_recording(metadata, required_keys)

    def sample_recording(self) -> int | np.integer:
        """Return a random recording index."""
        # XXX docstring missing
        return self.rng.choice(self.n_recordings)

    def sample_window(self, rec_ind: int | None = None) -> tuple[int, int]:
        """Return a specific window."""
        # XXX docstring missing
        if rec_ind is None:
            rec_ind = self.sample_recording()
        win_ind = self.rng.choice(self.info.iloc[rec_ind]["index"])
        return win_ind, rec_ind

    def __iter__(self) -> Iterator[Any]:
        # each subclass yields its own sample shape: the indices of a
        # window, or of a sequence of windows
        raise NotImplementedError

    @property
    def n_recordings(self) -> int:
        return self.info.shape[0]


class DistributedRecordingSampler(DistributedSampler):
    """Base sampler simplifying sampling from recordings in distributed setting.

    Parameters
    ----------
    metadata : pd.DataFrame
        See RecordingSampler. For instance,
        `metadata.head()` might look like this::

            i_window_in_trial  i_start_in_trial  i_stop_in_trial  target  subject    session    run
            0                  0                 0              500      -1        4  session_T  run_0
            1                  1               500             1000      -1        4  session_T  run_0
            2                  2              1000             1500      -1        4  session_T  run_0
            3                  3              1500             2000      -1        4  session_T  run_0
            4                  4              2000             2500      -1        4  session_T  run_0

    random_state : np.RandomState | int | None
        Random state. An int is also used as the ``seed`` with which
        :class:`torch.utils.data.distributed.DistributedSampler` shuffles the
        recordings among processes; otherwise that seed is 0 (torch's default),
        so that every process splits the recordings the same way.

    Attributes
    ----------
    info : pd.DataFrame
        See RecordingSampler.
    n_recordings : int
        Number of recordings available.
    kwargs : dict
        Additional keyword arguments to pass to torch DistributedSampler.
        See https://pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "__init__" in cls.__dict__:
            setattr(cls, "__init__", validate_ranges(cls.__init__))

    def __init__(
        self,
        metadata: pd.DataFrame,
        random_state: int | np.random.RandomState | None = None,
        **kwargs: Any,
    ) -> None:
        self.metadata = metadata
        self.info = self._init_info(metadata)
        self.rng = check_random_state(random_state)
        # DistributedSampler needs an int seed (it shuffles with seed + epoch),
        # and the same one on every process: None or a RandomState would give
        # each process its own draw, so fall back to torch's default seed
        seed = kwargs.pop("seed", None)
        if seed is None:
            seed = (
                int(random_state) if isinstance(random_state, (int, np.integer)) else 0
            )
        # send information to DistributedSampler parent to handle data splitting among workers
        super().__init__(self.info, seed=seed, **kwargs)

    def _init_info(
        self, metadata: pd.DataFrame, required_keys: list[str] | None = None
    ) -> pd.DataFrame:
        """Initialize ``info`` DataFrame.

        Parameters
        ----------
        required_keys : list(str) | None
            List of additional columns of the metadata DataFrame that we should
            groupby when creating ``info``.

        Returns
        -------
            See class attributes.
        """
        return _group_windows_by_recording(metadata, required_keys)

    def sample_recording(self) -> int | np.integer:
        """Return a random recording index.
        super().__iter__() contains indices of datasets specific to the current process
        determined by the DistributedSampler
        """
        # XXX docstring missing
        return self.rng.choice(list(super().__iter__()))

    def sample_window(self, rec_ind: int | None = None) -> tuple[int, int]:
        """Return a specific window."""
        # XXX docstring missing
        if rec_ind is None:
            rec_ind = self.sample_recording()
        win_ind = self.rng.choice(self.info.iloc[rec_ind]["index"])
        return win_ind, rec_ind

    @property
    def n_recordings(self) -> int:
        return super().__len__()


class SequenceSampler(RecordingSampler):
    """Sample sequences of consecutive windows.

    Recordings holding fewer than ``n_windows`` windows cannot contain a full
    sequence and contribute none.

    Parameters
    ----------
    metadata : pd.DataFrame
        See RecordingSampler.
    n_windows : int
        Number of consecutive windows in a sequence.
    n_windows_stride : int
        Number of windows between two consecutive sequences.
    randomize : bool
        If True, sample sequences randomly. If False, sample sequences in
        order.
    random_state : np.random.RandomState | int | None
        Random state.

    Attributes
    ----------
    info : pd.DataFrame
        See RecordingSampler.
    file_ids : np.ndarray of ints
        Array of shape (n_sequences,) that indicates from which file each
        sequence comes from. Useful e.g. to do self-ensembling.
    """

    def __init__(
        self,
        metadata: pd.DataFrame,
        n_windows: PositiveInt,
        n_windows_stride: PositiveInt,
        randomize: bool = False,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        super().__init__(metadata, random_state=random_state)
        self.randomize = randomize
        self.n_windows = n_windows
        self.n_windows_stride = n_windows_stride
        self.start_inds, self.file_ids = self._compute_seq_start_inds()

    def _compute_seq_start_inds(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute sequence start indices.

        Returns
        -------
        np.ndarray :
            Array of shape (n_sequences,) containing the indices of the first
            windows of possible sequences.
        np.ndarray :
            Array of shape (n_sequences,) containing the unique file number of
            each sequence. Useful e.g. to do self-ensembling.
        """
        # the windows of a recording need not be contiguous in the metadata
        # (no i_dataset column): sequences are read from each recording's
        # windows, by recording and position of their first window
        self._rec_inds = list(self.info["index"])
        starts = [
            np.arange(0, len(inds) - self.n_windows + 1, self.n_windows_stride)
            for inds in self._rec_inds
        ]
        # a typed array keeps the ids integer when a recording yields no sequence
        file_ids = [
            np.full(len(pos), i, dtype=np.int64) for i, pos in enumerate(starts)
        ]
        self._seq_starts = np.concatenate(starts).astype(np.int64)
        file_ids = np.concatenate(file_ids)
        start_inds = np.array(
            [self._rec_inds[i][p] for i, p in zip(file_ids, self._seq_starts)],
            dtype=np.int64,
        )
        return start_inds, file_ids

    def __len__(self) -> int:
        return len(self.start_inds)

    def __iter__(self) -> Iterator[tuple[int, ...]]:
        order = np.arange(len(self.start_inds))
        if self.randomize:
            self.rng.shuffle(order)
        for i in order:
            start = self._seq_starts[i]
            inds = self._rec_inds[self.file_ids[i]]
            yield tuple(inds[start : start + self.n_windows].tolist())


class BalancedSequenceSampler(RecordingSampler):
    """Balanced sampling of sequences of consecutive windows with categorical
    targets.

    Balanced sampling of sequences inspired by the approach of [Perslev2021]_:
    1. Uniformly sample a recording out of the available ones.
    2. Uniformly sample one of the classes.
    3. Sample a window of the corresponding class in the selected recording.
    4. Extract a sequence of windows around the sampled window.

    Recordings holding fewer than ``n_windows`` windows cannot contain a full
    sequence and are left out of step 1, as they are in
    :class:`SequenceSampler`.

    Parameters
    ----------
    metadata : pd.DataFrame
        See RecordingSampler.
        Must contain a column `target` with categorical targets.
    n_windows : int
        Number of consecutive windows in a sequence.
    n_sequences : int
        Number of sequences to sample.
    random_state : np.random.RandomState | int | None
        Random state.

    References
    ----------
    .. [Perslev2021] Perslev M, Darkner S, Kempfner L, Nikolic M, Jennum PJ,
           Igel C. U-Sleep: resilient high-frequency sleep staging. npj Digit.
           Med. 4, 72 (2021).
           https://github.com/perslev/U-Time/blob/master/utime/models/usleep.py
    """

    def __init__(
        self,
        metadata: pd.DataFrame,
        n_windows: PositiveInt,
        n_sequences: PositiveInt = 10,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        super().__init__(metadata, random_state=random_state)

        self.n_windows = n_windows
        self.n_sequences = n_sequences
        self.info_class = self._init_info(metadata, required_keys=["target"])
        self.long_enough_recordings = self._find_long_enough_recordings()

    def _find_long_enough_recordings(self) -> np.ndarray:
        """Return the indices of the recordings that can hold a full sequence.

        Returns
        -------
        np.ndarray :
            Array of recording indices holding at least ``n_windows`` windows.
        """
        n_windows_per_rec = self.info["index"].apply(len).to_numpy()
        if n_windows_per_rec.size == 0:
            raise ValueError("Cannot build sequences from empty metadata.")

        long_enough = np.flatnonzero(n_windows_per_rec >= self.n_windows)
        if len(long_enough) == 0:
            raise ValueError(
                f"No recording holds enough windows to build a sequence of "
                f"{self.n_windows} windows. The longest recording has "
                f"{n_windows_per_rec.max()} windows. Reduce n_windows to at "
                f"most that value, or, if each dataset holds one trial of a "
                f"recording, pass the metadata without its i_dataset column to "
                f"group the trials by subject, session and run."
            )
        return long_enough

    def sample_recording(self) -> int | np.integer:
        """Return a random recording index among the ones long enough."""
        return self.rng.choice(self.long_enough_recordings)

    def sample_class(self, rec_ind: int | None = None) -> tuple[int, int]:
        """Return a random class.

        Parameters
        ----------
        rec_ind : int | None
            Index to the recording to sample from. If None, the recording will
            be uniformly sampled across available recordings.

        Returns
        -------
        int
            Sampled class.
        int
            Index to the recording the class was sampled from.
        """
        if rec_ind is None:
            rec_ind = self.sample_recording()
        available_classes = self.info_class.loc[rec_ind].index
        return self.rng.choice(available_classes), rec_ind

    def _sample_seq_start_ind(
        self, rec_ind: int | None = None, class_ind: int | None = None
    ) -> tuple[int, int | None, int]:
        """Sample a sequence and return its start index.

        Sample a window associated with a random recording and a random class
        and randomly sample a sequence with it inside. The function returns the
        index of the beginning of the sequence.

        Parameters
        ----------
        rec_ind : int | None
            Index to the recording to sample from. If None, the recording will
            be uniformly sampled across available recordings.
        class_ind : int | None
            If provided as int, sample a window of the corresponding class. If
            None, the class will be uniformly sampled across available classes.

        Returns
        -------
        int
            Index of the first window of the sequence.
        int
            Corresponding recording index.
        int
            Class of the sampled window.
        """
        if class_ind is None:
            class_ind, rec_ind = self.sample_class(rec_ind)

        rec_inds = self.info.iloc[rec_ind]["index"]
        len_rec_inds = len(rec_inds)

        available_indices = self.info_class.loc[(rec_ind, class_ind), "index"]
        win_ind = self.rng.choice(available_indices)
        win_ind_in_rec = np.where(rec_inds == win_ind)[0][0]

        # Minimum and maximum start indices in the sequence
        min_pos = max(0, win_ind_in_rec - self.n_windows + 1)
        max_pos = min(len_rec_inds - self.n_windows, win_ind_in_rec)
        start_ind = rec_inds[self.rng.randint(min_pos, max_pos + 1)]

        return start_ind, rec_ind, class_ind

    def __len__(self) -> int:
        return self.n_sequences

    def __iter__(self) -> Iterator[tuple[int, ...]]:
        for _ in range(self.n_sequences):
            start_ind, rec_ind, _ = self._sample_seq_start_ind()
            # the windows of a recording need not be contiguous in the metadata
            rec_inds = self.info.iloc[rec_ind]["index"]
            start = rec_inds.searchsorted(start_ind)
            yield tuple(rec_inds[start : start + self.n_windows].tolist())
