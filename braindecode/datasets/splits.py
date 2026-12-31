"""Group-disjoint cross-validation utilities for :class:`BaseConcatDataset`."""

# Authors: The braindecode developers
#
# License: BSD (3-clause)

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from braindecode._validation import check_random_state

from .base import BaseConcatDataset

__all__ = ["create_grouped_folds", "validate_group_disjointness"]


def _normalize_group_columns(group_by: str | Sequence[str]) -> tuple[str, ...]:
    """Validate and normalize ``group_by`` into a non-empty tuple of column names."""
    if isinstance(group_by, str):
        if not group_by:
            raise ValueError(
                "group_by must be a non-empty column name or sequence of column names."
            )
        return (group_by,)

    if not isinstance(group_by, Sequence) or isinstance(group_by, (bytes, bytearray)):
        raise TypeError(
            f"group_by must be a str or a sequence of str, got {type(group_by).__name__}."
        )

    cols = tuple(group_by)
    if not cols:
        raise ValueError("group_by must not be empty.")
    for col in cols:
        if not isinstance(col, str):
            raise TypeError(
                f"group_by column names must be str, got {type(col).__name__}."
            )
        if not col:
            raise ValueError("group_by column names must be non-empty strings.")
    if len(set(cols)) != len(cols):
        raise ValueError(f"group_by contains duplicate column names: {list(cols)!r}.")
    return cols


def _extract_group_keys(
    dataset: BaseConcatDataset,
    group_cols: tuple[str, ...],
) -> list[Any]:
    """Extract per-recording group keys from ``dataset.description``."""
    if not isinstance(dataset, BaseConcatDataset):
        raise TypeError(f"Expected a BaseConcatDataset, got {type(dataset).__name__}.")
    if not dataset.datasets:
        raise ValueError("dataset must contain at least one subdataset.")

    description = dataset.description
    missing_cols = [col for col in group_cols if col not in description.columns]
    if missing_cols:
        raise KeyError(
            f"Column(s) {missing_cols} not found in dataset.description "
            f"(available columns: {list(description.columns)})."
        )

    subset = description.loc[:, list(group_cols)]
    missing_mask = subset.isna().any(axis=1)
    if missing_mask.any():
        bad_positions = np.flatnonzero(missing_mask.to_numpy()).tolist()
        raise ValueError(
            f"Missing values found in group_by column(s) {list(group_cols)} "
            f"at dataset positions {bad_positions}."
        )

    if len(group_cols) == 1:
        return subset.iloc[:, 0].tolist()
    return list(subset.itertuples(index=False, name=None))


def _is_comparable_values(values: Sequence[Any]) -> bool:
    """Return whether all values share a mutually orderable type."""
    types = {type(v) for v in values}
    if len(types) <= 1:
        return True
    return all(
        isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
        for v in values
    )


def _mixed_sort_key(key: Any, *, composite: bool) -> Any:
    """Total-order sort key for columns containing mixed incomparable types."""
    if composite:
        return tuple((type(v).__qualname__, str(v)) for v in key)
    return (type(key).__qualname__, str(key))


def _encode_group_keys(
    group_keys: Sequence[Any], n_cols: int
) -> tuple[np.ndarray, int]:
    """Encode group keys into canonical sorted 1-D integer codes."""
    if n_cols == 1:
        comparable = _is_comparable_values(group_keys)
    else:
        comparable = all(
            _is_comparable_values([key[col] for key in group_keys])
            for col in range(n_cols)
        )

    if comparable:
        keys_arr = np.empty(len(group_keys), dtype=object)
        keys_arr[:] = group_keys
        unique_keys, codes = np.unique(keys_arr, return_inverse=True)
        return codes.astype(np.int64, copy=False), len(unique_keys)

    composite = n_cols > 1
    unique_keys_list = sorted(
        dict.fromkeys(group_keys),
        key=lambda k: _mixed_sort_key(k, composite=composite),
    )
    key_to_code = {key: i for i, key in enumerate(unique_keys_list)}
    codes = np.fromiter(
        (key_to_code[key] for key in group_keys),
        dtype=np.int64,
        count=len(group_keys),
    )
    return codes, len(unique_keys_list)


def validate_group_disjointness(
    splits: Mapping[Any, BaseConcatDataset] | Sequence[BaseConcatDataset],
    group_by: str | Sequence[str],
) -> None:
    """Validate that groups do not overlap across dataset partitions.

    Inspects recording-level metadata in each partition's ``description``
    DataFrame and raises a :class:`ValueError` if any group appears in more
    than one partition.

    .. warning::

        Disjointness is checked only for the exact grouping key specified by
        ``group_by``. Passing composite columns such as
        ``["subject", "session"]`` verifies that no ``(subject, session)`` pair
        appears in more than one partition, while still allowing recordings
        from the **same subject** (from different sessions) across train and
        test partitions. To prevent cross-subject leakage, pass
        ``group_by="subject"``.

    Parameters
    ----------
    splits : Mapping[Any, BaseConcatDataset] | Sequence[BaseConcatDataset]
        Two or more dataset partitions to check for group overlap, provided
        either as a mapping (for example ``{"train": train_ds, "test": test_ds}``)
        or as a sequence of :class:`~braindecode.datasets.BaseConcatDataset`
        instances.
    group_by : str | Sequence[str]
        Column name or sequence of column names in each partition's
        ``description`` DataFrame defining independent groups (for example
        ``"subject"`` or ``["subject", "session"]``).

    Raises
    ------
    TypeError
        If ``splits`` is not a mapping or sequence of
        :class:`~braindecode.datasets.BaseConcatDataset`, or if ``group_by``
        contains non-string values.
    KeyError
        If any column in ``group_by`` is missing from a partition's
        ``description``.
    ValueError
        If fewer than two partitions are provided, if ``group_by`` is empty or
        contains missing values, or if any group overlaps across two or more
        partitions.
    """
    group_cols = _normalize_group_columns(group_by)

    if isinstance(splits, Mapping):
        named_splits = [(str(name), ds) for name, ds in splits.items()]
    elif isinstance(splits, Sequence) and not isinstance(
        splits, (str, bytes, bytearray)
    ):
        named_splits = [(str(i), ds) for i, ds in enumerate(splits)]
    else:
        raise TypeError(
            "splits must be a mapping or sequence of BaseConcatDataset, "
            f"got {type(splits).__name__}."
        )

    if len(named_splits) < 2:
        raise ValueError(
            "validate_group_disjointness requires at least 2 partitions, "
            f"got {len(named_splits)}."
        )

    group_to_partitions: dict[Any, list[str]] = {}
    for partition_name, ds in named_splits:
        for key in dict.fromkeys(_extract_group_keys(ds, group_cols)):
            group_to_partitions.setdefault(key, []).append(partition_name)

    overlaps = {
        group: parts for group, parts in group_to_partitions.items() if len(parts) > 1
    }
    if overlaps:
        details = ", ".join(
            f"{group!r} (in {parts})" for group, parts in overlaps.items()
        )
        raise ValueError(
            f"Group leakage detected for group_by={group_by!r}: "
            f"overlapping groups across partitions: {details}."
        )


def create_grouped_folds(
    dataset: BaseConcatDataset,
    group_by: str | Sequence[str],
    n_splits: int = 5,
    *,
    shuffle: bool = False,
    random_state: int | np.random.RandomState | None = None,
    stratify_by: str | None = None,
) -> list[dict[str, BaseConcatDataset]]:
    """Create group-disjoint cross-validation folds from a dataset.

    Splits ``dataset`` at the recording level (``dataset.datasets``) using
    :class:`sklearn.model_selection.GroupKFold` or, when ``stratify_by`` is
    provided, :class:`sklearn.model_selection.StratifiedGroupKFold`. Group keys
    are encoded in canonical sorted order so fold assignments do not depend on
    recording load order. Because splitting operates on recording indices via
    :meth:`~braindecode.datasets.BaseConcatDataset.split`, it works both before
    and after windowing and preserves ``dataset.target_transform`` on every
    returned partition.

    .. warning::

        Only grouping by ``group_by="subject"`` (or the coarsest independent
        unit) prevents cross-subject leakage. Composite grouping keys such as
        ``group_by=["subject", "session"]`` keep each ``(subject, session)``
        pair disjoint between train and test, while still allowing different
        sessions of the **same subject** to appear in both train and test.

    Parameters
    ----------
    dataset : BaseConcatDataset
        Concatenated recording or windowed dataset whose ``description``
        DataFrame holds the grouping (and optional stratification) columns.
    group_by : str | Sequence[str]
        Column name or sequence of column names in ``dataset.description``
        defining independent groups (for example ``"subject"`` or
        ``["subject", "session"]``). Every recording belonging to a group is
        placed entirely in either ``"train"`` or ``"test"`` for each fold.
    n_splits : int, default=5
        Number of cross-validation folds. Must be at least 2 and at most the
        number of unique groups.
    shuffle : bool, default=False
        Whether to shuffle groups before assigning them to folds.
    random_state : int | np.random.RandomState | None, default=None
        Random seed or generator used when ``shuffle=True``. Must be ``None``
        when ``shuffle=False``.
    stratify_by : str | None, default=None
        Optional column name in ``dataset.description`` containing
        recording-level class labels for stratified grouped splitting via
        :class:`sklearn.model_selection.StratifiedGroupKFold`.

    Returns
    -------
    folds : list of dict[str, BaseConcatDataset]
        List of length ``n_splits``, where each entry is a dictionary
        ``{"train": train_dataset, "test": test_dataset}`` with verified group
        disjointness and preserved ``target_transform``.

    Raises
    ------
    TypeError
        If ``dataset`` is not a :class:`~braindecode.datasets.BaseConcatDataset`,
        or if ``group_by``, ``n_splits``, ``shuffle``, or ``stratify_by`` have
        invalid types.
    KeyError
        If any column in ``group_by`` or ``stratify_by`` is missing from
        ``dataset.description``.
    ValueError
        If ``n_splits < 2`` or exceeds the number of unique groups, if
        ``random_state`` is passed with ``shuffle=False``, if grouping or
        stratification columns contain missing values, or if stratification
        targets are invalid for
        :class:`~sklearn.model_selection.StratifiedGroupKFold`.
    """
    group_cols = _normalize_group_columns(group_by)

    if isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer)):
        raise TypeError(f"n_splits must be an integer, got {type(n_splits).__name__}.")
    n_splits_int = int(n_splits)
    if n_splits_int < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits_int}.")

    if not isinstance(shuffle, bool):
        raise TypeError(f"shuffle must be a bool, got {type(shuffle).__name__}.")
    if not shuffle and random_state is not None:
        raise ValueError(
            "Setting random_state has no effect when shuffle=False. "
            "Leave random_state=None or set shuffle=True."
        )

    if stratify_by is not None:
        if not isinstance(stratify_by, str):
            raise TypeError(
                f"stratify_by must be a str or None, got {type(stratify_by).__name__}."
            )
        if not stratify_by:
            raise ValueError("stratify_by must be a non-empty column name or None.")

    group_keys = _extract_group_keys(dataset, group_cols)
    group_codes, n_groups = _encode_group_keys(group_keys, len(group_cols))
    if n_splits_int > n_groups:
        raise ValueError(
            f"n_splits ({n_splits_int}) cannot be greater than the number of "
            f"unique groups ({n_groups})."
        )

    indices = np.arange(len(dataset.datasets))
    splits_iter: Iterable[tuple[np.ndarray, np.ndarray]]
    if stratify_by is not None:
        description = dataset.description
        if stratify_by not in description.columns:
            raise KeyError(
                f"Column {stratify_by!r} not found in dataset.description "
                f"(available columns: {list(description.columns)})."
            )
        stratify_series = description[stratify_by]
        missing_mask = stratify_series.isna()
        if missing_mask.any():
            bad_positions = np.flatnonzero(missing_mask.to_numpy()).tolist()
            raise ValueError(
                f"Missing values found in stratify_by column {stratify_by!r} "
                f"at dataset positions {bad_positions}."
            )
        splitter = StratifiedGroupKFold(
            n_splits=n_splits_int, shuffle=shuffle, random_state=random_state
        )
        splits_iter = splitter.split(
            indices, stratify_series.to_numpy(), groups=group_codes
        )
    elif not shuffle:
        splits_iter = GroupKFold(n_splits=n_splits_int).split(
            indices, groups=group_codes
        )
    elif "shuffle" in inspect.signature(GroupKFold.__init__).parameters:
        splits_iter = GroupKFold(
            n_splits=n_splits_int, shuffle=True, random_state=random_state
        ).split(indices, groups=group_codes)
    else:
        # scikit-learn < 1.6 lacks shuffle/random_state on GroupKFold.
        permuted_groups = check_random_state(random_state).permutation(n_groups)
        splits_iter = [
            (
                indices[~np.isin(group_codes, test_groups)],
                indices[np.isin(group_codes, test_groups)],
            )
            for test_groups in np.array_split(permuted_groups, n_splits_int)
        ]

    folds: list[dict[str, BaseConcatDataset]] = []
    for train_idx, test_idx in splits_iter:
        fold = dataset.split({"train": train_idx.tolist(), "test": test_idx.tolist()})
        validate_group_disjointness(fold, group_by=group_by)
        folds.append(fold)
    return folds
