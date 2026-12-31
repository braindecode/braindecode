# Authors: The braindecode developers
#
# License: BSD (3-clause)

import mne
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

import braindecode.datasets as bd_datasets
import braindecode.datasets.splits as splits_mod
from braindecode.datasets import (
    BaseConcatDataset,
    RawDataset,
    create_grouped_folds,
    validate_group_disjointness,
)
from braindecode.preprocessing import create_fixed_length_windows


class _LegacyGroupKFold:
    """Mimic scikit-learn 1.4/1.5 GroupKFold without shuffle/random_state kwargs."""

    def __init__(self, n_splits: int = 5):
        self.n_splits = n_splits

    def split(self, X, y=None, groups=None):
        return GroupKFold(n_splits=self.n_splits).split(X, y=y, groups=groups)


def _make_raw_concat(
    rows: list[dict],
    *,
    n_times: int = 200,
    target_name: str | None = None,
    target_transform=None,
) -> BaseConcatDataset:
    info = mne.create_info(ch_names=["C3", "C4"], sfreq=100.0, ch_types="eeg")
    datasets = []
    for idx, desc in enumerate(rows):
        data = np.full((2, n_times), float(idx), dtype=np.float64)
        raw = mne.io.RawArray(data, info, verbose=False)
        datasets.append(RawDataset(raw, pd.Series(desc), target_name=target_name))
    return BaseConcatDataset(datasets, target_transform=target_transform)


def _make_subject_dataset(
    n_subjects: int = 6,
    recordings_per_subject: int = 2,
    *,
    target_name: str | None = None,
    target_transform=None,
) -> BaseConcatDataset:
    rows = [
        {
            "subject": f"sub-{sub:02d}",
            "session": f"ses-{rec:02d}",
            "rec_id": sub * recordings_per_subject + rec,
            "label": sub % 2,
        }
        for sub in range(n_subjects)
        for rec in range(recordings_per_subject)
    ]
    return _make_raw_concat(
        rows, target_name=target_name, target_transform=target_transform
    )


def _shift_target(y):
    return y + 100


def _fold_test_groups(
    folds: list[dict[str, BaseConcatDataset]],
    group_by: str | list[str],
) -> list[set]:
    if isinstance(group_by, str):
        return [set(f["test"].description[group_by].tolist()) for f in folds]
    return [
        set(f["test"].description.loc[:, group_by].itertuples(index=False, name=None))
        for f in folds
    ]


@pytest.mark.parametrize(
    ("group_by", "shuffle", "random_state", "stratify_by"),
    [
        ("subject", False, None, None),
        ("subject", True, 42, None),
        ("subject", False, None, "label"),
        ("subject", True, 42, "label"),
        (["subject", "session"], False, None, None),
        (["subject", "session"], True, 42, None),
        (["subject", "session"], False, None, "label"),
        (["subject", "session"], True, 42, "label"),
    ],
    ids=[
        "subject-unshuffled",
        "subject-shuffled",
        "subject-strat-unshuffled",
        "subject-strat-shuffled",
        "composite-unshuffled",
        "composite-shuffled",
        "composite-strat-unshuffled",
        "composite-strat-shuffled",
    ],
)
def test_create_grouped_folds_load_order_invariant(
    group_by, shuffle, random_state, stratify_by
):
    dataset = _make_subject_dataset(n_subjects=8, recordings_per_subject=2)
    perm = [7, 2, 11, 0, 5, 14, 1, 9, 13, 4, 15, 6, 3, 10, 8, 12]
    permuted = BaseConcatDataset([dataset.datasets[i] for i in perm])

    folds_orig = create_grouped_folds(
        dataset,
        group_by=group_by,
        n_splits=4,
        shuffle=shuffle,
        random_state=random_state,
        stratify_by=stratify_by,
    )
    folds_perm = create_grouped_folds(
        permuted,
        group_by=group_by,
        n_splits=4,
        shuffle=shuffle,
        random_state=random_state,
        stratify_by=stratify_by,
    )

    assert _fold_test_groups(folds_orig, group_by) == _fold_test_groups(
        folds_perm, group_by
    )


@pytest.mark.parametrize(
    ("rows", "group_by"),
    [
        (
            [{"subject": s, "rec": r} for s in (10, 2, 1, 20, 3, 4) for r in (0, 1)],
            "subject",
        ),
        (
            [
                {"subject": s, "rec": r}
                for s in (10, "sub-02", 1, "sub-01", 20, "sub-03")
                for r in (0, 1)
            ],
            "subject",
        ),
        (
            [
                {"subject": s, "session": ses, "rec": r}
                for s, ses in (
                    (10, "a"),
                    ("2", "a"),
                    (1, "b"),
                    ("1", "a"),
                    (2, "b"),
                    ("10", "b"),
                )
                for r in (0, 1)
            ],
            ["subject", "session"],
        ),
    ],
    ids=["int_ids", "mixed_single_col", "mixed_composite_cols"],
)
def test_create_grouped_folds_load_order_invariant_numeric_and_mixed(rows, group_by):
    dataset = _make_raw_concat(rows)
    perm = [9, 2, 11, 0, 5, 8, 1, 6, 10, 4, 7, 3]
    permuted = BaseConcatDataset([dataset.datasets[i] for i in perm])

    for shuffle, random_state in ((False, None), (True, 42)):
        folds_orig = create_grouped_folds(
            dataset,
            group_by=group_by,
            n_splits=3,
            shuffle=shuffle,
            random_state=random_state,
        )
        folds_perm = create_grouped_folds(
            permuted,
            group_by=group_by,
            n_splits=3,
            shuffle=shuffle,
            random_state=random_state,
        )
        assert _fold_test_groups(folds_orig, group_by) == _fold_test_groups(
            folds_perm, group_by
        )


def test_create_grouped_folds_disjoint_and_complete_coverage():
    dataset = _make_subject_dataset(n_subjects=6, recordings_per_subject=2)
    folds = create_grouped_folds(dataset, group_by="subject", n_splits=3)

    assert len(folds) == 3
    all_test_rec_ids = []
    test_partitions = []
    for fold in folds:
        assert set(fold.keys()) == {"train", "test"}
        train_ds = fold["train"]
        test_ds = fold["test"]
        assert isinstance(train_ds, BaseConcatDataset)
        assert isinstance(test_ds, BaseConcatDataset)
        assert len(train_ds.datasets) + len(test_ds.datasets) == len(dataset.datasets)

        train_subjects = set(train_ds.description["subject"])
        test_subjects = set(test_ds.description["subject"])
        assert train_subjects.isdisjoint(test_subjects)
        assert train_subjects | test_subjects == set(dataset.description["subject"])
        validate_group_disjointness(fold, group_by="subject")

        all_test_rec_ids.extend(test_ds.description["rec_id"].tolist())
        test_partitions.append(test_ds)

    # Every recording appears in test exactly once across all folds.
    assert sorted(all_test_rec_ids) == dataset.description["rec_id"].tolist()
    validate_group_disjointness(test_partitions, group_by="subject")

    # NumPy integer n_splits is accepted as a valid integer.
    np_folds = create_grouped_folds(dataset, group_by="subject", n_splits=np.int64(2))
    assert len(np_folds) == 2
    for fold in np_folds:
        validate_group_disjointness(fold, group_by="subject")


def test_create_grouped_folds_shuffle_and_reproducibility():
    dataset = _make_subject_dataset(n_subjects=8, recordings_per_subject=2)

    folds_a = create_grouped_folds(
        dataset, group_by="subject", n_splits=4, shuffle=True, random_state=42
    )
    folds_b = create_grouped_folds(
        dataset, group_by="subject", n_splits=4, shuffle=True, random_state=42
    )
    folds_other_seed = create_grouped_folds(
        dataset, group_by="subject", n_splits=4, shuffle=True, random_state=7
    )
    folds_unshuffled = create_grouped_folds(
        dataset, group_by="subject", n_splits=4, shuffle=False
    )

    test_groups_a = [set(f["test"].description["subject"]) for f in folds_a]
    test_groups_b = [set(f["test"].description["subject"]) for f in folds_b]
    test_groups_other = [
        set(f["test"].description["subject"]) for f in folds_other_seed
    ]
    test_groups_unshuffled = [
        set(f["test"].description["subject"]) for f in folds_unshuffled
    ]

    assert test_groups_a == test_groups_b
    assert test_groups_a != test_groups_other
    assert test_groups_a != test_groups_unshuffled


def test_create_grouped_folds_sklearn_pre_1_6_fallback(monkeypatch):
    dataset = _make_subject_dataset(n_subjects=8, recordings_per_subject=2)
    native_shuffled = create_grouped_folds(
        dataset, group_by="subject", n_splits=4, shuffle=True, random_state=42
    )
    native_test_groups = [
        set(f["test"].description["subject"]) for f in native_shuffled
    ]

    monkeypatch.setattr(splits_mod, "GroupKFold", _LegacyGroupKFold)

    # shuffle=False must not pass shuffle/random_state to GroupKFold.
    legacy_unshuffled = create_grouped_folds(
        dataset, group_by="subject", n_splits=4, shuffle=False
    )
    assert len(legacy_unshuffled) == 4
    for fold in legacy_unshuffled:
        validate_group_disjointness(fold, group_by="subject")

    # shuffle=True falls back cleanly and matches sklearn >= 1.6 fold assignments.
    legacy_a = create_grouped_folds(
        dataset, group_by="subject", n_splits=4, shuffle=True, random_state=42
    )
    legacy_b = create_grouped_folds(
        dataset, group_by="subject", n_splits=4, shuffle=True, random_state=42
    )
    legacy_other = create_grouped_folds(
        dataset, group_by="subject", n_splits=4, shuffle=True, random_state=7
    )

    test_groups_a = [set(f["test"].description["subject"]) for f in legacy_a]
    test_groups_b = [set(f["test"].description["subject"]) for f in legacy_b]
    test_groups_other = [set(f["test"].description["subject"]) for f in legacy_other]
    test_groups_unshuffled = [
        set(f["test"].description["subject"]) for f in legacy_unshuffled
    ]

    assert test_groups_a == test_groups_b == native_test_groups
    assert test_groups_a != test_groups_other
    assert test_groups_a != test_groups_unshuffled
    assert (
        sorted(
            rec_id
            for fold in legacy_a
            for rec_id in fold["test"].description["rec_id"].tolist()
        )
        == dataset.description["rec_id"].tolist()
    )


def test_create_grouped_folds_composite_groups():
    rows = [
        {"subject": f"sub-{sub}", "session": f"ses-{ses}", "run": run}
        for sub in range(3)
        for ses in range(2)
        for run in range(2)
    ]
    dataset = _make_raw_concat(rows)

    # 3 subjects x 2 sessions = 6 composite groups, so n_splits=6 is valid for
    # composite groups but invalid for subject alone.
    with pytest.raises(ValueError, match="n_splits.*unique groups"):
        create_grouped_folds(dataset, group_by="subject", n_splits=6)

    folds = create_grouped_folds(dataset, group_by=["subject", "session"], n_splits=6)
    assert len(folds) == 6
    saw_same_subject_across_train_and_test = False
    for fold in folds:
        validate_group_disjointness(fold, group_by=["subject", "session"])
        assert len(fold["test"].datasets) == 2
        assert len(fold["train"].datasets) == 10
        train_pairs = set(
            zip(
                fold["train"].description["subject"],
                fold["train"].description["session"],
            )
        )
        test_pairs = set(
            zip(
                fold["test"].description["subject"],
                fold["test"].description["session"],
            )
        )
        assert train_pairs.isdisjoint(test_pairs)
        if set(fold["train"].description["subject"]) & set(
            fold["test"].description["subject"]
        ):
            saw_same_subject_across_train_and_test = True

    assert saw_same_subject_across_train_and_test


@pytest.mark.parametrize(
    "label_map",
    [{0: 0, 1: 1}, {0: "healthy", 1: "patient"}],
    ids=["int_labels", "str_labels"],
)
def test_create_grouped_folds_stratified(label_map):
    rows = [
        {
            "subject": f"sub-{sub:02d}",
            "rec": rec,
            "diagnosis": label_map[sub % 2],
        }
        for sub in range(8)
        for rec in range(2)
    ]
    dataset = _make_raw_concat(rows)

    folds = create_grouped_folds(
        dataset,
        group_by="subject",
        n_splits=4,
        shuffle=True,
        random_state=0,
        stratify_by="diagnosis",
    )
    assert len(folds) == 4
    expected_classes = set(label_map.values())
    for fold in folds:
        validate_group_disjointness(fold, group_by="subject")
        test_counts = fold["test"].description["diagnosis"].value_counts().to_dict()
        assert set(test_counts.keys()) == expected_classes
        assert set(test_counts.values()) == {2}


def test_create_grouped_folds_stratified_shuffle_and_reproducibility():
    dataset = _make_subject_dataset(n_subjects=8, recordings_per_subject=2)

    folds_a = create_grouped_folds(
        dataset,
        group_by="subject",
        n_splits=4,
        shuffle=True,
        random_state=42,
        stratify_by="label",
    )
    folds_b = create_grouped_folds(
        dataset,
        group_by="subject",
        n_splits=4,
        shuffle=True,
        random_state=42,
        stratify_by="label",
    )
    folds_other_seed = create_grouped_folds(
        dataset,
        group_by="subject",
        n_splits=4,
        shuffle=True,
        random_state=7,
        stratify_by="label",
    )
    folds_unshuffled = create_grouped_folds(
        dataset,
        group_by="subject",
        n_splits=4,
        shuffle=False,
        stratify_by="label",
    )

    test_groups_a = [set(f["test"].description["subject"]) for f in folds_a]
    test_groups_b = [set(f["test"].description["subject"]) for f in folds_b]
    test_groups_other = [
        set(f["test"].description["subject"]) for f in folds_other_seed
    ]
    test_groups_unshuffled = [
        set(f["test"].description["subject"]) for f in folds_unshuffled
    ]

    assert test_groups_a == test_groups_b
    assert test_groups_a != test_groups_other
    assert test_groups_a != test_groups_unshuffled


def test_create_grouped_folds_preserves_target_transform():
    dataset = _make_subject_dataset(
        n_subjects=4,
        recordings_per_subject=2,
        target_name="label",
        target_transform=_shift_target,
    )
    folds = create_grouped_folds(dataset, group_by="subject", n_splits=2)

    for fold in folds:
        for split_name in ("train", "test"):
            part = fold[split_name]
            assert part.target_transform is _shift_target
            raw_label = part.description["label"].iloc[0]
            _, transformed_y = part[0]
            assert transformed_y == raw_label + 100


def test_create_grouped_folds_windowed_datasets():
    raw_ds = _make_subject_dataset(n_subjects=6, recordings_per_subject=2)
    eeg_windows_ds = create_fixed_length_windows(
        raw_ds,
        window_size_samples=50,
        window_stride_samples=50,
        on_last_window="drop",
        preload=True,
    )
    eeg_windows_ds.target_transform = _shift_target
    epochs_windows_ds = eeg_windows_ds.to_epochs_dataset()

    for windowed_ds in (eeg_windows_ds, epochs_windows_ds):
        folds = create_grouped_folds(windowed_ds, group_by="subject", n_splits=3)
        assert len(folds) == 3
        total_test_windows = 0
        for fold in folds:
            validate_group_disjointness(fold, group_by="subject")
            assert fold["train"].target_transform is _shift_target
            assert fold["test"].target_transform is _shift_target
            raw_target = fold["test"].datasets[0].metadata["target"].iloc[0]
            assert fold["test"][0][1] == raw_target + 100

            train_meta = fold["train"].get_metadata()
            test_meta = fold["test"].get_metadata()
            assert set(train_meta["subject"]).isdisjoint(set(test_meta["subject"]))
            assert len(fold["train"]) + len(fold["test"]) == len(windowed_ds)
            total_test_windows += len(fold["test"])
        assert total_test_windows == len(windowed_ds)


def test_validate_group_disjointness_accepts_disjoint_and_detects_leakage():
    ds_a = _make_raw_concat(
        [
            {"subject": "sub-01", "session": "ses-01"},
            {"subject": "sub-01", "session": "ses-02"},
        ]
    )
    ds_b = _make_raw_concat(
        [
            {"subject": "sub-02", "session": "ses-01"},
            {"subject": "sub-02", "session": "ses-02"},
        ]
    )
    ds_c = _make_raw_concat([{"subject": "sub-03", "session": "ses-01"}])

    # Disjoint mapping and sequence (2 and 3 partitions), including repeated
    # recordings of the same subject within one partition.
    validate_group_disjointness({"train": ds_a, "test": ds_b}, group_by="subject")
    validate_group_disjointness(
        {"train": ds_a, "val": ds_b, "test": ds_c}, group_by="subject"
    )
    validate_group_disjointness([ds_a, ds_b, ds_c], group_by="subject")

    # Single-column leakage via mapping.
    leaked_b = _make_raw_concat(
        [
            {"subject": "sub-02", "session": "ses-01"},
            {"subject": "sub-01", "session": "ses-03"},
        ]
    )
    with pytest.raises(ValueError, match=r"sub-01.*train.*test"):
        validate_group_disjointness(
            {"train": ds_a, "test": leaked_b}, group_by="subject"
        )

    # Single-column leakage via sequence (naming partition indices).
    with pytest.raises(ValueError, match=r"sub-01.*'0'.*'2'"):
        validate_group_disjointness([ds_a, ds_b, leaked_b], group_by="subject")

    # Composite-column: same subject in different sessions is disjoint,
    # whereas same (subject, session) pair raises leakage error.
    validate_group_disjointness(
        {"train": ds_a, "test": leaked_b}, group_by=["subject", "session"]
    )
    leaked_pair = _make_raw_concat([{"subject": "sub-01", "session": "ses-02"}])
    with pytest.raises(ValueError, match=r"\('sub-01', 'ses-02'\).*train.*val"):
        validate_group_disjointness(
            {"train": ds_a, "val": leaked_pair}, group_by=["subject", "session"]
        )


def test_create_grouped_folds_invalid_inputs():
    dataset = _make_subject_dataset(n_subjects=4, recordings_per_subject=2)

    with pytest.raises(TypeError, match="BaseConcatDataset"):
        create_grouped_folds(dataset.datasets, group_by="subject", n_splits=2)

    for bad_splits in (1, 0, -2):
        with pytest.raises(ValueError, match="n_splits must be at least 2"):
            create_grouped_folds(dataset, group_by="subject", n_splits=bad_splits)

    for bad_splits_type in (True, 2.5, "2"):
        with pytest.raises(TypeError, match="n_splits must be an integer"):
            create_grouped_folds(dataset, group_by="subject", n_splits=bad_splits_type)

    with pytest.raises(ValueError, match="n_splits.*unique groups"):
        create_grouped_folds(dataset, group_by="subject", n_splits=5)

    with pytest.raises(ValueError, match="random_state"):
        create_grouped_folds(
            dataset, group_by="subject", n_splits=2, shuffle=False, random_state=42
        )

    with pytest.raises(TypeError, match="shuffle must be a bool"):
        create_grouped_folds(dataset, group_by="subject", n_splits=2, shuffle=1)

    with pytest.raises(KeyError, match="missing_col"):
        create_grouped_folds(dataset, group_by="missing_col", n_splits=2)

    with pytest.raises(KeyError, match="missing_label"):
        create_grouped_folds(
            dataset, group_by="subject", n_splits=2, stratify_by="missing_label"
        )

    for bad_group_by in ("", [], [""], ["subject", "subject"]):
        with pytest.raises(ValueError, match="group_by"):
            create_grouped_folds(dataset, group_by=bad_group_by, n_splits=2)

    for bad_group_by_type in (123, [123], b"subject"):
        with pytest.raises(TypeError, match="group_by"):
            create_grouped_folds(dataset, group_by=bad_group_by_type, n_splits=2)

    with pytest.raises(ValueError, match="stratify_by"):
        create_grouped_folds(dataset, group_by="subject", n_splits=2, stratify_by="")

    with pytest.raises(TypeError, match="stratify_by"):
        create_grouped_folds(dataset, group_by="subject", n_splits=2, stratify_by=123)

    # Missing/NaN in single group_by column.
    ds_nan_group = _make_raw_concat(
        [
            {"subject": "sub-01", "label": 0},
            {"subject": np.nan, "label": 1},
            {"subject": "sub-02", "label": 0},
            {"subject": "sub-03", "label": 1},
        ]
    )
    with pytest.raises(ValueError, match=r"Missing values.*subject.*\[1\]"):
        create_grouped_folds(ds_nan_group, group_by="subject", n_splits=2)

    # Partial Missing/NaN in composite group_by (only one column is NaN).
    ds_partial_nan = _make_raw_concat(
        [
            {"subject": "sub-01", "session": "ses-01"},
            {"subject": "sub-02", "session": np.nan},
            {"subject": "sub-03", "session": "ses-01"},
            {"subject": "sub-04", "session": "ses-02"},
        ]
    )
    with pytest.raises(ValueError, match=r"Missing values.*session.*\[1\]"):
        create_grouped_folds(
            ds_partial_nan, group_by=["subject", "session"], n_splits=2
        )

    # Missing/NaN in stratify_by column.
    ds_nan_strat = _make_raw_concat(
        [
            {"subject": "sub-01", "label": 0},
            {"subject": "sub-02", "label": None},
            {"subject": "sub-03", "label": 0},
            {"subject": "sub-04", "label": 1},
        ]
    )
    with pytest.raises(ValueError, match=r"Missing values.*label.*\[1\]"):
        create_grouped_folds(
            ds_nan_strat, group_by="subject", n_splits=2, stratify_by="label"
        )

    # Empty dataset (mutated after construction).
    empty_ds = _make_subject_dataset(n_subjects=2, recordings_per_subject=1)
    empty_ds.datasets = []
    with pytest.raises(ValueError, match="at least one subdataset"):
        create_grouped_folds(empty_ds, group_by="subject", n_splits=2)


def test_validate_group_disjointness_invalid_inputs():
    ds_a = _make_raw_concat([{"subject": "sub-01", "session": "ses-01"}])
    ds_b = _make_raw_concat([{"subject": "sub-02", "session": "ses-01"}])

    for too_few in ({}, {"train": ds_a}, [], [ds_a]):
        with pytest.raises(ValueError, match="at least 2 partitions"):
            validate_group_disjointness(too_few, group_by="subject")

    for bad_container in ("train", b"ab", bytearray(b"ab"), ds_a, 123):
        with pytest.raises(TypeError, match="mapping or sequence"):
            validate_group_disjointness(bad_container, group_by="subject")

    with pytest.raises(TypeError, match="BaseConcatDataset"):
        validate_group_disjointness({"train": ds_a, "test": [ds_b]}, group_by="subject")

    with pytest.raises(ValueError, match="group_by"):
        validate_group_disjointness({"train": ds_a, "test": ds_b}, group_by=[])

    with pytest.raises(KeyError, match="run"):
        validate_group_disjointness({"train": ds_a, "test": ds_b}, group_by="run")

    ds_nan = _make_raw_concat([{"subject": None, "session": "ses-01"}])
    with pytest.raises(ValueError, match=r"Missing values.*subject.*\[0\]"):
        validate_group_disjointness({"train": ds_a, "test": ds_nan}, group_by="subject")

    # Partial Missing/NaN in composite group_by (subject present, session NaN).
    ds_partial_nan = _make_raw_concat([{"subject": "sub-02", "session": np.nan}])
    with pytest.raises(ValueError, match=r"Missing values.*session.*\[0\]"):
        validate_group_disjointness(
            {"train": ds_a, "test": ds_partial_nan}, group_by=["subject", "session"]
        )


def test_public_exports_in_datasets_namespace():
    assert "create_grouped_folds" in bd_datasets.__all__
    assert "validate_group_disjointness" in bd_datasets.__all__
    assert bd_datasets.create_grouped_folds is create_grouped_folds
    assert bd_datasets.validate_group_disjointness is validate_group_disjointness
