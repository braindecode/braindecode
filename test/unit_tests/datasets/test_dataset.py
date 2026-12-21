# Authors: Maciej Sliwowski <maciek.sliwowski@gmail.com>
#          Lukas Gemein <l.gemein@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#
# License: BSD (3-clause)

import json
import os

import mne
import numpy as np
import pandas as pd
import pytest
import torch

from braindecode.datasets import (
    BaseConcatDataset,
    EEGWindowsDataset,
    RawDataset,
    RecordDataset,
    WindowsDataset,
    create_from_X_y,
)
from braindecode.datasets.moabb import fetch_data_with_moabb
from braindecode.preprocessing.windowers import (
    create_fixed_length_windows,
    create_windows_from_events,
)

bnci_kwargs = {
    "n_sessions": 2,
    "n_runs": 3,
    "n_subjects": 9,
    "paradigm": "imagery",
    "duration": 386.9,
    "sfreq": 250,
    "event_list": ("left", "right"),
    "channels": (
        "Fz",
        "FC3",
        "FC1",
        "FCz",
        "FC2",
        "FC4",
        "C5",
        "C3",
        "C1",
        "Cz",
        "C2",
        "C4",
        "C6",
        "CP3",
        "CP1",
        "CPz",
        "CP2",
        "CP4",
        "P1",
        "Pz",
        "P2",
        "POz",
    ),
}


# TODO: split file up into files with proper matching names
@pytest.fixture(scope="module")
# TODO: add test for transformers and case when subject_info is used
def set_up():
    rng = np.random.RandomState(42)
    info = mne.create_info(ch_names=["0", "1"], sfreq=50, ch_types="eeg")
    raw = mne.io.RawArray(data=rng.randn(2, 1000), info=info)
    desc = pd.Series({"pathological": True, "gender": "M", "age": 48})
    base_dataset = RawDataset(raw, desc, target_name="age")

    events = np.array([[100, 0, 1], [200, 0, 2], [300, 0, 1], [400, 0, 4], [500, 0, 3]])
    window_idxs = [(0, 0, 100), (0, 100, 200), (1, 0, 100), (2, 0, 100), (2, 50, 150)]
    i_window_in_trial, i_start_in_trial, i_stop_in_trial = list(zip(*window_idxs))
    metadata = pd.DataFrame(
        {
            "sample": events[:, 0],
            "x": events[:, 1],
            "target": events[:, 2],
            "i_window_in_trial": i_window_in_trial,
            "i_start_in_trial": i_start_in_trial,
            "i_stop_in_trial": i_stop_in_trial,
        }
    )

    mne_epochs = mne.Epochs(raw=raw, events=events, metadata=metadata)
    windows_dataset = WindowsDataset(mne_epochs, desc)

    return raw, base_dataset, mne_epochs, windows_dataset, events, window_idxs


@pytest.fixture(scope="module")
def concat_ds_targets():
    raws, description = fetch_data_with_moabb(
        dataset_name="FakeDataset", subject_ids=1, dataset_kwargs=bnci_kwargs
    )

    events, _ = mne.events_from_annotations(raws[0])
    targets = events[:, -1] - 1
    ds = [RawDataset(raws[i], description.iloc[i]) for i in range(3)]
    concat_ds = BaseConcatDataset(ds)
    return concat_ds, targets


@pytest.fixture(scope="module")
def concat_windows_dataset(concat_ds_targets):
    concat_ds, targets = concat_ds_targets
    windows_ds = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
    )

    return windows_ds


def test_get_item(set_up):
    _, _, mne_epochs, windows_dataset, events, window_idxs = set_up
    for i, epoch in enumerate(mne_epochs.get_data()):
        x, y, inds = windows_dataset[i]
        np.testing.assert_allclose(epoch, x)
        assert events[i, 2] == y, f"Y not equal for epoch {i}"
        np.testing.assert_array_equal(
            window_idxs[i], inds, f"window inds not equal for epoch {i}"
        )


def test_len_windows_dataset(set_up):
    _, _, mne_epochs, windows_dataset, _, _ = set_up
    assert len(mne_epochs.events) == len(windows_dataset)


def test_len_base_dataset(set_up):
    raw, base_dataset, _, _, _, _ = set_up
    assert len(raw) == len(base_dataset)


def test_len_concat_dataset(concat_ds_targets):
    concat_ds = concat_ds_targets[0]
    assert len(concat_ds) == sum([len(c) for c in concat_ds.datasets])


def test_target_in_subject_info(set_up):
    raw, _, _, _, _, _ = set_up
    desc = pd.Series({"pathological": True, "gender": "M", "age": 48})
    with pytest.warns(UserWarning, match="'does_not_exist' not in description"):
        RawDataset(raw, desc, target_name="does_not_exist")


def test_description_concat_dataset(concat_ds_targets):
    concat_ds = concat_ds_targets[0]
    assert isinstance(concat_ds.description, pd.DataFrame)
    assert concat_ds.description.shape[0] == len(concat_ds.datasets)


@pytest.mark.parametrize(
    ("descriptions", "expected"),
    [
        ([{"subject": 1}, None], pd.DataFrame({"subject": [1, np.nan]})),
        ([None, None], pd.DataFrame(index=range(2))),
    ],
)
def test_concat_description_with_missing_values(set_up, descriptions, expected):
    raw = set_up[0]
    concat_ds = BaseConcatDataset([RawDataset(raw, desc) for desc in descriptions])

    pd.testing.assert_frame_equal(concat_ds.description, expected)
    assert ("Description" in repr(concat_ds)) == bool(expected.columns.size)


def test_split_concat_dataset(concat_ds_targets):
    concat_ds = concat_ds_targets[0]
    splits = concat_ds.split("run")

    for k, v in splits.items():
        assert k == v.description["run"].values
        assert isinstance(v, BaseConcatDataset)

    assert len(concat_ds) == sum([len(v) for v in splits.values()])


def test_concat_concat_dataset(concat_ds_targets):
    concat_ds, targets = concat_ds_targets
    concat_ds1 = BaseConcatDataset(concat_ds.datasets[:2])
    concat_ds2 = BaseConcatDataset(concat_ds.datasets[2:])
    list_of_concat_ds = [concat_ds1, concat_ds2]
    descriptions = pd.concat([ds.description for ds in list_of_concat_ds])
    descriptions.reset_index(inplace=True, drop=True)
    lens = [0] + [len(ds) for ds in list_of_concat_ds]
    cumsums = [ds.cumulative_sizes for ds in list_of_concat_ds]
    cumsums = [
        ls for i, cumsum in enumerate(cumsums) for ls in np.array(cumsum) + lens[i]
    ]
    concat_concat_ds = BaseConcatDataset(list_of_concat_ds)
    assert len(concat_concat_ds) == sum(lens)
    assert len(concat_concat_ds) == concat_concat_ds.cumulative_sizes[-1]
    assert len(concat_concat_ds.datasets) == len(descriptions)
    assert len(concat_concat_ds.description) == len(descriptions)
    np.testing.assert_array_equal(cumsums, concat_concat_ds.cumulative_sizes)
    pd.testing.assert_frame_equal(descriptions, concat_concat_ds.description)


def test_split_dataset_failure(concat_ds_targets):
    concat_ds = concat_ds_targets[0]
    with pytest.raises(KeyError):
        concat_ds.split("test")

    with pytest.raises(IndexError):
        concat_ds.split([])

    with pytest.raises(ValueError, match="datasets should not be an empty iterable"):
        concat_ds.split([[]])

    with pytest.raises(TypeError):
        concat_ds.split([[[]]])

    with pytest.raises(IndexError):
        concat_ds.split([len(concat_ds.description)])

    with pytest.raises(ValueError):
        concat_ds.split([4], [5])

    with pytest.warns(DeprecationWarning, match="Keyword arguments"):
        concat_ds.split(split_ids=[0])

    with pytest.warns(DeprecationWarning, match="Keyword arguments"):
        concat_ds.split(property="subject")


def test_split_dataset(concat_ds_targets):
    concat_ds = concat_ds_targets[0]
    splits = concat_ds.split("run")
    assert len(splits) == len(concat_ds.description["run"].unique())

    splits = concat_ds.split([1])
    assert len(splits) == 1
    assert len(splits["0"].datasets) == 1

    splits = concat_ds.split([[2]])
    assert len(splits) == 1
    assert len(splits["0"].datasets) == 1

    original_ids = [1, 2]
    splits = concat_ds.split([[0], original_ids])
    assert len(splits) == 2
    assert list(splits["0"].description.index) == [0]
    assert len(splits["0"].datasets) == 1
    # when creating new BaseConcatDataset, index is reset
    split_ids = [0, 1]
    assert list(splits["1"].description.index) == split_ids
    assert len(splits["1"].datasets) == 2

    for i, ds in enumerate(splits["1"].datasets):
        np.testing.assert_array_equal(
            ds.raw.get_data(), concat_ds.datasets[original_ids[i]].raw.get_data()
        )

    # splits given as arrays or ranges, and a flat array as one split
    splits = concat_ds.split([np.array([0]), np.array([1, 2])])
    assert [len(splits[k].datasets) for k in ("0", "1")] == [1, 2]
    splits = concat_ds.split([range(1), range(1, 3)])
    assert [len(splits[k].datasets) for k in ("0", "1")] == [1, 2]
    assert len(concat_ds.split(np.array([1, 2]))["0"].datasets) == 2
    # a (train, test) pair of arrays and a boolean mask are not lists of positions
    for by in ([(np.array([1, 2]), np.array([0]))], [np.array([True, False, True])]):
        with pytest.raises(TypeError):
            concat_ds.split(by)

    # Test split_ids as dict
    split_ids = dict(train=[1], test=[2])
    splits = concat_ds.split(split_ids)
    assert len(splits) == len(split_ids)
    assert splits.keys() == split_ids.keys()
    assert (splits["train"].description["run"] == "1").all()
    assert (splits["test"].description["run"] == "2").all()


@pytest.mark.parametrize("missing", [None, np.nan])
def test_split_by_column_with_missing_value_raises(missing):
    # pandas groupby drops the rows whose key is missing: the recording
    # without a value would silently end up in no split at all
    info = mne.create_info(["C3", "C4"], sfreq=100.0, ch_types="eeg")
    concat_ds = BaseConcatDataset(
        [
            RawDataset(
                mne.io.RawArray(np.zeros((2, 100)), info, verbose=False),
                {"subject": subject, "session": session},
            )
            for subject, session in [(1, "a"), (2, "a"), (3, missing), (4, "b")]
        ]
    )
    with pytest.raises(ValueError, match=r"'session'.*\[2\]"):
        concat_ds.split("session")
    # a complete column still splits every recording
    splits = concat_ds.split("subject")
    assert sum(len(split.datasets) for split in splits.values()) == 4


class _FeaturesDataset(RecordDataset):
    """Rows of features with window metadata and neither raw nor windows."""

    def __init__(self, features, metadata, description=None):
        super().__init__(description)
        self.features = features
        self.metadata = metadata

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.metadata["target"].iloc[index]


class _FeaturesConcatDataset(BaseConcatDataset):
    @staticmethod
    def _save_signals(sub_dir, ds, i_ds, offset):
        np.save(os.path.join(sub_dir, f"{i_ds + offset}-feat.npy"), ds.features)


def _features_concat(cls=_FeaturesConcatDataset, **kwargs):
    return cls(
        [
            _FeaturesDataset(
                np.full((2, 3), subject, dtype=float),
                pd.DataFrame({"target": [0, 1], "window": [5, 6]}),
                {"subject": subject},
            )
            for subject in (1, 2, 3)
        ],
        **kwargs,
    )


def test_metadata_of_datasets_with_metadata_but_no_windows():
    md = _features_concat().get_metadata()
    assert md["target"].tolist() == [0, 1] * 3
    assert md["window"].tolist() == [5, 6] * 3
    assert md["subject"].tolist() == [1, 1, 2, 2, 3, 3]
    assert md["i_dataset"].tolist() == [0, 0, 1, 1, 2, 2]


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {"target": [0, 1], "window": [5, 6]},
        # not a pandas DataFrame, though it has columns and one row per item
        type("FrameLike", (), {"columns": ["target"], "__len__": lambda self: 2})(),
        pd.DataFrame({"target": [0]}),
    ],
    ids=["none", "dict", "frame_like", "one_row_per_recording"],
)
def test_metadata_needs_a_dataframe_with_one_row_per_item(metadata):
    concat_ds = _features_concat()
    concat_ds.datasets[1].metadata = metadata
    with pytest.raises(TypeError, match="Metadata dataframe can only be"):
        concat_ds.get_metadata()


def test_save_datasets_without_raw_or_windows(tmp_path):
    # the base class writes raw and windows only, and refuses before writing
    with pytest.raises(ValueError, match="either raw or windows"):
        _features_concat(BaseConcatDataset).save(str(tmp_path / "base"))
    assert not (tmp_path / "base").exists()
    # a writer assigned to the instance counts as an override
    base = _features_concat(BaseConcatDataset)
    base._save_signals = _FeaturesConcatDataset._save_signals
    base.save(str(tmp_path / "instance"))
    assert (tmp_path / "instance" / "0" / "0-feat.npy").exists()

    concat_ds = _features_concat()
    concat_ds.save(str(tmp_path), offset=4)
    for i_ds, ds in enumerate(concat_ds.datasets, start=4):
        sub_dir = tmp_path / str(i_ds)
        assert sorted(os.listdir(sub_dir)) == [
            f"{i_ds}-feat.npy",
            "description.json",
            "metadata_df.pkl",
        ]
        np.testing.assert_array_equal(np.load(sub_dir / f"{i_ds}-feat.npy"), ds.features)
        pd.testing.assert_frame_equal(
            pd.read_pickle(sub_dir / "metadata_df.pkl"), ds.metadata
        )
        with open(sub_dir / "description.json") as f:
            assert json.load(f) == {"subject": ds.description["subject"]}


def test_metadata(concat_windows_dataset):
    md = concat_windows_dataset.get_metadata()
    assert isinstance(md, pd.DataFrame)
    assert all([c in md.columns for c in concat_windows_dataset.description.columns])
    assert md.shape[0] == len(concat_windows_dataset)


def test_no_metadata(concat_ds_targets):
    with pytest.raises(TypeError, match="Metadata dataframe can only be"):
        concat_ds_targets[0].get_metadata()


def test_metadata_gives_the_dataset_of_each_window(concat_windows_dataset):
    n_windows = [len(ds) for ds in concat_windows_dataset.datasets]
    md = concat_windows_dataset.get_metadata()
    np.testing.assert_array_equal(
        md["i_dataset"], np.repeat(np.arange(len(n_windows)), n_windows)
    )
    # positions refer to the concat the metadata is taken from
    subset = concat_windows_dataset.split([[2, 0]])["0"]
    np.testing.assert_array_equal(
        subset.get_metadata()["i_dataset"],
        np.repeat([0, 1], [n_windows[2], n_windows[0]]),
    )


def test_metadata_rejects_a_description_named_i_dataset():
    raw = mne.io.RawArray(np.zeros((1, 200)), mne.create_info(1, 100.0, "eeg"))
    windows = create_fixed_length_windows(
        BaseConcatDataset([RawDataset(raw, {"i_dataset": 7})]),
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
    )
    with pytest.raises(ValueError, match="i_dataset"):
        windows.get_metadata()


def test_metadata_of_datasets_without_description():
    raw = mne.io.RawArray(np.zeros((1, 200)), mne.create_info(1, 100.0, "eeg"))
    windows = create_fixed_length_windows(
        BaseConcatDataset([RawDataset(raw), RawDataset(raw, {"subject": 1})]),
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
    )
    assert windows.datasets[0].description is None
    md = windows.get_metadata()
    assert md["i_dataset"].tolist() == [0, 0, 1, 1]
    assert md["subject"].isna().tolist() == [True, True, False, False]


def test_metadata_without_description_allows_later_target_assignment():
    raw = mne.io.RawArray(np.zeros((1, 200)), mne.create_info(1, 100.0, "eeg"))
    windows = create_fixed_length_windows(
        BaseConcatDataset([RawDataset(raw)]),
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
    )
    assert windows.datasets[0].description is None
    assert windows.get_metadata()["target"].tolist() == [-1, -1]
    assert [windows[i][1] for i in range(len(windows))] == [-1, -1]

    windows.set_description({"label": [7]})
    windows.set_target("label")

    metadata = windows.get_metadata()
    assert metadata["label"].tolist() == [7, 7]
    assert metadata["target"].tolist() == [7, 7]
    assert [windows[i][1] for i in range(len(windows))] == [7, 7]


def test_on_the_fly_transforms_base_dataset(concat_ds_targets):
    concat_ds, targets = concat_ds_targets
    original_X = concat_ds[0][0]
    factor = 10
    transform = lambda x: x * factor  # noqa: E731
    concat_ds.transform = transform
    transformed_X = concat_ds[0][0]

    assert (factor * original_X == transformed_X).all()

    with pytest.raises(ValueError):
        concat_ds.transform = 0


def test_on_the_fly_transforms_windows_dataset(concat_windows_dataset):
    original_X = concat_windows_dataset[0][0]
    factor = 10
    transform = lambda x: x * factor  # noqa: E731
    concat_windows_dataset.transform = transform
    transformed_X = concat_windows_dataset[0][0]

    assert (factor * original_X == transformed_X).all()

    with pytest.raises(ValueError):
        concat_windows_dataset.transform = 0


def test_set_description_base_dataset(concat_ds_targets):
    concat_ds = concat_ds_targets[0]
    assert len(concat_ds.description.columns) == 3
    # add multiple new entries at the same time to concat of base
    concat_ds.set_description(
        {
            "hi": ["who", "are", "you"],
            "how": ["does", "this", "work"],
        }
    )
    assert len(concat_ds.description.columns) == 5
    assert concat_ds.description.loc[1, "hi"] == "are"
    assert concat_ds.description.loc[0, "how"] == "does"

    # do the same again but give a DataFrame this time
    concat_ds.set_description(
        pd.DataFrame.from_dict(
            {
                2: ["", "need", "sleep"],
            }
        )
    )
    assert len(concat_ds.description.columns) == 6
    assert concat_ds.description.loc[0, 2] == ""

    # try to set existing description without overwriting
    with pytest.raises(
        AssertionError,
        match="'how' already in description. Please rename or set overwrite to True.",
    ):
        concat_ds.set_description(
            {
                "first": [-1, -1, -1],
                "how": ["this", "will", "fail"],
            },
            overwrite=False,
        )

    # add single entry to single base
    base_ds = concat_ds.datasets[0]
    base_ds.set_description({"test": 4})
    assert "test" in base_ds.description
    assert base_ds.description["test"] == 4

    # overwrite single entry in single base using a Series
    base_ds.set_description(pd.Series({"test": 0}), overwrite=True)
    assert base_ds.description["test"] == 0


def test_set_description_windows_dataset(concat_windows_dataset):
    assert len(concat_windows_dataset.description.columns) == 3
    # add multiple entries to multiple windows
    concat_windows_dataset.set_description(
        {
            "wow": ["this", "is", "cool"],
            3: [1, 2, 3],
        }
    )
    assert len(concat_windows_dataset.description.columns) == 5
    assert concat_windows_dataset.description.loc[2, "wow"] == "cool"
    assert concat_windows_dataset.description.loc[1, 3] == 2

    # do the same, however this time give a DataFrame
    concat_windows_dataset.set_description(
        pd.DataFrame.from_dict(
            {
                "hello": [0, 0, 0],
            }
        )
    )
    assert len(concat_windows_dataset.description.columns) == 6
    assert concat_windows_dataset.description["hello"].to_list() == [0, 0, 0]

    # add single entry in single window
    window_ds = concat_windows_dataset.datasets[-1]
    window_ds.set_description({"4": 123})
    assert "4" in window_ds.description
    assert window_ds.description["4"] == 123

    # overwrite multiple in single window
    window_ds.set_description(
        {
            "4": "overwritten",
            "wow": "not cool",
        },
        overwrite=True,
    )
    assert window_ds.description["4"] == "overwritten"
    assert window_ds.description["wow"] == "not cool"

    # try to set existing description without overwriting using Series
    with pytest.raises(
        AssertionError,
        match="'wow' already in description. Please rename or set overwrite to True.",
    ):
        window_ds.set_description(pd.Series({"wow": "error"}), overwrite=False)


def test_concat_dataset_get_sequence_out_of_range(concat_windows_dataset):
    indices = [len(concat_windows_dataset)]
    with pytest.raises(IndexError):
        X, y = concat_windows_dataset[indices]


def test_concat_dataset_target_transform(concat_windows_dataset):
    indices = range(100)
    y = concat_windows_dataset[indices][1]

    concat_windows_dataset.target_transform = sum
    y2 = concat_windows_dataset[indices][1]

    assert y2 == sum(y)


def test_concat_dataset_invalid_target_transform(concat_windows_dataset):
    with pytest.raises(TypeError):
        concat_windows_dataset.target_transform = 0


def test_set_target_from_description(concat_windows_dataset):
    """``set_target('subject')`` broadcasts the per-record description value
    across every window and syncs ``ds.y``."""
    # Earlier tests leak target_transform=sum onto the shared fixture;
    # reset it so __getitem__ yields raw ints.
    concat_windows_dataset.target_transform = None
    orig = [list(ds.y) for ds in concat_windows_dataset.datasets]
    orig_metadata = [ds.metadata.copy() for ds in concat_windows_dataset.datasets]
    try:
        ret = concat_windows_dataset.set_target("subject")
        assert ret is concat_windows_dataset
        for ds in concat_windows_dataset.datasets:
            expected = int(ds.description["subject"])
            assert all(int(v) == expected for v in ds.y)
            assert (ds.metadata["target"].astype(int) == expected).all()
        _, y0, _ = concat_windows_dataset[0]
        assert int(y0) == int(concat_windows_dataset.datasets[0].description["subject"])
    finally:
        for ds, y, md in zip(concat_windows_dataset.datasets, orig, orig_metadata):
            ds.y = list(y)
            ds.metadata = md


def test_set_target_missing_column(concat_windows_dataset):
    with pytest.raises(ValueError, match="not found"):
        concat_windows_dataset.set_target("does_not_exist")


def test_set_target_on_raw_concat(concat_ds_targets):
    """For a concat of RawDatasets, ``set_target`` points each subdataset's
    ``target_name`` at the chosen description field; ``__getitem__`` then
    reads ``description[target_name]`` as ``y`` with no rebuild."""
    concat_ds = concat_ds_targets[0]
    orig_target_names = [ds.target_name for ds in concat_ds.datasets]
    try:
        ret = concat_ds.set_target("subject")
        assert ret is concat_ds
        for ds in concat_ds.datasets:
            assert ds.target_name == "subject"
            _, y = ds[0]
            assert y == ds.description["subject"]
    finally:
        for ds, name in zip(concat_ds.datasets, orig_target_names):
            ds.target_name = name


def test_set_target_missing_on_raw_concat(concat_ds_targets):
    concat_ds = concat_ds_targets[0]
    with pytest.raises(ValueError, match="not found"):
        concat_ds.set_target("does_not_exist_on_raw")


def test_set_target_rejects_lazy_metadata(concat_ds_targets):
    """``lazy_metadata=True`` produces a ``_LazyDataFrame`` which lacks
    .copy()/__setitem__. ``set_target`` must surface this precondition
    with a clear TypeError instead of an AttributeError from inside
    pandas land."""
    concat_ds = concat_ds_targets[0]
    lazy_windows = create_fixed_length_windows(
        concat_ds,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
        lazy_metadata=True,
    )
    with pytest.raises(TypeError, match="lazy_metadata=False"):
        lazy_windows.set_target("subject")


def test_repr_of_windows_with_lazy_metadata(concat_ds_targets):
    """``repr`` and ``_repr_html_`` of windows built with ``lazy_metadata=True``:
    the lazy metadata only supports row access, so the concat summary must not
    index it by column (it raised NotImplementedError)."""
    lazy_windows = create_fixed_length_windows(
        concat_ds_targets[0],
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
        lazy_metadata=True,
    )
    assert "BaseConcatDataset" in repr(lazy_windows)
    assert lazy_windows._repr_html_()
    assert repr(lazy_windows.datasets[0])


@pytest.mark.parametrize("via_preprocess", [False, True])
def test_save_and_load_windows_with_lazy_metadata(tmp_path, via_preprocess):
    """``save`` called ``to_pickle`` on the lazy metadata, which has no such method."""
    from braindecode.datautil import load_concat_dataset
    from braindecode.preprocessing import preprocess

    raw = mne.io.RawArray(
        np.random.RandomState(0).randn(2, 1000),
        mne.create_info(["C3", "C4"], 100.0, "eeg"),
    )
    windows = create_fixed_length_windows(
        BaseConcatDataset([RawDataset(raw, {"subject": 0})]),
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
        lazy_metadata=True,
    )
    if via_preprocess:
        with pytest.warns(UserWarning, match="Applying preprocessors"):
            preprocess(windows, [], save_dir=tmp_path)
    else:
        windows.save(str(tmp_path))
    reloaded = load_concat_dataset(str(tmp_path), preload=False)
    assert len(reloaded) == len(windows)
    for i in range(len(windows)):
        X, y, crop_inds = windows[i]
        X2, y2, crop_inds2 = reloaded[i]
        np.testing.assert_array_equal(X, X2)
        assert y == y2
        assert list(crop_inds) == list(crop_inds2)


def test_set_target_syncs_windows_metadata(set_up):
    """``ds.metadata`` and ``ds.windows.metadata`` start as the same object.
    ``set_target`` must keep them in sync so ``get_metadata()`` and repr
    paths see the new target column instead of stale values."""
    _, _, _, windows_dataset, _, _ = set_up
    concat = BaseConcatDataset([windows_dataset])
    orig_target = list(windows_dataset.metadata["target"])
    orig_y = list(windows_dataset.y)
    try:
        concat.set_target("i_window_in_trial")
        # Both views must agree.
        assert list(windows_dataset.metadata["target"]) == list(
            windows_dataset.windows.metadata["target"]
        )
        # And get_metadata() (which reads ds._windows.metadata first) sees it.
        agg = concat.get_metadata()
        assert list(agg["target"]) == list(windows_dataset.metadata["target"])
    finally:
        windows_dataset.metadata["target"] = orig_target
        if windows_dataset.windows.metadata is not windows_dataset.metadata:
            windows_dataset.windows.metadata["target"] = orig_target
        windows_dataset.y = orig_y


def test_set_target_rejects_targets_from_channels(set_up):
    """When ``targets_from='channels'``, __getitem__ derives y from misc
    channels and ignores ``metadata['target']`` / ``ds.y``. set_target
    must refuse to silently no-op."""
    _, _, mne_epochs, _, _, _ = set_up
    desc = pd.Series({"pathological": True, "gender": "M", "age": 48})
    epochs = mne_epochs.copy().set_channel_types({mne_epochs.ch_names[-1]: "misc"})
    ch_ds = WindowsDataset(epochs, desc, targets_from="channels")
    concat = BaseConcatDataset([ch_ds])
    with pytest.raises(ValueError, match="targets_from"):
        concat.set_target("pathological")


def test_set_target_composes_with_target_transform(concat_windows_dataset):
    """``target_transform`` must run *after* ``set_target`` writes the new
    ``y`` so users can layer scalar reshaping on top of column selection."""
    concat_windows_dataset.target_transform = None
    orig = [list(ds.y) for ds in concat_windows_dataset.datasets]
    orig_metadata = [ds.metadata.copy() for ds in concat_windows_dataset.datasets]
    try:
        concat_windows_dataset.set_target("subject")
        concat_windows_dataset.target_transform = lambda subj: int(subj) * 100 + 7
        _, y, _ = concat_windows_dataset[0]
        expected = (
            int(concat_windows_dataset.datasets[0].description["subject"]) * 100 + 7
        )
        assert y == expected
    finally:
        concat_windows_dataset.target_transform = None
        for ds, y, md in zip(concat_windows_dataset.datasets, orig, orig_metadata):
            ds.y = list(y)
            ds.metadata = md


def test_multi_target_dataset(set_up):
    _, base_dataset, _, _, _, _ = set_up
    base_dataset.target_name = ["pathological", "gender", "age"]
    x, y = base_dataset[0]
    assert len(y) == 3
    assert base_dataset.description.to_list() == y
    concat_ds = BaseConcatDataset([base_dataset])
    windows_ds = create_fixed_length_windows(
        concat_ds,
        window_size_samples=100,
        window_stride_samples=100,
        start_offset_samples=0,
        stop_offset_samples=None,
        on_last_window="overlap",
        mapping={True: 1, False: 0, "M": 0, "F": 1},  # map non-digit targets
    )
    x, y, ind = windows_ds[0]
    assert len(y) == 3
    assert y == [1, 0, 48]  # order matters: pathological, gender, age


@pytest.mark.parametrize("lazy_metadata", [False, True])
def test_multi_target_windows_without_mapping(set_up, lazy_metadata):
    raw, _, _, _, _, _ = set_up
    base_dataset = RawDataset(
        raw, {"age": 48, "score": 3}, target_name=["age", "score"]
    )
    windows_ds = create_fixed_length_windows(
        BaseConcatDataset([base_dataset]),
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
        lazy_metadata=lazy_metadata,
    )
    assert windows_ds[0][1] == [48, 3]
    from torch.utils.data import DataLoader

    _, y, _ = next(iter(DataLoader(windows_ds, batch_size=2)))
    assert [t.tolist() for t in y] == [[48, 48], [3, 3]]

    windows_ds.target_transform = np.asarray
    _, matrix_y, _ = next(iter(DataLoader(windows_ds, batch_size=2)))
    assert matrix_y.shape == (2, 2)
    assert matrix_y.tolist() == [[48, 3], [48, 3]]


def test_target_name_list(set_up):
    raw, _, _, _, _, _ = set_up
    target_names = ["pathological", "gender", "age"]
    base_dataset = RawDataset(
        raw=raw,
        description={"pathological": True, "gender": "M", "age": 48},
        target_name=target_names,
    )
    assert base_dataset.target_name == target_names


def test_description_incorrect_type(set_up):
    raw, _, _, _, _, _ = set_up
    with pytest.raises(ValueError):
        RawDataset(
            raw=raw,
            description=("test", 4),
        )


def test_target_name_incorrect_type(set_up):
    raw, _, _, _, _, _ = set_up
    with pytest.raises(
        ValueError, match="target_name has to be None, str, tuple or list"
    ):
        RawDataset(raw, target_name={"target": 1})


def test_target_name_not_in_description(set_up):
    raw, _, _, _, _, _ = set_up
    with pytest.warns(UserWarning):
        base_dataset = RawDataset(raw, target_name=("pathological", "gender", "age"))
    with pytest.raises(TypeError):
        x, y = base_dataset[0]
    base_dataset.set_description({"pathological": True, "gender": "M", "age": 48})
    x, y = base_dataset[0]


def test_windows_dataset_from_target_channels_raise_valuerror(set_up):
    _, _, epochs, _, _, _ = set_up
    with pytest.raises(ValueError):
        WindowsDataset(epochs, None, targets_from="non-existing")


# ==================== Tests for lazy initialization ====================


def test_lazy_cumulative_sizes_not_computed_on_init(concat_ds_targets):
    """Test that cumulative sizes are not computed during init with lazy=True."""
    concat_ds, _ = concat_ds_targets
    lazy_ds = BaseConcatDataset(concat_ds.datasets, lazy=True)
    assert lazy_ds._cumulative_sizes is None
    assert lazy_ds._lazy is True


def test_lazy_len_triggers_computation(concat_ds_targets):
    """Test that len() correctly triggers cumulative size computation."""
    concat_ds, _ = concat_ds_targets
    lazy_ds = BaseConcatDataset(concat_ds.datasets, lazy=True)
    assert lazy_ds._cumulative_sizes is None
    length = len(lazy_ds)
    assert lazy_ds._cumulative_sizes is not None
    assert length == len(concat_ds)


@pytest.mark.parametrize("idx", [0, 1, 2, 3, 4])
def test_lazy_getitem_positive_index(concat_ds_targets, idx):
    """Test __getitem__ with positive indices in lazy mode."""
    concat_ds, _ = concat_ds_targets
    if idx >= len(concat_ds):
        pytest.skip(f"Index {idx} out of range for dataset of length {len(concat_ds)}")
    lazy_ds = BaseConcatDataset(concat_ds.datasets, lazy=True)
    lazy_item = lazy_ds[idx]
    eager_item = concat_ds[idx]
    np.testing.assert_array_equal(lazy_item[0], eager_item[0])
    assert lazy_item[1] == eager_item[1]


@pytest.mark.parametrize("idx", [-1, -2, -3])
def test_lazy_getitem_negative_index(concat_ds_targets, idx):
    """Test __getitem__ with negative indices in lazy mode."""
    concat_ds, _ = concat_ds_targets
    lazy_ds = BaseConcatDataset(concat_ds.datasets, lazy=True)
    lazy_item = lazy_ds[idx]
    eager_item = concat_ds[idx]
    np.testing.assert_array_equal(lazy_item[0], eager_item[0])
    assert lazy_item[1] == eager_item[1]


def test_lazy_getitem_negative_index_out_of_range(concat_ds_targets):
    """Test __getitem__ with negative index that exceeds dataset length."""
    concat_ds, _ = concat_ds_targets
    lazy_ds = BaseConcatDataset(concat_ds.datasets, lazy=True)
    with pytest.raises(ValueError, match="absolute value of index should not exceed"):
        lazy_ds[-len(lazy_ds) - 1]


@pytest.mark.parametrize("make", [torch.tensor, np.array], ids=["tensor", "ndarray"])
def test_getitem_zero_dim_index(make):
    """A 0-d tensor or array indexes like an int (``Subset(ds, randperm(n))``)."""
    X = np.random.RandomState(0).randn(4, 2, 50).astype("float32")
    ds = create_from_X_y(X, [0, 1, 0, 1], drop_last_window=False, sfreq=10.0)
    np.testing.assert_array_equal(ds[make(1)][0], ds[1][0])
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, torch.randperm(len(ds))), batch_size=2
    )
    assert next(iter(loader))[0].shape[0] == 2


@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
def test_identical_results_across_modes(concat_ds_targets, lazy):
    """Test that lazy and eager initialization produce identical results."""
    concat_ds, _ = concat_ds_targets
    ds = BaseConcatDataset(concat_ds.datasets, lazy=lazy)
    reference_ds = BaseConcatDataset(concat_ds.datasets, lazy=False)

    assert len(ds) == len(reference_ds)
    np.testing.assert_array_equal(ds.cumulative_sizes, reference_ds.cumulative_sizes)

    for i in range(min(5, len(reference_ds))):
        item = ds[i]
        ref_item = reference_ds[i]
        np.testing.assert_array_equal(item[0], ref_item[0])
        assert item[1] == ref_item[1]


def test_lazy_flattened_baseconcatdataset(concat_ds_targets):
    """Test that flattening BaseConcatDatasets works correctly with lazy=True."""
    concat_ds, _ = concat_ds_targets
    ds_list = concat_ds.datasets

    concat_ds1 = BaseConcatDataset(ds_list[:2], lazy=True)
    concat_ds2 = BaseConcatDataset(ds_list[2:], lazy=True)
    flattened_ds = BaseConcatDataset([concat_ds1, concat_ds2], lazy=True)

    assert len(flattened_ds.datasets) == len(ds_list)
    assert len(flattened_ds) == len(concat_ds)

    for i in range(min(5, len(concat_ds))):
        flat_item = flattened_ds[i]
        orig_item = concat_ds[i]
        np.testing.assert_array_equal(flat_item[0], orig_item[0])
        assert flat_item[1] == orig_item[1]


def test_lazy_cumulative_sizes_property(concat_ds_targets):
    """Test that cumulative_sizes property works correctly."""
    concat_ds, _ = concat_ds_targets
    lazy_ds = BaseConcatDataset(concat_ds.datasets, lazy=True)

    cumsizes = lazy_ds.cumulative_sizes
    assert cumsizes is not None
    assert len(cumsizes) == len(concat_ds.datasets)
    np.testing.assert_array_equal(cumsizes, concat_ds.cumulative_sizes)


@pytest.mark.parametrize("make_indices", [list, iter])
def test_lazy_get_sequence(concat_ds_targets, make_indices):
    """Test _get_sequence works correctly with lazy initialization."""
    concat_ds, _ = concat_ds_targets
    lazy_ds = BaseConcatDataset(concat_ds.datasets, lazy=True)
    eager_ds = BaseConcatDataset(concat_ds.datasets, lazy=False)

    indices = list(range(min(5, len(eager_ds))))
    lazy_X, lazy_y = lazy_ds[make_indices(indices)]
    eager_X, eager_y = eager_ds[indices]

    np.testing.assert_array_equal(lazy_X, eager_X)
    np.testing.assert_array_equal(lazy_y, eager_y)


@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
def test_empty_dataset_raises_valueerror(lazy):
    """Test that empty dataset raises ValueError in both modes."""
    with pytest.raises(ValueError, match="datasets should not be an empty iterable"):
        BaseConcatDataset([], lazy=lazy)


@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
def test_iterable_dataset_raises_typeerror(lazy):
    """Test that providing an IterableDataset raises TypeError in both modes."""
    from torch.utils.data import IterableDataset

    class DummyIterableDataset(IterableDataset):
        def __iter__(self):
            yield 1

    with pytest.raises(
        TypeError, match="ConcatDataset does not support IterableDataset"
    ):
        BaseConcatDataset([DummyIterableDataset()], lazy=lazy)


# ==================== Tests for __repr__ and _repr_html_ ====================


def test_raw_dataset_repr(set_up):
    """Test __repr__ of RawDataset."""
    _, base_dataset, _, _, _, _ = set_up
    r = repr(base_dataset)
    assert "RawDataset" in r
    assert "ch" in r
    assert "Hz" in r
    assert "samples" in r
    assert "description" in r


def test_windows_dataset_repr(set_up):
    """Test __repr__ of WindowsDataset."""
    _, _, _, windows_dataset, _, _ = set_up
    r = repr(windows_dataset)
    assert "WindowsDataset" in r
    assert "windows" in r
    assert "ch" in r
    assert "Hz" in r
    assert "description" in r


def test_base_concat_dataset_repr(concat_ds_targets):
    """Test __repr__ of BaseConcatDataset of RawDatasets."""
    concat_ds = concat_ds_targets[0]
    r = repr(concat_ds)
    assert "BaseConcatDataset" in r
    assert "RawDataset" in r
    assert "recordings" in r
    assert "Sfreq" in r
    assert "Channels" in r
    assert "Duration" in r
    assert "* from first recording" in r
    assert "Description" in r


def test_base_concat_windows_dataset_repr(concat_windows_dataset):
    """Test __repr__ of BaseConcatDataset of windowed datasets."""
    r = repr(concat_windows_dataset)
    assert "BaseConcatDataset" in r
    assert "Sfreq" in r
    assert "Channels" in r
    assert "Window" in r
    assert "* from first recording" in r


def test_base_concat_dataset_repr_html(concat_ds_targets):
    """Test _repr_html_ of BaseConcatDataset."""
    concat_ds = concat_ds_targets[0]
    html = concat_ds._repr_html_()
    assert "<table" in html
    assert "BaseConcatDataset" in html
    assert "Recordings" in html
    assert "Total samples" in html
    assert "Sfreq" in html
    assert "Channels" in html
    assert "* from first recording" in html


def test_raw_dataset_repr_html(set_up):
    """Test _repr_html_ of RawDataset."""
    _, base_dataset, _, _, _, _ = set_up
    html = base_dataset._repr_html_()
    assert "<table" in html
    assert "RawDataset" in html
    assert "Channels" in html
    assert "Sfreq" in html
    assert "Samples" in html


def test_windows_dataset_repr_html(set_up):
    """Test _repr_html_ of WindowsDataset."""
    _, _, _, windows_dataset, _, _ = set_up
    html = windows_dataset._repr_html_()
    assert "<table" in html
    assert "WindowsDataset" in html
    assert "Channels" in html
    assert "Targets" in html


def test_windows_dataset_repr_metadata(set_up):
    """Test __repr__ of WindowsDataset includes target info."""
    _, _, _, windows_dataset, _, _ = set_up
    r = repr(windows_dataset)
    assert "targets:" in r


def test_eeg_windows_dataset_repr_html(concat_windows_dataset):
    """Test _repr_html_ of EEGWindowsDataset."""
    ds = concat_windows_dataset.datasets[0]
    html = ds._repr_html_()
    assert "<table" in html
    assert "EEGWindowsDataset" in html
    assert "Channels" in html
    assert "Targets" in html


def test_eeg_windows_dataset_repr_metadata(concat_windows_dataset):
    """Test __repr__ of EEGWindowsDataset includes target info."""
    ds = concat_windows_dataset.datasets[0]
    r = repr(ds)
    assert "targets:" in r


def test_base_concat_windows_dataset_repr_metadata(concat_windows_dataset):
    """Test __repr__ of BaseConcatDataset of windowed datasets includes target info."""
    r = repr(concat_windows_dataset)
    assert "Targets" in r


def test_base_concat_windows_dataset_repr_html_metadata(concat_windows_dataset):
    """Test _repr_html_ of BaseConcatDataset of windowed datasets includes target info."""
    html = concat_windows_dataset._repr_html_()
    assert "Targets" in html


def test_eeg_windows_dataset_repr(concat_windows_dataset):
    """Test __repr__ of EEGWindowsDataset."""
    ds = concat_windows_dataset.datasets[0]
    r = repr(ds)
    assert "EEGWindowsDataset" in r
    assert "windows" in r
    assert "ch" in r
    assert "Hz" in r
    assert "samples/win" in r


# ==================== Tests for fast disk loading ====================


def _make_fast_load_epochs(raw, events, metadata, tmp_path):
    """Create in-memory Epochs, save to FIF, reload with preload=False.

    Reloading from a FIF file ensures ``_bad_dropped=True`` and
    ``_do_baseline=False``, satisfying all conditions checked by
    ``_can_use_fast_get_epoch_from_raw``.
    """
    epochs = mne.Epochs(
        raw=raw, events=events, metadata=metadata, baseline=None, preload=False
    )
    epochs.drop_bad()
    fname = str(tmp_path / "fast-epo.fif")
    epochs.save(fname, overwrite=True)
    return mne.read_epochs(fname, preload=False)


@pytest.fixture
def basic_raw_and_metadata():
    """Small in-memory raw and metadata for fast-loading tests."""
    rng = np.random.RandomState(42)
    info = mne.create_info(ch_names=["eeg0", "eeg1"], sfreq=50, ch_types="eeg")
    raw = mne.io.RawArray(data=rng.randn(2, 1000), info=info)
    events = np.array([[100, 0, 1], [200, 0, 2], [300, 0, 1], [400, 0, 3]])
    metadata = pd.DataFrame(
        {
            "sample": events[:, 0],
            "x": events[:, 1],
            "target": events[:, 2],
            "i_window_in_trial": [0, 0, 0, 0],
            "i_start_in_trial": [0, 0, 0, 0],
            "i_stop_in_trial": [50, 50, 50, 50],
        }
    )
    return raw, events, metadata


@pytest.fixture
def fast_load_epochs(basic_raw_and_metadata, tmp_path):
    """FIF-reloaded Epochs satisfying all _can_use_fast_get_epoch_from_raw conditions."""
    raw, events, metadata = basic_raw_and_metadata
    epochs = _make_fast_load_epochs(raw, events, metadata, tmp_path)
    return raw, events, metadata, epochs


@pytest.fixture
def fast_load_windows_dataset(fast_load_epochs):
    """WindowsDataset backed by fast-disk-eligible epochs."""
    _, _, _, epochs = fast_load_epochs
    desc = pd.Series({"subject": 1})
    return WindowsDataset(epochs, desc)


def test_can_use_fast_get_epoch_from_raw_true(fast_load_epochs):
    """All conditions satisfied → _can_use_fast_get_epoch_from_raw returns True."""
    _, _, _, epochs = fast_load_epochs
    assert WindowsDataset._can_use_fast_get_epoch_from_raw(epochs)


@pytest.mark.parametrize(
    "attribute,bad_value",
    [
        ("_bad_dropped", False),
        ("_do_baseline", True),
        ("detrend", 1),
        ("_decim", 2),
        ("_offset", 0.0),
        ("_projector", np.eye(2)),
        ("preload", True),
    ],
    ids=[
        "bad_dropped",
        "do_baseline",
        "detrend",
        "decim",
        "offset",
        "projector",
        "preload",
    ],
)
def test_can_use_fast_get_epoch_from_raw_false(fast_load_epochs, attribute, bad_value):
    """Each condition violated in isolation → _can_use_fast_get_epoch_from_raw returns False."""
    _, _, _, epochs = fast_load_epochs
    epochs = epochs.copy()  # avoid modifying fixture state for other tests
    setattr(epochs, attribute, bad_value)
    assert not WindowsDataset._can_use_fast_get_epoch_from_raw(epochs)


def test_windows_dataset_fast_disk_enabled(fast_load_windows_dataset):
    """WindowsDataset._fast_disk is True when all conditions are met."""
    assert fast_load_windows_dataset._fast_disk is True


@pytest.mark.parametrize(
    "attribute,bad_value,expects_warning",
    [
        ("preload", True, False),  # preloaded → _fast_disk=False but no warning
        ("_do_baseline", True, True),  # fast-loading blocked, not preloaded → warn
        ("detrend", 1, True),
        ("_decim", 2, True),
    ],
    ids=["preload", "do_baseline", "detrend", "decim"],
)
def test_windows_dataset_fast_disk_disabled(
    fast_load_epochs, attribute, bad_value, expects_warning
):
    """WindowsDataset._fast_disk is False; UserWarning when epoch is neither fast-loadable
    nor preloaded."""
    import contextlib

    _, _, _, epochs = fast_load_epochs
    setattr(epochs, attribute, bad_value)
    desc = pd.Series({"subject": 1})
    ctx = (
        pytest.warns(UserWarning, match="fast epoch access")
        if expects_warning
        else contextlib.nullcontext()
    )
    with ctx:
        ds = WindowsDataset(epochs, desc)
    assert ds._fast_disk is False


def test_windows_dataset_fast_vs_preload_consistency(basic_raw_and_metadata, tmp_path):
    """Fast disk loading and preloaded epochs return identical data for every index."""
    raw, events, metadata = basic_raw_and_metadata
    desc = pd.Series({"subject": 1})

    # Fast path: FIF-reloaded with preload=False (_bad_dropped=True, _do_baseline=False)
    epochs_fast = _make_fast_load_epochs(raw, events, metadata, tmp_path)
    ds_fast = WindowsDataset(epochs_fast, desc)
    assert ds_fast._fast_disk is True

    # Reference: reload the same FIF file with preload=True (uses get_data slow path)
    fname = str(tmp_path / "fast-epo.fif")
    epochs_preloaded = mne.read_epochs(fname, preload=True)
    ds_preloaded = WindowsDataset(epochs_preloaded, desc)
    assert ds_preloaded._fast_disk is False

    assert len(ds_fast) == len(ds_preloaded)
    for i in range(len(ds_fast)):
        X_fast, y_fast, crop_fast = ds_fast[i]
        X_preloaded, y_preloaded, crop_preloaded = ds_preloaded[i]
        np.testing.assert_array_equal(X_fast, X_preloaded)
        assert y_fast == y_preloaded
        assert crop_fast == crop_preloaded


@pytest.mark.parametrize("use_mne_epochs", [False, True])
def test_window_targets_take_precedence_over_description(use_mne_epochs):
    from braindecode.datautil import infer_signal_properties

    raw = mne.io.RawArray(np.zeros((1, 512)), mne.create_info(["C3"], 128.0, "eeg"))
    raw.set_annotations(mne.Annotations([0.0, 2.0], [2.0, 2.0], ["left", "right"]))
    recordings = BaseConcatDataset([RawDataset(raw, {"target": "recording"})])
    windows = create_windows_from_events(
        recordings, mapping={"left": 0, "right": 1}, use_mne_epochs=use_mne_epochs
    )
    # The window labels win over the description column of the same name.
    assert windows.get_metadata()["target"].tolist() == [0, 1]
    assert windows.datasets[0].description["target"] == "recording"
    assert infer_signal_properties(windows)["n_outputs"] == 2


def test_set_target_changes_no_recording_on_error():
    raw = mne.io.RawArray(np.zeros((1, 100)), mne.create_info(["C3"], 100.0, "eeg"))
    description = {"label": 0, "task": 1}
    windows = create_fixed_length_windows(
        BaseConcatDataset([RawDataset(raw, description, target_name="label")]),
        window_size_samples=100,
        use_mne_epochs=True,
    ).datasets[0]
    recording = RawDataset(raw, description, target_name="label")
    # The last recording has no "task", so nothing may change before the error.
    concat = BaseConcatDataset([recording, windows, RawDataset(raw, {"label": 2})])
    with pytest.raises(ValueError, match="task"):
        concat.set_target("task")
    assert [ds[0][1] for ds in concat.datasets] == [0, 0, None]
    assert windows.windows.metadata["target"].tolist() == [0]


def test_get_metadata_leaves_dataset_metadata_untouched(concat_ds_targets):
    concat_ds, _ = concat_ds_targets
    windows_ds = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
    )
    # a description key sharing its name with a metadata column
    windows_ds.set_description({"target": [99] * len(windows_ds.datasets)})
    metadata_before = [ds.metadata.copy() for ds in windows_ds.datasets]
    targets_before = [y for _, y, _ in windows_ds]

    metadata = windows_ds.get_metadata()

    assert "subject" in metadata.columns
    for ds, before in zip(windows_ds.datasets, metadata_before):
        pd.testing.assert_frame_equal(ds.metadata, before)
    assert [y for _, y, _ in windows_ds] == targets_before


def test_lazy_fif_window_read_matches_mne(tmp_path):
    """One-read windows of a lazy FIF raw equal mne's buffer-by-buffer read."""
    from braindecode.datasets.base import _read_fif_window

    info = mne.create_info(["a", "b", "c"], sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(np.random.RandomState(0).randn(3, 1234) * 1e-5, info)
    raw.save(tmp_path / "x-raw.fif", buffer_size_sec=0.37)  # 37-sample buffers
    lazy = mne.io.read_raw_fif(tmp_path / "x-raw.fif", preload=False)
    lazy.crop(tmin=0.05).pick(["c", "a"])  # first_samp offset, lazy channel picks
    n = lazy.n_times
    for start, stop in [(0, 1), (0, n), (30, 40), (36, 37), (500, 1000), (1100, n)]:
        X = _read_fif_window(lazy, start, stop)
        assert X.flags.c_contiguous
        np.testing.assert_array_equal(
            X, lazy._getitem((slice(None), slice(start, stop)), return_times=False)
        )
    windows = create_fixed_length_windows(
        BaseConcatDataset([RawDataset(lazy, pd.Series({"subject": 1}))]),
        window_size_samples=150,
        window_stride_samples=140,
        on_last_window="overlap",
    )
    loaded = lazy.copy().load_data()
    assert _read_fif_window(loaded, 0, 10) is None
    for ds in windows.datasets:
        for i in range(len(ds)):
            _, i_start, i_stop = ds.crop_inds[i]
            np.testing.assert_array_equal(
                ds[i][0], loaded.get_data(start=i_start, stop=i_stop).astype("float32")
            )


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="no posix_fadvise")
def test_getitems_advises_the_batch_before_reading_it(tmp_path, monkeypatch):
    """A batch fetch asks the OS for every lazy FIF window first, then reads
    them in order; the items equal ``__getitem__``'s."""
    from torch.utils.data import DataLoader

    from braindecode.datasets.base import EEGWindowsDataset

    info = mne.create_info(["a", "b"], sfreq=100.0, ch_types="eeg")
    raws = []
    for k in range(2):
        data = np.random.RandomState(k).randn(2, 1000) * 1e-5
        mne.io.RawArray(data, info).save(tmp_path / f"{k}-raw.fif", buffer_size_sec=0.3)
        raws.append(mne.io.read_raw_fif(tmp_path / f"{k}-raw.fif", preload=False))
    raws.append(raws[0].copy().load_data())  # preloaded: nothing to advise
    windows = create_fixed_length_windows(
        BaseConcatDataset(
            [RawDataset(r, pd.Series({"subject": k})) for k, r in enumerate(raws)]
        ),
        window_size_samples=150,
        window_stride_samples=150,
        on_last_window="drop",
    )
    events = []
    fadvise, getitem = os.posix_fadvise, EEGWindowsDataset.__getitem__

    def advise(fd, offset, length, advice):
        assert advice == os.POSIX_FADV_WILLNEED and length >= 2 * 150 * 4
        events.append("advise")
        return fadvise(fd, offset, length, advice)

    def read(self, index):
        events.append("read")
        return getitem(self, index)

    monkeypatch.setattr(os, "posix_fadvise", advise)
    monkeypatch.setattr(EEGWindowsDataset, "__getitem__", read)
    n_lazy = len(windows.datasets[0]) + len(windows.datasets[1])
    lazy, preloaded = [0, n_lazy - 1, 3, n_lazy - 2], [n_lazy, len(windows) - 1]
    batch = lazy + preloaded
    seq = (1, 2)  # a SequenceSampler item: read, not advised
    items = windows.__getitems__(batch + [seq])
    assert events == ["advise"] * len(lazy) + ["read"] * (len(batch) + len(seq))
    for item, i in zip(items, batch):
        X, y, inds = windows[i]
        np.testing.assert_array_equal(item[0], X)
        assert item[1:] == (y, inds)
    for a, b in zip(items[-1], windows[seq]):
        np.testing.assert_array_equal(a, b)
    (X, y, inds), = DataLoader(windows, batch_sampler=[batch])
    np.testing.assert_array_equal(X.numpy(), np.stack([windows[i][0] for i in batch]))


@pytest.mark.parametrize("as_frame", [False, True])
@pytest.mark.parametrize("offset", [-3, -1, 1])
def test_set_description_rejects_wrong_length(set_up, as_frame, offset):
    dataset = BaseConcatDataset(
        [RawDataset(set_up[0], {"subject": i}) for i in range(3)]
    )
    before = dataset.description.copy(deep=True)
    description = {"new_column": list(range(len(dataset.datasets) + offset))}
    if as_frame:
        description = pd.DataFrame(description)
    with pytest.raises(ValueError, match="Length of values .* does not match"):
        dataset.set_description(description)
    pd.testing.assert_frame_equal(dataset.description, before)


def test_set_description_empty_mapping_is_noop(set_up):
    dataset = BaseConcatDataset(
        [RawDataset(set_up[0], {"subject": i}) for i in range(3)]
    )
    before = dataset.description.copy(deep=True)
    dataset.set_description({})
    pd.testing.assert_frame_equal(dataset.description, before)


@pytest.mark.parametrize("key", ["subject", "target"])
def test_set_description_overwrite_on_windows_keeps_source_description(key):
    info = mne.create_info(["C3", "C4"], sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((2, 1000)), info, verbose=False)
    raw_ds = RawDataset(
        raw, pd.Series({"subject": 1, "target": 0}), target_name="target"
    )
    windows = create_fixed_length_windows(
        BaseConcatDataset([raw_ds]),
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
    )
    windows.set_description({key: [5]}, overwrite=True)
    assert windows.description.loc[0, key] == 5
    assert raw_ds.description.to_dict() == {"subject": 1, "target": 0}
    assert raw_ds[0][1] == 0


@pytest.mark.parametrize("last_target_only", [True, False])
@pytest.mark.parametrize("targets_from", ["metadata", "channels"])
@pytest.mark.parametrize("preload", [True, False])
def test_eeg_windows_equal_mne_getitem(
    tmp_path, preload, targets_from, last_target_only
):
    """Windows equal ``raw._getitem``, for a preloaded raw and a lazy FIF raw."""
    rng = np.random.default_rng(0)
    info = mne.create_info(
        ["C3", "C4", "Cz", "target"], 100.0, ["eeg", "eeg", "eeg", "misc"]
    )
    info["bads"] = ["C4"]  # windows keep bad channels, as raw._getitem does
    path = tmp_path / "raw.fif"
    mne.io.RawArray(rng.standard_normal((4, 1000)), info).save(path)
    raw = mne.io.read_raw_fif(path, preload=preload)
    starts = np.arange(0, 900, 70)
    metadata = pd.DataFrame(
        {
            "i_window_in_trial": np.arange(len(starts)),
            "i_start_in_trial": starts,
            "i_stop_in_trial": starts + 100,
            "target": rng.integers(0, 2, len(starts)),
        }
    )
    ds = EEGWindowsDataset(
        raw, metadata, targets_from=targets_from, last_target_only=last_target_only
    )
    crop_cols = ["i_window_in_trial", "i_start_in_trial", "i_stop_in_trial"]
    for i in range(len(ds)):
        X, y, crop_inds = ds[i]
        assert crop_inds == metadata.loc[i, crop_cols].tolist()
        _, start, stop = crop_inds
        expected = raw._getitem((slice(None), slice(start, stop)), return_times=False)
        expected = expected.astype("float32")
        if targets_from == "channels":
            y_expected = expected[3, -1:] if last_target_only else expected[3:]
            np.testing.assert_array_equal(y, y_expected)
            expected = expected[:3]
        else:
            assert y == metadata.loc[i, "target"]
        np.testing.assert_array_equal(X, expected)


@pytest.mark.parametrize("use_mne_epochs", [False, True])
def test_channel_targets_follow_a_transform_returning_tensors(use_mne_epochs):
    data = np.arange(60.0).reshape(3, 20)
    info = mne.create_info(["C3", "C4", "target"], 100.0, ["eeg", "eeg", "misc"])
    windows = create_fixed_length_windows(
        BaseConcatDataset([RawDataset(mne.io.RawArray(data, info))]),
        window_size_samples=5,
        window_stride_samples=5,
        on_last_window="drop",
        targets_from="channels",
        use_mne_epochs=use_mne_epochs,
    )
    windows.datasets[0].transform = torch.as_tensor
    X, y, _ = windows[1]
    torch.testing.assert_close(X, torch.as_tensor(data[:2, 5:10], dtype=torch.float32))
    torch.testing.assert_close(y, torch.tensor([data[2, 9]], dtype=torch.float32))
