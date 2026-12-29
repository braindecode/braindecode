# Authors: Lukas Gemein <l.gemein@gmail.com>
#          Robin Tibor Schirrmeister <robintibor@gmail.com>
#          Maciej Sliwowski <maciek.sliwowski@gmail.com>
#          Hubert Banville <hubert.jbanville@gmail.com>
#          Matthew Chen <matt.chen42601@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#          Anton Soloviev <anton@praviel.com>
#
# License: BSD-3

import copy
import inspect
import json
import logging
import platform
import warnings
from contextlib import nullcontext

import mne
import numpy as np
import pandas as pd
import pytest

from braindecode.datasets.base import (
    BaseConcatDataset,
    EEGWindowsDataset,
    RawDataset,
    WindowsDataset,
)
from braindecode.datasets.moabb import fetch_data_with_moabb
from braindecode.datautil import load_concat_dataset
from braindecode.preprocessing import (
    create_fixed_length_windows,
    create_windows_from_events,
)
from braindecode.preprocessing.preprocess import Preprocessor, preprocess
from braindecode.preprocessing.windowers import (
    _LazyDataFrame,
    create_windows_from_target_channels,
)
from braindecode.util import create_mne_dummy_raw

_EVENT_METADATA_COLUMNS = [
    "i_window_in_trial",
    "i_trial_in_dataset",
    "i_start_in_trial",
    "i_stop_in_trial",
    "target",
    "trial_uid",
    "phase",
]


def _make_annotated_raw(
    onsets,
    durations,
    descriptions,
    trial_uids,
    phases,
    *,
    first_samp=0,
    source_values=None,
):
    n_times = int((max(onsets) + max(durations) + 2) * 100)
    raw = mne.io.RawArray(
        np.zeros((1, n_times)),
        mne.create_info(["Cz"], sfreq=100, ch_types="eeg"),
        first_samp=first_samp,
        verbose=False,
    )
    extras = []
    for i, (trial_uid, phase) in enumerate(zip(trial_uids, phases)):
        extra = {"trial_uid": trial_uid, "phase": phase}
        if source_values is not None:
            extra["i_trial_in_dataset"] = source_values[i]
        extras.append(extra)
    raw.set_annotations(
        mne.Annotations(
            onset=onsets,
            duration=durations,
            description=descriptions,
            extras=extras,
        )
    )
    return raw


def _event_windows(raws, *, use_mne_epochs, descriptions=None, **kwargs):
    if descriptions is None:
        descriptions = [None] * len(raws)
    concat = BaseConcatDataset(
        [
            RawDataset(raw, description=description)
            for raw, description in zip(raws, descriptions)
        ]
    )
    return create_windows_from_events(
        concat,
        use_mne_epochs=use_mne_epochs,
        drop_bad_windows=False,
        **kwargs,
    )


def _expected_event_metadata(
    *, window_numbers, source_rows, starts, stops, targets, trial_uids, phases
):
    return pd.DataFrame(
        {
            "i_window_in_trial": window_numbers,
            "i_trial_in_dataset": source_rows,
            "i_start_in_trial": starts,
            "i_stop_in_trial": stops,
            "target": targets,
            "trial_uid": trial_uids,
            "phase": phases,
        },
        columns=_EVENT_METADATA_COLUMNS,
    )


def _assert_event_metadata(actual, expected):
    actual = actual.reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    assert list(actual.columns) == _EVENT_METADATA_COLUMNS
    assert pd.api.types.is_integer_dtype(actual["i_trial_in_dataset"])


def _get_raw(tmpdir_factory, description=None):
    _, fnames = create_mne_dummy_raw(
        n_channels=2,
        n_times=20000,
        sfreq=100,
        description=description,
        savedir=tmpdir_factory.mktemp("data"),
        save_format="fif",
        random_state=87,
    )
    raw = mne.io.read_raw_fif(fnames["fif"], preload=False, verbose=None)
    return raw


@pytest.fixture(scope="module")
def concat_ds_targets():
    raws, description = fetch_data_with_moabb(
        dataset_name="BNCI2014_001", subject_ids=4
    )
    events, _ = mne.events_from_annotations(raws[0])
    targets = events[:, -1] - 1
    ds = RawDataset(raws[0], description.iloc[0])
    concat_ds = BaseConcatDataset([ds])
    return concat_ds, targets


@pytest.fixture(scope="module")
def concat_ds_targets_overlap():
    rng = np.random.RandomState(42)
    data = rng.randn(2, 2000).astype(np.float32)
    onsets = [1.0, 3.1, 5.2]
    durations = [2.5] * len(onsets)  # overlapping events
    targets = rng.randint(0, 2, size=len(onsets))
    targets_desc = {0: "T0", 1: "T1"}
    descriptions = [targets_desc[t] for t in targets]
    annotations = mne.Annotations(
        onset=onsets, duration=durations, description=descriptions
    )
    raw = mne.io.RawArray(data, mne.create_info(ch_names=["ch0", "ch1"], sfreq=100))
    raw.set_annotations(annotations)
    ds = RawDataset(raw)
    concat_ds = BaseConcatDataset([ds])
    return concat_ds, targets


@pytest.fixture(scope="session")
def lazy_loadable_dataset(tmpdir_factory):
    """Make a dataset of fif files that can be loaded lazily."""
    raw = _get_raw(tmpdir_factory)
    base_ds = RawDataset(raw, description=pd.Series({"file_id": 1}))
    concat_ds = BaseConcatDataset([base_ds])

    return concat_ds


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"trial_start_offset_samples": "0"}, "trial_start_offset_samples"),
        ({"trial_stop_offset_samples": 0.5}, "trial_stop_offset_samples"),
        ({"window_size_samples": 2.0}, "window_size_samples must be an int"),
        ({"window_stride_samples": "1"}, "window_stride_samples"),
        ({"window_stride_samples": None}, "both be None or both be set"),
        ({"window_size_samples": 0}, "window_size_samples must be > 0"),
        ({"window_stride_samples": 0}, "window_stride_samples must be > 0"),
        ({"window_stride_samples": {"a": -1}}, "window_stride_samples must be > 0"),
        ({"window_size_samples": True}, "window_size_samples must be an int"),
        ({"trial_start_offset_samples": {"a": 0.5}}, "trial_start_offset_samples must be an int or a dict"),
        ({"trial_stop_offset_samples": None}, "trial_stop_offset_samples"),
        ({"window_size_samples": None, "window_stride_samples": {"a": 1}}, "a dict stride"),
    ],
)
def test_windows_from_events_rejects_invalid_arguments(concat_ds_targets, kwargs, match):
    # ValueError rather than assert: python -O drops asserts.
    kwargs = {
        "trial_start_offset_samples": 0,
        "trial_stop_offset_samples": 0,
        "window_size_samples": 100,
        "window_stride_samples": 100,
        **kwargs,
    }
    with pytest.raises(ValueError, match=match):
        create_windows_from_events(concat_ds_targets[0], **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [{"start_offset_samples": {"a": 0}}, {"stop_offset_samples": {"a": 0}},
     {"window_stride_samples": {"a": 10}}],
)
def test_fixed_length_windows_rejects_dict_arguments(concat_ds_targets, kwargs):
    with pytest.raises(ValueError, match="must be an int for fixed-length windows"):
        create_fixed_length_windows(
            concat_ds_targets[0], window_size_samples=100, **kwargs
        )


def test_windows_from_events_preload_false(lazy_loadable_dataset):
    windows = create_windows_from_events(
        concat_ds=lazy_loadable_dataset,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
    )

    assert all([not ds.raw.preload for ds in windows.datasets])


# Skip if OS is Windows
@pytest.mark.skipif(
    platform.system() == "Windows", reason="Not supported on Windows"
)  # TODO: Fix this
def test_windows_from_events_n_jobs(lazy_loadable_dataset):
    longer_dataset = BaseConcatDataset([lazy_loadable_dataset.datasets[0]] * 8)
    windows = [
        create_windows_from_events(
            concat_ds=longer_dataset,
            trial_start_offset_samples=0,
            trial_stop_offset_samples=0,
            window_size_samples=100,
            window_stride_samples=100,
            on_last_window="overlap",
            preload=True,
            n_jobs=n_jobs,
        )
        for n_jobs in [1, 2]
    ]

    assert windows[0].description.equals(windows[1].description)
    for ds1, ds2 in zip(windows[0].datasets, windows[1].datasets):
        assert len(ds1) == len(ds2)
        for (x1, y1, i1), (x2, y2, i2) in zip(ds1, ds2):
            assert np.allclose(x1, x2)
            assert y1 == y2
            assert i1 == i2
        assert ds1.description.equals(ds2.description)


def test_windows_from_events_mapping_filter(tmpdir_factory):
    raw = _get_raw(tmpdir_factory, 5 * ["T0", "T1"])
    base_ds = RawDataset(raw, description=pd.Series({"file_id": 1}))
    concat_ds = BaseConcatDataset([base_ds])

    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
        mapping={"T1": 0},
    )
    ys = [y for X, y, i in windows]
    crop_start_inds = [i[1] for X, y, i in windows]

    assert len(ys) == 5
    np.testing.assert_array_equal(ys, np.zeros(5))
    # dataset should contain only 'T1' events
    np.testing.assert_array_equal(
        (raw.time_as_index(raw.annotations.onset[1::2], use_rounding=True)),
        crop_start_inds,
    )


def test_windows_from_events_duration_float_error():
    # 230 / 200 * 200 is 229.99999999999997: truncating it lost one sample.
    sfreq = 200.0
    raw = mne.io.RawArray(
        np.random.RandomState(0).randn(1, 1000), mne.create_info(1, sfreq, "eeg")
    )
    raw.set_annotations(mne.Annotations([0.5, 3.0], [230 / sfreq] * 2, ["a", "a"]))
    concat_ds = BaseConcatDataset([RawDataset(raw, description=pd.Series({"id": 1}))])

    windows = create_windows_from_events(
        concat_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=230,
        window_stride_samples=230,
        preload=True,
    )

    assert len(windows) == 2
    assert windows[0][0].shape[-1] == 230


def test_windows_from_events_different_events(tmpdir_factory):
    description_expected = 5 * ["T0", "T1"] + 4 * ["T2", "T3"] + 2 * ["T1"]
    raw = _get_raw(tmpdir_factory, description_expected[:10])
    base_ds = RawDataset(raw, description=pd.Series({"file_id": 1}))

    raw_1 = _get_raw(tmpdir_factory, description_expected[10:])
    base_ds_1 = RawDataset(raw_1, description=pd.Series({"file_id": 2}))
    concat_ds = BaseConcatDataset([base_ds, base_ds_1])

    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
    )
    ys = [y for X, y, i in windows]
    crop_start_inds = [i[1] for X, y, i in windows]

    assert len(ys) == 20
    np.testing.assert_array_equal(ys, 5 * [0, 1] + 4 * [2, 3] + 2 * [1])
    np.testing.assert_array_equal(
        np.concatenate(
            [
                raw.time_as_index(raw.annotations.onset, use_rounding=True),
                raw_1.time_as_index(raw.annotations.onset, use_rounding=True),
            ]
        ),
        crop_start_inds,
    )


def test_fixed_length_windows_preload_false(lazy_loadable_dataset):
    windows = create_fixed_length_windows(
        concat_ds=lazy_loadable_dataset,
        start_offset_samples=0,
        stop_offset_samples=100,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
        preload=False,
    )

    assert all([not ds.raw.preload for ds in windows.datasets])


def test_fixed_length_windows_stride_defaults_to_size(lazy_loadable_dataset):
    # stride should default to window_size when not provided
    windows = create_fixed_length_windows(
        concat_ds=lazy_loadable_dataset,
        window_size_samples=100,
    )
    for ds in windows.datasets:
        starts = ds.metadata["i_start_in_trial"].values
        assert len(starts) > 1
        diffs = np.diff(starts)
        assert (diffs == 100).all()


def test_one_window_per_original_trial(concat_ds_targets):
    concat_ds, targets = concat_ds_targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=1000,
        window_stride_samples=1,
        on_last_window="overlap",
    )
    ys = [y for X, y, i in windows]
    assert len(ys) == len(targets)
    np.testing.assert_array_equal(ys, targets)


def test_stride_has_no_effect(concat_ds_targets):
    concat_ds, targets = concat_ds_targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=1000,
        window_stride_samples=1000,
        on_last_window="overlap",
    )
    ys = [y for X, y, i in windows]
    assert len(ys) == len(targets)
    np.testing.assert_array_equal(ys, targets)


def test_trial_start_offset(concat_ds_targets):
    concat_ds, targets = concat_ds_targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=-250,
        trial_stop_offset_samples=-750,
        window_size_samples=250,
        window_stride_samples=250,
        on_last_window="overlap",
    )
    ys = [y for X, y, i in windows]
    assert len(ys) == len(targets) * 2
    np.testing.assert_array_equal(ys[0::2], targets)
    np.testing.assert_array_equal(ys[1::2], targets)


def test_shifting_last_window_back_in(concat_ds_targets):
    concat_ds, targets = concat_ds_targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=-250,
        trial_stop_offset_samples=-750,
        window_size_samples=250,
        window_stride_samples=300,
        on_last_window="overlap",
    )
    ys = [y for X, y, i in windows]
    assert len(ys) == len(targets) * 2
    np.testing.assert_array_equal(ys[0::2], targets)
    np.testing.assert_array_equal(ys[1::2], targets)


def test_dropping_last_incomplete_window(concat_ds_targets):
    concat_ds, targets = concat_ds_targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=-250,
        trial_stop_offset_samples=-750,
        window_size_samples=250,
        window_stride_samples=300,
        on_last_window="drop",
    )
    ys = [y for X, y, i in windows]
    assert len(ys) == len(targets)
    np.testing.assert_array_equal(ys, targets)


def test_maximally_overlapping_windows(concat_ds_targets):
    concat_ds, targets = concat_ds_targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=-2,
        trial_stop_offset_samples=0,
        window_size_samples=1000,
        window_stride_samples=1,
        on_last_window="overlap",
    )
    ys = [y for X, y, i in windows]
    assert len(ys) == len(targets) * 3
    np.testing.assert_array_equal(ys[0::3], targets)
    np.testing.assert_array_equal(ys[1::3], targets)
    np.testing.assert_array_equal(ys[2::3], targets)


def test_single_sample_size_windows(concat_ds_targets):
    concat_ds, targets = copy.deepcopy(concat_ds_targets)
    # reduce dataset for faster test, only first 3 events
    targets = targets[:3]
    underlying_raw = concat_ds.datasets[0].raw
    annotations = underlying_raw.annotations
    underlying_raw.set_annotations(annotations[:3])
    # have to supply explicit mapping as only two classes appear in first 3
    # targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=1,
        window_stride_samples=1,
        on_last_window="overlap",
        mapping=dict(tongue=3, left_hand=1, right_hand=2, feet=4),
    )
    ys = [y for X, y, i in windows]
    assert len(ys) == len(targets) * 1000
    np.testing.assert_array_equal(ys[::1000], targets)
    np.testing.assert_array_equal(ys[999::1000], targets)


@pytest.mark.parametrize("use_mne_epochs", [True, False])
@pytest.mark.parametrize("on_overlapping_events", ["raise", "warn", "ignore", "foo"])
def test_overlapping_trial_offsets_warn(
    concat_ds_targets_overlap, use_mne_epochs, on_overlapping_events
):
    concat_ds, _ = concat_ds_targets_overlap
    msg = "Overlapping trials detected"
    concat_ds, targets = concat_ds_targets_overlap
    events, _ = mne.events_from_annotations(concat_ds.datasets[0].raw)
    with (
        pytest.warns(UserWarning, match=msg)
        if on_overlapping_events == "warn"
        else (
            pytest.raises(ValueError, match=msg)
            if on_overlapping_events == "raise"
            else (
                nullcontext()
                if on_overlapping_events == "ignore"
                else pytest.raises(
                    ValueError,
                    match=f"Invalid value {on_overlapping_events} for on_overlapping_events.",
                )
            )
        )
    ):
        windows = create_windows_from_events(
            concat_ds,
            use_mne_epochs=use_mne_epochs,
            on_overlapping_events=on_overlapping_events,
            trial_start_offset_samples=-100,
            window_size_samples=50,
            window_stride_samples=50,
            accepted_bads_ratio=1.0,
        )
    if on_overlapping_events in ["ignore", "warn"]:
        data = concat_ds.datasets[0].raw.get_data()
        # assert len(windows) == len(targets) * 7 - 1
        for i, (X, y, crop_inds) in enumerate(windows):
            # test crop ids correctness
            i_window_in_trial, i_start_in_trial, i_stop_in_trial = crop_inds
            # assert events[i, 0] == i_start_in_trial + 100 * i_window_in_trial
            # assert i_stop_in_trial - i_start_in_trial == 100
            # test data correctness
            np.testing.assert_array_equal(X, data[:, i_start_in_trial:i_stop_in_trial])
            assert y == targets[i // 7]


@pytest.mark.parametrize("preload", [(True, False)])
def test_drop_bad_windows(concat_ds_targets, preload):
    concat_ds, _ = concat_ds_targets
    windows_from_events = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
        preload=preload,
        drop_bad_windows=True,
    )

    assert windows_from_events.datasets[0].windows._bad_dropped


def test_windows_from_events_(lazy_loadable_dataset):
    msg = (
        '"trial_stop_offset_samples" too large\\. Stop of last trial '
        '\\(19900\\) \\+ "trial_stop_offset_samples" \\(250\\) must be '
        "smaller than length of recording \\(20000\\)\\."
    )
    with pytest.raises(ValueError, match=msg):
        create_windows_from_events(
            concat_ds=lazy_loadable_dataset,
            trial_start_offset_samples=0,
            trial_stop_offset_samples=250,
            window_size_samples=100,
            window_stride_samples=100,
            on_last_window="overlap",
        )


@pytest.mark.parametrize(
    "start_offset_samples,window_size_samples,window_stride_samples,on_last_window,mapping",
    [
        (0, 100, 90, "drop", None),
        (0, 100, 50, "drop", {48: 0}),
        (0, 50, 50, "drop", None),
        (0, 50, 50, "overlap", None),
        (0, None, 50, "drop", None),
        (5, 10, 20, "drop", None),
        (5, 10, 39, "overlap", None),
    ],
)
def test_fixed_length_windower(
    start_offset_samples,
    window_size_samples,
    window_stride_samples,
    on_last_window,
    mapping,
):
    rng = np.random.RandomState(42)
    info = mne.create_info(ch_names=["0", "1"], sfreq=50, ch_types="eeg")
    data = rng.randn(2, 1000)
    raw = mne.io.RawArray(data=data, info=info)
    desc = pd.Series({"pathological": True, "gender": "M", "age": 48})
    base_ds = RawDataset(raw, desc, target_name="age")
    concat_ds = BaseConcatDataset([base_ds])

    if window_size_samples is None:
        window_size_samples = base_ds.raw.n_times
    stop_offset_samples = data.shape[1] - start_offset_samples
    epochs_ds = create_fixed_length_windows(
        concat_ds,
        start_offset_samples=start_offset_samples,
        stop_offset_samples=stop_offset_samples,
        window_size_samples=window_size_samples,
        window_stride_samples=window_stride_samples,
        on_last_window=on_last_window,
        mapping=mapping,
    )

    if mapping is not None:
        assert base_ds.description[base_ds.target_name] == 48
        ys = [y for X, y, i in epochs_ds]
        assert all([y == 0 for y in ys])

    epochs_data = np.stack([X for X, y, i in epochs_ds])

    idxs = np.arange(
        start_offset_samples,
        stop_offset_samples - window_size_samples + 1,
        window_stride_samples,
    )
    if on_last_window == "overlap" and idxs[-1] != stop_offset_samples - window_size_samples:
        idxs = np.append(idxs, stop_offset_samples - window_size_samples)

    assert len(idxs) == epochs_data.shape[0], "Number of epochs different than expected"
    assert (
        window_size_samples == epochs_data.shape[2]
    ), "Window size different than expected"
    for j, idx in enumerate(idxs):
        np.testing.assert_allclose(
            base_ds.raw.get_data()[:, idx : idx + window_size_samples],
            epochs_data[j, :],
            err_msg=f"Epochs different for epoch {j}",
        )


@pytest.mark.parametrize(
    "start_offset_samples,window_size_samples,window_stride_samples,on_last_window,mapping",
    [
        (0, 100, 90, "drop", None),
        (0, 100, 50, "drop", {48: 0}),
        (0, 50, 50, "drop", None),
        (0, None, 50, "drop", None),
        (5, 10, 20, "drop", None),
    ],
)
def test_fixed_length_windower_lazy(
    start_offset_samples,
    window_size_samples,
    window_stride_samples,
    on_last_window,
    mapping,
):
    rng = np.random.RandomState(42)
    info = mne.create_info(ch_names=["0", "1"], sfreq=50, ch_types="eeg")
    data = rng.randn(2, 1000)
    raw = mne.io.RawArray(data=data, info=info)
    desc = pd.Series({"pathological": True, "gender": "M", "age": 48})
    base_ds = RawDataset(raw, desc, target_name="age")
    concat_ds = BaseConcatDataset([base_ds])

    if window_size_samples is None:
        window_size_samples = base_ds.raw.n_times
    stop_offset_samples = data.shape[1] - start_offset_samples
    epochs_ds = create_fixed_length_windows(
        concat_ds,
        start_offset_samples=start_offset_samples,
        stop_offset_samples=stop_offset_samples,
        window_size_samples=window_size_samples,
        window_stride_samples=window_stride_samples,
        on_last_window=on_last_window,
        mapping=mapping,
    )
    epochs_ds_lazy = create_fixed_length_windows(
        concat_ds,
        start_offset_samples=start_offset_samples,
        stop_offset_samples=stop_offset_samples,
        window_size_samples=window_size_samples,
        window_stride_samples=window_stride_samples,
        on_last_window=on_last_window,
        mapping=mapping,
        lazy_metadata=True,
    )
    assert len(epochs_ds) == len(epochs_ds_lazy)
    for (X, y, i), (Xl, yl, il) in zip(epochs_ds, epochs_ds_lazy):
        assert (X == Xl).all()
        assert y == yl
        assert i == il
    # not supported yet:
    # metadata = epochs_ds.get_metadata()
    # metadata_lazy = epochs_ds_lazy.get_metadata()
    for d, d_lazy in zip(epochs_ds.datasets, epochs_ds_lazy.datasets):
        crop_inds = d.metadata.loc[
            :, ["i_window_in_trial", "i_start_in_trial", "i_stop_in_trial"]
        ].to_numpy()
        crop_inds_lazy = d_lazy.metadata.loc[
            :, ["i_window_in_trial", "i_start_in_trial", "i_stop_in_trial"]
        ].to_numpy()
        y = d.metadata.loc[:, "target"].to_list()
        y_lazy = d_lazy.metadata.loc[:, "target"].to_list()
        n = len(d.metadata)
        assert n == len(d_lazy.metadata)
        assert len(crop_inds) == len(crop_inds_lazy)
        assert len(y) == len(y_lazy)
        assert all(
            crop_inds[i].tolist() == crop_inds_lazy[i].tolist() for i in range(n)
        )
        assert all(y[i] == y_lazy[i] for i in range(n))


def test_lazy_dataframe():
    with pytest.raises(ValueError, match="Length must be a positive integer."):
        _ = _LazyDataFrame(length=-1, functions=dict(a=lambda i: 2 * i), columns=["a"])
    with pytest.raises(
        ValueError, match="All columns must have a corresponding function."
    ):
        _ = _LazyDataFrame(length=10, columns=["a"], functions=dict())
    with pytest.raises(ValueError, match="Series must have exactly one column."):
        _ = _LazyDataFrame(
            length=10,
            columns=["a", "b"],
            functions=dict(a=lambda i: 2 * i, b=lambda i: 2 + i),
            series=True,
        )
    df = _LazyDataFrame(length=10, functions=dict(a=lambda i: 2 * i), columns=["a"])
    assert len(df) == 10
    assert all(df[i, "a"] == 2 * i for i in range(10))
    assert all((df[i] == pd.Series(dict(a=2 * i))).all() for i in range(10))
    assert all((df[i, :] == pd.Series(dict(a=2 * i))).all() for i in range(10))
    with pytest.raises(IndexError, match="index must be either \\[row\\] or"):
        _ = df[0, 0, 0]
    with pytest.raises(
        IndexError, match="All columns must be present in the dataframe"
    ):
        _ = df[0, "b"]
    with pytest.raises(
        NotImplementedError, match="Row indexing only supports either a single"
    ):
        _ = df[0:2]
    with pytest.raises(IndexError, match="out of bounds"):
        _ = df[10]


@pytest.mark.parametrize("use_mne_epochs", [True, False])
def test_metadata_extras(lazy_loadable_dataset, use_mne_epochs):
    dataset = copy.deepcopy(lazy_loadable_dataset)

    # set extras
    for ds in dataset.datasets:
        ann = ds.raw.annotations
        ann.extras = [{"extra_col": 0} for _ in range(len(ann))]

    windows = create_windows_from_events(
        concat_ds=dataset,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
        use_mne_epochs=use_mne_epochs,
    )

    for ds in windows.datasets:
        metadata = windows.get_metadata()
        assert "extra_col" in metadata.columns
        np.testing.assert_array_equal(
            metadata["extra_col"].to_numpy(), np.zeros(len(windows))
        )


@pytest.mark.parametrize(
    "drop_bad_windows,picks,flat,reject",
    [
        (True, None, None, None),
        (False, ["ch0"], None, None),
        (False, None, {}, None),
        (False, None, None, {}),
    ],
)
def test_not_use_mne_epochs_fail(
    drop_bad_windows,
    picks,
    flat,
    reject,
    lazy_loadable_dataset,
):
    with pytest.raises(ValueError, match="Cannot set use_mne_epochs=False"):
        _ = create_windows_from_events(
            lazy_loadable_dataset,
            drop_bad_windows=drop_bad_windows,
            picks=picks,
            flat=flat,
            reject=reject,
            use_mne_epochs=False,
        )


@pytest.mark.parametrize(
    "drop_bad_windows,picks,flat,reject",
    [
        (True, None, None, None),
        (False, ["ch0"], None, None),
        (False, None, {}, None),
        (False, None, None, {}),
    ],
)
def test_auto_use_mne_epochs(
    drop_bad_windows, picks, flat, reject, lazy_loadable_dataset
):
    with pytest.warns(
        UserWarning, match="mne Epochs are created, which will be substantially slower"
    ):
        windows = create_windows_from_events(
            lazy_loadable_dataset,
            drop_bad_windows=drop_bad_windows,
            picks=picks,
            flat=flat,
            reject=reject,
            use_mne_epochs=None,
        )
    assert all(isinstance(w.windows, mne.Epochs) for w in windows.datasets)


@pytest.mark.parametrize("use_mne_epochs", [False, None])
def test_not_use_mne_epochs(use_mne_epochs, lazy_loadable_dataset):
    message = (
        "Using reject or picks or flat or dropping bad windows means "
        "mne Epochs are created, "
        "which will be substantially slower and may be deprecated in the future."
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=message)
        windows = create_windows_from_events(
            lazy_loadable_dataset,
            drop_bad_windows=False,
            picks=None,
            flat=None,
            reject=None,
            use_mne_epochs=use_mne_epochs,
        )
    assert all(isinstance(w, EEGWindowsDataset) for w in windows.datasets)


# Skip if OS is Windows
@pytest.mark.skipif(
    platform.system() == "Windows", reason="Not supported on Windows"
)  # TODO: Fix this
def test_fixed_length_windower_n_jobs(lazy_loadable_dataset):
    longer_dataset = BaseConcatDataset([lazy_loadable_dataset.datasets[0]] * 8)
    windows = [
        create_fixed_length_windows(
            concat_ds=longer_dataset,
            start_offset_samples=0,
            stop_offset_samples=None,
            window_size_samples=100,
            window_stride_samples=100,
            on_last_window="drop",
            preload=True,
            n_jobs=n_jobs,
        )
        for n_jobs in [1, 2]
    ]

    assert windows[0].description.equals(windows[1].description)
    for ds1, ds2 in zip(windows[0].datasets, windows[1].datasets):
        assert len(ds1) == len(ds2)
        for (x1, y1, i1), (x2, y2, i2) in zip(ds1, ds2):
            assert np.allclose(x1, x2)
            assert y1 == y2
            assert i1 == i2
        assert ds1.description.equals(ds2.description)


def test_windows_from_events_cropped(lazy_loadable_dataset):
    """Test windowing from events on cropped data.

    Cropping raw data changes the `first_samp` attribute of the Raw object, and
    so it is important to test this is taken into account by the windowers.
    """
    tmin, tmax = 100, 120

    ds = copy.deepcopy(lazy_loadable_dataset)
    ds.datasets[0].raw.annotations.crop(tmin, tmax)

    crop_ds = copy.deepcopy(lazy_loadable_dataset)
    crop_transform = Preprocessor("crop", tmin=tmin, tmax=tmax)
    preprocess(crop_ds, [crop_transform])

    # Extract windows
    windows1 = create_windows_from_events(
        concat_ds=ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
    )
    windows2 = create_windows_from_events(
        concat_ds=crop_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
    )
    assert (windows1[0][0] == windows2[0][0]).all()

    # Make sure events that fall outside of recording will trigger an error
    with pytest.raises(ValueError, match='"trial_stop_offset_samples" too large'):
        create_windows_from_events(
            concat_ds=ds,
            trial_start_offset_samples=0,
            trial_stop_offset_samples=10000,
            window_size_samples=100,
            window_stride_samples=100,
            on_last_window="overlap",
        )
    with pytest.raises(ValueError, match='"trial_stop_offset_samples" too large'):
        create_windows_from_events(
            concat_ds=crop_ds,
            trial_start_offset_samples=0,
            trial_stop_offset_samples=2001,
            window_size_samples=100,
            window_stride_samples=100,
            on_last_window="overlap",
        )


def test_windows_fixed_length_cropped(lazy_loadable_dataset):
    """Test fixed length windowing on cropped data.

    Cropping raw data changes the `first_samp` attribute of the Raw object, and
    so it is important to test this is taken into account by the windowers.
    """
    tmin, tmax = 100, 120

    ds = copy.deepcopy(lazy_loadable_dataset)
    ds.datasets[0].raw.annotations.crop(tmin, tmax)

    crop_ds = copy.deepcopy(lazy_loadable_dataset)
    crop_transform = Preprocessor("crop", tmin=tmin, tmax=tmax)
    preprocess(crop_ds, [crop_transform])

    # Extract windows
    sfreq = ds.datasets[0].raw.info["sfreq"]
    tmin_samples, tmax_samples = int(tmin * sfreq), int(tmax * sfreq)

    windows1 = create_fixed_length_windows(
        concat_ds=ds,
        start_offset_samples=tmin_samples,
        stop_offset_samples=tmax_samples,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
    )
    windows2 = create_fixed_length_windows(
        concat_ds=crop_ds,
        start_offset_samples=0,
        stop_offset_samples=None,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
    )
    assert (windows1[0][0] == windows2[0][0]).all()


@pytest.mark.parametrize("use_mne_epochs", [True, False])
def test_fixed_length_windows_use_mne_epochs(lazy_loadable_dataset, use_mne_epochs):
    """Test that use_mne_epochs=True/False produce equivalent window data."""
    windows = create_fixed_length_windows(
        concat_ds=lazy_loadable_dataset,
        start_offset_samples=0,
        stop_offset_samples=100,
        window_size_samples=50,
        window_stride_samples=50,
        on_last_window="drop",
        use_mne_epochs=use_mne_epochs,
    )
    if use_mne_epochs:
        assert all(isinstance(w, WindowsDataset) for w in windows.datasets)
    else:
        assert all(isinstance(w, EEGWindowsDataset) for w in windows.datasets)
    # Check we get actual data
    X, y, crop_inds = windows[0]
    assert X.shape == (2, 50)


def test_fixed_length_windows_use_mne_epochs_data_equivalent(lazy_loadable_dataset):
    """Test that both paths return the same window data."""
    kwargs = dict(
        concat_ds=lazy_loadable_dataset,
        start_offset_samples=0,
        stop_offset_samples=100,
        window_size_samples=50,
        window_stride_samples=50,
        on_last_window="drop",
    )
    windows_eeg = create_fixed_length_windows(**kwargs, use_mne_epochs=False)
    windows_mne = create_fixed_length_windows(**kwargs, use_mne_epochs=True)
    assert len(windows_eeg) == len(windows_mne)
    for (x1, y1, i1), (x2, y2, i2) in zip(windows_eeg, windows_mne):
        np.testing.assert_allclose(x1, x2)
        assert y1 == y2
        assert i1 == i2


@pytest.mark.parametrize(
    "drop_bad_windows,picks,flat,reject",
    [
        (True, None, None, None),
        (False, ["ch0"], None, None),
        (False, None, {}, None),
        (False, None, None, {}),
    ],
)
def test_fixed_length_not_use_mne_epochs_fail(
    drop_bad_windows, picks, flat, reject, lazy_loadable_dataset
):
    with pytest.raises(ValueError, match="Cannot set use_mne_epochs=False"):
        _ = create_fixed_length_windows(
            lazy_loadable_dataset,
            drop_bad_windows=drop_bad_windows,
            picks=picks,
            flat=flat,
            reject=reject,
            use_mne_epochs=False,
        )


@pytest.mark.parametrize(
    "drop_bad_windows,picks,flat,reject",
    [
        (True, None, None, None),
        (False, ["ch0"], None, None),
        (False, None, {}, None),
        (False, None, None, {}),
    ],
)
def test_fixed_length_auto_use_mne_epochs(
    drop_bad_windows, picks, flat, reject, lazy_loadable_dataset
):
    with pytest.warns(
        UserWarning, match="mne Epochs are created, which will be substantially slower"
    ):
        windows = create_fixed_length_windows(
            lazy_loadable_dataset,
            start_offset_samples=0,
            stop_offset_samples=100,
            window_size_samples=50,
            window_stride_samples=50,
            on_last_window="drop",
            drop_bad_windows=drop_bad_windows,
            picks=picks,
            flat=flat,
            reject=reject,
            use_mne_epochs=None,
        )
    assert all(isinstance(w, WindowsDataset) for w in windows.datasets)


def test_fixed_length_lazy_metadata_use_mne_epochs_error(lazy_loadable_dataset):
    with pytest.raises(
        ValueError, match="Cannot use lazy_metadata=True with use_mne_epochs=True"
    ):
        _ = create_fixed_length_windows(
            lazy_loadable_dataset,
            window_size_samples=50,
            window_stride_samples=50,
            on_last_window="drop",
            lazy_metadata=True,
            use_mne_epochs=True,
        )


@pytest.mark.parametrize("use_mne_epochs", [False, None])
def test_fixed_length_not_use_mne_epochs(use_mne_epochs, lazy_loadable_dataset):
    message = (
        "Using reject or picks or flat or dropping bad windows means "
        "mne Epochs are created, "
        "which will be substantially slower and may be deprecated in the future."
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=message)
        windows = create_fixed_length_windows(
            lazy_loadable_dataset,
            start_offset_samples=0,
            stop_offset_samples=100,
            window_size_samples=50,
            window_stride_samples=50,
            on_last_window="drop",
            drop_bad_windows=False,
            picks=None,
            flat=None,
            reject=None,
            use_mne_epochs=use_mne_epochs,
        )
    assert all(isinstance(w, EEGWindowsDataset) for w in windows.datasets)


def test_epochs_kwargs(lazy_loadable_dataset):
    picks = ["ch0"]
    on_missing = "warning"
    flat = {"eeg": 3e-6}
    reject = {"eeg": 43e-6}

    windows = create_windows_from_events(
        concat_ds=lazy_loadable_dataset,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
        picks=picks,
        on_missing=on_missing,
        flat=flat,
        reject=reject,
    )

    epochs = windows.datasets[0].windows
    assert epochs.ch_names == picks
    assert epochs.reject == reject
    assert epochs.flat == flat
    for ds in windows.datasets:
        assert ds.window_kwargs == [
            (
                "create_windows_from_events",
                {
                    "infer_mapping": True,
                    "infer_window_size_stride": False,
                    "trial_start_offset_samples": 0,
                    "trial_stop_offset_samples": 0,
                    "window_size_samples": 100,
                    "window_stride_samples": 100,
                    "drop_last_window": False,
                    "mapping": {"test": 0},
                    "preload": False,
                    "drop_bad_windows": True,
                    "picks": picks,
                    "reject": reject,
                    "flat": flat,
                    "on_missing": on_missing,
                    "accepted_bads_ratio": 0.0,
                    'on_overlapping_events': 'raise',
                    "verbose": "error",
                    "use_mne_epochs": True,
                },
            )
        ]


def test_window_sizes_from_events(concat_ds_targets):
    # no fixed window size, no offsets
    expected_n_samples = 1000
    concat_ds, targets = concat_ds_targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        on_last_window="overlap",
    )
    x, y, ind = windows[0]
    assert x.shape[-1] == ind[-1] - ind[-2]
    assert x.shape[-1] == expected_n_samples

    # no fixed window size, positive trial start offset
    expected_n_samples = 999
    concat_ds, targets = concat_ds_targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=1,
        trial_stop_offset_samples=0,
        on_last_window="overlap",
    )
    x, y, ind = windows[0]
    assert x.shape[-1] == ind[-1] - ind[-2]
    assert x.shape[-1] == expected_n_samples

    # no fixed window size, negative trial start offset
    expected_n_samples = 1001
    concat_ds, targets = concat_ds_targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=-1,
        trial_stop_offset_samples=0,
        on_last_window="overlap",
    )
    x, y, ind = windows[0]
    assert x.shape[-1] == ind[-1] - ind[-2]
    assert x.shape[-1] == expected_n_samples

    # no fixed window size, positive trial stop offset
    expected_n_samples = 1001
    concat_ds, targets = concat_ds_targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=1,
        on_last_window="overlap",
    )
    x, y, ind = windows[0]
    assert x.shape[-1] == ind[-1] - ind[-2]
    assert x.shape[-1] == expected_n_samples

    # no fixed window size, negative trial stop offset
    expected_n_samples = 999
    concat_ds, targets = concat_ds_targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=-1,
        on_last_window="overlap",
    )
    x, y, ind = windows[0]
    assert x.shape[-1] == ind[-1] - ind[-2]
    assert x.shape[-1] == expected_n_samples

    # fixed window size, trial offsets should not change window size
    expected_n_samples = 250
    concat_ds, targets = concat_ds_targets
    windows = create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=3,
        trial_stop_offset_samples=8,
        window_size_samples=250,
        window_stride_samples=250,
        on_last_window="overlap",
    )
    x, y, ind = windows[0]
    assert x.shape[-1] == ind[-1] - ind[-2]
    assert x.shape[-1] == expected_n_samples


def test_window_sizes_from_events_with_verbose(caplog, concat_ds_targets):
    logger = logging.getLogger("mne")
    logger.propagate = True  # Temporarily propagate to root logger
    caplog.set_level(logging.INFO)

    # verbose is True, so we expect to see the used annotations descriptions
    concat_ds, targets = concat_ds_targets
    create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=1,
        trial_stop_offset_samples=0,
        on_last_window="overlap",
        verbose=True,
    )
    assert "Used Annotations descriptions:" in caplog.text
    caplog.clear()

    # verbose is False, so we should NOT see the used annotations descriptions
    concat_ds, targets = concat_ds_targets
    create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=1,
        trial_stop_offset_samples=0,
        on_last_window="overlap",
        verbose=False,
    )

    assert "Used Annotations descriptions:" not in caplog.text
    caplog.clear()

    # verbose is not specified, so it defaults to verbose="error"
    concat_ds, targets = concat_ds_targets
    create_windows_from_events(
        concat_ds=concat_ds,
        trial_start_offset_samples=1,
        trial_stop_offset_samples=0,
        on_last_window="overlap",
    )

    assert "Used Annotations descriptions:" not in caplog.text
    caplog.clear()

    logger.propagate = False  # Reset to default


def test_window_sizes_too_large(concat_ds_targets):
    concat_ds, targets = copy.deepcopy(concat_ds_targets)
    # Window size larger than all trials
    window_size = len(concat_ds.datasets[0]) + 1
    with pytest.raises(
        ValueError, match=f"Window size {window_size} exceeds trial durat"
    ):
        create_windows_from_events(
            concat_ds=concat_ds,
            window_size_samples=window_size,
            window_stride_samples=window_size,
            trial_start_offset_samples=0,
            trial_stop_offset_samples=0,
            on_last_window="overlap",
        )

    with pytest.raises(
        ValueError, match=f"Window size {window_size} exceeds trial durat"
    ):
        create_fixed_length_windows(
            concat_ds=concat_ds,
            window_size_samples=window_size,
            window_stride_samples=window_size,
            on_last_window="overlap",
        )

    # Window size larger than one single trial
    annots = concat_ds.datasets[0].raw.annotations
    annot_0 = annots[0]
    # Window equal original trials size
    window_size = int(annot_0["duration"] * concat_ds.datasets[0].raw.info["sfreq"])

    # Make first trial 1 second shorter
    annot_0["duration"] -= 1

    # Replace first trial by a new shorter one
    annots.delete(0)
    del annot_0["orig_time"]
    del annot_0["extras"]  # empty extra dict

    annots.append(**annot_0)
    concat_ds.datasets[0].raw.set_annotations(annots)
    with pytest.warns(UserWarning, match=".* are being dropped as the window size .*"):
        create_windows_from_events(
            concat_ds=concat_ds,
            window_size_samples=window_size,
            window_stride_samples=window_size,
            trial_start_offset_samples=0,
            trial_stop_offset_samples=0,
            on_last_window="overlap",
            accepted_bads_ratio=0.5,
            on_missing="ignore",
        )


@pytest.fixture(scope="module")
def dataset_target_time_series():
    rng = np.random.RandomState(42)
    signal_sfreq = 50
    info = mne.create_info(
        ch_names=["0", "1", "target_0", "target_1"],
        sfreq=signal_sfreq,
        ch_types=["eeg", "eeg", "misc", "misc"],
    )
    signal = rng.randn(2, 1000)
    targets = np.full((2, 1000), np.nan)
    targets_sfreq = 10
    targets_stride = int(signal_sfreq / targets_sfreq)
    targets[:, ::targets_stride] = rng.randn(2, int(targets.shape[1] / targets_stride))

    raw = mne.io.RawArray(np.concatenate([signal, targets]), info=info)
    desc = pd.Series({"pathological": True, "gender": "M", "age": 48})
    base_dataset = RawDataset(raw, desc, target_name=None)
    concat_ds = BaseConcatDataset([base_dataset])
    windows_dataset = create_windows_from_target_channels(
        concat_ds,
        window_size_samples=100,
    )
    return concat_ds, windows_dataset, targets, signal


def test_windower_from_target_channels(dataset_target_time_series):
    _, windows_dataset, targets, signal = dataset_target_time_series
    assert len(windows_dataset) == 180
    for i in range(180):
        epoch, y, window_inds = windows_dataset[i]
        target_idx = i * 5 + 100
        np.testing.assert_array_almost_equal(targets[:, target_idx], y)
        np.testing.assert_array_almost_equal(
            signal[:, target_idx - 99 : target_idx + 1], epoch
        )
        np.testing.assert_array_almost_equal(
            np.array([i, i * 5 + 1, target_idx + 1]), window_inds
        )


def test_windower_from_target_channels_all_targets(dataset_target_time_series):
    concat_ds, _, targets, signal = dataset_target_time_series
    windows_dataset = create_windows_from_target_channels(
        concat_ds, window_size_samples=100, last_target_only=False
    )
    assert len(windows_dataset) == 180
    for i in range(180):
        epoch, y, window_inds = windows_dataset[i]
        target_idx = i * 5 + 100
        np.testing.assert_array_almost_equal(
            targets[:, target_idx - 99 : target_idx + 1], y
        )
        np.testing.assert_array_almost_equal(
            signal[:, target_idx - 99 : target_idx + 1], epoch
        )
        np.testing.assert_array_almost_equal(
            np.array([i, i * 5 + 1, target_idx + 1]), window_inds
        )


@pytest.mark.parametrize("first_samp", [-100, 0, 100])
def test_windower_from_target_channels_includes_last_sample(first_samp):
    """Target windows use relative, exclusive stops regardless of time origin."""
    signal = np.arange(20, dtype=float)[None, :]
    targets = np.full((2, 20), np.nan)
    targets[0, 8] = 0.5  # insufficient preceding data
    targets[0, 9] = 1.5
    targets[1, -1] = 2.5  # final sample, in the second target channel only
    info = mne.create_info(["eeg", "target0", "target1"], 10, ["eeg", "misc", "misc"])
    raw = mne.io.RawArray(np.concatenate([signal, targets]), info, first_samp=first_samp)

    windows = create_windows_from_target_channels(
        BaseConcatDataset([RawDataset(raw)]), window_size_samples=10
    )

    for i, stop in enumerate([10, 20]):
        X, y, indices = windows[i]
        np.testing.assert_array_equal(X, signal[:, stop - 10 : stop])
        np.testing.assert_array_equal(y, targets[:, stop - 1])
        assert indices == [i, stop - 10, stop]


def test_windower_from_target_channels_partial_targets():
    # when target channels have values @ diff timepoints, windows should be
    # created at the union of all non nan positions across channels, not just the first
    rng = np.random.RandomState(99)
    signal_sfreq = 50
    n_samples = 500

    info = mne.create_info(
        ch_names=["eeg0", "eeg1", "target_0", "target_1"],
        sfreq=signal_sfreq,
        ch_types=["eeg", "eeg", "misc", "misc"],
    )

    signal = rng.randn(2, n_samples)

    # target_0 has values at samples 100, 200, 300, 400
    # target_1 has values at samples 150, 250, 350, 450
    # so the union should give us windows at all 8 positions
    targets = np.full((2, n_samples), np.nan)
    ch0_positions = [100, 200, 300, 400]
    ch1_positions = [150, 250, 350, 450]

    for pos in ch0_positions:
        targets[0, pos] = rng.randn()

    for pos in ch1_positions:
        targets[1, pos] = rng.randn()

    raw = mne.io.RawArray(
        np.concatenate([signal, targets]),
        info=info,
    )
    desc = pd.Series({"pathological": False, "gender": "F", "age": 30})
    base_dataset = RawDataset(raw, desc, target_name=None)
    concat_ds = BaseConcatDataset([base_dataset])

    window_size = 50
    windows_dataset = create_windows_from_target_channels(
        concat_ds,
        window_size_samples=window_size,
    )

    # all 8 positions should produce valid windows
    # (all are >= window_size)
    all_positions = sorted(ch0_positions + ch1_positions)
    expected_stops = [
        p + 1
        for p in all_positions
        if (p + 1) >= window_size
    ]
    assert len(windows_dataset) == len(expected_stops)

    # verify each window lands at the right spot
    for i, expected_stop in enumerate(expected_stops):
        epoch, y, window_inds = windows_dataset[i]
        assert window_inds[2] == expected_stop


# ---------- Tests for per-event-type dict parameters ----------


@pytest.fixture(scope="module")
def concat_ds_two_event_types():
    """Dataset with two event types (T0, T1) interleaved, known layout."""
    rng = np.random.RandomState(42)
    data = rng.randn(2, 10000).astype(np.float32)
    # 4 events, alternating T0/T1 with enough spacing
    onsets = [1.0, 3.0, 5.0, 7.0]
    durations = [1.0] * len(onsets)
    descriptions = ["T0", "T1", "T0", "T1"]
    annotations = mne.Annotations(
        onset=onsets, duration=durations, description=descriptions
    )
    info = mne.create_info(ch_names=["ch0", "ch1"], sfreq=100)
    raw = mne.io.RawArray(data, info)
    raw.set_annotations(annotations)
    ds = RawDataset(raw)
    return BaseConcatDataset([ds])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        pytest.param(
            dict(
                trial_start_offset_samples={"T0": 0, "T1": -10},
                trial_stop_offset_samples=0,
                window_size_samples=50,
                window_stride_samples=50,
                on_last_window="drop",
            ),
            "mapping must be provided",
            id="require_mapping",
        ),
        pytest.param(
            dict(
                trial_start_offset_samples={"T0": 0, "T1": -10},
                trial_stop_offset_samples=0,
                mapping={"T0": 0, "T1": 1},
            ),
            "window_size_samples must be provided",
            id="require_window_size",
        ),
        pytest.param(
            dict(
                trial_start_offset_samples={"T0": 0, "T2": -10},
                trial_stop_offset_samples=0,
                window_size_samples=50,
                window_stride_samples=50,
                on_last_window="drop",
                mapping={"T0": 0, "T1": 1},
            ),
            "Keys of trial_start_offset_samples",
            id="keys_must_match_mapping",
        ),
    ],
)
def test_dict_params_validation(concat_ds_two_event_types, kwargs, match):
    """Dict params validation raises ValueError with informative messages."""
    with pytest.raises(ValueError, match=match):
        create_windows_from_events(concat_ds=concat_ds_two_event_types, **kwargs)


def test_dict_params_uniform_values_match_int(concat_ds_two_event_types):
    """Dict params with identical values should produce the same result as int params."""
    mapping = {"T0": 0, "T1": 1}
    kwargs = dict(
        concat_ds=concat_ds_two_event_types,
        window_size_samples=50,
        window_stride_samples=50,
        on_last_window="drop",
        mapping=mapping,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
    )
    windows_int = create_windows_from_events(**kwargs)

    kwargs_dict = dict(
        concat_ds=concat_ds_two_event_types,
        window_size_samples=50,
        window_stride_samples=50,
        on_last_window="drop",
        mapping=mapping,
        trial_start_offset_samples={"T0": 0, "T1": 0},
        trial_stop_offset_samples={"T0": 0, "T1": 0},
    )
    windows_dict = create_windows_from_events(**kwargs_dict)

    for ds_int, ds_dict in zip(windows_int.datasets, windows_dict.datasets):
        pd.testing.assert_frame_equal(
            ds_int.metadata.reset_index(drop=True),
            ds_dict.metadata.reset_index(drop=True),
        )


# The last trial starts with the second one, or after the overlap.
@pytest.mark.parametrize("last_onset", [1.25, 3.0])
def test_dict_params_overlapping_trials_match_int(last_onset):
    """Overlapping trials raise, or keep the trial order, as with int params."""
    kwargs = dict(
        concat_ds=_annotated_concat_ds(
            [1.0, 1.25, last_onset], [1.0, 0.75, 1.0], ["a", "b", "a"]
        ),
        window_size_samples=50,
        window_stride_samples=50,
        on_last_window="drop",
        mapping={"a": 0, "b": 1},
    )
    offsets = dict(trial_start_offset_samples={"a": 0, "b": 0})
    with pytest.raises(ValueError, match="Overlapping trials"):
        create_windows_from_events(**kwargs, **offsets)
    kwargs["on_overlapping_events"] = "ignore"
    pd.testing.assert_frame_equal(
        create_windows_from_events(**kwargs, **offsets).get_metadata(),
        create_windows_from_events(**kwargs).get_metadata(),
    )


def test_dict_params_sort_trials_by_first_window():
    """Offsets per type can put a later event first, without an overlap."""
    windows = create_windows_from_events(
        _annotated_concat_ds([2.0, 4.0], [0.5, 0.5], ["a", "b"]),
        trial_start_offset_samples={"a": 0, "b": -300},
        trial_stop_offset_samples={"a": 0, "b": -300},
        window_size_samples=50,
        window_stride_samples=50,
        on_last_window="drop",
        mapping={"a": 0, "b": 1},
    )
    assert windows.get_metadata()["i_start_in_trial"].tolist() == [100, 200]


@pytest.mark.parametrize(
    "trial_start_offset_samples, trial_stop_offset_samples, "
    "window_stride_samples, use_mne_epochs, expected_t0, expected_t1",
    [
        pytest.param(
            {"T0": 0, "T1": -20}, 0, 50, False, 4, 4,
            id="start_offset_per_type",
        ),
        pytest.param(
            0, 0, {"T0": 50, "T1": 25}, False, 4, 6,
            id="stride_per_type",
        ),
        pytest.param(
            0, {"T0": 0, "T1": 50}, 50, False, 4, 6,
            id="stop_offset_per_type",
        ),
        pytest.param(
            {"T0": 0, "T1": -10}, 0, 50, False, 4, 4,
            id="chronological_ordering",
        ),
        pytest.param(
            0, 0, {"T0": 50, "T1": 25}, False, 4, 6,
            id="mixed_int_and_dict",
        ),
        pytest.param(
            {"T0": 0, "T1": -10}, 0, 50, True, None, None,
            id="use_mne_epochs",
        ),
    ],
)
def test_dict_params_per_event_type(
    concat_ds_two_event_types,
    trial_start_offset_samples,
    trial_stop_offset_samples,
    window_stride_samples,
    use_mne_epochs,
    expected_t0,
    expected_t1,
):
    """Per-event-type dict parameters produce correct window counts and ordering."""
    mapping = {"T0": 0, "T1": 1}
    windows = create_windows_from_events(
        concat_ds=concat_ds_two_event_types,
        trial_start_offset_samples=trial_start_offset_samples,
        trial_stop_offset_samples=trial_stop_offset_samples,
        window_size_samples=50,
        window_stride_samples=window_stride_samples,
        on_last_window="drop",
        mapping=mapping,
        use_mne_epochs=use_mne_epochs,
    )
    if use_mne_epochs:
        metadata = windows.datasets[0].windows.metadata
    else:
        metadata = windows.datasets[0].metadata

    assert len(metadata) > 0

    if expected_t0 is not None:
        t0_meta = metadata[metadata["target"] == 0]
        t1_meta = metadata[metadata["target"] == 1]
        assert len(t0_meta) == expected_t0
        assert len(t1_meta) == expected_t1

    if not use_mne_epochs:
        starts = metadata["i_start_in_trial"].values
        assert np.all(np.diff(starts) >= 0)


def test_dict_params_bad_trial_dropped_extras_not_misassigned():
    """Extras must come from the surviving trial, not from the dropped one.

    When one T0 event is too short for the window size and is dropped via
    accepted_bads_ratio, the returned i_trials from _compute_window_inds index
    into the post-filter array.  Before the fix, those indices were mapped back
    through orig_indices (sized for the pre-filter array), so the surviving
    T0 window got the extras of the *dropped* trial instead of its own.
    """
    sfreq = 100
    # T0 event 0: onset 1 s, duration 0.4 s  → 40 samples  (too short for window=60)
    # T0 event 1: onset 5 s, duration 1.0 s  → 100 samples (fits)
    # T1 events: both 1 s long (needed for mapping only)
    onsets = [1.0, 3.0, 5.0, 7.0]
    durations = [0.4, 1.0, 1.0, 1.0]
    descriptions = ["T0", "T1", "T0", "T1"]
    # unique per-trial extra so we can tell which trial a window came from
    trial_ids = [10, 20, 30, 40]

    annotations = mne.Annotations(
        onset=onsets, duration=durations, description=descriptions
    )
    annotations.extras = [{"trial_id": tid} for tid in trial_ids]

    rng = np.random.RandomState(0)
    data = rng.randn(2, 10000).astype(np.float32)
    info = mne.create_info(ch_names=["ch0", "ch1"], sfreq=sfreq)
    raw = mne.io.RawArray(data, info)
    raw.set_annotations(annotations)
    concat_ds = BaseConcatDataset([RawDataset(raw)])

    mapping = {"T0": 0, "T1": 1}
    with pytest.warns(UserWarning, match="are being dropped"):
        windows = create_windows_from_events(
            concat_ds=concat_ds,
            trial_start_offset_samples={"T0": 0, "T1": 0},
            trial_stop_offset_samples={"T0": 0, "T1": 0},
            window_size_samples=60,
            window_stride_samples=60,
            on_last_window="drop",
            mapping=mapping,
            accepted_bads_ratio=0.6,
        )

    metadata = windows.datasets[0].metadata
    t0_meta = metadata[metadata["target"] == 0]

    # The surviving T0 event is event index 2 (onset 5 s = sample 500).
    # Its extra has trial_id == 30.  Before the fix, trial_id == 10 was returned
    # because i_trials[0]=0 was mapped to orig_indices[0] (the dropped event).
    assert (t0_meta["trial_id"] == 30).all(), (
        f"Expected trial_id=30 for surviving T0 windows, got {t0_meta['trial_id'].tolist()}"
    )


@pytest.mark.parametrize("use_mne_epochs", [False, True])
def test_event_source_index_mapping_gap_and_canonical_order(use_mne_epochs):
    raws = [
        _make_annotated_raw(
            [7, 1, 4],
            [2, 2, 2],
            ["B", "A", "OMIT"],
            [30, 10, 20],
            ["b", "a", "omit"],
        )
        for _ in range(2)
    ]
    windows = _event_windows(
        raws,
        use_mne_epochs=use_mne_epochs,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
        mapping={"A": 7, "B": 9},
    )
    expected = _expected_event_metadata(
        window_numbers=[0, 1, 0, 1],
        source_rows=[0, 0, 2, 2],
        starts=[100, 200, 700, 800],
        stops=[200, 300, 800, 900],
        targets=[7, 7, 9, 9],
        trial_uids=[10, 10, 30, 30],
        phases=["a", "a", "b", "b"],
    )
    for ds in windows.datasets:
        _assert_event_metadata(ds.metadata, expected)
        if use_mne_epochs:
            np.testing.assert_array_equal(ds.windows.events[:, 2], expected["target"])


@pytest.mark.parametrize("drop_position", ["early", "middle"])
@pytest.mark.parametrize("use_mne_epochs", [False, True])
def test_event_source_index_scalar_short_drop(drop_position, use_mne_epochs):
    durations = [0.5, 2, 2] if drop_position == "early" else [2, 0.5, 2]
    raw = _make_annotated_raw(
        [1, 4, 7], durations, ["A", "B", "C"], [10, 20, 30], ["a", "b", "c"]
    )
    expected_values = {
        "early": {
            "source_rows": [1, 1, 2, 2],
            "starts": [400, 500, 700, 800],
            "targets": [8, 8, 9, 9],
            "trial_uids": [20, 20, 30, 30],
            "phases": ["b", "b", "c", "c"],
            "dropped": 0,
        },
        "middle": {
            "source_rows": [0, 0, 2, 2],
            "starts": [100, 200, 700, 800],
            "targets": [7, 7, 9, 9],
            "trial_uids": [10, 10, 30, 30],
            "phases": ["a", "a", "c", "c"],
            "dropped": 1,
        },
    }[drop_position]
    with pytest.warns(UserWarning, match=rf"Trials \[{expected_values['dropped']}\].*dropped"):
        windows = _event_windows(
            [raw],
            use_mne_epochs=use_mne_epochs,
            window_size_samples=100,
            window_stride_samples=100,
            on_last_window="drop",
            mapping={"A": 7, "B": 8, "C": 9},
            accepted_bads_ratio=1 / 3,
            on_missing="ignore",
        )
    expected = _expected_event_metadata(
        window_numbers=[0, 1, 0, 1],
        source_rows=expected_values["source_rows"],
        starts=expected_values["starts"],
        stops=[start + 100 for start in expected_values["starts"]],
        targets=expected_values["targets"],
        trial_uids=expected_values["trial_uids"],
        phases=expected_values["phases"],
    )
    actual = windows.datasets[0].metadata.reset_index(drop=True)
    # These assertions precede source-column access so RED proves the old remap bug.
    for column in (
        "target",
        "trial_uid",
        "phase",
        "i_start_in_trial",
        "i_stop_in_trial",
        "i_window_in_trial",
    ):
        np.testing.assert_array_equal(actual[column], expected[column])
    _assert_event_metadata(actual, expected)
    if use_mne_epochs:
        np.testing.assert_array_equal(
            windows.datasets[0].windows.events[:, 2], expected["target"]
        )


@pytest.mark.parametrize("use_mne_epochs", [False, True])
def test_event_source_index_per_event_short_drop(use_mne_epochs):
    raw = _make_annotated_raw(
        [1, 4, 7, 10],
        [0.5, 2, 2, 2],
        ["A", "B", "A", "B"],
        [10, 20, 30, 40],
        ["a0", "b0", "a1", "b1"],
    )
    with pytest.warns(UserWarning, match=r"Trials \[0\].*dropped"):
        windows = _event_windows(
            [raw],
            use_mne_epochs=use_mne_epochs,
            trial_start_offset_samples={"A": 0, "B": 0},
            trial_stop_offset_samples={"A": 0, "B": 0},
            window_size_samples=100,
            window_stride_samples={"A": 100, "B": 100},
            on_last_window="drop",
            mapping={"A": 7, "B": 9},
            accepted_bads_ratio=0.5,
        )
    expected = _expected_event_metadata(
        window_numbers=[0, 1, 0, 1, 0, 1],
        source_rows=[1, 1, 2, 2, 3, 3],
        starts=[400, 500, 700, 800, 1000, 1100],
        stops=[500, 600, 800, 900, 1100, 1200],
        targets=[9, 9, 7, 7, 9, 9],
        trial_uids=[20, 20, 30, 30, 40, 40],
        phases=["b0", "b0", "a1", "a1", "b1", "b1"],
    )
    _assert_event_metadata(windows.datasets[0].metadata, expected)
    if use_mne_epochs:
        np.testing.assert_array_equal(
            windows.datasets[0].windows.events[:, 2], expected["target"]
        )


@pytest.mark.parametrize("use_mne_epochs", [False, True])
def test_event_source_index_inferred_size_filter(use_mne_epochs):
    raw = _make_annotated_raw(
        [1, 4, 7], [2, 1, 2], ["A", "B", "C"], [10, 20, 30], ["a", "b", "c"]
    )
    with pytest.warns(UserWarning, match="different windows size 1"):
        windows = _event_windows(
            [raw],
            use_mne_epochs=use_mne_epochs,
            mapping={"A": 7, "B": 8, "C": 9},
            on_missing="ignore",
        )
    expected = _expected_event_metadata(
        window_numbers=[0, 0],
        source_rows=[0, 2],
        starts=[100, 700],
        stops=[300, 900],
        targets=[7, 9],
        trial_uids=[10, 30],
        phases=["a", "c"],
    )
    _assert_event_metadata(windows.datasets[0].metadata, expected)
    if use_mne_epochs:
        np.testing.assert_array_equal(
            windows.datasets[0].windows.events[:, 2], expected["target"]
        )


def test_event_source_index_nonzero_first_samp():
    direct_raw = _make_annotated_raw(
        [1], [1], ["T0"], [10], ["a"], first_samp=1000
    )
    mne_raw = direct_raw.copy()
    kwargs = dict(
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
        mapping={"T0": 7},
    )
    direct = _event_windows([direct_raw], use_mne_epochs=False, **kwargs)
    epochs = _event_windows([mne_raw], use_mne_epochs=True, **kwargs)
    direct_md = direct.datasets[0].metadata.reset_index(drop=True)
    epochs_md = epochs.datasets[0].metadata.reset_index(drop=True)
    np.testing.assert_array_equal(direct_md[["i_start_in_trial", "i_stop_in_trial"]], [[100, 200]])
    np.testing.assert_array_equal(epochs_md[["i_start_in_trial", "i_stop_in_trial"]], [[1100, 1200]])
    np.testing.assert_array_equal(epochs.datasets[0].windows.events[:, [0, 2]], [[1100, 7]])
    normalized = epochs_md.copy()
    normalized[["i_start_in_trial", "i_stop_in_trial"]] -= 1000
    pd.testing.assert_frame_equal(direct_md, normalized)
    assert pd.api.types.is_integer_dtype(direct_md["i_trial_in_dataset"])


def test_event_windows_mapping_shares_target_with_mne_epochs():
    # sleep staging merges stages 3 and 4 into one target, which mne.Epochs
    # refuses as a duplicated event_id value
    raw = _make_annotated_raw(
        [0, 1, 2, 3], [1, 1, 1, 1], ["W", "N3", "N4", "R"], [1, 2, 3, 4], ["a"] * 4
    )
    kwargs = dict(
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
        mapping={"W": 0, "N3": 1, "N4": 1, "R": 2},
        preload=True,
    )
    direct = _event_windows([raw.copy()], use_mne_epochs=False, **kwargs)
    epochs = _event_windows([raw.copy()], use_mne_epochs=True, **kwargs)
    windows = epochs.datasets[0].windows
    assert windows.event_id == {"W": 0, "N3": 1, "N4": 2, "R": 3}
    np.testing.assert_array_equal(windows.events[:, 2], [0, 1, 2, 3])
    np.testing.assert_array_equal(windows.metadata["target"], [0, 1, 1, 2])
    np.testing.assert_array_equal(
        direct.datasets[0].metadata["target"], windows.metadata["target"]
    )
    # Shared targets retain independently selectable annotation names.
    assert len(windows["N3"]) == len(windows["N4"]) == 1
    assert len(windows[["N3", "N4"]]) == 2


@pytest.mark.parametrize("use_mne_epochs", [False, True])
def test_event_source_index_reserved_extra(use_mne_epochs):
    raw = _make_annotated_raw(
        [1], [1], ["T0"], [10], ["a"], source_values=[999]
    )
    with pytest.warns(UserWarning, match="Dropping extra columns.*i_trial_in_dataset"):
        windows = _event_windows(
            [raw],
            use_mne_epochs=use_mne_epochs,
            window_size_samples=100,
            window_stride_samples=100,
            on_last_window="drop",
            mapping={"T0": 7},
        )
    expected = _expected_event_metadata(
        window_numbers=[0],
        source_rows=[0],
        starts=[100],
        stops=[200],
        targets=[7],
        trial_uids=[10],
        phases=["a"],
    )
    _assert_event_metadata(windows.datasets[0].metadata, expected)
    assert 999 not in windows.datasets[0].metadata["i_trial_in_dataset"].to_list()


@pytest.mark.parametrize("use_mne_epochs", [False, True])
def test_event_source_index_reserved_description(use_mne_epochs):
    raw = _make_annotated_raw([1], [1], ["T0"], [10], ["a"])
    windows = _event_windows(
        [raw],
        descriptions=[{"recording": 0, "i_trial_in_dataset": 999}],
        use_mne_epochs=use_mne_epochs,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
        mapping={"T0": 7},
    )
    stored_before = windows.datasets[0].metadata.copy(deep=True)
    np.testing.assert_array_equal(stored_before["i_trial_in_dataset"], [0])
    with pytest.raises(ValueError, match="reserved.*i_trial_in_dataset"):
        windows.get_metadata()
    pd.testing.assert_frame_equal(windows.datasets[0].metadata, stored_before)


@pytest.mark.parametrize("use_mne_epochs", [False, True])
def test_event_source_index_is_internal_in_representations(use_mne_epochs):
    raw = _make_annotated_raw([1], [1], ["T0"], [10], ["a"])
    windows = _event_windows(
        [raw],
        use_mne_epochs=use_mne_epochs,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
        mapping={"T0": 7},
    )
    assert "i_trial_in_dataset" in windows.datasets[0].metadata
    for rendered in (
        repr(windows.datasets[0]),
        windows.datasets[0]._repr_html_(),
        repr(windows),
        windows._repr_html_(),
    ):
        assert "i_trial_in_dataset" not in rendered


@pytest.mark.parametrize("parameter_style", ["scalar", "per_event"])
@pytest.mark.parametrize("use_mne_epochs", [False, True])
def test_event_all_short_raises_actionable_error(parameter_style, use_mne_epochs):
    raw = _make_annotated_raw(
        [1, 4], [0.2, 0.2], ["A", "B"], [10, 20], ["a", "b"]
    )
    kwargs = dict(
        window_size_samples=100,
        on_last_window="drop",
        mapping={"A": 7, "B": 9},
        accepted_bads_ratio=1.0,
    )
    if parameter_style == "scalar":
        kwargs["window_stride_samples"] = 100
    else:
        kwargs.update(
            trial_start_offset_samples={"A": 0, "B": 0},
            trial_stop_offset_samples={"A": 0, "B": 0},
            window_stride_samples={"A": 100, "B": 100},
        )
    with pytest.warns(UserWarning, match="are being dropped"):
        with pytest.raises(
            ValueError,
            match=r"all trials.*window_size_samples=100.*accepted_bads_ratio=1.0",
        ):
            _event_windows([raw], use_mne_epochs=use_mne_epochs, **kwargs)


def _make_small_eeg_windows_dataset(lazy_loadable_dataset):
    windows = create_fixed_length_windows(
        concat_ds=lazy_loadable_dataset,
        start_offset_samples=0,
        stop_offset_samples=200,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
        use_mne_epochs=False,
    )
    return windows.datasets[0]


def test_to_epochs_dataset_raises_when_targets_not_from_metadata(lazy_loadable_dataset):
    eeg_ds = _make_small_eeg_windows_dataset(lazy_loadable_dataset)
    eeg_ds.targets_from = "channels"

    with pytest.raises(
        ValueError,
        match="to_epochs_dataset only works if targets are obtained from metadata.",
    ):
        eeg_ds.to_epochs_dataset()


def test_to_epochs_dataset_raises_on_inconsistent_window_sizes(lazy_loadable_dataset):
    eeg_ds = _make_small_eeg_windows_dataset(lazy_loadable_dataset)
    bad_metadata = eeg_ds.metadata.copy()
    bad_metadata.loc[bad_metadata.index[0], "i_stop_in_trial"] += 1
    bad_eeg_ds = EEGWindowsDataset(
        raw=eeg_ds.raw,
        metadata=bad_metadata,
        description=eeg_ds.description,
        transform=eeg_ds.transform,
        targets_from=eeg_ds.targets_from,
        last_target_only=eeg_ds.last_target_only,
    )

    with pytest.raises(ValueError, match="Windows have inconsistent sizes."):
        bad_eeg_ds.to_epochs_dataset()


def test_to_epochs_dataset_raises_on_empty_windows(lazy_loadable_dataset):
    eeg_ds = _make_small_eeg_windows_dataset(lazy_loadable_dataset)
    empty_metadata = eeg_ds.metadata.iloc[0:0].copy()
    empty_eeg_ds = EEGWindowsDataset(
        raw=eeg_ds.raw,
        metadata=empty_metadata,
        description=eeg_ds.description,
        transform=eeg_ds.transform,
        targets_from=eeg_ds.targets_from,
        last_target_only=eeg_ds.last_target_only,
    )

    with pytest.raises(ValueError, match="No windows to convert."):
        empty_eeg_ds.to_epochs_dataset()


def test_to_epochs_dataset_is_consistent(lazy_loadable_dataset):
    eeg_ds = _make_small_eeg_windows_dataset(lazy_loadable_dataset)
    eeg_ds.raw_preproc_kwargs = [{"name": "dummy", "kwargs": {"a": 1}}]

    epochs_ds = eeg_ds.to_epochs_dataset()

    assert isinstance(epochs_ds, WindowsDataset)
    assert isinstance(epochs_ds.windows, mne.Epochs)
    assert len(epochs_ds) == len(eeg_ds)
    assert epochs_ds.targets_from == eeg_ds.targets_from
    assert epochs_ds.last_target_only == eeg_ds.last_target_only
    assert epochs_ds.transform is eeg_ds.transform
    assert epochs_ds.description.equals(eeg_ds.description)
    assert epochs_ds.windows.metadata is not None
    assert epochs_ds.windows.metadata.equals(eeg_ds.metadata)

    assert epochs_ds.raw_preproc_kwargs == eeg_ds.raw_preproc_kwargs

    for (x_eeg, y_eeg, crop_eeg), (x_epo, y_epo, crop_epo) in zip(eeg_ds, epochs_ds):
        np.testing.assert_allclose(x_epo, x_eeg)
        assert y_epo == y_eeg
        assert crop_epo == crop_eeg


def test_to_epochs_dataset_keeps_windows_in_bad_annotations():
    raw = mne.io.RawArray(
        np.arange(2000.0).reshape(2, 1000), mne.create_info(["C3", "C4"], 100.0, "eeg")
    )
    raw.set_annotations(mne.Annotations([2.0], [1.0], ["BAD_muscle"]))
    ds = BaseConcatDataset([RawDataset(raw, {"target": 0}, target_name="target")])
    windows = create_fixed_length_windows(
        ds,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
        use_mne_epochs=False,
    )

    epochs_ds = windows.to_epochs_dataset()

    assert len(epochs_ds) == len(windows)
    for i in range(len(windows)):
        np.testing.assert_array_equal(epochs_ds[i][0], windows[i][0])


@pytest.fixture(
    params=[
        pytest.param(
            (create_windows_from_events, {"trial_stop_offset_samples": 0}),
            id="events",
        ),
        pytest.param((create_fixed_length_windows, {}), id="fixed-length"),
    ]
)
def trailing_window_policy_case(request):
    data = np.zeros((2, 95), dtype=np.float32)
    raw = mne.io.RawArray(
        data,
        mne.create_info(["C3", "C4"], sfreq=100),
        verbose=False,
    )
    raw.set_annotations(mne.Annotations([0], [0.95], ["event"]))
    function, extra_kwargs = request.param
    kwargs = {
        "concat_ds": BaseConcatDataset([RawDataset(raw)]),
        "window_size_samples": 40,
        "window_stride_samples": 40,
        "use_mne_epochs": False,
        **extra_kwargs,
    }
    return function, kwargs


@pytest.mark.parametrize(
    "strategy, expected_starts, expected_stops",
    [
        pytest.param("drop", [0, 40], [40, 80], id="drop"),
        pytest.param("overlap", [0, 40, 55], [40, 80, 95], id="overlap"),
    ],
)
def test_on_last_window_overlap_drop(
    trailing_window_policy_case, strategy, expected_starts, expected_stops
):
    function, kwargs = trailing_window_policy_case
    dataset = function(**kwargs, on_last_window=strategy).datasets[0]
    assert dataset.metadata["i_start_in_trial"].tolist() == expected_starts
    assert dataset.metadata["i_stop_in_trial"].tolist() == expected_stops
    assert all(dataset[index][0].shape[-1] == 40 for index in range(len(dataset)))


@pytest.mark.parametrize("legacy", [False, True])
def test_drop_last_window_was_removed(trailing_window_policy_case, legacy):
    function, kwargs = trailing_window_policy_case
    with pytest.raises(TypeError, match="on_last_window"):
        function(**kwargs, drop_last_window=legacy)
    with pytest.raises(TypeError, match="on_last_window"):
        function(kwargs["concat_ds"], 0, None, 40, 20, legacy)


@pytest.mark.parametrize("invalid", ["keep", "invalid", True])
def test_on_last_window_rejects_unowned_values(
    trailing_window_policy_case, invalid
):
    function, kwargs = trailing_window_policy_case
    with pytest.raises(ValueError, match="on_last_window must be one of"):
        function(**kwargs, on_last_window=invalid)


@pytest.mark.parametrize(
    "function", [create_windows_from_events, create_fixed_length_windows]
)
def test_on_last_window_is_keyword_only(function):
    parameter = inspect.signature(function).parameters["on_last_window"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_event_windowing_default_remains_overlap(trailing_window_policy_case):
    function, kwargs = trailing_window_policy_case
    if function is create_fixed_length_windows:
        pytest.skip("Fixed-size plus stride retains its explicit-policy requirement.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        default = function(**kwargs)
    overlap = function(**kwargs, on_last_window="overlap")
    pd.testing.assert_frame_equal(
        default.datasets[0].metadata,
        overlap.datasets[0].metadata,
    )


def test_fixed_length_still_requires_explicit_policy(trailing_window_policy_case):
    function, kwargs = trailing_window_policy_case
    if function is create_windows_from_events:
        pytest.skip("Event windowing retains its historical overlap default.")
    with pytest.raises(ValueError, match="on_last_window must be set"):
        function(**kwargs)


def test_overlap_remains_incompatible_with_lazy_metadata(lazy_loadable_dataset):
    with pytest.raises(ValueError, match="lazy_metadata"):
        create_fixed_length_windows(
            concat_ds=lazy_loadable_dataset,
            window_size_samples=90,
            window_stride_samples=90,
            on_last_window="overlap",
            lazy_metadata=True,
        )


def test_lazy_metadata_numpy_and_negative_index(lazy_loadable_dataset):
    kwargs = dict(
        concat_ds=lazy_loadable_dataset,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
    )
    eager = create_fixed_length_windows(**kwargs, lazy_metadata=False).datasets[0]
    lazy = create_fixed_length_windows(**kwargs, lazy_metadata=True).datasets[0]
    for i in (np.int64(3), np.int32(1), -1, -len(eager)):
        assert lazy[i][2] == eager[i][2]
        assert (lazy[i][0] == eager[i][0]).all()
    with pytest.raises(IndexError):
        lazy[len(lazy)]
    with pytest.raises(IndexError):
        lazy[-len(lazy) - 1]


@pytest.mark.parametrize(
    "on_last_window, lazy_metadata, use_mne_epochs",
    [
        ("overlap", False, False),
        ("overlap", False, True),
        ("drop", False, False),
        ("drop", False, True),
        ("drop", True, False),
    ],
)
@pytest.mark.parametrize(
    "start_offset_samples, stop_offset_samples",
    [(0, 100), (400, 500), (950, None)],
)
def test_fixed_length_window_larger_than_offset_interval(
    start_offset_samples,
    stop_offset_samples,
    on_last_window,
    lazy_metadata,
    use_mne_epochs,
):
    # the window (200) fits into the recording (1000 samples) but not into the
    # 100 or 50 samples left between the two offsets
    info = mne.create_info(["C3", "C4"], sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((2, 1000)), info, verbose=False)
    concat_ds = BaseConcatDataset([RawDataset(raw, pd.Series({"subject": 1}))])
    with pytest.raises(ValueError, match="Window size 200 exceeds"):
        create_fixed_length_windows(
            concat_ds,
            start_offset_samples=start_offset_samples,
            stop_offset_samples=stop_offset_samples,
            window_size_samples=200,
            window_stride_samples=200,
            on_last_window=on_last_window,
            lazy_metadata=lazy_metadata,
            use_mne_epochs=use_mne_epochs,
        )


def _two_recordings_fixed_length_windows(**kwargs):
    info = mne.create_info(["C3", "C4"], sfreq=100.0, ch_types="eeg")
    concat_ds = BaseConcatDataset(
        [
            RawDataset(mne.io.RawArray(np.zeros((2, n_times)), info, verbose=False))
            for n_times in (1200, 1000)
        ]
    )
    return create_fixed_length_windows(
        concat_ds,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="drop",
        **kwargs,
    )


@pytest.mark.parametrize(
    "start_offset_samples, stop_offset_samples, lazy_metadata, use_mne_epochs, match",
    [
        (-1, None, False, False, r"start_offset_samples \(-1\) .* at least 0 "),
        (-1, None, True, False, r"start_offset_samples \(-1\) .* at least 0 "),
        # inside the first recording (1200 samples), outside the second one
        (0, 1001, False, False, r"stop_offset_samples \(1001\) .* \(1000 samples\)"),
        (0, 1001, True, False, r"stop_offset_samples \(1001\) .* \(1000 samples\)"),
        (0, 1001, False, True, r"stop_offset_samples \(1001\) .* \(1000 samples\)"),
    ],
)
def test_fixed_length_offsets_outside_recording(
    start_offset_samples, stop_offset_samples, lazy_metadata, use_mne_epochs, match
):
    with pytest.raises(ValueError, match=match):
        _two_recordings_fixed_length_windows(
            start_offset_samples=start_offset_samples,
            stop_offset_samples=stop_offset_samples,
            lazy_metadata=lazy_metadata,
            use_mne_epochs=use_mne_epochs,
        )


def test_fixed_length_start_before_recording_mne_epochs():
    # mne.Epochs keeps dropping the windows that start before the recording
    windows = _two_recordings_fixed_length_windows(
        start_offset_samples=-1, use_mne_epochs=True
    )
    starts = windows.get_metadata()["i_start_in_trial"].tolist()
    assert starts == [*range(99, 1100, 100), *range(99, 900, 100)]


def test_windows_from_events_infer_mapping_n_jobs(tmpdir_factory):
    # every recording sees a different subset of the event types
    descriptions = [5 * ["T0", "T1"], 5 * ["T1", "T2"], 10 * ["T2"]]
    concat_ds = BaseConcatDataset(
        [
            RawDataset(
                _get_raw(tmpdir_factory, description),
                description=pd.Series({"file_id": i}),
            )
            for i, description in enumerate(descriptions)
        ]
    )
    expected = [5 * [0, 1], 5 * [1, 2], 10 * [2]]
    for n_jobs in [1, 2]:
        windows = create_windows_from_events(
            concat_ds=concat_ds,
            trial_start_offset_samples=0,
            trial_stop_offset_samples=0,
            window_size_samples=100,
            window_stride_samples=100,
            on_last_window="overlap",
            n_jobs=n_jobs,
        )
        for ds, targets in zip(windows.datasets, expected):
            np.testing.assert_array_equal(ds.metadata["target"], targets)


@pytest.mark.parametrize("use_mne_epochs", [False, True])
@pytest.mark.parametrize("preload", [False, True])
@pytest.mark.parametrize("per_event_stride", [False, True])
def test_event_aliases_preserve_targets(use_mne_epochs, preload, per_event_stride):
    raw = mne.io.RawArray(
        np.zeros((1, 600)), mne.create_info(["Cz"], 100, "eeg"), verbose=False
    )
    raw.set_annotations(mne.Annotations([0, 2, 4], [2, 2, 2], ["N3", "N4", "REM"]))
    mapping = {"N3": 3, "N4": 3, "REM": 4}
    windows = create_windows_from_events(
        BaseConcatDataset([RawDataset(raw)]),
        mapping=mapping,
        window_size_samples=100,
        window_stride_samples=(
            {"N3": 100, "N4": 200, "REM": 100} if per_event_stride else 100
        ),
        use_mne_epochs=use_mne_epochs,
        preload=preload,
        on_last_window="drop",
    )
    expected = [3, 3, 3, 4, 4] if per_event_stride else [3, 3, 3, 3, 4, 4]
    assert [windows[i][1] for i in range(len(windows))] == expected
    assert mapping == {"N3": 3, "N4": 3, "REM": 4}
    if use_mne_epochs:
        epochs = windows.datasets[0].windows
        assert len(set(epochs.event_id.values())) == 3
        assert len(epochs["N3"]) == len(epochs["REM"]) == 2
        assert len(epochs["N4"]) == (1 if per_event_stride else 2)


def _annotated_concat_ds(onsets, durations, descriptions, n_times=1000, sfreq=100.0):
    info = mne.create_info(["C3", "C4"], sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((2, n_times)), info, verbose=False)
    raw.set_annotations(mne.Annotations(onsets, durations, descriptions))
    return BaseConcatDataset([RawDataset(raw, pd.Series({"subject": 1}))])


def test_windows_from_events_window_before_recording_start():
    kwargs = dict(
        trial_start_offset_samples=-40,
        trial_stop_offset_samples=0,
        window_size_samples=100,
        window_stride_samples=100,
        on_last_window="overlap",
    )
    concat_ds = _annotated_concat_ds([0.1, 5.0], [1.0, 1.0], ["a", "a"])
    with pytest.raises(ValueError, match='"trial_start_offset_samples" too small'):
        create_windows_from_events(concat_ds, use_mne_epochs=False, **kwargs)
    # mne.Epochs keeps dropping the windows that start before the recording
    windows = create_windows_from_events(concat_ds, use_mne_epochs=True, **kwargs)
    assert len(windows) > 0
    assert windows.get_metadata()["i_start_in_trial"].min() >= 0


def test_windows_from_events_checks_stop_of_every_trial():
    # the first trial (stop 1000) runs past the end with the offset, the last
    # one (stop 400) does not
    concat_ds = _annotated_concat_ds([1.0, 3.0], [9.0, 1.0], ["a", "a"])
    with pytest.raises(ValueError, match=r"Stop of trial 0 \(1000\)"):
        create_windows_from_events(
            concat_ds,
            trial_start_offset_samples=0,
            trial_stop_offset_samples=50,
            window_size_samples=100,
            window_stride_samples=100,
            on_last_window="overlap",
            on_overlapping_events="ignore",
        )


def test_windows_from_events_dict_stop_offset_uses_own_event_type():
    # "a" has a large stop offset but ends early; the last trial is "b" and
    # stays inside the recording with its own offset of 0
    concat_ds = _annotated_concat_ds([1.0, 8.0], [1.0, 1.0], ["a", "b"])
    windows = create_windows_from_events(
        concat_ds,
        trial_start_offset_samples={"a": 0, "b": 0},
        trial_stop_offset_samples={"a": 200, "b": 0},
        window_size_samples=100,
        window_stride_samples={"a": 100, "b": 100},
        on_last_window="overlap",
        mapping={"a": 0, "b": 1},
    )
    assert [y for _, y, _ in windows] == [0, 0, 0, 1]
    with pytest.raises(ValueError, match=r"Stop of trial 0 \(200\)"):
        create_windows_from_events(
            _annotated_concat_ds([1.0, 3.0], [1.0, 1.0], ["a", "b"], n_times=350),
            trial_start_offset_samples={"a": 0, "b": 0},
            trial_stop_offset_samples={"a": 200, "b": 0},
            window_size_samples=100,
            window_stride_samples={"a": 100, "b": 100},
            on_last_window="overlap",
            mapping={"a": 0, "b": 1},
        )


@pytest.mark.parametrize("last_target_only", [False, True])
@pytest.mark.parametrize("picks", [None, ["target", "C3"]])
def test_fixed_length_channel_targets_survive_saving(
    tmp_path, picks, last_target_only
):
    # C3 holds the signal and "target" the targets; picks select the Epochs backend.
    data = np.arange(24.0).reshape(2, 12)
    info = mne.create_info(["C3", "target"], 100, ["eeg", "misc"])
    windows = create_fixed_length_windows(
        BaseConcatDataset([RawDataset(mne.io.RawArray(data, info, verbose=False))]),
        window_size_samples=4,
        picks=picks,
        targets_from="channels",
        last_target_only=last_target_only,
    )
    windows.save(tmp_path)
    loaded = load_concat_dataset(tmp_path, preload=False)
    # Older stores recorded the target settings in the windower entry only.
    path = tmp_path / "0" / "window_kwargs.json"
    history = json.loads(path.read_text())
    path.write_text(json.dumps([e for e in history if not e[0].endswith("Dataset")]))
    for dataset in (windows, loaded, load_concat_dataset(tmp_path, preload=False)):
        x, y, _ = dataset[1]
        # The second window (samples 4 to 8) without its target channel, (1, 4).
        np.testing.assert_array_equal(x, data[:1, 4:8])
        expected_y = data[1:, 7] if last_target_only else data[1:, 4:8]
        np.testing.assert_array_equal(y, expected_y)


def test_target_channels_windower_picks_by_channel_kind():
    # An EEG channel named "misc" next to the misc-typed target channel: the name
    # must not be read as the channel type.
    info = mne.create_info(["misc", "target"], 10, ["eeg", "misc"])
    data = np.vstack([np.arange(40.0), np.full(40, np.nan)])
    data[1, 9::10] = [1.0, 2.0, 3.0, 4.0]
    concat = BaseConcatDataset([RawDataset(mne.io.RawArray(data, info, verbose=False))])
    windows = create_windows_from_target_channels(concat, window_size_samples=5)
    x, y, _ = windows[0]
    np.testing.assert_array_equal(x, [data[0, 5:10]])
    np.testing.assert_array_equal(y, [1.0])


@pytest.mark.parametrize(
    "size, match",
    [
        (None, "must be an int, got None"),
        (50.0, "must be an int"),
        (True, "must be an int"),
        (0, "must be > 0"),
        (-10, "must be > 0"),
    ],
)
def test_target_channels_windower_rejects_invalid_window_size(
    dataset_target_time_series, size, match
):
    concat = dataset_target_time_series[0]
    with pytest.raises(ValueError, match=f"window_size_samples {match}"):
        create_windows_from_target_channels(concat, window_size_samples=size)


@pytest.mark.parametrize(
    "types, kwargs",
    [
        # picks drops the target channel before the Epochs are made
        (["eeg", "misc"], dict(picks="eeg")),
        # raw-backed windows take no picks: the recording has no target channel
        (["eeg", "eeg"], dict(use_mne_epochs=False)),
    ],
    ids=["epochs", "raw"],
)
def test_channel_targets_require_a_misc_channel(tmp_path, types, kwargs):
    info = mne.create_info(["Cz", "target"], 100, types)
    raw = mne.io.RawArray(np.zeros((2, 20)), info, verbose=False)
    concat = BaseConcatDataset([RawDataset(raw, {"label": 1}, target_name="label")])
    kwargs = dict(window_size_samples=10, **kwargs)
    with pytest.raises(ValueError, match="misc channel"):
        create_fixed_length_windows(concat, targets_from="channels", **kwargs)
    # A store saved without the misc channel whose history asks for channel targets.
    create_fixed_length_windows(concat, **kwargs).save(tmp_path)
    path = tmp_path / "0" / "window_kwargs.json"
    (name, settings), *_ = json.loads(path.read_text())
    path.write_text(json.dumps([[name, {**settings, "targets_from": "channels"}]]))
    with pytest.raises(ValueError, match="misc channel"):
        load_concat_dataset(tmp_path, preload=False)


@pytest.mark.parametrize("use_mne_epochs", [True, False])
def test_channel_targets_raise_after_preprocessing_drops_misc(use_mne_epochs):
    info = mne.create_info(["C3", "target"], 100, ["eeg", "misc"])
    raw = mne.io.RawArray(np.zeros((2, 20)), info, verbose=False)
    windows = create_fixed_length_windows(
        BaseConcatDataset([RawDataset(raw)]),
        window_size_samples=5,
        targets_from="channels",
        use_mne_epochs=use_mne_epochs,
    )
    preprocess(windows, [Preprocessor("pick", picks="eeg", apply_on_array=False)])
    with pytest.raises(ValueError, match="misc"):
        _ = windows[0]


def _short_trials_dataset(durations, names):
    raw = mne.io.RawArray(np.zeros((2, 1000)), mne.create_info(2, 100.0, "eeg"))
    raw.set_annotations(mne.Annotations([1.0, 3.0, 5.0, 7.0], durations, names))
    return BaseConcatDataset([RawDataset(raw, target_name=None)])


@pytest.mark.parametrize("per_event", [False, True])
@pytest.mark.parametrize("use_mne_epochs", [False, True])
def test_accepted_bads_ratio_counts_all_trials(per_event, use_mne_epochs):
    """Both T0 trials are too short: half of the trials, all of their type."""
    ds = _short_trials_dataset([0.2, 1.0, 0.2, 1.0], ["T0", "T1", "T0", "T1"])
    offset = {"T0": 0, "T1": 0} if per_event else 0
    kwargs = dict(
        trial_start_offset_samples=offset,
        trial_stop_offset_samples=offset,
        window_size_samples=50,
        window_stride_samples=50,
        mapping={"T0": 0, "T1": 1},
        use_mne_epochs=use_mne_epochs,
        on_last_window="drop",
    )
    with pytest.warns(UserWarning, match=r"All trials of \['T0'\] were dropped"):
        windows = create_windows_from_events(ds, accepted_bads_ratio=0.5, **kwargs)
    metadata = windows.get_metadata()
    assert metadata["target"].tolist() == [1, 1, 1, 1]
    assert metadata["i_trial_in_dataset"].tolist() == [1, 1, 3, 3]
    assert len(windows) == 4 and windows[0][0].shape == (2, 50)
    with pytest.raises(ValueError, match=r"too many trials \(50.0%\)"):
        create_windows_from_events(ds, accepted_bads_ratio=0.4, **kwargs)
