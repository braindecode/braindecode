# Authors: Lukas Gemein <l.gemein@gmail.com>
#
# License: BSD-3


import warnings

import mne
import numpy as np
import pytest

from braindecode.datasets import BaseConcatDataset, RawDataset
from braindecode.datasets.mne import create_from_mne_epochs, create_from_mne_raw
from braindecode.preprocessing import create_windows_from_events


def test_create_from_single_raw():
    n_channels = 50
    n_times = 500
    sfreq = 100

    rng = np.random.RandomState(34834)
    data = rng.rand(n_channels, n_times)
    ch_names = [f"ch{i}" for i in range(n_channels)]
    ch_types = ["eeg"] * n_channels
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data, info)

    n_anns = 10
    inds = np.linspace(0, n_times, n_anns, endpoint=False).astype(int)
    onsets = raw.times[inds]
    durations = np.ones(n_anns) * 0.2
    descriptions = ["test_trial"] * len(durations)
    anns = mne.Annotations(onsets, durations, descriptions)
    raw = raw.set_annotations(anns)

    windows = create_from_mne_raw([raw], 0, 0, 5, 2, False)

    # windows per trial: 0-5,2-7,4-9,6-11,...,14-19,15-20
    assert len(windows) == 9 * n_anns
    for i_w, (x, y, (i_w_in_t, i_start, i_stop)) in enumerate(windows):
        assert i_w_in_t == i_w % 9
        i_t = i_w // 9
        assert i_start == inds[i_t] + i_w_in_t * 2 - (i_w_in_t == 8)
        assert i_stop == inds[i_t] + i_w_in_t * 2 - (i_w_in_t == 8) + 5
        np.testing.assert_allclose(x, data[:, i_start:i_stop], atol=1e-5, rtol=1e-5)


def test_create_from_mne_raw_does_not_warn_about_drop_last_window():
    """``drop_last_window`` is a required argument of create_from_mne_raw: the
    windowers' deprecation of their own ``drop_last_window`` must not reach its
    callers."""
    rng = np.random.RandomState(42)
    info = mne.create_info(ch_names=["0", "1"], sfreq=50, ch_types="eeg")
    raw = mne.io.RawArray(data=rng.randn(2, 1000), info=info, verbose="error")
    raw.set_annotations(mne.Annotations([2, 5, 9], [1, 1, 1], ["a", "b", "c"]))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*drop_last_window.*")
        windows = create_from_mne_raw([raw], 0, 0, 5, 2, False)
    expected = create_windows_from_events(
        BaseConcatDataset([RawDataset(raw)]), 0, 0, 5, 2, on_last_window="overlap"
    )
    assert len(windows) == len(expected) > 3


def test_create_from_two_raws_with_varying_trial_lengths():
    n_channels = 50
    n_times = 500
    sfreq = 100
    rng = np.random.RandomState(34834)
    raws = []
    datas = []
    for i_raw in range(2):
        data = rng.rand(n_channels, n_times)
        ch_names = [f"ch{i}" for i in range(n_channels)]
        ch_types = ["eeg"] * n_channels
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
        raw = mne.io.RawArray(data, info)

        n_anns = 10
        inds = np.linspace(0, n_times, n_anns, endpoint=False).astype(int)
        onsets = raw.times[inds]
        if i_raw == 0:
            trial_dur = 0.2  # in sec
        else:
            trial_dur = 0.1
        durations = np.ones(n_anns) * trial_dur
        descriptions = ["test_trial"] * len(durations)
        anns = mne.Annotations(onsets, durations, descriptions)
        raw = raw.set_annotations(anns)
        raws.append(raw)
        datas.append(data)

    windows = create_from_mne_raw(raws, 0, 0, 5, 2, False)

    # windows per trial: 0-5,2-7,4-9,6-11,...,14-19,15-20
    # and then: 0-5,2-7,4-9,5-10
    assert len(windows) == 9 * n_anns + 4 * n_anns
    for i_w, (x, y, (i_w_in_t, i_start, i_stop)) in enumerate(windows):
        if i_w < 9 * n_anns:
            assert i_w_in_t == i_w % 9
            i_t = i_w // 9
            assert i_start == inds[i_t] + i_w_in_t * 2 - (i_w_in_t == 8)
            assert i_stop == inds[i_t] + i_w_in_t * 2 - (i_w_in_t == 8) + 5
            np.testing.assert_allclose(
                x, datas[0][:, i_start:i_stop], atol=1e-5, rtol=1e-5
            )
        else:
            assert i_w_in_t == (i_w - n_anns * 9) % 4
            i_t = (i_w - n_anns * 9) // 4
            assert i_start == inds[i_t] + i_w_in_t * 2 - (i_w_in_t == 3)
            assert i_stop == inds[i_t] + i_w_in_t * 2 - (i_w_in_t == 3) + 5


def test_create_from_mne_epochs():
    n_channels = 50
    n_times = 500
    sfreq = 100
    rng = np.random.RandomState(34834)
    all_epochs = []
    datas = []
    for i_raw in range(2):
        data = rng.rand(n_channels, n_times)
        ch_names = [f"ch{i}" for i in range(n_channels)]
        ch_types = ["eeg"] * n_channels
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
        raw = mne.io.RawArray(data, info)

        n_anns = 10
        inds = np.linspace(0, n_times, n_anns, endpoint=False).astype(int)
        onsets = raw.times[inds]
        if i_raw == 0:
            trial_dur = 0.2  # in sec
        else:
            trial_dur = 0.1
        durations = np.ones(n_anns) * trial_dur
        descriptions = ["test_trial"] * len(durations)
        anns = mne.Annotations(onsets, durations, descriptions)
        raw = raw.set_annotations(anns)
        events, event_id = mne.events_from_annotations(
            raw,
        )
        epochs = mne.Epochs(
            raw,
            events,
            event_id=event_id,
            preload=True,
            baseline=None,
            tmin=0,
            tmax=trial_dur - 1e-2,
        )
        all_epochs.append(epochs)
        datas.append(data)

    windows = create_from_mne_epochs(
        all_epochs,
        window_size_samples=5,
        window_stride_samples=2,
        drop_last_window=False,
    )

    # windows per trial: 0-5,2-7,4-9,6-11,...,14-19,15-20
    # and then: 0-5,2-7,4-9,5-10
    assert len(windows) == 9 * n_anns + 4 * n_anns
    for i_w, (x, y, (i_w_in_t, i_start, i_stop)) in enumerate(windows):
        if i_w < 9 * n_anns:
            assert i_w_in_t == i_w % 9
            i_t = i_w // 9
            assert i_start == inds[i_t] + i_w_in_t * 2 - (i_w_in_t == 8)
            assert i_stop == inds[i_t] + i_w_in_t * 2 - (i_w_in_t == 8) + 5
            np.testing.assert_allclose(
                x, datas[0][:, i_start:i_stop], atol=1e-5, rtol=1e-5
            )
        else:
            assert i_w_in_t == (i_w - n_anns * 9) % 4
            i_t = (i_w - n_anns * 9) // 4
            assert i_start == inds[i_t] + i_w_in_t * 2 - (i_w_in_t == 3)
            assert i_stop == inds[i_t] + i_w_in_t * 2 - (i_w_in_t == 3) + 5


@pytest.fixture
def epochs_for_params():
    """Create a 4-channel, 2-trial EpochsArray for parameter tests."""
    sfreq = 100
    n_channels = 4
    n_times = 100
    info = mne.create_info(
        [f"ch{i}" for i in range(n_channels)], sfreq=sfreq, ch_types="eeg"
    )
    data = np.random.randn(2, n_channels, n_times)
    events = np.array([[0, 0, 1], [100, 0, 2]])
    return mne.EpochsArray(data, info, events=events, tmin=0, baseline=None)


def test_create_from_mne_epochs_all_params(epochs_for_params):
    """Test mapping, preload, picks, drop_bad_windows, and descriptions together."""
    windows_ds = create_from_mne_epochs(
        [epochs_for_params],
        window_size_samples=50,
        window_stride_samples=50,
        drop_last_window=True,
        mapping={1: 0, 2: 1},
        preload=True,
        picks=[0, 1],
        drop_bad_windows=False,
        descriptions=[{"subject": 1}],
    )
    ds = windows_ds.datasets[0]
    targets = [d.windows.metadata["target"].iloc[0] for d in windows_ds.datasets]
    assert set(targets) == {0, 1}
    assert ds.windows.preload is True
    assert ds.windows.get_data().shape[1] == 2
    assert len(windows_ds.datasets) == 2
    assert ds.description["subject"] == 1


@pytest.mark.parametrize(
    "mapping, expected_targets",
    [
        (None, [1, 2]),
        ({1: 0, 2: 1}, [0, 1]),
        ({"1": 0, "2": 1}, [0, 1]),
    ],
)
def test_create_from_mne_epochs_mapping(epochs_for_params, mapping, expected_targets):
    """Test that mapping correctly remaps event codes, or preserves them if None."""
    windows_ds = create_from_mne_epochs(
        [epochs_for_params],
        window_size_samples=50,
        window_stride_samples=50,
        drop_last_window=True,
        mapping=mapping,
    )
    targets = [ds.windows.metadata["target"].iloc[0] for ds in windows_ds.datasets]
    assert set(targets) == set(expected_targets)


def test_create_from_mne_epochs_mapping_by_event_name(epochs_for_params):
    """Mapping keys can be event names, as in create_from_mne_raw."""
    epochs = mne.EpochsArray(
        epochs_for_params.get_data(),
        epochs_for_params.info,
        events=epochs_for_params.events,
        event_id={"left": 1, "right": 2},
        baseline=None,
    )
    windows_ds = create_from_mne_epochs(
        [epochs],
        window_size_samples=50,
        window_stride_samples=50,
        drop_last_window=True,
        mapping={"left": 0, "right": 1},
    )
    targets = [ds.windows.metadata["target"].iloc[0] for ds in windows_ds.datasets]
    assert targets == [0, 1]


def test_create_from_mne_epochs_descriptions_length_mismatch(epochs_for_params):
    """Test that mismatched descriptions length raises ValueError."""
    with pytest.raises(ValueError, match="has to match"):
        create_from_mne_epochs(
            [epochs_for_params],
            window_size_samples=50,
            window_stride_samples=50,
            drop_last_window=True,
            descriptions=[{"subject": 1}, {"subject": 2}],
        )


@pytest.mark.parametrize("window_size_samples", [101, np.uint16(101)])
@pytest.mark.parametrize("drop_last_window", [True, False])
def test_create_from_mne_epochs_rejects_window_longer_than_epoch(
    epochs_for_params, drop_last_window, window_size_samples
):
    longer = mne.EpochsArray(
        np.zeros((1, 4, 120)), epochs_for_params.info, tmin=0, baseline=None
    )
    match = r"window_size_samples \(101\).*list_of_epochs\[1\] \(100\)"
    with pytest.raises(ValueError, match=match):
        create_from_mne_epochs(
            [longer, epochs_for_params],
            window_size_samples=window_size_samples,
            window_stride_samples=50,
            drop_last_window=drop_last_window,
        )


@pytest.mark.parametrize("size, stride", [(None, None), (50, {"a": 10})])
def test_create_from_mne_epochs_rejects_non_int_window(epochs_for_params, size, stride):
    with pytest.raises(ValueError, match="int window_size_samples and window_stride"):
        create_from_mne_epochs(
            [epochs_for_params],
            window_size_samples=size,
            window_stride_samples=stride,
            drop_last_window=False,
        )


@pytest.mark.parametrize("tmin", [-0.21, -0.2, 0.0, 0.13, 0.29])
def test_create_from_mne_epochs_window_starts_match_the_recording(tmin):
    # Each sample holds its own index, so a window's first value is its start.
    info = mne.create_info(["ramp"], sfreq=100, ch_types="eeg")
    raw = mne.io.RawArray(np.arange(3000.0)[None], info, verbose=False)
    events = np.array([[1000, 0, 1], [2000, 0, 2]])
    epochs = mne.Epochs(
        raw,
        events,
        tmin=tmin,
        tmax=tmin + 0.99,
        baseline=None,
        preload=True,
        verbose=False,
    )
    windows = create_from_mne_epochs(
        [epochs],
        window_size_samples=50,
        window_stride_samples=25,
        drop_last_window=True,
    )
    metadata = windows.get_metadata()
    first = [windows[i][0][0, 0] for i in range(len(windows))]
    np.testing.assert_array_equal(metadata["i_start_in_trial"], first)
    np.testing.assert_array_equal(metadata["i_stop_in_trial"], np.add(first, 50))


def test_create_from_mne_epochs_with_rejected_epochs():
    """Targets and data stay aligned when some epochs are rejected lazily."""
    sfreq = 100
    n_channels = 4
    rng = np.random.RandomState(0)
    data = rng.randn(n_channels, 1000) * 1e-6
    data[:, 350:360] = 1.0  # artifact inside the second epoch only
    info = mne.create_info(
        [f"ch{i}" for i in range(n_channels)], sfreq=sfreq, ch_types="eeg"
    )
    raw = mne.io.RawArray(data, info)
    events = np.array([[100, 0, 1], [300, 0, 2], [500, 0, 3], [700, 0, 4]])
    epochs = mne.Epochs(
        raw,
        events,
        tmin=0,
        tmax=0.99,
        baseline=None,
        reject=dict(eeg=1e-3),
        preload=False,
    )
    windows_ds = create_from_mne_epochs(
        [epochs],
        window_size_samples=100,
        window_stride_samples=100,
        drop_last_window=False,
    )
    assert len(windows_ds.datasets) == 3
    for ds, (onset, _, code) in zip(windows_ds.datasets, events[[0, 2, 3]]):
        x, y, (_, i_start, _) = ds[0]
        assert y == code
        assert i_start == onset
        np.testing.assert_allclose(x, data[:, onset : onset + 100], atol=1e-10)
    # the user's epochs object is not modified
    assert len(epochs.events) == 4
