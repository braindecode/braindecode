# Authors: Lukas Gemein <l.gemein@gmail.com>
#
# License: BSD-3

import warnings

import numpy as np
import pytest

from braindecode.datasets.xy import create_from_X_y


def test_crops_data_loader_explicit():

    X = np.arange(0, 15)
    y = [0]

    n_time_in = 10
    n_time_out = 4
    sfreq = 100

    expected_crops = [np.arange(0, 10), np.arange(4, 14), np.arange(5, 15)]

    dataset = create_from_X_y(
        X[None, None],
        y,
        sfreq=sfreq,
        window_size_samples=n_time_in,
        window_stride_samples=n_time_out,
        drop_last_window=False,
    )

    Xs, ys, i_s = zip(*list(dataset))

    assert len(Xs) == len(ys) == 3

    for actual, expected in zip(Xs, expected_crops):
        np.testing.assert_array_equal(actual.squeeze(), expected)


@pytest.mark.parametrize("drop_last_window", [False, True])
def test_create_from_X_y_does_not_warn_about_drop_last_window(drop_last_window):
    """``drop_last_window`` is a required argument of create_from_X_y, so the
    deprecation of the windowers' own ``drop_last_window`` must not reach its
    callers; the last window is placed as before."""
    X = np.arange(0, 15)[None, None]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*drop_last_window.*")
        dataset = create_from_X_y(
            X,
            [0],
            sfreq=100,
            window_size_samples=10,
            window_stride_samples=4,
            drop_last_window=drop_last_window,
        )
    assert len(dataset) == (2 if drop_last_window else 3)


def test_list_of_trials_without_ch_names():
    X = [np.zeros((3, 20)), np.zeros((3, 20))]

    dataset = create_from_X_y(X, [0, 1], sfreq=100, drop_last_window=False)

    assert dataset.datasets[0].raw.ch_names == ["0", "1", "2"]
    assert len(dataset) == 2


def test_ch_names_as_array():
    """``ch_names`` accepts NumPy arrays, iterators, and ints, while rejecting str."""
    X = np.zeros((2, 3, 20))

    dataset = create_from_X_y(
        X,
        [0, 1],
        sfreq=100,
        drop_last_window=False,
        ch_names=np.array(["C3", "Cz", "C4"]),
    )
    assert dataset.datasets[0].raw.ch_names == ["C3", "Cz", "C4"]

    dataset_gen = create_from_X_y(
        X,
        [0, 1],
        sfreq=100,
        drop_last_window=False,
        ch_names=(f"C{i}" for i in range(3)),
    )
    assert dataset_gen.datasets[1].raw.ch_names == ["C0", "C1", "C2"]

    dataset_int = create_from_X_y(
        X, [0, 1], sfreq=100, drop_last_window=False, ch_names=3
    )
    assert len(dataset_int.datasets[0].raw.ch_names) == 3

    with pytest.raises(TypeError):
        create_from_X_y(
            X, [0, 1], sfreq=100, drop_last_window=False, ch_names="EEG"
        )


@pytest.mark.parametrize("n_targets", [1, 3])
def test_mismatched_number_of_trials_and_targets(n_targets):
    """Each trial needs one target: no trial or target is dropped silently."""
    with pytest.raises(ValueError, match="2 trials and .* targets"):
        create_from_X_y(
            np.zeros((2, 3, 20)), [0] * n_targets, sfreq=100, drop_last_window=False
        )
