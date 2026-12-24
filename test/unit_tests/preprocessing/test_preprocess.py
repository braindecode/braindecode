# Authors: Hubert Banville <hubert.jbanville@gmail.com>
#          Lukas Gemein <l.gemein@gmail.com>
#          sixty-66 <puzhexin@foxmail.com>
#
# License: BSD-3

import copy
import os
import platform
import warnings
from functools import partial
from glob import glob

import mne
import numpy as np
import pandas as pd
import pytest
from numpy import multiply

from braindecode.datasets import BaseConcatDataset, MOABBDataset, RawDataset
from braindecode.datautil.serialization import load_concat_dataset
from braindecode.preprocessing.preprocess import (
    Preprocessor,
    _replace_inplace,
    _set_preproc_kwargs,
    exponential_moving_demean,
    exponential_moving_standardize,
    filterbank,
    preprocess,
)
from braindecode.preprocessing.util import preprocessor_dict
from braindecode.preprocessing.windowers import (
    create_fixed_length_windows,
    create_windows_from_events,
)


# The tests modify the datasets in place, so each test gets a deep copy of
# objects built once per module. Building them in a module fixture, not at
# import, keeps them out of every xdist worker that collects this file without
# running it, and frees them when the module's tests are done.
@pytest.fixture(scope="module")
def _datasets():
    # Keep two 80 s runs (one per session): preserves all 4 motor-imagery
    # classes in each run, multi-recording parallel dispatch, >10 s crops, and
    # 22 EEG + 3 EOG + 1 stim channels without copying 241 MB per test.
    raw_ds = MOABBDataset(dataset_name="BNCI2014_001", subject_ids=[1])
    raw_ds = raw_ds.split([[0, 6]])["0"]
    for ds in raw_ds.datasets:
        ds.raw.crop(tmax=80, include_tmax=False)
    windows_ds = create_fixed_length_windows(
        raw_ds,
        start_offset_samples=100,
        stop_offset_samples=None,
        window_size_samples=1000,
        window_stride_samples=1000,
        on_last_window="drop",
        mapping=None,
        preload=True,
    )
    mne_windows_ds = create_windows_from_events(
        raw_ds,
        preload=True,
        use_mne_epochs=True,
    )
    return raw_ds, windows_ds, mne_windows_ds


@pytest.fixture
def base_concat_ds(_datasets):
    return copy.deepcopy(_datasets[0])


@pytest.fixture
def windows_concat_ds(_datasets):
    return copy.deepcopy(_datasets[1])


@pytest.fixture
def mne_windows_concat_ds(_datasets):
    return copy.deepcopy(_datasets[2])


def modify_windows_object(epochs, factor=1):
    epochs._data *= factor


def test_not_list():
    with pytest.raises(AssertionError):
        preprocess(None, {"test": 1})


def test_no_raw_or_epochs():
    class EmptyDataset(object):
        def __init__(self):
            self.datasets = [1, 2, 3]

    ds = EmptyDataset()
    with pytest.raises(AssertionError):
        preprocess(ds, ["dummy", "dummy"])


def test_method_not_available(base_concat_ds):
    preprocessors = [
        Preprocessor(
            "this_method_is_not_real",
        )
    ]
    with pytest.raises(AttributeError):
        preprocess(base_concat_ds, preprocessors)


def test_preprocess_raw_str(base_concat_ds):
    preprocessors = [Preprocessor("crop", tmax=10, include_tmax=False)]
    preprocess(base_concat_ds, preprocessors)
    assert len(base_concat_ds.datasets[0].raw.times) == 2500
    assert all(
        ds.raw_preproc_kwargs
        == [
            {
                "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
                "fn": "crop",
                "kwargs": {"tmax": 10, "include_tmax": False},
                "apply_on_array": False,
            },
        ]
        for ds in base_concat_ds.datasets
    )


def test_preprocess_windows_str(windows_concat_ds):
    preprocessors = [Preprocessor("crop", tmin=0, tmax=0.1, include_tmax=False)]
    with pytest.warns(
        UserWarning,
        match="Applying preprocessors .* to the mne.io.Raw of an EEGWindowsDataset.",
    ):
        preprocess(windows_concat_ds, preprocessors)
    # assert windows_concat_ds[0][0].shape[1] == 25  no longer correct as raw preprocessed

    # Since windowed datasets are not using mne epochs anymore,
    # also for windows it is called raw_preproc_kwargs
    # as underlying data is always raw
    assert all(
        ds.raw_preproc_kwargs
        == [
            {
                "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
                "fn": "crop",
                "kwargs": {"tmin": 0, "tmax": 0.1, "include_tmax": False},
                "apply_on_array": False,
            },
        ]
        for ds in windows_concat_ds.datasets
    )


def test_preprocess_mne_windows_str(mne_windows_concat_ds):
    preprocessors = [Preprocessor("crop", tmin=0, tmax=0.1, include_tmax=False)]
    # message = f"Applying preprocessors {preprocessors} to the mne.io.Raw of an EEGWindowsDataset."
    with warnings.catch_warnings():
        # warnings.filterwarnings('error', message=message)
        warnings.simplefilter("error")
        preprocess(mne_windows_concat_ds, preprocessors)
    # assert mne_windows_concat_ds[0][0].shape[1] == 25  no longer correct as raw preprocessed

    # Since windowed datasets are not using mne epochs anymore,
    # also for windows it is called raw_preproc_kwargs
    # as underlying data is always raw
    assert all(
        ds.window_preproc_kwargs
        == [
            {
                "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
                "fn": "crop",
                "kwargs": {"tmin": 0, "tmax": 0.1, "include_tmax": False},
                "apply_on_array": False,
            },
        ]
        for ds in mne_windows_concat_ds.datasets
    )


def test_preprocess_raw_callable_on_array(base_concat_ds):
    # Case tested in test_zscore_continuous
    pass


class _Scale:
    def __call__(self, x):
        return x * 2


@pytest.mark.parametrize("fn", [partial(multiply, 2), _Scale()])
def test_preprocess_callable_without_name(base_concat_ds, fn):
    raw = base_concat_ds.datasets[0].raw
    before = raw.get_data(picks="eeg").copy()
    with pytest.warns(UserWarning, match="cannot be saved"):
        preprocess(base_concat_ds, [Preprocessor(fn)])
    np.testing.assert_allclose(raw.get_data(picks="eeg"), before * 2)
    assert Preprocessor(fn) == Preprocessor(fn)


def test_callable_without_name_serialization_refuses_deserialize():
    with pytest.warns(UserWarning, match="cannot be saved"):
        serialized = Preprocessor(partial(multiply, 2)).serialize()
    assert serialized["fn"] is None
    assert serialized["fn_class"] == "functools.partial"
    with pytest.raises(ValueError, match="Cannot deserialize"):
        Preprocessor.deserialize(serialized)
    # Distinct partials with equal func/args/kwargs compare equal.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert Preprocessor(partial(multiply, 2)) == Preprocessor(partial(multiply, 2))
        assert Preprocessor(partial(multiply, 2)) != Preprocessor(partial(multiply, 3))


@pytest.mark.parametrize(
    "value, other, equal",
    [
        (np.array([1.0, 2.0]), np.array([1.0, 2.0]), True),
        (np.array([1.0, 2.0]), np.array([1.0, 3.0]), False),
        (np.array([1.0, 1.0]), np.ones(3), False),
        (np.array([1.0, 1.0]), 1.0, False),
        (np.array([1.0, 2.0]), None, False),
        (None, np.array([1.0, 2.0]), False),
        (np.nan, np.nan, True),
        (nan := np.array([np.nan]), nan, True),
        ({"a": [np.ones(2)]}, {"a": [np.ones(2)]}, True),
        ({"a": [np.ones(2)]}, {"a": [np.zeros(2)]}, False),
        ({"a": np.ones(2)}, {"b": np.ones(2)}, False),
        ({"a": 1}, None, False),
        (None, {"a": 1}, False),
        ([np.ones(2)], [np.ones(2), np.ones(2)], False),
        ([np.ones(2)], (np.ones(2),), False),
    ],
)
def test_equality_with_array_arguments(value, other, equal):
    assert (Preprocessor(multiply, x=value) == Preprocessor(multiply, x=other)) is equal
    with pytest.warns(UserWarning, match="cannot be saved"):
        assert (
            Preprocessor(partial(multiply, value))
            == Preprocessor(partial(multiply, other))
        ) is equal
        assert (
            Preprocessor(partial(multiply, x=value))
            == Preprocessor(partial(multiply, x=other))
        ) is equal


def test_preprocess_windows_callable_on_array(windows_concat_ds):
    # Case tested in test_zscore_windows
    pass


def test_preprocess_raw_callable_on_object(base_concat_ds):
    # Case tested in test_filterbank
    pass


def test_preprocess_windows_callable_on_object(windows_concat_ds):
    factor = 10
    preprocessors = [
        Preprocessor(modify_windows_object, apply_on_array=False, factor=factor)
    ]
    raw_window = windows_concat_ds[0][0]
    with pytest.warns(
        UserWarning,
        match="Applying preprocessors .* to the mne.io.Raw of an EEGWindowsDataset.",
    ):
        preprocess(windows_concat_ds, preprocessors)
    np.testing.assert_allclose(
        windows_concat_ds[0][0], raw_window * factor, rtol=1e-4, atol=1e-4
    )


def test_preprocess_mne_windows_callable_on_object(mne_windows_concat_ds):
    factor = 10
    preprocessors = [
        Preprocessor(modify_windows_object, apply_on_array=False, factor=factor)
    ]
    raw_window = mne_windows_concat_ds[0][0]
    # message = f"Applying preprocessors {preprocessors} to the mne.io.Raw of an EEGWindowsDataset."
    with warnings.catch_warnings():
        # warnings.filterwarnings('error', message=message)
        warnings.simplefilter("error")
        preprocess(mne_windows_concat_ds, preprocessors)
    np.testing.assert_allclose(
        mne_windows_concat_ds[0][0], raw_window * factor, rtol=1e-4, atol=1e-4
    )


def test_scale_continuous(base_concat_ds):
    factor = 1e6
    preprocessors = [
        Preprocessor("pick_types", eeg=True, meg=False, stim=False),
        Preprocessor(lambda data: multiply(data, factor)),
    ]
    raw_timepoint = base_concat_ds[0][0][:22]  # only keep EEG channels
    preprocess(base_concat_ds, preprocessors)
    np.testing.assert_allclose(
        base_concat_ds[0][0], raw_timepoint * factor, rtol=1e-4, atol=1e-4
    )

    assert all(
        {
            "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
            "fn": "pick_types",
            "kwargs": {"eeg": True, "meg": False, "stim": False},
            "apply_on_array": False,
        }
        in ds.raw_preproc_kwargs
        for ds in base_concat_ds.datasets
    )


def test_scale_windows(windows_concat_ds):
    factor = 1e6
    preprocessors = [
        Preprocessor("pick_types", eeg=True, meg=False, stim=False),
        Preprocessor(lambda data: multiply(data, factor)),
    ]
    raw_window = windows_concat_ds[0][0][:22]  # only keep EEG channels
    with pytest.warns(
        UserWarning,
        match="Applying preprocessors .* to the mne.io.Raw of an EEGWindowsDataset.",
    ):
        preprocess(windows_concat_ds, preprocessors)
    np.testing.assert_allclose(
        windows_concat_ds[0][0], raw_window * factor, rtol=1e-4, atol=1e-4
    )

    assert all(
        {
            "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
            "fn": "pick_types",
            "kwargs": {"eeg": True, "meg": False, "stim": False},
            "apply_on_array": False,
        }
        in ds.raw_preproc_kwargs
        for ds in windows_concat_ds.datasets
    )


@pytest.fixture(scope="module")
def mock_data():
    mock_input = np.random.RandomState(20200217).rand(2, 10).reshape(2, 10)
    expected_standardized = np.array(
        [
            [
                0.0,
                -1.41385996,
                -1.67770482,
                1.95328935,
                0.61618697,  # noqa: E201,E203,E241,E501
                -0.55294099,
                -1.08890304,
                1.04546089,
                -1.368485,
                -1.08669994,
            ],  # noqa: E201,E203,E241,E128,E501
            [
                0.0,
                -1.41385996,
                -0.41117774,
                1.65212819,
                -0.5392431,  # noqa: E201,E203,E241,E128,E501
                -0.23009334,
                0.15087203,
                -1.45238971,
                1.88407553,
                -0.38583499,
            ],
        ]
    )  # noqa: E201,E203,E241,E128,E501
    expected_demeaned = np.array(
        [
            [
                0.0,
                -0.02547392,
                -0.10004415,
                0.47681459,
                0.1399319,  # noqa: E201,E203,E241,E501
                -0.11764405,
                -0.23535964,
                0.22749205,
                -0.3155749,
                -0.25316515,
            ],  # noqa: E201,E203,E241,E128,E501
            [
                0.0,
                -0.29211105,
                -0.07138808,
                0.44137798,
                -0.13274718,  # noqa: E201,E203,E241,E128,E501
                -0.0519248,
                0.03156507,
                -0.33137195,
                0.52134583,
                -0.1020266,
            ],
        ]
    )  # noqa: E201,E202,E203,E241,E128,E501
    return mock_input, expected_standardized, expected_demeaned


def test_exponential_running_standardize(mock_data):
    mock_input, expected_data, _ = mock_data
    standardized_data = exponential_moving_standardize(mock_input)
    assert mock_input.shape == standardized_data.shape == expected_data.shape
    np.testing.assert_allclose(standardized_data, expected_data, rtol=1e-4, atol=1e-4)


def test_exponential_running_demean(mock_data):
    mock_input, _, expected_data = mock_data
    demeaned_data = exponential_moving_demean(mock_input)
    assert mock_input.shape == demeaned_data.shape == expected_data.shape
    np.testing.assert_allclose(demeaned_data, expected_data, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("nan_positions", [[0], [0, 1], [40, 41], [99]])
def test_exponential_running_nan_matches_pandas(nan_positions):
    # A NaN is skipped (as pandas' ewm does) instead of turning every later
    # value of the channel into NaN.
    rng = np.random.RandomState(0)
    data = rng.randn(2, 100) * 5 + 2
    data[0, nan_positions] = np.nan
    factor_new = 0.1

    df = pd.DataFrame(data.T)
    expected_demeaned = df - df.ewm(alpha=factor_new).mean()
    square_ewmed = (expected_demeaned**2).ewm(alpha=factor_new).mean()
    expected_standardized = expected_demeaned / np.maximum(1e-4, np.sqrt(square_ewmed))

    standardized = exponential_moving_standardize(data, factor_new=factor_new)
    demeaned = exponential_moving_demean(data, factor_new=factor_new)
    np.testing.assert_allclose(standardized, expected_standardized.to_numpy().T)
    np.testing.assert_allclose(demeaned, expected_demeaned.to_numpy().T)
    assert np.isnan(standardized[0]).sum() == len(nan_positions)
    assert not np.isnan(standardized[1]).any()


@pytest.mark.parametrize("nan_positions", [[0], [3, 4], [9]])
def test_exponential_running_init_block_skips_nan(nan_positions):
    # A NaN in the init block is skipped, as in the moving part, instead of
    # turning the whole init block of its channel into NaN.
    rng = np.random.RandomState(0)
    data = rng.randn(2, 100) * 5 + 2
    data[0, nan_positions] = np.nan
    init_block_size = 10

    block = data[:, :init_block_size]
    mean = np.nanmean(block, axis=1, keepdims=True)
    std = np.maximum(1e-4, np.nanstd(block, axis=1, keepdims=True))

    standardized = exponential_moving_standardize(
        data, factor_new=0.1, init_block_size=init_block_size
    )
    demeaned = exponential_moving_demean(
        data, factor_new=0.1, init_block_size=init_block_size
    )
    np.testing.assert_allclose(standardized[:, :init_block_size], (block - mean) / std)
    np.testing.assert_allclose(demeaned[:, :init_block_size], block - mean)
    for out in (standardized, demeaned):
        np.testing.assert_array_equal(np.isnan(out), np.isnan(data))


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("fn", [exponential_moving_demean, exponential_moving_standardize])
def test_exponential_all_nan_init_block(fn):
    data = np.array([[np.nan, np.nan, 1.0], [1.0, 2.0, 3.0]])
    out = fn(data, init_block_size=2)
    np.testing.assert_array_equal(np.isnan(out), np.isnan(data))


def test_exponential_running_init_block_size(mock_data):
    mock_input, _, _ = mock_data
    init_block_size = 3
    standardized_data = exponential_moving_standardize(
        mock_input, init_block_size=init_block_size
    )
    # mean over time axis (1!) should give 0 per channel
    np.testing.assert_allclose(
        standardized_data[:, :init_block_size].mean(axis=1), 0, rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        standardized_data[:, :init_block_size].std(axis=1), 1, rtol=1e-4, atol=1e-4
    )

    # mean over time axis (1!) should give 0 per channel
    demeaned_data = exponential_moving_demean(
        mock_input, init_block_size=init_block_size
    )
    np.testing.assert_allclose(
        demeaned_data[:, :init_block_size].mean(axis=1), 0, rtol=1e-4, atol=1e-4
    )


def test_filterbank(base_concat_ds):
    base_concat_ds = base_concat_ds.split([[0]])["0"]
    preprocessors = [
        Preprocessor("pick_channels", ch_names=sorted(["C4", "Cz"]), ordered=True),
        Preprocessor(
            fn=filterbank,
            frequency_bands=[(0, 4), (4, 8), (8, 13)],
            drop_original_signals=False,
            apply_on_array=False,
        ),
    ]
    preprocess(base_concat_ds, preprocessors)
    for x, y in base_concat_ds:
        break
    assert x.shape[0] == 8
    freq_band_annots = [
        ch.split("_")[-1] for ch in base_concat_ds.datasets[0].raw.ch_names if "_" in ch
    ]
    assert len(np.unique(freq_band_annots)) == 3
    np.testing.assert_array_equal(
        base_concat_ds.datasets[0].raw.ch_names,
        [
            "C4",
            "C4_0-4",
            "C4_4-8",
            "C4_8-13",
            "Cz",
            "Cz_0-4",
            "Cz_4-8",
            "Cz_8-13",
        ],
    )
    assert all(
        ds.raw_preproc_kwargs
        == [
            {
                "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
                "fn": "pick_channels",
                "kwargs": {"ch_names": ["C4", "Cz"], "ordered": True},
                "apply_on_array": False,
            },
            {
                "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
                "fn": "braindecode.preprocessing.preprocess.filterbank",
                "kwargs": {
                    "frequency_bands": [(0, 4), (4, 8), (8, 13)],
                    "drop_original_signals": False,
                },
                "apply_on_array": False,
            },
        ]
        for ds in base_concat_ds.datasets
    )


def test_filterbank_order_channels_by_freq(base_concat_ds):
    base_concat_ds = base_concat_ds.split([[0]])["0"]
    preprocessors = [
        Preprocessor("pick_channels", ch_names=sorted(["C4", "Cz"]), ordered=True),
        Preprocessor(
            filterbank,
            frequency_bands=[(0, 4), (4, 8), (8, 13)],
            drop_original_signals=False,
            order_by_frequency_band=True,
            apply_on_array=False,
        ),
    ]
    preprocess(base_concat_ds, preprocessors)
    np.testing.assert_array_equal(
        base_concat_ds.datasets[0].raw.ch_names,
        ["C4", "Cz", "C4_0-4", "Cz_0-4", "C4_4-8", "Cz_4-8", "C4_8-13", "Cz_8-13"],
    )
    assert all(
        ds.raw_preproc_kwargs
        == [
            {
                "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
                "fn": "pick_channels",
                "kwargs": {"ch_names": ["C4", "Cz"], "ordered": True},
                "apply_on_array": False,
            },
            {
                "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
                "fn": "braindecode.preprocessing.preprocess.filterbank",
                "kwargs": {
                    "frequency_bands": [(0, 4), (4, 8), (8, 13)],
                    "drop_original_signals": False,
                    "order_by_frequency_band": True,
                },
                "apply_on_array": False,
            },
        ]
        for ds in base_concat_ds.datasets
    )


def _synthetic_filterbank_raw(sfreq=256.0, n_times=2560, seed=0):
    """Synthetic continuous MNE Raw owned by this test: known sinusoid plus
    impulse signals, mixed channel types, explicit sfreq and annotations.
    Not a downloaded/real-recording fixture, so this characterization does
    not need network access or a long MOABB download."""
    rng = np.random.default_rng(seed)
    ch_names = ["C3", "Cz", "EOGL"]
    ch_types = ["eeg", "eeg", "eog"]
    times = np.arange(n_times, dtype=np.float64) / sfreq
    data = np.zeros((len(ch_names), n_times), dtype=np.float64)
    data[0] = np.sin(2 * np.pi * 6.0 * times) + 0.5 * np.sin(2 * np.pi * 22.0 * times)
    data[1] = np.sin(2 * np.pi * 10.0 * times)
    impulse_idx = np.linspace(100, n_times - 100, 5).astype(int)
    data[2, impulse_idx] = 1.0
    data += 1e-6 * rng.standard_normal(data.shape)
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_annotations(
        mne.Annotations(
            onset=[0.2, 2.0], duration=[0.1, 0.05],
            description=["bad_segment", "marker"],
        )
    )
    return raw


def test_filterbank_keeps_long_channel_names():
    # Names longer than 15 characters with their band suffix were cut to their
    # last 15 (MEG0111_8.0-13.0 became EG0111_8.0-13.0); MNE keeps long names.
    info = mne.create_info(["MEG0111", "MEG0112"], 256.0, "mag")
    data = np.random.default_rng(0).standard_normal((2, 2560)) * 1e-12
    raw = mne.io.RawArray(data, info, verbose="error")
    filterbank(raw, frequency_bands=[(4.0, 8.0), (8.0, 13.0)], verbose="error")
    assert raw.ch_names == [
        "MEG0111_4.0-8.0",
        "MEG0111_8.0-13.0",
        "MEG0112_4.0-8.0",
        "MEG0112_8.0-13.0",
    ]


@pytest.mark.parametrize("drop_original_signals", [True, False])
def test_filterbank_keeps_bad_channels(drop_original_signals):
    raw = mne.io.RawArray(
        np.random.default_rng(0).standard_normal((3, 2560)) * 1e-6,
        mne.create_info(["C3", "Cz", "C4"], 256.0, "eeg"),
        verbose="error",
    )
    raw.info["bads"] = ["Cz"]
    filterbank(
        raw,
        frequency_bands=[(4.0, 8.0), (8.0, 13.0)],
        drop_original_signals=drop_original_signals,
        verbose="error",
    )
    expected = {"Cz_4.0-8.0", "Cz_8.0-13.0"}
    if not drop_original_signals:
        expected.add("Cz")
    assert set(raw.info["bads"]) == expected


def test_filterbank_waveform_metadata_reference():
    raw = _synthetic_filterbank_raw()
    raw.set_montage(
        mne.channels.make_dig_montage(
            ch_pos={"C3": [-0.07, 0.02, 0.1], "Cz": [0.0, 0.02, 0.14]},
            coord_frame="head",
        )
    )
    # EOG sensors can also be digitized in the head frame.
    raw.info["chs"][2]["loc"][:3] = [0.01, 0.08, 0.04]
    raw.info["chs"][2]["coord_frame"] = raw.info["chs"][0]["coord_frame"]
    original_ch_locs = [ch["loc"].copy() for ch in raw.info["chs"]]
    original_ch_names = list(raw.ch_names)
    original_ch_types = raw.get_channel_types()
    frequency_bands = [(4.0, 8.0), (8.0, 13.0)]

    # Independent reference: the exact same per-band MNE calls that
    # filterbank issues, applied directly here (not a copy of its code path).
    expected_data = {}
    expected_sfreq = {}
    for band in frequency_bands:
        reference = raw.copy()
        reference.filter(l_freq=band[0], h_freq=band[1], verbose="ERROR")
        expected_data[band] = reference.get_data()
        expected_sfreq[band] = reference.info["sfreq"]

    actual = raw.copy()
    filterbank(actual, frequency_bands, drop_original_signals=True, verbose="ERROR")

    expected_ch_order = [
        f"{ch}_{band[0]}-{band[1]}"
        for ch in original_ch_names
        for band in frequency_bands
    ]
    np.testing.assert_array_equal(actual.ch_names, expected_ch_order)

    actual_data = actual.get_data()
    actual_types = actual.get_channel_types()
    for ch_idx, ch in enumerate(original_ch_names):
        for band_idx, band in enumerate(frequency_bands):
            new_idx = ch_idx * len(frequency_bands) + band_idx
            np.testing.assert_array_equal(
                actual_data[new_idx], expected_data[band][ch_idx]
            )
            assert actual_types[new_idx] == original_ch_types[ch_idx]
            assert (
                actual.info["chs"][new_idx]["coord_frame"]
                == raw.info["chs"][ch_idx]["coord_frame"]
            )
            np.testing.assert_allclose(
                actual.info["chs"][new_idx]["loc"], original_ch_locs[ch_idx]
            )
    # sfreq is raw-level, not per-band; checked once against every
    # independently-computed per-band reference sfreq, not just band 0.
    for band in frequency_bands:
        assert actual.info["sfreq"] == expected_sfreq[band]

    # filterbank does not touch raw.annotations: preserved exactly.
    np.testing.assert_allclose(actual.annotations.onset, raw.annotations.onset)
    np.testing.assert_allclose(actual.annotations.duration, raw.annotations.duration)
    np.testing.assert_array_equal(
        actual.annotations.description, raw.annotations.description
    )

    # Preprocessing recipe/provenance recorded exactly, same shape as the
    # existing filterbank provenance tests above.
    ds = BaseConcatDataset([RawDataset(raw.copy())])
    preprocess(
        ds,
        [
            Preprocessor(
                fn=filterbank,
                frequency_bands=frequency_bands,
                drop_original_signals=True,
                apply_on_array=False,
            )
        ],
    )
    assert ds.datasets[0].raw_preproc_kwargs == [
        {
            "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
            "fn": "braindecode.preprocessing.preprocess.filterbank",
            "kwargs": {
                "frequency_bands": frequency_bands,
                "drop_original_signals": True,
            },
            "apply_on_array": False,
        }
    ]
    np.testing.assert_array_equal(ds.datasets[0].raw.get_data(), actual_data)
    windows = create_fixed_length_windows(
        ds, window_size_samples=256
    ).set_return_ch_pos()
    expected_pos = np.repeat(
        np.asarray(original_ch_locs)[:, :3], len(frequency_bands), axis=0
    )
    np.testing.assert_allclose(windows[0][3], expected_pos)


def test_replace_inplace(base_concat_ds):
    base_concat_ds2 = copy.deepcopy(base_concat_ds)
    for i in range(len(base_concat_ds2.datasets)):
        base_concat_ds2.datasets[i].raw.crop(0, 10, include_tmax=False)
    _replace_inplace(base_concat_ds, base_concat_ds2)

    assert all(len(ds.raw.times) == 2500 for ds in base_concat_ds.datasets)


def test_replace_inplace_updates_cumulative_sizes(base_concat_ds):
    """Test that _replace_inplace correctly updates cumulative_sizes after dataset replacement.

    This test addresses the bug where cumulative_sizes was not recomputed after replacing
    datasets that have different lengths than the originals (e.g., after cropping).
    """
    # Store original cumulative sizes and dataset lengths
    original_cumulative_sizes = base_concat_ds.cumulative_sizes.copy()
    original_lengths = [len(ds) for ds in base_concat_ds.datasets]

    # Create a copy and crop the datasets to much smaller sizes
    base_concat_ds2 = copy.deepcopy(base_concat_ds)
    for i in range(len(base_concat_ds2.datasets)):
        # Crop to 2 seconds (at 250 Hz = 500 samples)
        base_concat_ds2.datasets[i].raw.crop(0, 2, include_tmax=False)

    # Get the new expected lengths after cropping
    new_lengths = [len(ds) for ds in base_concat_ds2.datasets]

    # Calculate expected cumulative sizes manually
    expected_cumulative_sizes = []
    cumsum = 0
    for length in new_lengths:
        cumsum += length
        expected_cumulative_sizes.append(cumsum)

    # Replace datasets in place
    _replace_inplace(base_concat_ds, base_concat_ds2)

    # Verify that cumulative_sizes has been updated correctly
    assert base_concat_ds.cumulative_sizes == expected_cumulative_sizes, (
        f"cumulative_sizes not updated correctly. "
        f"Expected {expected_cumulative_sizes}, got {base_concat_ds.cumulative_sizes}"
    )

    # Verify that the total length is correct
    assert len(base_concat_ds) == sum(new_lengths), (
        f"Total dataset length incorrect. Expected {sum(new_lengths)}, got {len(base_concat_ds)}"
    )

    # Verify that cumulative_sizes changed from the original
    assert base_concat_ds.cumulative_sizes != original_cumulative_sizes, (
        "cumulative_sizes should have changed after replacing with cropped datasets"
    )

    # Verify we can access all valid indices without IndexError
    # This is the real-world bug - accessing indices that should be valid
    for idx in range(len(base_concat_ds)):
        try:
            _ = base_concat_ds[idx]
        except IndexError:
            pytest.fail(f"IndexError when accessing valid index {idx} out of {len(base_concat_ds)}")


def test_set_raw_preproc_kwargs(base_concat_ds):
    raw_preproc_kwargs = [
        {
            "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
            "fn": "crop",
            "kwargs": {"tmax": 10, "include_tmax": False},
            "apply_on_array": False,
        }
    ]
    preprocessors = [Preprocessor("crop", tmax=10, include_tmax=False)]
    ds = base_concat_ds.datasets[0]
    _set_preproc_kwargs(ds, preprocessors)

    assert hasattr(ds, "raw_preproc_kwargs")
    assert ds.raw_preproc_kwargs == raw_preproc_kwargs


def test_set_window_preproc_kwargs(windows_concat_ds):
    window_preproc_kwargs = [
        {
            "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
            "fn": "crop",
            "kwargs": {"tmax": 10, "include_tmax": False},
            "apply_on_array": False,
        }
    ]
    preprocessors = [Preprocessor("crop", tmax=10, include_tmax=False)]
    ds = windows_concat_ds.datasets[0]
    _set_preproc_kwargs(ds, preprocessors)

    assert hasattr(ds, "raw_preproc_kwargs")
    assert ds.raw_preproc_kwargs == window_preproc_kwargs


def test_set_preproc_kwargs_wrong_type(base_concat_ds):
    preprocessors = [Preprocessor("crop", tmax=10, include_tmax=False)]
    with pytest.raises(TypeError):
        _set_preproc_kwargs(base_concat_ds, preprocessors)


def test_preprocessor_deserialization():
    preprocessor = Preprocessor(
        "crop", tmax=10, include_tmax=False, apply_on_array=False
    )
    preproc_dict = preprocessor.serialize()
    loaded_preprocessor = Preprocessor.deserialize(preproc_dict)
    assert preprocessor == loaded_preprocessor


def test_preprocessor_overwrites_apply_on_array():
    with pytest.warns(
        UserWarning,
        match="apply_on_array can only be True if fn is a callable function. Automatically correcting to apply_on_array=False.",
    ):
        preprocessor = Preprocessor(
            "pick_channels", ch_names=["Cz"], apply_on_array=True
        )
        assert preprocessor.apply_on_array == False


# Skip if OS is Windows
@pytest.mark.skipif(
    platform.system() == "Windows", reason="Not supported on Windows"
)  # TODO: Fix this
@pytest.mark.parametrize("kind", ["raw", "windows"])
@pytest.mark.parametrize("save", [True, False])
@pytest.mark.parametrize("overwrite", [True, False])
# None and 1 take the same sequential path, -1 and 2 the same joblib one.
@pytest.mark.parametrize("n_jobs", [None, 2])
def test_preprocess_save_dir(request, tmp_path, kind, save, overwrite, n_jobs):
    preproc_kwargs = [
        {
            "__class_path__": "braindecode.preprocessing.preprocess.Preprocessor",
            "fn": "crop",
            "kwargs": {"tmin": 0, "tmax": 0.1, "include_tmax": False},
            "apply_on_array": False,
        }
    ]
    preprocessors = [Preprocessor("crop", tmin=0, tmax=0.1, include_tmax=False)]

    save_dir = str(tmp_path) if save else None
    # Since windowed datasets are not using mne epochs anymore,
    # also for windows it is called raw_preproc_kwargs
    # as underlying data is always raw
    preproc_kwargs_name = "raw_preproc_kwargs"
    # Copy only the dataset this case preprocesses.
    fixture = {"raw": "base_concat_ds", "windows": "windows_concat_ds"}[kind]
    concat_ds = request.getfixturevalue(fixture)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        concat_ds = preprocess(
            concat_ds, preprocessors, save_dir, overwrite=overwrite, n_jobs=n_jobs
        )
    spurious = [
        w
        for w in caught
        if "does not match the number of existing subdirectories" in str(w.message)
        or "Chosen directory" in str(w.message)
    ]
    assert not spurious, [str(w.message) for w in spurious]

    assert all(hasattr(ds, preproc_kwargs_name) for ds in concat_ds.datasets)
    assert all(
        getattr(ds, preproc_kwargs_name) == preproc_kwargs for ds in concat_ds.datasets
    )
    assert all(len(ds.raw.times) == 25 for ds in concat_ds.datasets)
    if kind == "raw":
        assert all(hasattr(ds, "target_name") for ds in concat_ds.datasets)

    if save_dir is None:
        assert all(ds.raw.preload for ds in concat_ds.datasets)
    else:
        assert all(not ds.raw.preload for ds in concat_ds.datasets)
        save_dirs = [
            os.path.join(save_dir, str(i)) for i in range(len(concat_ds.datasets))
        ]
        assert set(glob(save_dir + "/*")) == set(save_dirs)


@pytest.mark.parametrize("overwrite", [True, False])
def test_preprocess_overwrite(base_concat_ds, tmp_path, overwrite):
    preprocessors = [Preprocessor("crop", tmax=10, include_tmax=False)]

    # Create temporary directory with preexisting files
    save_dir = str(tmp_path)
    for i, ds in enumerate(base_concat_ds.datasets):
        concat_ds = BaseConcatDataset([ds])
        save_subdir = os.path.join(save_dir, str(i))
        os.makedirs(save_subdir)
        concat_ds.save(save_subdir, overwrite=True)

    if overwrite:
        preprocess(base_concat_ds, preprocessors, save_dir, overwrite=True)
        # Make sure the serialized data is preprocessed
        preproc_concat_ds = load_concat_dataset(save_dir, True)
        assert all(len(ds.raw.times) == 2500 for ds in preproc_concat_ds.datasets)
    else:
        with pytest.raises(FileExistsError):
            preprocess(base_concat_ds, preprocessors, save_dir, overwrite=False)


def test_preprocessors_with_misc_channels():
    rng = np.random.RandomState(42)
    signal_sfreq = 50
    info = mne.create_info(
        ch_names=["0", "1", "target_0", "target_1"],
        sfreq=signal_sfreq,
        ch_types=["eeg", "eeg", "misc", "misc"],
    )
    signal = rng.randn(2, 1000)
    targets = rng.randn(2, 1000)
    raw = mne.io.RawArray(np.concatenate([signal, targets]), info=info)
    desc = pd.Series({"pathological": True, "gender": "M", "age": 48})
    base_dataset = RawDataset(raw, desc, target_name=None)
    concat_ds = BaseConcatDataset([base_dataset])
    preprocessors = [
        Preprocessor("pick_types", eeg=True, misc=True),
        Preprocessor(lambda x: x / 1e6),
    ]

    preprocess(concat_ds, preprocessors)

    # Check whether preprocessing has not affected the targets
    # This is only valid for preprocessors that use mne functions which do not modify
    # `misc` channels.
    np.testing.assert_array_equal(concat_ds.datasets[0].raw.get_data()[-2:, :], targets)


PREPROCESSORS_DEFAULTS: list[tuple[str, list, dict]] = [
    # Base preprocessor:
    ("Preprocessor", ["filter"], {}),
    ("Preprocessor", [np.max], {"apply_on_array": True}),
    ("Preprocessor", [], {"fn": "filter"}),
    ("Preprocessor", [], {"fn": "filter", "apply_on_array": True}),
    ("Preprocessor", [], {"fn": "filter", "apply_on_array": False}),
    ("Preprocessor", [], {"fn": "filter", "apply_on_array": False, "l_freq": 0.0}),
    # MNE preprocessors:
    ("Crop", [], {}),
    ("DropChannels", [[]], {}),
    ("DropChannels", [], {"ch_names": []}),
    ("Filter", [], {"l_freq": 0.0, "h_freq": 1.0}),
    ("Pick", [[]], {}),
    ("Resample", [1.0], {}),
    ("SetEEGReference", ["Cz"], {}),
    ("AddChannels", [[]], {}),
    ("AddEvents", [[]], {}),
    ("AddProj", [[]], {}),
    ("AddReferenceChannels", [[]], {}),
    ("AnnotateAmplitude", [], {}),
    ("AnnotateBreak", [], {}),
    ("AnnotateMovement", [""], {}),
    ("AnnotateMuscleZscore", [], {}),
    ("AnnotateNan", [], {}),
    ("Anonymize", [], {}),
    ("ApplyGradientCompensation", [""], {}),
    ("ApplyHilbert", [], {}),
    ("ApplyProj", [], {}),
    ("CombineChannels", [[]], {}),
    ("ComputeBridgedElectrodes", [], {}),
    ("ComputeCurrentSourceDensity", [], {}),
    ("CropByAnnotations", [], {}),
    ("DelProj", [], {}),
    ("EqualizeBads", [], {}),
    ("EqualizeChannels", [], {}),
    ("FilterData", [0.0, 0.1, 0.2], {}),
    ("FindBadChannelsLof", [], {}),
    ("FixMagCoilTypes", [], {}),
    ("FixStimArtifact", [], {}),
    ("InterpolateBads", [], {}),
    ("InterpolateBridgedElectrodes", [[]], {}),
    ("InterpolateTo", [[]], {}),
    ("MaxwellFilter", [], {}),
    ("NotchFilter", [1.0], {}),
    ("OversampledTemporalProjection", [], {}),
    ("PickChannels", [[]], {}),
    ("PickTypes", [], {}),
    ("RealignRaw", ["", "",""], {}),
    ("RegressArtifact", [], {}),
    ("RenameChannels", [{}], {}),
    ("ReorderChannels", [[]], {}),
    ("Rescale", [{}], {}),
    ("SavgolFilter", [1.0], {}),
    ("SetAnnotations", [""], {}),
    ("SetBipolarReference", [[], []], {}),
    ("SetChannelTypes", [{}], {}),
    ("SetMeasDate", [""], {}),
    ("SetMontage", [""], {}),
    # EEGPrep preprocessors:
    ("EEGPrep", [], {}),
    ("ReinterpolateRemovedChannels", [], {}),
    ("RemoveBadChannels", [], {}),
    ("RemoveBadChannelsNoLocs", [], {}),
    ("RemoveBadWindows", [], {}),
    ("RemoveBursts", [], {}),
    ("RemoveCommonAverageReference", [], {}),
    ("RemoveDCOffset", [], {}),
    ("RemoveDrifts", [], {}),
    ("RemoveFlatChannels", [], {}),
    ("Resampling", [1.0], {}),
]


def test_preprocessors_defaults_complete():
    defaults = set([name for name, _, _ in PREPROCESSORS_DEFAULTS])
    assert defaults == preprocessor_dict.keys()


@pytest.mark.parametrize("preprocessor_name, args, kwargs", PREPROCESSORS_DEFAULTS)
def test_serialization(preprocessor_name, args, kwargs):
    preprocessor = preprocessor_dict[preprocessor_name](*args, **kwargs)
    serialized = preprocessor.serialize()
    deserialized = preprocessor_dict[preprocessor_name].deserialize(serialized)
    # This is identical to Preprocessor.__eq__, but allows to see which attribute fails
    assert preprocessor.__class__ == deserialized.__class__
    for attr in preprocessor._all_attrs:
        a = getattr(preprocessor, attr)
        b = getattr(deserialized, attr)
        err_msg = f"Attribute {attr} does not match: {a} != {b}"
        assert preprocessor._same_attr(deserialized, attr), err_msg
    # Identical to above:
    assert preprocessor == deserialized


def test_preprocess_save_dir_leaves_lazy_inputs_unloaded(base_concat_ds, tmp_path):
    """With save_dir, preprocess() returns the reloaded saved copies; the lazy
    input recordings are not loaded and kept in memory meanwhile (n_jobs=1)."""
    base_concat_ds.save(str(tmp_path / "in"))
    lazy = load_concat_dataset(str(tmp_path / "in"), preload=False)
    inputs = [ds.raw for ds in lazy.datasets]
    preprocessors = [
        Preprocessor("crop", tmax=10, include_tmax=False),
        Preprocessor("resample", sfreq=125),  # needs the data loaded
    ]
    out = preprocess(lazy, preprocessors, save_dir=str(tmp_path / "out"), n_jobs=1)
    assert not any(raw.preload for raw in inputs)
    assert all(ds.raw.info["sfreq"] == 125 for ds in out.datasets)


@pytest.mark.parametrize("fixture", ["base_concat_ds", "windows_concat_ds"])
def test_preprocess_save_dir_leaves_input_history_untouched(request, fixture, tmp_path):
    """With save_dir, the caller's datasets do not record the preprocessors."""
    concat_ds = request.getfixturevalue(fixture)
    ds = concat_ds.datasets[0]
    before = (
        list(getattr(ds, "raw_preproc_kwargs", [])),
        list(getattr(ds, "window_preproc_kwargs", [])),
    )
    preprocess(concat_ds, [Preprocessor("pick", picks="eeg")], save_dir=str(tmp_path))
    after = (
        list(getattr(ds, "raw_preproc_kwargs", [])),
        list(getattr(ds, "window_preproc_kwargs", [])),
    )
    assert after == before


def _save_recordings(path, n_recordings):
    """Save short recordings to ``path``; return their signals as stored."""
    rng = np.random.RandomState(0)
    info = mne.create_info(["C3", "C4"], sfreq=100.0, ch_types="eeg")
    BaseConcatDataset(
        [
            RawDataset(mne.io.RawArray(rng.randn(2, 1000), info, verbose=False), {})
            for _ in range(n_recordings)
        ]
    ).save(str(path))
    stored = load_concat_dataset(str(path), preload=True)
    return [ds.raw.get_data() for ds in stored.datasets]


def test_preprocess_overwrite_in_place_once_the_data_is_loaded(tmp_path):
    """Preprocessors that load the data may still save it back in place."""
    signals = _save_recordings(tmp_path, n_recordings=2)
    lazy = load_concat_dataset(str(tmp_path), preload=False)
    double = [Preprocessor(lambda x: 2 * x)]  # loads the data to apply
    preprocess(lazy, double, save_dir=str(tmp_path), overwrite=True)
    reloaded = load_concat_dataset(str(tmp_path), preload=True)
    for ds, x in zip(reloaded.datasets, signals):
        np.testing.assert_array_equal(ds.raw.get_data(), 2 * x)


@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.parametrize("ids_to_load", [None, [1, 0], [1, 2]])
def test_preprocess_overwrite_keeps_recordings_still_read_lazily(
    tmp_path, ids_to_load, n_jobs
):
    """Recording i is saved into subdirectory i, deleting it first. A crop keeps
    the data lazy, so in place it was deleted before being written; with
    ids_to_load=[1, 0] wrong data was written silently, with [1, 2] the never
    loaded recording 0 was deleted."""
    signals = _save_recordings(tmp_path, n_recordings=3)
    lazy = load_concat_dataset(str(tmp_path), preload=False, ids_to_load=ids_to_load)
    crop = [Preprocessor("crop", tmax=4, include_tmax=False)]
    with pytest.raises(ValueError):
        preprocess(lazy, crop, save_dir=str(tmp_path), overwrite=True, n_jobs=n_jobs)
    reloaded = load_concat_dataset(str(tmp_path), preload=True)
    for ds, x in zip(reloaded.datasets, signals):
        np.testing.assert_array_equal(ds.raw.get_data(), x)


def test_drop_epochs_keeps_windows_targets_in_sync():
    data = np.zeros((2, 1000))
    for k in range(4):
        data[:, 100 + 200 * k : 200 + 200 * k] = (k + 1) * 1e-6
    raw = mne.io.RawArray(data, mne.create_info(["C3", "C4"], 100.0, "eeg"))
    raw.set_annotations(
        mne.Annotations([1, 3, 5, 7], [1] * 4, ["left", "right", "left", "right"])
    )
    ds = BaseConcatDataset([RawDataset(raw, {"subject": 1})])
    windows = create_windows_from_events(
        ds, use_mne_epochs=True, preload=True, mapping={"left": 0, "right": 1}
    )
    preprocess(windows, [Preprocessor("drop", indices=[0])])

    md = windows.get_metadata()
    wds = windows.datasets[0]
    assert [windows[i][1] for i in range(len(windows))] == [1, 0, 1]
    assert [windows[i][1] for i in range(len(windows))] == md["target"].tolist()
    np.testing.assert_array_equal(
        wds.crop_inds,
        md[["i_window_in_trial", "i_start_in_trial", "i_stop_in_trial"]].to_numpy(),
    )


def test_reassigning_dropped_windows_keeps_targets_in_sync():
    data = np.zeros((2, 1000))
    raw = mne.io.RawArray(data, mne.create_info(["C3", "C4"], 100.0, "eeg"))
    raw.set_annotations(
        mne.Annotations([1, 3, 5, 7], [1] * 4, ["left", "right", "left", "right"])
    )
    ds = BaseConcatDataset([RawDataset(raw, {"subject": 1})])
    windows = create_windows_from_events(
        ds, use_mne_epochs=True, preload=True, mapping={"left": 0, "right": 1}
    )
    wds = windows.datasets[0]
    dropped = wds.windows.copy()
    dropped.drop([0])
    wds.windows = dropped
    assert wds.y == [1, 0, 1]
    assert len(wds) == 3
