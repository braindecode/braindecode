# Authors: Hubert Banville <hubert.jbanville@gmail.com>
#
# License: BSD (3-clause)
import pickle
from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd
import pytest

from braindecode.datasets.base import BaseConcatDataset
from braindecode.datasets.sleep_physio_challe_18 import (
    SleepPhysionetChallenge2018 as PC18,
)
from braindecode.datasets.sleep_physio_challe_18 import (
    _convert_wfdb_anns_to_mne_annotations,
    fetch_pc18_data,
)
from braindecode.datasets.sleep_physionet import SleepPhysionet


@pytest.fixture(params=[SleepPhysionet])
def sleep_class(request):
    if request.param == SleepPhysionet:
        sleep_obj = SleepPhysionet(
            subject_ids=[0], load_eeg_only=True,
            recording_ids=[1], preload=True,
        )
    else:
        sleep_obj = PC18(
            subject_ids=[0], load_eeg_only=True,
        )
    return sleep_obj


@pytest.mark.network
def test_sleep_physionet(sleep_class):

    assert isinstance(sleep_class, BaseConcatDataset)


@pytest.mark.network
def test_all_signals():
    sp = SleepPhysionet(
        subject_ids=[0], recording_ids=[1], preload=True, load_eeg_only=False
    )
    assert len(sp.datasets[0].raw.ch_names) == 7


@pytest.mark.network
def test_crop_wake():
    sp = SleepPhysionet(
        subject_ids=[0],
        recording_ids=[1],
        preload=True,
        load_eeg_only=True,
        crop_wake_mins=30,
    )
    raw = sp.datasets[0].raw
    sfreq = raw.info["sfreq"]
    sleep_event_inds = np.flatnonzero(
        [description[-1] in "1234R" for description in raw.annotations.description]
    )
    first_sleep = raw.annotations[sleep_event_inds[0]]
    last_sleep = raw.annotations[sleep_event_inds[-1]]
    crop_stop = raw.first_time + raw.n_times / sfreq

    assert first_sleep["onset"] - raw.first_time == pytest.approx(30 * 60, abs=1 / sfreq)
    assert crop_stop - last_sleep["onset"] - last_sleep["duration"] == pytest.approx(
        30 * 60, abs=1 / sfreq
    )


@pytest.mark.network
def test_serializable(sleep_class):
    """Make sure the object can be pickled. There used to be a bug (<=0.5.1)
    where the object couldn't be pickled because raw.exclude was a dict_keys
    object.
    """
    pickle.dumps(sleep_class)


@pytest.mark.network
def test_ch_names_orig_units_match():
    sp = SleepPhysionet(
        subject_ids=[0], recording_ids=[1], preload=True, load_eeg_only=True
    )
    assert all([ds.raw._orig_units.keys() == set(ds.raw.ch_names) for ds in sp.datasets])


@pytest.mark.parametrize(
    (
        "recording_duration",
        "first_sleep_onset",
        "last_sleep_onset",
        "last_sleep_duration",
        "expected_tmin",
        "expected_tmax",
    ),
    [
        pytest.param(400, 100, 200, 45, 40, 305, id="within-recording"),
        pytest.param(250, 20, 100, 30, 0, 190, id="clamp-start"),
        pytest.param(250, 100, 200, 30, 40, 250, id="clamp-stop"),
    ],
)
def test_crop_wake_keeps_full_last_annotation(
    monkeypatch,
    recording_duration,
    first_sleep_onset,
    last_sleep_onset,
    last_sleep_duration,
    expected_tmin,
    expected_tmax,
):
    sfreq = 100.0
    raw = mne.io.RawArray(
        np.zeros((1, int(recording_duration * sfreq))),
        mne.create_info(["EEG Fpz-Cz"], sfreq, ch_types="eeg"),
        verbose=False,
    )
    annotations = mne.Annotations(
        onset=[
            0.0,
            first_sleep_onset,
            last_sleep_onset,
            last_sleep_onset + last_sleep_duration,
        ],
        duration=[
            first_sleep_onset,
            30.0,
            last_sleep_duration,
            recording_duration - last_sleep_onset - last_sleep_duration,
        ],
        description=[
            "Sleep stage W",
            "Sleep stage 1",
            "Sleep stage R",
            "Sleep stage W",
        ],
    )
    crop_kwargs = {}
    original_crop = raw.crop

    def crop_spy(*args, **kwargs):
        crop_kwargs.update(kwargs)
        return original_crop(*args, **kwargs)

    monkeypatch.setattr(mne.io, "read_raw_edf", lambda *args, **kwargs: raw)
    monkeypatch.setattr(mne, "read_annotations", lambda *args, **kwargs: annotations)
    monkeypatch.setattr(raw, "crop", crop_spy)

    cropped, _ = SleepPhysionet._load_raw(
        "SC4001E0-PSG.edf",
        "SC4001EC-Hypnogram.edf",
        preload=True,
        crop_wake_mins=1,
    )

    assert cropped.first_samp == int(expected_tmin * sfreq)
    assert cropped.n_times == int((expected_tmax - expected_tmin) * sfreq)
    assert crop_kwargs["tmin"] == pytest.approx(expected_tmin)
    assert crop_kwargs["tmax"] == pytest.approx(expected_tmax)
    assert crop_kwargs.get("include_tmax") is False


def _stage_annots(samples):
    return SimpleNamespace(
        chan=np.zeros(len(samples), dtype=int),
        sample=np.array(samples),
        fs=1.0,
        aux_note=["N2", "N3", "W"][: len(samples)],
    )


def test_pc18_stage_durations():
    # A stage lasts until the next one, the last one for the whole 30 s epochs
    # left in the recording; a partial last epoch is not a stage.
    annots = _convert_wfdb_anns_to_mne_annotations(_stage_annots([0, 30, 90]), 200.0)
    np.testing.assert_array_equal(annots.duration, [30, 60, 90])
    annots = _convert_wfdb_anns_to_mne_annotations(_stage_annots([0, 30, 90]), 110.0)
    np.testing.assert_array_equal(annots.duration, [30, 60])
    for samples in ([60, 30], [30, 30]):
        with pytest.raises(ValueError, match=r"positive durations; got \[-?\d"):
            _convert_wfdb_anns_to_mne_annotations(_stage_annots(samples), 200.0)
    # A stage starting at or after the end has no data; the one before it ends
    # on the recording's last whole epoch, not at the dropped onset.
    with pytest.warns(RuntimeWarning, match=r"at or after the recording end"):
        annots = _convert_wfdb_anns_to_mne_annotations(_stage_annots([30, 230]), 200.0)
    np.testing.assert_array_equal(annots.duration, [150])
    with pytest.warns(RuntimeWarning, match=r"at or after the recording end"):
        annots = _convert_wfdb_anns_to_mne_annotations(_stage_annots([230, 260]), 200.0)
    assert len(annots) == 0
    # Exactly one epoch (6000 samples at 200 Hz) is left, although the seconds
    # 1053.995 - 1023.995 round to 29.999999999999886.
    annots = SimpleNamespace(
        chan=np.zeros(2, dtype=int),
        sample=np.array([0, 204799]),
        fs=200,
        aux_note=["N2", "W"],
    )
    annots = _convert_wfdb_anns_to_mne_annotations(annots, 210799 / 200)
    np.testing.assert_allclose(annots.duration, [1023.995, 30])


def test_pc18_last_stage_fits_the_resampled_recording(monkeypatch):
    import pandas as pd
    import wfdb

    from braindecode.preprocessing import Preprocessor, create_windows_from_events

    # 95.005 s at 200 Hz: resampling to 100 Hz rounds the sample count down.
    record = SimpleNamespace(
        p_signal=np.zeros((19001, 7)),
        units=["uV"] * 7,
        sig_name=[f"EEG{i}" for i in range(7)],
        fs=200,
    )
    monkeypatch.setattr(wfdb.io, "rdrecord", lambda *args, **kwargs: record)
    monkeypatch.setattr(wfdb, "rdann", lambda *args, **kwargs: _stage_annots([0, 30]))
    pc18 = PC18.__new__(PC18)
    pc18.info_df = pd.DataFrame({"Record": ["tr00-0001"], "Age": [50], "Sex": ["F"]})
    ds = pc18._load_raw(
        0,
        ["tr00-0001.mat"],
        "tr00-0001.arousal",
        True,
        [Preprocessor("resample", sfreq=100)],
    )
    np.testing.assert_array_equal(ds.raw.annotations.duration, [30, 60])
    windows = create_windows_from_events(
        BaseConcatDataset([ds]),
        0,
        0,
        window_size_samples=3000,
        window_stride_samples=3000,
    )
    assert len(windows) == 3  # one 30 s window in the first stage, two in the last


def test_pc18_refuses_unknown_subjects(monkeypatch, tmp_path):
    """An unknown subject was skipped, and the next recordings got the wrong one."""
    module = "braindecode.datasets.sleep_physio_challe_18"
    records = pd.DataFrame(
        [
            (subject, kind, "test", f"te{subject}.{kind}", "0")
            for subject in (0, 1)
            for kind in ("PSG", "Header")
        ],
        columns=["Subject", "Record type", "Split", "fname", "sha"],
    )
    records.to_csv(tmp_path / "records.csv", index=False)
    monkeypatch.setattr(f"{module}.PC18_RECORDS", tmp_path / "records.csv")
    monkeypatch.setattr(f"{module}._fetch_one", lambda fname, *args: fname)

    with pytest.raises(ValueError, match=r"Unknown subjects \[5000\]"):
        fetch_pc18_data([5000, 0, 1], path=tmp_path)
    paths = fetch_pc18_data([1, 0], path=tmp_path)
    assert [p[0] for p in paths] == ["te1.PSG", "te0.PSG"]
