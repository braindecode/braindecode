# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
import mne
import numpy as np
import pytest
from moabb.datasets import FakeDataset
from pandas import DataFrame

from braindecode.datasets import MOABBDataset
from braindecode.datasets.moabb import (
    BNCI2014_001,
    _fetch_and_unpack_moabb_data,
    _find_dataset_in_moabb,
)
from braindecode.preprocessing import create_windows_from_events


@pytest.fixture(scope="module")
def moabb_dataset():
    return FakeDataset(
        n_subjects=1, n_sessions=1, n_runs=1, stim=True, annotations=True
    )


def test_moabb_with_raw_moabb(moabb_dataset):
    dataset = MOABBDataset(moabb_dataset, subject_ids=[1])
    assert len(dataset.datasets) == 1
    assert len(dataset.datasets[0].raw.ch_names) == 4


def test_fetch_and_unpack_moabb_data(moabb_dataset):
    subject_id = [1]
    raws, description = _fetch_and_unpack_moabb_data(moabb_dataset, subject_id)

    assert len(raws) == 1
    assert len(description) == 1
    assert isinstance(raws[0], mne.io.BaseRaw)
    assert isinstance(description, DataFrame)


def test_fetch_and_unpack_moabb_data_with_dataset_load(moabb_dataset):
    subject_id = [1]

    cache_config = dict(
        save_raw=False,
        save_epochs=False,
        save_array=False,
        use=True,
        overwrite_raw=False,
        overwrite_epochs=False,
        overwrite_array=False,
        path=None,
    )
    dataset_load_kwargs = {
        "cache_config": cache_config,
    }
    raw, description = _fetch_and_unpack_moabb_data(
        moabb_dataset, subject_id, dataset_load_kwargs
    )

    assert len(raw) == 1
    assert len(description) == 1
    assert isinstance(raw[0], mne.io.BaseRaw)
    assert isinstance(description, DataFrame)


def test_find_dataset_in_moabb(moabb_dataset):
    found_dataset = _find_dataset_in_moabb(moabb_dataset.__class__.__name__)
    assert isinstance(found_dataset, FakeDataset)


def test_not_found_dataset_in_moabb():
    with pytest.raises(ValueError):
        _find_dataset_in_moabb("NotExistingDataset")


class _NonzeroFirstSampDataset(FakeDataset):
    """Two trials, at samples 200 and 600 of recordings that start at sample 500."""

    def _get_single_subject_data(self, subject):
        data = np.zeros((2, 1000))
        data[1, [200, 600]] = 1
        info = mne.create_info(["C3", "STI"], 100.0, ["eeg", "stim"])
        raw = mne.io.RawArray(data, info, first_samp=500, verbose="error")
        if not self.stim:
            raw.drop_channels(["STI"])
            raw.set_annotations(mne.Annotations([2.0, 6.0], 0.0, "left"))
        return {"0": {"0": raw}}


@pytest.mark.parametrize("stim", [True, False])
def test_moabb_annotations_with_nonzero_first_samp(stim):
    dataset = _NonzeroFirstSampDataset(
        event_list=("left",), n_subjects=1, n_sessions=1, n_runs=1, stim=stim
    )
    raw = MOABBDataset(dataset, subject_ids=[1]).datasets[0].raw
    events, _ = mne.events_from_annotations(raw, verbose="error")
    assert (events[:, 0] - raw.first_samp).tolist() == [200, 600]


class _IntervalDataset(FakeDataset):
    """Triggers at samples 1000 and 3000 (100 Hz); with interval (2, 6), MOABB's
    trials start at samples 1200 and 3200."""

    def _get_single_subject_data(self, subject):
        data = np.zeros((2, 6000))
        data[1, [1000, 3000]] = 1
        info = mne.create_info(["C3", "STI"], 100.0, ["eeg", "stim"])
        raw = mne.io.RawArray(data, info, verbose="error")
        if not self.stim:
            raw.drop_channels(["STI"])
            raw.set_annotations(mne.Annotations([10.0, 30.0], 0.0, "left"))
        return {"0": {"0": raw}}


def _trial_samples(stim, **dataset_load_kwargs):
    dataset = _IntervalDataset(
        event_list=("left",), n_subjects=1, n_sessions=1, n_runs=1, stim=stim
    )
    dataset.interval = [2, 6]
    kwargs = dataset_load_kwargs or None
    raw = MOABBDataset(dataset, [1], dataset_load_kwargs=kwargs).datasets[0].raw
    events, _ = mne.events_from_annotations(raw, verbose="error")
    return (events[:, 0] - raw.first_samp).tolist()


@pytest.mark.parametrize("stim", [True, False])
def test_moabb_interval_start_is_added_once(stim, tmp_path):
    assert _trial_samples(stim) == [1200, 3200]
    # MOABB's raw cache keeps no stim channel: write it, then read it
    cache = dict(use=True, save_raw=True, path=str(tmp_path))
    assert _trial_samples(stim, cache_config=cache) == [1200, 3200]
    assert _trial_samples(stim, cache_config=cache) == [1200, 3200]


def test_moabb_interval_start_with_a_custom_pipeline():
    from moabb.datasets.bids_interface import StepType
    from moabb.datasets.preprocessing import FixedPipeline, SetRawAnnotations

    annotate = SetRawAnnotations({"left": 1}, interval=[2, 6])
    with_step = FixedPipeline([(StepType.RAW, annotate)])
    assert _trial_samples(False, process_pipeline=with_step) == [1200, 3200]
    assert _trial_samples(False, process_pipeline=FixedPipeline([])) == [1200, 3200]


def test_BNCI2014_001():
    dataset = BNCI2014_001([1])
    assert len(dataset.datasets) == 12


class _BadSegmentDataset(FakeDataset):
    """Trials at samples 200 and 600 and an artifact at 4 s of a recording that starts
    at sample 500."""

    def _get_single_subject_data(self, subject):
        data = np.zeros((2, 1000))
        data[1, [200, 600]] = 1
        info = mne.create_info(["C3", "STI"], 100.0, ["eeg", "stim"])
        raw = mne.io.RawArray(data, info, first_samp=500, verbose="error")
        raw.set_meas_date(0)  # else MNE shifts the onsets each time they are set
        onsets, names = [4.0], ["BAD_artifact"]
        if not self.stim:
            raw.drop_channels(["STI"])
            onsets, names = [2.0, 4.0, 6.0], ["left", "BAD_artifact", "left"]
        raw.set_annotations(mne.Annotations(onsets, 0.5, names))
        return {"0": {"0": raw}}


@pytest.mark.parametrize("stim", [True, False])
@pytest.mark.parametrize("keep", [True, False])
def test_moabb_keeps_bad_annotations_on_request(stim, keep):
    dataset = _BadSegmentDataset(
        event_list=("left",), n_subjects=1, n_sessions=1, n_runs=1, stim=stim
    )
    dataset.interval = [0, 1]
    concat_ds = MOABBDataset(dataset, subject_ids=[1], keep_bad_annotations=keep)
    raw = concat_ds.datasets[0].raw
    bad = raw.annotations[raw.annotations.description == "BAD_artifact"]
    assert (bad.onset - raw.first_time).tolist() == ([4.0] if keep else [])
    # BAD segments are neither windows nor part of the inferred mapping
    metadata = create_windows_from_events(concat_ds).get_metadata()
    assert metadata["target"].tolist() == [0, 0]
    assert metadata["i_start_in_trial"].tolist() == [200, 600]
