# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Serialization, runtime, and range-validation contracts for preprocessors/samplers."""

from __future__ import annotations

import json

import mne
import numpy as np
import pandas as pd
import pytest
from pydantic import PositiveInt

from braindecode import preprocessing as prep
from braindecode import samplers as smp
from braindecode._validation import Probability


@pytest.mark.parametrize(
    "preprocessor",
    [
        prep.Preprocessor("crop", tmax=2.0, include_tmax=False, apply_on_array=False),
        prep.Preprocessor(prep.exponential_moving_standardize, factor_new=0.1),
        prep.Preprocessor(
            prep.filterbank,
            frequency_bands=[[4.0, 8.0]],
            apply_on_array=False,
            verbose="error",
        ),
        prep.Crop(tmin=0.1, tmax=1.5, include_tmax=False),
        prep.Filter(l_freq=4.0, h_freq=30.0, verbose="error"),
        prep.SetEEGReference(ref_channels="average", verbose="error"),
        prep.AnnotateAmplitude(peak=1e-4, verbose="error"),
    ],
    ids=[
        "fn_crop",
        "fn_ems",
        "fn_filterbank",
        "Crop",
        "Filter",
        "SetEEGReference",
        "AnnotateAmplitude",
    ],
)
def test_preprocessor_roundtrip_and_apply_parity(preprocessor):
    payload = json.loads(json.dumps(preprocessor.serialize()))
    restored = prep.Preprocessor.deserialize(payload)
    assert restored == preprocessor
    data = np.random.default_rng(0).standard_normal((2, 400)) * 1e-5
    data[0, 50] = 1e-2
    info = mne.create_info(["C3", "C4"], 100.0, "eeg")
    raw = mne.io.RawArray(data, info, verbose="error")
    exp, act = preprocessor.apply(raw.copy()), restored.apply(raw.copy())
    exp_x, act_x = exp.get_data(), act.get_data()
    assert act.ch_names == exp.ch_names
    assert act.info["sfreq"] == exp.info["sfreq"]
    np.testing.assert_array_equal(act_x, exp_x)
    assert list(act.annotations.description) == list(exp.annotations.description)
    assert not np.array_equal(act_x, data) or len(act.annotations) > 0


def test_preprocessor_and_sampler_range_validation():
    class _CustomPrep(prep.Preprocessor):
        def __init__(self, width: PositiveInt = 4, prob: Probability = 0.5):
            super().__init__(fn="crop", apply_on_array=False)
            self.width, self.prob = width, prob

    assert _CustomPrep(2, 1.0).width == 2
    md = pd.DataFrame(
        {"i_dataset": [0, 0, 1, 1], "i_start_in_trial": [0, 9, 0, 9], "target": 0}
    )
    x, dist_kw = np.ones((1, 4)), {"num_replicas": 1, "rank": 0}
    for call in (
        lambda: _CustomPrep(width=0),
        lambda: _CustomPrep(prob=1.5),
        lambda: prep.EEGPrep(resample_to=0),
        lambda: prep.Resampling(sfreq=-10.0),
        lambda: prep.RemoveFlatChannels(max_flatline_duration=0),
        lambda: prep.RemoveDrifts(attenuation=0),
        lambda: prep.RemoveBadChannels(corr_threshold=1.5),
        lambda: prep.RemoveBadChannelsNoLocs(window_len=0),
        lambda: prep.RemoveBursts(cutoff=0),
        lambda: prep.RemoveBadWindows(window_overlap=1.0),
        lambda: prep.exponential_moving_standardize(x, factor_new=0.0),
        lambda: prep.exponential_moving_standardize(x, init_block_size=0),
        lambda: prep.exponential_moving_demean(x, factor_new=1.5),
        lambda: smp.GroupedBatchSampler(["a"], {"a": 1}, num_replicas=0),
        lambda: smp.SequenceSampler(md, n_windows=0, n_windows_stride=1),
        lambda: smp.SequenceSampler(md, n_windows=1, n_windows_stride=0),
        lambda: smp.BalancedSequenceSampler(md, n_windows=0, n_sequences=2),
        lambda: smp.BalancedSequenceSampler(md, n_windows=1, n_sequences=0),
        lambda: smp.RelativePositioningSampler(md, tau_pos=0, tau_neg=5, n_examples=2),
        lambda: smp.RelativePositioningSampler(md, tau_pos=5, tau_neg=-1, n_examples=2),
        lambda: smp.RelativePositioningSampler(md, tau_pos=5, tau_neg=5, n_examples=0),
        lambda: smp.DistributedRelativePositioningSampler(md, 5, 5, -1, **dist_kw),
    ):
        with pytest.raises(ValueError, match="invalid "):
            call()
