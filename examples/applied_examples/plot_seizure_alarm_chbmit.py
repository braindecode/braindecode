""".. _seizure-alarm-chbmit:

Seizure alarm on CHB-MIT, scored with SzCORE
============================================

This tutorial trains a seizure detector on two patients of the CHB-MIT Scalp
EEG Database [1]_. We choose an alarm threshold on a third patient and apply
it once to a fourth. We use :func:`braindecode.training.szcore_event_scores`
to measure how many seizures we detect and how often we raise false alarms
over complete recordings, including those without seizures [2]_.

We read eleven EDF files (about 420 MB) directly from PhysioNet. We do not use
:class:`braindecode.datasets.CHBMIT`, which downloads a 21.7 GB BIDS archive.
"""
# Authors: Aayushya Patel <67443596+ptlnextdoor@users.noreply.github.com>
#
# License: BSD (3-clause)

######################################################################
# Download the recordings
# -----------------------
#
# Each record has a known SHA-256 hash, so ``pooch`` downloads it once and
# checks it. The seizure times, in seconds from the start of each record, come
# from the ``chbNN-summary.txt`` files of the database. Patients ``chb01`` and
# ``chb02`` train the model, ``chb03`` calibrates the threshold and ``chb05`` tests
# it. When extending the split, keep ``chb01`` and ``chb21`` together. They are
# two visits by the same patient.

from pathlib import Path

import mne
import pooch

URL = "https://physionet.org/files/chbmit/1.0.0"
CACHE = Path(mne.get_config("MNE_DATA", "~/mne_data")).expanduser() / "chbmit"

# record: (seizure onset, seizure offset, SHA-256)
TRAIN = {
    "chb01_18": (1720, 1810, "da6c386c78d6f8348b38886b90bf67e4dc2e6f26e5eb657c1920d612fc0651b5"),
    "chb01_21": (327, 420, "ceb3e5c3e6d513ed8894d6d5d5fd4599c5650e98a1a1c960660b0031b720e559"),
    "chb01_26": (1862, 1963, "c70832d28f4e2905e5f0179fdb7d5ec24c4f24006adf6a9905b60072a75cc630"),
    "chb02_16": (130, 212, "b50345b4b7d35d2735e3d2fc5f7df3e39a60916a881a11f2cd40337e529ea3fa"),
}  # fmt: skip
# record: (list of seizure intervals in seconds, SHA-256)
CALIBRATION = {
    "chb03_01": ([(362, 414)], "74f1ebc1334c4d52a132513c8ecab03d15d5b8ecbd91c7fdc71346bf69797d02"),
    "chb03_02": ([(731, 796)], "de8bdcd1f1edd0da5b56d97056ddee16b95d98f6a9ee1d5759342f3cae6b8d22"),
    "chb03_05": ([], "6e400cf6457c5045d5783b188b9dd4362e267967f74d356f4f43923ccd7248ec"),
}  # fmt: skip
TEST = {
    "chb05_05": ([], "531c827d7cfe28f6fb7de1fade314427421e6ac7dee5591c5e0dd5caeb3aa5e0"),
    "chb05_06": ([(417, 532)], "8a15d8871289ff5947136c2bbd4482af9a9ac30d402efd3357993b064e86a2fd"),
    "chb05_13": ([(1086, 1196)], "2691a118f880811b0c74b9314bbae7a659870325932c32a08b0a569f5ff29a81"),
    "chb05_16": ([(2317, 2413)], "9a608a87f85378a59cd149d26addf2946e334148380d955e710fd3eb14341074"),
}  # fmt: skip


def fetch(record, sha256):
    return pooch.retrieve(
        f"{URL}/{record[:5]}/{record}.edf",
        known_hash=f"sha256:{sha256}",
        fname=f"{record}.edf",
        path=CACHE,
    )


######################################################################
# Load and preprocess
# -------------------
#
# We keep the 18 bipolar channels of the longitudinal montage that all four
# patients share. MNE renames the duplicated ``T8-P8`` channel to ``T8-P8-0``
# and ``T8-P8-1``, so we read the whole file and then pick the channels.
#
# A seizure is rare, so we train on the seizure plus 300 s on each side of it,
# and we keep calibration and test records whole to count false alarms over
# all recorded hours. We resample to 128 Hz offline and convert volts to
# microvolts. Only the alarm filters below are causal.

from braindecode.datasets import BaseConcatDataset, RawDataset

CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8-0", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]  # fmt: skip
SFREQ = 128
MARGIN_S = 300


def load(record, sha256, seizure=None):
    raw = mne.io.read_raw_edf(fetch(record, sha256), preload=True, verbose="error")
    raw.pick(CHANNELS)
    if seizure is not None:
        onset, offset = seizure
        tmin = max(0, onset - MARGIN_S)
        raw.crop(tmin, min(offset + MARGIN_S, raw.times[-1]))
        onset, offset = onset - tmin, offset - tmin
    raw.resample(SFREQ)
    raw.apply_function(lambda x: x * 1e6)
    if seizure is None:
        return RawDataset(raw, {"record": record})
    # One annotation per stretch, so that the windower can sample each class.
    stretches = [
        ("background", 0, onset),
        ("seizure", onset, offset),
        ("background", offset, raw.times[-1]),
    ]
    stretches = [(d, a, b) for d, a, b in stretches if b > a]
    raw.set_annotations(
        mne.Annotations(
            onset=[a for _, a, _ in stretches],
            duration=[b - a for _, a, b in stretches],
            description=[d for d, _, _ in stretches],
        )
    )
    return RawDataset(raw, {"record": record})


train_set = BaseConcatDataset(
    [load(r, sha, (start, stop)) for r, (start, stop, sha) in TRAIN.items()]
)

######################################################################
# Training windows
# ----------------
#
# We cut 4 s windows. The stride differs per class: 1 s inside a seizure and
# 5 s in the background, which balances the classes in the training set.

from braindecode.preprocessing import create_windows_from_events

train_windows = create_windows_from_events(
    train_set,
    window_size_samples=4 * SFREQ,
    window_stride_samples={"seizure": SFREQ, "background": 5 * SFREQ},
    mapping={"background": 0, "seizure": 1},
    on_last_window="drop",
    preload=True,
)
labels = [y for _, y, _ in train_windows]
print(f"{len(labels)} training windows, {sum(labels)} of them in a seizure")

######################################################################
# Train a model
# -------------
#
# :class:`braindecode.models.ShallowFBCSPNet` is a small convolutional network
# that trains in seconds on a CPU. We train it for 15 epochs and do not tune it,
# because the tutorial focuses on the scoring.

import torch

from braindecode import EEGClassifier
from braindecode.models import ShallowFBCSPNet
from braindecode.util import set_random_seeds

set_random_seeds(seed=0, cuda=False)
clf = EEGClassifier(
    ShallowFBCSPNet,
    module__n_chans=len(CHANNELS),
    module__n_outputs=2,
    module__n_times=4 * SFREQ,
    module__final_conv_length="auto",
    optimizer=torch.optim.AdamW,
    optimizer__lr=1e-3,
    batch_size=64,
    max_epochs=15,
    train_split=None,
    device="cpu",
    verbose=0,
)
clf = clf.fit(train_windows, y=None)

######################################################################
# Alarm post-processing
# ---------------------
#
# On each full record we slide 4 s windows with a 2 s stride and take the
# probability of the seizure class. Two causal filters smooth the scores: the
# mean of the last 5 scores, then the minimum of the last 3 means. We reset
# both filters at each file boundary. The first full result is available
# after seven windows, at 16 s. We timestamp each decision at the end of its
# input window and hold it for up to 2 s, stopping at the end of the file.

import numpy as np
import pandas as pd

from braindecode.preprocessing import create_fixed_length_windows

WINDOW_S, STRIDE_S = 4, 2


def smoothed_scores(record, sha256):
    dataset = load(record, sha256)
    duration = dataset.raw.n_times / SFREQ
    windows = create_fixed_length_windows(
        BaseConcatDataset([dataset]),
        window_size_samples=WINDOW_S * SFREQ,
        window_stride_samples=STRIDE_S * SFREQ,
        on_last_window="drop",
        preload=True,
    )
    prob = clf.predict_proba(windows)[:, 1]
    ends = windows.get_metadata()["i_stop_in_trial"].to_numpy() / SFREQ
    score = pd.Series(prob, index=ends).rolling(5).mean().rolling(3).min()
    return score, duration


######################################################################
# Choose a threshold on the calibration patient
# ---------------------------------------------
#
# :func:`~braindecode.training.szcore_event_scores` scores one recording.
# By default it merges events less than 90 s apart and splits events longer
# than 300 s. A detection requires overlap with a reference extended by 30 s
# before and 60 s after. We sum counts and durations within the patient,
# including the filter warm-up and recordings with no seizures.

from braindecode.training import szcore_event_scores


def pooled_scores(records, scores, threshold):
    tp = n_ref = fp = hours = 0
    for name, (reference, _) in records.items():
        score, duration = scores[name]
        alarms = score.index[(score > threshold) & (score.index < duration)]
        events = np.c_[alarms, np.minimum(alarms + STRIDE_S, duration)]
        result = szcore_event_scores(reference, events, duration)
        tp += result["tp"]
        n_ref += result["n_ref_events"]
        fp += result["fp"]
        hours += duration / 3600
    return {
        "threshold": threshold,
        "detected seizures": f"{tp}/{n_ref}",
        "sensitivity": tp / n_ref if n_ref else np.nan,
        "F1": 2 * tp / (n_ref + tp + fp) if n_ref or fp else np.nan,
        "hours": hours,
        "false alarms": fp,
        "false alarms per hour": fp / hours,
        "false alarms per day": 24 * fp / hours,
    }


######################################################################
# We reuse the same scores at every threshold. Choose the highest event F1,
# breaking ties by fewer false alarms and then the higher threshold.

calibration = {r: smoothed_scores(r, sha) for r, (_, sha) in CALIBRATION.items()}
table = pd.DataFrame(
    [pooled_scores(CALIBRATION, calibration, t) for t in (0.5, 0.7, 0.8, 0.9, 0.95)]
)
best = table.sort_values(
    ["F1", "false alarms", "threshold"], ascending=[False, True, False]
).iloc[0]
threshold = best["threshold"]
print("Calibration (chb03)")
print(table.round(3).to_string(index=False))

######################################################################
# Evaluate once on the test patient
# ---------------------------------
#
# Keep the chosen threshold fixed. The daily rate extrapolates from four
# selected hours. With one seed and three test seizures in one patient, this
# exercise illustrates the protocol and cannot establish clinical performance.

test = {r: smoothed_scores(r, sha) for r, (_, sha) in TEST.items()}
result = pooled_scores(TEST, test, threshold)
print("Test (chb05)")
print(pd.DataFrame([result]).round(3).to_string(index=False))

######################################################################
# Look at one record
# ------------------
#
# Panel A labels each calibration threshold with its detected seizure count.
# Panel B shows the selected threshold on a test recording, with the annotated
# seizure shaded.

import matplotlib.pyplot as plt

BLUE, VERMILION, GREY, INK = "#0072B2", "#D55E00", "#7F7F7F", "#14181F"
# MOABB, imported by ``braindecode.datasets``, sets a seaborn style when it is
# imported, so we go back to the matplotlib defaults before our own settings.
plt.rcdefaults()
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
    }
)

fig, (ax_sweep, ax_trace) = plt.subplots(
    1, 2, figsize=(9.5, 3.4), gridspec_kw={"width_ratios": [1, 1.9]}
)
ax_sweep.plot(
    table["threshold"], table["false alarms per hour"], color=BLUE, marker="o"
)
for t, fa, n_detected in zip(
    table["threshold"], table["false alarms per hour"], table["detected seizures"]
):
    ax_sweep.annotate(
        n_detected,
        xy=(t, fa),
        xytext=(0, 7),
        textcoords="offset points",
        color=INK,
        fontsize=8.5,
        ha="center",
    )
ax_sweep.axvline(threshold, color=GREY, linestyle="--", linewidth=0.9)
ax_sweep.set_ylim(0, max(1, 1.2 * table["false alarms per hour"].max()))
ax_sweep.set_xlabel("Alarm threshold")
ax_sweep.set_ylabel("False alarms per hour")
ax_sweep.grid(axis="y", color="#EAEAEA", linewidth=0.7)
ax_sweep.set_axisbelow(True)
ax_sweep.set_title("A  Calibration on chb03", loc="left", fontweight="bold", color=INK)

score, duration = test["chb05_13"]
for onset, offset in TEST["chb05_13"][0]:
    ax_trace.axvspan(
        onset, offset, color=VERMILION, alpha=0.18, linewidth=0, label="Seizure"
    )
ax_trace.step(score.index, score, where="post", color=BLUE, linewidth=1.0)
ax_trace.axhline(
    threshold,
    color=GREY,
    linestyle="--",
    linewidth=0.9,
    label=f"Threshold ({threshold})",
)
ax_trace.legend(loc="upper right", ncols=2, frameon=False, fontsize=8.5)
ax_trace.set_xlim(0, duration)
ax_trace.set_ylim(0, 1.2)
ax_trace.set_yticks([0, 0.5, 1])
ax_trace.set_xlabel("Time in the record (s)")
ax_trace.set_ylabel("Smoothed seizure score")
ax_trace.set_title("B  Test on chb05_13", loc="left", fontweight="bold", color=INK)
fig.tight_layout()
plt.show()

######################################################################
# References
# ----------
#
# .. [1] Shoeb, A. (2009). Application of Machine Learning to Epileptic Seizure
#        Onset Detection and Treatment. PhD thesis, Massachusetts Institute of
#        Technology. Data: Guttag, J. (2010). CHB-MIT Scalp EEG Database.
#        PhysioNet. https://doi.org/10.13026/C2K01R
#
# .. [2] Dan, J. et al. (2025). SzCORE: seizure community open-source research
#        evaluation framework for the validation of electroencephalography-based
#        automated seizure detection algorithms. Epilepsia 66, 14-24.
#        https://doi.org/10.1111/epi.17843
