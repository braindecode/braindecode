""".. _extract-universal-brain-features-from-five-recording-modalities:

Decode left and right flashes with Universal Brain
==================================================

A checkerboard flashes to the left or right of a participant's gaze.
Can you tell which side they saw from half a second of brain activity?
Does recording EEG and MEG together help?

Use two frozen Universal Brain encoders to predict the side of 103 flashes
in the MNE sample recording. Compare their predictions on the same trials,
inspect the errors and repeat the experiment **before** the flash.

The example runs on a CPU. The first run downloads one 128 MB FIF file
from `OpenNeuro ds000248 <https://openneuro.org/datasets/ds000248>`_
and two Tiny checkpoints (CC BY-NC 4.0). See the
`Universal Brain Model blog <https://aidemos.atmeta.com/universal-brain/blog/>`_
for the five recording methods.
"""

# %%
# Find the flash in the raw recording
# -----------------------------------
# This participant heard tones and saw checkerboards while EEG electrodes
# and MEG sensors recorded the same events. Inspect the recording in a
# :class:`~braindecode.datasets.RawDataset`.

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pooch
import torch
from mne.transforms import apply_trans
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch.utils.data import DataLoader

from braindecode.datasets import RawDataset, create_from_mne_epochs
from braindecode.models import UniversalBrainModel

filename = "sub-01_task-audiovisual_run-01_meg.fif"
recording = pooch.retrieve(
    f"https://s3.amazonaws.com/openneuro.org/ds000248/sub-01/meg/{filename}",
    known_hash="sha256:d92a44c6e6e62503ec75e9e07e70e9b650cf444bc0f0e8ff37e2bed162548966",
    path=pooch.os_cache("braindecode") / "universal-brain",
    fname=filename,
)
raw = mne.io.read_raw_fif(recording, verbose=False)
dataset = RawDataset(raw, description={"subject": "01", "task": "audiovisual"})
dataset

# %%
# In this FIF file, STI 014 codes 1 and 2 mark tones. Keep codes 3 and 4
# for left and right checkerboards. The blue traces show magnetometers,
# the teal traces EEG. The first marker is a left flash. Can you spot a
# difference at the next marker?

events = mne.find_events(dataset.raw, stim_channel="STI 014", verbose=False)
event_id = {"Left": 3, "Right": 4}
visual = events[np.isin(events[:, 2], list(event_id.values()))]
onsets = (visual[:, 0] - raw.first_samp) / raw.info["sfreq"]
blue, teal = "#205989", "#08766e"
with mne.use_log_level("WARNING"), mne.viz.use_browser_backend("matplotlib"):
    fig = raw.plot(
        start=64,
        duration=4.5,
        events=visual,
        event_id=event_id,
        picks=["EEG 057", "EEG 058", "MEG 2111", "MEG 2121"],
        color={"mag": blue, "eeg": teal},
        event_color={"Left": "#ae500e", "Right": "#724aa2"},
        scalings={"mag": 2e-12, "eeg": 40e-6},
        proj=False,
        show=False,
        show_scrollbars=False,
    )
    fig.set_size_inches(8, 3.8)

# %%
# What changes when the flash switches sides?
# --------------------------------------------
# Reserve the first 40 seconds for calibration. Start trials at 64 seconds
# to leave room for the filters. Drop bad channels and unused projectors,
# then resample the signals and event markers together. At 200 Hz, MNE's
# inclusive endpoint of 0.495 s gives exactly 100 samples on each side
# of the flash.

raw.pick(["meg", "eeg"], exclude="bads").del_proj()
with mne.use_log_level("WARNING"):
    raw.load_data().notch_filter([50, 60])
    raw.filter(0.1, 75)
    raw, markers = raw.resample(200, events=visual, method="polyphase")
epochs = mne.Epochs(
    raw,
    markers[onsets >= 64],
    event_id,
    tmin=-0.5,
    tmax=0.495,
    baseline=None,
    preload=True,
    verbose=False,
)
onsets = (epochs.events[:, 0] - raw.first_samp) / raw.info["sfreq"]

# %%
# Subtract the right-flash average from the left-flash average. The
# baseline correction applies only to this figure and the next. The
# classifier will see individual trials. On the EEG maps, follow the
# negative lobe in blue from 100 to 170 ms. The nose is at the top.
# The dashed line marks the flash. Each trace shows one sensor.

# sphinx_gallery_start_ignore
# sphinx_gallery_thumbnail_number = 2
# sphinx_gallery_end_ignore
left = epochs["Left"].average()
right = epochs["Right"].average()
contrast = mne.combine_evoked([left, right], weights=[1, -1])
contrast.apply_baseline((-0.2, 0), verbose=False)


def plot_response(kind, title, color):
    times = [0.1, 0.17, 0.25]
    response = contrast.copy().pick(kind)
    with mne.use_log_level("WARNING"):
        fig = response.plot_joint(
            title=title,
            times=times,
            show=False,
            ts_args={"time_unit": "ms", "spatial_colors": False, "xlim": (-100, 350)},
            topomap_args={"time_unit": "ms", "cmap": "RdBu_r", "contours": 4},
        )
    # MNE puts the sensor maps before the time series.
    ax = fig.axes[len(times)]
    plt.setp(ax.lines[: len(response.ch_names)], color=color, alpha=0.40, linewidth=0.9)
    ax.axvline(0, color="#aa520d", ls="--", lw=1.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Time from flash (ms)")
    plt.show()


plot_response("eeg", "EEG  ·  Left minus right", teal)

# %%
# Look at the magnetometers at the same times. The separation is already
# pronounced at 100 ms. These maps show fields at the sensors. Locating the
# underlying cortical sources would require a separate analysis.

plot_response("mag", "MEG magnetometers  ·  Left minus right", blue)

# %%
# Make two independent inputs per flash
# --------------------------------------
# A transformer can attend to the entire input. If we encoded the full
# second at once, the pre-flash features could use the response. Cut each
# trial in two **before** encoding. Braindecode keeps the windows in
# chronological order, with the same target for each pair.

with mne.use_log_level("WARNING"):
    windows = create_from_mne_epochs(
        [epochs],
        window_size_samples=100,
        window_stride_samples=100,
        drop_last_window=True,
        mapping={"Left": 0, "Right": 1},
        preload=True,
    )
windows

# %%
# Run the MEG encoder on the MNE sample recording
# -----------------------------------------------
# Choose the size and modality. Braindecode looks up the pinned checkpoint.
# Inspect the model below to see which weights came from pretraining.
# We'll call ``encode`` and train our own classifier, leaving the model's
# randomly initialized output layer unused.

meg = mne.pick_types(epochs.info, meg=True)
eeg = mne.pick_types(epochs.info, meg=False, eeg=True)
model = UniversalBrainModel.from_release(
    "tiny", modality="meg", n_chans=len(meg), n_outputs=2, n_times=100, sfreq=200
).eval()
model

# %%
# At each site on this Neuromag helmet, a magnetometer and two
# gradiometers share a position. Supply the position in MNI305 meters,
# the coil direction and two type indicators. Rotate the directions
# without translating them. For other systems, see the optional recording
# processor below.

coils = np.array([epochs.info["chs"][i]["loc"] for i in meg])
is_mag = np.array(epochs.get_channel_types(picks=meg)) == "mag"
head_to_mni = mne.read_trans(
    Path(mne.__file__).parent / "data/fsaverage/fsaverage-trans.fif"
)
device_to_mni = head_to_mni["trans"] @ epochs.info["dev_head_t"]["trans"]
xyz = apply_trans(device_to_mni, coils[:, :3])
directions = np.where(is_mag[:, None], coils[:, 9:12], coils[:, 3:6])
directions = apply_trans(device_to_mni, directions, move=False)
metadata = torch.tensor(
    np.column_stack((xyz, directions, is_mag, ~is_mag)), dtype=torch.float32
)

# %%
# Compare the same flash in EEG
# -----------------------------
# For EEG, Braindecode reads the positions directly from MNE channel
# information. Keep the electrodes in the same order as the signal rows.

eeg_model = UniversalBrainModel.from_release(
    "tiny",
    modality="eeg",
    chs_info=[epochs.info["chs"][i] for i in eeg],
    n_outputs=2,
    n_times=100,
    sfreq=200,
).eval()
eeg_model

# %%
# Prepare model inputs in the dataset
# -----------------------------------
# Fit the channel medians and interquartile ranges once on the calibration
# interval. Braindecode calls ``windows.transform`` on each half-second array.
# Split the scaled channels and attach the fixed coil geometry here. The
# original MNE data stay in physical units. The loader stacks the dictionaries
# into batches and keeps the label and window indices alongside them.

scaler = RobustScaler().fit(raw.get_data(tmax=40).T)


def prepare_window(window):
    x = scaler.transform(window.T).T.clip(-20, 20)
    return {
        "eeg": {"x": x[eeg]},
        "meg": {"x": x[meg], "channel_positions": metadata},
    }


windows.transform = prepare_window

# %%
# Which features should we keep?
# -------------------------------
# Tiny produces one **patch** vector per sensor for a half-second window
# and four **register** vectors that summarize the window. Each vector
# has 192 entries. Keep the input samples too, so we can measure what
# the encoder adds. Extract all three representations once, in small
# batches. Each array has axes (flash, before or after, features).


eeg_features, meg_features = defaultdict(list), defaultdict(list)
with torch.inference_mode():
    for batch, _, _ in DataLoader(windows, batch_size=8):
        for encoder, features in [(eeg_model, eeg_features), (model, meg_features)]:
            inputs = batch[encoder.modality]
            patches, registers = encoder.encode(**inputs)
            features["Samples"].append(inputs["x"])
            features["Patches"].append(patches)
            features["Registers"].append(registers)

for features, picks in [(eeg_features, eeg), (meg_features, meg)]:
    for name, batches in features.items():
        features[name] = torch.cat(batches).numpy().reshape(len(epochs), 2, -1)
    assert features["Patches"].shape == (len(epochs), 2, len(picks) * 192)
    assert features["Registers"].shape == (len(epochs), 2, 4 * 192)

# %%
# Fit a readout on labeled windows
# --------------------------------
# Hold out one of five consecutive blocks of flashes at a time. Keep
# training events more than 42 seconds from the test block to cover
# the windows and the temporal spread of the zero-phase filters.
# Every flash gets one held-out prediction from each classifier.

targets = windows.get_metadata()["target"].to_numpy().reshape(-1, 2)
labels = targets[:, 0]
assert np.all(targets == (epochs.events[:, 2:3] == event_id["Right"]))

splits = []
for test in np.array_split(np.arange(len(labels)), 5):
    train = np.flatnonzero(
        (onsets < onsets[test[0]] - 42) | (onsets > onsets[test[-1]] + 42)
    )
    splits.append((train, test))

# %%
# Fit a linear ridge classifier. Standardize each feature using only
# the training fold and set the penalty to the number of features so it
# scales with the input width. To combine EEG and MEG, concatenate their
# feature vectors for the same flash. This gives MEG more columns for
# samples and patches because it has more sensors.


def predict(features):
    probe = make_pipeline(
        StandardScaler(), RidgeClassifier(alpha=features.shape[1], solver="cholesky")
    )
    return cross_val_predict(probe, features, labels, cv=splits)


def compare(name, half):
    a = eeg_features[name][:, half]
    b = meg_features[name][:, half]
    return pd.DataFrame(
        {
            "EEG": predict(a),
            "MEG": predict(b),
            "EEG + MEG": predict(np.column_stack((a, b))),
        }
    )


# %%
# How many flashes did each classifier get right?
# -----------------------------------------------
# Count correct predictions out of 103 trials (52 left, 51 right).
# The first row uses the half-second before each flash. The remaining
# rows use the half-second starting at the flash.

predictions = compare("Patches", 1)
scores = pd.DataFrame(
    {
        "Before · patches": compare("Patches", 0).eq(labels, axis=0).sum(),
        "After · samples": compare("Samples", 1).eq(labels, axis=0).sum(),
        "After · registers": compare("Registers", 1).eq(labels, axis=0).sum(),
        "After · patches": predictions.eq(labels, axis=0).sum(),
    }
).T
scores.rename_axis(columns="Input")

# %%
# In this run, EEG patches improved on EEG samples by 22 trials (82 vs 60).
# MEG samples alone got 96 right, two more than MEG patches. The linear
# classifier did worse with registers than with patches for both modalities.
#
# **Why was the pre-flash score above half?** The side switched on 97 of
# 102 transitions. Activity from a previous trial could carry information
# about the next label. Zero-phase filtering can also spread the response
# back across onset. The control measures how much we can decode before
# time zero under this preprocessing. It cannot establish anticipation.

# %%
# When did adding EEG help?
# -------------------------
# Find the trials where the combined classifier changed the MEG patch
# prediction. Use the trigger as the answer key. The times let you find
# each of these trials again in MNE's raw browser.

trials = predictions.assign(Actual=labels).replace({0: "Left", 1: "Right"})
trials.index = np.round(onsets, 2)
trials.columns.name = "Time (s)"
changed = trials["MEG"] != trials["EEG + MEG"]
trials.loc[changed]

# %%
# Compare the top rows. Adding EEG corrected three left flashes that
# the MEG classifier called right, reducing those errors from five to
# two. The bottom rows are identical. The diagonal counts the correct
# predictions for each side. Both panels use the same color scale.

fig, axes = plt.subplots(1, 2, figsize=(8, 3.9), layout="constrained", sharey=True)
for ax, name in zip(axes, ["MEG", "EEG + MEG"], strict=True):
    pred = predictions[name]
    ConfusionMatrixDisplay.from_predictions(
        labels,
        pred,
        display_labels=["Left", "Right"],
        ax=ax,
        colorbar=False,
        cmap="Blues",
        im_kw={"vmin": 0, "vmax": np.bincount(labels).max()},
        text_kw={"fontsize": 20, "weight": "bold"},
    )
    ax.set_title(
        f"{name}   ·   {(pred == labels).sum()} / {len(labels)} correct",
        pad=12,
        weight="bold",
        color=blue,
    )
    ax.set_xlabel("Predicted side", labelpad=7)
    ax.tick_params(length=0, pad=6, labelsize=12)
    ax.spines[:].set_visible(False)
    ax.set_ylabel("Actual side" if ax is axes[0] else "")
plt.show()

# %%
# Did the classifier just follow the sequence?
# --------------------------------------------
# If we knew the previous answer, guessing the opposite side would get
# 97 of 102 transitions right. That rule fails whenever the side repeats.
# Inspect those five exceptions. Add one because the first difference
# compares trials zero and one.

repeats = np.flatnonzero(np.diff(labels) == 0) + 1
trials.iloc[repeats]

# %%
# The combined classifier got all five repeats right. Its predictions
# differ from the alternating rule, but five trials cannot rule out
# other timing cues. The combined patches also beat the MEG sample
# baseline by just one flash.
#
# This is a within-run comparison for one participant. The held-out
# blocks apply to the linear classifier. The model cards do not list the
# individual recordings used for encoder pretraining. To test transfer, hold
# out whole runs or participants and check the pretraining data too.

# %%
# Choose the processor for your recording
# ---------------------------------------
# The MNE steps above show how one helmet is wired. For another recording,
# the authors' optional processor can read the file, filter the continuous
# data and build the sensor metadata.
#
# This shortcut requires Python 3.12 or later and
# ``universal-brain==0.1.1``. See the
# `installation instructions <https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed#installation>`_.
# The processor calls the recording modality ``device``. Use the model's
# settings for both arguments. Start times and durations are in seconds.
#
# The processor needs the whole recording and the window start times.
# Call it once for all post-flash windows. A PyTorch ``StackDataset``
# pairs its input dictionaries with the same labels in onset order.
# The loader can then batch these inputs just like the ones above.
#
# .. code-block:: python
#
#     from torch.utils.data import StackDataset
#     from universal_brain import load_processor
#
#     processor = load_processor(model.size, device=model.modality)
#     inputs = processor(recording, starts=onsets, duration=0.5)
#     processed = StackDataset(StackDataset(**inputs), labels)
#     with torch.inference_mode():
#         for batch, y in DataLoader(processed, batch_size=8):
#             patches, registers = model.encode(**batch)
#
# The processor keeps the channel flagged as bad, so this MEG window
# has 306 channels and 306 patches. It also fits its scaler on the full
# recording. Use the explicit calibration split above if later windows
# must stay out of the fit.
#
# Use one modality per batch. ``from_release`` selects the pinned weights
# for each combination below. Follow the links to inspect the exact
# revisions. XTiny uses 6 layers of width 128. Tiny, Small and Base use
# 12 layers of width 192, 384 and 768 respectively.
#
# **EEG** uses one MNI305 xyz row per electrode and 100 samples per patch
# at 200 Hz. An MNE-readable file or Raw object supplies the channels.
#
# `EEG XTiny <https://huggingface.co/braindecode/universal-brain-base-eeg/tree/2ae52cbf5de17df0305ebe69c2f0e052e1dfaa0b>`_ ·
# `EEG Tiny <https://huggingface.co/braindecode/universal-brain-base-eeg/tree/e23c1e066efd5303606abd9cbfd8bdf6a4922c45>`_ ·
# `EEG Small <https://huggingface.co/braindecode/universal-brain-base-eeg/tree/35eca2f040eb6a82a01270a83fdc7aecfd628351>`_ ·
# `EEG Base <https://huggingface.co/braindecode/universal-brain-base-eeg/tree/34db2f19398923fa3c092f2ba5a401969c8ee87f>`_
#
# **MEG** uses 100 samples per patch at 200 Hz and eight numbers per
# channel. An MNE file or Raw object must include the sensor geometry.
#
# `MEG XTiny <https://huggingface.co/braindecode/universal-brain-base-meg/tree/0045ca6d65cb75c09af05ebaa900d1b32e06dc13>`_ ·
# `MEG Tiny <https://huggingface.co/braindecode/universal-brain-base-meg/tree/8a328ce9a0a52d1a12fb3be94fa2c0fd6fd196ca>`_ ·
# `MEG Small <https://huggingface.co/braindecode/universal-brain-base-meg/tree/4eb4c80ef0dde5ae09e4d4e16938fa3c3a20a9d5>`_ ·
# `MEG Base <https://huggingface.co/braindecode/universal-brain-base-meg/tree/05656e8831d6642c50bbefd504d6ee0bac27ae44>`_
#
# **iEEG** uses 250 samples per patch at 500 Hz. Provide an MNE file or
# Raw object with contact locations. The processor uses contact xyz, two
# DKT region IDs and a channel type. It can use atlas centroids for
# region-only contacts. Six contacts over one second give 12 patches.
#
# `iEEG XTiny <https://huggingface.co/braindecode/universal-brain-base-ieeg/tree/b932851b788c33612829a1522db4ad008a0818e5>`_ ·
# `iEEG Tiny <https://huggingface.co/braindecode/universal-brain-base-ieeg/tree/ce300ed189c1991b5739f67ca87de63a0eac59ad>`_ ·
# `iEEG Small <https://huggingface.co/braindecode/universal-brain-base-ieeg/tree/226df3db50618a39bc989aa2162a1a59493eda6c>`_ ·
# `iEEG Base <https://huggingface.co/braindecode/universal-brain-base-ieeg/tree/d5e382f7acd83706566b4b97999a78ae39eba306>`_
#
# **fMRI** uses two samples per patch at 1 Hz. Supply an HCP-ordered
# fsLR CIFTI dtseries. The tokenizer groups 91,282 grayordinates into
# 407 parcels, giving 814 patches in four seconds. Check anatomical
# order as well as the count. For NIfTI, see the volumetric example below.
#
# `fMRI XTiny <https://huggingface.co/braindecode/universal-brain-base-fmri/tree/d4b2bdcda0e1d3555ca0e706d72f22b4d8ee5e99>`_ ·
# `fMRI Tiny <https://huggingface.co/braindecode/universal-brain-base-fmri/tree/72d275f79da31beb48e15f4aec5f10c32634f5ef>`_ ·
# `fMRI Small <https://huggingface.co/braindecode/universal-brain-base-fmri/tree/ec4726ea6db582fd5c04501c886d64d6490fce8e>`_ ·
# `fMRI Base <https://huggingface.co/braindecode/universal-brain-base-fmri/tree/b3f54fb34b2084e98ed5009107ab5d7970ad80cf>`_
#
# **fNIRS** uses ten samples per patch at 5 Hz. Supply the file (for
# example SNIRF or NIRx HDR) so the processor can recover optode geometry.
# Each consecutive HbO/HbR pair shares source and detector metadata.
# With 22 pairs, 30 seconds give 330 patches.
#
# `fNIRS XTiny <https://huggingface.co/braindecode/universal-brain-base-fnirs/tree/b0ba45daa92a844c242af45cbcff051f73f94e09>`_ ·
# `fNIRS Tiny <https://huggingface.co/braindecode/universal-brain-base-fnirs/tree/a275dac3da0fb6e96aefd51f36b6a846030db3c9>`_ ·
# `fNIRS Small <https://huggingface.co/braindecode/universal-brain-base-fnirs/tree/e05d462c7d2ef88c1569b40d3888489bc0c964e9>`_ ·
# `fNIRS Base <https://huggingface.co/braindecode/universal-brain-base-fnirs/tree/1444a6e4133016d936f8014ded09282c5414af39>`_
#
# For iEEG and fNIRS, you can also provide xyz and separate integer ``channel_regions``
# (two DKT IDs per contact or optical channel) and ``channel_types`` (one type ID per
# channel). Use -1 for an unknown code.
#
# When supplying tensors directly, use ``x`` shaped (windows, channels, samples). For
# sensor modalities, pass ``channel_positions`` shaped (windows, channels, metadata
# columns). An all-minus-0.1 row marks padding, and ``ch_mask`` excludes channels. An
# HbO/HbR pair with one channel excluded is left out. For fMRI, omit sensor positions.
# Optional ``sample_times`` has shape (windows, samples, 2) with seconds and a binary
# real-sample flag. The default uses consecutive seconds from zero. The native
# iEEG and fMRI checkpoints include their DKT or fsLR tables. When training
# from scratch, provide these tables through ``set_atlas``.

# %%
# Decode grip force on a held-out ECoG run
# ----------------------------------------
# The authors' iEEG experiment predicts left-hand grip force from cortical activity
# measured during four recording runs in one participant. Install ``nemar`` and
# ``mne-bids`` for data access. Keep the force channel until you have computed one target
# per second. Pass only ECoG contacts to the encoder.
#
# .. code-block:: python
#
#     import mne_bids
#     import nemar
#     import numpy as np
#     import torch
#     from sklearn.linear_model import RidgeCV
#     from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
#     from sklearn.pipeline import make_pipeline
#     from sklearn.preprocessing import StandardScaler
#     from universal_brain import load_processor
#
#     from braindecode.models import UniversalBrainModel
#
#     root = "merk2022"
#     nemar.download(dataset="nm000405", subject="000", target_dir=root)
#     model = UniversalBrainModel.from_release("tiny", modality="ieeg").eval()
#     processor = load_processor(model.size, device=model.modality)
#
#     features, force, groups = [], [], []
#     for run in range(4):
#         path = mne_bids.BIDSPath(
#             root=root,
#             subject="000",
#             session="right",
#             task="force",
#             run=run,
#             description="1kHz",
#             datatype="ieeg",
#             suffix="ieeg",
#             extension=".vhdr",
#         )
#         raw = mne_bids.read_raw_bids(path, verbose=False)
#         starts = np.arange(0, raw.times[-1] - 1, 1.0)
#         rate = int(raw.info["sfreq"])
#         grip = raw.get_data(picks="MOV_LEFT_CLEAN")[0]
#         force.extend(grip[int(s * rate) : int(s * rate) + rate].mean() for s in starts)
#         groups.extend([run] * len(starts))
#         inputs = processor(raw.pick("ecog"), starts=starts, duration=1.0)
#         with torch.inference_mode():
#             for i in range(0, len(starts), 8):
#                 batch = {k: v[i : i + 8] for k, v in inputs.items()}
#                 patches, _ = model.encode(**batch)
#                 features.append(patches.flatten(1).numpy())
#
#     groups, force = np.asarray(groups), np.asarray(force)
#     probe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 7, 8)))
#     predictions = cross_val_predict(
#         probe, np.concatenate(features), force, groups=groups, cv=LeaveOneGroupOut()
#     )
#     for run in range(4):
#         held_out = groups == run
#         print(run, np.corrcoef(predictions[held_out], force[held_out])[0, 1])
#
# The original example used 757 windows. Held-out correlations were 0.75,
# 0.81, 0.80 and 0.85 for the four runs. Using
# the same splits and regression procedure, the authors' six-band power baseline averaged
# 0.77 and the raw-sample baseline averaged 0.49, compared with 0.80 for Tiny patch
# features. This tests transfer across runs of this participant. The corresponding EEG
# example uses blocked classification instead of continuous-target regression.

# %%
# Try another decoding task
# -------------------------
# For a worked comparison of raw samples, patch features and registers on three EEG
# decoding tasks, see `the EEG tutorial <https://braindecode.org/dev/auto_examples/applied_examples/plot_universal_brain_eeg.html>`_. The
# authors' CPU notebooks use Tiny for the following tasks. Each link includes data access,
# preprocessing and the evaluation split.
#
# - `EEG and MEG
#   <https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/tutorials/eeg_meg_decoding.ipynb>`_
#   decode left/right tones and checkerboards from one-second MNE sample trials.
# - `iEEG
#   <https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/tutorials/ieeg_decoding.ipynb>`_
#   predicts continuous grip force from ECoG. Fit the ridge regression on three runs and
#   predict the fourth.
# - `fNIRS
#   <https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/tutorials/fnirs_decoding.ipynb>`_
#   predicts age group from 30-second InterGenSynchrony windows. Hold out whole dyads,
#   then average predictions per participant.
# - `fMRI
#   <https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/tutorials/fmri_decoding.ipynb>`_
#   decodes animal images from four-second NOD windows with held-out runs. The processor
#   applies the hemodynamic delay.
# - `Volumetric fMRI
#   <https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/tutorials/fmri_volumetric.ipynb>`_
#   projects volumes onto fsLR before predicting age group in held-out participants.
