""".. _extract-universal-brain-features-from-five-recording-modalities:

EEG and MEG responses with Universal Brain
==========================================

A checkerboard flashes to the left of a participant's gaze. Follow one
flash from the MNE sample recording through the EEG and MEG sensors
to the features of two pretrained Universal Brain encoders.

Start with two raw traces. Average repeated flashes to see the visual
response, then return to one trial to compare what the encoders produce.
The last section shows how to switch to iEEG, fMRI or fNIRS.

The example runs on a CPU. The first run downloads one 128 MB FIF file
from `OpenNeuro ds000248 <https://openneuro.org/datasets/ds000248>`_
and two Tiny checkpoints (CC BY-NC 4.0). See the
`Universal Brain Model blog <https://aidemos.atmeta.com/universal-brain/blog/>`_
for the five recording methods.
"""

# %%
# Find the flash in the raw recording
# -----------------------------------
# MNE reads the stimulus channel alongside the signals. In this FIF file,
# STI 014 codes 1 and 2 mark left and right tones, and 3 and 4 mark left
# and right checkerboards. Subtract the recording's first sample to get
# seconds from the start of the file.

from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pooch
import torch
from mne.transforms import apply_trans
from sklearn.preprocessing import RobustScaler

from braindecode.models import UniversalBrainModel

filename = "sub-01_task-audiovisual_run-01_meg.fif"
recording = pooch.retrieve(
    f"https://s3.amazonaws.com/openneuro.org/ds000248/sub-01/meg/{filename}",
    known_hash="sha256:d92a44c6e6e62503ec75e9e07e70e9b650cf444bc0f0e8ff37e2bed162548966",
    path=pooch.os_cache("braindecode") / "universal-brain",
    fname=filename,
)
raw = mne.io.read_raw_fif(recording, verbose=False)
events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
onsets = (events[:, 0] - raw.first_samp) / raw.info["sfreq"]
flash = onsets[(events[:, 2] == 3) & (onsets >= 64)][0]

# %%
# Pick a posterior EEG electrode and a magnetometer. The shaded second
# straddles the flash. Dashed lines mark other stimuli. The electrode
# measures voltage in microvolts (µV) and the
# magnetometer measures magnetic field in femtotesla (fT).

blue, teal = "#235fa5", "#08786f"
start, stop = raw.time_as_index([64, 68.8])
traces, times = raw[["EEG 058", "MEG 2111"], start:stop]
fig, axes = plt.subplots(2, 1, figsize=(9, 3.8), sharex=True, layout="constrained")
for ax, trace, label, color in [
    (axes[0], traces[0] * 1e6, "EEG 058   ·   µV", blue),
    (axes[1], traces[1] * 1e15, "MEG 2111   ·   fT", teal),
]:
    ax.axvspan(flash - 0.5, flash + 0.5, color="#f5dfc5", alpha=0.6)
    ax.plot(times, trace, lw=1, color=color)
    ax.set_title(label, loc="left", color=color, weight="bold")
    ax.spines[:].set_visible(False)
    ax.set_xlim(times[0], times[-1])
    for t in onsets[(onsets >= times[0]) & (onsets <= times[-1])]:
        ax.axvline(t, color="0.7", ls="--", lw=1)
    ax.axvline(flash, color="#9c531a", lw=1.5)
axes[0].set_title(f"Left checkerboard at {flash:.2f} s", loc="right", color="#9c531a")
axes[1].set_xlabel("Time from start of recording (s)")
plt.show()

# %%
# What repeats across flashes?
# ----------------------------
# A single trace mixes the response with ongoing activity. Align the
# left-checkerboard trials and average them. Drop the two channels MNE
# flags as bad. Filter the continuous data and resample the event markers
# alongside it so time zero stays aligned with the flash.
#
# Reserve the first 40 seconds for scaling later in the example. Start
# after 64 seconds to leave a gap for the filter transition.

raw.pick(["meg", "eeg"], exclude="bads")
with mne.use_log_level("WARNING"):
    raw.load_data().notch_filter([50, 60])
    raw.filter(0.1, 75)
    raw, markers = raw.resample(200, events=events)
epochs = mne.Epochs(
    raw,
    markers[onsets >= 64],
    event_id={"Left checkerboard": 3},
    tmin=-0.5,
    tmax=0.495,
    baseline=None,
    proj=False,
    preload=True,
    verbose=False,
)
evoked = epochs.average().apply_baseline((-0.2, 0), verbose=False)
print(f"{len(epochs)} flashes × {len(epochs.times)} samples")

# %%
# Each line is one sensor's average over trials, after subtracting its
# pre-flash baseline. The vertical line and the head map show the same
# instant, 170 ms after onset. Read the maps from above, nose at the top.
# The two scales have different units.

# sphinx_gallery_start_ignore
# sphinx_gallery_thumbnail_number = 2
# sphinx_gallery_end_ignore
fig, axes = plt.subplots(
    2, 2, figsize=(9, 5), width_ratios=[2, 1], layout="constrained"
)
for row, kind, unit, scale, color in [
    (0, "eeg", "µV", 1e6, blue),
    (1, "mag", "fT", 1e15, teal),
]:
    view = evoked.copy().pick(kind).crop(-0.1, 0.4)
    ax, scalp = axes[row]
    ax.plot(view.times * 1000, view.data.T * scale, color=color, lw=0.8, alpha=0.42)
    ax.axvline(0, ls="--", color="0.5", lw=1)
    ax.axvline(170, color="#9c531a", lw=1.6)
    ax.set(xlim=(-100, 400), ylabel=unit)
    ax.set_title(
        "EEG" if kind == "eeg" else "MEG magnetometers",
        loc="left",
        color=color,
        weight="bold",
    )
    ax.spines[["right", "top"]].set_visible(False)
    field = view.data[:, view.time_as_index(0.17, use_rounding=True)[0]] * scale
    image, _ = mne.viz.plot_topomap(
        field, view.info, axes=scalp, show=False, cmap="RdBu_r", extrapolate="head"
    )
    fig.colorbar(image, ax=scalp, shrink=0.75, label=unit)
axes[1, 0].set_xlabel("Time from flash (ms)")
axes[0, 1].set_title("170 ms", color="#9c531a")
plt.show()

# %%
# In this recording the EEG traces spread apart around 170 ms. Look at
# the posterior electrodes, near the bottom of the map, for the largest
# negative deflection. The MEG field has both positive and negative lobes.
# The dots mark sensors. The colors interpolate between them. These are
# measurements at the scalp and helmet, not estimates of cortical sources.

# %%
# Run the MEG encoder on the MNE sample recording
# -----------------------------------------------
# Go back to the shaded second. Its first 100 samples precede the flash,
# and the next 100 follow it. The Tiny tokenizer makes one patch from each
# half. Scale each channel by its median and interquartile range from the
# calibration interval. Keep the physical units in the plots above.

scaler = RobustScaler().fit(raw.get_data(tmax=40).T)
trial = epochs.get_data(item=0)[0]
x = torch.tensor(scaler.transform(trial.T).T.clip(-20, 20), dtype=torch.float32)
meg = mne.pick_types(epochs.info, meg=True)
eeg = mne.pick_types(epochs.info, meg=False, eeg=True)
print(f"{len(eeg)} EEG, {len(meg)} MEG")

# %%
# A Neuromag helmet has one magnetometer and two gradiometers at each
# site. Position alone cannot distinguish them. Give the model each
# coil's position, direction and two indicators for its type. Transform
# positions into MNI305 meters and rotate directions without translating
# them. For other systems, see the recording processor below.

coils = np.array([epochs.info["chs"][i]["loc"] for i in meg])
is_mag = np.array(epochs.get_channel_types(picks=meg)) == "mag"
head_to_mni = mne.read_trans(
    Path(mne.__file__).parent / "data/fsaverage/fsaverage-trans.fif"
)
device_to_mni = head_to_mni["trans"] @ epochs.info["dev_head_t"]["trans"]
xyz = apply_trans(device_to_mni, coils[:, :3])
directions = np.where(is_mag[:, None], coils[:, 9:12], coils[:, 3:6])
directions = apply_trans(device_to_mni, directions, move=False)
metadata = np.column_stack((xyz, directions, is_mag, ~is_mag))

# %%
# Choose a size and a recording modality. Braindecode looks up the exact
# checkpoint revision. The encoder returns a feature vector for each
# patch and four register vectors for the entire second.

model = UniversalBrainModel.from_release("tiny", modality="meg", n_outputs=2).eval()
with torch.inference_mode():
    meg_patches, meg_registers = model.encode(
        x[None, meg], channel_positions=torch.tensor(metadata[None], dtype=x.dtype)
    )
print("MEG patches:", tuple(meg_patches.shape))
print("Registers:", tuple(meg_registers.shape))

# %%
# Compare the same flash in EEG
# -----------------------------
# For EEG, Braindecode reads electrode positions directly from MNE channel
# information. Pass the channels in the same order as the signal rows.

electrodes = [epochs.info["chs"][i] for i in eeg]
eeg_model = UniversalBrainModel.from_release(
    "tiny", modality="eeg", chs_info=electrodes
).eval()
with torch.inference_mode():
    eeg_patches, eeg_registers = eeg_model.encode(x[None, eeg])
print("EEG patches:", tuple(eeg_patches.shape))
print("Registers:", tuple(eeg_registers.shape))

# %%
# The 305 MEG channels produce 610 patches, while 59 EEG electrodes
# produce 118. Both encoders return four registers of width 192. A linear
# readout would see 768 register features in either case. Equal widths
# alone do not imply that the same classifier works on both modalities.

assert meg_patches.shape == (1, 610, 192)
assert eeg_patches.shape == (1, 118, 192)
for registers in (meg_registers, eeg_registers):
    assert registers.shape == (1, 4, 192)

# %%
# Where do the patch features change?
# -----------------------------------
# Compare each sensor's two patch vectors with cosine distance. A value
# near zero means the vectors point in similar directions. Select just
# the MEG magnetometers to avoid plotting three coils at the same site.
# The color scale spans the observed distances across both modalities.


def patch_distance(patches):
    before, after = patches[0].unflatten(0, (-1, 2)).unbind(1)
    return (1 - torch.cosine_similarity(before, after)).numpy()


eeg_distance = patch_distance(eeg_patches)
meg_distance = patch_distance(meg_patches)[is_mag]
distances = np.r_[eeg_distance, meg_distance]
fig, axes = plt.subplots(1, 2, figsize=(8, 4.4), layout="constrained")
for ax, kind, title, color, distance in [
    (axes[0], "eeg", "EEG", blue, eeg_distance),
    (axes[1], "mag", "MEG magnetometers", teal, meg_distance),
]:
    image, _ = mne.viz.plot_topomap(
        distance,
        evoked.copy().pick(kind).info,
        axes=ax,
        show=False,
        cmap="YlGnBu",
        vlim=(distances.min(), distances.max()),
        contours=0,
        extrapolate="head",
    )
    ax.set_title(title, color=color, weight="bold")
bar = fig.colorbar(image, ax=axes, location="bottom", shrink=0.8, aspect=45)
bar.set_label("Cosine distance between pre-flash and post-flash patches")
plt.show()

# %%
# Compare these maps with the 170 ms maps. The first pair showed the
# signed field averaged over many trials. This pair shows a change in
# feature direction over a single trial. Attention mixes both halves
# and all channels, so a large distance cannot tell us where the visual
# response started or how accurately the model can decode it.
#
# **Try it.** Replace ``item=0`` with ``item=1`` and rerun the encoding
# steps. Which patterns persist across two presentations of the same
# stimulus?

# %%
# Choose the processor for your recording
# ---------------------------------------
# The MNE steps above show how one helmet is wired. For another recording,
# the authors' optional processor can read the file, filter the continuous
# data and build the sensor metadata. Do this once, before passing batches
# to the encoder. It needs access to the whole recording, while a network
# layer sees only the windows in its batch.
#
# This shortcut requires Python 3.12 or later and
# ``universal-brain==0.1.1``. See the
# `installation instructions <https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed#installation>`_.
# The processor calls the recording modality ``device``. Use the model's
# settings for both arguments. Start times and durations are in seconds.
#
# .. code-block:: python
#
#     from universal_brain import load_processor
#
#     processor = load_processor(model.size, device=model.modality)
#     inputs = processor(recording, starts=[flash - 0.5], duration=1.0)
#     with torch.inference_mode():
#         patches, registers = model.encode(**inputs)
#
# The processor keeps the channel flagged as bad, so this MEG window
# has 306 channels and 612 patches. It also fits its scaler on the full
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
# Fit a readout on labeled windows
# --------------------------------
# Use the two-output MEG model above. Split the recordings by participant
# or by run before preprocessing, then prepare train and test windows
# separately.
# Here ``train_inputs`` and ``test_inputs`` are processor
# dictionaries and ``y_train`` contains one integer class label per training window.
#
# .. code-block:: python
#
#     from braindecode import EEGClassifier
#
#     model.encoder.requires_grad_(False)
#     clf = EEGClassifier(model, classes=[0, 1], train_split=None, max_epochs=5)
#     clf.fit(train_inputs, y_train)
#     predictions = clf.predict(test_inputs)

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
