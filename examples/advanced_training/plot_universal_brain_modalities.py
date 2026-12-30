""".. _extract-universal-brain-features-from-five-recording-modalities:

Universal Brain across five modalities
======================================

What changes when you record the same second with 60 EEG electrodes and
306 MEG channels? Extract features from both signals, then choose the
inputs for intracranial EEG, fMRI or fNIRS.

.. image:: /_static/model/universal_brain_modalities.webp
    :alt: EEG electrodes, an MEG helmet, intracranial contacts, MRI slices and optical sensors
    :class: dark-light mb-3
    :width: 100%

The first two views show sensor positions from the MNE sample recording
on a template head. The other three illustrate the recording methods.
See the `Universal Brain Model blog <https://aidemos.atmeta.com/universal-brain/blog/>`_
for a tour of the five devices.

Each modality has its own input projection. At a given model size they feed
a shared transformer. **Patch tokens** retain a channel and time index.
Four **register tokens** summarize the entire window. We will see why the
second representation has the same width even when the sensor counts differ.

You can run this example on a CPU. The first run downloads a 128 MB FIF file
and two Tiny checkpoints. The weights are licensed under CC BY-NC 4.0.
"""

# %%
# Run the MEG encoder on the MNE sample recording
# -----------------------------------------------
# Start with the one recording that contains both signals. Keep all channels,
# including the two marked bad, to inspect the complete input layout. For
# decoding, inspect bad channels and exclude them or pass a channel mask.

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
raw = mne.io.read_raw_fif(recording, verbose=False).pick(["meg", "eeg"], exclude=[])
print(*raw.info["bads"], sep="\n")

# %%
# Match the tokenizer's 200 Hz sampling rate. Filter the continuous signal
# before cropping to avoid filtering a one-second segment in isolation.
# Use only the first 40 seconds to estimate each channel's median and
# interquartile range. The window starts 65 seconds into the recording.

with mne.use_log_level("WARNING"):
    raw.load_data().notch_filter([50, 60], picks="all")
    raw.filter(0.1, 75, picks="all").resample(200)

scaler = RobustScaler().fit(raw.get_data(tmax=40).T)
window = raw.get_data(tmin=65, tmax=66)
x = torch.tensor(scaler.transform(window.T).T.clip(-20, 20), dtype=torch.float32)
print("Input:", tuple(x.shape))

# %%
# Describe the sensors
# --------------------
# Transform the sensors from the device frame through the head frame into
# MNI305 coordinates in meters. Each site on this helmet has one magnetometer
# and two planar gradiometers. Their positions coincide, so the MEG tokenizer
# also needs a direction and two indicators for the coil type. Rotate direction
# vectors without translating them.

meg = mne.pick_types(raw.info, meg=True, exclude=[])
coils = np.array([raw.info["chs"][i]["loc"] for i in meg])
is_mag = np.array(raw.get_channel_types(picks=meg)) == "mag"
head_to_mni = mne.read_trans(
    Path(mne.__file__).parent / "data/fsaverage/fsaverage-trans.fif"
)
device_to_mni = head_to_mni["trans"] @ raw.info["dev_head_t"]["trans"]
xyz = apply_trans(device_to_mni, coils[:, :3])
directions = np.where(is_mag[:, None], coils[:, 9:12], coils[:, 3:6])
directions = apply_trans(device_to_mni, directions, move=False)
metadata = np.column_stack((xyz, directions, is_mag, ~is_mag))
print("MEG metadata:", metadata.shape)

# %%
# Each half-second patch contains 100 samples. The first two tokens belong
# to the first channel, the next two to the second channel, and so on.
# Use ``encode`` to read the features before the task-specific head.

model = UniversalBrainModel.from_pretrained(
    "braindecode/universal-brain-base-meg",
    revision="8a328ce9a0a52d1a12fb3be94fa2c0fd6fd196ca",
    n_outputs=2,
).eval()
with torch.inference_mode():
    meg_patches, meg_registers = model.encode(
        x[None, meg], channel_positions=torch.tensor(metadata[None], dtype=x.dtype)
    )
print("Patches:", tuple(meg_patches.shape))
print("Registers:", tuple(meg_registers.shape))

# %%
# Compare the same second of EEG
# ------------------------------
# For EEG, Braindecode can read electrode positions directly from the MNE
# channel information. Keep the electrode order identical to the signal order.

eeg = mne.pick_types(raw.info, eeg=True, exclude=[])
electrodes = [raw.info["chs"][i] for i in eeg]
eeg_model = UniversalBrainModel.from_pretrained(
    "braindecode/universal-brain-base-eeg",
    revision="e23c1e066efd5303606abd9cbfd8bdf6a4922c45",
    chs_info=electrodes,
    n_outputs=2,
).eval()
with torch.inference_mode():
    eeg_patches, eeg_registers = eeg_model.encode(x[None, eeg])
print("Patches:", tuple(eeg_patches.shape))
print("Registers:", tuple(eeg_registers.shape))

# %%
# MEG produces 612 patch tokens and EEG produces 120. Both give four
# registers of width 192. Flattening those registers gives a classifier
# 768 features per window. Equal widths alone do not guarantee that a
# classifier trained on one modality will work on another.

assert meg_patches.shape == (1, 612, 192)
assert eeg_patches.shape == (1, 120, 192)
for registers in (meg_registers, eeg_registers):
    assert registers.flatten(1).shape == (1, 768)

# %%
# Where do the two half-seconds differ?
# -------------------------------------
# Compare each channel's two patch vectors using cosine distance. A value
# near zero means the vectors point in similar directions. Look down from
# above, with the nose at the top. Show just the magnetometers for MEG so
# the three channels at each site do not obscure one another.

eeg_xyz = apply_trans(head_to_mni, np.array([ch["loc"][:3] for ch in electrodes]))


def patch_distance(patches):
    first, second = patches[0].unflatten(0, (-1, 2)).unbind(1)
    return 1 - torch.cosine_similarity(first, second)


eeg_distance = patch_distance(eeg_patches)
meg_distance = patch_distance(meg_patches)[is_mag]
limit = max(eeg_distance.max(), meg_distance.max()).item()
fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained", facecolor="black")
for ax, title, color, positions, distance in [
    (axes[0], "EEG", "#4dabff", eeg_xyz, eeg_distance),
    (axes[1], "MEG", "#22e7cd", xyz[is_mag], meg_distance),
]:
    points = ax.scatter(
        *positions[:, :2].T, c=distance, s=70, cmap="viridis", vmin=0, vmax=limit
    )
    ax.set_aspect("equal")
    ax.set_title(title, color=color, weight="bold")
    ax.set_axis_off()
bar = fig.colorbar(points, ax=axes, location="bottom", shrink=0.75, aspect=45)
bar.set_label("Cosine distance between consecutive patches", color="white")
bar.ax.tick_params(colors="white")
plt.show()

# %%
# Each token can attend to the whole window. These maps describe changes
# in the learned representation. They cannot locate the neural source of
# a signal or establish decoding performance.

# %%
# Choose the processor for your recording
# ---------------------------------------
# The example above spells out the preprocessing for one Neuromag recording.
# For a new recording, use the authors' processor to apply the checkpoint
# settings and construct the sensor metadata. The optional examples below
# are recipes to run separately. They require Python 3.12 or later and
# ``universal-brain==0.1.1``. See the
# `installation instructions <https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed#installation>`_.
#
# .. code-block:: python
#
#     from universal_brain import load_processor
#
#     processor = load_processor(
#         "tiny", device="meg", revision="ff11aae548ba58e318f041e2aed581ee69f85383"
#     )
#     inputs = processor(recording, starts=[65.0], duration=1.0)
#     with torch.inference_mode():
#         patches, registers = model.encode(**inputs)
#
# Use one modality per batch. Match the processor's ``device`` to the model
# and pass start times and durations in seconds. Below each device are
# its four checkpoint revisions, in order of increasing model width.
# XTiny uses 6 layers of width 128. Tiny, Small and Base use 12 layers
# of width 192, 384 and 768 respectively. Pass the full hash at the end
# of the linked URL as ``revision`` to ``from_pretrained``.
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
# For a two-class experiment, prepare train and test windows separately with the same
# MEG processor and use the two-output model above. Split by participant, run or
# time block before fitting, according to the generalization you want to measure.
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
#     processor = load_processor(
#         "tiny", device="ieeg", revision="ff11aae548ba58e318f041e2aed581ee69f85383"
#     )
#     model = UniversalBrainModel.from_pretrained(
#         "braindecode/universal-brain-base-ieeg",
#         revision="ce300ed189c1991b5739f67ca87de63a0eac59ad",
#     ).eval()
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
