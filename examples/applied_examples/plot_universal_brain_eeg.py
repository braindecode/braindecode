"""Decode sounds and checkerboards with Universal Brain Base EEG
=============================================================

Can a frozen brain encoder tell whether a tone was played on the left or
the right? In the MNE sample experiment, one participant heard lateralized
tones and saw lateralized checkerboards. We decode all four stimuli, then
ask the harder left/right question within each sensory modality.

This adapts the EEG experiment from the authors'
`EEG and MEG notebook <https://github.com/facebookresearch/universal-brain/blob/5652d4f769e633065516af9a4b68b194e81c1f05/tutorials/eeg_meg_decoding.ipynb>`_,
linked through `Jean-Rémi King's release announcement <https://x.com/JeanRemiKing/status/2130621090518974743>`_.
Here we use the Base checkpoint, Braindecode windows and three representations
of the same trials. Running the example downloads about 128 MB of recording
data and 522 MB of weights once. CPU inference works.
"""

# %%
# Read the EEG and the stimulus labels
# ------------------------------------
# The OpenNeuro distribution of the MNE sample recording includes a table of
# event names. Selecting by name avoids relying on trigger numbers that differ
# across distributions. The FIF also contains MEG and a stimulus channel.

from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pooch
import torch
from huggingface_hub import hf_hub_download
from matplotlib.colors import BoundaryNorm
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch.utils.data import DataLoader

from braindecode.datasets import create_from_mne_epochs
from braindecode.models.universal_brain import load_universal_brain_eeg_encoder

url = "https://s3.amazonaws.com/openneuro.org/ds000248/sub-01/meg/"
prefix = "sub-01_task-audiovisual_run-01"
cache = pooch.os_cache("braindecode") / "universal-brain"
raw_path = pooch.retrieve(
    url + prefix + "_meg.fif",
    known_hash="sha256:d92a44c6e6e62503ec75e9e07e70e9b650cf444bc0f0e8ff37e2bed162548966",
    path=cache,
    fname=prefix + "_meg.fif",
)
event_path = pooch.retrieve(
    url + prefix + "_events.tsv",
    known_hash="sha256:a7f7c77010c9204ebe601d44b2af23a65e3926a855dd74553e1725a1515ef1c7",
    path=cache,
    fname=prefix + "_events.tsv",
)
raw = mne.io.read_raw_fif(raw_path, verbose=False).pick("eeg").load_data()
stimuli = ["Auditory/Left", "Auditory/Right", "Visual/Left", "Visual/Right"]
events = pd.read_csv(event_path, sep="\t").query("trial_type in @stimuli").copy()
events["label"] = pd.Categorical(events.trial_type, categories=stimuli).codes
print(events.trial_type.value_counts())

# %%
# Prepare the recording and electrode positions
# ---------------------------------------------
# The Base EEG tokenizer expects 200 Hz data. Apply the release's notch and
# bandpass filters to the continuous signal. Estimate each electrode's median
# and interquartile range on the first 40 seconds, reserved for calibration.
# The probes only see later trials. The fsaverage transform maps digitized
# MNE head coordinates to the model's MNI305 coordinates in meters.

raw.notch_filter([50, 60], picks="all").filter(0.1, 75, picks="all").resample(200)
calibration = raw.get_data(tmax=40).T
scaler = RobustScaler().fit(calibration)
raw.apply_function(
    lambda data: np.clip(scaler.transform(data.T).T, -20, 20),
    picks="all",
    channel_wise=False,
)
xyz = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
known = np.isfinite(xyz).all(axis=1) & np.any(xyz != 0, axis=1)
trans = mne.read_trans(Path(mne.__file__).parent / "data/fsaverage/fsaverage-trans.fif")
xyz[known] = mne.transforms.apply_trans(trans, xyz[known])
xyz[~known] = 0  # learned unknown-position embedding
positions = torch.as_tensor(xyz, dtype=torch.float32)

# %%
# Make one Braindecode window per stimulus
# ----------------------------------------
# A half-open one-second interval contains exactly 200 samples and produces
# two patches per electrode. Drop the filter transition around calibration.
# MNE keeps the event rows aligned if a trial extends beyond the recording.

events = events.loc[events.onset >= 62]
samples = raw.time_as_index(events.onset.to_numpy(), use_rounding=True) + raw.first_samp
markers = np.column_stack([samples, np.zeros(len(events), dtype=int), events.label + 1])
epochs = mne.Epochs(
    raw,
    markers,
    tmin=0,
    tmax=199 / 200,
    baseline=None,
    proj=False,
    picks="all",
    preload=True,
    verbose=False,
)
onsets = events.onset.to_numpy()[epochs.selection]
with mne.use_log_level("WARNING"):
    windows = create_from_mne_epochs(
        [epochs], 200, 200, True, mapping={i + 1: i for i in range(4)}, preload=True
    )
print(f"{len(windows)} trials, {len(raw.ch_names)} EEG channels")

# %%
# Extract three representations with a frozen encoder
# ---------------------------------------------------
# The signal baseline retains every voltage sample. The encoder returns one
# contextual vector per electrode and half-second, plus four register tokens
# shared by the whole sequence. Flattening the patch tokens retains their
# electrode and time order. The four registers give a fixed-size alternative,
# even when recordings have different channel counts.

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
encoder = load_universal_brain_eeg_encoder(
    hf_hub_download(
        "facebook/universal-brain-base",
        "model.safetensors",
        revision="13bd400448a5805f33934b1a6b75c422bdb9c5ce",
    )
).to(device)
features = {"EEG samples": [], "Patch tokens": [], "Register tokens": []}
targets = []
with torch.inference_mode():
    for x, y, _ in DataLoader(windows, batch_size=4, shuffle=False):
        tokens, registers = encoder(
            x.to(device), positions.to(device).expand(len(x), -1, -1)
        )
        for name, value in zip(features, (x, tokens, registers)):
            features[name].append(value.flatten(1).cpu().numpy())
        targets.append(y.numpy())

features = {name: np.concatenate(batches) for name, batches in features.items()}
labels = np.concatenate(targets)
print({name: values.shape for name, values in features.items()})

# %%
# Compare linear probes on held-out time blocks
# ---------------------------------------------
# Hold out five successive blocks in turn. Exclude training trials within
# 42 seconds of each test block to separate the one-second windows and the
# combined temporal support of the two zero-phase FIR filters. Use the same split and a training-fold
# standardizer for each representation. The ridge penalty scales with feature
# count so duplicating every feature would leave the decision rule unchanged.
# Balanced accuracy gives each stimulus class equal weight.

tasks = {
    "Four stimuli": np.ones(len(labels), dtype=bool),
    "Tone side": labels < 2,
    "Checkerboard side": labels >= 2,
}
scores = []
for fold, block in enumerate(np.array_split(np.arange(len(labels)), 5)):
    train = (onsets < onsets[block[0]] - 42) | (onsets > onsets[block[-1]] + 42)
    for task, keep in tasks.items():
        test = block[keep[block]]
        for name, values in features.items():
            probe = make_pipeline(
                StandardScaler(),
                RidgeClassifier(alpha=values.shape[1], solver="cholesky"),
            )
            probe.fit(values[train & keep], labels[train & keep])
            score = balanced_accuracy_score(labels[test], probe.predict(values[test]))
            scores.append((task, name, fold, score))

results = pd.DataFrame(
    scores, columns=["task", "features", "fold", "balanced_accuracy"]
)
means = results.groupby(["task", "features"]).balanced_accuracy.mean().unstack()
print(means.reindex(index=tasks, columns=features).round(3))

# %%
# Read the results
# ----------------
# Each dot is one held-out block. Compare dots of the same color across
# representations to see whether the encoder helps consistently. Chance is
# 25% for the four-way task and 50% within each modality. These folds measure
# decoding later or earlier blocks from one participant. Generalization to a
# new person requires a participant-level split on a multi-person dataset.

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, layout="constrained")
fold_norm = BoundaryNorm(np.arange(-0.5, 5.5), 256)
for ax, task in zip(axes, tasks):
    for index, name in enumerate(features):
        rows = results[(results.task == task) & (results.features == name)]
        points = ax.scatter(
            index + np.linspace(-0.12, 0.12, len(rows)),
            100 * rows.balanced_accuracy,
            c=rows.fold,
            cmap="viridis",
            norm=fold_norm,
            s=25,
        )
        ax.plot(
            [index - 0.22, index + 0.22],
            [100 * rows.balanced_accuracy.mean()] * 2,
            color="black",
        )
    ax.axhline(25 if task == "Four stimuli" else 50, color="gray", linestyle="--")
    ax.set(
        title=task,
        xticks=range(3),
        xticklabels=["Signal", "Patches", "Registers"],
        ylim=(0, 102),
    )
axes[0].set_ylabel("Balanced accuracy (%)")
fig.colorbar(
    points, ax=axes, ticks=np.arange(5), label="Held-out block (chronological, 0–4)"
)
plt.show()

# %%
# What did the encoder add?
# -------------------------
# On this recording the patch-token probe scored 59% on the four-way task,
# compared with 55% for the signal. The clearest gain came from decoding the
# side of a checkerboard (71% versus 62%). For tone side, the signal had the
# higher score (63% versus 59%). The compact register probe lost information
# about stimulus side. These comparisons use the same 208 trials, temporal
# gaps and classifier rule. They describe this experiment with a frozen
# encoder and a linear probe; another pooling choice or task can change them.
