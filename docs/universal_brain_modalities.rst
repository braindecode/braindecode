#################################################################
 Extract Universal Brain features from five recording modalities
#################################################################

Universal Brain Model has a different input projection for each recording modality. All
five projections of a given size feed the same pretrained transformer and produce four
register vectors per window. A patch vector retains its sensor or parcel and time index.
The registers summarize the whole window, so a register-based classifier has the same
input width even when recordings have different layouts. Select one modality per model
instance and batch.

*************************************************
 Run the MEG encoder on the MNE sample recording
*************************************************

Install Braindecode. For raw recordings, install ``universal-brain==0.1.1`` (Python 3.12
or later) for the authors' `recording processor
<https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed#installation>`_.
The processor applies the preprocessing in the checkpoint configuration and builds
sensor metadata. If these tensors are already available, the MEG encoder runs directly
in Braindecode.

.. code-block:: python

    import pooch
    import torch
    from universal_brain import load_processor

    from braindecode.models import UniversalBrainModel

    url = "https://s3.amazonaws.com/openneuro.org/ds000248/sub-01/meg/sub-01_task-audiovisual_run-01_meg.fif"
    filename = "sub-01_task-audiovisual_run-01_meg.fif"
    digest = "sha256:d92a44c6e6e62503ec75e9e07e70e9b650cf444bc0f0e8ff37e2bed162548966"
    recording = pooch.retrieve(url, known_hash=digest, fname=filename)
    processor = load_processor(
        "tiny", device="meg", revision="ff11aae548ba58e318f041e2aed581ee69f85383"
    )
    inputs = processor(recording, starts=[65.0], duration=1.0)
    model = UniversalBrainModel.from_pretrained(
        "braindecode/universal-brain-base-meg",
        revision="8a328ce9a0a52d1a12fb3be94fa2c0fd6fd196ca",
        n_outputs=2,
    )
    with torch.inference_mode():
        patches, registers = model.encode(**inputs)

    print(inputs["x"].shape)  # (1, 306, 200)
    print(patches.shape)  # (1, 612, 192)
    print(registers.shape)  # (1, 4, 192)

The two consecutive tokens for each sensor cover the first and second half of the
window. Use patch features to keep that temporal resolution or flatten the four
registers to obtain 768 Tiny features per trial. The checkpoint supplies the encoder
weights. Class scores from the new linear head acquire meaning after training on labeled
windows.

*****************************************
 Choose the processor for your recording
*****************************************

Select the checkpoint whose modality matches the processor's ``device`` name. Start
times and durations are in seconds. The following rates and patch widths describe the
tokenizer after preprocessing.

The authors' examples use Tiny. For the same recording, switching to XTiny, Small or
Base changes feature width and compute cost. The sensor and time axes keep their
interpretation. The table links the verified native checkpoint revisions.

.. list-table:: Native checkpoints on the Braindecode Hub
    :header-rows: 1

    - - Size (layers × width)
      - EEG
      - MEG
      - iEEG
      - fNIRS
      - fMRI
    - - xtiny (6 × 128)
      - `2ae52cb
        <https://huggingface.co/braindecode/universal-brain-base-eeg/tree/2ae52cbf5de17df0305ebe69c2f0e052e1dfaa0b>`_
      - `0045ca6
        <https://huggingface.co/braindecode/universal-brain-base-meg/tree/0045ca6d65cb75c09af05ebaa900d1b32e06dc13>`_
      - `b932851
        <https://huggingface.co/braindecode/universal-brain-base-ieeg/tree/b932851b788c33612829a1522db4ad008a0818e5>`_
      - `b0ba45d
        <https://huggingface.co/braindecode/universal-brain-base-fnirs/tree/b0ba45daa92a844c242af45cbcff051f73f94e09>`_
      - `d4b2bdc
        <https://huggingface.co/braindecode/universal-brain-base-fmri/tree/d4b2bdcda0e1d3555ca0e706d72f22b4d8ee5e99>`_
    - - tiny (12 × 192)
      - `e23c1e0
        <https://huggingface.co/braindecode/universal-brain-base-eeg/tree/e23c1e066efd5303606abd9cbfd8bdf6a4922c45>`_
      - `8a328ce
        <https://huggingface.co/braindecode/universal-brain-base-meg/tree/8a328ce9a0a52d1a12fb3be94fa2c0fd6fd196ca>`_
      - `ce300ed
        <https://huggingface.co/braindecode/universal-brain-base-ieeg/tree/ce300ed189c1991b5739f67ca87de63a0eac59ad>`_
      - `a275dac
        <https://huggingface.co/braindecode/universal-brain-base-fnirs/tree/a275dac3da0fb6e96aefd51f36b6a846030db3c9>`_
      - `72d275f
        <https://huggingface.co/braindecode/universal-brain-base-fmri/tree/72d275f79da31beb48e15f4aec5f10c32634f5ef>`_
    - - small (12 × 384)
      - `35eca2f
        <https://huggingface.co/braindecode/universal-brain-base-eeg/tree/35eca2f040eb6a82a01270a83fdc7aecfd628351>`_
      - `4eb4c80
        <https://huggingface.co/braindecode/universal-brain-base-meg/tree/4eb4c80ef0dde5ae09e4d4e16938fa3c3a20a9d5>`_
      - `226df3d
        <https://huggingface.co/braindecode/universal-brain-base-ieeg/tree/226df3db50618a39bc989aa2162a1a59493eda6c>`_
      - `e05d462
        <https://huggingface.co/braindecode/universal-brain-base-fnirs/tree/e05d462c7d2ef88c1569b40d3888489bc0c964e9>`_
      - `ec4726e
        <https://huggingface.co/braindecode/universal-brain-base-fmri/tree/ec4726ea6db582fd5c04501c886d64d6490fce8e>`_
    - - base (12 × 768)
      - `34db2f1
        <https://huggingface.co/braindecode/universal-brain-base-eeg/tree/34db2f19398923fa3c092f2ba5a401969c8ee87f>`_
      - `05656e8
        <https://huggingface.co/braindecode/universal-brain-base-meg/tree/05656e8831d6642c50bbefd504d6ee0bac27ae44>`_
      - `d5e382f
        <https://huggingface.co/braindecode/universal-brain-base-ieeg/tree/d5e382f7acd83706566b4b97999a78ae39eba306>`_
      - `1444a6e
        <https://huggingface.co/braindecode/universal-brain-base-fnirs/tree/1444a6e4133016d936f8014ded09282c5414af39>`_
      - `b3f54fb
        <https://huggingface.co/braindecode/universal-brain-base-fmri/tree/b3f54fb34b2084e98ed5009107ab5d7970ad80cf>`_

.. list-table::
    :header-rows: 1
    :widths: 12 14 15 59

    - - Modality
      - Rate
      - Patch width
      - Spatial input
    - - EEG
      - 200 Hz
      - 100 samples
      - One MNI305 xyz row per electrode.
    - - MEG
      - 200 Hz
      - 100 samples
      - Sensor xyz, direction and two coil-class indicators per channel.
    - - iEEG
      - 500 Hz
      - 250 samples
      - Contact xyz in the processor's coordinate scale, two DKT region IDs and channel
        type. Region-only contacts use available atlas centroids.
    - - fNIRS
      - 5 Hz
      - 10 samples
      - Consecutive HbO and HbR channels with common source–detector metadata form one
        spatial patch.
    - - fMRI
      - 1 Hz
      - 2 samples
      - HCP-ordered fsLR grayordinates, grouped into 407 cortical and subcortical
        parcels.

With the official processor and the native Tiny checkpoint, one EEG window from the MNE
sample recording (60 channels, one second) produced 120 patch vectors. One ECoG window
from Merk et al. (six contacts, one second) produced 12. A 30-second InterGenSynchrony
fNIRS window with 22 HbO/HbR pairs produced 330. Four seconds of NOD fMRI with 91,282
grayordinates produced 814. All these vectors have 192 features; each window also has
four registers. These counts let you check channel pairing and time patching before
fitting a readout.

For EEG, MEG and iEEG the processor accepts an MNE-readable file or Raw object. For
fNIRS pass the recording file (for example SNIRF or NIRx HDR) so the processor can
recover optode geometry. For fMRI pass a CIFTI dtseries in the expected space. See the
authors' volumetric tutorial below for converting NIfTI data. Matching the number of
grayordinates alone does not establish their anatomical order.

For iEEG and fNIRS, you can also provide xyz and separate integer ``channel_regions``
(two DKT IDs per contact or optical channel) and ``channel_types`` (one type ID per
channel). Use -1 for an unknown code.

When supplying tensors directly, use ``x`` shaped (windows, channels, samples). For
sensor modalities, pass ``channel_positions`` shaped (windows, channels, metadata
columns). An all-minus-0.1 row marks padding, and ``ch_mask`` excludes channels. An
HbO/HbR pair with one channel excluded is left out. For fMRI, omit sensor positions.
Optional ``sample_times`` has shape (windows, samples, 2) with seconds and a binary
real-sample flag. The default uses consecutive seconds from zero. The native iEEG and
fMRI checkpoints include their DKT or fsLR tables. Only raw recording preprocessing
requires the authors' processor. A model initialized from scratch takes these tables
through ``set_atlas``.

**********************************
 Fit a readout on labeled windows
**********************************

For a two-class experiment, prepare train and test windows separately with the same
processor. Split by participant, run or time block before fitting, as appropriate for
the intended generalization. Here ``train_inputs`` and ``test_inputs`` are processor
dictionaries and ``y_train`` contains one integer class label per training window.

.. code-block:: python

    from braindecode import EEGClassifier

    model.encoder.requires_grad_(False)
    clf = EEGClassifier(model, classes=[0, 1], train_split=None, max_epochs=5)
    clf.fit(train_inputs, y_train)
    predictions = clf.predict(test_inputs)

Decode grip force on a held-out ECoG run
========================================

The authors' iEEG experiment predicts left-hand grip force from cortical activity
measured during four recording runs in one participant. Install ``nemar`` and
``mne-bids`` for data access. Keep the force channel until you have computed one target
per second. Pass only ECoG contacts to the encoder.

.. code-block:: python

    import mne_bids
    import nemar
    import numpy as np
    import torch
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from universal_brain import load_processor

    from braindecode.models import UniversalBrainModel

    root = "merk2022"
    nemar.download(dataset="nm000405", subject="000", target_dir=root)
    processor = load_processor(
        "tiny", device="ieeg", revision="ff11aae548ba58e318f041e2aed581ee69f85383"
    )
    model = UniversalBrainModel.from_pretrained(
        "braindecode/universal-brain-base-ieeg",
        revision="ce300ed189c1991b5739f67ca87de63a0eac59ad",
    ).eval()

    features, force, groups = [], [], []
    for run in range(4):
        path = mne_bids.BIDSPath(
            root=root,
            subject="000",
            session="right",
            task="force",
            run=run,
            description="1kHz",
            datatype="ieeg",
            suffix="ieeg",
            extension=".vhdr",
        )
        raw = mne_bids.read_raw_bids(path, verbose=False)
        starts = np.arange(0, raw.times[-1] - 1, 1.0)
        rate = int(raw.info["sfreq"])
        grip = raw.get_data(picks="MOV_LEFT_CLEAN")[0]
        force.extend(grip[int(s * rate) : int(s * rate) + rate].mean() for s in starts)
        groups.extend([run] * len(starts))
        inputs = processor(raw.pick("ecog"), starts=starts, duration=1.0)
        with torch.inference_mode():
            for i in range(0, len(starts), 8):
                batch = {k: v[i : i + 8] for k, v in inputs.items()}
                patches, _ = model.encode(**batch)
                features.append(patches.flatten(1).numpy())

    groups, force = np.asarray(groups), np.asarray(force)
    probe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 7, 8)))
    predictions = cross_val_predict(
        probe, np.concatenate(features), force, groups=groups, cv=LeaveOneGroupOut()
    )
    for run in range(4):
        held_out = groups == run
        print(run, np.corrcoef(predictions[held_out], force[held_out])[0, 1])

Across 757 windows, the four held-out correlations were 0.75, 0.81, 0.80 and 0.85. Using
the same splits and regression procedure, the authors' six-band power baseline averaged
0.77 and the raw-sample baseline averaged 0.49, compared with 0.80 for Tiny patch
features. This tests transfer across runs of this participant. The corresponding EEG
example uses blocked classification instead of continuous-target regression.

For a worked comparison of raw samples, patch features and registers on three EEG
decoding tasks, see :doc:`auto_examples/applied_examples/plot_universal_brain_eeg`. The
authors' CPU notebooks use Tiny for the following tasks. Each link includes data access,
preprocessing and the evaluation split.

- `EEG and MEG
  <https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/tutorials/eeg_meg_decoding.ipynb>`_
  decode left/right tones and checkerboards from one-second MNE sample trials.
- `iEEG
  <https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/tutorials/ieeg_decoding.ipynb>`_
  predicts continuous grip force from ECoG. Fit the ridge regression on three runs and
  predict the fourth.
- `fNIRS
  <https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/tutorials/fnirs_decoding.ipynb>`_
  predicts age group from 30-second InterGenSynchrony windows. Hold out whole dyads,
  then average predictions per participant.
- `fMRI
  <https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/tutorials/fmri_decoding.ipynb>`_
  decodes animal images from four-second NOD windows with held-out runs. The processor
  applies the hemodynamic delay.
- `Volumetric fMRI
  <https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/tutorials/fmri_volumetric.ipynb>`_
  projects volumes onto fsLR before predicting age group in held-out participants.
