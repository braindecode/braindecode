#################################################################
 Extract Universal Brain features from five recording modalities
#################################################################

Universal Brain Base has a different input projection for each recording modality. All
five projections feed the same pretrained transformer and produce four register vectors
per window. A patch vector retains its sensor or parcel and time index. The registers
summarize the whole window, so a register-based classifier has the same input width even
when recordings have different layouts. Select one modality per model instance and
batch.

*************************************************
 Run the MEG encoder on the MNE sample recording
*************************************************

Install Braindecode and the authors' optional `recording processor
<https://github.com/facebookresearch/universal-brain/tree/5652d4f769e633065516af9a4b68b194e81c1f05#installation>`_.
The processor applies the preprocessing in the checkpoint configuration and builds
sensor metadata. If these tensors are already available, the MEG encoder runs directly
in Braindecode.

.. code-block:: python

    from pathlib import Path

    import pooch
    import torch
    from huggingface_hub import hf_hub_download
    from universal_brain import load_processor

    from braindecode.models import UniversalBrainBase

    config = Path(
        hf_hub_download(
            "facebook/universal-brain-base",
            revision="13bd400448a5805f33934b1a6b75c422bdb9c5ce",
            filename="config.json",
        )
    )
    url = "https://s3.amazonaws.com/openneuro.org/ds000248/sub-01/meg/sub-01_task-audiovisual_run-01_meg.fif"
    filename = "sub-01_task-audiovisual_run-01_meg.fif"
    digest = "sha256:d92a44c6e6e62503ec75e9e07e70e9b650cf444bc0f0e8ff37e2bed162548966"
    recording = pooch.retrieve(url, known_hash=digest, fname=filename)
    processor = load_processor(config.parent, device="meg")
    inputs = processor(recording, starts=[65.0], duration=1.0)
    model = UniversalBrainBase.from_pretrained(
        "braindecode/universal-brain-base-meg",
        revision="878e5bc325a21b5ccb260f0073aad82d83362e97",
        n_outputs=2,
    )
    with torch.inference_mode():
        patches, registers = model.encode(**inputs)

    print(inputs["x"].shape)  # (1, 306, 200)
    print(patches.shape)  # (1, 612, 768)
    print(registers.shape)  # (1, 4, 768)

The two consecutive tokens for each sensor cover the first and second half of the
window. Use patch features to keep that temporal resolution or flatten the four
registers to obtain 3,072 features per trial. The checkpoint supplies the encoder
weights. Class scores from the new linear head acquire meaning after training on labeled
windows.

*****************************************
 Choose the processor for your recording
*****************************************

Select the checkpoint whose modality matches the processor's ``device`` name. Start
times and durations are in seconds. The following rates and patch widths describe the
Base tokenizer after preprocessing.

Each link below pins the native checkpoint used for the parity tests. Pass its
repository ID and revision to ``UniversalBrainBase.from_pretrained``.

- `eeg checkpoint
  <https://huggingface.co/braindecode/universal-brain-base-eeg/tree/46b7951d725c0ec5fdbd1011e0d34a1745942927>`_
- `meg checkpoint
  <https://huggingface.co/braindecode/universal-brain-base-meg/tree/878e5bc325a21b5ccb260f0073aad82d83362e97>`_
- `ieeg checkpoint
  <https://huggingface.co/braindecode/universal-brain-base-ieeg/tree/505c4538e68c7cf945630da8c3809eee2416b15f>`_
- `fnirs checkpoint
  <https://huggingface.co/braindecode/universal-brain-base-fnirs/tree/6df167c762ba03e56524555dd851dac2885fa169>`_
- `fmri checkpoint
  <https://huggingface.co/braindecode/universal-brain-base-fmri/tree/a537cf50f27dab82a5a4ad4da0db50cf6498100f>`_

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

For EEG, MEG and iEEG the processor accepts an MNE-readable file or Raw object. For
fNIRS pass the recording file (for example SNIRF or NIRx HDR) so the processor can
recover optode geometry. For fMRI pass a CIFTI dtseries in the expected space. See the
authors' volumetric tutorial below for converting NIfTI data. Matching the number of
grayordinates alone does not establish their anatomical order.

When supplying tensors directly, use ``x`` shaped (windows, channels, samples). For
sensor modalities, pass ``channel_positions`` shaped (windows, channels, metadata
columns). An all-minus-0.1 row marks padding. Keep complete HbO/HbR pairs together when
padding fNIRS batches. For fMRI, omit sensor positions. Optional ``sample_times`` has
shape (windows, samples, 2) with seconds and a binary real-sample flag. The default uses
consecutive seconds from zero. The native iEEG and fMRI checkpoints include their DKT or
fsLR tables. Only raw recording preprocessing requires the authors' processor. A model
initialized from scratch takes these tables through ``set_atlas``.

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

For a worked comparison of raw samples, patch features and registers on three EEG
decoding tasks, see :doc:`auto_examples/applied_examples/plot_universal_brain_eeg`. The
authors provide recording-specific decoding notebooks for `EEG and MEG
<https://github.com/facebookresearch/universal-brain/blob/5652d4f769e633065516af9a4b68b194e81c1f05/tutorials/eeg_meg_decoding.ipynb>`_,
`iEEG
<https://github.com/facebookresearch/universal-brain/blob/5652d4f769e633065516af9a4b68b194e81c1f05/tutorials/ieeg_decoding.ipynb>`_,
`fNIRS
<https://github.com/facebookresearch/universal-brain/blob/5652d4f769e633065516af9a4b68b194e81c1f05/tutorials/fnirs_decoding.ipynb>`_,
`fMRI
<https://github.com/facebookresearch/universal-brain/blob/5652d4f769e633065516af9a4b68b194e81c1f05/tutorials/fmri_decoding.ipynb>`_
and `volumetric fMRI
<https://github.com/facebookresearch/universal-brain/blob/5652d4f769e633065516af9a4b68b194e81c1f05/tutorials/fmri_volumetric.ipynb>`_.
