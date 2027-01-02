:orphan:

.. _whats_new:

############
 What's new
############

.. currentmodule:: braindecode

..
    NOTE: we are now using links to highlight new functions and classes.
    Please follow the examples below like :class:`braindecode.EEGClassifier`, so the
    whats_new page will have a link to the function/class documentation.

..
    NOTE: there are 3 separate sections for changes, based on type:
    - "Enhancements" for new features
    - "Bugs" for bug fixes
    - "API changes" for backward-incompatible changes

.. _current:


Current 2.2.0 (GitHub)
===============================

Enhancements
============

- :class:`braindecode.models.LFADS` can be stitched over recording sessions with different neurons (``n_sessions``) and
  compute the penalty of its inferred inputs (``return_inputs``) as in Pandarinath et al. (2018) (:gh:`1974` by
  `Julien Gadonneix`_).
- Add :class:`braindecode.models.NDT` (Ye and Pandarinath, 2021) and :class:`braindecode.models.LFADS`, the network that
  AutoLFADS tunes (Keshtkaran et al., 2022): firing rates from binned spike counts, listed under the new ``Spikes``
  modality (:gh:`1972` by `Julien Gadonneix`_).
- Search and filter the :doc:`model table <models/models_table>` by application, modality,
  architecture or task. Expand a model to see its inputs and parameter count configuration.
- Auto-discover model exports, API listings, and summary metadata from model
  docstrings without committed generated ``__init__.py``, ``api.rst``, or ``summary.csv`` entries.
- :ref:`The fixed-length windows example <fixed-length-windows>` now shows how to sample random training windows with a
  stride of 1, ``lazy_metadata=True`` and a random sampler (:gh:`1987` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- Include the Apache License 2.0 text in both the source and wheel distributions.
- Refresh the homepage's PyPI and Hugging Face download counts daily and show
  the exact counts and snapshot date on hover.
- Add :class:`braindecode.preprocessing.ICLabel` to review EEG independent
  components with the default, lite and beta checkpoints (by `Bruno Aristimunha`_).
- Document how to select a CPU, Apple Silicon GPU (MPS), NVIDIA GPU (CUDA), or AMD GPU
  (ROCm) in the :ref:`installation guide <install_pip>` (by `Bruno Aristimunha`_).
- Browse tutorials by topic with linked titles, plot previews and short summaries.
- Show how to augment EEG and per-sample event labels together while excluding padding
  from the loss in the :doc:`data augmentation tutorial <auto_examples/advanced_training/plot_data_augmentation>`
  (by `Bruno Aristimunha`_).
- Add :ref:`ONNX export <onnx_export>` for all models and an optional portable matrix
  logarithm for MetaNeuromotorHand. LUNA now resolves ambiguous Fourier phases consistently.
  NeuroRVQTokenizer reduces rounding errors on nearly constant targets.
- Add :class:`braindecode.models.LISA` for interpretable EEG and MEG
  decoding (:gh:`1964` by `Ilia Semenkov`_).
- Load :class:`braindecode.models.UniversalBrainModel` by size and modality with ``from_release``.
  See the :doc:`five-modality tutorial <auto_examples/advanced_training/plot_universal_brain_modalities>` and
  :doc:`EEG stimulus decoding <auto_examples/applied_examples/plot_universal_brain_eeg>` (:gh:`1901`, :gh:`2181` by `Bruno Aristimunha`_).
- Show how to train with rater vote distributions and evaluate KL divergence in the
  :doc:`MNE epochs tutorial <auto_examples/model_building/plot_basic_training_epochs>`
  (by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.ResBiLSTM`, a residual and bidirectional LSTM network
  for epileptic seizure detection from Zhao et al. (2024), ported from the reference
  implementation (:gh:`1959` by `Wang Chenzhang`_).
- Publish open BSD-3-Clause pretrained ``d8w64`` weights for :class:`braindecode.models.EEGX`
  on ``braindecode/EEGX`` and use a view-safe non-overlapping patch path for Intel Gaudi HPU
  (by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.EEGX`, the hybrid time-spectral EEG transformer
  (Mohammadi Foumani et al., NeurIPS 2026) for classification and feature extraction (:gh:`1892` by `Bruno Aristimunha`_).
- Add :func:`braindecode.models.reve.reve_block_masks`, REVE's spatio-temporal block masks for masked pretraining of
  :class:`braindecode.models.REVE`, ported from reve_eeg (:gh:`1915` by `Kuber Shahi`_).
- Show how to :doc:`sample continuous sequences
  <auto_examples/datasets_io/plot_sequences_with_gaps>` without joining windows
  across a missing interval.
- Ship package-wide public API type annotations and the PEP 561 marker so installed Braindecode
  signatures are visible to static type checkers (:gh:`708`).
- :class:`braindecode.datasets.MOABBDataset` takes ``keep_bad_annotations=True`` to keep MOABB's ``BAD`` annotations. The mapping that
  :func:`braindecode.preprocessing.create_windows_from_events` infers no longer numbers ``BAD`` and ``EDGE`` annotations, so
  targets of recordings that have them start at 0 (:gh:`1845` by `Bruno Aristimunha`_).
- Document how to keep both sessions of the same patient together when splitting
  :class:`braindecode.datasets.CHBMIT` (by `Bruno Aristimunha`_).
- Add type annotations to the samplers in :mod:`braindecode.samplers`, from
  :class:`braindecode.samplers.RecordingSampler` to :class:`braindecode.samplers.BalancedSequenceSampler`,
  part of the type-checking tracking issue (:gh:`708` by `Bibby AI Team <https://github.com/bibby-ai-team>`_).
- Add type annotations to :class:`braindecode.EEGClassifier`, part of the type-checking
  tracking issue (:gh:`708` by `Bibby AI Team <https://github.com/bibby-ai-team>`_).
- AXON, BrainBERT, BrainOF and Pratibha2 share :func:`braindecode.functional.zscore` with bitwise-equal outputs, except
  that BrainOF no longer rescales windows whose range overflows float32. :class:`braindecode.modules.ChannelScaler` takes
  ``zscore`` or :func:`braindecode.functional.robust_scale` in place of a method name (:gh:`1885` by `Bruno Aristimunha`_).
- :class:`braindecode.models.BrainModule` adds a 3-D sensor merger and learned temporal pooling.
  :class:`braindecode.models.MEGXL` supports mixed sensor layouts during encoding and can load the
  original paper weights from the Hub (:gh:`1900` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.BrainOF` (Guo et al., NeurIPS 2026) for EEG, MEG and fMRI windows of any channel count and length.
  The pretrained Base encoder is on the Hugging Face Hub at ``braindecode/brainof-base-pretrained``.
  :class:`braindecode.modules.ChannelScaler` provides robust and z-score scaling (:gh:`1881` by `Bruno Aristimunha`_).
- Add type annotations to :class:`braindecode.training.CroppedLoss`, :class:`braindecode.training.TimeSeriesLoss`,
  :class:`braindecode.training.DanceLoss` and :func:`braindecode.training.mixup_criterion`, part of the type-checking
  tracking issue (:gh:`708` by `Bibby AI Team <https://github.com/bibby-ai-team>`_).
- Show how to :doc:`reconstruct a speech envelope from continuous EEG <auto_examples/applied_examples/plot_speech_envelope>`
  with :class:`braindecode.EEGRegressor` and time-shift controls (by `Bruno Aristimunha`_).
- Add type annotations to :class:`braindecode.EEGRegressor`, part of the type-checking
  tracking issue (:gh:`708` by `Bibby AI Team <https://github.com/bibby-ai-team>`_).
- :class:`braindecode.modules.ChannelLayer` now builds each channel map at most once per mixed batch,
  even when more than 16 montages recur. Maps now distinguish EEG from current source density
  channels with the same name and position (by `Bruno Aristimunha`_).
- Attention dropout is an ``nn.Dropout`` that ``model.modules()`` reaches in AXON, BrainOmni,
  BrainTokenizer, DIVER1, Guetschel2026, LUNA, PBT, :class:`~braindecode.modules.MultiHeadAttention`
  and :class:`~braindecode.modules.SpatialTemporalBlock`; outputs are unchanged (:gh:`1837` by `Hamza Abdelhedi`_).
- :class:`braindecode.samplers.GroupedBatchSampler` groups windows by metadata, takes a batch size per group,
  and shuffles and distributes complete batches across ranks (:gh:`1903` by `Bruno Aristimunha`_).
- Add ``depthwise=False`` to :class:`braindecode.models.SleepStagerBlanco2020` to build the full-convolution model of the paper (13,485 parameters for 1 channel). The default stays depthwise, so saved models are unchanged (:gh:`1853` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- Add type annotations to :class:`braindecode.samplers.RelativePositioningSampler` and
  :class:`braindecode.samplers.DistributedRelativePositioningSampler`, part of the type-checking
  tracking issue (:gh:`708` by `Bibby AI Team <https://github.com/bibby-ai-team>`_).
- Add :class:`braindecode.models.ATMS`, the EEG/MEG encoder of the ATM-S image-decoding framework
  (Li et al., NeurIPS 2024): a channel-token transformer with a subject token, followed by NICE's
  TSConv and a projector into the CLIP image space (:gh:`1914` by `Dongyang Li`_).
- :meth:`braindecode.datasets.BaseConcatDataset.get_metadata` accepts datasets with a ``metadata`` DataFrame of one row
  per item, and ``save`` writes datasets with neither ``raw`` nor ``windows`` when a subclass overrides ``_save_signals``,
  for feature datasets as EEGDash's (:gh:`1961` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.PreNormTransformerBlock` takes a ``norm_layer``, ``torch.nn.LayerNorm`` by default
  (by `Bruno Aristimunha`_).
- Model contributors now get a pytest usage error for unknown names in
  ``--select-models`` or ``BRAINDECODE_SELECT_MODELS``. The training tests also check
  gradients when one recording in a batch is silent (by `Bruno Aristimunha`_).

API and behavior changes
========================

- Standardize model constructor names on ``embed_dim``, ``n_heads`` / ``num_heads``, and
  ``n_layers`` / ``depth`` across :mod:`braindecode.models`; legacy keyword names (``emb_dim``,
  ``emb_size``, ``nhead``, ``num_layers``) remain accepted with a ``FutureWarning`` until 3.0 (by `Bruno Aristimunha`_).
- Annotated :class:`braindecode.preprocessing.Preprocessor` subclasses,
  :func:`~braindecode.preprocessing.exponential_moving_standardize`, and samplers in
  :mod:`braindecode.samplers` now validate parameter ranges at construction time (by `Bruno Aristimunha`_).
- All models declare the range of their parameters in the annotations and raise a ``ValueError`` before building for a value outside it.
  Newly refused: negative counts, zero widths, probabilities outside [0, 1]; :class:`braindecode.models.FBCNet` and :class:`braindecode.models.FBMSNet`
  no longer raise ``NotImplementedError`` for an unknown ``temporal_layer`` (:gh:`2052` by `Bruno Aristimunha`_).
- Remove ``drop_last_window`` from :func:`braindecode.preprocessing.create_windows_from_events`
  and :func:`braindecode.preprocessing.create_fixed_length_windows`; passing it raises a ``TypeError``
  that names ``on_last_window`` (:gh:`1831` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.models.BrainModule` with ``subject_layers=True`` and ``n_fft`` now applies the subject layers
  before the STFT, as in brainmagick. Models trained with 2.0 in this configuration no longer load
  (:gh:`1843` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

Requirements
============

- :class:`braindecode.models.BENDR` classifies from the last position of the contextualizer, as the authors' code does, in place
  of the start token, whose output hardly depends on the input. Checkpoints load, but models fine-tuned with 2.0 predict
  differently (:gh:`1495` by `Bruno Aristimunha`_).
- The optional ``moabb`` extra now requires MOABB 1.6.0 or later so that
  :class:`braindecode.datasets.MOABBDataset` can preserve artifact annotations with ``keep_bad_annotations=True``.

Bug fixes
==========

- Keep citation tools visible above the navigation while scrolling, and wrap
  long API names so narrow screens can show the full article (:gh:`2175`).
- BIDS datasets and Hub utilities can be imported before other datasets without a circular import (reported by AxelNoun in :gh:`2113`).
- :class:`braindecode.modules.CAT`, used by :class:`braindecode.models.AttentionBaseNet`, takes the spatial maximum over the
  channels, as in the paper, and not over time. Checkpoints still load, but trained ``cat`` models give different outputs
  (:gh:`2074` by `Sinhal Joshi`_).

- :class:`braindecode.datasets.SleepPhysionetChallenge2018` raises a ``ValueError`` for an unknown subject. It was skipped,
  and the recordings after it got the wrong ``subject`` (:gh:`2125` by `Axel Coiffard-Donaty`_).
- Restore API reference links, use API summaries in search descriptions and
  exclude utility pages from indexing. The old ``IntermediateOutputWrapper`` link
  now points to migration guidance.
- The model browser and API descriptions distinguish precomputed features from sampling rates.
- Label documentation controls and citation lists for assistive technology,
  keep sidebar focus visible and announce search result counts.
- :class:`braindecode.modules.AvgPool2dWithConv` now moves its cached pooling weights with
  ``.to(device)`` and allocates them directly on the input device and dtype (by `Bruno Aristimunha`_).
- :class:`braindecode.modules.CAT` and :class:`braindecode.modules.CATLite`, used by :class:`braindecode.models.AttentionBaseNet`,
  no longer return ``nan`` for a window with a very strong artifact, a constant input or a single time step, nor for
  ordinary input in ``float16`` or ``bfloat16`` (:gh:`1985` by `Sinhal Joshi`_).
- ``reset_parameters`` and :func:`~braindecode.visualization.cascading_layer_reset` now redraw weight-normalized layers
  (for example in :class:`~braindecode.models.BDTCN` and :class:`~braindecode.models.TIDNet`) and any max-norm layer;
  before, these kept trained values (:gh:`1978` by `Bruno Aristimunha`_).
- :class:`braindecode.datasets.TUHAbnormal` and :class:`braindecode.datasets.NMT` read ``pathological`` and ``train`` from the
  folders of the dataset only, not from a parent folder named ``abnormal`` or ``train`` (:gh:`2124` by `Axel Coiffard-Donaty`_).
- ``reset_parameters`` now restores the parameters that a model or layer owns directly (class tokens, layer scales, learned
  filters and biases), for example in :class:`~braindecode.models.Labram`, :class:`~braindecode.models.SyncNet` and
  :class:`~braindecode.models.EEGMiner`; before, these kept trained values (:gh:`1979` by `Bruno Aristimunha`_).
- :func:`braindecode.preprocessing.create_windows_from_target_channels` raises a ``ValueError`` for a ``window_size_samples`` that is
  missing, not an int or below 1. It raised unrelated errors, some only when a window was read, and took ``True`` as 1 sample
  (by `Sinhal Joshi`_).
- ``reset_parameters`` now redraws the position encoding of :class:`~braindecode.models.CTNet` and
  :class:`~braindecode.models.MSCFormer`, and the subject weights and channel merger of
  :class:`~braindecode.models.BrainModule`, at their initial scale (:gh:`1976` by `Bruno Aristimunha`_).
- Treat non-string channel names as unresolved when matching electrodes to a reference montage.
- :class:`braindecode.models.EEGDINO` raises ``ValueError`` when called with more channels than ``n_channel_embeddings`` (19 by default). Since 2.0
  such calls ran and gave every channel past the last slot the same channel embedding (1.8 raised a ``RuntimeError``); code that
  passed them now gets the error (:gh:`1931` by `Axel Coiffard-Donaty`_).
- :class:`braindecode.datasets.BaseConcatDataset` now handles recordings without a description
  alongside described recordings; accessing ``description`` or ``repr`` no longer raises ``TypeError``
  (:gh:`TBD` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :func:`braindecode.preprocessing.create_windows_from_events` with per-event-type parameters keeps the windows of each
  trial together, as with integers. It mixed the windows of overlapping trials without an error; such calls now raise, or
  return the new order if ``on_overlapping_events`` is ``"warn"`` or ``"ignore"`` (:gh:`2034` by `Muhammad Hassaan`_).
- :class:`braindecode.EEGClassifier` now returns transformed labels from non-cropped
  ``predict_trials`` datasets, including ``Subset`` inputs that lack metadata
  (:gh:`1929` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- The relative positioning example runs with scikit-learn 1.10, which removed ``penalty`` from
  ``LogisticRegression``; it fits the same L2 model (:gh:`1955` by `Dongyang Li`_).

- The distributed windows benchmark now stops stalled Gloo workers and raises
  ``TimeoutError`` after waiting 120 seconds for the group to finish.
- :func:`braindecode.preprocessing.create_windows_from_events` applies ``accepted_bads_ratio`` to all trials of a recording also with
  per-event offsets or strides, and warns when an event type loses all its trials; with ``use_mne_epochs=True`` that case
  raised an ``on_missing`` error (:gh:`1826` by `Bruno Aristimunha`_).
- :func:`braindecode.preprocessing.create_windows_from_events` raises ``ValueError`` instead of ``IndexError``
  when ``accepted_bads_ratio=1.0`` drops every trial because ``window_size_samples`` exceeds all trial durations
  (:gh:`1927` by `lindicaphxag-tech`_).
- Start alarms at the end of each input window in the :ref:`seizure-alarm-chbmit`
  tutorial and homepage example. The tutorial now selects the threshold on a
  separate patient and includes seizure-free recordings (by `Bruno Aristimunha`_).
- :meth:`braindecode.models.MEGGPT.encode_tokens` averages ``"features"`` only over the kept steps before ``lengths``, as ``forward`` skips
  those after a padded window; calls with ``lengths`` shorter than the ids get new features, other calls are
  unchanged (:gh:`1932` by `Axel Coiffard-Donaty`_).
- :class:`braindecode.datasets.BBCIDataset` loads recordings with markers again, including
  unknown or swapped class names when ``check_class_names=True``; MNE rejected a direct
  ``info["events"]`` assignment and formatting class name lists raised ``TypeError`` (:gh:`1917` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :func:`braindecode.augmentation.functional.sensors_rotation` with ``spherical_splines=True`` accepts float64 signals, on which it raised
  a ``RuntimeError`` (:gh:`1774` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.CausalConv1d` raises ``ValueError`` for a ``padding_mode`` other than ``"zeros"``. It
  ignored the argument and always padded with zeros (:gh:`1921` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`~braindecode.augmentation.SensorsRotation` accepts float32 sensor positions; it raised a ``RuntimeError``
  (``expected m1 and m2 to have the same dtype``) on the first batch, because the angles it samples are float64
  (:gh:`1919` by `Aditya Kumar <https://github.com/Aditya-galaxy>`_).
- :class:`braindecode.models.PBT` with ``learnable_cls=False`` keeps its zero class token in a buffer outside the state dict, so
  ``.to(device)`` and ``.double()`` move it; ``forward`` after ``.to("meta")`` raised, and after ``.double()`` the token stayed
  float32 (:gh:`1933` by `Axel Coiffard-Donaty`_).
- Windows created with ``lazy_metadata=True`` accept ``numpy`` integer and negative indices, as
  eager windows do, so samplers and ``Subset`` with ``np.arange`` no longer raise ``NotImplementedError``
  (:gh:`1911` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :func:`braindecode.preprocessing.preprocess` with ``save_dir`` no longer adds the preprocessors to the
  ``raw_preproc_kwargs`` or ``window_preproc_kwargs`` of the input datasets, so a retry after a failed run saves the right
  history (:gh:`1912` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :func:`braindecode.datautil.load_concat_dataset` loads read-only datasets and recovers from
  incomplete pickle caches; concurrent first loads no longer write partial caches
  (:gh:`1916` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.models.NeuroRVQ` and :class:`braindecode.models.NeuroRVQTokenizer` read a rate inferred from
  ``n_times / input_window_seconds`` within 1e-6 Hz of an integer as that integer: 220 samples over 1.1 s (199.99999999999997 Hz)
  raised a ``ValueError`` and now build as with ``sfreq=200``; other configurations are unchanged (:gh:`1934` by `Axel Coiffard-Donaty`_).
- :class:`~braindecode.datasets.BIDSIterableDataset` no longer raises ``ValueError: empty range in randint`` with
  ``pool_size=1``, an empty ``bids_paths``, or a ``DataLoader`` that has more workers than paths
  (:gh:`1895` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.modules.FilterBankLayer` with ``method="fir"`` and ``phase="zero-double"`` now applies the filter forward and backward
  like MNE, so the response is squared. Outputs of existing ``zero-double`` FIR users change (:gh:`1905` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.modules.DropPath` built with the default ``drop_prob`` no longer raises ``TypeError`` in
  training mode: the default is ``0.0``, which keeps every path (:gh:`1920` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`~braindecode.models.Labram` with ``neural_tokenizer=False`` ignores ``ch_names``, as documented, and runs on any number of channels without them; it
  no longer refuses names outside ``LABRAM_CHANNEL_ORDER``. ``patch_size > n_times`` raises a ``ValueError`` at construction instead of a ``TypeError``
  (:gh:`1935` by `Axel Coiffard-Donaty`_).
- :class:`braindecode.datasets.BaseConcatDataset` accepts a 0-d tensor or array as an index, so ``DataLoader(Subset(ds, torch.randperm(len(ds))))`` no longer raises
  ``TypeError: iteration over a 0-d tensor`` (:gh:`1913` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :func:`braindecode.datasets.create_from_X_y` accepts ``ch_names`` as a NumPy array, as its docstring (array-like) says;
  it raised ``TypeError: ch_names must be an instance of list, tuple, or int`` (:gh:`1924` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- String scoring callbacks now accept every registered scikit-learn scorer (including ``matthews_corrcoef``)
  and maximize its signed score (:gh:`1918` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.EEGClassifier` and :class:`braindecode.EEGRegressor` can be pickled and deep-copied with PyTorch 2.16, which
  refused the format of the tensors in their pickles (by `Bruno Aristimunha`_).
- :func:`braindecode.preprocessing.create_windows_from_events`, :func:`~braindecode.preprocessing.create_fixed_length_windows` and
  :func:`braindecode.datasets.create_from_mne_epochs` raise ``ValueError`` for invalid window sizes, strides and offsets, including
  ``bool``, ``None`` or dict values they cannot use; they raised ``AssertionError``, which ``python -O`` skips (:gh:`1889` by `Bruno Aristimunha`_).
- :class:`braindecode.datasets.SleepPhysionetChallenge2018` gives the last sleep stage the whole 30 s epochs left in the
  recording; it lasted 30 s, which dropped 188 hours of stage labels over the 994 training recordings. A partial last
  epoch is not a stage (36 recordings). Arousal and respiratory events are not loaded (:gh:`1891` by `Bruno Aristimunha`_).
- :meth:`braindecode.datasets.BaseConcatDataset.save` and ``preprocess(..., save_dir=...)`` save windows built with ``lazy_metadata=True``;
  they raised ``AttributeError`` and left a partial save (:gh:`1894` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- ``convert_to_zarr`` and :meth:`~braindecode.datasets.BaseConcatDataset.push_to_hub` export windows built with
  ``lazy_metadata=True``; they raised ``AttributeError`` (Zarr store) or ``NotImplementedError`` (BIDS sidecars)
  (:gh:`1922` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.EEGClassifier` now returns probabilities for cropped
  cross-entropy classifiers instead of logits; probability-based scores also use probabilities
  (:gh:`1936` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :func:`braindecode.datasets.create_from_mne_epochs` adds the epochs' ``tmin`` to the ``i_start_in_trial`` and ``i_stop_in_trial``
  metadata, which were ``round(tmin * sfreq)`` samples off (20 for ``tmin`` -0.2 s at 100 Hz); the window data was always right.
  Subtract that offset for the old values. The docstring states when they are recording positions (:gh:`1890` by `Bruno Aristimunha`_).
- :func:`braindecode.datasets.create_from_mne_epochs` accepts event names (the keys of ``epochs.event_id``) as
  ``mapping`` keys, as :func:`~braindecode.datasets.create_from_mne_raw` does; they were ignored, and the windows kept
  the raw event codes as targets (:gh:`1923` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.datasets.TUHEvents` with ``channel_events=True`` attaches each event to the two electrodes of
  its TCP derivation (``.rec`` channel 0 is FP1-F7); it used the EDF channel at that position, so annotations made
  with ``channel_events=True`` named the wrong channels (:gh:`1888` by `Bruno Aristimunha`_).
- :class:`braindecode.datasets.TUHAbnormal` with ``version="v3.0.1"`` (the default) reports ``version == "v3.0.1"`` in its description;
  it was an empty string for absolute roots and raised ``IndexError`` for short ones (:gh:`1896` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.datasets.TUH` reads the v2.0.1 and v2.0.2 corpora, whose 26,846 session folders all hold only the year
  (``s001_2015``); the default ``version`` raised ``ValueError`` on every file. ``version="v2.0.2"`` is accepted
  (:gh:`1886` by `Bibby AI Team <https://github.com/bibby-ai-team>`_).
- Link the homepage EEG preprocessing and bimodal speech studies to their
  OpenAlex records so readers can choose a publication source (by `Bruno Aristimunha`_).
- :func:`braindecode.datasets.create_from_X_y` raises ``ValueError`` when ``X`` and ``y`` have different lengths; it silently
  dropped the trials (or targets) past the shorter one (:gh:`1925` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`~braindecode.modules.MLP` documented its activation argument under timm's name
  ``act_layer``, which it does not accept; the argument is ``activation`` (:gh:`1874` by
  `Dylan Pulver <https://github.com/dylanpulver>`_).
- ``braindecode.datasets.sleep_physio_challe_18.fetch_pc18_data`` no longer documents ``update_path``
  or a ``%(verbose)s`` placeholder: it takes neither, and no ``fill_doc`` in the project expands the
  placeholder (:gh:`1872` by `Dylan Pulver <https://github.com/dylanpulver>`_).
- :func:`braindecode.preprocessing.exponential_moving_standardize` and :func:`~braindecode.preprocessing.exponential_moving_demean`
  skip NaN samples in ``init_block_size`` too, as they already do after it: a single NaN no longer turns the whole init
  block of its channel into NaN (:gh:`1904` by `Dylan Pulver <https://github.com/dylanpulver>`_).
- ``braindecode.preprocessing.util.mne_store_metadata`` stores NumPy scalars such as ``np.int64`` or ``np.bool_`` as
  Python numbers; it raised ``TypeError: Object of type int64 is not JSON serializable`` (:gh:`1926` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.augmentation.SensorsXRotation`, :class:`~braindecode.augmentation.SensorsYRotation`, and
  :class:`~braindecode.augmentation.SensorsZRotation` accept mixed-case 10-20 names and raise ``ValueError`` at construction for an
  empty list or unknown or repeated names; unknown and repeated names used to fail during rotation (:gh:`1882` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :func:`braindecode.datasets.create_from_mne_epochs` raises ``ValueError`` when ``window_size_samples`` exceeds
  the epoch length; it previously raised ``IndexError`` or ``TypeError`` depending on ``drop_last_window``
  (:gh:`1883` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.datasets.SleepPhysionetChallenge2018` raises ``ValueError`` on stage annotations with zero or negative
  durations; zero durations used to load and negative ones raised MNE's ``AssertionError``. No PC18 training recording has
  them (:gh:`1884` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.augmentation.ChannelsSymmetry` mirrors bipolar channels electrode by electrode (``C3-A2`` with ``C4-A1``) and negates a mirror stored
  reversed (``C4-T4`` for ``T3-C3``); channels with two numbered electrodes kept their place. Names match regardless of case, unmatched lateral channels warn, and
  bare numbers (EasyCap M10/M43, MNE duplicate suffixes) are no longer swapped (:gh:`1887` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- Model ``get_config()`` and ``save_pretrained`` keep arguments passed as NumPy scalars (``n_outputs=y.max() + 1``), also in lists
  and dicts, as Python numbers; they were left out, so ``from_config`` and ``from_pretrained`` built the default. ``reset_head``
  with a NumPy scalar no longer breaks ``json.dumps(model.get_config())`` (:gh:`1871` by `Axel Coiffard-Donaty`_).

- :func:`braindecode.visualization.plot_confusion_matrix` accepts a float matrix (a fold mean or a normalized matrix) instead of raising ``ValueError: Unknown format code 'd'``;
  integer counts print as before (:gh:`1865` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- :class:`braindecode.models.AttentionBaseNet` with ``attention_mode="fca"``, or ``"ge"`` and ``extra_params=True``, no longer fails
  in ``forward`` when the attention block's kernel is even: an even ``temp_filter_length``, or the one shrunk for ``n_times``
  below 180 with the default pooling, such as 128 (:gh:`1867` by `Axel Coiffard-Donaty`_).

- :func:`braindecode.datasets.create_from_X_y` accepts a list of trials when ``ch_names`` is ``None``; it raised an
  ``AttributeError`` before (:gh:`1870` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- :class:`braindecode.models.Pratibha2` with ``normalize_input=True`` maps a constant channel to 0 at any finite
  value; at 0.37 or 123.456 its float32 rounding noise became z-scores of 3e4 or 1.5e7. Outputs change only for
  windows with a constant channel (:gh:`1869` by `Axel Coiffard-Donaty`_).

- :class:`braindecode.models.MEDFormer` sizes its patch position table by its largest number of patches, so windows
  of 10000 samples or more (patch length 2) run instead of raising ``RuntimeError`` in ``forward``; shorter windows
  keep the 5000-row table and the same outputs (:gh:`1868` by `Axel Coiffard-Donaty`_).

- :class:`braindecode.models.CodeBrain` no longer recomputes its kernel norm in a ``DataParallel`` replica or in a copy
  made before the first forward and then given the model's values; since 2.1.0 an EMA copy made that way returned
  other outputs than the model with the same weights (:gh:`1866` by `Axel Coiffard-Donaty`_).

- Printing a model with unbuilt lazy layers, or calling its ``get_output_shape()``, no longer consumes the global
  RNG while the probe copy initializes, and a layer lazy only through a buffer is copied too (by `Bruno Aristimunha`_).

- :class:`braindecode.models.MSVTNet` raises ``ValueError`` at construction for ``pool1_size`` or ``pool2_size``
  below 1, where 0 raised ``ZeroDivisionError``, and :class:`braindecode.models.CodeBrain` with attention
  dropout 1.0 returns finite outputs in training instead of NaN (by `Bruno Aristimunha`_).

- :func:`braindecode.preprocessing.preprocess` keeps ``y``, ``crop_inds`` and ``metadata`` of a windows dataset in step with the epochs
  after ``drop`` or ``drop_bad``; before, windows after a dropped one got the label of another window (:gh:`1859` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- Fix :func:`braindecode.preprocessing.preprocess` raising ``AttributeError`` after it changed the first recording
  when a :class:`~braindecode.preprocessing.Preprocessor` gets a ``functools.partial`` or a callable instance.
  Such preprocessors apply normally but cannot be saved; their serialization records the callable's class
  and ``deserialize`` refuses it explicitly (:gh:`1861` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- Printing a model with unbuilt lazy layers, or calling its ``get_output_shape()``, runs a copy and leaves the model unbuilt:
  :class:`~braindecode.models.GCNsNet` without ``adjacency`` then fits its graph on the training data, not on the probe input,
  and CBraMod and CSBrain without ``n_chans`` or ``n_times`` no longer keep the shape of that input (:gh:`1860` by `Axel Coiffard-Donaty`_).

- :meth:`braindecode.datasets.EEGWindowsDataset.to_epochs_dataset` keeps windows that overlap a ``bad``-prefixed annotation (such as ``BAD_``), as the
  source dataset does; indexing such a window raised ``AttributeError`` (:gh:`1858` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- :meth:`braindecode.datasets.BaseConcatDataset.save` and ``preprocess(..., save_dir=...)`` store numpy scalar or array preprocessor and windower
  kwargs as plain JSON values, where they raised ``TypeError`` and left a partial save directory (:gh:`1863` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- :meth:`braindecode.datasets.BaseConcatDataset.split` accepts a list of NumPy arrays or ``range`` objects (for example KFold indices),
  where it raised ``TypeError`` (:gh:`1879` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- :class:`braindecode.models.TSception` raises ``ValueError("pool_size must be >= 4, ...")`` at construction for
  ``pool_size`` below 4, where ``pool_size`` 2 or 3 raised ``ZeroDivisionError`` (:gh:`1855` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- :func:`braindecode.visualization.cascading_layer_reset` and ``reset_parameters`` now redraw the weights of :class:`~braindecode.modules.Conv2dWithConstraint`, :class:`~braindecode.modules.Conv1dWithConstraint`, :class:`~braindecode.modules.LinearWithConstraint` and :class:`~braindecode.modules.MaxNormLinear` (for example in EEGNet), and reset ``nn.MultiheadAttention``; before, trained weights stayed (:gh:`1864` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- :class:`braindecode.datasets.MOABBDataset` adds ``interval[0]`` once, not twice, to the trials of recordings without a stim
  channel, raws read from MOABB's raw cache included: with ``interval[0] != 0``, these trials and their windows start
  ``interval[0]`` earlier, where ``dataset.get_data()`` puts them (:gh:`1849` by `Axel Coiffard-Donaty`_).

- :func:`braindecode.visualization.compute_metrics` sums absolute attribution values in the denominator of
  ``RelevanceMassAccuracy_topperc``, keeping scores in ``[0, 1]`` for signed or all-negative maps
  (by `Chen-Yang Su`_).

- :class:`braindecode.modules.ChannelLayer` no longer copies a positioned scalp derivation such as ``C3-P3`` into target ``C3``
  as an observed channel, nor interpolates from it as a potential. Montages from ``mne.set_bipolar_reference`` now map
  differently, and ``"exact"`` raises when such a target cannot be derived (:gh:`1848` by `Axel Coiffard-Donaty`_).

- :func:`braindecode.modules.aggregate_probas` no longer reads outside its buffer for Fortran-ordered
  logits (for example a permuted tensor, then ``.numpy()``), which gave arbitrary values or a crash;
  outputs for other memory orders are unchanged (:gh:`1839` by `Axel Coiffard-Donaty`_).

- ``from_pretrained`` loads checkpoints into lazy parameters instead of raising ``ValueError: Attempted to use an
  uninitialized parameter``. This hit :class:`braindecode.models.GCNsNet` without ``adjacency``, and CBraMod or CSBrain
  with ``n_chans`` or ``n_times`` unknown, as ``CBraMod.from_pretrained("braindecode/cbramod-pretrained", n_outputs=4)`` (:gh:`1838` by `Raghav Rathi`_).

- :class:`braindecode.models.STEEGFormer` largeV2 (``n_chans_pos=256``) resolves ``chs_info`` names, and HBN's ``E1`` ... ``E129``,
  to their slots instead of the identity mapping (:gh:`1836` by `Hamza Abdelhedi`_).

- :func:`braindecode.preprocessing.create_fixed_length_windows` raises a ``ValueError`` if ``stop_offset_samples`` exceeds the length of any
  recording (so one stop must fit all recordings), or if ``start_offset_samples`` is negative and :class:`mne.Epochs` is not used (it still
  drops such windows). These calls could return empty, truncated or fewer windows (:gh:`1834` by `Axel Coiffard-Donaty`_).

- :class:`braindecode.EEGRegressor` squeezes a ``(batch, 1)`` target, the shape that ``fit`` gives to a 1-D ``y``, when the
  module returns ``(batch,)``, so that each prediction meets its own target. Only such modules train differently than in
  2.1, and a criterion used with them now gets ``(batch,)`` targets (:gh:`1833` by `Axel Coiffard-Donaty`_).

- :class:`braindecode.modules.FilterBankLayer` with ``method="iir"`` designs the filters with ``output="ba"`` when
  ``iir_params`` has no ``output``, instead of raising ``KeyError: 'a'``, and no longer changes the caller's ``iir_params``
  when ``output`` is ``"sos"`` (:gh:`1832` by `Axel Coiffard-Donaty`_).

- :class:`braindecode.datasets.NMT` matches ``Labels.csv`` by record name also without ``recording_ids``: labels, age and
  gender change if the rows are not in the order of the files, and a partial download loads
  (:gh:`1828` by `Axel Coiffard-Donaty`_).

- :func:`braindecode.preprocessing.filterbank` marks the bands of a bad channel as bad. Only recordings with bad channels
  are affected: after it, ``pick(exclude="bads")`` drops these bands and an average reference leaves them out
  (:gh:`1825` by `Axel Coiffard-Donaty`_).

- :class:`braindecode.datasets.MOABBDataset` no longer shifts the trials of recordings whose ``first_samp`` is not 0 (for
  example cropped ones) by ``first_samp`` samples: their windows change, and trials that fell past the end come back
  (:gh:`1827` by `Axel Coiffard-Donaty`_).

- :func:`braindecode.augmentation.functional.channels_shuffle` draws the channel mask and the permutation from one generator:
  direct calls with an int ``random_state`` may shuffle differently than in 2.1, and
  :class:`braindecode.augmentation.ChannelsShuffle` outputs are unchanged (:gh:`1824` by `Axel Coiffard-Donaty`_).

- :class:`braindecode.models.SincShallowNet` used torch ``momentum=0.99`` in its batch normalization layers, which
  is Keras ``momentum=0.01``, so the running statistics kept only the last batch. The new ``batch_norm_momentum=0.01``
  matches the Keras reference: models trained with 2.1.0 or earlier get different running statistics when trained
  again, while saved checkpoints load and give the same eval outputs (:gh:`1842` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- :class:`~braindecode.models.BrainModule` applies ``channel_dropout_prob`` to the
  sensors before the merger and the STFT, as brainmagick does. It zeroed STFT feature
  rows before, so training with ``n_fft`` set changes; evaluation is unchanged
  (:gh:`1844` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- The :ref:`pretraining-overlap` example matches a planned evaluation dataset on its class name or its MOABB
  ``nemar_id``, the id most braindecode cards list. On the class name alone it reported datasets a checkpoint was
  pretrained on as held out, such as PhysionetMI for LaBraM (:gh:`1841` by `Raghav Rathi`_).

- :class:`~braindecode.models.SleepStagerChambon2018`, :class:`~braindecode.models.CTNet`,
  :class:`~braindecode.models.TCFormer`, :class:`~braindecode.models.SignalJEPA`,
  :class:`~braindecode.models.CodeBrain`, :class:`~braindecode.models.EEGTCNet`,
  :class:`~braindecode.models.FBCNet`, :class:`~braindecode.models.FBMSNet`,
  :class:`~braindecode.models.IFNet`, :class:`~braindecode.models.MIRepNet`,
  :class:`~braindecode.models.MSCFormer`, :class:`~braindecode.models.SAMBA`,
  :class:`~braindecode.models.TFMTokenizer` and :class:`~braindecode.models.TIDNet`
  now raise ``ValueError`` at construction when the declared ``n_times`` (or
  ``input_window_seconds``) is below their minimum, instead of building and failing
  in every forward (:gh:`1852` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- :class:`braindecode.models.SincShallowNet` now raises a ``ValueError`` at construction when
  a filter starts at or above ``sfreq / 2``, or with ``bandwidth=0``; before, a cutoff landing
  exactly on Nyquist (for example the defaults at ``sfreq=64``) returned NaN (:gh:`1851` by
  `@ptlnextdoor <https://github.com/ptlnextdoor>`_).

- :class:`~braindecode.models.EEGITNet` raises a ``ValueError`` at construction when ``tcn_in_channel`` is not
  ``7 * n_filters_time``; before, any ``n_filters_time`` other than 2 built and then failed in ``forward``
  (:gh:`1850` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- :class:`braindecode.models.BrainModule` with ``channel_dropout_type`` set now selects channels from MNE ``chs_info``;
  before, it dropped no channel for such input (:gh:`1854` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

Code health
============

- Channel-type parsing of ``chs_info`` dicts now lives in one place,
  :func:`braindecode.util.channel_type_of`, used by
  :class:`braindecode.modules.ChannelLayer` and
  :class:`braindecode.models.BrainModule` (by `Bruno Aristimunha`_).

- Twelve model docstrings (BIOT, CBraMod, CodeBrain, EEGPT, SPARCNet and others) now document every
  constructor argument, and a test fails when a model adds one without documenting it
  (:gh:`1829` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).


Current 2.1.0 (2026-11-23)
===============================

Enhancements
============

- Every non-tokenizer model accepts ``model(x, return_features=True)`` and returns
  a dictionary with ``"features"``, a mean-pooled 2-D ``"embedding"`` of shape
  ``(batch, dim)``, and ``"cls_token"``; :class:`~braindecode.models.CBraMod`,
  :class:`~braindecode.models.CSBrain`, and :class:`~braindecode.models.GCNsNet`
  also build their classification heads at construction when input shapes are known
  (by `Bruno Aristimunha`_).
- Models built with ``n_outputs=None`` have ``nn.Identity`` as ``final_layer`` (head layers elsewhere, as in BDTCN, DuIN
  or SSTDPN, get no gradient). The default ``reset_head`` swaps the last Linear or Conv of a head that has no weight constraint
  and no other layer sized by ``n_outputs``; EEGITNet, EEGNeX, EEGTCNet, FBCNet, FBMSNet, IFNet, MSVTNet and USleep raise as before (by `Bruno Aristimunha`_).
- Add :func:`braindecode.training.info_nce`, the InfoNCE (NT-Xent) contrastive
  loss, and the example :ref:`contrastive-pretraining-eeg`, which pretrains a
  headless model and then probes and fine-tunes it (by `Bruno Aristimunha`_).
- LUNA and MetaNeuromotorHand skip the unused attention weights (outputs move by at most 2e-6), TinyMyo builds its
  rotary table once, BaRISTA no longer syncs with the host in eval, and SCCNet, TSception, CSBrain (channels_last),
  EEGInceptionMI, EEGNeX and NeuroRVQTokenizer (bfloat16 autocast) no longer raise (:gh:`1786` by `Bruno Aristimunha`_).
- Add :meth:`braindecode.models.EEGModuleMixin.adapt_input` to adapt a built model, in
  place and with unchanged ``state_dict`` keys, to another EEG montage or sampling
  rate; ``get_config`` saves the adaptation (by `Bruno Aristimunha`_).
- ATCNet, CareSleepNet, EEGInceptionMI, FBCNet, FBMSNet, IFNet, Labram (``neural_tokenizer=True``), NeuroRVQTokenizer, PBT
  and SeizureTransformer read the window length from the input instead of the length stored at build, so other lengths run
  with unchanged weights, and outputs at the build length stay the same (by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.DeepSOZ` (Shama et al., 2023), which detects seizures second by second and,
  with ``return_soz=True``, gives one seizure onset zone logit per channel; it reproduces the outputs of the
  DeepSOZ-HEM challenge model exactly (:gh:`1771` by `Raghav Rathi`_).
- Linearize the landing-page architecture and modality bar charts, add live
  dark/light theme synchronization to the Plotly models visualization, align and
  format the interactive models summary DataTable, and resolve WCAG 2.2 AA
  contrast, keyboard focus, layout-shift, and print-stylesheet gaps across the
  documentation (:gh:`1772` by `Bruno Aristimunha`_).
- Redesign the documentation landing page, unify the top navigation bar and
  sub-page palette, add a one-click Zenodo software citation hub
  (``10.5281/zenodo.8214376``), and pre-render the native-CSS model zoo explorer
  with API hover previews across all 103 architectures (:gh:`1750` by
  `Bruno Aristimunha`_).
- Speed up serialized dataset saving and lazy reloading in
  :func:`braindecode.datautil.serialization.load_concat_dataset` and
  :meth:`braindecode.datasets.BaseConcatDataset.save` by dispatching
  ``preload=False`` header reads across threads, serializing ``description.json``
  directly with ``json``, scanning directory layouts in one ``os.scandir`` pass,
  and streamlining the preprocessing, SAE/REVE, EEGPrep, and temporal
  generalization gallery examples (:gh:`1756` by `Bruno Aristimunha`_).
- Add ``scripts/ci_plan.py`` and ``pytest --select-models`` to select affected tests and
  models from pull-request diffs, shard full runs across four workers, and schedule the
  cross-OS, Python, and ``torch.compile`` matrix daily (:gh:`1753` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.SAMBA` (Hong et al., NeurReps 2026), an EEG
  foundation model that reads electrode positions through a coordinate-driven
  spatial embedding and models time with Mamba-2 (:gh:`1689` by `Jiazhen Hong`_).
- The encoders of :class:`braindecode.models.SAMBA` are on the Hugging Face Hub at
  ``braindecode/samba-2s-pretrained`` and ``braindecode/samba-100s-pretrained``
  (:gh:`1739` by `Bruno Aristimunha`_).
- Foundation models raise a ``ValueError`` with both channel counts, through
  :func:`braindecode.functional.check_n_chans`, when the input does not have the
  channels they were built for (:gh:`1605` by `Julien Gadonneix`_).
- :class:`braindecode.models.CSBrain`, :class:`~braindecode.models.EEGCLIP`,
  :class:`~braindecode.models.MEDFormer`, :class:`~braindecode.models.PBT`,
  :class:`~braindecode.models.TFMTokenizer`, :class:`~braindecode.models.NeuroRVQ`,
  :class:`~braindecode.models.NeuroRVQTokenizer`, :class:`~braindecode.models.MAPA`,
  :class:`~braindecode.models.BrainOmni` and :class:`~braindecode.models.BrainTokenizer`
  map other electrode montages with ``channel_strategy``, one per sample in a padded
  batch; models that read their input natively take no ``channel_strategy`` (:gh:`1608`
  by `Julien Gadonneix`_).
- Extend :ref:`multiple-discrete-targets-TUH` with target switching, the relation
  between recording descriptions and window metadata, and recording-level subset
  selection (:gh:`1596` by `Daria Agafonova`_).

- Training on preloaded recordings, as in the tutorials and with MOABB data
  after preprocessing, spends less time reading windows. On a 10-minute, 64-channel
  recording, one pass of a ``DataLoader`` (batch 64, no model) over its 1491
  windows of 4 s takes 0.32 s instead of 0.47 s, and 0.44 s instead of 0.83 s
  with ``targets_from="channels"``. Windows, targets and crop indices are
  unchanged. :class:`braindecode.datasets.EEGWindowsDataset` now slices each
  window from the preloaded array without the channel parsing of
  ``raw._getitem``, and finds the misc channels from their kind instead of
  calling ``raw.get_channel_types()`` (:gh:`1651` by
  `@ptlnextdoor <https://github.com/ptlnextdoor>`_).

- Add :class:`braindecode.models.TinyMyo` (Fasulo et al., IEEE TBME 2026), a small sEMG foundation
  model; its encoder is on the Hugging Face Hub at ``braindecode/tinymyo-pretrained``, its gesture classifiers
  at ``braindecode/tinymyo-db5``, ``-epn612`` and ``-uci-emg`` (:gh:`1649` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_, :gh:`1717` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.ChannelLayer` takes one montage per sample: a model
  with a ``channel_strategy`` now takes the ``pos``/``ch_mask`` batches of
  :func:`~braindecode.datasets.pad_channels_collate` (:gh:`1593` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.JungMAE`, the GeoNIRS authors' implementation of the
  masked autoencoder of Jung et al. (IEEE BCI 2025); its encoder is on the Hugging Face
  Hub at ``braindecode/jungmae-pretrained`` (:gh:`1589` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.MtReNIRS` (Chae et al., 2026), a montage-aware fNIRS
  foundation model with a QK-norm rotary transformer; its encoder is on the Hugging Face
  Hub at ``braindecode/mtrenirs-pretrained`` (:gh:`1590` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.GeoNIRS` (Li et al., 2026), an fNIRS foundation model
  conditioned on the source-detector geometry; its encoders are on the Hugging Face Hub at
  ``braindecode/geonirs-base-pretrained`` and ``-large-pretrained`` (:gh:`1591` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.FNIRSCNN1D`, the 1D-CNN of Trakoolwilaiwan et al.
  (Neurophotonics 2018) as the GeoNIRS benchmark implements it (:gh:`1592` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.FNIRST` and :class:`~braindecode.models.FNIRSPreT`
  (Wang et al., IEEE JBHI 2022); :class:`~braindecode.modules.MultiHeadAttention` gains ``qkv_bias`` (:gh:`1584` by
  `Bruno Aristimunha`_).
- Add :class:`braindecode.models.FNIRSNet` (Wang et al., IEEE TNSRE 2023), the first fNIRS
  model of braindecode, with delayed-hemodynamic-response and depthwise-separable convolutions;
  ``fNIRS`` joins the modality vocabulary of the models table (:gh:`1579` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.FNIRS4D` (Wang et al., IEEE TIM 2026), a diagonal
  state-space (S4D) fNIRS model, with ``fnirs_*`` helpers for HbO/HbR ``chs_info`` in ``braindecode.models.util`` (:gh:`1582` by
  `Bruno Aristimunha`_).
- :class:`braindecode.models.CodeBrain` compiles with ``torch.compile`` into one graph: its lazy
  kernel-norm initialisation no longer reads a tensor's value on every forward (19 graph breaks
  and 21 compiled graphs for two training steps before, on every device). Checkpoints and
  outputs are unchanged (:gh:`1578` by `Bruno Aristimunha`_).
- :func:`braindecode.functional.masked_group_norm` groups the channels with a view and
  counts the real entries from the mask, without a permute or a full-size masked count:
  same outputs and gradients, 28-38% less time forward and backward at CBraMod and
  LaBraM shapes on CPU and Apple MPS, and 17-44% shorter training steps of these models
  on Intel Gaudi2 (:gh:`1575` by `Bruno Aristimunha`_).
- :class:`braindecode.models.BIOT` returns its transformer tokens under
  ``"tokens"`` with ``return_features=True``, ``(batch, n_chans, n_patches,
  emb_size)`` and zero for padded channels, like CBraMod and LaBraM; they could
  only be read with a forward hook on ``encoder.transformer``. Outputs and
  ``"features"`` are unchanged (:gh:`1570` by `Hamza Abdelhedi`_).
- The docstrings of :class:`braindecode.models.NeuroPose`,
  :class:`~braindecode.models.VEMG2Pose` and :class:`~braindecode.models.SensingDynamics`
  show how to train them with :class:`braindecode.EEGRegressor` (:gh:`1619` by `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA` takes ``return_features=True``, like the other
  foundation models: it returns the normed encoder output before the head,
  ``(batch, n_patches, num_queries * embed_dim)``, as ``"features"`` (:gh:`1565` by `Hamza Abdelhedi`_).
- :class:`braindecode.models.LUNA` implements ``reset_head``, so
  ``from_pretrained`` can load it with a new ``n_outputs``; a reconstruction
  model (``n_outputs=0``) becomes a classifier (:gh:`1568` by `Hamza Abdelhedi`_).
- Add :class:`braindecode.models.BBL`, the MEG encoder of *The Brain's Bitter Lesson* (Jayalath et al.,
  ICML 2025), with ``ch_mask``, ``temporal_mask`` and the CamCAN weights at
  ``braindecode/bbl-pretrained`` (:gh:`1553` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.MEGGPT` (MEG-GPT, Huang et al., Imaging Neuroscience 2026), a
  source-space MEG foundation model with a frozen EphysTokenizer and a causal time-attention GPT, with
  ``ch_mask``, ``token_mask`` and the weights at ``braindecode/meggpt-pretrained`` (:gh:`1555` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.Pratibha2` (PRATIBHA-2, formerly MANAS-2), a dense-attention
  EEG foundation model; its encoder, converted from ``MannasAI/pratibha-2``, is on the Hugging
  Face Hub at ``braindecode/pratibha2-pretrained`` (:gh:`1654` by `Mahir Jain`_, :gh:`1723` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.MEGXL`, the MEG-XL brain-to-text foundation model (Jayalath and Parker
  Jones, ICML 2026): a frozen BioCodec tokenizer and a criss-cross transformer pretrained on 150 s MEG
  windows, with the weights at ``braindecode/megxl-pretrained`` (:gh:`1554` by `Bruno Aristimunha`_).
- Add :class:`braindecode.modules.SEANetEncoder` and :class:`~braindecode.modules.SEANetDecoder` (EnCodec's SEANet, with :class:`~braindecode.modules.SEANetConv1d`, :class:`~braindecode.modules.SEANetConvTranspose1d`, :class:`~braindecode.modules.SEANetLSTM` and :class:`~braindecode.modules.SEANetResBlock`), moved from :class:`braindecode.models.BrainOmni`, whose parameters and outputs are unchanged. They take ``in_channels``/``out_channels``, ``n_residual_layers``, ``dilation_base``, ``compress``, ``true_skip`` and ``causal`` (:gh:`1553` by `Bruno Aristimunha`_).
- Add :class:`braindecode.modules.SpatialTemporalBlock`, moved from BrainOmni, and give
  :class:`~braindecode.modules.PreNormTransformerBlock` the ``eps``, ``drop_path`` and ``attn_mask`` of
  STEEGFormer's encoder block, which it replaces; no weight changes (:gh:`1720` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.TCCNet`, a causal temporal-convolution model
  for sEMG gesture recognition with average-over-time and context-attention
  classification heads (:gh:`1562` by `Arslan Shafique`_, :gh:`1714` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.CareSleepNet` (Wang et al., IEEE JBHI 2024), a sleep stager
  that labels a sequence of consecutive epochs of EEG and EOG in one pass, one prediction per
  epoch, ``(batch, n_outputs, n_epochs)`` (:gh:`1653` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_, :gh:`1717` by `Bruno Aristimunha`_).
- A model loaded with :meth:`~braindecode.models.EEGModuleMixin.from_pretrained` shows where its weights come from: in a notebook (``model`` as the last line of a cell) a panel lists the input geometry, the Hub repository and commit, the licence, the base model and the datasets of the model card (linked to NEMAR, OpenNeuro or the Hub), and a module table with each block marked as loaded from the checkpoint or initialised here, e.g. a head rebuilt for a new ``n_outputs``; ``print(model)`` adds the same facts below the torchinfo table. Both ask users, and AI agents reading the output, to cite Braindecode with its `Zenodo DOI <https://doi.org/10.5281/zenodo.8214376>`__. The card offers BibTeX/APA downloads and selectable citation text, and links training datasets to NEMAR, EEGDash catalogue searches and documented braindecode readers. ``from_pretrained`` now warns when no parameter of the model was loaded from the checkpoint, which happened silently when the checkpoint's keys did not match the model (:gh:`1558` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.CORTEG` (Yang et al., NeurIPS 2026), an ST-EEGFormer adapted to
  intracranial ECoG by electrode position, with a high-gamma token stream and ``ch_mask``;
  the weights are at ``braindecode/corteg-small-pretrained`` (:gh:`1551` by `Julien Gadonneix`_).
- Add :class:`braindecode.models.NICE`, the EEG/MEG encoder of the NICE image-decoding framework
  (Song et al., ICLR 2024): TSConv plus a projector into the CLIP image space, with an optional
  input-time ``mask`` for downstream SSL losses (:gh:`1556` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MAPA` accepts ``ch_mask`` with per-sample
  ``sensor_indices``, ``(batch, n_chans, 3)``, so a batch can mix recordings with
  different montages and channel counts; ``return_features`` also returns the
  per-channel ``"tokens"``, zero for padded channels (:gh:`1550` by
  `Julien Gadonneix`_).
- :class:`braindecode.models.CBraMod` accepts ``ch_mask`` with the encoder output (``return_features=True``): padded channels are masked in the spatial attention and the GroupNorm statistics, and their tokens are zero. The flattened classification head is tied to the channels and refuses the mask (:gh:`1544` by `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA` accepts ``ch_mask``, so a batch can mix recordings with different channel counts: padded channels are left out of the GroupNorm statistics, the location normalisation and the channel cross-attention, and each recording gets the output it gets alone. LUNA also scripts without a first eager forward (:gh:`1543` by `Bruno Aristimunha`_).
- :class:`braindecode.models.BIOT` accepts ``ch_mask``, so a batch can mix recordings with different channel counts: padded channels are masked in the linear attention and in pooling, and each recording gets the output it gets alone (:gh:`1542` by `Bruno Aristimunha`_).
- :class:`braindecode.models.REVE` and :class:`~braindecode.models.Labram` accept a
  ``ch_mask`` of real channels, as the iEEG foundation models of :gh:`1487`; REVE's
  classification head needs ``attention_pooling=True`` and Labram
  ``neural_tokenizer=True``. Their token outputs are zero for padded channels, and
  ``return_features`` also returns them as ``"tokens"``, ``(batch, n_chans,
  n_patches, dim)`` (:gh:`1539` by `Julien Gadonneix`_).
- With ``return_features=True``, :class:`braindecode.models.BrainBERT`,
  :class:`~braindecode.models.EpiNT`, :class:`~braindecode.models.Brant`,
  :class:`~braindecode.models.PopulationTransformer`,
  :class:`~braindecode.models.BaRISTA`, :class:`~braindecode.models.DIVER1` and
  :class:`~braindecode.models.MVPFormer` also return ``"tokens"``, the per-token
  encoder output ``(batch, n_chans, n_tokens, dim)`` with the tokens of padded
  channels zero; DIVER1 gains
  ``return_features`` (:gh:`1540` by `Julien Gadonneix`_).
- The :ref:`weight-audit-tutorial` ranks bands, time windows and channels
  from the weights of a released :class:`braindecode.models.EEGNet`, then
  compares the rankings with occlusion on three PhysioNet participants
  (:gh:`1538` by `Yiheng Li`_, :gh:`1641` by `Bruno Aristimunha`_).
- :ref:`install_gaudi` lists two attention issues of Gaudi software 1.21.4 that give no
  error: wrong values in eager mode when two calls take transposed views with as many
  elements in different shapes (:class:`braindecode.models.AXON`), and no gradient for a
  learnable ``attn_mask`` (:class:`braindecode.models.DIVER1`)
  (:gh:`1599` by `Bruno Aristimunha`_).
- Add :func:`braindecode.training.szcore_event_scores`, SzCORE event-based seizure scoring
  (Dan et al., Epilepsia 2025) with its default rules; it matches timescoring 0.0.7
  (:gh:`1735` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- Add the :ref:`seizure-alarm-chbmit` tutorial. A seizure detector trained on two CHB-MIT
  patients is tested on a third, and :func:`braindecode.training.szcore_event_scores`
  scores its alarms (:gh:`1736` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- Restyle the applied-examples gallery figures after :gh:`1761` and run the ECoG trialwise and
  fixed-length-window examples in the gallery as ``plot_bcic_iv_4_ecog_trial`` and
  ``plot_create_fixed_window_length``, with redirects from the old pages (:gh:`1789` by `Bruno Aristimunha`_).

API and behavior changes
========================

- Every model's ``forward`` takes its signal as ``x`` and :class:`braindecode.models.LUNA` its
  positions as ``pos``. Calling a model with the old keywords (``X``, ``input``, ``inputs``, ``eeg``,
  ``input_tensor``, ``channel_locations``) warns and keeps working until 2.3, when calling the
  model; direct ``model.forward(...)`` calls and TorchScript-scripted models take the new
  names only (by `Bruno Aristimunha`_).
- The 2.0 constructor flags ``return_feats``, ``return_feature``, ``return_encoder_output`` and
  ``return_features`` of 16 models warn and keep their 2.0 output and head until 2.3 (eager only:
  ``torch.jit.script`` raises for a flag-built model, which scripted in 2.0);
  call ``model(x, return_features=True)`` instead. The flags are read when the model is built:
  setting one as an attribute afterwards, which switched the output in 2.0, no longer changes it.
  Whole models saved with 2.0 (``torch.save(model)``) that were built with one of these flags
  return logits when loaded now instead of their 2.0 feature output, and AttnSleep ones, built
  without a head, raise ``AttributeError``; rebuild the model and load its weights, or save
  with ``save_pretrained`` (by `Bruno Aristimunha`_).
- ``to_dense_prediction_model`` raises ``ValueError`` on every model except Deep4Net, EEGNet,
  ShallowFBCSPNet, EMG2QwertyNet and NeuroPose, which affects code that converted any other model (by `Bruno Aristimunha`_).
- Registered models declare their time and channel axes, and :class:`braindecode.models.EEGModuleMixin` checks channel counts
  and lengths before ``forward``: a length off by at most 1% of ``n_times`` and one step snaps to it with a one-time
  ``UserWarning`` unless ``on_non_divisible="error"``; larger mismatches raise ``ValueError``. The check runs
  when calling the model; calling ``forward`` directly keeps the 2.0 behavior, a ``RuntimeError``
  from inside the model on mismatched shapes (by `Bruno Aristimunha`_).
- Dicts returned for ``return_features=True`` gained keys: every native dict now also holds
  ``"embedding"``, and those of BIOT, CBraMod, BaRISTA and MVPFormer hold ``"tokens"`` or
  ``"logits"``; code unpacking such a dict by position or asserting its exact keys breaks
  (by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGInceptionMI` no longer exposes an ``ave_pooling`` module
  (inlined as ``F.avg_pool2d``); its outputs and state dict are unchanged
  (by `Bruno Aristimunha`_).
- Whole models saved with 2.0 (``torch.save(model)``) no longer load when they hold private
  blocks that moved or were replaced since 2.0 — :class:`braindecode.models.BrainModule`
  (its ``_GLU`` is now :class:`torch.nn.GLU`) and the BrainOmni spatial-temporal/RoPE blocks
  (now in :mod:`braindecode.modules`) raise ``AttributeError`` on unpickling; rebuild the
  model and load its weights (``load_state_dict`` and ``from_pretrained`` are unchanged),
  or save with ``save_pretrained`` (by `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA` restores the hidden ``norm_layer`` in
  ``channel_location_embedder`` and ``cross_attn.ffn`` via :class:`braindecode.modules.TimmMlp`
  so released ``PulpBio/LUNA`` checkpoints load strictly. A LUNA saved with 2.0 lacks the weights
  and biases of these two LayerNorms: a strict load fails, and ``from_pretrained`` loads it with
  freshly initialized LayerNorms and no warning, so it predicts differently. To keep its 2.0
  outputs, set ``channel_location_embedder.norm`` and ``cross_attn.ffn.norm`` to ``nn.Identity()``,
  before ``load_state_dict`` or after ``from_pretrained`` (:gh:`1758` by
  `@aloneangel45 <https://github.com/aloneangel45>`_).
- :class:`braindecode.models.USleep` crops the upsampled tensor at the start before each skip connection,
  like U-Time's ``CropToMatch``, so at an odd level each residual sample meets its own pooled pair. A USleep
  trained with 2.0 loads but gives different predictions (:gh:`1730` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- :func:`braindecode.functional.scaled_dot_product_attention` emits a ``FutureWarning``
  when ``fused_in_lazy`` is set: it has had no effect since :gh:`1581` and will be
  removed in 2.2 (:gh:`1701` by `Bruno Aristimunha`_).
- Eight public names with no user in braindecode, listed in :gh:`1442`, emit a
  ``FutureWarning`` and will be removed in 2.2, e.g. ``braindecode.util.corr``
  (:gh:`1734` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.datasets.CHBMIT` and :class:`braindecode.datasets.SIENA` now name
  each annotation after the ``eventType`` column of its ``events.tsv`` (``"sz"``,
  ``"bckg"``, ...). Rows with a missing ``eventType`` keep their BIDS ``trial_type``.
  Before, a seizure could have the same name as background (:gh:`1650` by
  `@ptlnextdoor <https://github.com/ptlnextdoor>`_).

- :class:`~braindecode.models.REVE`, Pratibha2 and ST-EEGFormer build offline: REVE's 543 positions come from
  MNE's montages (within 2e-8 m of the release) and ``RevePositionBank`` ignores ``url``, ``timeout``, ``cache_dir``;
  ``resolve_channel_positions`` takes an exact name, else the last entry equal ignoring case (:gh:`1687` by `Bruno Aristimunha`_).

- Braindecode now requires MNE-Python 1.13.0 or later, whose spherical-spline interpolation
  centres both montages on the fitted head origin; ``standard_*`` montage names resolve to the
  ``colin27_*`` names MNE 1.13 gives them (:gh:`1615` by `Bruno Aristimunha`_).

- :class:`~braindecode.models.SleepFM` and :class:`~braindecode.models.SleepFMStager` take
  ``ch_mask``, ``True`` for real channels; the 2.0 ``channel_mask`` (also positional and in
  ``SleepFM.encode``) warns and is inverted until 2.3. SleepFM no longer attends over a lone real
  channel (:gh:`1603` by `Julien Gadonneix`_).
- Looking up the removed ``braindecode.datautil.scale`` now raises
  :class:`AttributeError`, so ``hasattr`` and ``getattr`` with a default work
  for this name (:gh:`1674` by `Bruno Aristimunha`_).
- On Intel Gaudi, :func:`braindecode.functional.scaled_dot_product_attention` and
  :class:`braindecode.models.Labram` no longer call the Gaudi bridge's ``FusedSDPA``
  themselves: they call torch's SDPA on every device, which Habana's attention setting
  runs on the fused kernel, with or without a mask. The new page :ref:`install_gaudi`
  gives the plugins to install, the setting of each Gaudi software version and the known
  issues. Without the setting, attention on Gaudi runs op by op; the ``fused_in_lazy``
  parameter now has no effect. With the setting, on one Gaudi2 card (bfloat16 autocast,
  3 x 100 windows of 32 channels x 6000 samples per step), LaBraM steps with ``ch_mask``
  are 4 % shorter compiled and 22 % shorter in eager mode; LaBraM without ``ch_mask``
  and EEGPT in eager mode stay within 0.5 %, and EEGPT compiled steps are 1.6 % longer
  (:gh:`1581` by `Bruno Aristimunha`_).
- Gaudi lazy mode (``PT_HPU_LAZY_MODE=1``) is not supported (:ref:`install_gaudi`), and
  the code that ran only there is gone: :class:`braindecode.models.BrainModule` gates
  with :class:`torch.nn.GLU` again (hpu-ops runs ``glu`` on Gaudi, eager and compiled),
  :class:`braindecode.models.CodeBrain` sums its skip connections one by one, and the
  group norm of :class:`braindecode.models.SignalJEPA` and the rotary embedding of
  :class:`braindecode.models.ZUNA` no longer check for lazy mode. CPU, CUDA, and Gaudi
  eager and compiled runs execute the same operations as before. Two Gaudi branches that
  also ran in eager and compiled mode go as well, measured on one Gaudi2 card with
  Habana's attention setting and hpu-ops: :class:`braindecode.modules.ChannelMerger`
  computes ``weights @ x`` on every device, at 0.99x to 1.00x the step time of its
  transposed Gaudi form (DANCE and ``BrainModule(use_merger=True)``, 21 channels x 6000
  samples, batch 64), and :func:`braindecode.functional.scaled_dot_product_attention`
  hands float32 attention with dropout to torch's SDPA on Gaudi, whose fused kernel takes
  0.39x (EEGPT shapes) and 0.54x (REVE) the time of the math path in eager mode, 0.75x
  and 0.88x compiled; the CPU keeps the math path (:gh:`1583` by `Bruno Aristimunha`_).
- :class:`~braindecode.EEGClassifier` reads a float target with the shape of the
  predictions as class probabilities (v2.0.0 raised) and any other as class indices;
  probabilities need ``module__n_outputs`` or ``classes`` (:gh:`1630`, :gh:`1692` by `Bruno Aristimunha`_).

Requirements
============

- The ``eegprep`` extra (and ``all``) requires ``torch>=2.7`` on Python 3.11:
  every eegprep release for Python 3.11 needs ``sympy>=1.14``, while torch 2.6
  pins ``sympy==1.13.1``. Installing ``braindecode[eegprep]`` with torch 2.6 on
  Python 3.11 now fails with this explicit requirement instead of an opaque
  resolver conflict (:gh:`1535` by `Bruno Aristimunha`_).

Bug fixes
==========

- ``from_pretrained`` loads a checkpoint whose ``README.md`` has a YAML header that cannot be parsed,
  with ``card_data`` set to ``None`` (:gh:`1808` by `Bruno Aristimunha`_).
- ``from_pretrained`` warns and loads the weights when downloading the model card fails
  (network error, rate limit), with ``card_data`` set to ``None``; the card is metadata
  only (:gh:`1804` by `Bruno Aristimunha`_).
- :meth:`braindecode.models.CodeBrain.reset_head` replaces only the output layer of its head and keeps the two hidden layers,
  so ``reset_head(k)`` and ``from_pretrained(..., n_outputs=k)`` with a new ``k`` no longer raise :class:`NotImplementedError`
  (:gh:`1802` by `Bruno Aristimunha`_).
- :class:`braindecode.models.REVE` keeps the ``on_missing="drop"`` channel index as a buffer, so ``.to()`` moves it
  instead of a copy at every forward, and :class:`braindecode.models.BaRISTA` range-checks ``spatial_indices`` before
  moving them, so CPU indices are read on the CPU (:gh:`1796` by `Bruno Aristimunha`_).
- A refit or ``clone`` of a fitted :class:`braindecode.EEGClassifier` or :class:`braindecode.EEGRegressor` infers
  ``n_outputs``, ``n_chans``, ``n_times`` and ``chs_info`` from its own data instead of reusing the first fit's, which could
  predict classes the new data does not have; ``get_params`` no longer lists inferred values (:gh:`1770` by `Raghav Rathi`_).
- Fix mobile navigation drawer visibility on the landing page, prevent narrow-viewport
  clipping across the numbers split, citation export hub, API headings, and ``320px``
  navbar, and expand mobile touch targets and search input sizing (:gh:`1769` by `Bruno Aristimunha`_).
- Add HTML redirects for the moved ``user_guide/channel_strategies.html`` and
  ``user_guide/cropped_inference.html`` documentation pages and update
  ``scripts/ci_plan.py`` (:gh:`1769` by `Bruno Aristimunha`_).
- Suppress spurious directory-mismatch warnings when :func:`~braindecode.preprocessing.preprocess`
  saves recordings to ``save_dir`` and replace ``memory_profiler`` process spawning in
  :ref:`benchmark-preprocess-parallel-serial` so ``spawn`` and parallel gallery workers succeed (:gh:`1756` by `Bruno Aristimunha`_).
- Speed up documentation builds (``make html-noplot`` no longer hangs with ``-j auto`` on macOS),
  fix the duplicate ``Parameters`` section in :class:`braindecode.datasets.BNCI2014_001`, and
  cache unchanged Sphinx-Gallery outputs in CI (:gh:`1752` by `Bruno Aristimunha`_).
- Fix ``SincShallowNet(activation=None)``, dense ``TIDNet`` layer registration,
  ``_EEGNeuralNet.get_iterator(drop_index=...)``, ``ft_surrogate`` tensor dtypes,
  ``SleepPhysionetChallenge2018`` ``urllib.request``, and ``BBCIDataset`` init (:gh:`1751` by `Bruno Aristimunha`_).
- Documentation: list all pre-trained models under ``braindecode[hub]`` in the API
  reference, deduplicate the DataTables assets and apply an accessible light/dark
  category palette on the models summary table, drop the render-blocking Google Fonts
  ``@import`` from ``style.css``, and strip unreferenced ``<clipPath>`` definitions
  from the logo SVGs (:gh:`1769` by `Bruno Aristimunha`_).
- :func:`braindecode.preprocessing.create_windows_from_events` rounds event durations to
  samples instead of truncating them, so trials, and windows inferred from them, can be
  one sample longer (:gh:`1727` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.augmentation.SensorsRotation` and its X, Y, Z variants document
  ``max_degrees``, and :class:`braindecode.datasets.EEGWindowsDataset` documents ``raw``
  (:gh:`1731` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.models.Pratibha2` returns the feature dict, not the logits, when it
  is compiled with ``torch.jit.script`` and called with ``return_features=True``
  (:gh:`1710` by `Bruno Aristimunha`_).
- :class:`braindecode.models.ATCNet`, :class:`~braindecode.models.EEGConformer` and ``HybridNet`` drop their
  legacy-key ``mapping``: it named keys no release wrote and pointed at missing keys. A contract test checks
  that every ``mapping`` value is a distinct ``state_dict`` key (:gh:`1732` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- ``braindecode.models`` and ``braindecode.models.util.get_summary_table`` work when
  braindecode is imported from a zip archive (:gh:`1670` by `Bruno Aristimunha`_).
- :class:`braindecode.augmentation.SegmentationReconstruction` with ``n_segments=None``
  derives the segment count per batch, so a shorter later batch no longer raises
  (:gh:`1733` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).
- Exported :class:`braindecode.models.EEGMiner` programs decompose without mutating
  :class:`~braindecode.modules.GeneralizedGaussianFilter` parameters in inference graphs
  (:gh:`1706` by `Bruno Aristimunha`_).
- :class:`braindecode.datasets.EEGWindowsDataset` and :class:`~braindecode.datasets.WindowsDataset`
  with ``targets_from="channels"`` raise ``ValueError`` when no ``misc`` channel remains
  (:gh:`1708` by `Bruno Aristimunha`_).
- :class:`braindecode.models.GCNsNet` gives isolated nodes (the fake nodes of the coarsening, flat
  channels) a rescaled Laplacian diagonal of 0, as in EEG-DL, not -1. Newly fitted graphs change, for
  example with 22 channels; saved models keep their stored graph (:gh:`1729` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.models.EEGConformer`, :class:`~braindecode.models.TSception` and :class:`~braindecode.models.MSVTNet`
  no longer run a training-mode forward pass at construction, which updated BatchNorm and drew
  random numbers, so seeded weights change (:gh:`1694` by `Bruno Aristimunha`_).
- :class:`braindecode.models.Deep4Net` with ``mean`` pooling trains right after construction
  and after ``get_output_shape()`` (:gh:`1694` by `Bruno Aristimunha`_).
- :class:`braindecode.models.CSBrain` builds its patch embedding once instead of forking the RNG
  and redrawing it, which did not restore the accelerator generator under ``with torch.device(...)``;
  seeded weights of its four patch-embedding convolutions change (:gh:`1645` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGMiner` exports with
  ``torch.export.export(..., strict=False)`` on PyTorch 2.6 (:gh:`1690` by `Bruno Aristimunha`_).
- ``convert_to_zarr`` and ``load_from_zarr`` work with a local Zarr installation.
  Uploading or downloading a dataset also requires ``huggingface_hub``
  (:gh:`1684` by `Bruno Aristimunha`_).
- :func:`braindecode.preprocessing.filterbank` keeps whole channel names: it cut each name
  with its band suffix to its last 15 characters (``MEG0111_8.0-13.0`` became
  ``EG0111_8.0-13.0``), a limit MNE no longer has (:gh:`1680` by `Bruno Aristimunha`_).
- Annotation preprocessors preserve existing event sample numbers in undated
  recordings with a nonzero first sample, including after cropping a recording
  (:gh:`1621` by `Bruno Aristimunha`_).
- :func:`braindecode.preprocessing.filterbank` preserves channel positions and
  their coordinate frame in the filtered channels (:gh:`1580` by `sixty-66`_).
- :class:`braindecode.models.LUNA` keeps its default channel locations in a
  non-persistent buffer, so ``model.to(device)`` moves them instead of leaving them
  on the CPU (:gh:`1616` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.models.SSTDPN` can be exported with PyTorch 2.6.
  The exported model projects each class prototype to its maximum norm
  before computing the logits (:gh:`1681` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGNet` loads the released weights of Guetschel and
  Tangermann; ``load_state_dict`` checks missing BatchNorm buffers against the
  checkpoint's PyTorch version (:gh:`1538`, :gh:`1639` by `Bruno Aristimunha`_).
- ``from_pretrained`` warns, naming up to ten of them, when most parameters outside
  ``final_layer`` are not loaded (a checkpoint in another format); it warned only when
  none was (:gh:`1702` by `Bruno Aristimunha`_).
- Overwriting a local Zarr store with ``convert_to_zarr`` keeps the old store if the
  export fails. Lazy loading then reads the new recordings, not the old memmap cache,
  which the overwrite deletes (:gh:`1627` by `Bruno Aristimunha`_).
- ``convert_to_zarr`` keeps the first sample and annotations of continuous recordings and the
  events and ``tmin`` of epochs (on the sample grid), and exports BIDS recordings, BIDS epochs
  and recordings without a description (:gh:`1668` by `Bruno Aristimunha`_).
- :class:`braindecode.models.CodeBrain` with a ``mask`` no longer crashes when
  ``patch_size`` differs from the embedding size ``emb_dim``, for example
  ``patch_size=128`` (``emb_dim=150``). ``mask_encoding`` replaces the masked raw
  patches but had size ``emb_dim``. It now has size ``patch_size``, as in
  :class:`braindecode.models.CBraMod`. The two are equal for the released
  ``patch_size=200``, so the released weights still load and outputs do not change.
  A checkpoint saved with a ``patch_size`` that is not a multiple of 25 has the old
  size and no longer loads; ``mask_encoding`` is a frozen zero vector, so drop that
  key from the state dict and load with ``strict=False`` (:gh:`1601` by
  `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.models.VEMG2Pose` resamples the encoder features to the rollout
  rate with ``align_corners=True``, as emg2pose does in ``pose_modules.py``. It used
  ``False``, so with the same weights its outputs differed from the reference
  implementation. Outputs of existing VEMG2Pose models change by a few thousandths of
  a radian with each of the four released checkpoints (``braindecode/VEMG2Pose-emg2pose``,
  ``braindecode/EMG2Pose-emg2pose`` and their ``-tracking`` variants). Parameters
  are unchanged, so released weights still load (:gh:`1613` by
  `@ptlnextdoor <https://github.com/ptlnextdoor>`_).

- :meth:`braindecode.datasets.BaseConcatDataset.save` saves a recording with the default
  ``description=None`` (it raised ``AttributeError``); windows keep ``targets_from`` and
  ``last_target_only`` when saved and loaded (:gh:`1610` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- :func:`braindecode.preprocessing.create_fixed_length_windows` with
  ``use_mne_epochs=True`` (also set by ``picks``, ``reject`` or ``flat``) passes
  ``targets_from`` and ``last_target_only`` to
  :class:`~braindecode.datasets.WindowsDataset` again and records them in
  ``window_kwargs``, so they survive saving and loading. :gh:`515` dropped them:
  with ``targets_from="channels"`` the target channels stayed in ``X`` and ``y``
  came from the recording metadata. Loading older fixed-length Epochs stores
  now restores their recorded target settings. The Hugging Face Hub (Zarr)
  format now also stores both settings for
  :class:`~braindecode.datasets.WindowsDataset`.
  :class:`~braindecode.datasets.WindowsDataset` and
  :class:`~braindecode.datasets.EEGWindowsDataset` with
  ``targets_from="channels"`` now raise a ``ValueError`` when the selected
  channels hold no ``misc`` channel, also when a saved dataset is loaded.
  Before, they returned an empty ``y`` (:gh:`1609` by
  `@ptlnextdoor <https://github.com/ptlnextdoor>`_).

- :func:`braindecode.functional.derivation_matrix` now normalizes explicitly
  supplied electrode names without regard to case, preventing duplicated columns and
  misplaced weights (:gh:`1597` by `lindicaphxag-tech`_).

- :meth:`braindecode.models.MetaNeuromotorHand.compute_output_lengths` returns
  zero valid CTC emissions for recordings shorter than the model's receptive
  field instead of one: rounding toward zero counted one emission for the 280
  input lengths just below the first emission of the default model (19,574 to
  19,853 samples), so CTC scored a frame computed only from padding
  (:gh:`1618` by `Bruno Aristimunha`_).
- :class:`braindecode.models.PBT` cuts each patch from one channel, as the
  authors' code does. When ``n_times`` was not a multiple of ``d_input``, it cut the
  patches from the flattened ``n_chans x n_times`` signal, so some patches held the
  end of one channel and the start of the next, and the model had more tokens than
  ``n_chans * (n_times // d_input)`` (343 instead of 330 for 22 channels, 1000
  samples and ``d_input=64``). Each channel now drops the samples after its last
  whole patch. The constructor requires at least one complete patch per channel.
  ``forward`` raises a ``ValueError`` when the input channel count is not
  ``n_chans``.
  The positional embedding keeps its size, so checkpoints saved before
  this change still load. Outputs of existing PBT models change when ``n_times`` is
  not a multiple of ``d_input`` and stay the same otherwise (:gh:`1612` by
  `@ptlnextdoor <https://github.com/ptlnextdoor>`_).

- :class:`braindecode.modules.ChannelLayer` computes every target that is a
  combination of the measured channels exactly, under every strategy including
  ``"exact"``: ``A-B`` from a measured ``B-A`` with weight -1 (copied before with
  +1 when both sat at the same midpoint, and rejected by ``"exact"`` without
  positions), ``F3-P3`` from ``F3-C3`` and ``C3-P3``, and BIOT's pairs from
  ``F3-REF``-style channels. A directly measured channel still takes precedence;
  no reference is guessed. The algebra is public as
  :func:`braindecode.functional.derivation_matrix` and
  :func:`~braindecode.functional.exact_derivation`
  (:gh:`1577` by `lindicaphxag-tech`_ and `Bruno Aristimunha`_).
- :class:`braindecode.modules.ChannelLayer` follows in-place changes of a reused
  input montage and ignores padded channels, even NaN ones; literal channel names
  follow :func:`braindecode.functional.derivation_matrix` (:gh:`1620` by `Bruno Aristimunha`_).

- Document the migration from the 1.4 ``compute_amplitude_gradients`` API to
  :func:`braindecode.visualization.amplitude_gradients_per_trial`, including
  the old seed and minibatch scaling, and the lifetime of each model yielded
  by :func:`~braindecode.visualization.cascading_layer_reset`
  (:gh:`1636` by `Bruno Aristimunha`_).

- :class:`braindecode.modules.EMACodebook` keeps training counts, sums and
  embeddings in at least float32. A float16 batch assigning 65,536 tokens to
  one code previously overflowed its count and corrupted subsequent lookups
  (:gh:`1658` by `Bruno Aristimunha`_).

- Lazy Zarr datasets now return the channels and samples selected by
  :func:`braindecode.preprocessing.preprocess`. Spawned data loaders preserve
  edits to the recording and can return channel positions before preprocessing.
  Raw-backed and Epochs-backed windows refresh their electrode positions after
  an in-place channel selection or reordering during preprocessing
  (:gh:`1643` by `Bruno Aristimunha`_).

- :class:`braindecode.models.BIOT` looks up all its channel tokens in one embedding call
  instead of one call per channel. Outputs and gradients are unchanged
  (:gh:`1585` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MAPA` attends with 4-D inputs on every device; on Intel
  Gaudi it used 5-D ones, which the fused attention kernel gets wrong (outputs 55% and
  gradients 60-70% off). :class:`braindecode.models.EMG2QwertyNet` takes offset 0 of
  its rotation-invariant MLP as the input itself instead of a roll by 0, which saves a
  copy; on Gaudi, the roll by 0 of a slice of the stacked gradient gave a wrong input
  gradient. Outputs and gradients are unchanged on CPU (:gh:`1595` by
  `Bruno Aristimunha`_).
- :class:`braindecode.training.DanceLoss` computes consistency probabilities in
  at least float32. Training :class:`braindecode.models.DANCE` in float16 now
  gives a finite loss when an event query leaves time bins uncovered, and
  its Hungarian matcher accepts bfloat16 predictions
  (:gh:`1647` by `Bruno Aristimunha`_).
- :class:`braindecode.models.AttnSleep` registers its adaptive feature recalibration
  layers once, so its safetensors checkpoints reload with ``strict=True``. Checkpoints
  and pickles saved by braindecode 2.0 still load (:gh:`1648` by `Bruno Aristimunha`_).
- :class:`braindecode.models.CBraMod` no longer applies ``proj_out``, the
  pretraining reconstruction layer, to its features and classification head. The
  original fine-tuning code replaces it by ``nn.Identity()``, so the head now reads
  the encoder output, as there. ``proj_out`` stays in the model so the released
  weights still load; the head input size is ``d_model`` instead of ``emb_dim``
  (the same with the defaults). Outputs of existing CBraMod classifiers change
  (:gh:`1541`).
- :class:`braindecode.modules.FilterBankLayer` keeps its float64 IIR design out of model
  casts and ``state_dict()`` (v2.0.0 checkpoints still load): no NaN in narrow-band
  :class:`braindecode.models.FBCNet` filters; IIR and causal FIR filters run on MPS (:gh:`1657`).
- :class:`braindecode.models.CSBrain` no longer applies ``proj_out``, the pretraining layer, to its
  features and head: outputs of existing classifiers change, and the head takes ``d_model`` inputs per
  token, not ``emb_dim`` (:gh:`1576` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.augmentation.FTSurrogate` with ``channel_indep=False``
  no longer raises ``repeat(): Not supported for complex yet!`` on Apple MPS:
  the shared phase perturbation is now broadcast across channels instead of
  tiled, which also avoids copying it for each channel on other devices
  (:gh:`1660` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.PatchTokenizer`,
  :func:`braindecode.functional.patch_count` and
  :func:`braindecode.functional.pad_or_crop_to_patches` now reject empty time
  axes, invalid patch sizes, negative patch steps (which used to mean the
  default step) and unknown boundary policies consistently. With
  ``on_non_divisible="pad"`` and a step larger than ``patch_size``, a final
  patch is added only when its start lies within the signal, so a window
  whose remaining samples all fall in the gap no longer gets an all-zero
  patch (:gh:`1638` by `Bruno Aristimunha`_).
- :func:`braindecode.visualization.layer_grad_cam` returns a map ``(batch, n_times)`` for a
  one-dimensional convolutional layer, which raised an error before. A two-dimensional layer
  that is not channels x time raises a ``ValueError`` (:gh:`1634` by `Bruno Aristimunha`_).
- :class:`braindecode.samplers.DistributedRelativePositioningSampler` divides
  the requested pair count evenly across ranks, including when the recording
  count requires padding or truncation. Uneven pair budgets round up by
  default and down with ``drop_last=True`` (:gh:`1633`).
- :class:`braindecode.models.SyncNet` sizes its linear head from the real pooled
  length, which counts the zero padding of both the input and the convolution
  output. The old size, ``ceil(n_times / pool_size) * num_filters``, is wrong for
  many settings with ``filter_width != pool_size``. The forward pass then raised a
  ``RuntimeError`` or returned a different number of rows than the batch held.
  A ``filter_width`` or ``pool_size`` below 1, or window settings that yield zero
  convolution or pooling samples, raise a ``ValueError`` at construction. Settings where the two sizes agree, such as the defaults,
  keep their parameter shapes and outputs (:gh:`1611` by
  `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.models.EEGTCNet` drops the ``activation`` after its temporal batch norm,
  as in the authors' code. Saved configurations keep it; with a bare state dict, pass
  ``act_after_temporal_bn=True`` (:gh:`1607` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.models.EEGPT` raises at construction when a learned ``chan_proj_type`` gets an
  ``n_chans_target`` other than 19: a width of 1 was broadcast over the 19 channel embeddings and
  other widths failed in forward (:gh:`1624` by `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA` checks its temporal encoder geometry at
  construction. Patch sizes must be positive multiples of 4 and embedding
  widths positive multiples of 16. Incompatible settings previously failed
  in a grouped normalization or when adding the time and frequency features
  (:gh:`1685` by `Bruno Aristimunha`_).
- Signal-only augmentations such as :class:`braindecode.augmentation.SignFlip`
  can follow :class:`braindecode.augmentation.Mixup` or
  :class:`braindecode.augmentation.CutMix` in a composed pipeline. They
  preserve both labels and the mixing weights for the training criterion
  (:gh:`1659` by `Bruno Aristimunha`_).
- :meth:`braindecode.datasets.BaseConcatDataset.get_metadata` keeps window values over
  same-named description columns, output inference reads the window targets, and
  ``set_target`` checks all recordings first (:gh:`1646` by `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA` raises when ``chs_info`` has positions for some channels
  but not all (MNE stores ``NaN`` for the others), instead of replacing every position by
  a default one. Without any position, the default positions are kept (:gh:`1569` by `Hamza Abdelhedi`_).
- :func:`braindecode.functional.hilbert_freq` and :func:`braindecode.functional.plv_time`
  take an optional ``n_times`` with a precomputed spectrum, for odd lengths and the
  Nyquist bin; :class:`braindecode.models.EEGMiner` keeps its v2.0.0 features (:gh:`1663` by `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA` gives the phase of the DC bin, and of the
  Nyquist bin of an even ``patch_size``, as ``0`` or ``pi`` on every device.
  CUDA and MPS FFTs leave rounding noise of either sign in the imaginary part of
  these real bins, so a negative bin got ``pi`` or ``-pi`` at random; on MPS
  this moved the outputs of the released weights on random-walk input by 7 %
  from the CPU ones. CPU outputs are unchanged (:gh:`1566` by `Hamza Abdelhedi`_).
- :class:`braindecode.models.LUNA` computes spectral phase on Apple MPS with
  PyTorch 2.6, including the input gradients of silent channels
  (:gh:`1679` by `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA`: when the last patch contains one measured
  sample followed by padding, all its Fourier coefficients are real. A negative
  sample now has phase ``pi`` at every frequency. Signed imaginary zeros
  previously made CPU and GPU FFT implementations select different phases for
  some frequencies (:gh:`1679` by `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA` reconstruction (``n_outputs=0``) adds each
  sample's own channel-name embedding to the decoder queries. The queries are
  ordered by sample, but the embedding was repeated in time-major order, so with a
  batch of more than one sample and different ``channel_names`` per sample, a
  sample got the embedding of another one and its output depended on the rest of
  the batch. One ``(n_chans,)`` id vector now also works with a batch of more
  than one sample. Classification, ``return_features`` and a batch of one are
  unchanged; no parameter changes, so released weights load as before
  (:gh:`1602` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.models.SignalJEPA` and
  :class:`braindecode.models.SignalJEPA_Contextual` no longer fail in ``backward()``
  when the window gives one token per channel (for example 152 samples at 128 Hz)
  and ``activation`` is ``nn.ReLU``, ``nn.Tanh`` or ``nn.Sigmoid``. ``forward``
  added the positional encoding in place to the activation output, which autograd
  keeps for the backward pass, and now adds it out of place. Outputs and
  parameters are unchanged (:gh:`1600` by
  `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- :class:`braindecode.models.MSVTNet` no longer fails in ``forward`` when
  ``n_filters_list`` has unequal widths, for example ``(8, 8, 12, 12)``. The
  constructor and the authors' code concatenate the branch outputs, but
  ``forward`` stacked them, which needs equal widths. ``forward`` now
  concatenates them. Outputs and parameters are unchanged for equal widths
  (:gh:`1604` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- ``from_pretrained`` takes a new ``n_times``, ``sfreq`` or ``input_window_seconds`` over the saved
  pair, and loads the local ``pytorch_model.bin`` that ``save_pretrained`` falls back to; without
  the Hub, ``get_config`` keeps the SignalJEPA arguments (:gh:`1637` by `Bruno Aristimunha`_).
- :class:`~braindecode.models.GCNsNet` estimates its electrode graph from the
  training partition of array and MNE Epochs inputs. Fresh estimator fits
  recompute the graph, and constant channels have no edges. A passed GCNsNet
  instance is trained in place, as every model: its graph comes from its first
  fit and persists with its weights (:gh:`1629` by `Bruno Aristimunha`_).
- :class:`braindecode.models.AttnSleep` attends with the raw query, as the authors' code does,
  which changes the outputs of new models and bare state dicts; ``attn_query_norm=True`` keeps
  the old ones, as saved configurations do (:gh:`1606` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- The Eldele et al. (2021) sleep staging tutorial (``plot_sleep_staging_eldele2021.py``) splits train and validation by subject, as its text says; ``split`` took the ids as recording indices, so it trained on subjects 0-1 and validated on subject 2 while subjects 3-5 were loaded and unused (:gh:`1559` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.ChannelMerger` keeps gradients finite when spatial
  dropout excludes every electrode of a recording during training in
  :class:`~braindecode.models.BrainModule` or :class:`~braindecode.models.DANCE`.
  Nonfinite values in excluded electrodes no longer leak into the merged signal
  (:gh:`1617` by `Bruno Aristimunha`_).
- :class:`braindecode.models.ZUNA` defaults to ``pos_bins=100``, the value ZUNA1.1 was trained with (paper Table II and Zyphra's configs); the old default ``50`` was ZUNA1's and gave the released encoder outputs up to 5.2 away from the original. The ``braindecode/ZUNA`` checkpoint now holds the ZUNA1.1 encoder in braindecode's parameter names (the earlier ZUNA1 file loaded no parameter into the class) and sets ``pos_bins`` in its config. A ZUNA built in 2.0 with the default ``pos_bins`` and reloaded from a bare state dict predicts differently: pass ``pos_bins=50`` to keep its outputs (configs saved with 2.0 already hold 50) (:gh:`1557` by `Bruno Aristimunha`_).
- Model configs keep each channel's MNE ``coord_frame``. A
  :class:`~braindecode.models.STEEGFormer` built on channels outside the head frame
  reloads with the slots it was built with (:gh:`1631` by `Bruno Aristimunha`_).
- ``from_pretrained`` of :class:`braindecode.models.Brant` loads a checkpoint at
  a shorter ``n_times``: the learned temporal positions keep the checkpoint's
  leading ones instead of raising a size mismatch
  (:gh:`1537` by `Julien Gadonneix`_).
- :class:`~braindecode.EEGClassifier` keeps the class probabilities of
  :class:`~braindecode.augmentation.LabelSmoothing`, also before Mixup, and
  ``mixup_criterion`` weights each trial's mean dense loss (:gh:`1630` by `Bruno Aristimunha`_).
- :class:`braindecode.EEGClassifier` and :class:`braindecode.EEGRegressor`
  route the batches of :func:`braindecode.datasets.pad_channels_collate` and
  ``set_return_ch_pos`` by the model's ``forward`` signature: the signal goes to
  its first argument (``eeg`` of :class:`braindecode.models.REVE`, ``X`` of
  :class:`~braindecode.models.LUNA`), and ``pos`` and ``ch_mask`` only to a
  ``forward`` that takes them. A model without them now raises a clear
  ``ValueError`` instead of a ``TypeError`` deep in skorch
  (:gh:`1545` by `Bruno Aristimunha`_).
- :func:`braindecode.visualization.compute_metrics` and
  :func:`~braindecode.visualization.compute_ssim_metrics` score nonconstant
  signed references when positive and negative values sum to zero, and
  signed references with no positive value; only constant explanations or
  references are skipped now (:gh:`1635` by `Bruno Aristimunha`_).
- Pydantic model configs accept ``info["chs"]`` as MNE gives it (integer
  ``kind``, NaN ``loc``) and ``ch_type`` keys, and keep ``loc`` through JSON
  with or without ``numpydantic`` (:gh:`1632` by `Bruno Aristimunha`_).
- :meth:`braindecode.EEGClassifier.predict_proba` normalizes ``CrossEntropyLoss``
  outputs over the classes (axis 1), not the last axis, which gave wrong ``predict``
  labels for sequence outputs such as USleep's (:gh:`1669` by `Bruno Aristimunha`_).
- Fix the PyTorch forum and TensorFlow references of
  :class:`braindecode.modules.MaxNormLinear`: each URL was split across two
  docstring lines, so the rendered links pointed to a truncated forum URL (404)
  and to the Keras constraints index instead of ``MaxNorm``. The SAE examples
  link the SAELens docs at their new home (:gh:`1560` by `Mark Santos`_).
- The citation pages, the README, ``CITATION.cff`` and the model card printed by a
  pretrained model cite Braindecode with its Zenodo concept DOI,
  ``10.5281/zenodo.8214376``, which resolves to the latest release; the DOI they
  gave, ``10.5281/zenodo.17699192``, is the 1.2.0 archive. The author list adds
  the contributors of 2.0.0 (:gh:`1571` by `Bruno Aristimunha`_).
- :class:`braindecode.datasets.TUH` and :class:`braindecode.datasets.TUHAbnormal` with
  ``add_physician_reports=True`` read the ``<subject>_<session>.txt`` report of the recording's
  session, not the ``_date.txt`` file beside each EDF (:gh:`1655` by `Axel Coiffard-Donaty`_).
- :class:`braindecode.datasets.TUHEvents` keeps the channel of each ``.rec`` row with its times
  when sorting, merges overlapping events of one type over their full span, ignores the channel
  index of global events and reads an empty ``.rec`` file (:gh:`1704` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.FilterBankLayer` with ``method="fir"`` and
  ``phase="minimum"`` or ``"minimum-half"`` applied the minimum-phase filter with
  the delay compensation of a zero-phase filter, which made it anti-causal: the
  output was advanced by ``(filter_length - 1) // 2`` samples (0.82 s for the
  8-13 Hz band at 250 Hz) and depended on future samples only. These phases are
  now applied causally, as in :func:`mne.filter.filter_data`; the other phases
  are unchanged (:gh:`1686` by `Axel Coiffard-Donaty`_).
- :meth:`braindecode.datasets.BaseConcatDataset.split` raises a ``ValueError`` when the
  description column given as ``by`` has missing values, instead of silently leaving these
  recordings out of every split (:gh:`1762` by `Axel Coiffard-Donaty`_).
- :func:`braindecode.preprocessing.create_fixed_length_windows` raises a ``ValueError`` when
  the window does not fit between ``start_offset_samples`` and ``stop_offset_samples``,
  instead of an ``IndexError`` or an empty dataset (:gh:`1763` by `Axel Coiffard-Donaty`_).
- ``torch.jit.trace`` works on models built without ``chs_info`` or ``n_times``: it failed with
  "chs_info not specified" while probing the model's attributes (:gh:`1805` by `Bruno Aristimunha`_).

Code health
============

- Replace ``mypy`` and ``isort`` with Astral ``ty`` and consolidated ``ruff`` hooks,
  enable ``sys.monitoring`` coverage, drop dead ``setup.cfg`` sections, and preserve
  class types through ``@register_dataset`` and :class:`~braindecode.models.EEGModuleMixin` (:gh:`1751` by `Bruno Aristimunha`_).
- The test suite peaks lower: smaller inputs where no assertion depends on size,
  shared read-only data, freed TorchScript, compile and reference-cycle memory
  (:gh:`1713` by `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA` is freed as soon as it is deleted: its state-dict
  hook no longer holds a reference to the model (:gh:`1713` by `Bruno Aristimunha`_).
- Printing a model no longer keeps it alive: torchinfo's module-level summary
  cache held the last printed instance of each class (:gh:`1713` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGMiner` takes the upper triangle of its connectivity
  matrices in one place again and drops an unused flatten layer (:gh:`1737` by `Bruno Aristimunha`_).
- Tests that spawned processes, built the 157M-parameter :class:`~braindecode.models.BENDR`
  14 times, spied on SDPA calls or re-implemented the code they check are now in-process,
  small or gone (:gh:`1701` by `Bruno Aristimunha`_).
- The relative-positioning tutorial's sleep-stage colors are tested on its rendered
  PCA figure instead of on a standalone colormap sample (:gh:`1675` by `Bruno Aristimunha`_).
- :class:`~braindecode.models.AttnSleep` computes its MRCNN feature length by
  arithmetic instead of a dummy forward, raising ``ValueError`` for too-short windows
  (:gh:`1707` by `Bruno Aristimunha`_).
- :class:`braindecode.models.Deep4Net`, :class:`~braindecode.models.ShallowFBCSPNet`,
  :class:`~braindecode.models.EEGNet`, :class:`~braindecode.models.EEGITNet` and the CTC models size
  their heads by arithmetic, not by a forward pass at construction (:gh:`1694` by `Bruno Aristimunha`_).
- :class:`~braindecode.models.GCNsNet` fits its graph with the public ``fit_graph``,
  called once per fit by the estimators; it and :class:`~braindecode.models.DGCNN`
  share :class:`~braindecode.modules.ChebyshevGraphConv` (:gh:`1700` by `Bruno Aristimunha`_).
- :class:`~braindecode.models.SignalJEPA`, :class:`~braindecode.models.LUNA`, the NeuroRVQ
  models and :class:`~braindecode.models.TFMTokenizer` use :class:`torch.nn.GroupNorm`
  instead of two private copies (:gh:`1642` by `Bruno Aristimunha`_).
- The :class:`braindecode.datasets.TUHEvents` test builds its corpus under ``tmp_path`` and
  reads it with the public class; the private ``_TUHEventsMock`` and its table of synthetic
  paths leave the package (:gh:`1704` by `Bruno Aristimunha`_).
- Put the default three-channel test montage with the model fixtures, and
  share canonical channel conversion between the LaBraM and BENDR entries in
  ``models_mandatory_parameters`` (:gh:`1665` by `Bruno Aristimunha`_).
- The test job logs memory every minute and, when it finishes, the kernel's and
  systemd-oomd's kills, so a runner lost mid-suite ("lost communication",
  "shutdown signal") leaves its last memory state in the log
  (:gh:`1678` by `Bruno Aristimunha`_).
- Every model is compiled on master: ``test_model_compiled`` no longer skips
  :class:`braindecode.models.MetaNeuromotorHand`, whose MPF featurizer torch
  2.15 compiles in about 90 s. ``test_model_exported`` exports
  :class:`braindecode.models.EEGMiner`, :class:`braindecode.models.SSTDPN`,
  :class:`braindecode.models.Labram` and :class:`braindecode.models.CodeBrain`,
  which it skipped; it still skips SyncNet and NeuroRVQTokenizer
  (:gh:`1598` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.Perceiver` builds the Fourier features for
  :class:`braindecode.models.DANCE` directly along the time axis. A training
  test checks its per-token logits and the gradients of all three event heads
  (:gh:`1677` by `Bruno Aristimunha`_).
- The accelerator contract checks weight-normalized layers through backward
  for BBL, BDTCN, BENDR and TIDNet on PyTorch versions that lack the corresponding
  Meta kernel (:gh:`1682` by `Bruno Aristimunha`_).
- Codacy runs Bandit from a root ``bandit.yml`` that skips B105, which flagged every ``"cls_token"`` key of the foundation-model feature dicts as a hardcoded password, and B101, the test ``assert`` statements (:gh:`1546` by `Bruno Aristimunha`_).
- Every registered model whose ``forward`` takes ``ch_mask`` is checked with no
  per-model test case, like the other cross-model contracts: each recording of a
  NaN-padded batch keeps the output and gradients it gets alone, padded inputs
  get no gradient and padded ``tokens`` are zero, also when the model is fit
  through :class:`braindecode.EEGClassifier` with
  :func:`braindecode.datasets.pad_channels_collate`; a model may instead refuse
  ``ch_mask`` with a ``ValueError`` that names it
  (:gh:`1545`, :gh:`1548` by `Bruno Aristimunha`_).
- The ``ch_mask`` training test enforces :class:`~braindecode.models.PopulationTransformer`,
  :class:`~braindecode.models.Labram` and :class:`~braindecode.models.MAPA`, which it expected to fail:
  each is fit with its channel metadata and raises without it (:gh:`1662` by `Bruno Aristimunha`_).
- The Hugging Face config and round-trip tests also run on
  :class:`braindecode.models.AttnSleep`, which they skipped
  (:gh:`1614` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).

- BENDR and MSCFormer regression tests now live with their respective
  model suites. Frequency-shift device and gradient cases run alongside
  the transform's numerical tests (:gh:`1656` by `Bruno Aristimunha`_).

- The monthly release updates the documentation version switcher: the stable
  and development entries take the released and next series, and the previous
  stable series stays linked (:gh:`1666` by `Bruno Aristimunha`_).
- ``test/unit_tests/test_version.py`` accepts release versions, so the tests
  shipped in a release sdist pass (:gh:`1534` by `Bruno Aristimunha`_).
- Development builds reach PyPI only after the ``tests`` run of their master
  commit succeeds, and follow commit order, so ``pip install --pre`` finds the
  newest one (:gh:`1661` by `Bruno Aristimunha`_).
- Trial-prediction tests import their shared synthetic windows and historical
  reconstruction reference from a helper module instead of from other collected
  test modules (:gh:`1672` by `Bruno Aristimunha`_).
- The :ref:`channel-strategies` guide shows how to exclude and reconstruct a
  bad EEG channel. The API reference lists
  :func:`~braindecode.datasets.pad_channels_collate` and gives the correct
  installation extra for Hub models (:gh:`1628` by `Bruno Aristimunha`_).
- Documentation built from a release tag uses https://braindecode.org/stable/
  for the canonical, Open Graph and JSON-LD URLs and in ``llms.txt``, which
  only calls ``/dev/`` builds a moving development snapshot
  (:gh:`1534` by `Bruno Aristimunha`_).
- The Colab launcher opens the same notebook as the gallery download.
  Published development notebooks install the build's commit, and the
  Exca tutorial installs the optional packages it imports (:gh:`1640` by
  `Bruno Aristimunha`_).
- The numpydoc header test now covers every registered model, not nine. The
  parameter headers of 13 models read ``name: type`` and are now ``name : type``,
  so numpydoc parses the name (:gh:`1728` by `@ptlnextdoor <https://github.com/ptlnextdoor>`_).
- Every documentation build emits ``https://braindecode.org/stable/`` canonical and
  sitemap URLs (with ``noindex, follow`` on non-stable builds), raster PNG OpenGraph
  cards, and ``model_seo`` descriptions, ``.md`` alternate links, and ``BreadcrumbList``,
  ``SoftwareSourceCode``, and ``TechArticle`` JSON-LD; ``v*`` tag builds deploy
  ``/stable/``, ``/X.Y/``, and origin-root ``robots.txt``, ``sitemap.xml``, ``index.html``,
  and ``llms.txt`` to ``braindecode.github.io`` and submit changed URLs to IndexNow
  (:gh:`1747` by `Bruno Aristimunha`_).
- The cropped inference page is now the :ref:`cropped-inference` section of the cropped
  decoding tutorial and the docstrings of its functions; :ref:`channel-strategies` moves
  to the Models section, with tables (:gh:`1745` by `Bruno Aristimunha`_).

Bugs
====

- Comparing two :class:`braindecode.preprocessing.Preprocessor` objects with ``==`` works when their arguments contain
  arrays, instead of raising a ``ValueError`` (by `Ranjan Sharma`_).

- :func:`braindecode.visualization.plot_confusion_matrix` with ``with_f1_score=True`` shows an F1 score of 0 for a class
  without correct predictions, for example one that is never predicted, instead of ``nan`` (by `Ranjan Sharma`_).

- :func:`braindecode.visualization.plot_confusion_matrix` accepts every matplotlib colormap. ``viridis``, ``jet`` and about
  half of the others raised an error (by `Ranjan Sharma`_).

- Skip ``torch.jit.script`` and ``torch.jit.trace`` test checks on PyTorch 2.16+ where those TorchScript entrypoints were removed (by `Bruno Aristimunha`_).

- :class:`~braindecode.models.BrainModule` raises a ``ValueError`` for ``channel_dropout_prob=1.0`` when it is built,
  not a ``ZeroDivisionError`` on the first training forward (:gh:`1856` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).

- :meth:`~braindecode.models.EEGModuleMixin.from_pretrained` downloads the model card (``README.md``) before the weights,
  so ``model.card_data`` is set for Hub checkpoints again; with ``local_files_only`` or ``HF_HUB_OFFLINE`` it reads only
  the cache, with no network request (:gh:`1804`, :gh:`1807` by `Bruno Aristimunha`_).

- :meth:`braindecode.models.SignalJEPA_Contextual.from_pretrained`, :class:`~braindecode.models.SignalJEPA_PostLocal` and
  :class:`~braindecode.models.SignalJEPA_PreLocal` take ``n_chans`` from ``chs_info``, so a transfer to fewer channels runs.
  A ``'scratch'`` channel embedding raises a ``ValueError`` for a different count (:gh:`1830` by `Aayushya Patel <https://github.com/ptlnextdoor>`_).


Current 2.0.0 (2026-11-02)
===============================

Breaking changes in 2.0
=======================

Changes that alter results without an error:

- :class:`braindecode.models.ATCNet` and :class:`braindecode.models.EEGTCNet`
  checkpoints load but predict differently: :class:`braindecode.modules.MaxNormLinear`
  now bounds the weights of each output unit (:gh:`1476`).
- :class:`braindecode.models.BENDR` checkpoints load but predict differently: the
  contextualizer no longer applies a final LayerNorm (:gh:`1498`).
- :class:`braindecode.models.Labram` defaults to ``use_mean_pooling=True``, so the
  readout of a 1.x model changes and a checkpoint fine-tuned with the [CLS]
  readout no longer loads into the default model. Pass ``use_mean_pooling=False``
  to restore the 1.x readout (:gh:`1155`).
- :class:`braindecode.models.STEEGFormer` zero-pads a window its patches do not
  tile instead of cropping it (``on_non_divisible="pad"``). Built by its
  constructor, it loads 1.x weights strictly but its outputs change. Pass
  ``on_non_divisible="crop"`` to reproduce 1.x; configs saved by 1.x keep
  cropping when loaded with ``from_config`` or ``from_pretrained``
  (:gh:`1399`). :class:`braindecode.models.REVE` still crops by default
  (:gh:`1517`).
- ``recording_ids`` of :class:`braindecode.datasets.TUH` selects recordings by
  chronological position, so the same ids can load other recordings than in
  1.x (:gh:`1412`).
- :func:`braindecode.datautil.load_concat_dataset` keeps description values such
  as ``"01"`` as strings (1.x cast them to integers), so a filter such as
  ``description["subject"] == 1`` no longer matches (:gh:`1480`).
- With the same seed, initial weights differ from 1.x for EEGNet, EEGITNet and
  EEGConformer (:gh:`1420`), IFNet (:gh:`1453`), ATCNet and EEGTCNet
  (:gh:`1476`).

Changes that raise an error:

- PyTorch and TorchAudio >= 2.6 are required (:gh:`1174`, :gh:`1504`).
- ``InterpolatedBENDR``, ``InterpolatedBIOT``, ``InterpolatedEEGPT``,
  ``InterpolatedLaBraM``, ``InterpolatedSignalJEPA``, ``InterpolatedModel``,
  ``ChannelInterpolationLayer`` and ``interpolated_models_dict`` are removed; use
  ``channel_strategy``, e.g. ``BENDR(chs_info=..., channel_strategy="spline")``
  (:gh:`1241`).
- The test helpers ``default_signal_params``, ``non_classification_models``,
  ``_get_signal_params`` and ``_get_possible_signal_params`` are removed from
  ``braindecode.models.util``; they moved to the test suite, which is not
  shipped (:gh:`1445`).
- Whole-model pickles saved with 1.8.1 (``torch.save(model)``, a pickled
  :class:`braindecode.EEGClassifier`) do not load for 13 models: BIOT,
  BrainModule, CTNet, EEGConformer, EEGDINO, EEGInceptionMI, LUNA, MEDFormer,
  MetaNeuromotorHand, MVPFormer, REVE, STEEGFormer and ZUNA. Save and load the
  weights with ``state_dict``, ``save_params``/``load_params`` or
  ``save_pretrained``/``from_pretrained``; files saved this way by 1.8.1 load in
  2.0.

Enhancements
============

- The MOABB benchmark example no longer advises ``n_jobs=1`` on a GPU: with NVIDIA's Multi-Process Service running, ``n_jobs=18`` trained BNCI2014_001's 18 cross-session folds 2x faster than ``n_jobs=1`` for EEGNet, ShallowFBCSPNet and ATCNet, with the same score on every fold, and it notes that ``setup_seed`` does not reach the worker processes (:gh:`1500` by `Bhargav Kowshik`_).
- Add a CPU/Gloo distributed-window evaluation recipe,
  ``benchmarks/bench_distributed_windows.py``, with identity checks, chronological trial
  reconstruction and global metrics; it is a recipe, not an estimator backend
  (:gh:`1769` by `Bruno Aristimunha`_).
- :class:`braindecode.datasets.BaseConcatDataset` takes the opt-in,
  keyword-only ``coalesce_reads=False``: a DataLoader batch of consecutive,
  heavily overlapping windows of one lazy FIF recording is read as one union
  of samples instead of one read per window. Samples, targets, crop indices,
  order and random number use equal the default's; with the default ``False``
  outputs are unchanged. Other batches
  (shuffled, adjacent, sparse, several recordings, preloaded, Zarr,
  :class:`~braindecode.datasets.WindowsDataset`) take the default path. On a
  synthetic 22-channel 250 Hz FIF with 4-s windows every 1 s (512 windows,
  batches of 32, 4 CPUs, Intel Xeon Gold 6230R, five paired fresh processes),
  the median epoch took 27.8 ms instead of 133.6 ms with ``num_workers=0`` and
  66.7 ms instead of 132.2 ms with 2 workers; with 4 workers 63.2 ms instead
  of 80.6 ms, where one of five pairs did not improve beyond its
  epoch-to-epoch spread. Two cases were slower with 2 workers: adjacent
  windows (median paired ratio 1.050) and batches spanning two recordings
  (1.042), both above their measured baseline-versus-baseline variation.
  These three cases failed the pre-registered acceleration gate, so the option
  stays off by default; enable it only for overlapping-window datasets
  (:gh:`1769` by `Bruno Aristimunha`_).
- ``import braindecode`` and ``import braindecode.models`` no longer import
  every model, the estimators, scikit-learn and pandas up front: the model
  classes, :class:`braindecode.EEGClassifier`, :class:`~braindecode.EEGRegressor`,
  the subpackages and ``models_dict`` load on first access (PEP 562 module
  ``__getattr__``), with the same names, ``__all__`` and model registry. On
  CPU with torch 2.14.1, ``import braindecode`` took 5 ms instead of 3.1 s and
  ``from braindecode.models import EEGNet`` 1.6 s instead of 3.1 s. A new model
  needs one import line, in the ``if TYPE_CHECKING:`` block of
  ``braindecode/models/__init__.py``, as the new-model checklist says (by
  `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA` reuses differentiable rotary tables within
  each attention forward (no persistent cache); :class:`braindecode.models.Labram`
  splits its fused qkv projection with ``unbind`` instead of three selects.
  Parameters, checkpoint keys and numerical computations are preserved; LUNA
  trainable-frequency gradients can differ by floating-point accumulation
  rounding, and rotary-module hooks run once rather than twice per forward
  (:gh:`1769` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGConformer` takes the opt-in, keyword-only
  ``activation_checkpointing=False``: non-reentrant activation checkpointing
  recomputes pure transformer blocks during backward with RNG preservation.
  Outputs, gradients and an optimizer step were bit-identical to checkpointing
  off in eager tests on PyTorch 2.14.1 CPU; models pickled after :gh:`1466`
  still load, 1.8.1 pickles do not (see Breaking changes in 2.0).
  Checkpointing requires eager execution; unsupported configurations are
  explicitly rejected (see the parameter documentation). On an Intel Xeon
  Gold 6230R CPU with four PyTorch/BLAS threads,
  FP32, embedding dimension 64, eight heads, six layers and dropout, five paired
  fresh processes at input shape ``[8, 22, 8192]`` measured 55.39% lower peak
  process RSS (median paired ratio 0.446142) and 73.14% extra train-step time
  (median paired ratio 1.731425) at equal batch. The largest passing integer
  batch under a 4 GiB peak process RSS budget increased from 17 to 68 in a
  fresh-process capacity search; this machine/runtime-qualified, one-run
  boundary is a memory-capacity result, not an equal-batch speed improvement
  (:gh:`1769` by `Bruno Aristimunha`_).
- Add :func:`braindecode.training.iter_trial_predictions`,
  :func:`~braindecode.training.iter_trial_prediction_chunks` and
  :class:`~braindecode.training.TrialPredictionChunk` to stream cropped
  predictions one trial, or one chunk of at most ``windows_per_chunk`` windows,
  at a time. See :ref:`cropped-inference` (:gh:`1769` by `Bruno Aristimunha`_).
- :func:`braindecode.training.predict_trials` now reconstructs through the
  same streaming code and takes ``loader_kwargs``; its outputs are unchanged.
  The single-window warning is now raised after inference, not before it
  (:gh:`1769` by `Bruno Aristimunha`_).
- CI: tests marked ``slow`` run only with ``--run-slow`` or ``-m slow``; the
  coverage job runs them in their own step, reusing its TorchInductor cache.
  The ``acceleration_caller_state`` test fixture restores the RNG, thread and
  grad-mode state a test changes (:gh:`1503` by `Bruno Aristimunha`_).
- :class:`braindecode.models.BrainBERT`, :class:`~braindecode.models.EpiNT`, :class:`~braindecode.models.Brant`, :class:`~braindecode.models.PopulationTransformer`, :class:`~braindecode.models.BaRISTA`, :class:`~braindecode.models.DIVER1` and :class:`~braindecode.models.MVPFormer` accept a ``ch_mask`` of real channels, as returned by :func:`braindecode.datasets.pad_channels_collate`, so one batch can mix recordings with different channel counts; PopT's ``ch_mask`` replaces ``key_padding_mask``. Add the shared helpers :func:`braindecode.functional.check_ch_mask`, :func:`~braindecode.functional.pack_channels`, :func:`~braindecode.functional.unpack_channels`, :func:`~braindecode.functional.masked_mean` and :func:`~braindecode.functional.masked_group_norm` (:gh:`1487` by `Julien Gadonneix`_).
- :meth:`~braindecode.models.EEGModuleMixin.from_pretrained` reads the checkpoint's Hugging Face model card and exposes it as ``model.card_data``, so ``model.card_data.datasets`` tells you which data a given set of weights was trained on; :meth:`~braindecode.models.EEGModuleMixin.push_to_hub` and :meth:`~braindecode.models.EEGModuleMixin.save_pretrained` write ``datasets`` and ``base_model`` from ``model_card_kwargs`` to the card's YAML header. The tutorial :ref:`pretraining-overlap` shows how to record and check pretraining data this way (:gh:`1492`, :gh:`1493` by `Yiheng Li`_ and `Bruno Aristimunha`_).
- CI: ``test_forward_in_dtype`` no longer runs the models in float16 on the CPU; torch's CPU float16 kernels killed the test worker without a traceback in about one run in seven (the hangs of the last days), and bfloat16 covers the same dtype checks (:gh:`1474` by `Bruno Aristimunha`_).
- CI: a test that stops answering fails after 10 minutes with a traceback (``pytest-timeout``), instead of the job waiting until its own timeout; twice an xdist worker went silent during ``test_forward_in_dtype`` and the run idled for 40 minutes to 5 hours (:gh:`1473` by `Bruno Aristimunha`_).
- CI: the shared model tests build a 2-layer ZUNA and a narrow BENDR instead of the released 172M- and 157M-parameter configurations, which took 5.6 GB per test worker to script and serialize and killed CI runners; the registry entry of a model may now carry architecture arguments next to its signal parameters. The released configurations stay covered by ``test_pretrained_compat`` (:gh:`1472` by `Bruno Aristimunha`_).
- CI: ``test_core_dependencies_are_imported`` parsed the whole package once per installed distribution (215 s, the last test to finish); it parses once. The test job stops after 60 minutes instead of 6 hours when a worker hangs (:gh:`1471` by `Bruno Aristimunha`_).
- :func:`braindecode.functional.sinusoidal_positional_encoding` takes a ``base`` (longest wavelength); PopulationTransformer and SignalJEPA build their tables with it, unchanged (:gh:`1458` by `Bruno Aristimunha`_).
- Remove 59 model tests (950 lines) that only asserted output shapes or that a forward ran, every line of which the shared model suites already cover; coverage of ``braindecode`` is unchanged (:gh:`1467` by `Bruno Aristimunha`_).
- Add :class:`braindecode.modules.PreNormTransformerBlock` (EEGConformer, MIRepNet) and :class:`~braindecode.modules.PostNormTransformerBlock` (CTNet, MSCFormer), replacing four pairs of private encoder classes; parameters and outputs unchanged (:gh:`1466` by `Bruno Aristimunha`_).
- Add :class:`braindecode.modules.LearnedPositionalEncoding` (CTNet, MSCFormer) and :class:`~braindecode.modules.SinusoidalPositionalEncoding` (BIOT, MEDFormer); the four models' parameters, buffers and outputs are unchanged (:gh:`1463` by `Bruno Aristimunha`_).
- Add :class:`braindecode.modules.PreNormBlock`, the pre-norm transformer block with timm's parameter names (``norm1``/``attn``/``norm2``/``mlp``, optional ``gamma_1``/``gamma_2`` layer scale); EEGPT, EEGDINO, LUNA, NeuroRVQ and NeuroRVQTokenizer build their encoders with it, parameters and outputs unchanged (:gh:`1462` by `Bruno Aristimunha`_).
- Add :class:`braindecode.modules.TimmAttention`, multi-head self-attention with timm's parameter names (``qkv``/``proj``, BEiT's ``q_bias``/``v_bias``); EEGPT and EEGDINO use it with parameters and outputs unchanged (:gh:`1460` by `Bruno Aristimunha`_).
- Add :func:`braindecode.functional.scaled_dot_product_attention` (the shared SDPA helper, now public, with ``scale`` and an ``exact`` op-order mode); ATCNet, AttnSleep, EEGDINO, TCFormer and TMSA-Net compute their attention through it with outputs, losses and gradients unchanged bit for bit (:gh:`1457` by `Bruno Aristimunha`_).
- Add :func:`braindecode.functional.rotary_frequencies`, :func:`~braindecode.functional.rotary_angles`, :func:`~braindecode.functional.apply_rotary` and :func:`~braindecode.functional.rotate_half`; BaRISTA, BrainOmni, DIVER-1, EpiNT, LUNA and TCFormer build and apply their rotary embeddings with them (parameters and outputs unchanged), and EEGPT loses a rotary code path it never used (:gh:`1456` by `Bruno Aristimunha`_).
- Add a test that lists every private copy of a standard block (attention, transformer block, MLP, positional encoding, norm, patch embedding, residual) in :mod:`braindecode.models`, so a new copy fails CI unless it is listed with a reason; the new-model checklist asks for the shared blocks (:gh:`1455` by `Bruno Aristimunha`_).
- Add :func:`braindecode.functional.patch_count` and :func:`~braindecode.functional.pad_or_crop_to_patches` (the patch-tiling helpers nine models and :class:`~braindecode.modules.PatchTokenizer` already used privately), now public in ``braindecode.functional.patches`` (:gh:`1459` by `Bruno Aristimunha`_).
- :class:`braindecode.models.ZUNA` takes ``registers`` (default ``True``, the published encoder, unchanged). ``registers=False`` drops the learned register before each patch, so the encoder runs on the patch tokens alone (half the tokens), each patch keeps its rotary position, and the head reads the patch outputs. Pretrained weights load unchanged; the register parameter is then unused and frozen (:gh:`1468` by `Bruno Aristimunha`_).
- :class:`braindecode.models.ZUNA` runs its rotary embedding in HPU eager mode and inside compiled regions through the Gaudi bridge's fused pairwise RoPE kernel (lazy mode keeps the formula, which its graph compiler fuses), as a custom op whose backward is the kernel at the opposite angle: identical outputs, gradients rounded to bfloat16 once instead of once per term (within one bfloat16 ulp), and one node inside ``torch.compile``. Gaudi2 train step at 21 channels x 1280 samples, batch 64: 2.61 -> 1.96 s eager, 1.78 -> 1.25-1.42 s with the transformer block compiled; CPU and other devices unchanged (:gh:`1461` by `Bruno Aristimunha`_).
- Add :class:`braindecode.modules.TimmMlp`, the timm-style MLP (``fc1``/``fc2`` parameter names) that EEGPT and LUNA each defined privately; their parameters and outputs are unchanged (:gh:`1454` by `Bruno Aristimunha`_).
- Every model has :meth:`~braindecode.models.base.EEGModuleMixin.reset_parameters`, which draws new initial weights with the model's own scheme: the layers' PyTorch defaults, then the model's initialization (``_init_parameters``), which the constructor also runs. Initial weights at construction are unchanged for every model. A new test checks, for all registered models, that seeded construction is reproducible and finite, that ``reset_parameters`` matches the constructor's initialization, and that a model's own initialization is not a no-op (:gh:`1452` by `Bruno Aristimunha`_).
- Add :class:`braindecode.modules.Residual` and :class:`braindecode.modules.PostNormResidual`, the residual connections that EEGConformer, MIRepNet, STEEGFormer, CTNet and MSCFormer each defined privately; their parameter names and outputs are unchanged (:gh:`1449` by `Bruno Aristimunha`_).
- Add :func:`braindecode.functional.init_weights_`, a per-layer-type weight initialization applied with ``model.apply``. The 24 models that each wrote their own initialization loop (BaRISTA, BENDR, BrainOmni, CBraMod, CSBrain, DANCE, DuIN, EEGPT, LaBraM, LUNA, MAPA, MEDFormer, MVPFormer, NeuroPose, NeuroRVQ, PBT, SensingDynamics, SPARCNet, STEEGFormer, TCFormer, VEMG2Pose, …) now declare their rule with it; the initial weights of every model are unchanged (:gh:`1448` by `Bruno Aristimunha`_).
- :class:`braindecode.models.ZUNA`: a channel without a location takes the standard 10-05 position of its name (with a warning) instead of raising, and ZUNA warns when ``sfreq`` is not its pretraining 256 Hz or when the coordinates are not in metres (they were silently clipped); channels with locations give the same model and output (:gh:`1437` by `Bruno Aristimunha`_).
- :class:`braindecode.models.BrainBERT` takes ``on_non_divisible`` (default ``"pad"``): a window too short for the centre-frame pooling (``n_times < 1401`` with the defaults) gets the missing STFT frames as zeros, half before and half after the window, with a warning, instead of raising (``"crop"``/``"error"`` keep raising). :class:`braindecode.models.MAPA` takes an input at another integer sampling rate and resamples it to 2048 Hz inside the model with :class:`torchaudio.transforms.Resample`, with a warning (``normalization="session"`` still needs its 32 Hz spectrogram). Long enough BrainBERT windows and 2048 Hz MAPA inputs give the same model and output as before (:gh:`1434` by `Bruno Aristimunha`_).
- :class:`braindecode.models.ZUNA` accepts windows longer than ``max_seqlen`` patches (the release's 8192 samples): the rotary table is extended to the window instead of raising; shorter windows are unchanged (:gh:`1433` by `Bruno Aristimunha`_).
- The DANCE event-detection tutorial evaluates the published checkpoint and explains that its reported subject-3 score was used for epoch selection, not independent testing (:gh:`1406` by `Bruno Aristimunha`_).

- :class:`braindecode.models.NeuroRVQ` takes an input at another integer sampling rate and resamples it to the modality's rate (EEG 200 Hz) inside the model with :class:`torchaudio.transforms.Resample`, with a warning, instead of raising; and ``on_missing="drop"`` leaves out input channels with no pretrained slot (default ``"error"``). At 200 Hz with known channels the model and its output are unchanged. :class:`braindecode.models.EEGCLIP` keeps its BatchNorm layers on running statistics for a single-example batch in train mode, as the other BatchNorm models do (:gh:`1402` by `Bruno Aristimunha`_).
- :class:`braindecode.models.NeuroRVQTokenizer` takes ``on_missing`` as :class:`braindecode.models.NeuroRVQ` does: ``"drop"`` leaves out input channels with no pretrained slot, and the target, reconstruction and codes cover the kept channels; the default ``"error"`` keeps the previous behaviour (:gh:`1435` by `Bruno Aristimunha`_).
- Add :func:`braindecode.modules.resolve_channel_positions`: places channels in a name -> position bank by name (case, ``EEG``/``-REF``, ``T3``-``T6`` aliases, montage-qualified names such as ``biosemi128_A1``) or as the midpoint of a bipolar ``A-B``; ``on_missing`` raises, drops, or takes the bank entry nearest the channel's ``loc``. :class:`braindecode.models.REVE` uses it (``montage``, ``on_missing``); exact bank names give the same positions as before (:gh:`1400` by `Bruno Aristimunha`_).
- Add :class:`braindecode.augmentation.LabelSmoothing` and
  :func:`braindecode.augmentation.functional.label_smoothing`, which replace
  class-index
  targets, or existing target distributions, with their convex combination
  with the uniform distribution over the classes; the signals are unchanged
  and the smoothed targets train with any distribution-accepting loss
  (:gh:`1401` by `Li Qing`_).
- :class:`braindecode.augmentation.CutMix` pastes a random time region of a shuffled example into each example of the batch (Yun et al., 2019) and, like :class:`braindecode.augmentation.Mixup`, returns targets for :func:`braindecode.training.mixup_criterion` (:gh:`1372` by `Li Qing`_).
- :meth:`braindecode.models.EEGCLIP.contrastive_loss` takes ``distributed=True`` to use every DDP rank's pairs as negatives, with the gradient of the loss on the concatenated batch even for uneven per-rank batches; the default local-batch loss is unchanged (:gh:`1320` by `lindicaphxag-tech`_).
- :func:`braindecode.functional.fft_conv1d` on CPU computes its per-frequency channel product as one real matmul whose output columns are the (real, imaginary) pairs of the result, read as a complex tensor without a copy: the backward no longer allocates four zero-filled copies of the product. CPU train step of :class:`braindecode.models.EEGNeX` 2.6x faster on 60-s windows at 100 Hz, batch 64, 24 threads (0.47x of 1.8.1; it had become 1.17x slower) and 2.5x on 4-s windows at 250 Hz, batch 32, 2 threads; :class:`braindecode.models.TIDNet` 2.0-2.7x, :class:`braindecode.models.EEGInceptionMI` 1.15-1.6x; EEGNeX train-step peak memory halved. Forward-only calls with fewer rows than twice the input channels keep the previous product. Outputs and gradients change by float rounding only (:gh:`1362` by `Bruno Aristimunha`_).
- :class:`braindecode.models.AXON` runs its unmasked attention (the spatial attention of every block) through the shared SDPA helper, so HPU eager mode uses the Gaudi bridge's fused SDPA kernel instead of torch's op-by-op SDPA: Gaudi eager train step 1.09x faster (21 channels x 6000 samples, batch 64); CPU, CUDA and Gaudi lazy mode run the same call as before; Gaudi eager outputs and gradients within master's own float32 error except single gate-bias gradients of 1e-11 to 1e-9 (up to 5x their few-ulp yardstick) (:gh:`1360` by `Bruno Aristimunha`_).
- :class:`braindecode.models.AXON` computes its banded and full temporal attention from one score matrix: both softmaxes share the query-key product, and one product with the values and one ``temporal_out`` projection serve their scale-gated mixture (the gate weights sum to one). Gaudi train step 1.10x faster in lazy mode and 1.17x in eager mode, CPU 1.05x (21 channels x 6000 samples, batch 64); outputs and gradients differ from before by float rounding of the new summation order, up to 1.6x master's own float32-vs-float64 difference on the outputs (more on the ~1e-9 gate-bias gradients), argmax unchanged; the attention-dropout and no-band paths are unchanged (:gh:`1359` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGInceptionMI` takes the channels-last copy for its max pooling only on CPU: on Intel Gaudi (HPU) the layout copies made the eager train step 2.6x slower than in 1.8.1 (now back to 1.8.1's time); CPU unchanged (:gh:`1344` by `Bruno Aristimunha`_).
- :class:`braindecode.models.SignalJEPA`, :class:`braindecode.models.SignalJEPA_Contextual`, :class:`braindecode.models.SignalJEPA_PreLocal` and :class:`braindecode.models.SignalJEPA_PostLocal` compute the group norm of their feature encoder from mean and variance in HPU eager mode on Intel Gaudi: torch's group norm costs 120-190 ms per forward and backward there whatever the shape. Gaudi eager train step 0.10x (PreLocal) and 0.17x (PostLocal) at 21 channels x 6000 samples, 0.34x for SignalJEPA at 22 x 1000; same code as before on CPU, CUDA and in HPU lazy mode (:gh:`1364` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGSym` runs its temporal ``(1, k, 1)`` convolutions on Intel Gaudi (HPU) as ``conv1d`` on a time-last copy of the input: Gaudi's conv3d along time, which is not the innermost axis of EEGSym's 5-D activations, is 10-50x slower than that conv1d. Gaudi train step 0.47x in eager and 0.57x in lazy mode at 21 channels x 6000 samples; same code as before on CPU and CUDA, same state dict (:gh:`1375` by `Bruno Aristimunha`_).
- :func:`braindecode.functional.fft_conv1d` runs on Intel Gaudi (HPU) as overlap-save blocks with the DFT as real matmuls instead of a host FFT, and :func:`braindecode.functional.prefer_fft_conv` picks it there from 8 input channels and ``batch_size * n_times * kernel_size >= 8e6``: Gaudi eager train step of :class:`braindecode.models.EEGInceptionMI` 1.4-2.3x faster and :class:`braindecode.models.EEGNeX` 2.1x faster on 60-s windows at 100 Hz, batch 64; CPU unchanged; Gaudi outputs and gradients change by float rounding only (:gh:`1341` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGNeX` keeps its long temporal convolution direct on Intel Gaudi (HPU) when no gradient is computed: the FFT path pays off only through the backward, so evaluation and inference on Gaudi were 1.8x (eager) and 2.2x (lazy) slower than in 1.8.1 on 60-s windows at 100 Hz, batch 64; now back to 1.8.1's time; training, CPU and GPU unchanged; Gaudi outputs change by float rounding only (:gh:`1363` by `Bruno Aristimunha`_).
- :class:`braindecode.models.SignalJEPA` and :class:`braindecode.models.SignalJEPA_Contextual` run their transformer encoder in training with the attention through the shared SDPA helper (no ``_safe_softmax`` pass of torch's math path, :gh:`1361`), the layers otherwise op for op as torch's: Gaudi eager train step 0.86x at 21 channels x 6000 samples; bit-identical on CPU, same dropout draws; eval, HPU lazy mode and TorchScript unchanged (:gh:`1365` by `Bruno Aristimunha`_).
- :class:`braindecode.models.CTNet` computes the depthwise spatial convolution of its patch embedding as a matmul over the channel axis: same forward values on CPU (bit-identical outputs and batch-norm statistics), a faster backward than the grouped-convolution kernels. Train step 0.90x on CPU and 0.92x (eager) / 0.81x (lazy) on Intel Gaudi at 21 channels x 6000 samples, batch 64; 0.85x on CPU at 22 x 1000, batch 32; parameters and state dict unchanged, gradients change by float rounding (:gh:`1374` by `Bruno Aristimunha`_).
- :class:`braindecode.models.CSBrain` runs its region embedding and the region means of every encoder layer for all regions at once (a 0/1 neighbour-selection matmul and one batched matmul per kernel; one ``index_add_``) instead of one convolution and one mean per region: about half the operators per forward, CPU forward and train step 1.14-1.17x faster, Gaudi forward 1.30-1.45x and train step 1.36-1.56x faster; outputs change by float rounding only (:gh:`1335` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGSym` runs its batch norms on Intel Gaudi (HPU) on the ``(batch, filters, -1)`` view of its 5-D activations: Gaudi's 5-D batch norm backward with the 12 electrodes innermost is 2-7x slower than the 3-D one. Gaudi eager train step 0.75x on top of :gh:`1375` at 21 channels x 6000 samples (lazy 0.95x); same ``batch_norm`` call as before on CPU and CUDA, same state dict (:gh:`1376` by `Bruno Aristimunha`_).
- :class:`braindecode.models.DIVER1` computes the amplitude spectrum of its spectral embedding on the device on accelerators without complex tensors (Intel Gaudi / HPU) instead of a host FFT round trip: Gaudi forward 1.02-1.12x and train step 1.02-1.10x faster; CPU unchanged (:gh:`1334` by `Bruno Aristimunha`_).
- :class:`braindecode.models.DIVER1` builds and overlap-adds its STCPE sliding windows with one gather and one ``index_add`` instead of ``unfold``/``fold``: Gaudi forward 1.25-1.36x and train step 1.13-1.32x faster, CPU 0-1 % faster; outputs and released-checkpoint outputs unchanged, gradients change by float rounding only (:gh:`1333` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGConformer` runs the temporal and the spatial convolution of its patch embedding as one convolution over the channels with the composed weight and bias (the two are linear with nothing in between): no (batch, filters, channels, time) intermediate and 3.4x fewer stem FLOPs per train step. Train step 0.58x on CPU and 0.68x (eager) / 0.74x (lazy) on Intel Gaudi at 21 channels x 6000 samples, batch 64; 0.41x on CPU at 22 x 1000, batch 32; parameters and state dict unchanged, outputs change by float rounding (:gh:`1373` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MIRepNet` runs the temporal and the spatial convolution of its patch embedding as one convolution over the channels with the composed weight and bias (the two are linear with nothing in between): no (batch, filters, channels, time) intermediate and 4.3x fewer stem FLOPs per train step. Train step 0.65x on CPU and 0.63x (eager) / 0.54x (lazy) on Intel Gaudi at 21 channels x 6000 samples, batch 64; 0.60x on CPU at 22 x 1000, batch 32; parameters and state dict unchanged, outputs change by float rounding (:gh:`1377` by `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA` computes the three group norms of its patch embedding from mean and variance in HPU eager mode on Intel Gaudi, with the group norm of :class:`braindecode.models.SignalJEPA` (:gh:`1364`): torch's group-norm backward was about half of each eager train step there. Gaudi eager train step 0.53x at 21 channels x 6000 samples (batch 64) and 0.31x at 22 x 1000 (batch 32); CPU, CUDA and Gaudi lazy mode run the same ``group_norm`` call as before (bit-identical on CPU), same state dict (:gh:`1379` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MIRepNet` makes the tokens of its patch embedding contiguous. The transposed view carried through every residual add of the encoder (a sum takes the memory layout of its first operand), so each add and layer norm read strided memory. Gaudi eager train step 0.92x at 21 channels x 6000 samples, batch 64 (CPU 0.98x, lazy unchanged); outputs change by float rounding (:gh:`1378` by `Bruno Aristimunha`_).
- :class:`braindecode.models.NeuroRVQ` and :class:`braindecode.models.NeuroRVQTokenizer` compute the group norms of their multi-scale patch embedding from mean and variance in HPU eager mode on Intel Gaudi, as :class:`braindecode.models.SignalJEPA` does (:gh:`1364`): the backward of torch's group norm compiled new graphs at every call there (8 per train step, about 70 ms each). Gaudi eager train step 0.22x (NeuroRVQ) and 0.39x (NeuroRVQTokenizer) at 21 channels x 800 samples, batch 64; same code as before on CPU, CUDA and in HPU lazy mode (:gh:`1382` by `Bruno Aristimunha`_).
- :class:`braindecode.models.REVE` computes the 4-D position embedding of its default channel positions once per forward and broadcasts it over the batch instead of computing it for one identical copy per example: 3 ms instead of 10-12 ms of each Gaudi train step (21 channels x 6000 samples, batch 64; step 1.01x); explicit ``pos`` inputs are unchanged (:gh:`1347` by `Bruno Aristimunha`_).
- :class:`braindecode.models.ContraWR` computes its STFT magnitude on the device on accelerators without complex tensors (Intel Gaudi / HPU) instead of a host STFT and a host-to-device copy of the spectrogram: Gaudi forward 4.2-7.1x and train step 2.4-5.2x faster; CPU unchanged (:gh:`1332` by `Bruno Aristimunha`_).
- :class:`braindecode.models.NeuroRVQTokenizer` sums the per-code counts and vectors of its EMA codebook update with ``index_add_`` instead of a dense one-hot matrix and GEMM: CPU train step 1.3x faster (22 channels, batch 32, 2 threads), Gaudi unchanged; outputs, gradients and token ids unchanged, the updated codebooks change by float rounding only (:gh:`1308` by `Bruno Aristimunha`_).
- :class:`braindecode.models.REVE` computes the two halves of its GEGLU feed-forward as two matrix products on the row halves of the same weight instead of slicing one product, so the activation reads contiguous tensors (HPU copied the strided halves in both passes). Same parameters and state dict; train step 1.11x faster on Gaudi eager and 1.06x on CPU (21 channels x 6000 samples, batch 64), float32 rounding differences only (:gh:`1346` by `Bruno Aristimunha`_).
- ``braindecode.modules.EMACodebook`` sums its training EMA statistics per code with ``index_add_`` instead of a dense one-hot matrix and GEMM: :class:`braindecode.models.TFMTokenizer` CPU train step 5 % faster and :class:`braindecode.models.BrainTokenizer` 1-3 % (22 channels, batch 32, 2 threads); outputs, gradients and token ids unchanged, the EMA buffers change by float rounding only (:gh:`1306` by `Bruno Aristimunha`_).
- The TUH datasets read the ``_date.txt`` file kept beside each EDF with :func:`json.load` instead of :func:`pandas.read_json`: 2.9 s -> 0.04 s for the 2993 TUAB date files; descriptions unchanged (:gh:`1300` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.Guetschel2026`, the encoder shared by the 58 MAE and JEPA
  checkpoints of the EEG masking-geometry study (Guetschel et al., 2026). The checkpoints
  load with ``from_pretrained`` from the original Hugging Face repositories, with backbone
  features identical to the reference implementation, and
  :meth:`~braindecode.models.Guetschel2026.hub_repo_id` builds their names. The head is a
  flatten and a linear layer, with an optional fixed Gaussian random projection in between
  (``random_projection``, as in the OpenEEGBench probe) (:gh:`1260` by `Pierre Guetschel`_).
- Add :class:`braindecode.models.DuIN` (Du-IN, Zheng et al., NeurIPS 2024),
  an sEEG speech decoder that fuses the channels of a brain region into one
  token per 100 ms patch before a Transformer encoder. The authors'
  per-subject Du-IN checkpoints (MAE and VQ-VAE stages, 12 subjects) are on
  the Hub at ``braindecode/duin-pretrained`` and match the upstream encoder
  to float precision.
  :class:`braindecode.modules.MultiHeadAttention` gains ``head_dim`` and
  ``qk_norm`` for it (:gh:`1269` by `Adam Mounir`_).
- :class:`braindecode.models.MetaNeuromotorHand` sums the cross-spectral bins of each frequency band with one einsum instead of a broadcast product and a sum: CPU forward and train step 3-7 % faster, Gaudi 2-10 % faster; outputs and gradients differ from before by more than float32 rounding (up to 1.6x master's own float32-vs-float64 difference, amplified by the eigendecomposition), argmax unchanged (:gh:`1330` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MetaNeuromotorHand` rotates and half-vectorizes the MPF matrices with one precomputed ``index_select`` instead of three rolls, a stack and a permute copy: CPU train step about 2 % faster, Gaudi neutral; outputs, gradients and state dict unchanged bit for bit (:gh:`1292` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MetaNeuromotorHand` solves the eigendecompositions of its matrix logarithm in chunks on all CPU threads instead of one matrix after another on one thread (torch's CPU ``eigh``): train step 2.5x faster at 24 threads (21 channels x 32,000 samples, batch 64), 11-15 % at 2 threads (batch 32), 1.5x on Gaudi (the featurizer runs on the host CPU); bit-identical outputs and gradients (:gh:`1336` by `Bruno Aristimunha`_).
- Add ``braindecode.modules.layers.RMSNorm``, a drop-in :class:`torch.nn.RMSNorm` (same parameters and state dict) that runs the Gaudi bridge's fused RMSNorm kernel on HPU instead of torch's op-by-op square, mean, rsqrt and products (float32 or bfloat16 input with a weight over the last dimension; other devices unchanged). :class:`braindecode.models.REVE` uses it: Gaudi train step 1.05x faster in eager mode and 1.03x in lazy mode (21 channels x 6000 samples, batch 64), differences within the Gaudi float32 error (:gh:`1348` by `Bruno Aristimunha`_).
- :class:`braindecode.models.CodeBrain` skips the attention scores in eval mode on CPU at the default ``swa_window_size=1``, where the window keeps only the diagonal and the attention reduces to its value projection: CPU eval forward 1.25x faster at 19 x 6000 (batch 32); training unchanged; outputs unchanged bit for bit (:gh:`1293` by `Bruno Aristimunha`_).
- :class:`braindecode.models.CodeBrain` takes the same one-wide-window shortcut in training on CPU: the attention weights are exactly one-hot, so the block multiplies the value projection by the diagonal of the dropout mask that :class:`torch.nn.MultiheadAttention` draws (same RNG stream) instead of computing all scores, their softmax, dropout and product: train step 1.2x faster at 21 x 6000 (batch 64, 24 threads) and 1.3x at 19 x 6000 (batch 32, 2 threads); outputs, gradients and dropout masks unchanged bit for bit (:gh:`1339` by `Bruno Aristimunha`_).
- :class:`braindecode.models.CodeBrain` computes its bidirectional long convolution as a linear convolution at a 5-smooth FFT length instead of a circular one of length 2 * seq_len: Gaudi forward 2.1x and train step 1.4x faster (19 channels x 6000 samples, batch 32), CPU forward 1-16 % faster, CPU train step unchanged to 6 % faster; outputs and gradients differ from before by more than float32 rounding (up to 1.9x master's own float32-vs-float64 difference on the released checkpoint's logits), argmax unchanged (:gh:`1329` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MAPA` folds the (batch, array) axes before its within-array attention, so CPU attention runs as one fused 4-D :func:`torch.nn.functional.scaled_dot_product_attention` call instead of the 5-D math fallback: CPU forward 1.16x and train step 1.03x faster at 22 contacts (batch 32), 4.2 GB less peak memory in training; Gaudi unchanged; outputs and gradients change by float rounding only (relative differences below 1e-6) (:gh:`1294` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.MultiHeadAttention` (EEGConformer, CTNet, MSCFormer, MIRepNet, STEEGFormer) and :class:`braindecode.models.ZUNA` run attention through the Gaudi bridge's fused SDPA kernel in HPU eager mode, where torch's SDPA runs op by op through the full score matrix (without a mask or dropout; lazy mode, CPU and other devices unchanged): Gaudi eager train step STEEGFormer 2.2x and ZUNA 1.7x faster (21 channels x 6000 samples), forward 1.2-2x for the other models; differences within the Gaudi float32 error (:gh:`1338` by `Bruno Aristimunha`_).
- :class:`braindecode.models.ZUNA` rotates the rotary position pairs with one flip, the sign kept in the sine table, instead of a negated strided slice and a stack: bit-identical, Gaudi eager train step 11 % faster at 21 channels x 6,000 samples, lazy mode 2.5 % slower (:gh:`1349` by `Bruno Aristimunha`_)
- :class:`braindecode.models.ZUNA` builds its RMS norms from ``braindecode.modules.layers.RMSNorm`` instead of :class:`torch.nn.RMSNorm` (same parameters and state dict), so on HPU they run the Gaudi bridge's fused kernel: Gaudi train step 1.07x faster in eager mode and 1.03x in lazy mode (21 channels x 6000 samples, batch 2); CPU unchanged (bit-identical), Gaudi differences within the Gaudi float32 error (:gh:`1354` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MEDFormer` computes its patch embedding, a kernel spanning all ``n_times`` rows over non-overlapping patches, as one GEMM of the patch-reshaped input with the kernel instead of a conv1d with ``n_times`` input channels (same parameters and state dict): CPU train step 1.12-1.18x faster (21 channels x 1000 samples, batch 64, 24 threads), Gaudi unchanged; float32 outputs are 3-8x closer to the float64 result than before and differ from before by up to 1.15x the model's own float32-vs-float64 difference (:gh:`1357` by `Bruno Aristimunha`_).
- :class:`braindecode.models.PBT` runs its attention through the shared SDPA helper of :class:`braindecode.modules.MultiHeadAttention`, so in HPU eager mode attention without dropout (eval mode, ``drop_prob=0``) uses the Gaudi bridge's fused SDPA kernel instead of the op-by-op path through the full score matrix: Gaudi eager forward 2.0x faster (21 channels x 6000 samples, batch 64); training with attention dropout, lazy mode, CPU and other devices unchanged (outputs, gradients and dropout draws identical); eval outputs within the Gaudi float32 error (:gh:`1350` by `Bruno Aristimunha`_).
- :class:`braindecode.models.DANCE` skips the taps of its dilated convolutions that only ever read the zero padding (kernel offset at or beyond the input length): CPU train step 0.92x and Gaudi eager 0.97x (21 channels x 6000 samples, batch 64); outputs change by float rounding only (:gh:`1343` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.ChannelMerger` (DANCE, ``BrainModule(use_merger=True)``) computes its channel mix as ``(x^T @ weights^T)^T`` on HPU, where Gaudi's lazy-mode graph compiler failed on ``weights @ x`` feeding a convolution's backward: DANCE now trains in Gaudi lazy mode (train step 622 ms vs 844 ms in eager mode, 21 channels x 6000 samples, batch 64); other devices run the same code as before (:gh:`1351` by `Bruno Aristimunha`_).
- :class:`braindecode.models.BrainModule` computes its GLU gates as ``a * sigmoid(b)`` in Intel Gaudi (HPU) lazy mode, where the graph compiler failed on ``aten.glu`` after the gate's convolution: BrainModule now trains in Gaudi lazy mode (train step 306 ms vs 554 ms in eager mode, 21 channels x 6000 samples, batch 64); eager mode and other devices run the same code as before (:gh:`1371` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MSCFormer` runs the temporal and the depthwise spatial convolution of each patch-embedding branch as one convolution over the channels with the composed weight and bias (the two are linear with nothing in between): no (batch, filters, channels, time) intermediate. Train step 0.63x on CPU and 0.63x (eager) / 0.66x (lazy) on Intel Gaudi at 21 channels x 6000 samples, batch 64; 0.60x on CPU at 22 x 1000 (batch 32); outputs and gradients change by float rounding (:gh:`1381` by `Bruno Aristimunha`_).
- :class:`braindecode.models.CodeBrain` aggregates its residual skip connections as one ``torch.stack(skips).sum(0)`` reduction in Intel Gaudi (HPU) lazy mode, where the graph compiler failed on the backward of the sequential sum (a skip-convolution weight-gradient node landed in two pipeline bundles): CodeBrain now trains in Gaudi lazy mode (train step 3498 ms vs 3691 ms in eager mode, 21 channels x 6000 samples, batch 64); eager mode and other devices run the same code as before (:gh:`1387` by `Bruno Aristimunha`_).
- :class:`braindecode.models.CodeBrain` computes its bidirectional long convolution
  on Intel Gaudi (HPU) as a real-valued DFT (device matmuls against a cached
  cosine/sine basis) instead of a host ``torch.fft`` round trip: Gaudi lazy TUEG
  batch 64 now trains (~3.5 s/step, previously synStatus 26); CPU and CUDA keep
  the ``torch.fft`` path (bit-identical), TorchScript and state dict unchanged
  (:gh:`1390` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MSVTNet` computes the depthwise spatial convolution of each branch as a matmul over the channel axis when gradients are computed (and on CPU): same values, a faster backward than the grouped convolution's. Gaudi train step 0.86x in eager and 0.87x in lazy mode, CPU 0.88x at 22 channels x 1000 samples (batch 32) and 0.98x at 21 x 6000 (batch 64); evaluation on Gaudi keeps the grouped convolution; outputs and batch-norm statistics unchanged on CPU, gradients change by float rounding (:gh:`1380` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MSVTNet` with large inputs (when a branch's (batch, filters, channels, times) activation would reach 2**26 elements, e.g. 21 channels x 6000 samples at batch 64) applies each branch's spatial weights to the input first and runs each filter's temporal kernel on its projections, with the first batch norm's statistics computed from the input's autocorrelation, so that activation is never built: same function and state dict, numerical differences only. Train step at 21 x 6000, batch 64: Intel Gaudi 0.57x in eager mode and 0.78x in lazy mode, CPU 0.23x (:gh:`1384` by `Bruno Aristimunha`_).
- :class:`braindecode.models.TFMTokenizer` computes the group norms of its frequency- and temporal-path convolutional blocks from mean and variance on Intel Gaudi (HPU), where the graph compiler failed on the native group-norm backward at the TUEG batch size ("SRAM capping too big"): TFMTokenizer now trains on Gaudi (train step about 1.5 s in eager and 8 s in lazy mode, 21 channels x 6000 samples, batch 64); CPU, CUDA and TorchScript run the same ``group_norm`` call as before (bit-identical on CPU), same state dict (:gh:`1386` by `Bruno Aristimunha`_).

- :class:`braindecode.models.Labram` and :class:`braindecode.models.BaRISTA` run attention through the Gaudi bridge's fused SDPA kernel in HPU eager mode (without a mask or attention dropout; lazy mode, CPU and other devices unchanged): Gaudi eager train step Labram 8 % and BaRISTA 5 % faster (21 channels x 6000 samples), differences within the Gaudi float32 error (:gh:`1342` by `Bruno Aristimunha`_).
- :class:`braindecode.models.DANCE` runs its Perceiver attention through the same Gaudi fused SDPA path in HPU eager mode (torch's SDPA there computes the full score matrix op by op, which made the DANCE Gaudi eager train step 8 % slower than in 1.8.1): Gaudi eager train step 848 -> 763 ms (21 channels x 6000 samples, batch 64); CPU and Gaudi lazy mode unchanged (:gh:`1340` by `Bruno Aristimunha`_).
- :class:`braindecode.models.REVE` runs its attention through the same helper, so HPU eager mode uses the Gaudi bridge's fused SDPA kernel instead of torch's op-by-op SDPA through the full score matrix (lazy mode, CPU and other devices unchanged): Gaudi eager train step 1.42x faster (21 channels x 6000 samples, batch 64); differences within the Gaudi float32 error (:gh:`1345` by `Bruno Aristimunha`_).
- :class:`braindecode.models.REVE` also uses the fused SDPA kernel in HPU lazy mode, through a new opt-in ``fused_in_lazy`` flag of the shared helper (default off: on long sequences such as ZUNA's the graph compiler's own SDPA fusion is faster): Gaudi lazy train step 1.04x faster for REVE's ~700-token sequences (21 channels x 6000 samples, batch 64); differences within the Gaudi float32 error (:gh:`1353` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGPT` and :class:`braindecode.models.LUNA` split their fused query/key/value projection with ``unbind`` instead of three index selects, whose backward wrote a zero-filled copy of the whole projection gradient per select and summed them: EEGPT train step 1.09x faster on CPU and 1.02-1.03x on Gaudi (21 channels x 6000 samples, batch 64); outputs and gradients unchanged bit for bit (:gh:`1352` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGPT` runs its attention through the shared SDPA helper with ``fused_in_lazy=True``, so on HPU it uses the Gaudi bridge's fused SDPA kernel in eager and lazy mode instead of torch's SDPA (op by op through the full score matrix in eager mode); causal attention keeps torch's call: Gaudi train step 1.21x faster in eager mode and 1.03x in lazy mode (21 channels x 6000 samples, batch 64; lazy mode up to 3 % slower on 256-sample inputs); CPU and other devices unchanged (bit-identical), Gaudi differences within the Gaudi float32 error (:gh:`1355` by `Bruno Aristimunha`_).
- The shared SDPA helper of :class:`braindecode.modules.MultiHeadAttention` (EEGConformer, CTNet, MSCFormer, MIRepNet, STEEGFormer) and :class:`braindecode.models.PBT` runs attention with dropout on CPU and in HPU eager mode as torch's math path op for op, without the pass of ``_safe_softmax`` that zeroes fully masked rows (there are none without a mask): train step PBT 16 % faster in Gaudi eager mode and 9 % on CPU, EEGConformer 3 % / 6 %, MIRepNet 5 % / 3 % (21 channels x 6000 samples, batch 64); outputs, gradients and dropout draws identical on CPU and for PBT on Gaudi, within Gaudi's own run-to-run variation for the other models; lazy mode, masks, other devices and attention without dropout unchanged (:gh:`1361` by `Bruno Aristimunha`_).
- :class:`braindecode.models.NeuroRVQ` and :class:`braindecode.models.NeuroRVQTokenizer` run their four temporal scales through the shared transformer blocks as one stacked batch on accelerators (CPU, and training with dropout, keep the per-scale loop): Gaudi train step 1.7-2.6x and forward 1.8-3.1x faster; CPU unchanged; outputs and token ids unchanged on CPU, within float rounding on Gaudi (:gh:`1312` by `Bruno Aristimunha`_).
- :class:`braindecode.datasets.TUH`, :class:`braindecode.datasets.TUHAbnormal` and :class:`braindecode.datasets.TUHEvents` build the standard_1005 montage once per process instead of twice per recording for ``rename_channels`` / ``set_montage``: 2993 TUAB recordings, ``rename_channels`` + ``set_montage`` 37.5 s -> 14.5 s (2.6x), 23 s less per ``TUHAbnormal`` indexing with ``n_jobs=1``; channel names, types, positions and descriptions unchanged (:gh:`1299` by `Bruno Aristimunha`_).
- The attention of :class:`braindecode.models.Labram` (shared by :class:`braindecode.models.NeuroRVQ` and :class:`braindecode.models.NeuroRVQTokenizer`) runs through :func:`torch.nn.functional.scaled_dot_product_attention` with the relative position bias as attn_mask off HPU (the manual path stays on HPU, with ``return_attention=True`` and with attention dropout in training): Labram CPU forward 1.2-1.3x and train step 1.06-1.14x faster, NeuroRVQ / NeuroRVQTokenizer CPU up to 6 % faster, Gaudi unchanged; outputs and gradients differ from before by more than float32 rounding (up to 2.5x master's own float32-vs-float64 difference on the released Labram checkpoint's gradients), token ids unchanged in single forward passes (:gh:`1328` by `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA` computes its rotary self-attention with :func:`torch.nn.functional.scaled_dot_product_attention`: CPU forward 1-4 % faster, train step neutral to 2.4 % faster; outputs and gradients change by float rounding only, within master's own float32-vs-float64 difference, also with the released ``PulpBio/LUNA`` weights (:gh:`1282` by `Bruno Aristimunha`_).
- :class:`braindecode.models.DANCE` computes the Perceiver and decoder attention with :func:`torch.nn.functional.scaled_dot_product_attention` instead of an explicit softmax: eval forward 0.7 % faster on CPU and 1.4 % on Gaudi (22 channels, 32 s, batch 32), train step unchanged; outputs and gradients change by float rounding only, within master's own float32-vs-float64 difference (:gh:`1291` by `Bruno Aristimunha`_).
- :func:`braindecode.functional.prefer_fft_conv` picks the FFT for a float32 convolution only if also ``in_channels * kernel_size >= 120``: with one or two input channels the direct convolution is up to 2.5x cheaper on CPU; :class:`braindecode.models.EEGInceptionMI` decisions and outputs unchanged (:gh:`1283` by `Bruno Aristimunha`_).
- :class:`braindecode.models.TIDNet` and :class:`braindecode.models.EEGNeX` compute their long temporal convolutions with :func:`braindecode.functional.fft_conv1d` on CPU where :func:`braindecode.functional.prefer_fft_conv` expects it to be faster (TIDNet in float64): train step 1.8x (TIDNet) and 1.3x (EEGNeX) faster at 22 channels, batch 32 (2 threads); small batches, GPUs and Gaudi keep the direct convolution; outputs and gradients change by float rounding only, as close to the float64 result as master (:gh:`1305` by `Bruno Aristimunha`_).
- :func:`braindecode.preprocessing.preprocess` with ``save_dir`` preprocesses a copy of each recording, so with ``n_jobs=1`` the input datasets are no longer loaded and held in memory until the saved copies are reloaded: peak memory on 64 TUAB recordings 1.8 GB -> 0.6 GB (it grew by ~22 MB per recording, ~65 GB for the whole corpus); saved files and returned datasets unchanged (:gh:`1301` by `Bruno Aristimunha`_).
- :class:`braindecode.models.BIOT` computes the spectrograms of all channels with one STFT instead of one per channel: Gaudi forward 1.6x and train step 1.35x faster (22 channels, batch 32), CPU registry forward 3 % faster; outputs and gradients unchanged bit for bit, also with the released weights (:gh:`1284` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MVPFormer` builds its attention masks and channel-shift index once per forward instead of in every layer: forward 19-25 % faster on Gaudi and 2-12 % on CPU, outputs and gradients unchanged bit for bit (:gh:`1280` by `Bruno Aristimunha`_).
- :class:`braindecode.models.AttnSleep`, :class:`braindecode.models.Brant`, :class:`braindecode.models.MSVTNet` and :class:`braindecode.models.PBT` no longer compute tensors their forward discards (AttnSleep's first attention product, Brant's reconstruction projection, MSVTNet's branch heads without ``return_features``, PBT's class-token index); outputs and gradients unchanged bit for bit (:gh:`1281` by `Bruno Aristimunha`_).
- :class:`braindecode.models.NeuroRVQTokenizer` accumulates the ``-2 * vectors @ codes.T`` term of its code distances inside the GEMM (one ``addmm_``) instead of a separate product and subtraction: CPU forward 8 % and train step 3 % faster (22 channels, batch 32, 2 threads); distances and token ids unchanged bit for bit (:gh:`1315` by `Bruno Aristimunha`_).
- :func:`braindecode.preprocessing.preprocess` with ``save_dir`` reloads the saved recordings with its ``n_jobs`` instead of one at a time: TUAB (2993 recordings, ``n_jobs=16``) preprocess 626.8 s -> 386.4 s, the final reload 260.1 s -> 65.4 s; saved files and returned datasets unchanged (:gh:`1302` by `Bruno Aristimunha`_).
- :class:`braindecode.models.CSBrain` copies each region's mean feature into its electrodes with one slice assignment per region instead of one per electrode: train step about 10 % and forward 7 % faster on Gaudi (22 channels, batch 32), unchanged on CPU; outputs are unchanged and gradients change by float rounding only, within master's own float32-vs-float64 difference (:gh:`1285` by `Bruno Aristimunha`_).
- :class:`braindecode.models.AXON` runs one temporal attention per block instead of two when the window has at most ``temporal_window + 1`` patches (every window up to 5.5 s at the defaults), where the restricted and full temporal branches are identical: train step 7 % faster on CPU and 12 % on Gaudi (22 channels, 5 s, batch 32); outputs are unchanged and gradients change by float rounding only, within master's own float32-vs-float64 difference (:gh:`1286` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.FilterBankLayer` broadcasts each FIR band filter over the channels instead of repeating it, so its FFT is computed once per band: :class:`braindecode.models.FBCNet`, :class:`braindecode.models.FBMSNet`, :class:`braindecode.models.FBLightConvNet` and :class:`braindecode.models.IFNet` steps 1-10 % faster on CPU and 8-29 % on Gaudi at batch 2, 0-3 % at batch 32; outputs and gradients change by float rounding only at 22 channels, within master's own float32-vs-float64 difference, and not at all at 3 channels (:gh:`1278` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.FilterBankLayer` computes the FFT of the input once for consecutive FIR bands with the same filter length (and moves an HPU input to the CPU and back once for the whole bank instead of once per band); each band is still torchaudio's ``fftconvolve`` at its own FFT length, so outputs are unchanged bit for bit: :class:`braindecode.models.FBCNet`, :class:`braindecode.models.FBMSNet` and :class:`braindecode.models.FBLightConvNet` Gaudi forward 12-20 % and train step 8-18 % faster, CPU forward 1-7 % faster; :class:`braindecode.models.IFNet` Gaudi 1-5 % faster, CPU unchanged (:gh:`1324` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.FilterBankLayer` filters all FIR bands with one FFT of the input at a 5-smooth length on CPU (each filter shifted to a common window) and with one direct ``conv1d`` on HPU instead of host FFTs: :class:`braindecode.models.FBCNet`, :class:`braindecode.models.FBMSNet`, :class:`braindecode.models.FBLightConvNet` and :class:`braindecode.models.IFNet` Gaudi train step 1.1-28x faster, CPU train step 3-41 % faster (21 channels x 6000 samples and 22 x 800); outputs and gradients differ from before by more than float32 rounding (up to 3.6x master's own float32-vs-float64 difference on CPU, 4.7x on Gaudi), argmax unchanged (:gh:`1327` by `Bruno Aristimunha`_).
- The SEANet convolutions of :class:`braindecode.models.BrainTokenizer` (and the tokenizer of :class:`braindecode.models.BrainOmni`) skip the padding calls that only copy their input (the 1x1 convolutions pad nothing, and the zero extension is empty unless the signal is shorter than the padding): BrainTokenizer CPU forward 6-11 % and train step 5-8 % faster, Gaudi (eager) train step 2-4 % faster, BrainOmni CPU 1-5 % faster; outputs, gradients, token ids and released-checkpoint outputs unchanged bit for bit (:gh:`1326` by `Bruno Aristimunha`_).
- The SELU of :class:`braindecode.models.BrainOmni` and :class:`braindecode.models.BrainTokenizer` is computed as an ELU times a positive-side factor instead of a ``where`` of two branches, so its backward has no zero-filled branch gradients: BrainOmni CPU train step 7-9 % faster (22 channels, batch 32, 2 threads), Gaudi unchanged; outputs, gradients and token ids unchanged bit for bit, still trainable on Gaudi (:gh:`1316` by `Bruno Aristimunha`_).
- :func:`braindecode.preprocessing.create_fixed_length_windows` runs its per-recording calls in threads when ``n_jobs > 1``, instead of pickling every recording to worker processes and back: TUAB (2993 recordings) with ``n_jobs=8`` 52.3 s -> 5.5 s (``n_jobs=1``: 1.8 s, unchanged); windows unchanged (:gh:`1303` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MEDFormer` adds its channel embedding once instead of once per granularity, and runs its layer norms and kernel-1 feed-forward convolutions once on all granularities (dropout stays per granularity, same masks): train step 3-7 % faster on CPU and 6-7 % on Gaudi; outputs change by float rounding only (:gh:`1288` by `Bruno Aristimunha`_).
- :class:`braindecode.models.MEDFormer` computes its attention scores and outputs as batched matrix products on (batch, heads, length, features) operands instead of two :func:`torch.einsum` calls, and the query, key and value projections of its self-attention as one GEMM on their concatenated weights (same parameters and state dict): :func:`torch.compile` with Gaudi's ``hpu_backend`` now compiles and trains MEDFormer (graph compilation failed at the einsum's reshape before; the compiled Gaudi eager train step is 1.9x faster than the uncompiled one), Gaudi train step 1.15-1.18x faster in lazy mode and 1.06-1.10x in eager mode, CPU 1.05x (21 channels x 1000 samples, batch 64); outputs and gradients change by float rounding only, within the model's own float32 error (:gh:`1356` by `Bruno Aristimunha`_).
- :func:`braindecode.functional.plv_time` copies the real and imaginary phasor parts once instead of in every matmul for each batch matrix: :class:`braindecode.models.EEGMiner` CPU forward 1.5x and train step 1.4x faster (22 channels, batch 32, 2 threads); outputs and gradients change by float rounding only, within master's own float32-vs-float64 difference (:gh:`1277` by `Bruno Aristimunha`_).
- ``braindecode.modules.EMACodebook`` builds its one-hot code matrix only in training, where the EMA update reads it: eval forward of :class:`braindecode.models.TFMTokenizer` 5 % faster on CPU (22 channels, batch 32; 208 MB less temporary memory) and of :class:`braindecode.models.BrainTokenizer` / :class:`braindecode.models.BrainOmni` 0.5-2 %; outputs, gradients, buffers and token ids unchanged bit for bit (:gh:`1290` by `Bruno Aristimunha`_).
- :meth:`braindecode.datasets.BaseConcatDataset.save` with an ``offset`` no longer lists and stats every entry of the target directory (and no longer warns with that listing): :func:`braindecode.preprocessing.preprocess` saves each recording at its offset into one directory, which made the scan quadratic; 2993 TUAB recordings 223 s -> 15 s of ``save`` calls and 2992 -> 0 warnings (33 MB); saved files unchanged (:gh:`1304` by `Bruno Aristimunha`_).
- :class:`braindecode.datasets.EEGWindowsDataset` reads a window of a lazily loaded FIF recording (what ``preprocess(..., save_dir=...)`` and :func:`braindecode.datautil.load_concat_dataset` produce) from one slice of the memory-mapped file instead of one 1-s FIF buffer at a time through a 4 MB read buffer: one epoch of 60-s TUAB windows 1.3-1.4x faster from a cold page cache and 1.5-2.1x faster from a warm one (num_workers 0-8), windows unchanged (:gh:`1318` by `Bruno Aristimunha`_).
- :func:`braindecode.datautil.load_concat_dataset` keeps the FIF data-buffer tags of each lazily loaded recording (one mne ``Tag`` object per 1-s buffer) as one int64 array: 2.9x less memory per 20-min recording (446 -> 153 KiB), 2.8-3.4x less copy-on-write memory per DataLoader worker over an epoch (8 workers, 10,000 recordings: 14.0 -> 4.6 GiB for the whole process tree), reload about 8 % faster with ``n_jobs=1`` and 1.7-2x faster with ``n_jobs=8``, ``gc.collect()`` 2-2.2x faster; windows, batches and mne's own reads unchanged (:gh:`1325` by `Bruno Aristimunha`_).
- :class:`braindecode.datasets.BaseConcatDataset` gives a :class:`~torch.utils.data.DataLoader` each batch through ``__getitems__``, which first asks the operating system to start reading every lazily loaded FIF window of the batch (``posix_fadvise(POSIX_FADV_WILLNEED)``) and then reads them as before, so a worker's reads of a batch overlap instead of running one after another: from cold files on a network file system, one shuffled epoch of 60-s windows 1.3-2.6x faster (num_workers 4-16) and 3.4-7.7x faster when every window comes from a different file; batches unchanged; no hint where ``posix_fadvise`` does not exist (Windows, macOS) (:gh:`1337` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGInceptionMI` runs its max pooling in channels-last layout and pads even kernels once per inception module: CPU forward 1.1-1.25x faster, outputs, gradients and state dict unchanged (:gh:`1267` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGInceptionMI` computes its temporal convolutions with an FFT on CPU when the input is float16/bfloat16 or ``batch_size * largest_kernel >= 600`` (new ``fft_conv`` argument; ``None`` by default, ``False`` keeps the direct convolution bit for bit): float32 CPU steps 1.5-8.8x faster from batch 8 (2 threads), float16/bfloat16 17-117x; outputs change by float rounding (<= 3.6e-7 relative) (:gh:`1268` by `Bruno Aristimunha`_).
- :class:`braindecode.models.EEGInceptionMI` takes its FFT convolution from the new :func:`braindecode.functional.fft_conv1d` (automatic choice in :func:`braindecode.functional.prefer_fft_conv`) and uses plain ``padding="same"`` convolutions again: direct-path outputs, gradients and state dict unchanged bit for bit, CPU steps 0.98-1.45x master's (FFT path faster from batch 8) (:gh:`1274` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.TFMTokenizer`, the time-frequency motif tokenizer
  for single-channel EEG of Pradeepkumar et al. (ICLR 2026) (:gh:`1202` by
  `lindicaphxag-tech <https://github.com/lindicaphxag-tech>`_).
- Add :class:`braindecode.models.EEGCLIP`, a dual encoder that aligns EEG
  windows and text descriptions with a symmetric contrastive objective; the
  text encoder is optional and user-supplied (:gh:`1200` by `lindicaphxag-tech`_).
- Add :class:`braindecode.models.EpiNT`, a port of the EpiNT epilepsy foundation
  model for scalp and intracranial EEG (Zhang et al., 2025): a channel-independent
  transformer with rotary attention over 256-sample patches of a 3072-sample
  window. The authors' released ``representations.bin`` loads with
  ``load_state_dict(strict=False)`` (:gh:`1266` by `Julien Gadonneix`_).
- Add :class:`braindecode.augmentation.TrivialAugment`, which applies to each
  example one transform and strength sampled from a label-preserving pool; also
  list :class:`braindecode.augmentation.BandRotation` in the API docs
  (:gh:`1255` by `Li Qing`_).
- The pretrained-compatibility test now covers every model class with released weights (NeuroRVQ, MAPA, BrainOmni, BrainTokenizer and the SignalJEPA heads added), checks that the list is complete, and runs REVE's cases without network access (:gh:`1252` by `Bruno Aristimunha`_)
- :class:`braindecode.models.NeuroRVQ` now reuses the LaBraM attention block
  instead of a private copy, and the K-means codebook initialisation in
  :mod:`braindecode.modules.quantization` uses ``torch.cdist`` (about 6x faster,
  lower peak memory, identical codebooks). Outputs and state-dict keys are
  unchanged. (:gh:`1769` by `Bruno Aristimunha`_)
- The K-means codebook initialisation in :mod:`braindecode.modules.quantization`
  searches the nearest center once per distinct sampled row: a first batch
  smaller than the 4096 drawn vectors is sampled with replacement, and the first
  forward of a fresh :class:`braindecode.models.BrainOmni` or
  :class:`braindecode.models.BrainTokenizer` took about 10 s on CPU. Codebooks
  are unchanged (:gh:`1265` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.MAPA`, a masked-autoencoder foundation model
  for intracranial EEG that describes an electrode only by its atlas region and
  its number along the array it was implanted on, never by its coordinates, so
  that one pretrained encoder reads a subject it has never seen: three
  magnitude-spectrogram bands on a shared frame clock are tokenized per
  contact, offset by a learned region embedding, and mixed by a transformer
  whose attention stays inside one array and carries a two-axis rotary encoding
  on the contact number and on time. One instance encodes recordings from
  different subjects, by passing each one's electrode metadata to ``forward``,
  and ``normalization="session"`` takes a spectrogram normalized over the whole
  recording, which reproduces the reference inputs
  (:gh:`1178` by `Julien Gadonneix`_).
- :class:`braindecode.models.MAPA` loads the released ``mapa_vits384`` with
  ``MAPA.from_pretrained("braindecode/mapa-pretrained", ...)``; the key mapping
  for the original checkpoint is removed (:gh:`1769` by `Bruno Aristimunha`_).
- Add ``test/unit_tests/models/test_pretrained_compat.py``: every model with released
  weights is built on a grid of input geometries (canonical montage, permuted order,
  a 64-channel montage outside the 10-20 vocabulary, coordinates-only channels, names
  without coordinates, 1 s / 30 s / non-divisible windows) and must forward or raise
  the error its declared channel strategy implies; unhandled cells are strict
  ``xfail`` markers (:gh:`1228` by `Bruno Aristimunha`_).

- Add ``channel_strategy`` (``"exact"``, ``"zero"``, ``"nearest"``, ``"idw"``,
  ``"spline"``, ``"field"``, ``"source"``, ``"region"``, ``"wiener"``,
  ``"latent"``; default ``"native"``) and
  ``channel_strategy_kwargs`` to the 19 pretrained models, saved in the config. A
  :class:`braindecode.modules.ChannelLayer` (one matrix per montage) maps any montage
  onto the channels the backbone consumes, also per call with
  ``model(x, chs_info=...)``. ``"native"`` keeps every released checkpoint
  bit-identical with the same ``state_dict``. It replaces the unreleased
  ``ChannelTokenizer``; BENDR adapts a non-canonical montage with an MNE spline and
  SignalJEPA no longer returns ``NaN`` for names without coordinates. See
  :ref:`channel-strategies` (:gh:`1227`, :gh:`1241` by `Bruno Aristimunha`_).

- Add registry-wide model contract tests that automatically cover every registered
  model, checking eval-mode input/state purity, finite batched outputs,
  batch-permutation equivariance, and ``get_config`` + ``state_dict``
  reconstruction (:gh:`1208` by `lindicaphxag-tech`_).
- Add :class:`braindecode.models.NeuroRVQ`, a channel-aware EEG foundation
  model with four-scale temporal patch embedding and a pretrained masked-token
  encoder. The port preserves the released architecture and identifies its
  CC BY-NC 4.0 license and 200 Hz preprocessing requirements
  (:gh:`1218` by `lindicaphxag-tech`_).

- Generate a version-scoped ``llms.txt`` and selected Markdown documentation
  entry points with source-commit attribution and critical-page coverage checks
  (:gh:`1225` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.NeuroRVQTokenizer`, the released NeuroRVQ
  EEG tokenizer: reconstruction and discrete codes (:gh:`1223` by `lindicaphxag-tech`_).
- Add :class:`braindecode.models.AXON`, an axis-factorized EEG foundation
  model whose layers mix a temporal and a spatial attention path with a
  per-token gate, with pretrained weights on the Hugging Face Hub
  (:gh:`1182` by `Mahir Jain`_).
- :class:`braindecode.models.BIOT`, :class:`braindecode.models.BrainBERT`,
  :class:`braindecode.models.EEGDINO`, :class:`braindecode.models.SleepFM`,
  :class:`braindecode.models.SleepFMStager`,
  :class:`braindecode.models.BrainTokenizer` and
  :class:`braindecode.models.BrainOmni` warn about a sampling rate that differs
  from the pretrained one through the shared
  ``braindecode.models.util.warn_if_sfreq_differs``; the warning fires in the
  same cases as before (up to a 1e-6 Hz tolerance), with one wording
  (:gh:`1261` by `Bruno Aristimunha`_).
- :class:`braindecode.models.NeuroRVQ` and
  :class:`braindecode.models.NeuroRVQTokenizer` take ``modality`` (``"eeg"``,
  ``"ecg"``, ``"emg"``, ``"ppg"``), the settings of the authors' four released
  packages; the seven released checkpoints load with ``from_pretrained`` from
  ``braindecode/neurorvq-{eeg,ecg,emg}-pretrained`` and
  ``braindecode/neurorvq-tokenizer-{eeg,ecg,emg,ppg}-pretrained``
  (``load_pretrained_weights`` is removed). The tokenizer reconstruction now
  equals the authors' code (it differed by up to 6e-8);
  ``statistic_code_usage=True`` reproduces their eval-time code-usage EMA.
  Builds on :gh:`1090` and :gh:`1223` by `lindicaphxag-tech`_ (:gh:`1254` by
  `Bruno Aristimunha`_).

- Add :class:`braindecode.models.TMSANet`, the motor-imagery convolution and
  local/global attention model of Zhao and Zhu (2025)
  (:gh:`1209` by `lindicaphxag-tech`_).

- Add :class:`braindecode.models.SeizureTransformer`, the U-shaped convolution
  and Transformer seizure detector of Wu et al. (2025) that won the 2025 SzCORE
  seizure detection challenge. It predicts a logit for every time sample. With
  the authors' released weights it reproduces their challenge scores on
  :class:`braindecode.datasets.SIENA` (event F1 0.706)
  (:gh:`1236` by `Raghav Rathi`_).

- Restore acceptance tests on supported Python versions as seeded decoding
  checks on BNCI2014_001 (held-out accuracy thresholds, a shuffled-label
  control and a replicability check), run by a dedicated CI job
  (:gh:`1159` by `Bruno Aristimunha`_).
- Clarify decoder temporal embedding indexing in :class:`braindecode.models.Labram`
  and cover its one-token-per-temporal-patch behavior
  (:gh:`1155` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.SleepFM`, a channel-agnostic multimodal PSG
  foundation encoder, and :class:`braindecode.models.SleepFMStager`, its
  patch-wise sleep-staging model, with the released weights; CC BY-NC 4.0
  (:gh:`1106` by `Fashad Ahmed`_)

- Add :class:`braindecode.models.CSBrain`, the cross-scale spatiotemporal brain
  foundation model from Zhou et al. (NeurIPS 2025 Spotlight): multi-scale
  temporal and per-region embeddings with structured sparse (inter-window and
  inter-region) attention, channel names mapped to five anatomical regions or
  an explicit ``brain_regions`` layout, verified bit-exact against the authors'
  released pretrained checkpoint (:gh:`1196` by `Li Qing`_).
- :class:`braindecode.models.CSBrain` reuses the patch embedding of
  :class:`braindecode.models.CBraMod` instead of a copy of it; state-dict keys,
  outputs with loaded weights and same-seed initial weights are unchanged
  (:gh:`1240` by `Bruno Aristimunha`_).
- Add ``head_drop_prob`` to :class:`braindecode.models.CSBrain`, the task-head
  dropout of the reference fine-tuning models (default: ``drop_prob``, so
  existing models are unchanged), and document the checkpoint key names
  (:gh:`1247` by `Bruno Aristimunha`_).
- Add :class:`braindecode.models.DIVER1`, an any-variate EEG/iEEG foundation
  model with pretrained encoders and support for varying montages through
  :func:`braindecode.models.diver1.channel_metadata_from_chs_info`
  (:gh:`1170` by `Julien Gadonneix`_).

- :class:`braindecode.models.ZUNA` accepts an ``n_times`` that is not a multiple of
  ``fine_time_pts`` through the new ``on_non_divisible`` option (``"pad"`` or ``"crop"``),
  forwarded to the shared :class:`braindecode.modules.PatchTokenizer`; the default
  ``"error"`` keeps the previous behaviour (:gh:`1190` by `Bruno Aristimunha`_).

- Add :class:`braindecode.models.MSCFormer`, a multi-scale convolutional
  transformer network for motor imagery decoding from Zhao et al. (2025),
  adapted from the reference implementation to reuse braindecode's shared
  attention and feed-forward blocks. The default attention logit scale
  reproduces the released source's ``embed_dim ** -0.5`` (numerically
  verified against the original code, max abs logit diff < 1e-6) and is
  configurable via ``attention_scale`` (:gh:`1186` by `Li Qing`_).

- Add :class:`braindecode.models.BaRISTA`, an intracranial EEG foundation model
  whose spatial encoding scale is a free choice: electrodes are tokenized
  channel-wise and space enters as a single learned embedding selected by the
  electrode coordinate, its atlas parcel or its lobe, before a joint
  space-time transformer encoder with rotary temporal embeddings
  (:gh:`1173` by `Julien Gadonneix`_).

- :class:`braindecode.models.BaRISTA` encodes recordings from different
  montages with one instance: the embedding tables only depend on the spatial
  scale, so ``spatial_indices`` (or the fallback ``chs_info`` positions) is a
  :meth:`forward` argument rather than fixed at construction, and the channel
  count and window length may vary from batch to batch when ``pooling="mean"``
  (:gh:`1175` by `Julien Gadonneix`_).

- Add :class:`braindecode.models.Brant`, a braindecode-native port of the Brant
  foundation model for intracranial (sEEG/iEEG) signals (Zhang et al., NeurIPS
  2023), including in-model spectral features and the shared configuration,
  feature-return, and head-reset APIs. The official pretrained weights load from
  ``braindecode/brant-pretrained`` (all tensors verified identical to the
  official release) (:gh:`1100` by `Adam Mounir`_).

- Add :class:`braindecode.models.BrainTokenizer`, the EEG/MEG VQ-VAE tokenizer of
  BrainOmni (NeurIPS 2025), with the released weights converted to
  ``braindecode/braintokenizer-pretrained`` (:gh:`1230` by `Bruno Aristimunha`_).

- Add :class:`braindecode.models.PopulationTransformer` (PopT, Chau et al. 2024),
  an iEEG population model over per-electrode features and coordinates, with
  pretrained weights at ``braindecode/popt-pretrained`` (:gh:`1105` by
  `Adam Mounir`_).

- Add :class:`braindecode.models.MIRepNet`, the released downstream
  convolutional-Transformer encoder and classification head for motor-imagery
  EEG, with pre-trained weights re-hosted at
  `braindecode/mirepnet-pretrained <https://huggingface.co/braindecode/mirepnet-pretrained>`_
  (:gh:`1146` by `Bruno Aristimunha`_).

- Add :class:`braindecode.models.BrainOmni`, the BrainOmni downstream classifier
  on a frozen :class:`braindecode.models.BrainTokenizer`, with the released tiny
  and base weights converted to ``braindecode/brainomni-tiny-pretrained`` and
  ``braindecode/brainomni-base-pretrained`` (:gh:`1231` by `Bruno Aristimunha`_).

- Add a bounded SAE intervention tutorial on a frozen pretrained REVE with
  BNCI2014_001 using optional SAE Lens, without adding an SAE implementation
  to Braindecode (:gh:`1120` by `Vandit Shah`_ and `Bruno Aristimunha`_)

- Improve CI test scheduling and run documentation examples with bounded
  parallelism, preserving the test cases and gallery training workloads
  (:gh:`1161` by `Bruno Aristimunha`_).

- CI: torch threads per pytest-xdist worker so that threads times workers equal
  the runner's vCPUs (one per worker on macOS); ``test_model_compiled`` runs
  only in the Linux job that restores the TorchInductor cache; a pull request's
  docs build executes only the gallery examples it changes (the full gallery
  runs on master, tags, ``release/*`` branches and a weekly schedule), and only
  non-PR docs runs save the MNE and Hugging Face caches (:gh:`1263` by `Bruno Aristimunha`_).

- Add a bounded SAE activation analysis tutorial on BCI IV 2a (BNCI2014_001)
  using optional SAE Lens, without adding an SAE implementation to Braindecode
  (:gh:`1152` by `Vandit Shah`_ and `Bruno Aristimunha`_)

- Add :class:`braindecode.models.BrainBERT`, a self-supervised foundation model
  for intracranial (sEEG/iEEG) signals from Wang et al. (ICLR 2023), with
  pretrained weights (:gh:`1104` by `Adam Mounir`_).

- Add pull request templates, including an exhaustive checklist for new model
  contributions covering implementation conventions, registration,
  documentation, and benchmarking (:gh:`1169` by `Li Qing`_).

- :func:`torch.jit.script` compiles models whose weights are parametrized
  (max-norm constraints, ``weight_norm``): ATCNet, BDTCN, EEGITNet, EEGNeX,
  EEGNet, EEGTCNet, FBCNet, FBMSNet, IFNet and TIDNet now script and give the
  eager output, and so do models built with an int ``sfreq`` or
  ``input_window_seconds`` (as in Hub configs) (:gh:`1256` by
  `Bruno Aristimunha`_).

- :func:`torch.jit.script` compiles MetaNeuromotorHand, NeuroRVQTokenizer, REVE,
  SleepFM and SleepFMStager and gives the eager output (einops calls written as
  ``reshape``/``permute``, NeuroRVQTokenizer's four scales without a
  computed-name ``getattr``). Scripted REVE leaves out the autocast-off block
  around its Fourier features (TorchScript needs a constant autocast device).
  Eager outputs and state-dict keys are unchanged (:gh:`1271` by
  `Bruno Aristimunha`_).

- :func:`torch.jit.script` compiles MVPFormer and gives the eager output: its
  einops calls are written as the reshapes and expands einops ran, and
  :func:`~braindecode.functional.dwt_max_level` finds the level in integers
  instead of with ``math.log2``. Eager outputs and state-dict keys are
  unchanged (:gh:`1272` by `Bruno Aristimunha`_).

- Shrink the slowest unit tests, keeping what each one checks: EEGInceptionMI's
  500 Hz case on 2 windows instead of 64; 1 s DANCE and ZUNA and 5-patch
  CodeBrain windows in the shared model test geometry; one ``EEGClassifier`` fit
  per model instead of two; 8 BIOT shape cases instead of 240; 3 spawned
  processes instead of 14 in the distributed sampler tests (:gh:`1264` by `Bruno Aristimunha`_).
- :func:`torch.jit.script` compiles 17 more models and gives the eager output:
  BENDR, BrainModule, CBraMod, CodeBrain, CSBrain, EEGDINO, LUNA, MIRepNet,
  MSVTNet, NeuroRVQ, SSTDPN, STEEGFormer, TCFormer and the four SignalJEPA
  variants. einops calls in ``forward`` are written as ``reshape``/``permute``,
  ``forward`` declares its dict or tuple return, BrainModule no longer keeps
  ``None`` in a ``ModuleList`` (TorchScript dropped it), NeuroRVQ's branches no
  longer use a computed-name ``getattr`` and LUNA's reconstruction head stays
  eager-only. Eager outputs and state-dict keys are unchanged (:gh:`1262` by
  `Bruno Aristimunha`_).
- :func:`torch.jit.script` compiles BrainOmni, BrainTokenizer, DANCE, EEGPT and
  Labram and gives the eager output: the shared EMA codebook
  (``braindecode.modules.quantization``), DANCE's Fourier position embedding and
  Perceiver, and EEGPT no longer use einops functions, ``**kwargs`` or
  ``@torch.no_grad()`` methods in ``forward``, and Labram's ``ch_names`` is no
  longer keyword-only. A scripted BrainOmni needs its tokenizer in eval mode.
  Eager outputs and state-dict keys are unchanged (:gh:`1270` by
  `Bruno Aristimunha`_).
- :func:`torch.jit.script` compiles BIOT and TFMTokenizer and gives the eager
  output. They now run ``braindecode.modules.linear_attention``, the part of
  ``linear_attention_transformer`` they used (global linear attention, MIT),
  whose ``forward`` takes no ``**kwargs``; parameter names are unchanged, so
  released checkpoints load as before (:gh:`1273` by `Bruno Aristimunha`_).
- :func:`torch.jit.script` compiles MAPA and gives the eager output, both for
  the montage given at construction and for another recording's
  ``sensor_indices`` passed to ``forward``, so every braindecode model now
  scripts. The token layout is a tuple of named buffers and the band and region
  tables are module constants. Eager outputs and state-dict keys are unchanged
  (:gh:`1276` by `Bruno Aristimunha`_).

- Add :class:`braindecode.models.GCNsNet`, a graph convolutional neural network
  for decoding time-resolved EEG motor imagery signals, from Hou et al. (2022)
  (:gh:`1331` by `Seáic Mac Murchadha`_).

- ``braindecode.modules.EMACodebook`` reuses its distance-matrix storage during nearest-code lookup, avoiding two full-sized arithmetic temporaries without changing distance evaluation order (:gh:`1404` by `Bruno Aristimunha`_).

API and behavior changes
========================

- The development version is ``2.0.0dev0``; master reported ``1.8.1`` since the release, so downstream code could not tell it from 1.8.1 (NeuralBench gates its LaBraM LoRA workaround on ``braindecode > 1.8.1``) (:gh:`1518` by `Bruno Aristimunha`_).
- :class:`braindecode.models.REVE` built without ``on_non_divisible`` crops a window its overlapping patches do not tile, as in braindecode 1.8 and the reference, and warns (``FutureWarning``); :gh:`1399` had made it pad, which added a zero patch, changed the encoder output and the head size of code written for 1.8 (NeuralTrain's REVE wrapper tests failed). Pass ``on_non_divisible="pad"`` for the padded window (:gh:`1517` by `Bruno Aristimunha`_).
- ``on_non_divisible`` of :class:`braindecode.models.Labram`,
  :class:`braindecode.models.CBraMod` and :class:`braindecode.models.LUNA` comes
  after their 1.8.1 parameters, so 1.8.1 positional calls work again (:gh:`1226`
  had inserted it in the middle of the signature) (:gh:`1514` by `Bruno Aristimunha`_).
- ``LUNA.initialize_weights()``, renamed to a private method in :gh:`1452`, is
  back as a deprecated alias that emits a ``DeprecationWarning``; use
  ``reset_parameters()`` (:gh:`1515` by `Bruno Aristimunha`_).
- The removal of ``drop_last_window`` in
  :func:`braindecode.preprocessing.create_windows_from_events` and
  :func:`braindecode.preprocessing.create_fixed_length_windows`, announced for
  2.0, moves to 2.1; the parameter still works and warns (:gh:`1769` by `Bruno Aristimunha`_).

- With opt-in ``compile=True``, :class:`braindecode.EEGClassifier` and
  :class:`braindecode.EEGRegressor` compile the module in place, keeping supplied
  Parameters and state-dict keys. ``_orig_mod.`` keys from skorch's wrapper are
  **not** rewritten on load, and a pickled or copied estimator runs eagerly until
  ``initialize()``;
  see ``compile`` in :class:`braindecode.EEGClassifier` (:gh:`1769` by `Bruno Aristimunha`_).
- :meth:`braindecode.datasets.BaseConcatDataset.get_metadata` returns an ``i_dataset`` column with the position of the dataset each window comes from, and raises a :class:`ValueError` if a description or the window metadata already has that key. The samplers in :mod:`braindecode.samplers` take each dataset as one recording; pass the metadata without ``i_dataset`` to group the one-trial datasets of :func:`braindecode.datasets.create_from_X_y` or :func:`braindecode.datasets.create_from_mne_epochs` by subject, session and run as before. The samplers' ``info`` gets a ``recording`` index level after subject, session and run (:gh:`1369` by `Raghav Rathi`_).
- :class:`braindecode.models.Labram`, :class:`braindecode.models.CBraMod` and
  :class:`braindecode.models.LUNA` tokenize the time axis with the shared
  :class:`braindecode.modules.PatchTokenizer` and accept a window that is not a
  multiple of ``patch_size`` by right zero-padding the last patch (with a warning),
  through a new ``on_non_divisible={"pad", "crop", "error"}`` argument; previously
  such windows raised a reshape error. :class:`braindecode.models.ZUNA` now defaults to
  ``on_non_divisible="pad"`` as well (it was ``"error"``). Outputs and state-dict keys
  are unchanged for divisible windows, so released checkpoints load as before
  (:gh:`1226` by `Bruno Aristimunha`_).
- Every patch-based model takes ``on_non_divisible={"pad", "crop", "error"}``, default
  ``"pad"``: a window that patches do not tile is zero-padded instead of cropped
  (STEEGFormer, Brant, BaRISTA, SleepFM; REVE crops by default since :gh:`1517`) or rejected (NeuroRVQ, DuIN, CSBrain).
  Tiled windows are unchanged; configs saved without the key load as before (subclasses whose ``__init__`` does not take it are left alone)
  (:gh:`1399` by `Bruno Aristimunha`_).

- :class:`braindecode.models.Labram` defaults to ``use_mean_pooling=True``
  again, the documented value and the readout of the original fine-tuning
  (``fc_norm`` of the mean patch token). :gh:`931` had made the [CLS] output,
  which the pretraining loss never uses, the default so that the pretraining
  checkpoint loaded strictly. That checkpoint, such as the released weights,
  now loads into the mean-pooling model as in the original fine-tuning script
  (``norm`` unused, ``fc_norm`` initialized). Pass ``use_mean_pooling=False``
  to keep the [CLS] readout, for instance to load a checkpoint fine-tuned with
  it, which no longer loads into the default model
  (:gh:`1155` by `Bruno Aristimunha`_).

- Remove ``InterpolatedBENDR``, ``InterpolatedBIOT``, ``InterpolatedEEGPT``,
  ``InterpolatedLaBraM``, ``InterpolatedSignalJEPA``, ``InterpolatedModel``,
  ``ChannelInterpolationLayer`` and ``interpolated_models_dict``: use
  ``BENDR(chs_info=..., channel_strategy="spline")`` instead (:gh:`1241` by
  `Bruno Aristimunha`_).

Requirements
============

- ``linear_attention_transformer`` is no longer a dependency: since :gh:`1273` braindecode ships the part BIOT and TFMTokenizer use. ``einops``, which arrived only through it, is now declared directly (:gh:`1443` by `Bruno Aristimunha`_).

- Add ``sphinx-markdown-builder==0.6.11`` and ``pytest<9.1`` to the docs extra
  for version-scoped Markdown exports and their offline contract tests.

- Require PyTorch and TorchAudio >= 2.6, the PyTorch of the Intel Gaudi 1.21
  software stack, and remove obsolete attention fallbacks.
  REVE and ZUNA now import PyTorch's RMSNorm layer directly, preserving their
  explicit epsilon values. Intel macOS is no longer supported because
  PyTorch stopped providing its binary packages after 2.2.
  (:gh:`1174` and :gh:`1504` by `Bruno Aristimunha`_)

- Raise the dependency floors that the test suite fails below, measured with
  every other dependency at its newest release: ``pydantic>=2.11.4`` (model
  configs: ``create_model`` rejects ``__config__`` with ``__base__`` before
  2.11.4), ``skorch>=1.3.1`` (cropped grid search with scikit-learn 1.9),
  ``mne_bids>=0.19`` (sidecar lookup of the BIDS notebook viewer) and, in the ``hub``
  extra, ``zarr>=3.1`` (``Group.create_array(data=...)``)
  (:gh:`1531` by `Bruno Aristimunha`_).

Bug fixes
==========

- :class:`braindecode.modules.PatchTokenizer` no longer registers a parameter-free ``nn.Identity`` as ``proj`` / ``patcher`` when it does not use that projection; the attribute is ``None``. LoRA with ``target_modules=["proj"]`` (as in NeuralBench's LaBraM and LUNA configurations) matched the placeholder inside :class:`braindecode.models.Labram`, :class:`~braindecode.models.LUNA` and the other models built on the tokenizer since :gh:`1226`, and peft raised ``Target module Identity() is not supported``. State dicts and outputs are unchanged (:gh:`1516` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.MaxNormLinear`, used for the classification layer of :class:`braindecode.models.ATCNet` and :class:`braindecode.models.EEGTCNet`, bounds the norm of the incoming weights of each output unit (each row of the weight), as the Keras ``Dense(kernel_constraint=max_norm())`` it reproduces, instead of the norm of each input feature's weights (each column). With ATCNet's defaults (``max_norm_const=0.25``, 32 input features), a row could reach a norm of sqrt(32) x 0.25 = 1.41. The stored weights are unchanged, so ATCNet and EEGTCNet checkpoints saved with an earlier version still load, but their effective classification weights can differ (:gh:`1476` by `Adam Mounir`_).
- Fix :meth:`braindecode.datasets.BaseConcatDataset.get_metadata` crashing with ``TypeError`` when a dataset has no description, e.g. after :func:`braindecode.datasets.create_from_mne_epochs` without ``descriptions`` or windowing a ``RawDataset(raw)`` (:gh:`1483` by `Adam Mounir`_).
- Zarr cache creation reserves a unique temporary file per call (exclusive
  creation), so threads of one process no longer share one; permissions and
  existing caches are unchanged (:gh:`1769` by `Bruno Aristimunha`_).
- :class:`braindecode.training.PostEpochTrainScoring` restores the saved CPU
  Torch RNG state even when its reevaluation fails (:gh:`1769` by `Bruno Aristimunha`_).
- :class:`braindecode.modules.FilterBankLayer`, and so :class:`braindecode.models.FBCNet`, :class:`braindecode.models.FBMSNet`, :class:`braindecode.models.FBLightConvNet` and :class:`braindecode.models.IFNet`, script again with PyTorch 2.15, where ``torch.jit.script`` failed inside :func:`torchaudio.functional.lfilter` ("Expression of type dots cannot be used in a type expression"). Eager filtering still calls torchaudio; the scripted graph runs the same operations as before, so outputs are unchanged (:gh:`1501` by `Bruno Aristimunha`_).

- :class:`braindecode.models.BENDR` projects contextualizer outputs directly, without the extra final LayerNorm absent from the original pretrained forward pass. Existing checkpoint keys are retained (:gh:`1498` by `Anton Soloviev`_).


- Model loading validates relative custom weight paths and local symlink containment,
  without changing Hugging Face's process-global filename. Serialized module classes
  are resolved only from shipped PyTorch and Braindecode classes, including the Hub
  and Pydantic configuration decoders (:gh:`1494` by `Bruno Aristimunha`_).

- :class:`braindecode.models.EpiNT` z-scores each channel over the whole window
  before dropping the samples after the last full patch, as the reference
  implementation does; it dropped them first, which changed the output when
  ``n_times`` is not a multiple of ``patch_size`` (:gh:`1488` by `Julien Gadonneix`_).
- ``from_pretrained`` of :class:`braindecode.models.DuIN` loads a checkpoint at
  another ``n_times``: the head, the only part sized by the window, keeps its
  initialization with a warning instead of raising a size mismatch
  (:gh:`1497` by `Julien Gadonneix`_).
- :class:`braindecode.preprocessing.RemoveDCOffset`,
  :class:`~braindecode.preprocessing.ReinterpolateRemovedChannels` and
  :class:`~braindecode.preprocessing.RemoveCommonAverageReference` no longer expose
  internal duration and channel-location flags in their constructors. The existing
  keyword-only ``force_dtype`` option is preserved and documented. Previously saved
  configurations still load with their original internal flags
  (:gh:`1491` by `Bruno Aristimunha`_).
- Fix :func:`braindecode.preprocessing.exponential_moving_standardize` and :func:`braindecode.preprocessing.exponential_moving_demean` returning NaN for every sample of a channel after a single NaN sample (since the ``lfilter`` rewrite of :gh:`950`): NaN samples are skipped again, as in the previous ``pandas`` implementation (:gh:`1481` by `Adam Mounir`_).
- Fix :func:`braindecode.preprocessing.create_fixed_length_windows` giving the windows of a dataset with several ``target_name`` a :class:`pandas.Series` target when no ``mapping`` is given, which :class:`torch.utils.data.DataLoader` cannot collate: the target is now a list, as :class:`braindecode.datasets.RawDataset` returns and as with a ``mapping`` (:gh:`1484` by `Adam Mounir`_).
- :class:`braindecode.models.BIOT` (200 Hz), :class:`braindecode.models.EMG2QwertyNet` (2000 Hz) and :class:`braindecode.models.MetaNeuromotorHand` (2000 Hz) only use their default ``sfreq`` when ``n_times`` and ``input_window_seconds`` do not determine it, instead of raising ``ValueError`` for consistent inputs such as ``BIOT(n_times=512, input_window_seconds=2.0)``. Calls that worked before build the same model (:gh:`1485` by `Adam Mounir`_).

- :class:`braindecode.models.EEGInceptionERP`, :class:`braindecode.models.ATCNet` and :class:`braindecode.models.EEGInceptionMI` only use their default ``n_times`` (1000 for EEGInceptionERP) and ``sfreq`` (128 or 250 Hz) when the given geometry does not determine them, instead of raising ``ValueError`` for consistent inputs such as ``EEGInceptionERP(input_window_seconds=1.0, sfreq=128)`` or ``ATCNet(n_times=640, input_window_seconds=5.0)``. Calls that worked before build the same model (:gh:`1485` by `Adam Mounir`_).
- Fix :func:`braindecode.datautil.load_concat_dataset` ignoring its ``target_name`` argument (it now sets the target of datasets of raws and raises for windowed datasets, as the outdated format did) and reading numeric-looking description strings such as subject ``"01"`` back as integers (:gh:`1480` by `Adam Mounir`_).
- ``import braindecode.datasets`` no longer imports ``wfdb``; only
  :class:`braindecode.datasets.SleepPhysionetChallenge2018` needs it, when it
  reads a recording. With pandas 3.1, ``wfdb``'s own import emits a
  ``DeprecationWarning``, so ``python -W error::DeprecationWarning -c "import
  braindecode.datasets"`` failed (:gh:`1524` by `Bruno Aristimunha`_).
- Fix :func:`braindecode.datautil.infer_signal_properties` (used by :class:`braindecode.EEGRegressor` to set ``n_outputs``) inferring one output for windows with several regression targets: the model was built with ``n_outputs=1`` and trained against all targets through broadcasting (:gh:`1479` by `Adam Mounir`_).
- Fix :class:`braindecode.datasets.BIDSEpochsDataset` taking all the annotations of the recording as the targets of the epochs, which fails (``All arrays must be of the same length``) when an epoch was dropped or the recording has other annotations (e.g. ``BAD`` segments): each epoch now takes the annotation at its time zero, or its event name when not every epoch has one (:gh:`1478` by `Adam Mounir`_).
- Fix :class:`braindecode.samplers.SequenceSampler` and :class:`braindecode.samplers.BalancedSequenceSampler` returning sequences that mix recordings when the windows of a recording are not contiguous in metadata without ``i_dataset`` (e.g. alternating subjects): sequences are now taken from the recording's own windows; results are unchanged when they are contiguous (:gh:`1477` by `Adam Mounir`_).
- Fix :class:`braindecode.augmentation.AugmentedDataLoader` with ``num_workers > 0`` drawing the same augmentations at every epoch and in every worker: a worker received a copy of the transform with its numpy generator in the state of the main process (a pickled copy of the global generator for the default ``random_state=None`` with spawned workers, as on macOS and Windows), and that state never advanced. The main process now draws a seed from each generator when an epoch starts, and each worker reseeds its copy from that seed and its worker id, so runs with a fixed ``random_state`` stay reproducible (:gh:`1475` by `Adam Mounir`_).
- Fix :class:`braindecode.preprocessing.CombineChannels`, :class:`braindecode.preprocessing.FixStimArtifact`, :class:`braindecode.preprocessing.InterpolateBridgedElectrodes`, :class:`braindecode.preprocessing.MaxwellFilter` and :class:`braindecode.preprocessing.RegressArtifact` always failing with ``AttributeError: MNE object does not have a ... method``: these standalone MNE functions were looked up as methods of the recording. They are now called on it (:gh:`1482` by `Adam Mounir`_).

- Fix cropped :class:`braindecode.EEGClassifier` accuracy callbacks with array inputs in scikit-learn grid searches and pipelines: each array example is scored as one trial, while window datasets retain their existing trial aggregation (:gh:`1490` by `Bruno Aristimunha`_).
- :func:`braindecode.visualization.frequency.amplitude_gradients` accepts
  CUDA tensors and tensors requiring gradients, as well as NumPy arrays,
  by detaching and moving the input to the CPU before its NumPy FFT
  (by `Anton Soloviev`_).
  (by `Anton Soloviev`_).

- Frequency-domain amplitude attribution preserves existing model parameter gradients, so analysis between optimizer steps does not alter training updates (by `Anton Soloviev`_).

- :func:`braindecode.visualization.frequency.amplitude_gradients_per_trial`
  returns each trial's own gradient independently of the minibatch size,
  including a short final batch. The batch-mean reduction of
  :func:`~braindecode.visualization.frequency.amplitude_gradients` is unchanged
  (by `Anton Soloviev`_).

- :class:`braindecode.augmentation.AugmentedDataLoader` with ``n_augmentation > 0`` rejects a transform that changes the shape of ``X`` or ``y`` — e.g. :class:`braindecode.augmentation.LabelSmoothing`, which replaces class-index targets with distributions — with a :class:`ValueError` explaining that ``n_augmentation = 0`` should be used instead; the combination previously failed with ``RuntimeError: Tensors must have the same number of dimensions`` from inside ``torch.cat`` (:gh:`1470` by `Li Qing`_).
- ``reset_head`` builds the new head in the model's dtype, device and train/eval mode for every model: 18 models built it in float32 on the CPU (so a ``.double()`` or GPU model failed at the next forward) and 33 left it in training mode inside an eval model (:gh:`1451` by `Bruno Aristimunha`_).
- :class:`braindecode.models.IFNet` now applies its reference initialization (truncated normal, std 0.01, for the convolutions and the max-norm head; zero biases; unit/zero batch norms): it was called on the model itself instead of through ``apply``, so it initialized nothing and the layers kept PyTorch's defaults. This changes IFNet's initial weights (:gh:`1453` by `Bruno Aristimunha`_).

- Remove dead code: ``braindecode/datasets/bids/format.py`` (an unused copy of ``hub_format.py``, imported nowhere) and two unused private definitions in MEDFormer and the PhysioNet 2018 dataset (:gh:`1444` by `Bruno Aristimunha`_).

- The DDP tests of EEGCLIP, BrainOmni and NeuroRVQ no longer abort intermittently (SIGABRT during interpreter teardown of a spawned rank): ranks that succeeded exit with ``os._exit(0)`` (:gh:`1438` by `Bruno Aristimunha`_).

- :class:`braindecode.augmentation.Mixup` keeps its output in the transform's
  float32 dtype instead of the global default dtype, avoiding model dtype
  mismatches. The functional operation preserves floating input dtypes and
  retains floating interpolation for integer and boolean inputs
  (by `Anton Soloviev`_).

- :class:`braindecode.models.SincShallowNet` and :class:`braindecode.models.TMSANet` raise a :class:`ValueError` at construction for input geometries they cannot run, extending the construction-time checks of :gh:`1313` to two more models: windows that leave fewer samples than ``pool_size`` after the temporal sinc filter or the average pooling (so the classifier head would get a negative or empty feature width, which previously failed with ``Trying to create tensor with negative dimension``), and a missing ``n_times``, which both models need for their head (:gh:`1432` by `Li Qing`_).

- :func:`braindecode.functional.glorot_weight_zero_bias` skips ``None`` weights and biases, so :class:`braindecode.models.EEGNet` with ``batch_norm_affine=False`` no longer raises ``AttributeError``, and its docstring now says what it does: it sets BatchNorm weights to one and biases to zero, and leaves the other weights to their layer's initialization (it has not applied the Glorot initialization its name refers to since 1.0). Initial weights are unchanged (:gh:`1426` by `Adam Mounir`_).

- :class:`braindecode.models.MEDFormer` patches its input over time, as in the original model: the port kept the original's permute from ``(batch, n_times, n_chans)`` although braindecode inputs are ``(batch, n_chans, n_times)``, and swapped ``n_chans`` and ``n_times`` in the patch embedding, so its token convolutions slid over the channels with kernels spanning the whole window, and the number of tokens did not depend on ``n_times``. The token convolution and channel-embedding shapes change, so MEDFormer weights saved with an earlier version do not load (:gh:`1431` by `Adam Mounir`_).

- :class:`braindecode.models.Labram` warns when, in the Neural Tokenizer mode (the default), the embedding dimension set by its temporal convolution differs from the given ``embed_dim``, which it used to replace silently (e.g. ``patch_size=100`` gives 104 instead of the default 200), and documents this (:gh:`1430` by `Adam Mounir`_).

- :class:`braindecode.models.LUNA` applies its ``attn_drop`` argument to the attention of its transformer blocks instead of ignoring it (the default 0.0 is unchanged), and documents it (:gh:`1429` by `Adam Mounir`_).

- :class:`braindecode.models.BIOT` with ``hop_length`` larger than ``sfreq`` falls back to an integer hop of ``sfreq // 2`` and stores it in ``hop_length``, instead of passing a float to :func:`torch.stft` (which raised ``TypeError`` in the forward pass) while keeping the original value in its configuration (:gh:`1428` by `Adam Mounir`_).

- :func:`braindecode.training.predict_trials` (and ``predict_trials`` of :class:`braindecode.EEGClassifier` / :class:`braindecode.EEGRegressor` in cropped mode) returns one target per trial for multi-value window targets, such as several target channels with ``last_target_only=True``, instead of raising ``IndexError``; only targets with a time axis are treated as sequences. :meth:`braindecode.EEGRegressor.predict_trials` with ``cropped=False`` stacks the targets instead of concatenating them, so scalar targets no longer raise ``ValueError`` and multi-value targets keep one row per trial (:gh:`1427` by `Adam Mounir`_).

- The docstring of :meth:`braindecode.modules.MultiHeadAttention.forward` stated the boolean mask the wrong way round: as in :func:`torch.nn.functional.scaled_dot_product_attention`, which receives the mask unchanged, ``True`` marks a position that takes part in attention and ``False`` one that is ignored (:gh:`1425` by `Adam Mounir`_).

- :class:`braindecode.modules.CrissCrossTransformerEncoderLayer` no longer attends across the samples of a batch with its default ``batch_first=False`` (its inner attentions always receive batch-first tensors, which the layer builds itself), and ``norm_first=False`` now gives a post-norm layer, as in :class:`torch.nn.TransformerEncoderLayer`, instead of being ignored. :class:`braindecode.models.CBraMod` (``batch_first=True``, ``norm_first=True``) is unchanged (:gh:`1424` by `Adam Mounir`_).

- :class:`braindecode.modules.MLP` with ``normalize=True`` builds a :class:`torch.nn.LayerNorm` over the output features of each hidden layer instead of raising ``TypeError`` (:gh:`1423` by `Adam Mounir`_).

- :class:`braindecode.models.CTNet` applies ``final_drop_prob`` (its dropout layer was built but the forward pass flattened the features without it), and its positional encoding covers the actual sequence length, so ``pool_size_2`` smaller than ``pool_size_1`` no longer raises a size mismatch; parameter shapes and eval-mode outputs of working configurations are unchanged (:gh:`1422` by `Adam Mounir`_).

- :class:`braindecode.models.ATCNet` with ``concat=True`` concatenates the features of all sliding windows as documented, instead of stopping after the first window and failing with a shape error in the classifier; the default ``concat=False`` output is unchanged (:gh:`1421` by `Adam Mounir`_).

- :meth:`braindecode.models.base.EEGModuleMixin.get_output_shape` runs its probe forward pass in eval mode and restores each module's mode afterwards, so it no longer updates BatchNorm running statistics or draws dropout masks; models that call it in ``__init__`` (e.g. :class:`braindecode.models.EEGNet`, :class:`braindecode.models.EEGConformer`) start with untouched BatchNorm statistics (:gh:`1420` by `Adam Mounir`_).

- :class:`braindecode.augmentation.SmoothTimeMask`, :class:`braindecode.augmentation.FrequencyShift`, the sensor rotations (:class:`braindecode.augmentation.SensorsRotation`, :class:`braindecode.augmentation.SensorsXRotation`, :class:`braindecode.augmentation.SensorsYRotation`, :class:`braindecode.augmentation.SensorsZRotation`) and :class:`braindecode.augmentation.FTSurrogate` run on Apple MPS, which has no float64: their parameters are drawn in single precision there and the spherical-spline matrices are computed on CPU in double precision; results on CPU and CUDA are unchanged (:gh:`1419` by `Adam Mounir`_).

- :class:`braindecode.augmentation.Compose` can be called without a target, like any other :class:`braindecode.augmentation.Transform`, and then returns only ``X``: ``Compose(...)(X, None)`` used to unpack the batch along its first axis (returning ``(X[0], X[1])`` for a batch of two) and ``Compose(...)(X)`` raised ``TypeError`` (:gh:`1418` by `Adam Mounir`_).

- :class:`braindecode.samplers.DistributedRecordingSampler` (and :class:`braindecode.samplers.DistributedRelativePositioningSampler`) no longer raise ``TypeError`` on the first sample with the default ``random_state=None`` or a ``RandomState``: torch's :class:`~torch.utils.data.distributed.DistributedSampler` gets ``random_state`` as its seed only when it is an int, and seed 0 otherwise, the same on every process (:gh:`1417` by `Adam Mounir`_).

- EEGPrep preprocessors that remove EEG channels (:class:`braindecode.preprocessing.RemoveFlatChannels`, :class:`braindecode.preprocessing.RemoveBadChannels`, :class:`braindecode.preprocessing.RemoveBadChannelsNoLocs`) no longer raise ``ValueError`` when the recording also has non-EEG channels: the original order is restored for the channels that remain, and the input raw is no longer left without its non-EEG channels if the operation fails (:gh:`1416` by `Adam Mounir`_).

- Stop using the pandas keywords that pandas 3.1 deprecates (``inplace=`` of
  ``reset_index``, ``set_index``, ``rename`` and ``sort_values``, and
  ``read_json(convert_dates=...)``) in
  :attr:`braindecode.datasets.BaseConcatDataset.description`,
  :func:`braindecode.datautil.load_concat_dataset`,
  :class:`braindecode.datasets.TUH` and :class:`braindecode.datasets.NMT`, which
  emitted a ``Pandas4Warning`` on every call. Results are unchanged
  (:gh:`1526` by `Bruno Aristimunha`_).
- :func:`braindecode.preprocessing.create_windows_from_events` checks the window bounds of every trial: it raises when a window would start before the recording (negative ``trial_start_offset_samples`` on an early trial gave empty windows; with ``use_mne_epochs=True`` such windows are still dropped by :class:`mne.Epochs`) or when any trial, not only the last one, ends past the recording with ``trial_stop_offset_samples``; with per-event-type offsets, each trial is checked with the offset of its own event type, so valid inputs are no longer rejected because another type has a larger offset (:gh:`1415` by `Adam Mounir`_).

- ``set_description(..., overwrite=True)`` on a windows dataset no longer deletes the overwritten key from the description of the dataset it was windowed from (the two share one :class:`pandas.Series`), which could make indexing the source dataset raise ``KeyError`` when the key was its target (:gh:`1414` by `Adam Mounir`_).

- :func:`braindecode.datautil.load_concat_dataset` reads a copied or moved dataset folder from the copy: the cached ``N-raw.pkl`` is only reused when the fif path it stores is the file next to it, otherwise the fif is read again and the cache re-created. It also skips entries of the folder that are not dataset subdirectories (e.g. ``.DS_Store``, a README) instead of raising ``ValueError`` (:gh:`1413` by `Adam Mounir`_).

- ``recording_ids`` of :class:`braindecode.datasets.TUH` (and :class:`braindecode.datasets.TUHAbnormal`, :class:`braindecode.datasets.TUHEvents`) selects recordings by their chronological position, as documented, instead of by their position in the file listing (:gh:`1412` by `Adam Mounir`_).

- :meth:`braindecode.preprocessing.Preprocessor.deserialize` preserves the
  supplied configuration so it can be saved and reused for other recordings
  (by `Anton Soloviev`_).

- :func:`braindecode.augmentation.functional.frequency_shift` accepts scalar,
  NumPy and CPU tensor shifts for CUDA inputs, preserving gradients to tensor
  shifts on another device (by `Anton Soloviev`_).

- :class:`braindecode.models.EpiNT` accepts ``channel_strategy`` and ``channel_strategy_kwargs`` through the shared channel layer, including configuration round trips and native checkpoint loading (:gh:`1403` by `Bruno Aristimunha`_).

- :func:`braindecode.datasets.create_from_mne_epochs` no longer shifts targets
  and window start indices when the input :class:`mne.Epochs` still contain
  rejected epochs: bad epochs are now dropped on a copy before iterating, so
  data and ``epochs.events`` stay aligned (:gh:`1411` by `Adam Mounir`_).
- ``RevePositionBank.forward`` raises for a name it does not hold instead of returning fewer rows than channels (:gh:`1400` by `Bruno Aristimunha`_).

- :class:`braindecode.models.Guetschel2026` places CPU-computed buffers on the
  active device inside ``torch.device`` contexts on older supported PyTorch
  versions (by `Anton Soloviev`_).

- :class:`braindecode.models.SincShallowNet` now round-trips through
  ``save_pretrained``/``from_pretrained``: its ``window`` buffer viewed a larger
  storage, which safetensors refuses, so ``model.safetensors`` was never written
  (:gh:`1385` by `Li Qing`_).
- Attention on Intel Gaudi in HPU eager mode no longer returns wrong outputs and gradients at some shapes: the bridge's fused SDPA kernel, used since :gh:`1338` through a shared helper by :class:`braindecode.modules.MultiHeadAttention` (EEGConformer, CTNet, MSCFormer, MIRepNet, STEEGFormer), :class:`braindecode.models.ZUNA`, :class:`braindecode.models.DANCE`, :class:`braindecode.models.Labram`, :class:`braindecode.models.BaRISTA`, :class:`braindecode.models.NeuroRVQ`, :class:`braindecode.models.NeuroRVQTokenizer`, :class:`braindecode.models.REVE`, :class:`braindecode.models.PBT` and :class:`braindecode.models.EEGPT`, received q/k/v as strided head views and gave values unrelated to the right ones for some of them (for example EEGConformer with 64 tokens per window at batch 4). The helper now passes contiguous copies; train-step time unchanged (:gh:`1358` by `Bruno Aristimunha`_).
- :class:`braindecode.models.NeuroRVQTokenizer` now synchronizes its cold-start
  EMA codebook weights, counts and initialization state from rank zero before
  assigning tokens in distributed training. Different rank-local first batches
  previously produced incompatible codebooks despite later all-reduced EMA
  statistics (:gh:`1319` by `lindicaphxag-tech`_).
- :class:`braindecode.augmentation.MaskEncoding` can mask the last valid interval and a full window (``max_mask_ratio=1``, ``n_segments=1``), which raised ``ValueError: high <= 0`` (:gh:`1323` by `Anton Soloviev`_).
- :meth:`braindecode.datasets.BaseConcatDataset.save` and :func:`braindecode.preprocessing.preprocess` with ``overwrite=True`` raise a :class:`ValueError` instead of deleting a subdirectory a lazily loaded dataset still reads from; saving such a dataset back where it was loaded from lost its recordings, or with ``ids_to_load`` in another order wrote wrong data silently (:gh:`1367` by `Raghav Rathi`_).
- :class:`braindecode.datasets.TUH`, :class:`braindecode.datasets.TUHAbnormal` and :class:`braindecode.datasets.TUHEvents` keep a recording date that FIF cannot store (before 1901-12-13: the year-1 placeholder of undated recordings, the de-identified 1899-12-30 of 16 TUAB v3.0.1 EDFs) in the description only and leave the raw's ``meas_date`` empty, so :func:`braindecode.preprocessing.preprocess` with ``save_dir`` no longer aborts on them (:gh:`1307` by `Bruno Aristimunha`_).
- The samplers in :mod:`braindecode.samplers` took the windows sharing ``subject``, ``session`` and ``run`` for one recording. The two nights of a :class:`braindecode.datasets.SleepPhysionet` subject were one recording, so :class:`braindecode.samplers.SequenceSampler` and :class:`braindecode.samplers.BalancedSequenceSampler` built sequences running from one night into the other and :class:`braindecode.samplers.RelativePositioningSampler` raised an ``IndexError``; the same happened to the segments of a TUH session. Windows of BIDS recordings without session or run were dropped, so a dataset without these entities raised an error, and datasets without any of these columns could not be sampled. Each dataset is now one recording, which the new ``i_dataset`` column of :meth:`~braindecode.datasets.BaseConcatDataset.get_metadata` marks, and :class:`braindecode.samplers.RelativePositioningSampler` no longer fails when two windows of a recording start at the same sample (:gh:`1369` by `Raghav Rathi`_).
- :class:`braindecode.models.MEDFormer` runs its patch embedding, a Conv2d kernel as tall as ``n_times``, as the equivalent conv1d with ``n_times`` input channels: MEDFormer now runs on Gaudi2, whose convolution kernels are limited to 256 rows (it failed to compile for ``n_times > 256``), and its CPU train step is 15-35 % faster; same state dict, outputs change by float rounding only (:gh:`1287` by `Bruno Aristimunha`_).
- :func:`braindecode.training.mixup_criterion` uses ``cross_entropy`` instead of ``nll_loss``: the models output logits since :gh:`624`, so its loss had no lower bound and training with :class:`braindecode.augmentation.Mixup` diverged without an error; log-probabilities still give the same loss (:gh:`1389` by `Raghav Rathi`_).
- :class:`braindecode.models.REVE`, :class:`braindecode.models.CSBrain`, :class:`braindecode.models.AttnSleep`, :class:`braindecode.models.BDTCN`, :class:`braindecode.models.ZUNA` and :class:`braindecode.models.DGCNN` raise a :class:`ValueError` at construction for input geometries they cannot run (channel names missing from REVE's position bank or windows shorter than its patch, CSBrain windows that are not a multiple of ``patch_size``, more than one AttnSleep channel, windows shorter than the BDTCN receptive field, more ZUNA time patches than ``max_seqlen``, a single DGCNN channel) instead of failing in ``forward`` or with an unrelated error; the :class:`braindecode.models.USleep` error for an even kernel size names ``ensure_odd_conv_size`` (:gh:`1313` by `Bruno Aristimunha`_).
- :class:`braindecode.models.SleepStagerBlanco2020`, :class:`braindecode.models.EEGConformer` and :class:`braindecode.models.MSVTNet` raise the :class:`ValueError` naming ``n_times`` and the input shape when the window is too short for the dummy forward that sizes their head at construction, instead of a torch ``RuntimeError`` (:gh:`1322` by `Bruno Aristimunha`_).
- Fix coordinate ordering in :class:`braindecode.augmentation.SensorsRotation` with ``spherical_splines=False``, which raised an error or interpolated the wrong locations (:gh:`1295` by `Anton Soloviev`_).
- :class:`braindecode.models.Deep4Net` with ``stride_before_pool=True`` or an integer ``final_conv_length`` crashed in ``forward`` for windows between its approximate and exact minimum length, e.g. 441-681 samples for :class:`braindecode.models.EEGCLIP` (2 s at 250 Hz); those windows now shrink the temporal kernels like shorter ones, other windows unchanged bit for bit (:gh:`1310` by `Bruno Aristimunha`_).
- :class:`braindecode.models.LUNA`, :class:`braindecode.models.SignalJEPA` and :class:`braindecode.models.SignalJEPA_Contextual` gave NaN outputs, and :class:`braindecode.models.DGCNN` raised ``Input contains NaN``, when ``chs_info`` has channels without a position (MNE stores a NaN ``loc``, e.g. bipolar or EOG/ECG channels): LUNA falls back to its default positions, SignalJEPA starts those channel embeddings at zero and DGCNN looks the names up in ``standard_1005``; outputs with finite positions unchanged bit for bit (:gh:`1309` by `Bruno Aristimunha`_).
- Preserve the final samples in :class:`braindecode.augmentation.SegmentationReconstruction`
  when the window length is not divisible by the segment count, instead of
  replacing them with zeros (:gh:`1279` by `Anton Soloviev`_).
- :class:`braindecode.models.MEDFormer` crashed in ``forward`` for windows longer than 5000 samples (e.g. 30 s at 200 Hz): its time-indexed positional table now has ``max(5000, n_times)`` rows; shorter windows unchanged bit for bit (:gh:`1311` by `Bruno Aristimunha`_).
- Preserve regression windows whose target is at the final recording sample in :func:`braindecode.preprocessing.create_windows_from_target_channels`, independently of the recording time origin (:gh:`1296` by `Anton Soloviev`_).
- :func:`braindecode.datautil.load_concat_dataset` closes the ``target_name.json`` and ``*_kwargs.json`` files it reads, which raised two ``ResourceWarning: unclosed file`` per recording (5986 when reloading the 2993 TUAB recordings) (:gh:`1314` by `Bruno Aristimunha`_).
- Every model raises a :class:`ValueError` naming ``n_times`` and the input shape when called on a window shorter than its layers need, instead of a torch ``RuntimeError`` (``Output size is too small`` / ``Kernel size can't be greater than actual input size``) from deep inside ``forward``; :meth:`braindecode.models.EEGModuleMixin.get_output_shape` already did so at construction (:gh:`1317` by `Bruno Aristimunha`_).
- :class:`braindecode.models.SleepStagerBlanco2020` raised ``in_channels must be divisible by groups`` at construction when ``n_chans`` is not a multiple of ``n_groups`` (one channel, or an odd count with the default ``n_groups=2``); it now uses ``gcd(n_chans, n_groups)`` groups, unchanged for every ``n_chans`` divisible by ``n_groups`` (:gh:`1321` by `Bruno Aristimunha`_).
- Model fixes caught by new CPU-only integration checks (complex tensors, host syncs, kernel gaps, device/dtype follow, training after ``inference_mode``, deepcopy/pickle): BrainOmni/BrainTokenizer SELU trains on Gaudi, EEGSym pools with ``avg_pool2d``, FBCNet/FBMSNet/FBLightConvNet and LUNA run in float16, EEGMiner and AttnSleep deep-copy after training, Labram and NeuroRVQ pickle, SignalJEPA heads accept ``channel_strategy``, and tensors built in ``forward`` follow the input in CodeBrain, TCFormer, LUNA, MVPFormer, BrainOmni, ZUNA, DIVER1 and EEGDINO; float32 outputs unchanged (:gh:`1253` by `Bruno Aristimunha`_)
- :class:`braindecode.models.EEGSym` trains on Gaudi: its depthwise spatial ``Conv3d`` with a ``(1, 1, n_chans)`` kernel runs as a conv2d on a view, since the Gaudi graph compiler segfaulted on the depthwise conv3d backward; same state dict, outputs unchanged, gradients change by float rounding only (:gh:`1289` by `Bruno Aristimunha`_).
- ``test_scripted_lfilter_equals_torchaudio`` passes on the PyTorch 2.6 floor:
  torchaudio before 2.11 rounds its eager IIR recursion differently from the
  ops of its scripted path, so there the scripted filter is compared to float64
  rounding instead of bit for bit (:gh:`1527` by `Bruno Aristimunha`_).
- :func:`braindecode.functional.hilbert_freq` returns float16 for float16 input (it
  returned float32), so :class:`braindecode.models.EEGMiner` runs after
  ``model.to(torch.float16)`` (:gh:`1259` by `Bruno Aristimunha`_)
- :class:`braindecode.models.BrainOmni` and :class:`braindecode.models.BrainTokenizer`
  now run forward on Intel Gaudi (HPU) in lazy mode: the SEANet LSTM input is
  permuted as a 4D view, which Gaudi compiles; values are unchanged
  (:gh:`1249` by `Bruno Aristimunha`_)
- :class:`braindecode.models.EMG2QwertyNet` and :class:`braindecode.models.MetaNeuromotorHand`
  give correct outputs on Intel Gaudi (HPU) in eager mode: the rotation-invariant
  MLP rolls a contiguous copy of its input, since Gaudi eager mode rolls a
  non-contiguous tensor wrongly (:gh:`1249` by `Bruno Aristimunha`_)
- Models now run after ``model.to(torch.float64)``, ``torch.bfloat16`` or
  ``torch.float16``, and their FFT, STFT and filter-bank front ends run on Intel
  Gaudi (HPU): the new :func:`braindecode.functional.spectral_input` gives these
  ops a float32 (at least) input, on the CPU for HPU tensors since PyTorch has no
  complex bfloat16 and Gaudi no complex dtype; the real result is cast back with
  ``.to(x)``. Used by :class:`braindecode.models.BIOT`, :class:`braindecode.models.BrainBERT`,
  :class:`braindecode.models.Brant`, :class:`braindecode.models.CBraMod`,
  :class:`braindecode.models.CodeBrain`, :class:`braindecode.models.ContraWR`,
  :class:`braindecode.models.DIVER1`, :class:`braindecode.models.EEGDINO`,
  :class:`braindecode.models.EMG2QwertyNet`, :class:`braindecode.models.LUNA`,
  :class:`braindecode.models.MAPA`, :class:`braindecode.models.MetaNeuromotorHand`,
  :class:`braindecode.models.SensingDynamics`, :class:`braindecode.modules.FilterBankLayer`
  (FBCNet, FBMSNet, FBLightConvNet, IFNet), :class:`braindecode.modules.GeneralizedGaussianFilter`
  and :func:`braindecode.functional.hilbert_freq`. Tensors built inside ``forward`` of
  :class:`braindecode.models.BENDR`, :class:`braindecode.models.CodeBrain`,
  :class:`braindecode.models.DGCNN`, :class:`braindecode.models.REVE`,
  :class:`braindecode.models.SyncNet` and :class:`braindecode.models.ZUNA` follow the
  input's dtype. CodeBrain can also train after a first forward under
  ``torch.inference_mode()``. Float32 outputs and gradients are unchanged (:gh:`1246` by `Bruno Aristimunha`_)
- Delete each passing test's ``tmp_path`` so the Windows CI runner no longer runs out of disk (:gh:`1251` by `Bruno Aristimunha`_).
- :class:`braindecode.models.BrainOmni` and :class:`braindecode.models.BrainTokenizer`
  now type CTF and KIT axial MEG gradiometers as gradiometers, as the released
  BrainOmni code does; they were typed as magnetometers, which gave them the
  wrong sensor embedding. Elekta magnetometers and planar gradiometers were
  already correct. (:gh:`1769` by `Bruno Aristimunha`_)
- Fix :meth:`braindecode.models.BrainOmni.reset_head` leaving the new head in
  training mode after ``model.eval()``, so its dropout made inference
  stochastic; the head now follows the model's mode (:gh:`1769` by `Bruno Aristimunha`_).
- Fix :class:`braindecode.models.BrainTokenizer` reconstruction when
  ``window_length`` is not a multiple of ``prod(ratios)``: each decoded window
  is now cropped to ``window_length`` before the windows are joined, so later
  windows keep their position. Configurations with a divisible window, such as
  the released one, are unchanged (:gh:`1769` by `Bruno Aristimunha`_).
- :class:`braindecode.models.BrainTokenizer` and
  :class:`braindecode.models.BrainOmni` now raise ``ValueError`` for
  ``n_filters < 2`` and for attention dimensions that do not split across
  heads, instead of a reshape error or an ``assert``; the tokenizer's sampling
  rate warning names ``BrainTokenizer`` (:gh:`1769` by `Bruno Aristimunha`_).
- :attr:`braindecode.models.MAPA.input_shape` now returns the spectrogram shape
  ``(1, n_chans, 20, n_times)`` with ``normalization="session"``, so
  ``get_output_shape()`` works in that mode (:gh:`1769` by `Bruno Aristimunha`_).
- Fix :meth:`~braindecode.models.base.EEGModuleMixin.from_pretrained` rejecting a
  caller's ``chs_info`` (``n_chans=… different from chs_info``) and ``n_times``/``sfreq``
  (``n_times different from input_window_seconds * sfreq``): the Hub config filled the
  geometry arguments the caller omitted, so values from two sources collided. The
  derived argument is now pinned from the caller's one. This unblocks loading EEGPT,
  STEEGFormer, Brant and MVPFormer checkpoints on a montage other than their
  pretraining dataset's (:gh:`1232` by `Bruno Aristimunha`_).
- Fix :class:`braindecode.models.CBraMod` building a ``LazyLinear`` head when the
  geometry came from ``chs_info`` or ``input_window_seconds`` instead of ``n_chans`` /
  ``n_times``; such a model could not be saved or loaded with ``from_pretrained``
  ("uninitialized parameter"). The head is now a concrete ``Linear`` whenever the
  geometry is known (:gh:`1233` by `Bruno Aristimunha`_).
- :class:`braindecode.models.BrainOmni` now loads the released checkpoints' RoPE
  cache (cosines only) and keeps PyTorch's default head initialisation, as the
  released code does. Unlike the released code, it applies no attention dropout
  in evaluation mode (:gh:`1244` by `Bruno Aristimunha`_).
- Fix :class:`braindecode.models.CBraMod` failing in ``forward`` for any
  ``patch_size`` other than 200: the spectral reshape hard-coded 101 rFFT bins
  instead of ``patch_size // 2 + 1`` (:gh:`1240` by `Bruno Aristimunha`_).
- Fix ``from_pretrained`` ignoring the saved geometry when called with an explicit ``chs_info=None`` or ``n_chans=None``, and :class:`braindecode.models.Labram` with ``neural_tokenizer=False`` ignoring ``on_non_divisible`` (:gh:`1250` by `Bruno Aristimunha`_).

- :meth:`braindecode.datasets.BaseConcatDataset.set_description` rejects description columns with the wrong number of rows before modifying datasets, instead of silently truncating or partially applying them. An empty mapping remains a no-op (:gh:`1405` by `Bruno Aristimunha`_).

- Documentation for 2.0: the ``versionadded`` notes of the models added since
  1.8.1 say 2.0 (they said 1.8, 1.8.2 or 1.9); the References and shape notes of
  :class:`braindecode.models.MIRepNet`, :class:`braindecode.models.NeuroRVQ` and
  :class:`braindecode.models.NeuroRVQTokenizer` render again; the vector
  quantizers of :mod:`braindecode.modules` and seven models without an API page
  (Brant, DANCE, MIRepNet, MVPFormer, NeuroPose, SensingDynamics, VEMG2Pose)
  are listed in the API reference; and ten Sphinx warnings are gone
  (:gh:`1528` by `Bruno Aristimunha`_).
- Fix :class:`braindecode.models.Deep4Net` short-input auto-scaling with ``split_first_layer=True`` so the scaled ``filter_time_length`` is used by the actual :class:`braindecode.modules.CombinedConv` temporal kernel instead of retaining the original constructor value (:gh:`1215` by `lindicaphxag-tech`_).


- Fix :class:`braindecode.models.Deep4Net` with an explicit ``final_conv_length`` and no ``n_times``. The model now skips input-length auto-scaling when the input length is intentionally unspecified, matching the documented contract that only ``final_conv_length="auto"`` requires ``n_times`` (:gh:`1214` by `lindicaphxag-tech`_).


- Route the attention of :class:`braindecode.models.EEGDINO` and
  :class:`braindecode.models.Labram` through their ``qkv`` linear module
  instead of reading its weight, so hooks and adapters on ``qkv`` (e.g. LoRA)
  take effect; before, they were skipped silently. Outputs change only by
  float rounding (:gh:`1194` by `Bruno Aristimunha`_)
- Fix :class:`braindecode.modules.AvgPool2dWithConv` to invalidate cached pooling weights when the exact input device changes, preventing stale weights from being reused across CUDA devices or non-CUDA backends with the same dtype (:gh:`1217` by `lindicaphxag-tech`_).
- Fix :class:`braindecode.models.ShallowFBCSPNet` with
  ``split_first_layer=False``, which attempted to initialize and remap
  checkpoint keys through the split-only ``conv_time_spat`` module after the
  CombinedConv refactor. The unsplit path now initializes and loads its direct
  temporal convolution as before (:gh:`1212` by `lindicaphxag-tech`_).

- Fix :class:`braindecode.models.Deep4Net` with
  ``split_first_layer=False``, which attempted to initialize and remap
  checkpoint keys through the split-only ``conv_time_spat`` module after the
  CombinedConv refactor. The unsplit path now initializes and loads its direct
  temporal convolution as before (:gh:`1207` by `lindicaphxag-tech`_).
- Make :class:`braindecode.modules.TimeDistributed` accept non-contiguous sequence batches by reshaping rather than requiring view-compatible strides (:gh:`1220` by `lindicaphxag-tech`_).

- Make :class:`braindecode.modules.Chomp1d` preserve the input when ``chomp_size=0`` instead of returning an empty time axis. This restores :class:`braindecode.models.TCN` with ``kernel_size=1``, whose causal padding is zero (:gh:`1219` by `lindicaphxag-tech`_).

- Preserve ``Deep4Net``'s first-block temporal stride when using the merged
  ``CombinedConv`` path with ``stride_before_pool=True``; dense-prediction
  outputs now retain the historical temporal geometry (:gh:`1205` by `lindicaphxag-tech`_).
- Fix :class:`braindecode.modules.CausalConv1d` to use explicit left-only causal padding. This prevents ``kernel_size=1`` from producing an empty time axis and keeps strided/dilated convolutions aligned with the causal reference instead of over-cropping downsampled outputs (:gh:`1216` by `lindicaphxag-tech`_).
- :meth:`braindecode.EEGClassifier.predict_trials` and
  :meth:`braindecode.EEGRegressor.predict_trials` no longer raise a
  ``ValueError`` on trials of different lengths; they return a list with one
  prediction array per trial (:gh:`1159` by `Bruno Aristimunha`_)
- Fix :class:`braindecode.models.EEGMiner` on Intel Gaudi (HPU), part 2 of
  :gh:`1183`: :class:`braindecode.modules.GeneralizedGaussianFilter` and
  :func:`braindecode.functional.hilbert_freq` now use a real-valued DFT on
  devices without complex tensors, computed in float32 with autocast disabled
  (a bf16 matmul DFT gave phase-locking features 20% off and wrong-direction
  filter gradients). CPU and CUDA keep ``torch.fft``
  (:gh:`1193` by `Bruno Aristimunha`_)
- Compute the 4-D Fourier position embedding of :class:`braindecode.models.REVE`
  in float32 with autocast disabled. Intel Gaudi (HPU) autocast downcasts the
  position × frequency products to bf16 before sin/cos (embedding ~3 % off on
  Gaudi2); CPU/CUDA results are unchanged
  (:gh:`1192` by `Bruno Aristimunha`_)
- Fix :class:`braindecode.models.MVPFormer` on Intel Gaudi (HPU): the
  channel-relative shift is now a single ``torch.gather`` and the grouped-query
  key repeat works on a contiguous copy. On HPU the previous advanced indexing
  back-propagated through a host-side ``index_put_`` with wrong gradients (and
  took 108 s per 30 s-window training step), and the repeat scrambled the
  relative keys (features 14-39 % off). CPU and CUDA results are bit-identical
  (:gh:`1189` by `Bruno Aristimunha`_)
- Fix the positional encoder of :class:`braindecode.models.SignalJEPA` and
  :class:`braindecode.models.SignalJEPA_Contextual` on Intel Gaudi (HPU): the
  time table is now a non-persistent buffer that follows ``.to(device)``, and the
  encoding is built with ``torch.cat`` instead of strided in-place writes (the
  temporal part was 73 % off on Gaudi2). State-dict keys and CPU/CUDA outputs are
  unchanged (:gh:`1191` by `Bruno Aristimunha`_)

- Fix :class:`braindecode.EEGRegressor` training on datasets with one target per
  trial: the ``(batch,)`` target is now reshaped to match a ``(batch, 1)``
  prediction instead of being broadcast to ``(batch, batch)`` by the loss, and
  :meth:`braindecode.EEGRegressor.fit` now returns ``self``
  (:gh:`1180` by `Arthur031221`_).

- Fix ``repr`` and ``_repr_html_`` of a windowed
  :class:`braindecode.datasets.BaseConcatDataset` built with
  ``lazy_metadata=True``, and of each of its windows datasets, which raised
  ``NotImplementedError`` and ``KeyError``: the summaries indexed the lazy
  metadata by column name and its rows by position, which it does not support
  (:gh:`1529` by `Bruno Aristimunha`_).
- Preserve shared class targets when creating MNE epochs from different event
  annotations, as in sleep staging. MNE event IDs remain unique.
  (:gh:`1174` by `Bruno Aristimunha`_)

- Fix a ``FutureWarning`` raised by MNE >= 1.13 when importing
  :mod:`braindecode` or using models, datasets and augmentations that build
  on the ``standard_1005``/``standard_1020`` montages: MNE renamed these
  montages to ``colin27_1005``/``colin27_1020`` and will remove the legacy
  names in MNE 1.14, so their spelling is now resolved against the installed
  MNE version via :func:`braindecode.util.resolve_montage_name`
  (:gh:`1163` by `Li Qing`_).

- Fix :class:`braindecode.modules.CombinedConv` raising ``RuntimeError: self
  must be a matrix`` when ``in_chans``, ``n_filters_time`` or ``n_filters_spat``
  is 1, which made :class:`braindecode.models.ShallowFBCSPNet` and
  :class:`braindecode.models.Deep4Net` unusable on single-channel data
  (:gh:`1154` by `Julien Gadonneix`_).


- Fix :meth:`braindecode.models.base.EEGModuleMixin.reset_head` leaving the
  saved configuration on the previous head, so a model saved after changing its
  number of outputs could not be loaded back. Eighteen models (BENDR, BIOT,
  CBraMod, EEGDINO, EEGPT, Labram, MetaNeuromotorHand, MVPFormer, REVE,
  STEEGFormer, ZUNA, the three SignalJEPA classifiers and the Interpolated
  BENDR, BIOT, EEGPT and LaBraM wrappers) now record the new ``n_outputs``, and
  BENDR, CBraMod and EEGDINO built as feature extractors now also record that
  they became classifiers, instead of reloading without their trained head.
  Existing head-reset train/eval behavior is unchanged
  (:gh:`1181` by `Raghav Rathi`_).
- Make :func:`braindecode.preprocessing.create_windows_from_events` infer the
  event mapping once for the whole dataset before the recordings are windowed.
  With ``mapping=None`` and ``n_jobs`` above one, every worker numbered the
  event descriptions of its own recording from zero, so the same description
  could receive different integer targets across recordings
  (:gh:`1166` by `Sarthak Tayal`_).

- Make :func:`braindecode.datautil.load_concat_dataset` restore the
  ``targets_from`` and ``last_target_only`` settings of a saved
  :class:`braindecode.datasets.EEGWindowsDataset`. The loader looked the stored
  settings up under the name ``WindowsDataset`` while the windowers record them
  under ``EEGWindowsDataset``, so a dataset windowed with
  ``targets_from="channels"`` came back reading its targets from the metadata
  (:gh:`1166` by `Sarthak Tayal`_).

- Make :meth:`braindecode.datasets.BaseConcatDataset.get_metadata` work on a
  copy of the metadata of each dataset. The description columns were written
  into the metadata frame of the dataset itself, replacing any column sharing a
  name with a description key such as ``target``
  (:gh:`1166` by `Sarthak Tayal`_).

- Make :func:`braindecode.preprocessing.create_windows_from_events` accept a
  ``mapping`` that sends several event descriptions to the same target when the
  windows are stored as :class:`mne.Epochs`, for example to merge sleep stages
  3 and 4. ``mne.Epochs`` rejects an ``event_id`` with repeated values since
  MNE 1.13, so annotations now receive distinct event IDs while their shared
  targets remain in the window metadata
  (:gh:`1166` by `Sarthak Tayal`_).

- :func:`braindecode.datasets.create_from_X_y` and
  :func:`braindecode.datasets.create_from_mne_raw`, whose ``drop_last_window``
  is a required argument, no longer pass it on to the windowers, which made
  every call emit the ``drop_last_window`` ``DeprecationWarning``; windows are
  unchanged. The examples use ``on_last_window``; the
  ``tutorial_create_fixed_window_length`` example, which the gallery does not
  execute, runs to the end (it failed at its ``Pick``, its reject threshold, the
  window unpacking and the target mapping); and the :class:`braindecode.models.EEGNet` deprecation of
  ``final_layer_with_constraint=False`` points to
  ``final_layer_with_constraint=True`` instead of a parameter that does not exist
  (:gh:`1530` by `Bruno Aristimunha`_).
- Fix :class:`braindecode.models.STEEGFormer` on high-density sensor nets whose
  electrodes are numbered rather than named for a 10-20 site (e.g. EGI
  HydroCel ``E1`` ... ``E256``). A channel name outside the montage vocabulary
  used to switch the whole montage to the identity mapping, which is
  meaningless and raised ``chan_pos_idx values must be in [0, 145)`` above 145
  channels. Such channels now take the slot of the nearest 10-05 site from
  their ``chs_info`` position, while named channels keep their own slot. Without
  positions, the identity fallback is kept, and a clear error is raised when it
  cannot fit (:gh:`1185` by `Bruno Aristimunha`_).
- Fix :class:`braindecode.models.EEGMiner` on Intel Gaudi (HPU) and under
  ``torch.jit.trace``: :class:`braindecode.modules.GeneralizedGaussianFilter`
  now clamps its parameters in place under ``torch.no_grad()`` instead of
  reassigning ``.data``, and :func:`braindecode.functional.hilbert_freq`
  computes the complex FFT step in float32 for bfloat16 inputs, so the phase
  features work under bfloat16 autocast (:gh:`1183` by `Bruno Aristimunha`_).
- Fix :class:`braindecode.modules.MaxNormParametrize` failing on Intel Gaudi
  (HPU), which affects every model with a max-norm weight constraint
  (e.g. :class:`braindecode.models.EEGNet`,
  :class:`braindecode.models.ATCNet`). The row rescale is now written out
  instead of calling ``Tensor.renorm``; values and gradients are unchanged
  (:gh:`1184` by `Bruno Aristimunha`_).
- Fix :func:`braindecode.functional.hilbert_freq` with ``forward_fourier=True``
  returning one sample fewer than the input for odd-length signals and
  doubling the Nyquist coefficient for even-length ones. It now matches
  :func:`scipy.signal.hilbert` for both.
  :func:`braindecode.functional.plv_time` on time-domain input uses the
  corrected transform (:gh:`1188` by `Arthur031221`_).

- Fix :class:`braindecode.modules.MaxNormParametrize` producing ``NaN`` outputs
  or gradients for zero or very small float16 rows after :gh:`1184`; the
  norm and scale are computed in float32 for float16/bfloat16 inputs,
  while float64 precision is preserved. Safe denominators prevent invalid
  intermediate gradients, and rows at or below ``max_norm`` are unchanged.
  Empty tensors pass through and a negative ``max_norm`` raises, as
  ``Tensor.renorm`` does (:gh:`1187` by `Bruno Aristimunha`_).
- Keep the channel IDs of :class:`braindecode.models.EEGPT` (``chans_id``) out
  of the state dict. They are rebuilt from ``chs_info``, and a checkpoint that
  still stores them no longer overrides them: the released weights now load on
  any montage and with the default channel projection, where they failed with a
  size mismatch, and a montage with the same channel count no longer silently
  takes the checkpoint's IDs (:gh:`1195` by `Bruno Aristimunha`_).

- Fix :class:`braindecode.models.Labram` so the released weights keep their
  pretrained time embedding at every window length: it now holds the original
  16 absolute time slots (patch ``p`` uses slot ``p``) instead of one slot per
  patch plus one, which matched the released weights only for 15-patch windows.
  Checkpoints saved with the previous layout load with identical outputs, and
  windows longer than 16 patches warn that their extra slots keep their
  initialization (:gh:`1155` by `Bruno Aristimunha`_).

- Fix cropped :class:`braindecode.EEGRegressor` training on a 1-D numpy ``y``
  computing its loss on a ``(batch_size, batch_size)`` broadcast.
  :meth:`braindecode.EEGRegressor.fit` reshapes such a ``y`` to
  ``(n_trials, 1)``, and :class:`braindecode.training.CroppedLoss` squeezed the
  time-averaged prediction to ``(batch_size,)``. It now keeps the output
  dimension when the target is 2-D (:gh:`1198` by `Raghav Rathi`_).

- Fix channel resolution in the channel layer: ``T3`` and ``T7`` stay distinct; a
  misspelt strategy raises with the closest name; coordinate-only channels match a
  target within 15 mm; non-EEG channels raise (or are dropped with
  ``drop_non_eeg=True``); legacy names are copies; ``spline`` is regularised
  (``reg=1e-3``) and a row gain above 2 warns; fewer than four positioned channels
  raise a ``ValueError`` (:gh:`1241` by `Bruno Aristimunha`_).

- :class:`braindecode.models.REVE` resolves an unset ``on_non_divisible`` into a
  separate ``str`` variable, so the mypy pre-commit hook passes again after
  :gh:`1517`; behaviour is unchanged (:gh:`1519` by `Bruno Aristimunha`_).

- Fix :class:`braindecode.models.IFNet` failing to build on Python 3.14 with
  ``TypeError: init_weights_() got multiple values for argument 'weights'``:
  from Python 3.14 on, the ``functools.partial`` holding its reference
  initialization bound the model as its first argument. Outputs are unchanged on
  earlier Python versions (:gh:`1525` by `Bruno Aristimunha`_).


Current 1.8.1 (2026-08-31)
===============================

Enhancements
============

- Add :class:`braindecode.models.VEMG2Pose`,
  :class:`braindecode.models.NeuroPose`, and
  :class:`braindecode.models.SensingDynamics` for dense hand-pose
  regression from surface EMG (:gh:`1132` by `Bruno Aristimunha`_).


Current 1.8.0 (2026-08-31)
===============================

Enhancements
============

- Add a reusable temporal-distributed separable convolution encoder to
  :mod:`braindecode.modules`, and centralize output-head replacement for models using
  :class:`braindecode.models.base.EEGModuleMixin` (:gh:`1145` by `Bruno
  Aristimunha`_)

- Add :meth:`braindecode.datasets.BaseConcatDataset.plot` (every dataset, ``BIDSDataset`` included): show a recording in the
  `eegdash-viewer <https://github.com/eegdash/eegdash-viewer>`_ inside a
  Jupyter cell — serverless (bytes inlined, viewer from CDN), with the
  synchronized hand-pose panel when a ``*_desc-pose.json`` sidecar is present
  (:gh:`1133` by `Bruno Aristimunha`_)

- Add :func:`braindecode.visualization.capture_activations` and
  :func:`braindecode.visualization.run_with_activation_substitution` to read or
  replace a submodule's output during a forward pass
  (:gh:`1138` by `Vandit Shah`_)

- Preserve the recording-local row of each canonical MNE annotation as
  ``i_trial_in_dataset`` in event-window metadata, keeping it aligned with
  targets and annotation extras through event mapping, duration filtering,
  and dropped short trials. Conflicting annotation extras are dropped with a
  warning, while conflicting dataset descriptions are rejected during
  metadata aggregation.
  (:gh:`1130` by `Bruno Aristimunha`_)

- Models with TorchScript-compatible forward paths can now be passed straight
  to :func:`torch.jit.script`, without first being rebuilt as a plain
  :class:`torch.nn.Module`.
  :class:`braindecode.models.base.EEGModuleMixin` hides its signal-related
  properties and the ``mapping`` attribute from TorchScript introspection, so
  scripting reaches ``forward`` instead of failing on the class attributes.
  (:gh:`1115` by `Aditya Singh`_)

- Add a transfer-learning tutorial illustrating the TUAB-to-NMT pathology
  workflow with offline synthetic recordings
  (:gh:`580` by `Mohammad Javad D`_ and `Bruno Aristimunha`_).

API and behavior changes
========================

- Deprecate ``drop_last_window`` in
  :func:`braindecode.preprocessing.create_windows_from_events` and
  :func:`braindecode.preprocessing.create_fixed_length_windows`; it will be
  removed in version 2.0. The keyword-only replacement,
  ``on_last_window``, accepts ``'overlap'`` or ``'drop'``. Explicit legacy
  ``False`` maps to ``'overlap'`` and explicit legacy ``True`` maps to
  ``'drop'``; either legacy spelling emits a ``DeprecationWarning``.
  When no explicit window size or stride is supplied to fixed-length
  windowing, the policy is immaterial and normalizes to the existing single
  full-recording window; this also replaces the internal assertion formerly
  reached by explicit legacy ``True``.
  (:gh:`1058` by `Michele Romani`_)

Requirements
============

- Remove the ``rotary_embedding_torch`` dependency. The rotary frequency
  generation used by :class:`braindecode.models.LUNA` and
  :class:`braindecode.models.ZUNA` is now implemented directly with PyTorch.
  (:gh:`1136` by `Bruno Aristimunha`_)

Bug fixes
==========

- Sample stochastic-depth masks with out-of-place
  :func:`torch.bernoulli` instead of in-place ``Tensor.bernoulli_``. This keeps
  the same per-sample Bernoulli mask and scaling while avoiding lazy
  recipe-cache offset failures on Gaudi accelerators. The
  :func:`braindecode.functional.drop_path` documentation now also correctly
  describes ``drop_prob`` as the probability of dropping a path. By `Bruno
  Aristimunha`_.

- Make :class:`braindecode.models.LUNA` rotary attention portable to
  accelerators that reject concatenations containing empty tensor views, while
  preserving its pretrained-checkpoint parameter keys and numerical behavior.
  Also crop mismatched :class:`braindecode.models.USleep` decoder tensors with
  views instead of allocating index tensors, avoiding unsupported accelerator
  lowering without changing the selected samples. (:gh:`1136` by `Bruno
  Aristimunha`_)

- Fix the docstrings of :class:`braindecode.models.ATCNet`,
  :class:`braindecode.models.AttnSleep`, :class:`braindecode.models.CTNet`,
  :class:`braindecode.models.EEGSimpleConv`, :class:`braindecode.models.IFNet`,
  :class:`braindecode.models.SPARCNet`,
  :class:`braindecode.models.SleepStagerBlanco2020`,
  :class:`braindecode.models.SleepStagerChambon2018` and
  :class:`braindecode.models.TIDNet`, which documented parameters their
  constructors do not accept, either because the parameter was renamed
  (``bn_size`` is ``bottleneck_size``, ``resampling`` is ``resampling_freq``,
  ``att_dropout`` is ``att_drop_prob``) or because it was a deprecated alias
  that has since been removed (``n_classes``, ``n_channels``, ``in_chans``,
  ``input_size_s``, ``input_window_samples``). Following those docstrings
  raised ``TypeError``. It also corrects stale defaults and types in
  :class:`braindecode.models.CTNet`,
  :class:`braindecode.models.EEGSimpleConv`, :class:`braindecode.models.IFNet`,
  and :class:`braindecode.models.SleepStagerBlanco2020` (:gh:`1116` by `Aditya
  Singh`_).

- Honor the configurable activation in the adaptive feature recalibration block
  of :class:`braindecode.models.AttnSleep`, and report the ``d_model`` required
  by a non-reference window instead of failing inside layer normalization. The
  derived source now also carries the complete upstream MIT notice
  (:gh:`1119` by `Sarthak Tayal`_).

- Make :class:`braindecode.datasets.SleepPhysionet` wake cropping retain the complete
  final sleep annotation without including an extra endpoint sample (:gh:`612` by
  `John Muradeli`_).

- Fix :func:`braindecode.training.mixup_criterion` treating a plain target
  tensor of three elements as a mixup ``(y_a, y_b, lam)`` triple. The branch
  was selected on ``len(target) == 3``, which is also true for the targets of
  any batch holding three windows, so a validation batch or a last partial
  batch of that size failed with ``Expected input batch_size (3) to match
  target batch_size (0)``. The mixup branch is now selected on the container
  type. (:gh:`1122` by `Sarthak Tayal`_)

- Keep the mixing coefficient of :class:`braindecode.augmentation.Mixup` on the
  dtype of the batch. With ``beta_per_sample=True`` it came straight from numpy
  as ``float64``, which upcast the loss returned by
  :func:`braindecode.training.mixup_criterion` to ``float64`` while the model
  stayed in ``float32``. (:gh:`1122` by `Sarthak Tayal`_)

- Let :class:`braindecode.augmentation.AugmentedDataLoader` used with
  ``n_augmentation`` greater than zero carry the targets of a transform that
  mixes them. Batches were concatenated as plain tensors, so combining that
  option with :class:`braindecode.augmentation.Mixup` raised ``expected Tensor
  as element 1 in argument 0, but got tuple``. The triple parts are now
  concatenated one by one and the clean originals get a mixing coefficient of
  one. (:gh:`1122` by `Sarthak Tayal`_)

- Let :class:`braindecode.EEGClassifier` and :class:`braindecode.EEGRegressor`
  train with a transform that mixes targets. The loader wrapper cast every
  target with ``y.type(...)``, so a batch carrying the ``(y_a, y_b, lam)``
  triple of :class:`braindecode.augmentation.Mixup` stopped the fit with
  ``'tuple' object has no attribute 'type'`` before the first batch was seen.
  The triple parts now follow the same classification/regression dtype contract
  as a plain target. (:gh:`1122` by `Sarthak Tayal`_).

- Keep :class:`braindecode.preprocessing.EEGPrep` compatible with EEGPrep 0.3,
  which no longer exposes the ``eegprep.utils`` namespace used for sampling-rate
  validation (:gh:`1123` by `Bruno Aristimunha`_).
- Write strict JSON in Hub dataset stores while preserving NaNs in numeric MNE
  ``Info`` sequences. Unsupported scalar NaNs and infinities are rejected
  before store creation, and preprocessing kwargs are stored as native strict
  JSON while legacy string values remain readable (:gh:`1128` by `Azra Bano`_).

- Leave recordings shorter than ``n_windows`` out of the draw in
  :class:`braindecode.samplers.BalancedSequenceSampler` instead of failing on
  them. Such a recording holds no valid sequence start, which made the sampling
  range empty and raised ``ValueError: high <= 0`` on the first sequence that
  landed there. :class:`braindecode.samplers.SequenceSampler` already skips
  those recordings. A clear error now names the longest recording when none of
  them can hold a sequence (:gh:`1125` by `Sarthak Tayal`_).

- Keep ``file_ids`` of :class:`braindecode.samplers.SequenceSampler` integer.
  The ids were built from untyped lists, so an empty list coming from a
  recording too short for a sequence turned the concatenated array into
  ``float64``, against the documented dtype and unusable as an index
  (:gh:`1125` by `Sarthak Tayal`_).

- Document the ``randomize`` parameter of
  :class:`braindecode.samplers.SequenceSampler` under its own name. The
  docstring described it as ``random``, which no signature accepts
  (:gh:`1125` by `Sarthak Tayal`_).

Code health
============

- None yet


Current 1.7.0 (2026-08-01)
===============================

Enhancements
============

- Add :class:`braindecode.models.ZUNA`, a position-aware EEG foundation model
  from Warner et al. (2026), ported from the public ``Zyphra/ZUNA1.1`` encoder
  with a Braindecode classification head, shared patch tokenization, and
  construction-time spatial positions compatible with TorchScript and
  ``torch.compile`` (:gh:`1020` by `Jon Huml`_)

- Add :data:`braindecode.models.util.interpolated_models_dict`, a dedicated
  registry for the interpolated (channel-adapting) models, keeping them separate
  from :data:`braindecode.models.util.models_dict` (:gh:`1093` by `Bruno Aristimunha`_)

API and behavior changes
========================

- The ``stride_factor`` parameter of :class:`braindecode.models.FBLightConvNet`
  is deprecated and will be removed in a future release. The model never read
  it, its temporal segmentation is set by ``win_len``, and the reference
  implementation has no such parameter. Passing it now emits a
  ``DeprecationWarning`` and keeps being ignored. By `Sarthak Tayal`_.

- Interpolated models (e.g. ``InterpolatedBIOT``, ``InterpolatedLaBraM``) are no
  longer included in :data:`braindecode.models.util.models_dict`; they now live
  in the separate :data:`braindecode.models.util.interpolated_models_dict`
  registry. They remain fully usable and resolvable by name in the skorch
  wrappers and pydantic configs (:gh:`1093` by `Bruno Aristimunha`_)

Requirements
============

- None yet

Bug fixes
==========

- Fix :meth:`braindecode.EEGClassifier.predict_trials`,
  :meth:`braindecode.EEGRegressor.predict_trials` and
  :class:`braindecode.training.scoring.CroppedTrialEpochScoring` on the training
  set raising ``AttributeError`` or ``TypeError`` when the module was passed as a
  model name or as an uninstantiated class. Those paths read the ``module``
  constructor argument instead of the initialized ``module_`` attribute, so they
  only worked when an already instantiated module was passed, which the
  documentation discourages. By `Sarthak Tayal`_.

- Raise a clear ``ValueError`` in :class:`braindecode.models.FBLightConvNet`
  when ``n_times`` is shorter than ``win_len``. The temporal attention kernel
  is sized as ``n_times // win_len``, so a short window produced an empty
  kernel and the constructor died with a ``ZeroDivisionError`` coming from the
  weight initialisation. The docstring now also documents ``win_len`` and
  reports the correct ``n_bands`` default of 9. By `Sarthak Tayal`_.

- Use ``nn.Dropout1d`` instead of ``nn.Dropout2d`` for the channel-wise dropout
  inside :class:`braindecode.models.BDTCN`, ``braindecode.models.TCN`` and
  :class:`braindecode.models.BENDR`. Those layers receive
  ``(batch, channels, times)`` activations, which ``nn.Dropout2d`` only handles
  through a deprecated fallback that warns on every forward pass and is
  scheduled to be reinterpreted as unbatched input, masking batch items rather
  than channels. The masking behaviour is unchanged. By `Sarthak Tayal`_.

- Clarify that :func:`braindecode.training.scoring.predict_trials`,
  :meth:`braindecode.EEGClassifier.predict_trials`, and
  :meth:`braindecode.EEGRegressor.predict_trials` return ground-truth dataset
  targets alongside predictions. By `Sarthak Tayal`_.

- Make :class:`braindecode.models.EEGMiner` compatible with TorchScript across
  magnitude, correlation, and phase-locking-value feature modes by replacing
  runtime callable dispatch with a scriptable feature module. (:gh:`1101` by
  `Sarthak Tayal`_)

- Make the :class:`braindecode.models.REVE` position bank robust on offline /
  limited-network nodes: it is now cached in the writable MNE data directory
  (resolved via the ``REVE_POSITIONS_PATH`` config key, defaulting under
  ``~/mne_data``) instead of the package folder, so a prefetched
  ``reve_positions.json`` there is used without any download (:gh:`1098` by
  `Bruno Aristimunha`_)

Code health
============

- None yet


Current 1.6.1 (2026-07-01)
===============================

Enhancements
============

- Pin the ``%pip install braindecode`` cell in generated notebooks to the
  version used to build them (``braindecode==X.Y.Z`` for stable releases,
  ``git+https://github.com/braindecode/braindecode.git`` for dev builds),
  so notebooks can be reproduced with a matching installation.
  (:gh:`1080` by `Fashad Ahmed`_)
- Add :func:`braindecode.functional.sinusoidal_positional_encoding`, a shared
  sine/cosine positional-encoding primitive (handling odd dimensions), and reuse
  it in :class:`braindecode.models.BIOT`, :class:`braindecode.models.MEDFormer`,
  and :class:`braindecode.models.STEEGFormer` instead of re-deriving the table in
  each. Encodings are bit-identical, so model behavior is unchanged. Also add
  :class:`braindecode.modules.GatedLinearUnit`, a configurable GLU-family gate
  (GEGLU with the default ``nn.GELU``, SwiGLU with ``nn.SiLU``; ``torch.nn.GLU``
  is hard-wired to the sigmoid) for building gated transformer feed-forwards.
  (:gh:`1078` by `Bruno Aristimunha`_)
- Add :class:`braindecode.models.DANCE`, an event detection-and-classification
  model (CNN encoder + Perceiver bottleneck + DETR-style decoder) that detects a
  *set* of ``(start, end, class)`` events from long, unaligned EEG windows, with a
  :class:`braindecode.training.DanceLoss` criterion, an ``f1_event`` detection
  metric, and a runnable tutorial. The re-implemented spatial merger /
  Perceiver / conv stack are numerically parity-verified against the upstream
  reference. (:gh:`1075` by `Bruno Aristimunha`_)
- Add an optional spatial Fourier :class:`braindecode.modules.ChannelMerger`
  (with :class:`braindecode.modules.FourierEmb`) to
  :class:`braindecode.models.BrainModule` via ``use_merger=True``, implementing
  the montage-agnostic spatial attention its docstring described. Also fixes a
  latent crash for non-integer ``dilation_growth`` and sizes the channel
  accounting in forward order so ``subject_layers``/STFT combinations work.
  Default-off, so existing behavior is unchanged. (:gh:`1076` by `Bruno Aristimunha`_)
- Add opt-in electrode positions in the batch via
  :meth:`braindecode.datasets.BaseConcatDataset.set_return_ch_pos` and a cached
  ``ch_pos`` accessor on windowed datasets, plus
  :func:`braindecode.datasets.pad_channels_collate` to make collections with
  **heterogeneous montages** (different channel sets) batchable. Positions and a
  channel mask are routed into the model's ``forward`` under
  :class:`braindecode.EEGClassifier`. Default-off, so the ``(X, y, crop_inds)``
  contract is unchanged. (:gh:`1066` by `Bruno Aristimunha`_)
- Add a ``revision`` keyword argument to
  :meth:`braindecode.datasets.BaseConcatDataset.pull_from_hub` so callers can
  pin dataset downloads to a specific branch, tag, or commit on the Hugging
  Face Hub.
- Clarify the model summary table's ``Type`` column by using ``Prediction`` for
  supervised heads instead of describing them as classification-only.
  By `Sarthak Tayal`_.
- Add a ``Modality`` column (EEG, MEG, sEMG, ...) to the model summary table so
  models can be filtered by the bio-signal they target, and validate it against a
  controlled vocabulary. By `Bhargav Kowshik`_.
- Add :class:`braindecode.models.InterpolatedEEGPT`, a channel-interpolation
  variant of :class:`braindecode.models.EEGPT` built with
  :func:`~braindecode.models.interpolated.InterpolatedModel`.
  By `Pierre Guetschel`_.
- Add :class:`braindecode.models.EEGDINO`, the EEG-DINO self-distillation
  foundation model (Small/Medium/Large) with pretrained S/M weights. By `Bruno Aristimunha`_.
- Add :class:`braindecode.models.MVPFormer`, the multi-variate parallel
  attention (MVPA) foundation model for heterogeneous multi-variate iEEG, with
  a db4-wavelet signal encoder computed from first principles (no new
  dependency). By `Bruno Aristimunha`_.
- Add :class:`braindecode.models.STEEGFormer`, a ViT-based EEG foundation
  model pre-trained with a masked-autoencoder objective, from Yang et al.
  (ICLR 2026). By `Adam Mounir`_.
- Add separate EEGNet and TCN dropout rates to
  :class:`braindecode.models.EEGTCNet` via the new ``drop_prob_eeg`` and
  ``drop_prob_tcn`` arguments, enabling the source/paper configuration
  (``p_eeg=0.2``, ``p_tcn=0.3``). Both default to ``drop_prob``, so existing
  behavior is unchanged. (:gh:`1060` by `Bruno Aristimunha`_)
- Add an opt-in ``conv_max_norm_const`` argument and a
  :meth:`~braindecode.models.ATCNet.source_optimizer_param_groups` helper to
  :class:`braindecode.models.ATCNet`, exposing the official implementation's
  convolution/TCN max-norm constraint (``0.6``) and ``L2`` weight-decay groups
  (conv/TCN ``0.009``, dense ``0.5``). Defaults preserve current behavior.
  (:gh:`1061` by `Bruno Aristimunha`_)
- Add causal forward filtering support to
  :class:`braindecode.modules.FilterBankLayer` for IIR and FIR filter banks via
  ``phase="forward"``/``phase="causal"``. Existing zero-phase filtering remains
  the default. By `Bruno Aristimunha`_.
- Add :class:`braindecode.models.TCFormer`, the Temporal Convolutional
  Transformer for EEG motor-imagery decoding: a multi-kernel CNN front-end, a
  grouped-query attention Transformer with rotary positional embeddings, and a
  grouped temporal convolutional network head. (:gh:`1065` by `Bruno
  Aristimunha`_)
- Add a ``return_features`` option to :class:`braindecode.models.FBMSNet`: when
  enabled, ``forward()`` returns ``(logits, features)`` where ``features`` is
  the flattened pre-classifier vector (shape ``(batch, out_channels_spatial *
  stride_factor)``), enabling center-loss training without subclassing.
  (:gh:`1083` by `Bruno Aristimunha`_)
- Add an ``n_augmentation`` argument to
  :class:`braindecode.augmentation.AugmentedDataLoader` for fixed set-expansion:
  each batch keeps its clean originals and appends ``n_augmentation``
  independently transformed copies (e.g. the EEG-Inception 6x training set with
  ``n_augmentation=5``); the default ``0`` preserves the current in-place
  behavior. The collate is now a picklable callable, so the loader supports
  ``num_workers > 0``, and several augmentation transforms were vectorized for
  speed. (:gh:`1070` by `Bruno Aristimunha`_)

API and behavior changes
========================

- Removed the deprecated aliases that were scheduled for removal after their
  deprecation in v1.2/v1.3: ``EEGNetv4`` (use
  :class:`braindecode.models.EEGNet`), ``SleepStagerEldele2021`` (use
  :class:`braindecode.models.AttnSleep`), ``TSceptionV1`` (use
  :class:`braindecode.models.TSception`), and ``BNCI2014001`` (use
  :class:`braindecode.datasets.BNCI2014_001`). (:gh:`1045` by `Bhargav Kowshik`_)
- :class:`braindecode.models.EEGTCNet` now inserts a
  :class:`~torch.nn.BatchNorm1d` after each TCN convolution (and uses a bias in
  the residual downsample), matching the original Keras implementation. This
  closes a documented replicability gap but changes the default architecture and
  parameter count; pass ``tcn_batch_norm=False`` to recover the previous
  behavior (e.g. to load checkpoints trained before this change). By
  `Bruno Aristimunha`_.
- Change the default ``proto_cpt_std`` of :class:`braindecode.models.SSTDPN`
  from ``0.01`` to ``1.0``, matching the source ``torch.randn`` initialization
  of the intra-class compactness prototypes. By `Bruno Aristimunha`_.

Requirements
============

- Cap the test dependency to ``pytest<9.1`` in the ``tests`` extra. ``pytest``
  9.1.0 changed the ``IdMaker`` constructor signature, which breaks
  ``pytest_cases`` 3.10.1 and makes the whole test suite crash at collection
  time. The cap can be lifted once ``pytest_cases`` supports ``pytest>=9.1``.
  By `Adam Mounir`_.

Bug fixes
==========

- Fix :class:`braindecode.models.SSTDPN` renormalizing ``proto_sep`` along the
  wrong axis: the inter-class separation prototypes are now constrained per
  class-row (``dim=0``) as in the paper/source (``||s_i|| <= S``), instead of
  across classes (``dim=1``). (:gh:`1059` by `Bruno Aristimunha`_)

- Fix :class:`~braindecode.models.ContraWR`,
  :class:`~braindecode.models.DeepSleepNet`, and
  :class:`~braindecode.models.EEGMiner` raising a confusing
  :class:`ValueError` on ``batch_size=1`` forward passes in train mode due to
  :class:`~torch.nn.BatchNorm1d` (and its 2D/3D variants) requiring more than
  one sample per channel during training.  The affected BatchNorm layers now
  use running statistics when ``batch_size == 1`` in train mode.
  By `Bruno Aristimunha`_.

- Fix the auto-generated standalone-function preprocessors
  (:class:`braindecode.preprocessing.ComputeCurrentSourceDensity`,
  :class:`braindecode.preprocessing.SetBipolarReference`, and
  :class:`braindecode.preprocessing.OversampledTemporalProjection`) passing the
  function name as a string instead of the callable, so they failed to apply.
  These functions return the modified instance and are now wrapped as callables.
  Standalone functions that return auxiliary data (e.g. annotations or bad
  channels) are intentionally left on the existing path for now. (:gh:`885` by
  `Yiheng Li`_)

- Fix :class:`braindecode.preprocessing.AnnotateAmplitude`,
  :class:`braindecode.preprocessing.AnnotateNan`,
  :class:`braindecode.preprocessing.AnnotateBreak`,
  :class:`braindecode.preprocessing.AnnotateMovement`,
  :class:`braindecode.preprocessing.AnnotateMuscleZscore`,
  :class:`braindecode.preprocessing.FindBadChannelsLof`, and
  :class:`braindecode.preprocessing.ComputeBridgedElectrodes` failing at
  apply-time because the underlying MNE functions return auxiliary data (annotations
  or bad-channel lists) rather than the modified recording.  Each preprocessor
  now stores a wrapper callable that applies the returned side effects
  (``raw.set_annotations`` / ``raw.info['bads']``) and returns the recording.
  (:gh:`1055` by `Bruno Aristimunha`_)
- Fix incorrect import path in CONTRIBUTING.md by `Yiheng Li`_

- Fix the broken EEGNeX quickstart snippet on the documentation landing page,
  which kept non-EEG channels (including the STIM trigger), hardcoded a
  mismatched ``n_times``, and failed at the default stratified validation split
  with ``y=None``; it now restricts to EEG channels and lets
  :class:`~braindecode.EEGClassifier` infer the signal dimensions from the data.
  By `Bhargav Kowshik`_

- Fix :class:`~braindecode.EEGClassifier` and
  :class:`~braindecode.EEGRegressor` silently skipping all training when the
  training set is smaller than ``batch_size`` (with the default
  ``iterator_train__drop_last=True``). Previously every batch was dropped and
  the model was left untrained without any message; a :class:`UserWarning` is
  now raised telling the user to lower ``batch_size`` or set
  ``iterator_train__drop_last=False``.
  (:gh:`1053` by `Bhargav Kowshik`_)

- Fix :class:`braindecode.modules.FilterBankLayer` producing ``NaN`` in
  ``float32``: the IIR path downcast the float64 filter coefficients to the
  input dtype before :func:`~torchaudio.functional.filtfilt`, so band-pass banks
  with poles near the unit circle (e.g. the Chebyshev-II banks used by
  :class:`~braindecode.models.FBMSNet` and :class:`~braindecode.models.FBCNet`)
  diverged. The recursion now runs in ``float64`` and is cast back.
  (:gh:`1067` by `Bruno Aristimunha`_)

- Fix :class:`braindecode.models.EEGITNet` diverging from the reference
  implementation: the inception spatial depthwise convolutions and the final
  dense layer now carry the authors' max-norm constraints (``1.0`` and
  ``0.25``), and the dimensionality-reduction convolution uses ``14`` filters
  instead of ``28``. (:gh:`1068` by `Bruno Aristimunha`_)

- Fix :class:`braindecode.models.MSVTNet` dropping the main classification head
  when ``return_features=True`` (it returned only the branch predictions, making
  the paper's joint deep-supervision loss unreproducible). It now returns
  ``(main_logits, stacked_branch_logits)``, matching the source.
  (:gh:`1069` by `Bruno Aristimunha`_)

- Fix the multi-scale spatial convolutions in :class:`braindecode.models.EEGSym`
  being dense (``groups=1``) with a bias: the authors' ``unit_dconv`` uses
  grouped/depthwise convolutions without bias, so they now use
  ``groups=out_channels`` and ``bias=False``. (:gh:`1071` by `Bruno Aristimunha`_)

- Align :class:`braindecode.models.EEGSym` with the reference implementation:
  use the authors' even temporal kernels with ``padding="same"``, ascending
  scale order, residual filter progression, residual projection blocks, dense
  single-scale spatial convolutions, channel-merging groups, Keras batch
  normalization settings, and default ``spatial_resnet_repetitions=1``.
  (:gh:`1088` by `Bruno Aristimunha`_)

Code health
============

- Silence the new "training set smaller than ``batch_size``" warning
  (:gh:`1053`) in the ``test_eegneuralnet`` signal-argument tests, which
  intentionally fit tiny mock data to check argument propagation rather than
  to train. Keeps the warning meaningful by not emitting it on every CI run.
  (:gh:`1056` by `Adam Mounir`_)

- Install CPU-only PyTorch wheels in the ``tests`` and ``docs`` CI
  workflows via ``UV_TORCH_BACKEND=cpu``. GitHub runners have no GPU, so
  the default CUDA build pulled ~1.8 GiB of unused ``nvidia-*`` wheels and
  contributed to a disk-exhaustion crash. (:gh:`1054` by `Bhargav Kowshik`_)

- Add a monthly scheduled workflow that cuts a stable PyPI release on
  the 1st of every month, complementing the existing per-push ``.devN``
  pipeline. (:gh:`1030` by `Bruno Aristimunha`_)

- Make the monthly release workflow push only the release tag and open a
  pull request for the version bump, so it never needs to push to the
  protected ``master`` branch. (:gh:`1031` by `Bruno Aristimunha`_)


Current 1.5.1 (stable)
===============================

Enhancements
============

- Add :class:`braindecode.augmentation.BandRotation` and
  :func:`braindecode.augmentation.functional.band_rotation`: per-band
  circular roll along the channel axis plus inter-band temporal jitter,
  for surface-EMG inputs shaped ``(B, num_bands * electrodes_per_band, T)``.
  Models small wristband rotation between sessions and relative timing
  noise between two arms, from the emg2qwerty paper (Sivakumar et al.,
  NeurIPS 2024). (:gh:`1013` by `Bruno Aristimunha`_)

- Build SpecAugment (Park et al., Interspeech 2019) into
  :class:`braindecode.models.EMG2QwertyNet` as a parameter-free submodule
  gated by a new ``spec_augment`` constructor flag (default ``False``).
  When enabled, applies up to ``n_time_masks`` × ``time_mask_param``
  time bands and ``n_freq_masks`` × ``freq_mask_param`` frequency bands
  on the log-spectrogram during ``train()`` only, with masks sampled
  IID per ``(sample × band × electrode)`` triple — same recipe as the
  upstream ``emg2qwerty.transforms.SpecAugment`` dataset transform. The
  mask fill value stays a 0-D on-device tensor (``spec.mean()``) so the
  forward pass adds no host round-trip on GPU. Also adds a
  ``return_features`` runtime flag to
  :meth:`braindecode.models.EMG2QwertyNet.forward` (returns
  ``{"features": (B, T_out, num_features), "cls_token": None}``,
  BIOT / signal-JEPA convention) and a matching ``return_feature``
  constructor flag (returns ``(emissions, features)`` tuple, BIOT-style
  legacy path) so downstream wrappers — such as neuroai's
  ``DownstreamWrapperModel`` — can pick up the encoder representation
  via ``model_output_key="features"`` (dict) or ``model_output_key=1``
  (tuple) without changes to their call site. (:gh:`1015` by
  `Bruno Aristimunha`_)

API and behavior changes
========================

- Restore the per-batch ``ch_names`` keyword argument on
  :meth:`braindecode.models.Labram.forward` that was removed in 1.5.0
  (:gh:`993`). ``ch_names`` is now keyword-only and, when provided,
  case-insensitively matches each name to
  :data:`braindecode.models.labram.LABRAM_CHANNEL_ORDER` and indexes into
  the canonical position-embedding bank, so callers can forward an
  arbitrary subset of canonical channels without going through
  :class:`braindecode.models.InterpolatedLaBraM`. The strict ``ValueError``
  raised in 1.5.0 when ``chs_info`` did not match
  ``LABRAM_CHANNEL_ORDER`` is downgraded to a ``UserWarning`` so that
  downstream wrappers (e.g. neuroai's ``_LabramChannelWrapper``) can
  build the inner :class:`braindecode.models.Labram` with their union
  channel set and resolve the subset per batch via ``ch_names``.

Bug fixes
==========

- Fix :class:`braindecode.augmentation.AmplitudeScale` crashing on the
  default ``random_state=None`` and on the ``numpy.random.RandomState``
  instance that :class:`braindecode.augmentation.Transform` passes in via
  ``self.rng``. The previous ``torch.Generator().manual_seed(...)`` path
  was incompatible with both; the implementation now routes through
  ``check_random_state`` like the rest of the augmentation module.
  (:gh:`1021` by `Sarthak Tayal`_)
- Fix 404 author link for `Jonathan Dan`_ in the changelog
  (:gh:`1022`)


Current 1.5.0 (stable)
===============================

Enhancements
============

- Add :meth:`braindecode.datasets.BaseConcatDataset.set_target` to swap
  any per-window metadata column or per-record description field
  (e.g. a BIDS entity, a participants.tsv extra) into the dataset's
  target ``y`` in one call, replacing the manual
  ``for ds in concat.datasets: ds.metadata.loc[:, 'target'] = ...; ds.y = ...``
  loop. Dispatches on the subdataset type: writes
  ``metadata['target']`` / ``ds.y`` for windowed records, and points
  ``target_name`` at the chosen description field for raw records.
  By `Bruno Aristimunha`_.

- Redesign the documentation landing page (``docs/index.rst``) in a
  pyhealth.dev-style layout: animated brain → EEG → net hero, fact strip
  highlighting MOABB / EEGDash interoperability, interactive model-zoo
  browser sourced from ``braindecode/models/summary.csv``, Hugging Face
  Hub integration row, and a tutorial-thumbnail carousel. Adds
  ``sphinxext-opengraph`` to docs extras and a ``SoftwareApplication``
  JSON-LD block. (:gh:`1007` by `Bruno Aristimunha`_)
- Tutorials now train for a few epochs then load pretrained weights from
  Hugging Face Hub to show full training curves and metrics. All 9 tutorial
  checkpoints published to ``huggingface.co/braindecode/``. The offline
  training script used to produce the checkpoints is available as a gist:
  https://gist.github.com/bruAristimunha/27d74c8410fe9d0db258a03f42efa7c6.
  (:gh:`985` by `Bruno Aristimunha`_)
- Use ``F.scaled_dot_product_attention`` in :class:`braindecode.modules.MultiHeadAttention`,
  enabling optimized attention kernels (flash-attention on CUDA,
  memory-efficient backends on other devices).
  By `Léo Burgund`_ and `Bruno Aristimunha`_.
  (:gh:`902`)
- Add experimental channel interpolation feature: new
  :class:`braindecode.modules.ChannelInterpolationLayer` plus the
  :func:`braindecode.models.InterpolatedModel` class factory project arbitrary
  user channel sets to a model's canonical set via an MNE-backed (frozen by
  default) interpolation matrix. Ship pre-built variants
  :class:`braindecode.models.InterpolatedLaBraM`,
  :class:`braindecode.models.InterpolatedSignalJEPA`, and
  :class:`braindecode.models.InterpolatedBIOT` for the corresponding
  pre-trained models. (:gh:`993` by `Pierre Guetschel`_)
- Add a tutorial walking through the experimental ``Interpolated*`` family
  (:ref:`channel-interpolation-tutorial`): failure mode of the vanilla
  backbones on non-canonical channel sets, one-line fix via
  :class:`braindecode.models.InterpolatedLaBraM` /
  :class:`braindecode.models.InterpolatedBIOT` /
  :class:`braindecode.models.InterpolatedSignalJEPA`, side-by-side
  visualisation of the ``name_match`` vs ``always`` interpolation matrices,
  and the ``trainable=True`` flag. (:gh:`994` by `Pierre Guetschel`_)
- Mark deterministic index buffers (:class:`braindecode.models.BIOT` encoder's
  ``index`` and :class:`braindecode.models.REVE`'s position ``embedding`` bank)
  as non-persistent. They are rebuilt from ``__init__`` arguments on every
  instantiation, so keeping them in ``state_dict`` only bloated checkpoints and
  caused spurious mismatches when ``n_chans`` (or the position-bank config)
  differed between save and load. (:gh:`993` by `Pierre Guetschel`_)
- Add :mod:`braindecode.visualization` interpretability utilities.
  Install ``braindecode[viz]`` for the Captum-based time-domain methods,
  including :func:`~braindecode.visualization.saliency`,
  :func:`~braindecode.visualization.input_x_gradient`,
  :func:`~braindecode.visualization.integrated_gradients` and
  :func:`~braindecode.visualization.layer_grad_cam`.
  :func:`~braindecode.visualization.project_to_topomap` uses SciPy
  interpolation on electrode coordinates obtained from MNE.
  :func:`~braindecode.visualization.compute_metrics` compares attribution
  maps. The :ref:`interpretability-tutorial` demonstrates these utilities.
- Add :class:`braindecode.models.MetaNeuromotorHand`, a port of the
  handwriting decoder from Meta / CTRL-labs' generic neuromotor interface
  (Kaifosh, Reardon et al., Nature 2025). The model takes raw 16-channel
  surface EMG from the wristband at 2 kHz and produces per-token scores
  for CTC decoding of handwritten text. The pipeline is a fixed
  multivariate power frequency (MPF) featurizer (channel-wise STFT,
  cross-spectral density, frequency-band averaging, and SPD matrix
  logarithm) followed by a circular rotation-invariant MLP and a
  15-block causal conformer encoder. Meta's pretrained checkpoint loads
  directly via ``load_state_dict`` (after stripping the ``network.``
  prefix); the port is bit-exact to the upstream reference
  implementation on real sEMG. Distributed under CC BY-NC 4.0 to match
  the upstream repository; see the class docstring for the license
  warning and the pretrained-checkpoint loading recipe.
  By `Bruno Aristimunha`_.
- Add :class:`braindecode.models.EMG2QwertyNet`, a port of the
  TDS-Conv-CTC touch-typing decoder from
  ``facebookresearch/emg2qwerty`` (Sivakumar et al., NeurIPS 2024). The
  model takes raw 32-channel surface EMG (two 16-electrode wristbands at
  2 kHz) and emits per-frame scores over a 99-class typing
  vocabulary (98 keys + CTC blank); pass ``log_softmax=True`` to get
  log-probabilities directly consumable by :class:`~torch.nn.CTCLoss`. The pipeline is a parameter-free
  log-spectrogram front-end, per-electrode-per-band BatchNorm, a
  circular rotation-invariant MLP (one per band), and a stack of
  Time-Depth-Separable convolutional blocks (Hannun et al., 2019) without
  temporal padding. The encoder ``nn.Sequential`` mirrors upstream's
  ``TDSConvCTCModule.model`` indices for parameter-bearing children, so
  upstream emg2qwerty checkpoints load directly via ``load_state_dict``
  (after stripping the PyTorch-Lightning ``network.`` prefix); the
  class-level :attr:`~braindecode.models.EMG2QwertyNet.mapping` only
  remaps the head from ``model.4.{weight,bias}`` to
  ``final_layer.{weight,bias}``. Distributed under CC BY-NC 4.0 to
  match the upstream repository; see the class docstring for the
  license warning and the pretrained-checkpoint loading recipe.
  By `Bruno Aristimunha`_.

API and behavior changes
========================

- :class:`braindecode.modules.MultiHeadAttention` now follows PyTorch's SDPA mask
  convention: boolean masks use ``True`` to **ignore** a position (previously
  ``True`` meant keep). The scaling factor is now ``1/sqrt(head_dim)`` instead of
  ``1/sqrt(emb_size)``. (:gh:`902`)
- :class:`braindecode.models.BENDR`: remove the ``n_chans_pretrained`` /
  ``chan_proj_max_norm`` parameters and the ``channel_projection`` layer; hard-code
  the 20 pre-training channels as ``_BENDR_TARGET_CHS_TUPLES``. The official
  ``braindecode/braindecode-bendr`` checkpoint has been re-uploaded flat so
  ``from_pretrained`` now loads its 99 weights (previously 0 of 99 matched
  silently). Also ships :class:`braindecode.models.InterpolatedBENDR`, the
  :func:`~braindecode.models.InterpolatedModel` wrapper that accepts arbitrary
  user ``chs_info`` and projects to the canonical 20 BENDR channels (the
  ``SCALE`` target has no physical position, so its interpolation row is a
  spatial spline of the user's EEG — not the dn3 amplitude statistic).
  (:gh:`992` by `Pierre Guetschel`_)
- :class:`braindecode.models.Labram` now requires ``chs_info`` to match
  ``LABRAM_CHANNEL_ORDER`` exactly (128 channels, canonical order). The
  ``on_unknown_chs`` parameter and the forward-time ``ch_names`` argument are
  removed. Users with arbitrary channel sets should migrate to
  :class:`braindecode.models.InterpolatedLaBraM`. (:gh:`993`
  by `Pierre Guetschel`_)

Bug fixes
==========

- Fix :class:`braindecode.models.SyncNet` swapped parameter initialization where
  ``phi_ini`` (phase shift) was using ``beta_init_values`` and ``beta`` (decay) was
  using ``phase_init_values``, replaced incorrect ``.view()`` reshape with ``.permute()``
  for proper conv2d filter weight layout, and fixed duplicate default values in docstring
  (by `Sarthak Tayal`_)
- Fix :class:`braindecode.models.AttentionBaseNet` redundant
  ``super().__init__()`` call that ran the parent ``nn.Module.__init__`` twice
  (by `Sarthak Tayal`_)
- Fix incomplete author email in :class:`braindecode.models.TSception` header
  (by `Sarthak Tayal`_)
- Fix a time-of-check-time-of-use race in
  :func:`braindecode.datasets.base._zarr_to_memmap` that caused
  concurrent workers to repeatedly ``rename``-replace the published
  ``.npy`` cache, producing wasted I/O on local filesystems and
  ``.nfsXXXX`` silly-rename files plus ``SIGBUS`` crashes on NFSv3.
  The published file is now created exactly once via ``os.link`` and
  is never replaced, making the cache safe under arbitrary
  concurrent access on local POSIX, NFSv3, Lustre and SMB
  (:gh:`986` by `Pierre Guetschel`_)
- Register :class:`braindecode.models.BIOT` encoder ``index`` as a non-trainable
  buffer instead of a parameter (``torch.long``), so it is treated as module
  state rather than trainable weights (:gh:`988` by `Pierre Guetschel`_)
- Fix ``TypeError: type 'Any' is not subscriptable`` when importing
  ``braindecode.models.config`` without ``numpydantic`` installed on
  Python 3.12+ (:gh:`871` by `Sarthak Tayal`_)
- Fix :func:`braindecode.preprocessing.create_fixed_length_windows` crashing
  when only ``window_size_samples`` is provided without ``window_stride_samples``,
  stride now defaults to window size as documented
  (:gh:`990` by `Sarthak Tayal`_)
- Add ``channel_embedding`` parameter to :class:`braindecode.models.SignalJEPA` and
  :class:`braindecode.models.SignalJEPA_Contextual` to load pre-trained channel
  embedding weights when fine-tuning on a subset of the pre-training channels.
  Two new HuggingFace checkpoints are published: ``braindecode/signal-jepa`` and
  ``braindecode/signal-jepa_without-chans`` (:gh:`991` by `Pierre Guetschel`_)
- Bump ``openneuro-py`` to ``>=2026.4.0`` so the docs build picks up upstream
  PR ``#308`` (``DatasetFile.key`` → ``id``). The previous ``<2026.4`` pin
  (:gh:`1000`) avoided a libc double-free seen with newer releases but broke
  ``examples/datasets_io/plot_bids_dataset_example.py`` against the live
  OpenNeuro 5.0.0 GraphQL schema (``Cannot query field "key" on type
  "DatasetFile"``) (:gh:`1002` by `Bruno Aristimunha`_)
- Retry transient TLS failures from ``physionet.org`` when fetching
  :class:`braindecode.datasets.SleepPhysionet` (:gh:`1769` by `Bruno Aristimunha`_)


Current 1.4.0 (stable)
===============================

Enhancements
============
- Unlock the :bdg-dark:`SPD` model category in the documentation and link to the
  `spd_learn <https://github.com/spdlearn/spd_learn/>`__ library with intersphinx
  cross-references to its seven models (SPDNet, EEGSPDNet, TSMNet, TensorCSPNet,
  PhaseSPDNet, Green, MAtt) (:gh:`1769` by `Bruno Aristimunha`_)
- Hub integration docstring is now model-specific: each model's documentation
  shows examples with its own class name instead of a generic ``EEGNetv4``
  reference, and existing model notes are preserved (:gh:`1769` by `Bruno Aristimunha`_)
- Optimize :func:`braindecode.preprocessing.exponential_moving_standardize` and
  :func:`braindecode.preprocessing.exponential_moving_demean` by replacing
  Pandas-based implementation with a more efficient SciPy ``lfilter`` version,
  achieving a ~1.5x speedup (:gh:`950` by `Léo Burgund`_)
- Add an optional ``lazy`` init path to :class:`braindecode.datasets.base.BaseConcatDataset`
  to defer cumulative size computation (and any downstream dataset length access) until
  first access, supporting truly lazy raw loading workflows.
- Adding :class:`braindecode.models.EEGPT` with HuggingFace Hub integration and
  pretrained weights available at `braindecode/eegpt-pretrained <https://huggingface.co/braindecode/eegpt-pretrained>`_
  (:gh:`908` by `Young Truong`_ and `Kuntal Kokate`_)
- Add :class:`braindecode.models.CBraMod` model (:gh:`914` by `Pierre Guetschel`_)
- Add :class:`braindecode.models.CodeBrain` foundation model with pretrained weight loading from HuggingFace (:gh:`964` by `Vandit Shah`_)
- Expose additional arguments of :func:`mne_bids.read_raw_bids` in :class:`braindecode.datasets.BIDSDataset` (:gh:`918` by `Pierre Guetschel`_)
- Populate epochs metadata with the :class:`mne.Annotations`'s ``extras`` entries (:gh:`918` by `Pierre Guetschel`_)
- Add :class:`braindecode.datasets.TUHEvents` dataset and improve other TUH datasets (:gh:`920` and :gh:`923` by `Pierre Guetschel`_)
- Allow overlapping events in :func:`braindecode.preprocessing.create_windows_from_events` (:gh:`923` by `Pierre Guetschel`_)
- Better alignment of channels configuration with the pretrained LABRAM model, including a warning when initializing without channel information and improved documentation (:gh:`931` by `Young Truong`_ )
- Add informative ``__repr__`` and ``_repr_html_`` to
  :class:`braindecode.datasets.RawDataset`,
  :class:`braindecode.datasets.base.EEGWindowsDataset`,
  :class:`braindecode.datasets.base.WindowsDataset`, and
  :class:`braindecode.datasets.BaseConcatDataset` so that printing or
  displaying a dataset in a notebook shows channel count/types, sampling
  frequency, duration/window size, channel names, description summary, and
  epoch-level metadata including target distribution and extra metadata columns
  (signal-level details marked ``*`` are taken from the first recording).
- Add ``mapping``, ``preload``, ``picks``, ``drop_bad_windows``, and ``descriptions``
  parameters to :func:`braindecode.datasets.mne.create_from_mne_epochs` to bring it to
  parity with :func:`braindecode.datasets.mne.create_from_mne_raw`
  (:gh:`941` by `Aman Srivastava`_).
- Per-event-type windowing parameters in :func:`braindecode.preprocessing.windowers.create_windows_from_events` (:gh:`942` by `Pierre Guetschel`_)
- Add ``use_mne_epochs`` support to :func:`braindecode.preprocessing.windowers.create_fixed_length_windows` (:gh:`943` by `Pierre Guetschel`_)
- Faster loading from epochs on disk with :class:`braindecode.datasets.base.WindowsDataset` (:gh:`944` by `Pierre Guetschel`_)
- Add possibility to convert :class:`braindecode.datasets.base.EEGWindowsDataset` to :class:`braindecode.datasets.base.WindowsDataset` for efficient storage (:gh:`952` by `Pierre Guetschel`_)
- Add :class:`braindecode.models.DGCNN` model for EEG emotion recognition using dynamic graph convolutional neural networks (:gh:`947` by `Vandit Shah`_)
- Add ``encoder_only`` mode to :class:`braindecode.models.BENDR` for 4-chunk temporal
  pooling (Kostas et al. 2021, Section 2.4), and ``n_chans_pretrained`` parameter with
  max-norm constrained channel projection for fine-tuning pretrained BENDR on datasets
  with arbitrary channel counts (by `Kuntal Kokate`_)
- Add dynamic SDPA fallback in :class:`braindecode.models.reve.ClassicalAttention` to support PyTorch versions without SDPA (by `GalAshkenazi1`_)
- Add unified ``return_features`` parameter to ``forward()`` of all 7 foundation
  models (:class:`~braindecode.models.EEGPT`, :class:`~braindecode.models.Labram`,
  :class:`~braindecode.models.REVE`, :class:`~braindecode.models.BENDR`,
  :class:`~braindecode.models.BIOT`, :class:`~braindecode.models.CBraMod`,
  :class:`~braindecode.models.SignalJEPA` variants). When ``True``, returns a
  consistent ``{"features": Tensor, "cls_token": Tensor | None}`` dict across
  all models. Legacy parameters (``return_encoder_output``, ``return_feature``,
  ``return_all_tokens``, etc.) continue to work unchanged
  (:gh:`1769` by `Bruno Aristimunha`_).
- Add :meth:`~braindecode.models.base.EEGModuleMixin.reset_head` to all 7
  foundation models for replacing the classification head with a new number of
  outputs. :meth:`~braindecode.models.base.EEGModuleMixin.from_pretrained` now
  automatically calls ``reset_head`` when the user passes an ``n_outputs`` that
  differs from the saved config (:gh:`1769` by `Bruno Aristimunha`_).
- Enable lazy loading from Zarr when using
  :meth:`~braindecode.datasets.BaseConcatDataset.pull_from_hub` or
  ``load_from_zarr`` with ``preload=False``. Data is decompressed lazily
  and MNE objects (``.raw`` / ``.windows``) are reconstructed on first
  access so ``preprocess()`` works on lazy datasets
  (:gh:`978` by `Bruno Aristimunha`_).

API changes
============
- Add :meth:`braindecode.models.base.EEGModuleMixin.get_config` and
  :meth:`braindecode.models.base.EEGModuleMixin.from_config` to all models,
  enabling full JSON round-trip serialization and reconstruction of any model
  including all ``__init__`` parameters (:gh:`1769` by `Bruno Aristimunha`_)
- :meth:`~braindecode.models.base.EEGModuleMixin.push_to_hub` now saves **all**
  model parameters to ``config.json`` (previously only 6 EEG-specific parameters
  were saved; model-specific parameters like ``F1``, ``D``, ``drop_prob`` were
  lost on reload) (:gh:`1769` by `Bruno Aristimunha`_)
- Add :class:`braindecode.modules.Square` activation module and update
  :class:`braindecode.models.ShallowFBCSPNet` to use ``type[nn.Module]`` for
  ``conv_nonlin`` (backward-compatible with callable) (:gh:`1769` by `Bruno Aristimunha`_)
- Replace ``LazyLinear`` with ``Linear`` in :class:`braindecode.models.CBraMod`
  when input dimensions are known, improving Hub round-trip compatibility
  (:gh:`1769` by `Bruno Aristimunha`_)

Requirements
============
- Relaxed PyTorch requirement to >=2.0 to support Intel-based Macs (by `GalAshkenazi1`_)

Bugs
=====
- Improve the error message when :meth:`from_pretrained` or :meth:`push_to_hub`
  are called without the optional ``huggingface_hub`` dependency installed.
  Users now get a clear :class:`ImportError` with installation instructions
  (``pip install 'braindecode[hub]'``) instead of an ``AttributeError``.
  (:gh:`1024` by `@copilot <https://github.com/copilot>`_)
- Replace the vague ``license: unknown`` field in the auto-generated Hugging
  Face Hub dataset card with an inferred license (when consistent across all
  recordings' descriptions) or a ``please-specify`` placeholder with a
  reminder comment for the user to fill in the dataset's license.
  (:gh:`1014` by `Fashad Ahmed`_)
- Fix the documentation header "Cite Braindecode" announcement link: it used a bare
  ``cite.html`` URL, which browsers resolve relative to the current page path and led
  to 404s (for example from ``install/install.html``). The link is now built with
  Sphinx's ``pathto()`` for each page so it always targets the cite page correctly.
- Fix :class:`braindecode.models.EEGITNet` state dict mapping that pointed bias
  to the weight key and referenced a nonexistent submodule path, and fix third
  inception branch using the wrong variable for kernel length
  (by `Sarthak Tayal`_)
- Fix :class:`braindecode.models.EEGInceptionMI` state dict mapping typo where
  the old key was ``tc.bias`` instead of ``fc.bias``
  (by `Sarthak Tayal`_)
- Fix multi-target channel windowing in :func:`braindecode.preprocessing.windowers.create_windows_from_target_channels`
  to use the union of valid target positions across all misc channels instead of only the first channel
  (by `Sarthak Tayal`_)
- Fix :func:`braindecode.preprocessing.preprocess.filterbank` to preserve info fields
  (``description``, ``line_freq``, ``device_info``, etc.) when creating filtered copies,
  avoiding merge conflicts in MNE when adding channels (:gh:`928` by `Bruno Aristimunha`_)
- [Outdated:] *Restrict to ``pandas>=3.0`` due to incompatibility with ``wfdb``* (:gh:`919` by `Pierre Guetschel`_)
- Fix multiple bugs in Labram positional encoding. Now the braindecode implementation is aligned with the original one (:gh:`931` by `Pierre Guetschel`_ )
- Fix Zenodo citation: update to global concept DOI and add BibTeX/APA citation formats
  in ``docs/cite.rst``, ``README.rst``, ``CITATION.cff``, and ``docs/conf.py``
  (:gh:`937` by `Bruno Aristimunha`_)
- Fix channel reduction in :class:`braindecode.modules.SqueezeAndExcitation` to avoid
  runtime shape mismatches when the reduced channel count differs from the reduction rate
  (:gh:`889` by `Sarthak Tayal`_)
- Push large datasets to HuggingFace Hub using :func:`huggingface_hub.upload_large_folder` to avoid limitations, and allow resuming downloads (:gh:`945` and :gh:`953` by `Pierre Guetschel`_)
- Fix :class:`braindecode.models.LUNA` channel location embeddings repeated along
  batch dimension instead of patch dimension in ``prepare_tokens``, and include
  pretrained weight typo mapping in ``self.mapping``
  (:gh:`887` by `Sarthak Tayal`_)
- Fix temporal generalization tutorial producing degraded results (peak AUC
  dropped from ~0.9 to ~0.75): MEG data in SI units (T/m) has variances ~1e-23,
  so ``BatchNorm1d``'s ``eps=1e-5`` dominated the normalization denominator.
  Now uses ``epochs.get_data(units="fT/cm")`` to bring data to a reasonable
  scale, and removes the misleading "importance of normalization" section whose
  conclusions were an artifact of the data scale issue (:gh:`1769` by `Bruno Aristimunha`_)
- Fix :class:`braindecode.augmentation.BandstopFilter` notch center frequency range
  using ``bandwidth/2`` instead of ``2*bandwidth`` to match docstring
  (:gh:`548` by `Sarthak Tayal`_)
- Fix :class:`braindecode.models.DeepSleepNet` hardcoded linear layer size that
  caused a shape mismatch when using input shapes other than the default
  1 channel, 3000 timepoints. The FC and BiLSTM input dimensions are now
  computed dynamically from the CNN output
  (:gh:`755` by `Sarthak Tayal`_)
- Fix model docstring inheritance: ``track_model_init_kwargs`` wrapped
  ``__init__`` with ``@wraps`` before the
  ``NumpyDocstringInheritanceInitMeta`` metaclass ran, causing
  ``inspect.unwrap()`` to bypass the wrapper and read ``__doc__=None``.
  This replaced every model's description with the parent mixin's and
  marked all model-specific parameters as "The description is missing"
  when ``DOCSTRING_INHERITANCE_ENABLE=1`` was set during documentation
  builds (:gh:`971` by `Bruno Aristimunha`_)
- Expose ``max_nbytes`` directly on
  :func:`braindecode.preprocessing.preprocess.preprocess` and turn the
  cryptic ``mmap can't resize a readonly`` failure (raised when joblib
  memory-maps a preloaded array that a preprocessor later tries to
  resize) into an actionable error explaining how to fix it: pass
  ``max_nbytes=None`` to disable memory mapping, or supply a ``save_dir``
  so data is reloaded with ``preload=False``
  (:gh:`325` by `Sarthak Tayal`_)

Code health
============
- Reorder model categories in documentation to follow the progression: Convolution,
  Filterbank, Interpretability, Recurrent, Attention/Transformer, SPD, Graph Neural
  Network, Channel, and Foundation Model (:gh:`962` by `Bruno Aristimunha`_)
- Fix documentation build warnings and errors: correct numpydoc section underlines
  in :class:`braindecode.models.EEGSym` and :class:`braindecode.models.SSTDPN`,
  strip upstream ``.. rubric::`` directives from MNE and MOABB docstrings that
  caused Sphinx errors, fix RST title levels in ``whats_new.rst``, correct bibtex
  key for EEGPT, and ensure ``conf.py`` prioritises the local package on
  ``sys.path`` (:gh:`1769` by `Bruno Aristimunha`_)
- Remove deprecated ``torch.irfft`` fallback in :func:`braindecode.visualization.gradients.compute_amplitude_gradients_for_X`,
  now uses ``torch.fft.irfft`` directly since braindecode requires ``torch>=2.2``
  (by `Sarthak Tayal`_)


Current 1.3.2 (stable)
======================

Enhancements
============

- Add an optional ``lazy`` init path to :class:`braindecode.datasets.base.BaseConcatDataset`
  to defer cumulative size computation (and any downstream dataset length access) until
  first access, supporting truly lazy raw loading workflows.

- Adding Hugging Face Hub integration documentation with comprehensive examples for
  loading pre-trained models (:class:`braindecode.models.BIOT`,
  :class:`braindecode.models.Labram`, :class:`braindecode.models.REVE`,
  :class:`braindecode.models.LUNA`, :class:`braindecode.models.BENDR`,
  :class:`braindecode.models.SignalJEPA`) and pushing models to the Hub (:gh:`879` by
  `Bruno Aristimunha`_)
- Adding :class:`braindecode.models.REVE` with comprehensive documentation covering
  architecture details, 4D positional encoding, and pretraining scale (:gh:`866` by
  `Jonathan Lys`_ )
- Adding augmentation :class:`braindecode.augmentation.AmplitudeScale` (:gh:`848` by
  `Bruna Lopes`_)
- Adding augmentation :class:`braindecode.augmentation.ChannelsReref` (:gh:`848` by
  `Bruna Lopes`_)
- Added Patched Brain Transformer from Klein T et al 2025 at
  :class:`braindecode.models.PBT` (:gh:`787` by `José Mauricio`_)
- Including typing in the augmentation module (:gh:`709` by Aphel_)
- Adding :class:`braindecode.models.SSTDPN` (:gh:`790` by `Can Han`_ and `Bruno
  Aristimunha`_ )
- Adding :class:`braindecode.models.BrainModule` (:gh:`743` by `Bruno Aristimunha`_ )
- Added :class:`braindecode.models.BENDR` (:gh:`802` by `Bruno Aristimunha`_ )
- Adding a tutorial for fine-tuning a pre-trained foundation model (:gh:`794` by `Pierre
  Guetschel`_)
- Added 25 new MNE preprocessing functions, expanding from 6 to 31 total preprocessing
  classes. New functions include: :class:`braindecode.preprocessing.NotchFilter`,
  :class:`braindecode.preprocessing.SavgolFilter`,
  :class:`braindecode.preprocessing.ApplyHilbert`,
  :class:`braindecode.preprocessing.InterpolateBads`,
  :class:`braindecode.preprocessing.InterpolateTo`,
  :class:`braindecode.preprocessing.RenameChannels`,
  :class:`braindecode.preprocessing.ReorderChannels`,
  :class:`braindecode.preprocessing.EqualizeChannels`,
  :class:`braindecode.preprocessing.AddChannels`,
  :class:`braindecode.preprocessing.SetMontage`,
  :class:`braindecode.preprocessing.AddReferenceChannels`,
  :class:`braindecode.preprocessing.AddProj`,
  :class:`braindecode.preprocessing.ApplyProj`,
  :class:`braindecode.preprocessing.DelProj`,
  :class:`braindecode.preprocessing.ComputeCurrentSourceDensity`,
  :class:`braindecode.preprocessing.FixStimArtifact`,
  :class:`braindecode.preprocessing.CropByAnnotations`,
  :class:`braindecode.preprocessing.Anonymize`,
  :class:`braindecode.preprocessing.SetAnnotations`,
  :class:`braindecode.preprocessing.SetChannelTypes`,
  :class:`braindecode.preprocessing.SetMeasDate`,
  :class:`braindecode.preprocessing.FixMagCoilTypes`,
  :class:`braindecode.preprocessing.ApplyGradientCompensation`,
  :class:`braindecode.preprocessing.AddEvents`, and
  :class:`braindecode.preprocessing.Rescale` (:gh:`801` by `Bruno Aristimunha`_)
- Adding artifact removal preprocessing steps, incl.
  :class:`braindecode.preprocessing.EEGPrep` (:gh:`796` by `Christian Kothe`_)
- Including huggingface hub mixin to all models (:gh:`795` by `Kuntal Kokate`_ )
- Better inheritance between the different dataset classes (:gh:`806` by `Pierre
  Guetschel`_ )
- Fix minor documentation issues in Labram (:gh:`808` by `Matthew Chen`_)
- Including missed tag in all the models and creating some test for it (:gh:`811` by
  `Bruno Aristimunha`_ )
- Added :class:`braindecode.models.LUNA` (:gh:`802` by `Bruno Aristimunha`_, `Thorir Mar
  Ingolfsson`_)
- Improve :class:`braindecode.preprocessing.Preprocessor` serialisation (:gh:`813` by
  `Pierre Guetschel`_ )
- Modify verbosity of create_window_from_events (:gh:`814` by `Matthew Chen`_)
- Including SIENA dataset and CHB_MIT datasets (:gh:`818` by `Jonathan Dan`_ and `Bruno
  Aristimunha`_ )
- Modify the interface of FBMSNet for consistency with FBCNet + Unit Tests (:gh:`819` by
  `Matthew Chen`_)
- Adding :class:`braindecode.models.MEDFormer` (:gh:`821` by `Bruno Aristimunha`_ )
- Adding :class:`braindecode.models.EEGSym` model (:gh:`697` by `Pierre Guetschel`_ and
  `Bruno Aristimunha`_ )
- Adding tutorial for
  :func:`braindecode.preprocessing.windowers.create_fixed_length_windows` (:gh:`746` by
  `Aniela Bulicz` and `Arina Schippers` and `Aron van Zuijlen`)
- Including interface with Hugging Face Hub for dataset sharing and loading (:gh:`820`
  by `Kuntal Kokate`_ and `Bruno Aristimunha`_ )
- Adding a CITATION.cff file, allowing researchers to directly cite the Braindecode
  library via a Zenodo DOI (:gh:`847` and :gh:`872` by `Pierre Guetschel`_ )
- Add automatically-generated pydantic models configs (:gh:`850` by `Pierre Guetschel`_
  )
- Refactor: standardized parameter names in transformer and LabRam modules (:gh:`850` by
  `José Mauricio`_)
- Added a tutorial for temporal generalization (:gh:`857` by `Matthew Chen`_)
- Including colab buttons to all tutorials (:gh:`861` by `Bruno Aristimunha`_ )
- Adding example Pydantic and Exca (:gh:`858` by `Pierre Guetschel`_)
- Renaming the model category "Foundation Models" from "Large Brain Models (LBM)"
  (:gh:`867` by `Bruno Aristimunha`_ )
- Make the dataset at huggingface hub more bids compatible (:gh:`871` by `Bruno
  Aristimunha`_ )
- Reorganized BIDS-related modules into :py:mod:`braindecode.datasets.bids` subpackage
  for better code organization. The subpackage includes: dataset loading
  (``datasets.py``), Hub format utilities (``hub_format.py``), Hub integration
  (``hub.py``), and validation utilities (``hub_validation.py``) (:gh:`871` by `Bruno
  Aristimunha`_)
- Changed metadata storage in Zarr format from JSON attributes to TSV files
  (``metadata.tsv``) for better scalability with large datasets (:gh:`871` by `Bruno
  Aristimunha`_)
- Improved JSON serialization in zarr.json by storing ``description`` and ``info`` as
  proper JSON objects instead of stringified JSON, with NaN/Inf sanitization for valid
  JSON output (:gh:`871` by `Bruno Aristimunha`_)

API changes
-----------

- BIDS and Hub modules moved to :py:mod:`braindecode.datasets.bids` subpackage:
  ``braindecode.datasets.bids.hub``, ``braindecode.datasets.bids.hub_format``,
  ``braindecode.datasets.bids.datasets``, ``braindecode.datasets.bids.hub_validation``
  (:gh:`871` by `Bruno Aristimunha`_)
- Deprecating the old naming of MOABB Dataset name (:gh:`826` by `Bruno Aristimunha`_)
- Exposing the :func:`braindecode.datautil.infer_signal_properties` utility function
  (:gh:`856` by `Pierre Guetschel`_)
- Deprecating the old naming of MOABB Dataset name :gh:`826` by `Bruno Aristimunha`_
- Drop support for Python 3.10 and increase support to Python 3.13 and python 3.14
  (:gh:`840` by `Bruno Aristimunha`_)

  - Model config helpers now soft-import ``pydantic``/``numpydantic``; if the optional
    dependencies are missing the module skips config generation and warns to install
    ``pip install braindecode[pydantic]``.

Bugs
====


- Fixing the issues with :class:`braindecode.models.ATCNet` (:gh:`782` by `Hamdi
  Altaheri`_)
- Fixing expired path when loading a preprocessed dataset that was moved (:gh:`786` by
  `Pierre Guetschel`_)
- Fix OverflowError sometimes when saving description to a json file (:gh:`789` by
  `Pierre Guetschel`_)
- Small adjustment in :class:`braindecode.models.Labram` model to allow pre-loading of
  weights (:gh:`792` by `Bruno Aristimunha`_)
- Fixing many warnings for generating the documentation (:gh:`805` by `Bruno
  Aristimunha`_)
- Fix test compatibility with scikit-learn 1.8+ by adding ``__sklearn_tags__`` support
  to test mocks (:gh:`868` by `Bruno Aristimunha`_)
- Increase the mne-bids version and fixing API changes (:gh:`907` by `Bruno
  Aristimunha`_)

Current 1.2
====================

Enhancements
============

- Improving the docstring for :class:`braindecode.models.EEGNetv4` (:gh:`768` by `Bruno
  Aristimunha`_)
- Improving the docstring for :class:`braindecode.models.EEGConformer` (:gh:`769` by
  `Bruno Aristimunha`_)
- Experimental BIDS Iterable Dataset support (:gh:`766` by `Bruno Aristimunha`_ and
  `Pierre Guetschel`_)
- Improving the docstring for :class:`braindecode.models.ATCNet` (:gh:`771` by `Bruno
  Aristimunha`_)
- Improving the docstring for :class:`braindecode.models.AttentionBaseNet` (:gh:`772` by
  `Bruno Aristimunha`_)
- Improving the docstring for :class:`braindecode.models.EEGNeX` (:gh:`773` by `Bruno
  Aristimunha`_)
- Massive refactor of the models webpage (:gh:`774` by `Bruno Aristimunha`_)
- Massive refactor of the models webpage (:gh:`775` by `Bruno Aristimunha`_), creating
  the models categorization, table and many details.

API changes
===========

- Using the name from the original name and deprecation models that we create for no
  reason, models :gh:`775` by `Bruno Aristimunha`_
- Deprecated the version name in :class:`braindecode.models.EEGNetv4` in favour of
  :class:`braindecode.models.EEGNetv`.
- Deprecated the version name in :class:`braindecode.models.SleepStagerEldele2021` in
  favour of :class:`braindecode.models.AttnSleep`.
- Deprecated the version name in :class:`braindecode.models.TSceptionV1` in favour of
  :class:`braindecode.models.TSception`.

Version 1.1.1
====================

Enhancements
============

- Massive refactor of the model webpage

Bugs
====

- Fixing several models to be be compatibility with small windows size(:gh:`756` by
  `Bruno Aristimunha`_)
- Fix initialization of :class:`braindecode.models.Deep4Net` (:gh:`752` by `Bruno
  Aristimunha`_)
- Fix initialization of :class:`braindecode.models.ATCNet` (:gh:`754` by `Bruno
  Aristimunha`_)
- Fix Labram model for small input (:gh:`757` by `Bruno Aristimunha`_)
- Fix the CTNet parameters to make the embedding configuration easy (:gh:`760` by `Bruno
  Aristimunha`_)

Version 1.0
====================

Enhancements
============

- Make sure all the models start at train model (:gh:`745` by `Bruno Aristimunha`_)
- Enable more models to be pytorch compatible (:gh:`732` by `Bruno Aristimunha`_ and
  `Lucas Heck`_)
- Making the braindecode.models compatibility with torch compile, torch export and torch
  jit (:gh:`729` by `Bruno Aristimunha` and `Pierre Guetschel`_)
- Reorder the modules, functional and re-organize the codebase (:gh:`728` by `Bruno
  Aristimunha`_)
- Adding :class:`braindecode.models.IFNet` (:gh:`725` by `Bruno Aristimunha`_ )
- Adding :class:`braindecode.models.FBMSNet` (:gh:`724` by `Bruno Aristimunha`_ )
- Adding :class:`braindecode.models.FBCNet` (:gh:`722` by `Bruno Aristimunha`_ )
- Adding :class:`braindecode.models.FBLightConvNet` (:gh:`723` by `Bruno Aristimunha`_ )
- Added dropdown menus for selecting `paradigm`, `type`, and `hyperparameters` on the
  model summary page. (:gh:`718` by `Ganasekhar Kalla`)
- Adding model page (:gh:`715` by `Lucas Heck`_)
- Inference of shape for string module when using :class:`skorch.helper.SliceDataset`
  (:gh:`716` by `Bruno Aristimunha`_)
- Fix error when using n_njobs > 1 on Windows (:gh:`700` by `Arnaud Delorme`_)
- Adding :class:`braindecode.models.AttentionBaseNet` (:gh:`572` by `Bruno Aristimunha`_
  and `Martin Wimpff`_)
- Adding :class:`braindecode.datasets.NMT` dataset (:gh:`443` by `Mohammad Javad D`_ and
  `Bruno Aristimunha`_)
- Adding an integration test for all the models (:gh: 570 by `Bruno Aristimunha`_)
- Adding :class:`braindecode.models.BIOT` (:gh:`573` by `Bruno Aristimunha`_)
- Adding :class:`braindecode.models.Labram` (:gh:`578` by `Bruno Aristimunha`_)
- Applying black to the codebase (:gh:`579` by `Bruno Aristimunha`_)
- Adding :class:`braindecode.models.EEGSimpleConv` (:gh:`581` by `Yassine El Ouahidi`_
  and `Bruno Aristimunha`_)
- Increasing the coverage of the tests (:gh:`592` by `Bruno Aristimunha`_)
- Adding cache and pre-processing option to :class:`braindecode.datasets.MOABBDataset`
  (:gh:`582` by `Bruno Aristimunha`_)
- Add type hints to datasets (:gh:`590` by `Pierre Guetschel`_)
- Add channel names and montage to :class:`braindecode.datasets.TUH` (:gh:`593` by
  `Pierre Guetschel`_)
- Add ``offset`` arg to :func:`braindecode.preprocessing.preprocess` (:gh:`599` by
  `Pierre Guetschel`_)
- Add type hints to preprocessing (:gh:`600` by `Pierre Guetschel`_)
- Add ``mypy`` type checks to pre-commit and CI (:gh:`606` by `Pierre Guetschel`_)
- Code clarity changes in `windowers.py` (:gh:`615` by `John Muradeli`_)
- Adding SegmentationReconstruction augmentation
  :class:`braindecode.augmentation.SegmentationReconstruction` (:gh:`608` by `Gustavo
  Rodrigues`_)
- Add two models :class:`braindecode.models.ContraWR` and
  :class:`braindecode.models.SPARCNet` (:gh:`611` by `Bruno Aristimunha`_)
- Add Sleep Physionet 18 dataset (:gh:`621` by `Hubert Banville`_ and `Bruno
  Aristimunha`_)
- Optimize the CI by executing only the last commit (:gh:`612` by `Bruno Aristimunha`_)
- Add experimental `lazy_metadata` parameter to
  :func:`braindecode.preprocessing.create_fixed_length_windows` (:gh:`597` by `Pierre
  Guetschel`_)
- Increasing moabb version to 1.1.0 (:gh:`632` by `Bruno Aristimunha`_)
- Add MaskEncoding augmentation :class:`braindecode.augmentation.MaskEncoding`
  (:gh:`631` by `Gustavo Rodrigues`_)
- Adding :class:`braindecode.models.EEGNex` (:gh:`635` by `Bruno Aristimunha`_ )
- Adding :class:`braindecode.models.TSception` (:gh:`641` by `Bruno Aristimunha`_ )
- Adding :class:`braindecode.models.EEGTCNet` (:gh:`640` by `Bruno Aristimunha`_ )
- Ensure consistency in the last layer using tests (:gh:`642` by `Bruno Aristimunha`_ )
- Ensuring consistency on the expose of the activation function (:gh:`637` by `Bruno
  Aristimunha`_ )
- Adding :class:`braindecode.models.SyncNet` (:gh:`643` by `Bruno Aristimunha`_ )
- Adding :class:`braindecode.models.MSVTNet` (:gh:`659` by `Bruno Aristimunha`_ )
- Creating the `FilterBanklayer` module for new models (:gh:`656` by `Bruno
  Aristimunha`_ )
- Including PytorchAudio as dependency and remove copied code (:gh:`661` by `Bruno
  Aristimunha`_)
- Adding :class:`braindecode.models.EEGMiner` (:gh:`667` by `Bruno Aristimunha`_ )
- Adding :class:`braindecode.models.CTNet` (:gh:`666` by `Bruno Aristimunha`_ )
- Fix warnings not being suppressed when creating a TUHAbnormal dataset in parallel
  (:gh:`670` by Aphel_)
- Exposing :class:`braindecode.models.EEGITNet` hyper-parameters (:gh:`672` by `Bruno
  Aristimunha`_)
- Adding :class:`braindecode.models.SincShallowNet` (:gh:`678` by `Bruno Aristimunha`_ )
- Adding :class:`braindecode.models.SCCNet` (:gh:`679` by `Bruno Aristimunha`_ )
- Fix error when using NMT dataset with n_jobs > 1 (:gh:`690` by Aphel_)
- Adding support for distributed samplers (:gh:`695` by `Young Truong`_)
- Adding :class:`braindecode.datasets.BIDSDataset` and
  :class:`braindecode.datasets.BIDSEpochsDataset` plus tutorial (:gh:`701` :gh:`702`
  :gh:`704` by `Pierre Guetschel`_ )
- Add :class:`braindecode.models.SignalJEPA` plus downstream architectures (:gh:`703` by
  `Pierre Guetschel`_ )
- Various improvements on documentation:

  - :gh:`706` by `Pierre Guetschel`_

Bugs
====

- Making the :class:`braindecode.models.SCCNet` more compatible with paper instead of
  source code (:gh:`742` by `Bruno Aristimunha`_)
- Making the :class:`braindecode.models.EEGNeX` and :class:`braindecode.models.CTNet`
  more compatible with paper instead of source code (:gh:`740` by `Bruno Aristimunha`_)
- Exposing extra variable to avoid problem with the parallel process (:gh:`736` by
  `Pierre Guetschel`_)
- Fixing the IFNet (:gh:`739` by `Bruno Aristimunha`_)
- Fix dead links in the documentation (:gh:`727` by `Lucas Heck`_)
- Fix annotations bug for moabb datasets with non-zero interval (:gh: 561 by `Daniel
  Wilson`_)
- Fix deprecated test and changing the what's new checker (:gh: 569 by `Bruno
  Aristimunha`_)
- Fix issue with coverage CI and adding a condition on the test for avoid HTML errors
  (:gh: 591 by `Bruno Aristimunha`_)
- Constraint the version of mne (:gh: 594 by `Bruno Aristimunha`_)
- Fix type errors (:gh:`606` by `Pierre Guetschel`_)
- Warn when applying preprocessing steps on a
  :class:`braindecode.datasets.base.EEGWindowsDataset` (:gh:`607` by `Pierre
  Guetschel`_)
- Fix matplotlib colormaps deprecation (:gh:`608` by `Bruno Aristimunha`_)
- Ensure mypy to work for every commit (:gh:`619` by `Bruno Aristimunha`_)
- Deprecate moabb version 1.0.0 because of incorrect epoching (:gh:`627` by `Pierre
  Guetschel`_)
- Fixing tutorial benchmark lazy eager loagin (:gh:`` by `Bruno Aristimunha`_ and
  Aphel_)
- Improve doc build's time with better caching (:gh:`693` by `Thomas Moreau`_)
- Fixing the MOABBDataset to work with the cache (:gh:`694` by `Bruno Aristimunha`_)

API changes
===========

- Removing deprecated variable ``use_log_softmax`` from :class:`braindecode.models.base`
  (:gh:`729` by `Bruno Aristimunha`_)
- Removing function ``squeze_final_output`` with Expression because of not compatibility
  with torch script (:gh:`729` by `Bruno Aristimunha`_)
- Expose the ``use_mne_epochs parameter`` of
  :func:`braindecode.preprocessing.create_windows_from_events` (:gh:`607` by `Pierre
  Guetschel`_)
- Parameter ``use_log_softmax`` is default as `False` for all the models in (:gh:`624`
  by `Bruno Aristimunha`_)
- Normalizing the parameters for dropout as part of normalization of model parameters
  (:gh:`624` by `Bruno Aristimunha`_)
- Removing ``use_log_softmax`` and old parameters (:gh:`671` by `Bruno Aristimunha`_)
- Moving :class:`braindecode.models.TCN` and :class:`braindecode.models.HybridNet` to
  module and creating :class:`braindecode.models.BDTCN` (:gh:`673` by `Bruno
  Aristimunha`_)
- Removing dead parameters from :class:`braindecode.models.EEGNetv4` (:gh:`676` by
  `Bruno Aristimunha`_)
- Including Linear Layer at the end :class:`braindecode.models.EEGNetv4` (:gh:`680` by
  `Bruno Aristimunha`_)
- Expose ``copy_data`` parameter in :func:`braindecode.preprocessing.preprocess`
  (:gh:`736` by `Pierre Guetschel`_)

.. _changes_0_8_0:

Version 0.8 (11-2022)
=====================

Enhancements
============

- Adding :class:`braindecode.models.EEGInceptionMI` network for motor imagery (:gh:`428`
  by `Cedric Rommel`_)
- Adding :class:`braindecode.models.ATCNet` network for motor imagery (:gh:`429` by
  `Cedric Rommel`_)
- Adding to :class:`braindecode.datasets.tuh.TUH` compatibility with version 3.0 of TUH
  dataset (:gh:`431` by `Mohammad Javad D`_, `Bruno Aristimunha`_, `Robin Tibor
  Schirrmeister`_, `Lukas Gemein`_, `Denis A. Engemann`_ and `Oskar Størmer`_)
- Adding :class:`braindecode.models.DeepSleepNet` network for sleep staging (:gh:`417`
  by `Théo Gnassounou`_)
- Adding :class:`braindecode.models.EEGConformer` network (:gh:`454` by `Yonghao Song`_
  and `Bruno Aristimunha`_)
- Adding einops in the requirements (:gh:`466` by `Bruno Aristimunha`_)
- Have moabb as an extra dependency (:gh:`467` by `Marco Zamboni`_)
- Replacing the replacing Pytorch layers to Rearrange from einops #468 (:gh:`468` by
  `Bruno Aristimunha`_)
- Refactoring the documentation and creating a sub-structure for the examples (:gh:`470`
  by `Denis A. Engemann`_ and `Bruno Aristimunha`_)
- Solving issues with slow conda and splitting the doc and test .yml to speed the CI.
  (:gh:`479` by `Bruno Aristimunha`_)
- Improving the GitHub Actions CI and solving the skorch compatibility in the examples
  (:gh:`472` by `Bruno Aristimunha`_)
- Changing the documentation order (:gh:`489` by `Bruno Aristimunha`_)
- Improve the documentation for the Temple University Hospital (TUH) EEG Corpus with
  discrete targets (:gh:`485` by `Pierre Guetschel`_ and `Bruno Aristimunha`_)
- Improving documentation for MOABB dataset, Trialwise Decoding & Cropped Decoding
  (:gh:`490` by `Daniel Wilson`_)
- Improving the documentation for the sleep stage examples (:gh:`487` by `Bruno
  Aristimunha`_)
- Improving the tutorial Hyperparameter tuning with scikit-learn (:gh:`473` by `Bruno
  Aristimunha`_)
- Add :class:`braindecode.models.base.EEGModuleMixin` base class for all braindecode
  models (:gh:`488` by `Pierre Guetschel`_)
- Normalize all models common parameters and leaving the old ones as deprecated
  (:gh:`488` by `Pierre Guetschel`_)
- Improving the tutorial with a Data Augmentation Search (:gh:`495` by `Sylvain
  Chevallier`_)
- Improving documentation for "Split Dataset" and "Process a big data EEG resource"
  examples (:gh:`494` by `Bruna Lopes`_)
- Improving documentation for the Convolutional neural network regression model on fake
  data (:gh:`491` by `Sara Sedlar`_)
- Enforcing the eval mode in the function predict trial. (:gh:`497` by `Bruno
  Aristimunha`_)
- Adding extra requirements for pip install, update doc, removing conda env file
  (:gh:`505` by `Sylvain Chevallier`_)
- Add models user-friendly representation with torchinfo tables to
  :class:`braindecode.models.base.EEGModuleMixin` (:gh:`488` by `Maciej Śliwowski`_)
- Merged temporal and spatial convolutions for Deep4 and ShallowFBCSP (by `Daniel
  Wilson`_ and `Sara Sedlar`_)
- Enabling data augmentation of single inputs (with no batch dimension). (:gh:`503` by
  `Cedric Rommel`_)
- Adding `randomize` parameter to :class:`braindecode.samplers.SequenceSampler`
  (:gh:`504` by `Théo Gnassounou`_.)
- Creating new preprocessor objects based on mne's raw/Epochs methods
  :class:`braindecode.preprocessing.Resample`,
  :class:`braindecode.preprocessing.DropChannels`,
  :class:`braindecode.preprocessing.SetEEGReference`,
  :class:`braindecode.preprocessing.Filter`, :class:`braindecode.preprocessing.Pick`,
  :class:`braindecode.preprocessing.Crop` (:gh:`500` by `Bruna Lopes`_ and `Bruno
  Aristimunha`_)
- Moving :class:`braindecode.models.util.get_output_shape` and
  :func:`braindecode.models.util.to_dense_prediction_model` to
  :class:`braindecode.models.base.EEGModuleMixin` (:gh:`514` by `Maciej Śliwowski`_)
- Automatically populate signal-related parameters in :class:`braindecode.EEGClassifier`
  and :class:`braindecode.EEGRegressor` (:gh:`517` by `Pierre Guetschel`_)
- Adding a pure PyTorch tutorial (:gh:`523` by `Remi Delbouys`_ and `Bruno
  Aristimunha`_)
- Add ``models_dict`` to :mod:`braindecode.models.util` (:gh:`524` by `Pierre
  Guetschel`_)
- Keep using `mne.Raw` after windowing to speed up windowing, do not create `mne.Epochs`
  (:gh:`515` by `Robin Tibor Schirrmeister`_)
- Changing :class:`braindecode.models.Deep4Net` `final_conv_length` default value to
  'auto' (:gh:`535` by `Maciej Śliwowski`_)
- Add support for :class:`mne.Epochs` in :class:`braindecode.EEGClassifier` and
  :class:`braindecode.EEGRegressor` (:gh:`529` by `Pierre Guetschel`_)
- Allow passing only the name of a braindecode model to
  :class:`braindecode.EEGClassifier` and :class:`braindecode.EEGRegressor` (:gh:`528` by
  `Pierre Guetschel`_)
- Standardizing models' last layer names (:gh:`520` by `Bruna Lopes`_ and `Pierre
  Guetschel`_)
- Add basic training example with MNE epochs (:gh:`539` by `Pierre Guetschel`_)
- Log validation accuracy in :class:`braindecode.EEGClassifier` (:gh:`541` by `Pierre
  Guetschel`_)
- Better type hints in :mod:`braindecode.augmentation.base` (:gh:`551` by `Valentin
  Iovene`_)
- Support for MOABB 1.0.0 and switch to pyproject.toml (:gh:`553` by `Sylvain
  Chevallier`_)
- Adding pre-commit hooks (:gh:`556` by `Bruno Aristimunha`_)

Bugs
====

- Fixing conda env in the CI (:gh:`461` by `Bruno Aristimunha`_)
- Fixing E231 missing whitespace after ',' untraceable error in old flake8 (:gh:`460` by
  `Bruno Aristimunha`_)
- Removing deprecation warning due to torch transposition in
  :func:`braindecode.augmentation.functional._frequency_shift` (:gh:`446` by `Matthieu
  Terris`_)
- Fix padding's device in :class:`braindecode.models.EEGResNet` (:gh:`451` by `Pierre
  Guetschel`_)
- Fix skorch version issue (:gh:`465` by `Marco Zamboni`_)
- Fix wrong `kernel_size` dtype when running torchinfo in
  :class:`braindecode.models.USleep` (:gh:`538` by `Maciej Śliwowski`_)
- Fix bug when using GPU and channel shuffle transform (:gh:`546` by `Robin Tibor
  Schirrmeister`_)

API changes
===========

- Renaming the :class:`braindecode.models.EEGInception` network as
  :class:`braindecode.models.EEGInceptionERP` (:gh:`428` by `Cedric Rommel`_)
- Removing support for Python 3.7 (:gh:`397` by `Bruno Aristimunha`_)
- Removing the LogSoftmax layer from the models and adding deprecated warnings and
  temporary flags (:gh:`513` by `Sara Sedlar`_)

.. _changes_0_7_0:

Version 0.7 (10-2022)
=====================

Enhancements
============

- Adding EEG-Inception Network :class:`braindecode.models.EEGInception` (:gh:`390` by
  `Bruno Aristimunha`_ and `Cedric Rommel`_)
- Adding EEG-ITNet Network :class:`braindecode.models.EEGITNet` (:gh:`400` by `Ghaith
  Bouallegue`_)
- Allowing target_names as list for BaseDataset (:gh:`371` by `Mohammad Javad D`_ and
  `Robin Tibor Schirrmeister`_)
- Adding tutorial with GridSearchCV for data augmentation on the BCIC IV 2a with module
  `braindecode.augmentation` (:gh:`389` by `Bruno Aristimunha`_ and `Cedric Rommel`_)
- Adding tutorial with GridSearchCV to exemplify how to tune hyperparameters, for
  instance with the learning rate (:gh:`349` by `Lukas Gemein`_ and by `Bruno
  Aristimunha`_)
- Adding tutorial with a Unified Validation scheme (:gh:`378` by `Bruno Aristimunha`_
  and `Martin Wimpff`_)
- Adding `verbose` parameter to
  :func:`braindecode.preprocessing.create_windows_from_events`,
  :func:`braindecode.preprocessing.create_windows_from_target_channels`, and
  :func:`braindecode.preprocessing.create_fixed_length_windows` (:gh:`391` by `Lukas
  Gemein`_)
- Enable augmentation on GPU within :class:`AugmentedDataloader` via a new `device`
  parameter (:gh:`406` by `Martin Wimpff`_, `Bruno Aristimunha`_ and `Cedric Rommel`_)
- Adding `randomize` parameter to :class:`braindecode.samplers.SequenceSampler`
  (:gh:`504` by `Théo Gnassounou`_.)

Bugs
====

- Fixing parameter `subject_ids` to `recoding_ids` in TUHAbnormal example (:gh:`402` by
  `Bruno Aristimunha`_ and `Lukas Gemein`_)
- Bug fix :func:`braindecode.augmentation.functional.ft_surrogate` and add option to
  sample independently per-channel (:gh:`409` by `Martin Wimpff`_ and `Cedric Rommel`_)

API changes
===========

- Renaming the method `get_params` to `get_augmentation_params` in augmentation classes.
  This makes the Transform module compatible with scikit-learn cloning mechanism
  (:gh:`388` by `Bruno Aristimunha`_ and `Alex Gramfort`_)
- Delaying the deprecation of the preprocessing scale function
  :func:`braindecode.preprocessing.scale` and updates tutorials where the function were
  used. (:gh:`413` by `Bruno Aristimunha`_)
- Removing deprecated functions and classes :func:`braindecode.preprocessing.zscore`,
  :class:`braindecode.datautil.MNEPreproc` and
  :class:`braindecode.datautil.NumpyPreproc` (:gh:`415` by `Bruno Aristimunha`_)
- Setting `iterator_train__drop_last=True` by default for
  :class:`braindecode.EEGClassifier` and :class:`braindecode.EEGRegressor` (:gh:`411` by
  `Robin Tibor Schirrmeister`_)

.. _changes_0_6_0:

Version 0.6 (2021-12-06)
========================

Enhancements
============

- Adding :class:`braindecode.samplers.SequenceSampler` along with support for returning
  sequences of windows in :class:`braindecode.datasets.BaseConcatDataset` and an updated
  sleep staging example to show how to train on sequences of windows (:gh:`263` by
  `Hubert Banville`_)
- Adding Thinker Invariance Network :class:`braindecode.models.TIDNet` (:gh:`170` by
  Ann-Kathrin Kiessner, `Daniel Wilson`_, `Henrik Bonsmann`_, `Vytautas Jankauskas`_)
- Adding a confusion matrix plot generator
  :func:`braindecode.visualization.plot_confusion_matrix` (:gh:`274` by Ann-Kathrin
  Kiessner, `Daniel Wilson`_, `Henrik Bonsmann`_, `Vytautas Jankauskas`_)
- Adding data :ref:`augmentation_api` module (:gh:`254` by `Cedric Rommel`_, `Alex
  Gramfort`_ and `Thomas Moreau`_)
- Adding Mixup augmentation :class:`braindecode.augmentation.Mixup` (:gh:`254` by `Simon
  Brandt`_)
- Adding saving of preprocessing and windowing choices in
  :func:`braindecode.preprocessing.preprocess`,
  :func:`braindecode.preprocessing.create_windows_from_events` and
  :func:`braindecode.preprocessing.create_fixed_length_windows` to datasets to
  facilitate reproducibility (:gh:`287` by `Lukas Gemein`_)
- Adding :func:`braindecode.models.util.aggregate_probas` to perform self-ensembling of
  predictions with sequence-to-sequence models (:gh:`294` by `Hubert Banville`_)
- Adding :func:`braindecode.training.scoring.predict_trials` to generate trialwise
  predictions after cropped training (:gh:`312` by `Lukas Gemein`_)
- Preprocessing and windowing choices are now saved on the level of individual datasets
  (:gh:`288` by `Lukas Gemein`_)
- Serialization now happens entirely on dataset level creating subsets for individual
  datasets that contain 'fif' and 'json' files (:gh:`288` `Lukas Gemein`_)
- Instantiation of TUH :class:`braindecode.datasets.tuh.TUH` and TUHAbnormal
  :class:`braindecode.datasets.tuh.TUHAbnormal`, as well as loading
  :func:`braindecode.datautil.serialization.load_concat_dataset` of stored datasets now
  support multiple workers (:gh:`288` by `Lukas Gemein`_)
- Adding balanced sampling of sequences of windows with
  :class:`braindecode.samplers.BalancedSequenceSampler` as proposed in U-Sleep paper
  (:gh:`295` by `Théo Gnassounou`_ and `Hubert Banville`_)
- :func:`braindecode.preprocessing.preprocess` can now work in parallel and serialize
  datasets to enable lazy-loading (i.e. `preload=False`) (:gh:`277` by `Hubert
  Banville`_)
- Adding :class:`braindecode.models.TimeDistributed` to apply a module on a sequence
  (:gh:`318` by `Hubert Banville`_)
- Adding time series targets decoding together with
  :class:`braindecode.datasets.BCICompetitionIVDataset4` and fingers flexion decoding
  from ECoG examples (:gh:`261` by `Maciej Śliwowski`_ and `Mohammed Fattouh`_)
- Make EEGClassifier and EEGRegressor cloneable for scikit-learn (:gh:`347` by `Lukas
  Gemein`_, `Robin Tibor Schirrmeister`_, `Maciej Śliwowski`_ and `Alex Gramfort`_)
- Allow to raise a warning when a few trials are shorter than the windows length,
  instead of raising an error and stopping all computation. (:gh:`353` by `Cedric
  Rommel`_)
- Setting `torch.backends.cudnn.benchmark` in :func:`braindecode.util.set_random_seeds`,
  adding warning and more info to the docstring to improve reproducibility (:gh:`333` by
  `Maciej Śliwowski`_)
- Adding option to pass arguments through :class:`braindecode.datasets.MOABBDataset`
  (:gh:`365` by `Pierre Guetschel`_)
- Adding a possibility to use a dict to split a BaseConcatDataset in
  :meth:`braindecode.datasets.BaseConcatDataset.split` (:gh:`367` by `Alex Gramfort`_)
- Adding ``crop`` parameter to :class:`braindecode.datasets.SleepPhysionet` dataset to
  speed up examples (:gh:`367` by `Alex Gramfort`_)

Bugs
====

- Correctly computing recording length in
  :func:`braindecode.preprocessing.windowers.create_fixed_length_windows` in case
  recording was cropped (:gh:`304` by `Lukas Gemein`_)
- Fixing :class:`braindecode.datasets.SleepPhysionet` to allow serialization and avoid
  mismatch in channel names attributes (:gh:`327` by `Hubert Banville`_)
- Propagating `target_transform` to all datasets when using
  :meth:`braindecode.datasets.BaseConcatDataset.subset` (:gh:`261` by `Maciej
  Śliwowski`_)

API changes
===========

- Removing the default sampling frequency sfreq value in
  :func:`braindecode.datasets.create_windows_from_events` (:gh:`256` by `Daniel
  Wilson`_, `Henrik Bonsmann`_, `Vytautas Jankauskas`_)
- Made windowing arguments optional in
  :func:`braindecode.preprocessing.windowers.create_fixed_length_windows` &
  :func:`braindecode.preprocessing.windowers.create_windows_from_events` (:gh:`269` by
  `Daniel Wilson`_, `Henrik Bonsmann`_, `Vytautas Jankauskas`_)
- Deprecating preprocessing functions :func:`braindecode.preprocessing.zscore` and
  :func:`braindecode.preprocessing.scale` in favour of sklearn's implementation
  (:gh:`292` by `Hubert Banville`_)
- :func:`braindecode.preprocessing.preprocess` now returns a
  :class:`braindecode.dataset.BaseConcatDataset` object (:gh:`277` by `Hubert
  Banville`_)

.. _changes_0_5_1:

Version 0.5.1 (2021-07-14)
==========================

Enhancements
============

- Adding `n_jobs` parameter to windowers
  :func:`braindecode.datautil.create_windows_from_events` and
  :func:`braindecode.datautil.create_fixed_length_windows` to allow for parallelization
  of the windowing process (:gh:`199` by `Hubert Banville`_)
- Adding support for on-the-fly transforms (:gh:`198` by `Hubert Banville`_)
- Unifying preprocessors under the :class:`braindecode.datautil.Preprocessor` class
  (:gh:`197` by `Hubert Banville`_)
- Adding self-supervised learning example on the Sleep Physionet dataset along with new
  sampler module `braindecode.samplers` (:gh:`178` by `Hubert Banville`_)
- Adding sleep staging example on the Sleep Physionet dataset (:gh:`161` by `Hubert
  Banville`_)
- Adding new parameters to windowers
  :func:`braindecode.datautil.create_windows_from_events` and
  :func:`braindecode.datautil.create_fixed_length_windows` for finer control over
  epoching (:gh:`152` by `Hubert Banville`_)
- Adding Temporal Convolutional Network :class:`braindecode.models.TCN` (:gh:`138` by
  `Lukas Gemein`_)
- Adding option to use BaseConcatDataset as input to BaseConcatDataset (:gh:`142` by
  `Lukas Gemein`_)
- Adding a simplified API for splitting of BaseConcatDataset: parameters `property` and
  `split_ids` in :meth:`braindecode.datasets.BaseConcatDataset.split` are replaced by
  `by` (:gh:`147` by `Lukas Gemein`_)
- Adding a preprocessor that realizes a filterbank:
  :func:`braindecode.datautil.filterbank` (:gh:`158` by `Lukas Gemein`_)
- Removing code duplicate in BaseDataset and WindowsDataset (:gh:`159` by `Lukas
  Gemein`_)
- Only load data if needed during preprocessing (e.g., allow timecrop without loading)
  (:gh:`164` by `Robin Tibor Schirrmeister`_)
- Adding option to sort filtered channels by frequency band for the filterbank in
  :func:`braindecode.datautil.filterbank` (:gh:`185` by `Lukas Gemein`_)
- Adding the USleep model :class:`braindecode.models.USleep` (:gh:`282` by `Théo
  Gnassounou`_ and `Omar Chehab`_)
- Adding :class:`braindecode.models.SleepStagerEldele2021` and
  :class:`braindecode.models.SleepStagerBlanco2020` models for sleep staging (:gh:`341`
  by `Divyesh Narayanan`_)

Bugs
====

- Amplitude gradients are correctly computed for layers with multiple filters (before,
  they were accidentally summed over all previous filters in the layer) (:gh:`167` by
  `Robin Tibor Schirrmeister`_)
- :func:`braindecode.models.get_output_shape` and
  :func:`braindecode.visualization.compute_amplitude_gradients` assume 3d, not 4d inputs
  (:gh:`166` by `Robin Tibor Schirrmeister`_)
- Fixing windower functions when the continuous data has been cropped (:gh:`152` by
  `Hubert Banville`_)
- Fixing incorrect usage of recording ids in TUHAbnormal (:gh:`146` by `Lukas Gemein`_)
- Adding check for correct input dimensions (4d) in TCN (:gh:`169` by `Lukas Gemein`_)
- Fixing :func:`braindecode.datautil.create_windows_from_events` when `window_size` is
  not given but there is a ``trial_stop_offset_samples`` (:gh:`148` by `Lukas Gemein`_)
- Fixing :meth:`braindecode.classifier.EEGClassifier.predict_proba` and
  :meth:`braindecode.regressor.EEGRegressor.predict` behavior in the cropped mode
  (:gh:`171` by `Maciej Śliwowski`_)
- Freeze torch random generator for scoring functions for reproducibility (:gh:`155` by
  `Robin Tibor Schirrmeister`_)
- Make EEGResNet work for ``final_pool_length='auto'`` (:gh:`223` by `Robin Tibor
  Schirrmeister`_ and `Maciej Śliwowski`_)

API changes
===========

- Preprocessor classes :class:`braindecode.datautil.MNEPreproc` and
  :class:`braindecode.datautil.NumpyPreproc` are deprecated in favor of
  :class:`braindecode.datautil.Preprocessor` (:gh:`197` by `Hubert Banville`_)
- Parameter `stop_offset_samples` of
  :func:`braindecode.datautil.create_fixed_length_windows` must now be set to `None`
  instead of 0 to indicate the end of the recording (:gh:`152` by `Hubert Banville`_)


Authors
========

.. _Daria Agafonova: https://github.com/viranovskaya
.. _Arnaud Delorme: https://github.com/arnodelorme
.. _Arslan Shafique: https://github.com/arslan-shafique
.. _Anton Soloviev: https://github.com/antonsoo
.. _Hubert Banville: https://github.com/hubertjb
.. _Robin Tibor Schirrmeister: https://github.com/robintibor
.. _Lukas Gemein: https://github.com/gemeinl
.. _Maciej Śliwowski: https://github.com/sliwy
.. _Daniel Wilson: https://github.com/dcwil
.. _Henrik Bonsmann: https://github.com/HenrikBons
.. _Vytautas Jankauskas: https://github.com/vytjan
.. _Théo Gnassounou: https://github.com/Tgnassou
.. _Omar Chehab: https://github.com/l-omar-chehab
.. _Divyesh Narayanan: https://github.com/Div12345
.. _Alex Gramfort: http://alexandre.gramfort.net
.. _Cedric Rommel: https://cedricrommel.github.io
.. _Simon Brandt: https://github.com/sbbrandt
.. _Thomas Moreau: https://tommoral.github.io
.. _Mohammed Fattouh: https://github.com/MFattouh
.. _Pierre Guetschel: https://github.com/PierreGtch
.. _Mohammad Javad D: https://github.com/javadbayazi
.. _Bruno Aristimunha: https://github.com/bruAristimunha
.. _Martin Wimpff: https://github.com/martinwimpff
.. _Ghaith Bouallegue: https://github.com/GhBlg
.. _Denis A. Engemann: https://github.com/dengemann
.. _Oskar Størmer: https://github.com/ostormer
.. _Matthieu Terris: https://github.com/matthieutrs
.. _Yonghao Song: https://github.com/eeyhsong
.. _Marco Zamboni: https://github.com/ZamboniMarco99
.. _Sara Sedlar: https://github.com/Sara04
.. _Bruna Lopes: https://github.com/brunaafl
.. _Sylvain Chevallier: https://github.com/sylvchev
.. _Remi Delbouys: https://github.com/remidbs
.. _Valentin Iovene: https://github.com/tgy
.. _Yassine El Ouahidi: https://github.com/elouayas
.. _John Muradeli: https://github.com/OverLordGoldDragon/
.. _Gustavo Rodrigues: https://github.com/gustavohenriquesr
.. _Aphel: https://github.com/itsaphel
.. _Young Truong: https://github.com/dungscout96
.. _Lucas Heck: https://github.com/lucas-heck
.. _Ganasekhar Kalla: https://github.com/Ganasekhar-gif
.. _Hamdi Altaheri: https://github.com/Altaheri
.. _José Mauricio: https://github.com/josemaurici
.. _Can Han: https://github.com/hancan16
.. _Christian Kothe: https://github.com/chkothe
.. _Kuntal Kokate: https://github.com/Kkuntal990
.. _GalAshkenazi1: https://github.com/GalAshkenazi1
.. _Matthew Chen: https://github.com/MatthewChen37
.. _Michele Romani: https://github.com/BRomans
.. _Jonathan Dan: https://github.com/jon-dan
.. _Jonathan Lys: https://github.com/jonathanlys01
.. _Thorir Mar Ingolfsson: https://github.com/Thoriri
.. _Aniela Bulicz: https://github.com/AryaDro
.. _Mattew Chew: https://github.com/MatthewChen37
.. _Aman Srivastava: https://github.com/aman-coder03
.. _Sarthak Tayal: https://github.com/tayal-sarthak
.. _Vandit Shah: https://github.com/ShahVandit
.. _Léo Burgund: https://github.com/leob000
.. _Adam Mounir: https://github.com/adammounir
.. _Yiheng Li: https://github.com/YihengLi-1
.. _Fashad Ahmed: https://github.com/Fashad-Ahmed
.. _Bhargav Kowshik: https://github.com/bkowshik
.. _Jon Huml: https://github.com/jonathanhuml
.. _Azra Bano: https://github.com/azrabano23
.. _Aditya Singh: https://github.com/adityasingh2400
.. _Julien Gadonneix: https://github.com/julien-gadonneix
.. _Li Qing: https://github.com/qinxwew
.. _Mahir Jain: https://github.com/mahirjain01
.. _Arthur031221: https://github.com/Arthur031221
.. _Raghav Rathi: https://github.com/raghav-rathi

.. _lindicaphxag-tech: https://github.com/lindicaphxag-tech
.. _Seáic Mac Murchadha: https://github.com/seaic-mac-murchadha
.. _Bhargav Kowshik: https://github.com/bkowshik
.. _Mark Santos: https://www.markstudios.com
.. _Hamza Abdelhedi: https://github.com/BabaSanfour
.. _sixty-66: https://github.com/sixty-66
.. _Axel Coiffard-Donaty: https://github.com/AxelNoun
.. _Jiazhen Hong: https://github.com/Jiazhen-Hong
.. _Chen-Yang Su: https://github.com/chenyangsu
.. _Dongyang Li: https://github.com/dongyangli-del
.. _Kuber Shahi: https://github.com/kubershahi
.. _Ilia Semenkov: https://github.com/ivsemenkov
.. _Wang Chenzhang: https://github.com/heitiane-wcz
.. _Ranjan Sharma: https://github.com/Konseptt
.. _Sinhal Joshi: https://github.com/Zephyr4772
.. _Muhammad Hassaan: https://github.com/hassaanch23
