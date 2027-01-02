.. _api_reference:

###########################
 Braindecode API Reference
###########################

.. automodule:: braindecode
    :no-members:
    :no-inherited-members:

********
 Models
********

All architectures in Braindecode are implemented as PyTorch :py:class:`torch.nn.Module`
classes for classification, regression, sleep staging, seizure detection, and
representation learning across EEG, iEEG, MEG, fNIRS, and sEMG.

You can :ref:`export any model in the catalog to ONNX <onnx_export>` and run it with
ONNX Runtime on devices without PyTorch.

Every model uses standardized signal-geometry parameters:

- :fa:`shapes` ``n_outputs``: Number of labels or outputs of the model.
- :fa:`wave-square` ``n_chans``: Number of EEG channels.
- :fa:`clock` ``n_times``: Number of time points of the input window.
- :fa:`wifi` ``sfreq``: Sampling frequency of the EEG recordings.
- (:fa:`clock`/ :fa:`wifi`\) ``input_window_seconds``: Length of the input window in
  seconds.
- :fa:`info-circle` ``chs_info``: Information about each individual EEG channel. Refer
  to :class:`mne.Info` (see its ``"chs"`` field for details).

All the models assume that the input data is a 3D tensor of shape ``(batch_size,
n_chans, n_times)``, and some models also accept a 4D tensor of shape ``(batch_size,
n_chans, n_times, n_epochs)``, in case of cropped model.

All the models are implemented as subclasses of
:py:class:`~braindecode.models.EEGModuleMixin`, which is a base class for all EEG models
in Braindecode. The :class:`~braindecode.models.EEGModuleMixin` class provides a common
interface for all EEG models and can derive variable names when needed.

.. important::

    **Hugging Face Hub Integration**

    All models in braindecode naturally possess the capability to push and pull from the
    Hugging Face Hub through inheritance from
    :class:`~huggingface_hub.PyTorchModelHubMixin`. This allows you to:

    - **Load pre-trained models** from the Hub using
      ``Model.from_pretrained("repo_id")``
    - **Share your trained models** with the community using
      ``model.push_to_hub("repo_id")``
    - **Version control your models** with git-like versioning on the Hub

    To enable this functionality, install braindecode with Hub support:

    ::

        pip install "braindecode[hub]"

    **Available pre-trained models:**

    Some models have pre-trained weights available on the Hugging Face Hub or are
    compatible with released checkpoints:

    .. currentmodule:: braindecode.models

    - :class:`AXON` - Axis-factorized EEG foundation model with pre-trained weights
    - :class:`BaRISTA` - Multi-scale spatial intracranial EEG foundation model with
      pre-trained weights
    - :class:`BBL` - MEG foundation encoder from *The Brain's Bitter Lesson* with
      pre-trained weights
    - :class:`BENDR` - Foundation model with pre-trained weights
    - :class:`BIOT` - Foundation model with pre-trained weights
    - :class:`BrainBERT` - Intracranial (sEEG/iEEG) foundation model with pre-trained
      weights
    - :class:`BrainOF` - EEG, MEG and fMRI foundation model for any channel count and
      window length, with pre-trained weights
    - :class:`BrainOmni` and :class:`BrainTokenizer` - Unified EEG/MEG foundation model
      and sensor-conditioned tokenizer with pre-trained weights
    - :class:`Brant` - Intracranial (sEEG/ECoG) foundation model with pre-trained
      weights
    - :class:`CBraMod` - Criss-Cross Transformer model with pre-trained weights
    - :class:`CodeBrain` - Scalable EEG pre-training with temporal and spectral code
      prediction
    - :class:`CORTEG` - ST-EEGFormer adapted to intracranial ECoG by electrode position,
      with a high-gamma token stream
    - :class:`CSBrain` - Cross-scale spatiotemporal brain foundation model with
      structured sparse attention
    - :class:`DIVER1` - Any-variate EEG and intracranial foundation model with
      pre-trained weights
    - :class:`DuIN` - Subject-adaptive sEEG masked-autoencoder model with pre-trained
      weights
    - :class:`EEGDINO` - Self-distillation EEG foundation model with pre-trained weights
    - :class:`EEGPT` - Pretrained transformer for universal EEG
    - :class:`EpiNT` - Channel-independent epilepsy EEG/iEEG foundation model compatible
      with released weights
    - :class:`GeoNIRS` - Geometry-conditioned fNIRS foundation model with pre-trained
      weights
    - :class:`UniversalBrainModel` - EEG, MEG, iEEG, fNIRS and fMRI encoder with patch
      and register tokens.
    - :class:`Guetschel2026` - 58 MAE/JEPA encoders sharing one backbone, from the EEG
      masking-geometry study
    - :class:`JungMAE` - Masked autoencoder for fNIRS with pre-trained weights
    - :class:`Labram` - Large Brain Model with pre-trained weights
    - :class:`LUNA` - Universal EEG embedding model with pre-trained weights
    - :class:`MAPA` - Masked autoencoder for intracranial EEG with anatomical priors
    - :class:`MEGGPT` - Source-space causal MEG foundation model with pre-trained
      weights
    - :class:`MEGXL` - Long-context criss-cross MEG foundation model with pre-trained
      weights
    - :class:`MIRepNet` - Motor-imagery pre-trained model
    - :class:`MtReNIRS` - Montage-aware rotary-transformer fNIRS foundation model with
      pre-trained weights
    - :class:`MVPFormer` - Multi-scale wavelet intracranial EEG foundation model
      compatible with released weights
    - :class:`NeuroPose` - sEMG-to-hand-pose encoder-decoder with pre-trained weights
    - :class:`NeuroRVQ` - Multi-scale biosignal tokenizer foundation model
    - :class:`NeuroRVQTokenizer` - Residual vector quantization EEG tokenizer
    - :class:`NICE` - Contrastive EEG/MEG image-decoding encoder compatible with
      released weights
    - :class:`PopulationTransformer` - Self-supervised intracranial population
      transformer (PopT) with pre-trained weights
    - :class:`Pratibha2` - Dense-attention EEG foundation model with pre-trained weights
    - :class:`REVE` - EEG foundation model with pre-trained weights
    - :class:`SAMBA` - Coordinate-driven Mamba-2 EEG foundation model with pre-trained
      weights
    - :class:`SignalJEPA` - Self-supervised learning model with pre-trained weights
    - :class:`SleepFM` and :class:`SleepFMStager` - Multimodal PSG foundation encoder
      and token-wise sleep-staging model compatible with the authors' CC BY-NC
      checkpoints
    - :class:`STEEGFormer` - ViT-MAE EEG foundation model with braindecode-format
      re-hosted weights
    - :class:`TFMTokenizer` - Time-frequency motif EEG tokenizer with pre-trained
      weights
    - :class:`TinyMyo` - Small sEMG foundation model with pre-trained weights
    - :class:`VEMG2Pose` - Streaming sEMG-to-hand-pose model with pre-trained weights
    - :class:`ZUNA` - Montage-agnostic EEG foundation model with pre-trained weights

    **Example - Loading a pre-trained model:**

    .. code-block:: python

        from braindecode.models import BIOT

        # Load pre-trained BIOT model from Hugging Face Hub
        model = BIOT.from_pretrained("braindecode/biot-pretrained-prest-16chs")

        # Use for your EEG classification task
        # ... your code here ...

    **Example - Pushing your trained model:**

    .. code-block:: python

        from braindecode.models import EEGNeX

        # Train your model
        model = EEGNeX(n_chans=22, n_outputs=4, n_times=1000)
        # ... training code ...

        # Push to the Hub (requires huggingface-cli login)
        model.push_to_hub(
            repo_id="username/my-eegnex-model", commit_message="Initial model upload"
        )

    For more details, see the :class:`~braindecode.models.EEGModuleMixin` documentation
    and the :ref:`hub-integration` tutorial.

:note: Model configs are generated with Pydantic, a core dependency. With the optional
    ``braindecode[typing]`` extra (``numpydantic`` and ``exca``), the channel positions
    in ``chs_info`` are validated as typed 12-element arrays.

:py:mod:`braindecode.models.base`:

.. currentmodule:: braindecode.models

.. autosummary::
    :toctree: generated/

     EEGModuleMixin

:py:mod:`braindecode.models`:

.. currentmodule:: braindecode.models

.. start-model-list

.. autosummary::
    :toctree: generated/

     ATCNet
     ATMS
     AttentionBaseNet
     AttnSleep
     AXON
     BaRISTA
     BBL
     BDTCN
     BENDR
     BIOT
     BrainBERT
     BrainModule
     BrainOF
     BrainOmni
     BrainTokenizer
     Brant
     CareSleepNet
     CBraMod
     CodeBrain
     ContraWR
     CORTEG
     CSBrain
     CTNet
     DANCE
     Deep4Net
     DeepSleepNet
     DeepSOZ
     DGCNN
     DIVER1
     DuIN
     EEGCLIP
     EEGConformer
     EEGDINO
     EEGInceptionERP
     EEGInceptionMI
     EEGITNet
     EEGMiner
     EEGNet
     EEGNeX
     EEGPT
     EEGSimpleConv
     EEGSym
     EEGTCNet
     EEGX
     EMG2QwertyNet
     EpiNT
     FBCNet
     FBLightConvNet
     FBMSNet
     FNIRS4D
     FNIRSCNN1D
     FNIRSNet
     FNIRSPreT
     FNIRST
     GCNsNet
     GeoNIRS
     Guetschel2026
     IFNet
     JungMAE
     Labram
     LISA
     LUNA
     MAPA
     MEDFormer
     MEGGPT
     MEGXL
     MetaNeuromotorHand
     MIRepNet
     MSCFormer
     MSVTNet
     MtReNIRS
     MVPFormer
     NeuroPose
     NeuroRVQ
     NeuroRVQTokenizer
     NICE
     PBT
     PopulationTransformer
     Pratibha2
     ResBiLSTM
     REVE
     SAMBA
     SCCNet
     SeizureTransformer
     SensingDynamics
     ShallowFBCSPNet
     SignalJEPA
     SignalJEPA_Contextual
     SignalJEPA_PostLocal
     SignalJEPA_PreLocal
     SincShallowNet
     SleepFM
     SleepFMStager
     SleepStagerBlanco2020
     SleepStagerChambon2018
     SPARCNet
     SSTDPN
     STEEGFormer
     SyncNet
     TCCNet
     TCFormer
     TFMTokenizer
     TFMTokenizerOutput
     TIDNet
     TinyMyo
     TMSANet
     TSception
     UniversalBrainModel
     USleep
     VEMG2Pose
     ZUNA

.. end-model-list

.. _onnx_export:

Export a model to ONNX
======================

Use PyTorch 2.11 or later for the full catalog. Install the exporter with ``pip install
onnx onnxscript`` and add ``onnxruntime`` to run the saved graph. Load your trained
checkpoint before calling :func:`export_onnx` to include its weights.

.. code-block:: python

    from braindecode.models import EEGNet, export_onnx

    model = EEGNet(n_chans=3, n_times=1000, n_outputs=2)
    export_onnx(model, "eegnet.onnx")

Shapes are fixed by default. After ``adapt_input``, pass a representative
``example_input``. Initialize codebooks and fit GCNsNet's graph and classifier before
export. For flat or collinear signals, construct ``MetaNeuromotorHand`` with
``portable_matrix_log=True`` before loading weights. This can change predictions.
Compare the graph with PyTorch on your own signals.

.. autosummary::
    :toctree: generated/

    export_onnx

DIVER-1 recording metadata
==========================

.. autofunction:: braindecode.models.diver1.channel_metadata_from_chs_info

REVE masking
============

.. autofunction:: braindecode.models.reve.reve_block_masks

Model utilities
===============

.. currentmodule:: braindecode.models

.. autosummary::
    :toctree: generated/

    build_model_config
    extract_channel_locations_from_chs_info
    positions_from_chs_info

*********
 Modules
*********

:py:mod:`braindecode.modules`:

This module contains the building blocks for Braindecode models. It contains activation
functions, convolutional layers, attention mechanisms, filter banks, and other
utilities.

.. currentmodule:: braindecode.modules

Activation
==========

These modules wrap specialized activation functions—e.g., safe logarithms for numerical
stability.

:py:mod:`braindecode.modules.activation`:

.. autosummary::
    :toctree: generated/activation
    :template: class_in_subdir

    GatedLinearUnit
    LogActivation
    SafeLog
    SmoothMaximumUnit
    Square

Attention
=========

These modules implement various attention mechanisms, including multi'head attention and
squeeze and excitation layers.

:py:mod:`braindecode.modules.attention`:

.. autosummary::
    :toctree: generated/attention
    :template: class_in_subdir

    CAT
    CBAM
    ECA
    FCA
    GCT
    SRM
    CATLite
    CrissCrossTransformerEncoderLayer
    EncNet
    GatherExcite
    GSoP
    MultiHeadAttention
    SqueezeAndExcitation

Blocks
======

These modules are specialized building blocks for neural networks, including multi'layer
perceptrons (MLPs) and inception blocks.

:py:mod:`braindecode.modules.blocks`:

.. autosummary::
    :toctree: generated/blocks
    :template: class_in_subdir

    MLP
    TimmAttention
    TimmMlp
    FeedForwardBlock
    InceptionBlock
    PatchTokenizer
    TDSConvEncoder

Channels
========

The channel layer behind ``channel_strategy=`` (see :ref:`channel-strategies`).

:py:mod:`braindecode.modules.channels`:

.. autosummary::
    :toctree: generated/channels
    :template: class_in_subdir

    ChannelLayer

.. autosummary::
    :toctree: generated/channels
    :template: function_in_subdir

    resolve_channel_positions

Convolution
===========

These modules implement constraints convolutional layers, including depthwise
convolutions and causal convolutions. They also include convolutional layers with
constraints and pooling layers.

:py:mod:`braindecode.modules.convolution`:

.. autosummary::
    :toctree: generated/convolution
    :template: class_in_subdir

    AvgPool2dWithConv
    CausalConv1d
    ChebyshevGraphConv
    CombinedConv
    Conv1dWithConstraint
    Conv2dWithConstraint
    DepthwiseConv2d

DANCE
=====

Dilated convolutional front end and Perceiver latent bottleneck from
:class:`~braindecode.models.DANCE`.

:py:mod:`braindecode.modules.dance_modules`:

.. autosummary::
    :toctree: generated/dance_modules
    :template: class_in_subdir

    Perceiver
    SimpleConv

Filter
======

These modules implement Filter Bank as Layer and generalizer Gaussian layer.

:py:mod:`braindecode.modules.filter`:

.. autosummary::
    :toctree: generated/filter
    :template: class_in_subdir

    FilterBankLayer
    GeneralizedGaussianFilter

Layers
======

These modules implement various types of layers, including dropout layers, normalization
layers, and time'distributed layers. They also include layers for handling different
input shapes and dimensions.

:py:mod:`braindecode.modules.layers`:

.. autosummary::
    :toctree: generated/layers
    :template: class_in_subdir

    ChannelMerger
    Chomp1d
    DropPath
    PostNormResidual
    PreNormBlock
    PreNormTransformerBlock
    PostNormTransformerBlock
    LearnedPositionalEncoding
    SinusoidalPositionalEncoding
    Residual
    Ensure4d
    FourierEmb
    SqueezeFinalOutput
    SubjectLayers
    TimeDistributed

Linear
======

These modules implement linear layers with various constraints and initializations. They
include linear layers with max'norm constraints and linear layers with specific
initializations.

:py:mod:`braindecode.modules.linear`:

.. autosummary::
    :toctree: generated/linear
    :template: class_in_subdir

    LinearWithConstraint
    MaxNormLinear

Parametrization
===============

Max-norm weight parametrizations for linear and convolutional layers.

:py:mod:`braindecode.modules.parametrization`:

.. autosummary::
    :toctree: generated/parametrization
    :template: class_in_subdir

    MaxNorm
    MaxNormParametrize

Quantization
============

These modules implement the vector quantizers of the tokenizer models, such as
:class:`~braindecode.models.NeuroRVQTokenizer`.

:py:mod:`braindecode.modules.quantization`:

.. autosummary::
    :toctree: generated/quantization
    :template: class_in_subdir

    EMACodebook
    VectorQuantizer
    ResidualVectorQuantizer

SEANet
======

The EnCodec SEANet convolutional encoder and decoder, with their blocks, shared by the
codec models (BrainOmni, BBL).

:py:mod:`braindecode.modules.seanet`:

.. autosummary::
    :toctree: generated/seanet
    :template: class_in_subdir

    SEANetConv1d
    SEANetConvTranspose1d
    SEANetDecoder
    SEANetEncoder
    SEANetLSTM
    SEANetResBlock

Spatial-temporal
================

The attention block that works over time with rotary positions on one half of the
features and over the channels on the other, shared by BrainOmni and MEGXL.

:py:mod:`braindecode.modules.spatial_temporal`:

.. autosummary::
    :toctree: generated/spatial_temporal
    :template: class_in_subdir

    SpatialTemporalBlock

Stats
=====

These modules implement statistical layers, including layers for calculating the mean,
standard deviation, and variance of input data. They also include layers for calculating
the log power and log variance of input data. Mostly used on FilterBank models.

:py:mod:`braindecode.modules.stats`:

.. autosummary::
    :toctree: generated/stats
    :template: class_in_subdir

    ChannelScaler
    StatLayer

.. autosummary::
    :toctree: generated/stats

    LogPowerLayer
    LogVarLayer
    MaxLayer
    MeanLayer
    StdLayer
    VarLayer

Utilities
=========

These modules implement various utility functions and classes for change to cropped
model.

:py:mod:`braindecode.modules.util`:

.. autosummary::
    :toctree: generated/util
    :template: function_in_subdir

    aggregate_probas

Wrappers
========

Use :class:`Expression` to apply a callable during the forward pass.

.. raw:: html

    <span id="braindecode.modules.IntermediateOutputWrapper"></span>
    <span id="braindecode.modules.IntermediateOutputWrapper.forward"></span>

Braindecode 2.2 removed ``IntermediateOutputWrapper``. To inspect intermediate
activations, attach a :meth:`~torch.nn.Module.register_forward_hook` to the layer of
interest. For older code, see the `2.1 wrapper documentation
<https://braindecode.org/2.1/generated/wrapper/braindecode.modules.IntermediateOutputWrapper.html>`__.

:py:mod:`braindecode.modules.wrapper`:

.. autosummary::
    :toctree: generated/wrapper
    :template: class_in_subdir

    Expression

************
 Functional
************

:py:mod:`braindecode.functional`:

.. currentmodule:: braindecode.functional

The functional module contains various functions that can be used like functional API.

.. autosummary::
    :toctree: generated

     check_ch_mask
     check_n_chans
     daubechies_filters
     derivation_matrix
     drop_path
     dwt_max_level
     exact_derivation
     fft_conv1d
     glorot_weight_zero_bias
     hilbert_freq
     identity
     iou_1d
     masked_group_norm
     masked_mean
     pack_channels
     pad_or_crop_to_patches
     pairwise_iou_1d
     patch_count
     plv_time
     prefer_fft_conv
     rescale_parameter
     init_weights_
     apply_rotary
     robust_scale
     rotary_angles
     rotary_frequencies
     rotate_half
     rotate_pairs
     safe_log
     scaled_dot_product_attention
     sinusoidal_positional_encoding
     spectral_input
     square
     unpack_channels
     wavelet_decomposition
     zscore

**********
 Datasets
**********

:py:mod:`braindecode.datasets`:

.. currentmodule:: braindecode.datasets

Pytorch Datasets structure for common EEG datasets, and function to create the dataset
from several different data formats. The options available are: `Numpy Arrays`, `MNE
Raw` and `MNE Epochs`.

Base classes
============

.. autosummary::
    :toctree: generated/

     BaseConcatDataset
     RecordDataset
     RawDataset
     EEGWindowsDataset
     WindowsDataset

Common Datasets
===============

.. autosummary::
    :toctree: generated/

     BCICompetitionIVDataset4
     BNCI2014_001
     CHBMIT
     HGD
     MOABBDataset
     NMT
     SleepPhysionet
     SIENA
     SleepPhysionetChallenge2018
     TUH
     TUHAbnormal
     TUHEvents

Batch collation
===============

.. autosummary::
    :toctree: generated/

     pad_channels_collate

Cross-validation splitting
==========================

.. autosummary::
    :toctree: generated/

     create_grouped_folds
     validate_group_disjointness

Dataset Builders Functions
==========================

Functions to create datasets from different data formats

.. currentmodule:: braindecode.datasets

.. autosummary::
    :toctree: generated/

     create_from_X_y
     create_from_mne_raw
     create_from_mne_epochs

BIDS Integration
----------------

:py:mod:`braindecode.datasets.bids`:

The BIDS subpackage provides tools for working with BIDS-formatted EEG data, including
dataset loading and Hugging Face Hub push/pull functionality.

.. currentmodule:: braindecode.datasets.bids

.. autosummary::
    :toctree: generated/

     BIDSDataset
     BIDSEpochsDataset
     BIDSIterableDataset
     HubDatasetMixin

Preprocessing
=============

:py:mod:`braindecode.preprocessing`:

.. currentmodule:: braindecode.preprocessing

Core Functions
==============

.. autosummary::
    :toctree: generated/

     preprocess
     Preprocessor
     create_windows_from_events
     create_fixed_length_windows
     create_windows_from_target_channels
     exponential_moving_demean
     exponential_moving_standardize
     filterbank

Reviewing independent components
================================

.. autosummary::
    :toctree: generated/

     ICLabel

Use :class:`ICLabel` to review seven probabilities per EEG component before windowing.
For the default network, MNE-ICALabel also provides ``iclabel_label_components(inst,
ica, inplace=False)``. For a specific eye or heart artifact with a reference channel,
MNE's ``ICA.find_bads_eog`` or ``ICA.find_bads_ecg`` can instead rank components against
the reference. Inspect candidates before applying exclusions. Keep the ICA fit and any
data-driven selection of thresholds within the training split when evaluating an
inductive decoder.

.. _channel_scaling_preprocessing:

Scaling EEG epochs
------------------

For NumPy epochs, reshape each channel and window into a row of time samples.
Scikit-learn can then normalize each row to unit length or scale it by a percentile
range.

.. code-block:: python

    from sklearn.preprocessing import normalize, robust_scale

    rows = X.reshape(-1, X.shape[-1])  # X has shape (epochs, channels, time)
    unit = normalize(rows, norm="l2").reshape(X.shape)
    robust = robust_scale(rows, axis=1, quantile_range=(10, 90)).reshape(X.shape)

Use ``norm="l1"`` or ``norm="max"`` for L1 or max-absolute scaling. For mean-centering,
use :func:`sklearn.preprocessing.scale` with ``axis=1`` and ``with_std=False``. To learn
one transform per channel across training epochs, fit the estimator through MNE once per
training split.

.. code-block:: python

    from mne.decoding import UnsupervisedSpatialFilter
    from sklearn.preprocessing import QuantileTransformer

    scaler = UnsupervisedSpatialFilter(QuantileTransformer(), average=False)
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

:class:`sklearn.preprocessing.PowerTransformer` works in the same pipeline for
Yeo–Johnson or, on strictly positive data, Box–Cox scaling.

These normalizations take statistics from many windows, so they belong in preprocessing
rather than in a model:

- :class:`mne.decoding.Scaler` with ``scalings="mean"`` or ``"median"`` fits one
  standard or robust scaler per channel on all training epochs and time points.
- :func:`~braindecode.preprocessing.exponential_moving_standardize` standardizes each
  sample with running statistics of the past samples only.
- Euclidean alignment (He and Wu, 2018, https://arxiv.org/abs/1808.05464) whitens each
  session with its mean spatial covariance; the REVE sparse-autoencoder example applies
  MOABB's ``EuclideanAlignment``. ``pyriemann.transfer.TLCenter`` recenters covariance
  matrices in the same way.

EEGPrep Pipeline
================

.. autosummary::
    :toctree: generated/

     EEGPrep
     ReinterpolateRemovedChannels
     RemoveBadChannels
     RemoveBadChannelsNoLocs
     RemoveBadWindows
     RemoveBursts
     RemoveCommonAverageReference
     RemoveDCOffset
     RemoveDrifts
     RemoveFlatChannels

Signal Processing
=================

.. autosummary::
    :toctree: generated/

     Resample
     Resampling
     Filter
     FilterData
     NotchFilter
     SavgolFilter
     ApplyHilbert
     Rescale
     OversampledTemporalProjection

Channel Management
==================

.. autosummary::
    :toctree: generated/

     Pick
     PickChannels
     PickTypes
     DropChannels
     AddChannels
     CombineChannels
     RenameChannels
     ReorderChannels
     SetChannelTypes
     InterpolateBads
     InterpolateTo
     InterpolateBridgedElectrodes
     ComputeBridgedElectrodes
     EqualizeChannels
     EqualizeBads
     FindBadChannelsLof

Reference & Montage
===================

.. autosummary::
    :toctree: generated/

     SetEEGReference
     SetBipolarReference
     AddReferenceChannels
     SetMontage

SSP Projections
===============

.. autosummary::
    :toctree: generated/

     AddProj
     ApplyProj
     DelProj

Data Transformation
===================

.. autosummary::
    :toctree: generated/

     Crop
     CropByAnnotations
     ComputeCurrentSourceDensity
     FixStimArtifact
     MaxwellFilter
     RealignRaw
     RegressArtifact

Artifact Detection & Annotation
===============================

.. autosummary::
    :toctree: generated/

     AnnotateAmplitude
     AnnotateBreak
     AnnotateMovement
     AnnotateMuscleZscore
     AnnotateNan

Metadata & Configuration
========================

.. autosummary::
    :toctree: generated/

     Anonymize
     SetAnnotations
     SetMeasDate
     AddEvents
     FixMagCoilTypes
     ApplyGradientCompensation

************
 Data Utils
************

:py:mod:`braindecode.datautil`:

.. currentmodule:: braindecode.datautil

.. autosummary::
    :toctree: generated/

     save_concat_dataset
     load_concat_dataset
     infer_signal_properties

**********
 Samplers
**********

Samplers that can used to sample EEG data for training and testing and to create batches
of data, used on Self'Supervised Learning and other tasks.

:py:mod:`braindecode.samplers`:

.. currentmodule:: braindecode.samplers

.. autosummary::
    :toctree: generated/

     GroupedBatchSampler
     RecordingSampler
     DistributedRecordingSampler
     SequenceSampler
     RelativePositioningSampler
     DistributedRelativePositioningSampler
     BalancedSequenceSampler

.. _augmentation_api:

**************
 Augmentation
**************

The augmentation module follow the pytorch transforms API. It contains transformations
that can be applied to EEG data. The transformations can be used to augment the data
during training, which can help improve the performance of the model. The
transformations can be applied to the data in a variety of ways, including time'domain
transformations, frequency'domain transformations, and spatial transformations.

:py:mod:`braindecode.augmentation`:

.. currentmodule:: braindecode.augmentation

.. autosummary::
    :toctree: generated/

     Transform
     IdentityTransform
     Compose
     AugmentedDataLoader
     TimeReverse
     SignFlip
     FTSurrogate
     ChannelsShuffle
     ChannelsDropout
     GaussianNoise
     ChannelsSymmetry
     SmoothTimeMask
     BandstopFilter
     FrequencyShift
     SensorsRotation
     SensorsZRotation
     SensorsYRotation
     SensorsXRotation
     Mixup
     CutMix

     LabelSmoothing
     SegmentationReconstruction
     MaskEncoding
     AmplitudeScale
     BandRotation
     ChannelsReref
     TrivialAugment

The functional augmentation API contains the same transformations as the transforms API,
but they are implemented as functions.

:py:mod:`braindecode.augmentation.functional`:

.. currentmodule:: braindecode.augmentation.functional

.. autosummary::
    :toctree: generated/

     identity
     time_reverse
     sign_flip
     ft_surrogate
     channels_dropout
     channels_shuffle
     channels_permute
     gaussian_noise
     smooth_time_mask
     bandstop_filter
     frequency_shift
     sensors_rotation
     mixup
     cutmix

     label_smoothing
     segmentation_reconstruction
     mask_encoding
     amplitude_scale
     channels_rereference

************
 Classifier
************

Skorch wrapper for braindecode models. The skorch wrapper allows to use braindecode
models with scikit'learn API.

:py:mod:`braindecode.classifier`:

.. currentmodule:: braindecode.classifier

.. autosummary::
    :toctree: generated/

     EEGClassifier

***********
 Regressor
***********

Skorch wrapper for braindecode models focus on regression tasks. The skorch wrapper
allows to use braindecode models with scikit'learn API.

:py:mod:`braindecode.regressor`:

.. currentmodule:: braindecode.regressor

.. autosummary::
    :toctree: generated/

     EEGRegressor

**********
 Training
**********

Training module contains functions and classes for training and evaluating EEG models.
It is inside the Classifier and Regressor skorch classes, and it is used to train the
models and evaluate their performance.

:py:mod:`braindecode.training`:

.. currentmodule:: braindecode.training

.. autosummary::
    :toctree: generated/

     CroppedLoss
     TimeSeriesLoss
     DanceLoss
     info_nce
     CroppedTrialEpochScoring
     CroppedTimeSeriesEpochScoring
     PostEpochTrainScoring
     mixup_criterion
     trial_preds_from_window_preds
     predict_trials
     iter_trial_predictions
     iter_trial_prediction_chunks
     TrialPredictionChunk
     f1_event
     szcore_event_scores

The section :ref:`cropped-inference` of the cropped decoding tutorial runs the trial
functions on a trained model.

*******
 Utils
*******

Functions available in braindecode util module.

:py:mod:`braindecode.util`:

.. currentmodule:: braindecode.util

.. autosummary::
    :toctree: generated/

     set_random_seeds
     resolve_montage_name
     channel_type_of

***************
 Visualization
***************

Tools for opening up trained EEG decoders: per-trial attribution maps, sanity-check
protocols that probe whether those maps reflect what the model actually learned,
attribution-quality metrics, topographic projection, and confusion-matrix plotting.

The end-to-end workflow tracks the EEG-XAI benchmark of Sujatha Ravindran &
Contreras-Vidal (Sci Rep 2023, DOI `10.1038/s41598-023-43871-8
<https://pmc.ncbi.nlm.nih.gov/articles/PMC10584975/>`_): compute attributions, randomize
labels and weights, score the resulting maps against the trained-model reference, and
decide which methods are trustworthy on your data. See the :ref:`interpretability
tutorial <interpretability-tutorial>` for a worked example on BCI IV 2a.

:py:mod:`braindecode.visualization`:

.. currentmodule:: braindecode.visualization

Time-domain attribution
=======================

These `Captum <https://captum.ai/>`_ wrappers compute one attribution map per trial.
Install the optional dependency with ``pip install braindecode[viz]``. Input-space
methods return a tensor with the spatial shape of ``x``. :func:`layer_grad_cam` returns
``(batch, n_times)`` for a layer with one spatial axis, such as a one-dimensional
convolution, and ``(batch, n_chans, n_times)`` for a layer with two; see its docstring
for the axis order this assumes.

.. autosummary::
    :toctree: generated/

     saliency
     input_x_gradient
     integrated_gradients
     layer_grad_cam
     guided_backprop
     deconvolution
     deep_lift
     lrp

Frequency-domain attribution
============================

Gradient of each model output with respect to the **amplitude spectrum** of the input —
a complement to the time-domain methods that makes oscillatory contributions (e.g.
alpha/beta motor imagery) visible directly in the topomap. Implemented in pure PyTorch
via ``rfft``/``irfft`` round-tripping; no captum needed.

.. autosummary::
    :toctree: generated/

     amplitude_gradients
     amplitude_gradients_per_trial

Sanity-check protocols
======================

Adebayo et al. (NeurIPS 2018) randomization checks for attribution maps, reused on EEG
decoders by Sujatha Ravindran & Contreras-Vidal. :func:`random_target` powers the
**label-randomization** check (does the map change when you ask about the wrong class?)
and :func:`cascading_layer_reset` powers the **weight-randomization** check (does the
map collapse as the trained weights are progressively replaced?). An attribution method
that survives both is suspicious — its output likely reflects architecture rather than
learning.

.. autosummary::
    :toctree: generated/

     random_target
     cascading_layer_reset

Attribution-quality metrics
===========================

Score how similar two attribution maps are: typically a trained-model attribution
against a randomized-model attribution, or against a ground-truth mask from a simulator.
:func:`compute_metrics` returns twelve cosine / Pearson / mass-accuracy / rank-accuracy
variants; :func:`compute_ssim_metrics` adds four SSIM-based scores using a pure-torch
reimplementation of skimage's structural similarity (no extra dependency). Pass
``chs_info=`` to score topographic projections instead of raw attribution maps.

.. autosummary::
    :toctree: generated/

     compute_metrics
     compute_ssim_metrics
     METRIC_NAMES
     SSIM_METRIC_NAMES

Activations
===========

Read or replace a submodule's output during a forward pass. The temporary hooks are
removed even when the forward pass raises.

.. autosummary::
    :toctree: generated/

     capture_activations
     run_with_activation_substitution

Topography
==========

Project per-channel scalar values onto a 2-D scalp topomap grid via Clough-Tocher
triangulation on MNE-derived sensor coordinates. Returns a plain ``ndarray`` so callers
can compose with their own plotting stack rather than going through
:func:`mne.viz.plot_topomap` (and its matplotlib roundtrip).

.. autosummary::
    :toctree: generated/

     project_to_topomap

Plotting
========

.. autosummary::
    :toctree: generated/

     plot_confusion_matrix
