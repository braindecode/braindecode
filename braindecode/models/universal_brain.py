# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
#
# Adapted from https://github.com/facebookresearch/neuroai (neuraltrain, MIT).
# Copyright (c) Meta Platforms, Inc. and affiliates.

import math
from pathlib import Path
from typing import Any, Literal, Optional, Self

import mne
import numpy as np
import torch
from pydantic import NonNegativeFloat, PositiveFloat, PositiveInt
from torch import Tensor, nn
from torch.nn import functional as F

from braindecode.functional import check_ch_mask
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    Sizes,
    check_divisible,
    check_same_length,
    extract_channel_locations_from_chs_info,
    warn_if_sfreq_differs,
)
from braindecode.modules import (
    FeedForwardBlock,
    MultiHeadAttention,
    PreNormTransformerBlock,
)
from braindecode.modules.layers import RMSNorm


class UniversalBrainModel(EEGModuleMixin, nn.Module, license="cc-by-nc-4.0"):
    r"""Universal Brain Model from Banville et al (2026) [banville2026]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer`

    :Application: General
    :Modality: EEG, MEG, iEEG, fNIRS, fMRI
    :Task: Classification,Embedding
    :Sampling rate: 1, 5, 200, 500 Hz
    :Inputs: n_chans, n_outputs
    :Example: ``UniversalBrainModel(n_chans=60, n_times=200, sfreq=200.0, n_outputs=4)``

    .. versionadded:: 2.2.0

    UBM shares a transformer across EEG, MEG, iEEG, fNIRS and fMRI.
    Each model instance uses one modality's tokenizer. Use **patch tokens** to
    keep track of where and when a signal occurred, or **registers** to represent
    an entire window with a fixed number of features. Adapted from the
    `authors' implementation <https://github.com/facebookresearch/universal-brain>`_.

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/universal_brain_overview.webp
        :width: 100%
        :align: center
        :alt: Each of five recording modalities has its own tokenizer. The
            shared encoder was evaluated on visual, auditory, motor, executive,
            state, clinical and trait tasks.

        **From recording to evaluation.** Banville et al. [banville2026]_,
        Figure 1. The percentages on the right average each model's score
        relative to the best score on each task. They are not accuracies.

    The authors trained UBM on 113,100 hours from 526 studies. Their
    `interactive study map <https://aidemos.atmeta.com/universal-brain/blog/#data>`_
    shows how much each study contributed. NeuralBench covers 74 tasks, some
    evaluated on several devices. The paper reports the highest aggregate
    score on each device for **Large** with a fine-tuned attentive probe.
    Large has 308 million encoder parameters and was trained for 396,000 steps.
    The four public sizes used a 90,000-step schedule on studies cleared for
    release [banville2026]_ (Table S6).

    **Inside Braindecode**, each window follows these steps.

    .. code-block:: text

        x (batch, n_chans, n_times)
          -> tokenizer   (batch, n_places, n_patches, embed_dim)
          -> + position, sensor, time and modality embeddings
          -> flatten, append the registers
                         (batch, n_places * n_patches + n_registers, embed_dim)
          -> n_layers pre-norm transformer layers, RMSNorm
             |-- tokens     (batch, n_places, n_patches, embed_dim)
             `-- registers  (batch, n_registers, embed_dim)
                 -> flatten, dropout, final_layer (batch, n_outputs)

    A place is an electrode, a MEG sensor, an iEEG contact, an fNIRS HbO/HbR pair or
    one of 407 fMRI parcels (360 cortical, then 47 subcortical). The patch count
    is ``ceil(n_times / patch_size)``. Longer windows and denser montages both
    increase the sequence length. Doubling the number of patch tokens roughly
    quadruples the number of attention scores when registers are few.

    .. rubric:: Macro Components

    .. figure:: ../_static/model/universal_brain_pretraining.png
        :width: 100%
        :align: center
        :alt: Modality-specific projections add position, time and device
            information. The encoder reads the visible quarter of patches.
            The decoder predicts hidden signals and stimulus features.

        **How UBM learned its representations.** Banville et al.
        [banville2026]_, Figure 2a. The encoder saw a random 25% of brain
        patches. A four-layer decoder predicted the remaining 75% and, where
        available, features of the text, sounds or images presented to the
        participant.

    This class uses the encoder. The pretraining decoder and random masking
    are absent at inference. For a visual explanation, see the authors'
    `pretraining demonstration <https://aidemos.atmeta.com/universal-brain/blog/#model>`_.

    ``UniversalBrainModel.encoder.patch_projection`` **(Tokenizer)**
        **Operations.** EEG, MEG, iEEG: four ``Conv1d``, ``GroupNorm``, ``GELU``
        stages and a linear layer on each half second of each channel. fNIRS: a
        linear layer on 2 s of an HbO/HbR pair. fMRI: a low-rank linear layer per
        parcel on 2 volumes. **Role.** One token per place and patch.

    ``UniversalBrainModel.encoder.layers`` **(Transformer)**
        **Operations.** :class:`~braindecode.modules.PreNormTransformerBlock` with
        RMSNorm, multi-head attention and a gated feed-forward layer, all without
        bias. **Role.** Every token attends to every valid token and register.

    ``UniversalBrainModel.final_layer`` **(Head)**
        **Operations.** Linear layer on the concatenated registers. **Role.** Task
        output. The released checkpoints omit this layer. Train it on labeled
        windows before interpreting the logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** sines and cosines of the time of each patch center, in seconds.
    - **Spatial:** sines and cosines of the MNI coordinates of each place, in
      meters. A place at exactly ``(0, 0, 0)`` gets a learned "unknown" vector. MEG
      adds a linear embedding of the sensor direction and coil class, iEEG and fNIRS
      add learned embeddings of the region and the channel type.
    - **Spectral:** the waveform tokenizers learn filters directly from samples.
      There is no explicit spectral transform.
    - **Chromophores:** fNIRS uses adjacent HbO then HbR channels at each site.
      Both signals contribute to the same token.

    .. rubric:: Additional Mechanisms

    - **Input.** Apply the release's filters, resampling and scaling before
      calling the model. The authors' ``universal_brain.load_processor`` handles
      raw recordings. EEG and MEG use 200 Hz, iEEG 500 Hz, fNIRS 5 Hz and fMRI
      1 Hz. A short final patch is zero-padded and still contributes a token.
    - **EEG positions** come from ``chs_info``, moved from MNE's head frame to
      fsaverage (MNI305). In ``chs_info``, a zero or missing location excludes
      that electrode if at least one other electrode has a valid position.
      If none has a position, all receive the unknown location embedding.
    - **Other modalities** need ``channel_positions`` in ``forward``, except fMRI,
      which takes the 59,412 cortical or all 91,282 fsLR grayordinates in HCP order.
    - **Missing channels.** Set ``ch_mask`` to ``False`` for missing channels.
      Passing ``channel_positions`` overrides the EEG positions from ``chs_info``.
      Here ``(0, 0, 0)`` keeps an EEG channel with unknown location, and a row
      filled with -0.1 excludes it. A silent EEG trace still participates in
      attention unless all unmasked traces are silent, in which case the window
      has no valid patch tokens. An fNIRS pair needs both channels.
    - **Precision.** A model in half precision still embeds positions and times in
      float32: their angles lose their phase otherwise.

    .. rubric:: Pretrained Weights

    The Hugging Face Hub provides one encoder per size and modality under
    `CC BY-NC 4.0 <https://creativecommons.org/licenses/by-nc/4.0/>`_.
    Choose the size and modality with :meth:`from_release`. It supplies the
    pinned Hub revision to :meth:`from_pretrained`. This example loads XTiny
    EEG and uses synthetic windows to show the tensor shapes in the figure.

    .. figure:: ../_static/model/universal_brain.svg
        :width: 100%
        :align: center
        :alt: Three EEG channels split into four patches each. Twelve patch
            tokens and four registers attend jointly. Only the registers
            feed the linear head.

        **Braindecode walkthrough.** Two seconds of EEG at 200 Hz with XTiny. Each
        token covers 100 samples of one channel before attention. Afterwards,
        its index still identifies that patch, but its representation can draw
        on the whole window.

    .. code-block:: python

        import mne
        import torch
        from braindecode.models import UniversalBrainModel

        info = mne.create_info(["C3", "Cz", "C4"], sfreq=200, ch_types="eeg")
        info.set_montage("colin27_1020")
        model = UniversalBrainModel.from_release(
            "xtiny", modality="eeg", chs_info=info["chs"]
        ).eval()
        x = torch.randn(2, 3, 400)
        with torch.inference_mode():
            tokens, registers = model.encode(x)

        print(tuple(tokens.shape))  # (2, 12, 128)
        print(tuple(registers.shape))  # (2, 4, 128)
        print(tuple(registers.flatten(1).shape))  # (2, 512)

    **For trial classification**, set ``n_outputs`` to the number of classes
    when loading the model. The new linear head reads 512 features per window
    with XTiny, regardless of the channel count or window length.

    **For channel-wise analysis**, keep the channel and patch axes with
    ``return_features=True``. The dictionary also contains the flattened
    registers in ``features`` and ``None`` in ``cls_token``.

    .. code-block:: python

        # C4 is missing in the second window.
        keep = torch.tensor([[True, True, True], [True, True, False]])
        with torch.inference_mode():
            out = model(x, ch_mask=keep, return_features=True)
        patches = out["tokens"]  # (2, 3, 4, 128)
        print(patches[1, 2].count_nonzero().item())  # 0

        # For a mean over patches, exclude the four masked tokens.
        valid = patches.ne(0).any(dim=-1)
        count = valid.sum(dim=(1, 2)).clamp_min(1)
        pooled = patches.sum(dim=(1, 2)) / count[:, None]  # (2, 128)

    Averaging all twelve slots would shrink the second window's mean by a
    factor of 8/12. Discard windows with no valid tokens before fitting a probe.

    **Comparing with NeuralBench.** The paper's frozen linear probe reads a
    token mean. Its headline protocol trains an attentive probe for three
    epochs before fine-tuning the whole encoder [banville2026]_ (Section A.1.7).
    Braindecode's linear head instead reads the concatenated registers.

    .. rubric:: What can you decode from a patch?

    .. figure:: ../_static/model/universal_brain_eeg.png
        :width: 100%
        :align: center
        :alt: EEG results for image, speech and motor tasks. Each row compares
            raw EEG with frozen UBM tokens by electrode, by time relative to
            stimulus onset and across the whole window.

        **Reading the speech row.** Banville et al. [banville2026]_, Figure 7b,
        EEG panel. The maps show where a ridge regression could decode the task,
        and the curves show when. Using all electrodes and times together, the
        correlation between predictions and targets rose from 0.010 with raw
        EEG to 0.079 with frozen tokens. Each row has its own colour scale.

    The authors found higher decoding correlations with frozen tokens on
    10 of 12 tasks across EEG, MEG, iEEG and fMRI. Explore the
    `interactive maps and time courses <https://aidemos.atmeta.com/universal-brain/blog/#neuroscience>`_
    to compare devices. These are paper results, independent of the XTiny
    example above.

    To ask a spatial question, fit a separate probe to each channel's
    ``patches[:, channel]``. For a time course, use ``patches[:, :, time]``
    at each patch index. Evaluate on held-out trials. Attention mixes
    information across the window, so a peak at one electrode or time
    cannot establish where or when the signal originated.

    See the :doc:`EEG decoding example </auto_examples/applied_examples/plot_universal_brain_eeg>`
    for filtering, calibration and classification on real recordings, and
    :doc:`/auto_examples/advanced_training/plot_universal_brain_modalities`
    for all 20 revisions and an EEG and MEG comparison.

    Parameters
    ----------
    modality : {"eeg", "meg", "ieeg", "fnirs", "fmri"}, default="eeg"
        Recording modality, which sets the tokenizer.
    size : {"xtiny", "tiny", "small", "base"}, default="base"
        Released architecture, with tokens of 128, 192, 384 or 768 features.
    n_layers : int or None, default=None
        Transformer layers; ``None`` for the released 6 (``"xtiny"``) or 12.
    head_dim : int, default=64
        Features per attention head.
    n_registers : int, default=4
        Learned tokens that the head reads.
    ffn_multiple_of : int, default=256
        The feed-forward width is ``8 / 3 * embed_dim``, rounded up to a multiple of
        this number.
    conv_dim : int, default=128
        Filters of each convolution of the EEG, MEG and iEEG tokenizer.
    conv_groups : int, default=8
        Groups of its ``GroupNorm`` layers.
    conv_kernel_sizes : tuple of int, default=(9, 7, 3, 3)
        Its kernels, odd.
    conv_strides : tuple of int, default=(5, 4, 2, 2)
        Its strides.
    parcel_rank : int, default=64
        Rank of the fMRI tokenizer's projections.
    max_spatial_freq : float, default=32.0
        Highest spatial frequency; the frequencies are log-spaced from 1.
    max_temporal_freq : float, default=10.0
        Highest temporal frequency, in Hz.
    temporal_freq_range : float, default=640.0
        Ratio between the highest and the lowest temporal frequencies.
    norm_eps : float, default=1e-5
        Epsilon of the RMSNorm layers.
    init_std : float, default=0.02
        Standard deviation of the initial registers and learned embeddings.
    activation : type of nn.Module, default=nn.SiLU
        Activation of the feed-forward gate.
    drop_prob : float, default=0.0
        Dropout before ``final_layer``.
    channel_strategy : str, default="native"
        How EEG channels are mapped to ``chs_info``, see :doc:`/models/channel_strategies`.
        Other modalities only take ``"native"``.
    channel_strategy_kwargs : dict or None, default=None
        Options of ``channel_strategy``.

    References
    ----------
    .. [banville2026] Banville, H., d'Ascoli, S., Dahan, S., Gadonneix, J.,
       Aristimunha, B., et al. (2026).
       `Universal Brain Model: A unified architecture to scale with human
       brain activity <https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/paper/universal_brain_model.pdf>`_.
       The first five authors contributed equally.
    """

    _time_axis = "free"
    _channel_axis = "fixed"
    _dynamic_chan_kwarg = "channel_positions"

    def __init__(
        self,
        # braindecode parameters
        n_outputs: PositiveInt | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # model-specific parameters
        modality: Literal["eeg", "meg", "ieeg", "fnirs", "fmri"] = "eeg",
        size: Literal["xtiny", "tiny", "small", "base"] = "base",
        n_layers: PositiveInt | None = None,
        head_dim: PositiveInt = 64,
        n_registers: PositiveInt = 4,
        ffn_multiple_of: PositiveInt = 256,
        conv_dim: PositiveInt = 128,
        conv_groups: PositiveInt = 8,
        conv_kernel_sizes: tuple[OddInt, ...] = (9, 7, 3, 3),
        conv_strides: Sizes = (5, 4, 2, 2),
        parcel_rank: PositiveInt = 64,
        max_spatial_freq: PositiveFloat = 32.0,
        max_temporal_freq: PositiveFloat = 10.0,
        temporal_freq_range: PositiveFloat = 640.0,
        norm_eps: NonNegativeFloat | None = 1e-5,
        init_std: NonNegativeFloat = 0.02,
        activation: type[nn.Module] = nn.SiLU,
        drop_prob: Probability = 0.0,
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
    ) -> None:
        if modality != "eeg" and channel_strategy != "native":
            raise ValueError(
                f"channel_strategy={channel_strategy!r} maps EEG electrodes; "
                f"modality={modality!r} only takes 'native'."
            )
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
            channel_strategy=channel_strategy,
            channel_strategy_kwargs=channel_strategy_kwargs,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq
        embed_dim, released_layers = _SIZES[size]
        n_layers = released_layers if n_layers is None else n_layers
        check_divisible(embed_dim=embed_dim, head_dim=head_dim)
        check_divisible(conv_dim=conv_dim, conv_groups=conv_groups)
        check_same_length(
            conv_kernel_sizes=conv_kernel_sizes, conv_strides=conv_strides
        )
        chans = self._n_chans
        if chans is not None and (
            (modality == "fnirs" and chans % 2)
            or (modality == "fmri" and chans not in (59412, 91282))
        ):
            raise ValueError(
                f"modality={modality!r} cannot have n_chans={chans}: fNIRS takes "
                "HbO/HbR pairs, and fMRI 59412 or 91282 grayordinates."
            )
        warn_if_sfreq_differs(
            type(self).__name__, self._sfreq, _MODALITIES[modality]["sfreq"]
        )
        self.modality = modality
        self.size = size
        self.n_registers = n_registers

        spec = dict(_MODALITIES[modality])
        encoder_class: type[_Encoder] = spec.pop("encoder")
        n_members, patch_size = spec["n_members"], spec["patch_size"]
        projection: nn.Module
        if modality == "fmri":
            projection = _ParcelProjection(
                n_members * patch_size, parcel_rank, embed_dim
            )
        elif modality == "fnirs":
            projection = nn.Linear(n_members * patch_size, embed_dim)
        else:
            projection = _ConvProjection(
                patch_size,
                embed_dim,
                conv_dim,
                conv_groups,
                conv_kernel_sizes,
                conv_strides,
            )
        self.encoder = encoder_class(
            projection,
            embed_dim=embed_dim,
            n_layers=n_layers,
            head_dim=head_dim,
            n_registers=n_registers,
            # 8 / 3 * embed_dim, rounded up to a multiple of ffn_multiple_of
            ffn_dim=ffn_multiple_of * math.ceil(8 * embed_dim / (3 * ffn_multiple_of)),
            max_spatial_freq=max_spatial_freq,
            max_temporal_freq=max_temporal_freq,
            temporal_freq_range=temporal_freq_range,
            norm_eps=norm_eps,
            init_std=init_std,
            activation=activation,
            positions=self._mni_positions() if modality == "eeg" else None,
            **spec,
        )
        self.dropout = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(n_registers * embed_dim, self.n_outputs)
        self._min_n_times = 1
        if modality == "fmri":
            self._channel_axis = "free"

    @classmethod
    def from_release(cls, size: str, *, modality: str, **kwargs: Any) -> Self:
        """Load a released encoder by size and recording modality.

        Choose ``"xtiny"``, ``"tiny"``, ``"small"`` or ``"base"`` and one of
        ``"eeg"``, ``"meg"``, ``"ieeg"``, ``"fmri"`` or ``"fnirs"``. Extra arguments
        such as ``n_outputs`` and ``chs_info`` go to :meth:`from_pretrained`.
        For a custom revision or a local directory use that method directly.
        """
        revision = _REVISIONS.get((size, modality))
        if revision is None:
            raise ValueError(f"No Universal Brain release for {size=}, {modality=}.")
        return cls.from_pretrained(
            f"braindecode/universal-brain-base-{modality}", revision=revision, **kwargs
        )

    def _mni_positions(self) -> Tensor | None:
        """MNI305 positions of ``chs_info`` in meters, ``(n_chans, 3)``.

        ``None`` when no electrode has a position; -0.1, the padding value, for those
        without one when others have it.
        """
        loc = extract_channel_locations_from_chs_info(self._chs_info, fill_missing=True)
        if loc is None:
            return None
        known = np.isfinite(loc).all(axis=1) & np.any(loc != 0, axis=1)
        if not known.any():
            return None
        head_to_mni = mne.read_trans(
            Path(mne.__file__).parent / "data/fsaverage/fsaverage-trans.fif"
        )
        xyz = np.full(loc.shape, -0.1, dtype=np.float32)
        xyz[known] = mne.transforms.apply_trans(head_to_mni, loc[known])
        return torch.as_tensor(xyz)

    def set_atlas(self, atlas: dict[str, Tensor]) -> None:
        """Set the anatomical tables of an iEEG or fMRI model built from scratch.

        The released checkpoints include them.

        Parameters
        ----------
        atlas : dict of str to Tensor
            iEEG: ``region_centroids``, ``(105, 3)``, the scaled centroid of each DKT
            region, NaN for a region without one. fMRI: ``indices``, ``(407, 839)``
            int64, the grayordinates of each parcel, 91282 where it has fewer, and
            ``centroids``, ``(407, 3)`` in meters.
        """
        names = {"ieeg": ("region_centroids",), "fmri": ("indices", "centroids")}
        if self.modality not in names:
            raise ValueError("Only iEEG and fMRI use anatomical tables.")
        for name in names[self.modality]:
            table, buffer = atlas[name], getattr(self.encoder, name)
            if (
                table.shape != buffer.shape
                or table.is_floating_point() != buffer.is_floating_point()
                or table.isinf().any()
                or (name == "centroids" and table.isnan().any())
                or (name == "indices" and not 0 <= table.min() <= table.max() <= 91282)
            ):
                raise ValueError(
                    f"atlas[{name!r}] must be a valid {tuple(buffer.shape)} table of "
                    f"{buffer.dtype}."
                )
        for name in names[self.modality]:
            getattr(self.encoder, name).copy_(atlas[name])
        self.encoder.atlas_ready.fill_(True)

    def get_output_shape(self) -> tuple[int, ...]:
        """Shape of the output for one window, from the head alone: the encoder may
        need sensor metadata."""
        weight = self.encoder.register_tokens
        with torch.no_grad():
            return tuple(self.final_layer(weight.new_zeros(1, weight.numel())).shape)

    def get_torchinfo_statistics(self, *args: Any, **kwargs: Any) -> Any:
        """Table of the layers; without their output sizes for the modalities that
        need sensor metadata to run."""
        if self.modality == "eeg":
            return super().get_torchinfo_statistics(*args, **kwargs)
        from torchinfo import summary

        return summary(
            self,
            col_names=("num_params",),
            row_settings=("var_names", "depth"),
            verbose=0,
        )

    @staticmethod
    def _append_codes(rows: Tensor, codes: Optional[Tensor], n_codes: int) -> Tensor:
        """Append ``n_codes`` columns to ``rows`` ``(batch, n_chans, n_columns)``: the
        integer ``codes`` of the leading channels, -0.1 where they are -1 or missing."""
        columns = torch.full(
            (rows.size(0), rows.size(1), n_codes),
            -0.1,
            dtype=rows.dtype,
            device=rows.device,
        )
        if codes is not None:
            # (batch, n_coded, n_codes); types come as (batch, n_coded)
            codes = codes.reshape(rows.size(0), -1, n_codes).to(columns)
            if codes.size(1) > rows.size(1):
                raise ValueError(
                    f"Got region or type codes for {codes.size(1)} channels, more "
                    f"than the {rows.size(1)} of channel_positions."
                )
            columns[:, : codes.size(1)] = codes.masked_fill(codes == -1, -0.1)
        return torch.cat((rows, columns), dim=-1)

    def encode(
        self,
        x: Tensor,
        channel_positions: Optional[Tensor] = None,
        sample_times: Optional[Tensor] = None,
        ch_mask: Optional[Tensor] = None,
        channel_regions: Optional[Tensor] = None,
        channel_types: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor]:
        """Extract patch and window representations before dropout and the task head.

        Pass the same signal and sensor metadata as for :meth:`forward`. With
        EEG, token index ``c * n_patches + p`` corresponds to channel ``c`` and
        patch ``p``, using zero-based indices.

        Returns
        -------
        tokens : Tensor
            ``(batch, n_places * n_patches, embed_dim)``, all patches of the first
            place first, zero for padding.
        registers : Tensor
            ``(batch, n_registers, embed_dim)``.
        """
        # Through __call__, which applies adapt_input and channel_strategy.
        out = self(
            x,
            return_features=True,
            ch_mask=ch_mask,
            channel_positions=channel_positions,
            sample_times=sample_times,
            channel_regions=channel_regions,
            channel_types=channel_types,
            **kwargs,
        )
        registers = out["features"].unflatten(1, (self.n_registers, -1))
        return out["tokens"].flatten(1, 2), registers

    def forward(
        self,
        x: Tensor,
        return_features: bool = False,
        ch_mask: Optional[Tensor] = None,
        channel_positions: Optional[Tensor] = None,
        sample_times: Optional[Tensor] = None,
        channel_regions: Optional[Tensor] = None,
        channel_types: Optional[Tensor] = None,
    ) -> Tensor | dict[str, Optional[Tensor]]:
        """Predict from the registers or return the encoder representations.

        Parameters
        ----------
        x : Tensor
            Preprocessed windows ``(batch, n_chans, n_times)``. fNIRS alternates the
            HbO and HbR channels of each pair.
        return_features : bool
            Return a dict: ``features``, the registers ``(batch, n_registers *
            embed_dim)``, ``tokens``, the contextual tokens ``(batch, n_places,
            n_patches, embed_dim)``, zero for padding, and ``cls_token``, None.
        ch_mask : Tensor or None
            Boolean ``(batch, n_chans)``, True for the channels to use.
        channel_positions : Tensor or None
            ``(batch, n_chans, n_metadata)``, all -0.1 for padding. MNI positions in
            meters (3 columns) for EEG, where they replace those of ``chs_info``. The
            processor's metadata for MEG (8: position, direction, coil class), iEEG
            and fNIRS (6: position, two regions, type; or the position alone).
        sample_times : Tensor or None
            fMRI only, ``(batch, n_times, 2)``: seconds, and 1 for a real volume or 0
            for padding. By default, one volume per second.
        channel_regions, channel_types : Tensor or None
            iEEG and fNIRS with 3-column positions: integer DKT regions ``(batch,
            n_chans, 2)`` and types ``(batch, n_chans)``, -1 where unknown.

        Returns
        -------
        Tensor or dict
            Logits of shape ``(batch, n_outputs)`` or the feature dictionary.
            With ``n_outputs=None``, call the model with ``return_features=True``
            or use :meth:`encode`. Both bypass dropout and the task head.
        """
        if not torch.jit.is_scripting():
            if channel_positions is not None and hasattr(self, "channel_layer"):
                raise ValueError(
                    "The channel layer maps x onto the model's own montage: pass the "
                    "recording's chs_info in place of channel_positions."
                )
        if channel_regions is not None or channel_types is not None:
            if (
                self.modality not in ("ieeg", "fnirs")
                or channel_positions is None
                or channel_positions.size(-1) != 3
            ):
                raise ValueError(
                    "channel_regions and channel_types need modality='ieeg' or 'fnirs' "
                    "and channel_positions with 3 columns."
                )
            # (batch, n_chans, 6): position, two regions, type
            channel_positions = self._append_codes(
                channel_positions, channel_regions, 2
            )
            channel_positions = self._append_codes(channel_positions, channel_types, 1)
        # tokens: (batch, n_places, n_patches, embed_dim); valid: the same without
        # embed_dim, False for padding
        tokens, valid = self.encoder.tokenize(
            x, channel_positions, check_ch_mask(ch_mask, x), sample_times
        )
        # tokens: (batch, n_places * n_patches, embed_dim)
        # registers: (batch, n_registers, embed_dim)
        tokens, registers = self.encoder(tokens, valid)
        features = registers.flatten(1)  # (batch, n_registers * embed_dim)
        if return_features:
            result: dict[str, Optional[Tensor]] = {
                "features": features,
                "tokens": tokens.unflatten(1, (valid.size(1), -1)),
                "cls_token": None,
            }
            return result
        return self.final_layer(self.dropout(features))  # (batch, n_outputs)


# Token width and transformer layers of each released size.
_SIZES = {"xtiny": (128, 6), "tiny": (192, 12), "small": (384, 12), "base": (768, 12)}

# Native checkpoints on the Braindecode Hub, one repository per modality.
_REVISIONS = {
    ("xtiny", "eeg"): "2ae52cbf5de17df0305ebe69c2f0e052e1dfaa0b",
    ("tiny", "eeg"): "e23c1e066efd5303606abd9cbfd8bdf6a4922c45",
    ("small", "eeg"): "35eca2f040eb6a82a01270a83fdc7aecfd628351",
    ("base", "eeg"): "34db2f19398923fa3c092f2ba5a401969c8ee87f",
    ("xtiny", "meg"): "0045ca6d65cb75c09af05ebaa900d1b32e06dc13",
    ("tiny", "meg"): "8a328ce9a0a52d1a12fb3be94fa2c0fd6fd196ca",
    ("small", "meg"): "4eb4c80ef0dde5ae09e4d4e16938fa3c3a20a9d5",
    ("base", "meg"): "05656e8831d6642c50bbefd504d6ee0bac27ae44",
    ("xtiny", "ieeg"): "b932851b788c33612829a1522db4ad008a0818e5",
    ("tiny", "ieeg"): "ce300ed189c1991b5739f67ca87de63a0eac59ad",
    ("small", "ieeg"): "226df3db50618a39bc989aa2162a1a59493eda6c",
    ("base", "ieeg"): "d5e382f7acd83706566b4b97999a78ae39eba306",
    ("xtiny", "fmri"): "d4b2bdcda0e1d3555ca0e706d72f22b4d8ee5e99",
    ("tiny", "fmri"): "72d275f79da31beb48e15f4aec5f10c32634f5ef",
    ("small", "fmri"): "ec4726ea6db582fd5c04501c886d64d6490fce8e",
    ("base", "fmri"): "b3f54fb34b2084e98ed5009107ab5d7970ad80cf",
    ("xtiny", "fnirs"): "b0ba45daa92a844c242af45cbcff051f73f94e09",
    ("tiny", "fnirs"): "a275dac3da0fb6e96aefd51f36b6a846030db3c9",
    ("small", "fnirs"): "e05d462c7d2ef88c1569b40d3888489bc0c964e9",
    ("base", "fnirs"): "1444a6e4133016d936f8014ded09282c5414af39",
}


def _is_padding(values: Tensor) -> Tensor:
    """Whether metadata ``values`` are -0.1, the release's value for padded channels and
    unknown codes, also after a cast (``torch.tensor(-0.1).double() != -0.1``)."""
    return (values + 0.1).abs() < 1e-3


class _ConvProjection(nn.Module):
    """Tokenizer of EEG, MEG and iEEG patches.

    Steps: ``Conv1d``, ``GroupNorm`` and ``GELU`` per stage, then a linear layer on all
    remaining samples. ``(batch, n_chans, n_patches, patch_size) -> (batch, n_chans,
    n_patches, embed_dim)``.
    """

    def __init__(
        self,
        patch_size: int,
        embed_dim: int,
        conv_dim: int,
        conv_groups: int,
        kernel_sizes: tuple[int, ...],
        strides: tuple[int, ...],
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i, (kernel, stride) in enumerate(zip(kernel_sizes, strides)):
            layers += [
                # "same" padding: each stage gives ceil(n / stride) samples
                nn.Conv1d(conv_dim if i else 1, conv_dim, kernel, stride, kernel // 2),
                nn.GroupNorm(conv_groups, conv_dim),
                nn.GELU(),
            ]
        self.layers = nn.Sequential(*layers)
        self.proj = nn.Linear(
            conv_dim * math.ceil(patch_size / math.prod(strides)), embed_dim
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, n_chans, n_patches, patch_size = x.shape
        # (batch * n_chans * n_patches, 1, patch_size); reshape and flatten do not
        # export with a dynamic number of patches (torch 2.15)
        x = x.contiguous().as_strided(
            (batch * n_chans * n_patches, 1, patch_size), (patch_size, patch_size, 1)
        )
        features = self.layers(x)  # (batch * n_chans * n_patches, conv_dim, n_left)
        # (batch, n_chans, n_patches, embed_dim)
        return self.proj(features.flatten(1)).reshape(batch, n_chans, n_patches, -1)


class _ParcelProjection(nn.Module):
    """Tokenizer of fMRI patches: a linear layer per parcel to ``rank`` features, then
    one shared by all. ``(batch, 407, n_patches, n_inputs) -> (batch, 407, n_patches,
    embed_dim)``.
    """

    def __init__(self, n_inputs: int, rank: int, embed_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(407, n_inputs, rank))
        self.bias = nn.Parameter(torch.empty(407, rank))
        self.up = nn.Linear(rank, embed_dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, std=self.weight.size(1) ** -0.5)
        nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        # (batch, 407, n_patches, rank)
        low_rank = torch.einsum("bspi,sir->bspr", x, self.weight) + self.bias[:, None]
        return self.up(low_rank)  # (batch, 407, n_patches, embed_dim)


class _Encoder(nn.Module):
    """Tokenizer and transformer of one modality; this class is EEG's.

    ``tokenize`` cuts the signal into patches, projects them and adds the embeddings;
    ``forward`` runs the transformer on the tokens and the registers.
    """

    def __init__(
        self,
        projection: nn.Module,
        *,
        embed_dim: int,
        n_layers: int,
        head_dim: int,
        n_registers: int,
        ffn_dim: int,
        max_spatial_freq: float,
        max_temporal_freq: float,
        temporal_freq_range: float,
        norm_eps: float,
        init_std: float,
        activation: type[nn.Module],
        positions: Tensor | None,
        sfreq: float,
        patch_size: int,
        n_members: int,
        n_metadata: int,
        position_scale: float,
    ) -> None:
        super().__init__()
        self.sfreq = float(sfreq)
        self.patch_size = patch_size
        self.n_members = n_members
        self.n_metadata = n_metadata
        self.position_scale = position_scale
        self.init_std = init_std
        self.patch_projection = projection
        self.modality = nn.Parameter(torch.empty(embed_dim))
        self.unknown = nn.Parameter(torch.empty(embed_dim))
        self.register_tokens = nn.Parameter(torch.empty(n_registers, embed_dim))
        # sine and cosine of 3 coordinates: 6 features per frequency
        self.register_buffer(
            "frequencies",
            torch.logspace(0, math.log10(max_spatial_freq), math.ceil(embed_dim / 6)),
        )
        steps = torch.arange(embed_dim // 2) / (embed_dim // 2)
        self.register_buffer(
            "omega", 2 * math.pi * max_temporal_freq / temporal_freq_range**steps
        )
        if positions is None:
            positions = torch.empty(0, 3)
        self.register_buffer("positions", positions, persistent=False)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            attention = MultiHeadAttention(
                embed_dim, embed_dim // head_dim, qkv_bias=False
            )
            attention.projection.bias = None  # no bias in the release
            ffn = FeedForwardBlock(
                embed_dim,
                1,
                0.0,
                activation,
                hidden_features=ffn_dim,
                gated=True,
                bias=False,
            )
            self.layers.append(
                PreNormTransformerBlock(
                    embed_dim, attention, ffn, 0.0, eps=norm_eps, norm_layer=RMSNorm
                )
            )
        self.norm = RMSNorm(embed_dim, eps=norm_eps)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for weight in (self.modality, self.unknown, self.register_tokens):
            nn.init.normal_(weight, std=self.init_std)

    def _apply(self, fn, recurse=True):
        # .half() and .bfloat16() leave the tables of positions and frequencies in
        # float32: their angles lose their phase in half precision.
        tables = dict(self._buffers)
        super()._apply(fn, recurse)
        for name, table in tables.items():
            moved = self._buffers[name]
            if moved.dtype in (torch.float16, torch.bfloat16):
                self._buffers[name] = table.to(torch.float32).to(moved.device)
        return self

    def split(self, x: Tensor) -> Tensor:
        """``(batch, n_places, n_members, n_times) -> (batch, n_places, n_patches,
        n_members * patch_size)``, the last patch padded with zeros."""
        x = F.pad(x, (0, -x.size(-1) % self.patch_size))
        # (batch, n_places, n_members, n_patches, patch_size), then patches first
        return x.unflatten(-1, (-1, self.patch_size)).transpose(2, 3).flatten(3)

    def embed_position(self, xyz: Tensor) -> Tensor:
        """Sines and cosines of positions, ``(batch, n_places, 3) -> (batch, n_places,
        embed_dim)``; the learned vector at 0, and 0 for padding."""
        # (batch, n_places, 3, n_frequencies)
        angles = (
            2 * math.pi * self.position_scale * xyz.unsqueeze(-1) * self.frequencies
        )
        # 3 * 2 * n_frequencies features, cut to embed_dim
        waves = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(2)
        waves = waves[..., : self.unknown.size(0)]
        waves = waves.masked_fill(_is_padding(xyz).all(-1, keepdim=True), 0.0)
        unknown = (xyz == 0).all(-1, keepdim=True)  # (batch, n_places, 1)
        return torch.where(unknown, self.unknown.to(waves), waves)

    def embed_place(self, rows: Tensor) -> Tensor:
        """Embedding of the metadata, ``(batch, n_places, n_metadata) -> (batch,
        n_places, embed_dim)``."""
        return self.embed_position(rows)

    def add_embeddings(self, patches: Tensor, place: Tensor, centers: Tensor) -> Tensor:
        """Add the place ``(batch, n_places, embed_dim)``, the time of the ``centers``
        ``(batch or 1, n_patches)`` in seconds, and the modality to ``patches``
        ``(batch, n_places, n_patches, embed_dim)``."""
        angles = centers.unsqueeze(-1) * self.omega  # (batch or 1, n_patches, dim / 2)
        time = torch.cat((angles.sin(), angles.cos()), dim=-1).unsqueeze(1)
        return (
            patches
            + place.unsqueeze(2).to(patches)
            + time.to(patches)
            + self.modality.to(patches)
        )

    @torch.jit.unused
    def check_rows(self, rows: Tensor) -> None:
        """Refuse metadata values that no recording has."""
        if not rows.isfinite().all():
            raise ValueError("channel_positions must be finite, -0.1 for padding.")

    def tokenize(
        self,
        x: Tensor,
        positions: Optional[Tensor],
        ch_mask: Optional[Tensor],
        sample_times: Optional[Tensor],
    ) -> tuple[Tensor, Tensor]:
        """Tokens ``(batch, n_places, n_patches, embed_dim)`` of ``x`` ``(batch,
        n_chans, n_times)`` and their validity, without the last axis."""
        if sample_times is not None:
            raise ValueError("Only modality='fmri' takes sample_times.")
        given = positions is not None
        if positions is None and self.n_metadata == 3:  # EEG
            if self.positions.size(0) == 0:  # no montage: all unknown
                positions = self.positions.new_zeros((x.size(0), x.size(1), 3))
            else:
                positions = self.positions.expand(x.size(0), -1, -1)
        if positions is None or positions.shape[:2] != x.shape[:2]:
            raise ValueError(
                "This modality needs channel_positions (batch, n_chans, "
                f"{self.n_metadata}) for x of shape {x.shape}."
            )
        # Cast before moving: some devices have no float64. (batch, n_chans, n_metadata)
        rows = positions.to(self.frequencies.dtype).to(x.device)
        if self.n_metadata == 6 and rows.size(-1) == 3:  # position alone: no codes
            rows = F.pad(rows, (0, 3), value=-0.1)
        if rows.size(-1) != self.n_metadata or x.size(1) % self.n_members:
            raise ValueError(
                f"This modality needs {self.n_metadata} metadata columns and channels "
                f"in groups of {self.n_members}; got {rows.shape}."
            )
        valid = ~_is_padding(rows).all(-1)  # (batch, n_chans)
        if ch_mask is not None:
            valid = valid & ch_mask
        # A place is valid when all its channels are.
        valid = valid.unflatten(1, (-1, self.n_members)).all(-1)  # (batch, n_places)
        # (batch, n_places, n_members, n_metadata)
        members = rows.unflatten(1, (-1, self.n_members))
        members = members.masked_fill(~valid[:, :, None, None], -0.1)
        if not torch.jit.is_scripting() and not torch.compiler.is_compiling():
            if given:
                self.check_rows(members)
        # (batch, n_places, n_members, n_times), zero for padding
        x = x.unflatten(1, (-1, self.n_members))
        x = x.masked_fill(~valid[:, :, None, None], 0)
        patches = self.patch_projection(self.split(x))
        # seconds at the middle of each patch: (1, n_patches)
        centers = torch.arange(patches.size(2), device=x.device, dtype=self.omega.dtype)
        centers = centers * (self.patch_size / self.sfreq) + (self.patch_size - 1) / (
            2 * self.sfreq
        )
        tokens = self.add_embeddings(
            patches, self.embed_place(members[:, :, 0]), centers.unsqueeze(0)
        )
        # A window of zeros has no valid token.
        valid = valid & x.ne(0).flatten(1).any(1, keepdim=True)
        return tokens, valid.unsqueeze(-1).expand(-1, -1, patches.size(2))

    def forward(self, tokens: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        """Contextual tokens ``(batch, n_places * n_patches, embed_dim)``, zero for
        padding, and registers ``(batch, n_registers, embed_dim)``."""
        # flatten(1, 2), in a form that exports with a dynamic number of patches
        tokens = torch.cat(tokens.unbind(1), dim=1)
        valid = torch.cat(valid.unbind(1), dim=1)  # (batch, n_places * n_patches)
        registers = self.register_tokens.to(tokens).expand(tokens.size(0), -1, -1)
        sequence = torch.cat((tokens, registers), dim=1)
        # (batch, 1, 1, sequence), True where attention may look
        mask = F.pad(valid, (0, registers.size(1)), value=True)[:, None, None, :]
        for layer in self.layers:
            sequence = layer.forward_masked(sequence, mask)
        sequence = self.norm(sequence)
        tokens = sequence[:, : valid.size(1)].masked_fill(~valid.unsqueeze(-1), 0)
        return tokens, sequence[:, valid.size(1) :]


class _MEGEncoder(_Encoder):
    """Adds a linear embedding of the direction and coil class of each sensor."""

    def __init__(self, projection: nn.Module, *, embed_dim: int, **kwargs: Any) -> None:
        super().__init__(projection, embed_dim=embed_dim, **kwargs)
        self.sensor_proj = nn.Linear(self.n_metadata - 3, embed_dim, bias=False)

    def embed_place(self, rows: Tensor) -> Tensor:
        # (batch, n_chans, embed_dim)
        sensor = self.sensor_proj(rows[..., 3:].to(self.sensor_proj.weight))
        return self.embed_position(rows[..., :3]) + sensor


class _FNIRSEncoder(_Encoder):
    """Adds learned embeddings of the regions and the type of each channel."""

    def __init__(self, projection: nn.Module, *, embed_dim: int, **kwargs: Any) -> None:
        super().__init__(projection, embed_dim=embed_dim, **kwargs)
        # 105 DKT regions and 10 channel types; the last row is "unknown"
        self.region_embed = nn.Embedding(106, embed_dim)
        self.type_embed = nn.Embedding(11, embed_dim)
        nn.init.normal_(self.region_embed.weight, std=self.init_std)
        nn.init.normal_(self.type_embed.weight, std=self.init_std)

    def reset_parameters(self) -> None:
        super().reset_parameters()
        if hasattr(self, "type_embed"):  # not yet in the parent's constructor
            nn.init.normal_(self.region_embed.weight, std=self.init_std)
            nn.init.normal_(self.type_embed.weight, std=self.init_std)

    @torch.jit.unused
    def check_rows(self, rows: Tensor) -> None:
        super().check_rows(rows)
        codes = rows[..., 3:]
        known = ~_is_padding(codes)
        n_codes = codes.new_tensor([105, 105, 10])  # region, region, type
        if (
            known & ((codes != codes.trunc()) | (codes < 0) | (codes >= n_codes))
        ).any():
            raise ValueError("Invalid region (0 to 104) or channel type (0 to 9).")
        if ((rows - rows[:, :, :1]).abs() > 1e-6).any():
            raise ValueError("The HbO and HbR channels of a pair must share metadata.")

    def locate(self, rows: Tensor) -> Tensor:
        """Positions ``(batch, n_places, 3)``, 0 where unknown."""
        xyz = rows[..., :3]
        return xyz.masked_fill(_is_padding(xyz).all(-1, keepdim=True), 0.0)

    def embed_place(self, rows: Tensor) -> Tensor:
        known = ~_is_padding(rows[..., 3:])  # (batch, n_places, 3)
        codes = rows[..., 3:].long()
        # Mean of the known regions, or "unknown": (batch, n_places, 2)
        weights = known[..., :2].to(rows.dtype)
        no_region = ~known[..., :2].any(-1, keepdim=True)
        weights = torch.where(no_region, torch.full_like(weights, 0.5), weights)
        weights = weights / weights.sum(-1, keepdim=True)
        regions = self.region_embed(codes[..., :2].masked_fill(~known[..., :2], 105))
        regions = (regions * weights.unsqueeze(-1).to(regions)).sum(-2)
        types = self.type_embed(codes[..., 2].masked_fill(~known[..., 2], 10))
        return self.embed_position(self.locate(rows)) + regions + types


class _iEEGEncoder(_FNIRSEncoder):
    """Places a contact without a position at the mean centroid of its regions."""

    def __init__(self, projection: nn.Module, **kwargs: Any) -> None:
        super().__init__(projection, **kwargs)
        self.register_buffer("region_centroids", torch.zeros(105, 3))
        self.register_buffer("atlas_ready", torch.tensor(False))

    @torch.jit.unused
    def check_rows(self, rows: Tensor) -> None:
        super().check_rows(rows)
        xyz, regions = rows[..., :3], rows[..., 3:5]
        missing = (_is_padding(xyz) | (xyz == 0)).all(-1)
        if not self.atlas_ready and (missing & ~_is_padding(regions).all(-1)).any():
            raise ValueError(
                "Contacts with a region and no position need the DKT centroids: load "
                "pretrained weights or call set_atlas()."
            )

    def locate(self, rows: Tensor) -> Tensor:
        xyz, regions = rows[..., :3], rows[..., 3:5]
        # (batch, n_places, 2, 3), NaN for a region without a centroid
        centers = self.region_centroids[regions.long().clamp(0, 104)]
        located = ~_is_padding(regions) & centers.isfinite().all(-1)
        centers = centers.nan_to_num() * located.unsqueeze(-1)
        # (batch, n_places, 3), 0 without a located region
        mean = centers.sum(-2) / located.sum(-1, keepdim=True).clamp_min(1)
        missing = (_is_padding(xyz) | (xyz == 0)).all(-1, keepdim=True)
        return torch.where(missing, mean, xyz)


class _fMRIEncoder(_Encoder):
    """Groups the grayordinates into 360 cortical and 47 subcortical parcels."""

    def __init__(self, projection: nn.Module, **kwargs: Any) -> None:
        super().__init__(projection, **kwargs)
        self.register_buffer(
            "indices", torch.zeros(407, self.n_members, dtype=torch.long)
        )
        self.register_buffer("centroids", torch.zeros(407, 3))
        self.register_buffer("atlas_ready", torch.tensor(False))

    @torch.jit.unused
    def check_times(self, sample_times: Tensor) -> None:
        if not self.atlas_ready:
            raise ValueError(
                "fMRI needs its parcels: load pretrained weights or call set_atlas()."
            )
        real = sample_times[..., 1]
        if not sample_times.isfinite().all() or not ((real == 0) | (real == 1)).all():
            raise ValueError(
                "sample_times needs finite seconds, and 0 or 1 for padding."
            )

    def tokenize(
        self,
        x: Tensor,
        positions: Optional[Tensor],
        ch_mask: Optional[Tensor],
        sample_times: Optional[Tensor],
    ) -> tuple[Tensor, Tensor]:
        """See :meth:`_Encoder.tokenize`."""
        if positions is not None or x.size(1) not in (59412, 91282):
            raise ValueError(
                "fMRI takes 59412 or 91282 grayordinates and no channel_positions; got "
                f"x of shape {x.shape}."
            )
        if sample_times is None:  # one volume per second
            seconds = torch.arange(x.size(-1), device=x.device, dtype=self.omega.dtype)
            sample_times = torch.stack((seconds, torch.ones_like(seconds)), dim=-1)
            sample_times = sample_times.expand(x.size(0), -1, -1)
        if list(sample_times.shape) != [x.size(0), x.size(-1), 2]:
            raise ValueError("sample_times must have shape (batch, n_times, 2).")
        sample_times = sample_times.to(self.omega.dtype).to(x.device)
        if not torch.jit.is_scripting() and not torch.compiler.is_compiling():
            self.check_times(sample_times)
        # seconds and real: (batch, n_times)
        seconds, real = sample_times[..., 0], sample_times[..., 1]
        x = x.masked_fill(real.unsqueeze(1) == 0, 0)
        # One more row, zero, for the places that a parcel does not fill.
        indices = self.indices.clamp_max(x.size(1))
        used = torch.ones_like(x[..., 0], dtype=torch.bool)  # (batch, n_chans)
        if ch_mask is not None:
            used = ch_mask
            x = x.masked_fill(~ch_mask.unsqueeze(-1), 0)
        # (batch, 407, 839, n_times)
        members = F.pad(x, (0, 0, 0, 1))[:, indices]
        patches = self.patch_projection(self.split(members))
        # As in the release, a silent subcortical parcel is missing data and a silent
        # cortical one is not. A parcel that ch_mask empties is always left out.
        valid = members.ne(0).flatten(2).any(-1)  # (batch, 407)
        cortical = torch.arange(valid.size(1), device=x.device) < 360
        valid = (valid | cortical) & F.pad(used, (0, 1))[:, indices].any(-1)
        valid = valid & x.ne(0).flatten(1).any(1, keepdim=True)
        # Mean time of the real volumes of each patch: (batch, n_patches)
        counts = self.split(real[:, None, None])[:, 0].sum(-1)
        centers = self.split((seconds * real)[:, None, None])[:, 0].sum(-1)
        centers = centers / counts.clamp_min(1)
        place = self.embed_position(self.centroids.expand(x.size(0), -1, -1))
        tokens = self.add_embeddings(patches, place, centers)
        return tokens, valid.unsqueeze(-1) & (counts > 0).unsqueeze(1)


# What the release fixes for each modality: sampling rate (Hz), samples per patch,
# channels per token, metadata columns and the factor on positions in meters (iEEG
# positions were scaled by 4.348 in pretraining).
_MODALITIES: dict[str, dict[str, Any]] = {
    "eeg": dict(
        encoder=_Encoder,
        sfreq=200,
        patch_size=100,
        n_members=1,
        n_metadata=3,
        position_scale=5.0,
    ),
    "meg": dict(
        encoder=_MEGEncoder,
        sfreq=200,
        patch_size=100,
        n_members=1,
        n_metadata=8,
        position_scale=5.0,
    ),
    "ieeg": dict(
        encoder=_iEEGEncoder,
        sfreq=500,
        patch_size=250,
        n_members=1,
        n_metadata=6,
        position_scale=5 / 4.348,
    ),
    "fnirs": dict(
        encoder=_FNIRSEncoder,
        sfreq=5,
        patch_size=10,
        n_members=2,
        n_metadata=6,
        position_scale=5.0,
    ),
    "fmri": dict(
        encoder=_fMRIEncoder,
        sfreq=1,
        patch_size=2,
        n_members=839,
        n_metadata=0,
        position_scale=5.0,
    ),
}
