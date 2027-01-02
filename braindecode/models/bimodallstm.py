# Copyright (c) 2026 XJTU-EEG
# License: MIT (see NOTICE.txt)
# Adapted from LibEMER's BimodalLSTM for a single aligned feature tensor.
"""Late fusion of EEG and peripheral feature sequences."""

from __future__ import annotations

import torch
from pydantic import PositiveInt
from torch import nn

from braindecode._validation import Fraction, check_bounds
from braindecode.models.base import EEGModuleMixin


class BimodalLSTM(EEGModuleMixin, nn.Module, license="mit"):
    r"""BimodalLSTM from Tang et al. (2017) [tang2017]_ and LibEMER [bimodalcode]_.

    :bdg-secondary:`Recurrent`

    :Application: Emotion Recognition
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 1 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``BimodalLSTM(n_chans=208, n_outputs=2, n_times=5, sfreq=1.0)``

    .. versionadded:: 2.2

    Two independent recurrent networks encode precomputed, aligned EEG
    and peripheral features for emotion classification. The defaults
    follow LibEMER's DEAP configuration [bimodaltrain]_.

    .. figure:: ../_static/model/bimodallstm_arch.png
        :align: center
        :alt: BimodalLSTM Architecture
        :width: 100%

    .. rubric:: Architecture Overview

    For E EEG features, P peripheral features and T aligned frames::

        Stacked feature rows          (batch, E + P, T)
        Split and transpose           (batch, T, E) and (batch, T, P)
        Separate LSTMs                (batch, T, 64) and (batch, T, 32)
        Last states and dropout       (batch, 64) and (batch, 32)
        Concatenate and classify      (batch, 96) -> (batch, n_outputs)

    .. rubric:: Macro Components

    - ``BimodalLSTM.eeglstm`` and ``BimodalLSTM.biolstm``.
      **Operations.** Unidirectional LSTMs process the two streams.
      **Role.** Learn a distinct temporal summary for each modality.
    - ``BimodalLSTM.final_layer``. **Operations.** Linearly project
      the concatenated summaries. **Role.** Combine evidence from both
      streams into class logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal. Each column must describe the same interval in both
      streams. Supply exactly ``n_times`` frames because the classifier uses
      the last frame of each stream. The DEAP example uses five one-second
      steps. Set ``sfreq`` to the frame rate when providing it.
    - Spatial. Here ``n_chans`` counts feature rows. Flatten each modality
      in channel-major order with feature index varying fastest.
      Keep this order across examples. Electrode interpolation does
      not apply to these rows.
    - Spectral. Compute EEG features upstream. The DEAP recipe uses
      32 channels with five differential entropy features each, followed
      by eight peripheral channels with six statistics each (minimum,
      maximum, mean, standard deviation, variance and sum of squares).
      Set ``n_chans=208`` and ``eeg_feature_dim=160`` for that layout.

    .. rubric:: Additional Mechanisms

    For evaluation on unseen participants, split by participant before
    scaling either stream. Fit each scaler on training data alone and reuse
    it for validation and test. The LibEMER recipe includes validation data
    when fitting the scalers.

    Each stream has dropout between recurrent layers and on the final
    output. With EEG and peripheral tensors shaped (batch, frames,
    channels, features), form the input as follows::

        x = torch.cat((eeg.flatten(2), bio.flatten(2)), dim=2).transpose(1, 2)

    Parameters
    ----------
    eeg_feature_dim : int, default=160
        Number of leading EEG rows. The remaining ``n_chans - eeg_feature_dim``
        rows give LibEMER's ``bio_feature_dim``. Both must be positive.
    eeg_hidden_size : int, default=64
        EEG hidden width per layer.
    bio_hidden_size : int, default=32
        Peripheral hidden width per layer.
    n_layers : int, default=2
        Recurrent layers per stream.
    eeg_drop_prob : float, default=0.6
        EEG dropout probability (``eeg_dropout_rate``).
    bio_drop_prob : float, default=0.6
        Peripheral dropout probability (``bio_dropout_rate``).
    activation : type of nn.Module, default=nn.Identity
        Apply to the fused state before classification. Identity preserves
        LibEMER's linear readout.

    References
    ----------
    .. [tang2017] Tang, H., Liu, W., Zheng, W.-L., & Lu, B.-L. (2017).
       Multimodal emotion recognition using deep neural networks. In Neural
       Information Processing (ICONIP 2017), LNCS 10638 (pp. 811-819).
       https://doi.org/10.1007/978-3-319-70093-9_86
    .. [bimodalcode] XJTU-EEG. LibEMER, BimodalLSTM implementation.
       https://github.com/XJTU-EEG/LibEMER/blob/cde69967f4f6db2ff3f684bc6bef585241d9fd1d/LibEMER/models/BimodalLSTM.py
    .. [bimodaltrain] XJTU-EEG. LibEMER, DEAP preprocessing and training.
       https://github.com/XJTU-EEG/LibEMER/blob/cde69967f4f6db2ff3f684bc6bef585241d9fd1d/LibEMER/BimodalLSTM_train.py#L162-L236
    """

    _time_axis = "fixed"  # fixed: aligned frames per training example
    _channel_axis = "fixed"  # fixed: eeglstm and biolstm input widths

    def __init__(
        self,
        n_outputs: PositiveInt | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        eeg_feature_dim: PositiveInt = 160,
        eeg_hidden_size: PositiveInt = 64,
        bio_hidden_size: PositiveInt = 32,
        n_layers: PositiveInt = 2,
        eeg_drop_prob: Fraction = 0.6,
        bio_drop_prob: Fraction = 0.6,
        activation: type[nn.Module] = nn.Identity,
    ) -> None:
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq
        check_bounds(min_times=1, n_times=self.n_times)
        check_bounds(eeg_feature_dim=eeg_feature_dim, n_chans=self.n_chans, strict=True)
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )

        # Padding or cropping would change the final state of each stream.
        self.on_non_divisible = "error"
        self.eeg_feature_dim = eeg_feature_dim
        self.eeglstm = nn.LSTM(
            eeg_feature_dim,
            eeg_hidden_size,
            n_layers,
            batch_first=True,
            dropout=eeg_drop_prob if n_layers > 1 else 0.0,
        )
        self.biolstm = nn.LSTM(
            self.n_chans - eeg_feature_dim,
            bio_hidden_size,
            n_layers,
            batch_first=True,
            dropout=bio_drop_prob if n_layers > 1 else 0.0,
        )
        self.eeg_dropout = nn.Dropout(eeg_drop_prob)
        self.bio_dropout = nn.Dropout(bio_drop_prob)
        self.activation = activation()
        self.final_layer = nn.Linear(eeg_hidden_size + bio_hidden_size, self.n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Read the leading EEG rows in frame order, (batch, frames, E).
        eeg = x[:, : self.eeg_feature_dim].transpose(1, 2).contiguous()
        # Read matching peripheral features, (batch, frames, P).
        bio = x[:, self.eeg_feature_dim :].transpose(1, 2).contiguous()
        # Encode EEG history, (batch, frames, eeg_hidden_size).
        eeg, _ = self.eeglstm(eeg)
        # Encode peripheral history, (batch, frames, bio_hidden_size).
        bio, _ = self.biolstm(bio)
        # Drop features of the final EEG state, (batch, eeg_hidden_size).
        eeg = self.eeg_dropout(eeg[:, -1])
        # Drop features of the final peripheral state, (batch, bio_hidden_size).
        bio = self.bio_dropout(bio[:, -1])
        # Fuse the two states, (batch, eeg_hidden_size + bio_hidden_size).
        x = self.activation(torch.cat((eeg, bio), dim=1))
        # Project the joint state to logits, (batch, n_outputs).
        return self.final_layer(x)
