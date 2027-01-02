# Authors: Jiquan Wang et al., Braindecode developers
# Adapted from wjq-learning/EEGMamba, revision e8ffeba6.
# License: MIT (see NOTICE.txt)

from __future__ import annotations

from functools import partial
from typing import Annotated, Literal

import torch
from pydantic import Field, PositiveInt
from torch import nn

from braindecode.functional import init_weights_
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Fraction, OddInt, check_bounds, check_divisible
from braindecode.modules import PatchTokenizer, Residual
from braindecode.modules._mamba import _Mamba2
from braindecode.modules.blocks import _SpectralPatchEmbedding as _PatchEmbedding

_FinitePositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class EEGMamba(EEGModuleMixin, nn.Module, license="mit"):
    r"""EEGMamba from Wang et al. (2025) [wang2025eegmamba]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent` :bdg-danger:`Foundation Model`

    :Application: Motor Imagery
    :Modality: EEG
    :Task: Classification,Embedding
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs, n_times

    .. versionadded:: 2.2

    Classify EEG windows with the
    `authors' all_patch_reps motor imagery model <https://github.com/wjq-learning/EEGMamba/blob/e8ffeba6c9b75d3d390a8be56331b8e11380cf59/models/model_for_bciciv2a.py>`_.
    Their example uses four seconds of 22-channel EEG at 200 Hz.
    Keep the training channel order and signal scale during inference.
    The classifier requires the same number of channels and patches.

    .. figure:: ../_static/model/eegmamba_arch.png
       :align: center
       :alt: EEGMamba Architecture
       :width: 100%

    .. rubric:: Architecture Overview

    With C channels and P non-overlapping patches, the default filters give::

        (batch, C, time) -> (batch, C, P, 200)
        -> time and frequency embedding (batch, C, P, 200)
        -> alternating Mamba-2 layers (batch, C*P, 200)
        -> flatten and project (batch, 200)
        -> final_layer (batch, n_outputs)

    .. rubric:: Macro Components

    - **Patch embedding.** Convolution, group normalization and activation
      represent waveform shape. A linear projection of Fourier magnitudes
      supplies spectral features. Their sum feeds a depthwise convolution
      across neighboring channels and patches.
    - **Encoder.** Each layer applies RMS normalization, a selective
      state space scan and a residual connection, then reverses the entire
      token sequence. Successive layers therefore read opposite directions.
    - **Readout.** Two linear layers with ELU and dropout combine the ordered
      tokens. The final linear layer gives one logit per class.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time.** A temporal convolution with stride 25 gives eight values
      per filter for a 200-sample patch. The scan visits every patch of
      one electrode before moving to the next electrode.
    - **Space.** The positional convolution reads adjacent channels in
      input order. This model has no electrode coordinate table.
    - **Frequency.** A forward-normalized real FFT gives 101 magnitudes
      per patch with the defaults.

    .. rubric:: Additional Mechanisms

    This is the fine-tuning encoder. The reference replaces its reconstruction
    projection by an identity for classification. The shared PyTorch scan
    carries the state between chunks. Reversal and group normalization require
    the entire window. Each pair of layers restores the original token order.
    With odd depth the classifier reads reversed tokens as in the reference.
    Returned features always follow the input channel and patch order.
    Exactly zero token vectors receive zero gradient through the final
    normalization to avoid overflow on silent or fully masked inputs.

    Parameters
    ----------
    patch_size : int, default=200
        Samples per patch.
    temporal_filters : int, default=25
        Number of temporal filters.
    temporal_kernel : int, default=49
        Odd temporal kernel size, padded on each side by half its width.
    temporal_stride : int, default=25
        Temporal stride in samples.
    norm_groups : int, default=5
        Number of groups dividing the temporal filters. Each group needs at
        least two values per example across filters, electrodes and time.
    pos_kernel : tuple of int, default=(7, 7)
        Odd positional kernel sizes along channels and patches.
    n_layer : int, default=12
        Number of alternating Mamba-2 layers.
    d_state : int, default=64
        State size per head.
    d_conv : int, default=4
        Width of the causal convolution over tokens.
    expand : int, default=2
        Factor expanding the token width inside each scan.
    head_dim : int, default=50
        Width per head (``headdim``), dividing the expanded width.
    chunk_size : int, default=256
        Maximum number of tokens per scan chunk.
    dt_min, dt_max : float, default=0.001, 0.1
        Lower and upper bounds on the initial step sizes.
    dt_init_floor : float, default=0.0001
        Floor of the initial step sizes.
    a_init_range : tuple of float, default=(1, 16)
        Initial decay rate interval (``A_init_range``).
    norm_eps : float, default=1e-5
        Epsilon for RMS normalization.
    hidden_widths : tuple of int, default=(800, 200)
        Hidden dimensions of the classification head.
    activation : type[nn.Module], default=nn.GELU
        Nonlinearity following the temporal convolution.
    drop_prob : float, default=0.1
        Dropout after spectral projection and each hidden readout layer.
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        Handling of a partial final patch.

    References
    ----------
    .. [wang2025eegmamba] Wang, J., Zhao, S., Luo, Z., Zhou, Y., Li, S.,
       & Pan, G. (2025). EEGMamba: An EEG foundation model with Mamba.
       Neural Networks, 192, 107816.
       https://doi.org/10.1016/j.neunet.2025.107816
    """

    _time_axis = "fixed"  # The readout uses every patch in order.
    _channel_axis = "fixed"  # The readout uses every channel in order.

    def __init__(
        self,
        n_outputs: PositiveInt | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        patch_size: PositiveInt = 200,
        temporal_filters: PositiveInt = 25,
        temporal_kernel: OddInt = 49,
        temporal_stride: PositiveInt = 25,
        norm_groups: PositiveInt = 5,
        pos_kernel: tuple[OddInt, OddInt] = (7, 7),
        n_layer: PositiveInt = 12,
        d_state: PositiveInt = 64,
        d_conv: PositiveInt = 4,
        expand: PositiveInt = 2,
        head_dim: PositiveInt = 50,
        chunk_size: PositiveInt = 256,
        dt_min: _FinitePositiveFloat = 0.001,
        dt_max: _FinitePositiveFloat = 0.1,
        dt_init_floor: _FinitePositiveFloat = 1e-4,
        a_init_range: tuple[_FinitePositiveFloat, _FinitePositiveFloat] = (1.0, 16.0),
        norm_eps: _FinitePositiveFloat = 1e-5,
        hidden_widths: tuple[PositiveInt, PositiveInt] = (800, 200),
        activation: type[nn.Module] = nn.GELU,
        drop_prob: Fraction = 0.1,
        on_non_divisible: Literal["pad", "crop", "error"] = "pad",
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
    ) -> None:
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
        check_divisible(temporal_filters=temporal_filters, norm_groups=norm_groups)
        check_bounds(dt_min=dt_min, dt_max=dt_max)
        if a_init_range[0] > a_init_range[1]:
            raise ValueError(
                f"a_init_range needs two ordered positive finite values, got {a_init_range}."
            )
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation}."
            )
        self.on_non_divisible = on_non_divisible
        self._min_n_times = 1 if on_non_divisible == "pad" else patch_size
        self._n_times_step = patch_size
        self.tokenizer = PatchTokenizer(
            patch_size, self.n_times, on_non_divisible=on_non_divisible
        )
        stem = (
            temporal_filters,
            temporal_kernel,
            temporal_stride,
            temporal_kernel // 2,
            (norm_groups, temporal_filters),
        )
        self.patch_embedding = _PatchEmbedding(
            patch_size,
            (stem,),
            drop_prob=drop_prob,
            pos_kernel=pos_kernel,
            bias=False,
            activation=activation,
        )
        width = self.patch_embedding.d_model
        n_tokens = self.n_chans * self.tokenizer.n_patches(self.n_times)
        # GroupNorm pools temporal features over all channel-patch pairs.
        if n_tokens * width == norm_groups:
            raise ValueError(
                f"norm_groups={norm_groups} leaves only one value per group. "
                "Reduce norm_groups or increase the number of patch features."
            )
        if (width * expand) % head_dim:
            raise ValueError(
                f"head_dim ({head_dim}) must divide expanded token width ({width * expand})."
            )
        self.layers = nn.ModuleList(
            Residual(
                nn.Sequential(
                    nn.RMSNorm(width, eps=norm_eps),
                    _Mamba2(
                        width,
                        d_state,
                        d_conv,
                        expand,
                        head_dim,
                        chunk_size=chunk_size,
                        dt_min=dt_min,
                        dt_max=dt_max,
                        dt_init_floor=dt_init_floor,
                        a_init_range=a_init_range,
                        norm_eps=norm_eps,
                    ),
                )
            )
            for _ in range(n_layer)
        )
        self.norm_f = nn.RMSNorm(width, eps=norm_eps)
        self._init_parameters()

        # The flattened classifier reads every token of each channel.
        first, second = hidden_widths
        self.readout = nn.Sequential(
            nn.Linear(n_tokens * width, first),
            nn.ELU(),
            nn.Dropout(drop_prob),
            nn.Linear(first, second),
            nn.ELU(),
            nn.Dropout(drop_prob),
        )
        self.final_layer = nn.Linear(second, self.n_outputs)

    def _init_parameters(self) -> None:
        """Apply the author's fan-out initialization to the backbone only."""
        kaiming = partial(nn.init.kaiming_normal_, mode="fan_out", nonlinearity="relu")
        for child in (self.patch_embedding, self.layers):
            child.apply(
                partial(
                    init_weights_, weights={(nn.Linear, nn.Conv1d): (kaiming, None)}
                )
            )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Return logits or the normalized features of every patch.

        Parameters
        ----------
        x : torch.Tensor
            EEG of shape (batch, channels, time).
        mask : torch.Tensor, optional
            Boolean mask of shape (batch, channels, patches). True entries
            replace a patch by zeros before the embedding.
        return_features : bool, default=False
            Return (batch, channels, patches, width) features and no CLS token.
        """
        # Divide each channel into temporal patches (B, C, P, samples).
        patches = self.tokenizer(x)
        if mask is not None and (
            mask.dtype != torch.bool or mask.shape != patches.shape[:3]
        ):
            raise ValueError(
                "mask must be boolean with shape (batch, channels, patches)."
            )
        # Combine time, frequency and position (B, C, P, width).
        tokens = self.patch_embedding(patches, mask)
        # Group consecutive patches of the same electrode (B, C*P, width).
        sequence = tokens.flatten(1, 2)
        for layer in self.layers:
            # Update the state along the current order (B, C*P, width).
            sequence = layer(sequence)
            # Change direction for both branches of the residual (B, C*P, width).
            sequence = sequence.flip(1)
        # At zero, repeated RMS normalization can overflow the backward pass.
        silent = (sequence == 0).all(dim=-1, keepdim=True)
        # Normalize and restore the channel and patch axes (B, C, P, width).
        features = self.norm_f(sequence).masked_fill(silent, 0).reshape_as(tokens)
        if return_features:
            # Undo the last reversal for features indexed by channel and patch.
            if len(self.layers) % 2:
                features = features.flip((1, 2))
            return {"features": features, "cls_token": None}
        # Combine all patch features (B, hidden_widths[1]).
        hidden = self.readout(features.flatten(1))
        # Predict class logits (B, n_outputs).
        return self.final_layer(hidden)
