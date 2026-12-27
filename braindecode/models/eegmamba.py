# Authors: Jiquan Wang et al., Braindecode developers
# Adapted from wjq-learning/EEGMamba, revision e8ffeba6.
# License: MIT (see NOTICE.txt)

import math
from functools import partial
from numbers import Integral

import torch
from torch import nn

from braindecode.functional import init_weights_
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import PatchTokenizer, Residual
from braindecode.modules._mamba import _Mamba2
from braindecode.modules._time_spectral import _PatchEmbedding


class EEGMamba(EEGModuleMixin, nn.Module, license="mit"):
    r"""EEGMamba from Wang et al. (2025) [wang2025eegmamba]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent` :bdg-danger:`Foundation Model`

    .. versionadded:: 2.2.0

    Classify EEG windows with the
    `authors' all_patch_reps motor imagery model <https://github.com/wjq-learning/EEGMamba/blob/e8ffeba6c9b75d3d390a8be56331b8e11380cf59/models/model_for_bciciv2a.py>`_.
    Their example uses four seconds of 22-channel EEG at 200 Hz.
    Keep the training channel order and signal scale during inference.
    The classifier requires the same number of channels and patches.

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
       Neural Networks. https://doi.org/10.1016/j.neunet.2025.107816
    """

    _time_axis = "fixed"  # The readout uses every patch in order.
    _channel_axis = "fixed"  # The readout uses every channel in order.

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        patch_size: int = 200,
        temporal_filters: int = 25,
        temporal_kernel: int = 49,
        temporal_stride: int = 25,
        norm_groups: int = 5,
        pos_kernel: tuple[int, int] = (7, 7),
        n_layer: int = 12,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        head_dim: int = 50,
        chunk_size: int = 256,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        a_init_range: tuple[float, float] = (1.0, 16.0),
        norm_eps: float = 1e-5,
        hidden_widths: tuple[int, int] = (800, 200),
        activation: type[nn.Module] = nn.GELU,
        drop_prob: float = 0.1,
        on_non_divisible: str = "pad",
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
        for name, size in (
            ("n_outputs", self.n_outputs),
            ("n_chans", self.n_chans),
            ("patch_size", patch_size),
            ("temporal_filters", temporal_filters),
            ("temporal_kernel", temporal_kernel),
            ("temporal_stride", temporal_stride),
            ("norm_groups", norm_groups),
            ("n_layer", n_layer),
            ("d_state", d_state),
            ("d_conv", d_conv),
            ("expand", expand),
            ("head_dim", head_dim),
            ("chunk_size", chunk_size),
        ):
            if not isinstance(size, Integral) or size < 1:
                raise ValueError(f"{name} must be a positive integer, got {size}.")
        if temporal_kernel % 2 == 0:
            raise ValueError(f"temporal_kernel must be odd, got {temporal_kernel}.")
        if temporal_filters % norm_groups:
            raise ValueError(
                f"norm_groups ({norm_groups}) must divide temporal_filters ({temporal_filters})."
            )
        for name, pair in (
            ("pos_kernel", pos_kernel),
            ("hidden_widths", hidden_widths),
        ):
            if len(pair) != 2 or any(
                not isinstance(i, Integral) or i < 1 for i in pair
            ):
                raise ValueError(f"{name} needs two positive integers, got {pair}.")
        if any(i % 2 == 0 for i in pos_kernel):
            raise ValueError(f"pos_kernel sizes must be odd, got {pos_kernel}.")
        if (
            len(a_init_range) != 2
            or not 0 < a_init_range[0] <= a_init_range[1] < math.inf
        ):
            raise ValueError(
                f"a_init_range needs two ordered positive finite values, got {a_init_range}."
            )
        if not 0 < dt_min <= dt_max < math.inf:
            raise ValueError(
                f"Expected 0 < dt_min ({dt_min}) <= dt_max ({dt_max}) < infinity."
            )
        for name, value in (("dt_init_floor", dt_init_floor), ("norm_eps", norm_eps)):
            if not 0 < value < math.inf:
                raise ValueError(f"{name} must be finite and positive, got {value}.")
        if not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation}."
            )
        self.on_non_divisible = on_non_divisible
        self._min_n_times = 1 if on_non_divisible == "pad" else patch_size
        self._n_times_step = patch_size
        self._check_declared_n_times()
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
